"""Adapt a shot brief to LTX's chronological visual description and first-frame input."""

from __future__ import annotations

import base64
import json
import re
from io import BytesIO
from typing import TYPE_CHECKING, Any, Literal

from PIL import Image, ImageOps
from pydantic import Field, ValidationError

from camcat.agent.errors import AgentInputError
from camcat.agent.video_generation import explicit_camera_slide
from camcat.config import VideoGenerationModel
from camcat.domain.project import StrictModel
from camcat.editing.text import mask_quoted_text
from camcat.retrieval.service import decode_query_image
from camcat.services.providers import ProviderOutputError, QwenChatClient

if TYPE_CHECKING:
    from camcat.services.narrative import NativeNarrativeClient


class LtxDescription(StrictModel):
    description: str = Field(min_length=1, max_length=1400)


# These are delivery directions, distinct from pictured details such as a sign's lettering.
_DELIVERY_ITEM = (
    r"(?:(?:on[- ]screen|burned[- ]in|visible|graphic|text|screen)\s+)*"
    r"(?:text|subtitles?|captions?|watermarks?|overlays?|narration|"
    r"voice[- ]?overs?|background music)"
)
_EXCLUDED_DELIVERY = re.compile(
    r"\s*(?:[,;]\s*)?\b(?:(?:with\s+)?(?:(?:absolutely|completely|entirely)\s+)?"
    r"(?:no|without)|free\s+of|avoid|omit|exclude)\s+(?:(?:any|all)\s+)?"
    rf"{_DELIVERY_ITEM}\b"
    rf"(?:\s*(?:,\s*(?:(?:and|or)\s+)?|\s+(?:and|or)\s+){_DELIVERY_ITEM}\b)*"
    r"(?:\s+(?:visible|present)(?:\s+anywhere)?)?",
    re.IGNORECASE,
)

_LTX_REWRITE = (
    "Write one compact English paragraph for the designated LTX video backend. Start with the "
    "visible action or composition. Describe the subject, environment, framing, lighting and "
    "observable motion in temporal order. Preserve the draft's requested action, order and "
    "camera direction. Keep a fixed shot fixed. When a first-frame image is supplied, ground "
    "the description in the image and focus on how the pictured scene changes; preserve its "
    "identity and use visible landmarks for motion. When continuing a shot, start from the "
    "preceding composition. Describe only visible scene content and omit delivery directions. "
    "Keep any explicitly pictured lettering in quotation marks. Return the description only "
    "in the JSON field."
)


def _photographic_text(text: str) -> str:
    for match in reversed(list(_EXCLUDED_DELIVERY.finditer(mask_quoted_text(text)))):
        text = text[: match.start()] + text[match.end() :]
    text = re.sub(r"\s+([.,;!?])", r"\1", " ".join(text.split()))
    return re.sub(r"\.{2,}(?=\s|$)", ".", text).strip(" ,;").lstrip(". ")


def _reference_url(value: str) -> str:
    try:
        with Image.open(BytesIO(decode_query_image(value))) as image:
            resized = ImageOps.exif_transpose(image).convert("RGB")
            resized.thumbnail((768, 768))
            buffer = BytesIO()
            resized.save(buffer, format="JPEG", quality=88)
    except (OSError, ValueError, Image.DecompressionBombError) as error:
        raise AgentInputError("首帧图片无效。", code="generation_reference") from error
    return "data:image/jpeg;base64," + base64.b64encode(buffer.getvalue()).decode("ascii")


def rewrite_ltx_prompt(
    llm: QwenChatClient,
    draft: str,
    *,
    model: VideoGenerationModel,
    duration_us: int,
    initial_image: str | None = None,
    image_rewriter: NativeNarrativeClient | None = None,
    continuation: bool = False,
    camera: Literal["slide_left", "slide_right"] | None = None,
) -> str:
    scene = _photographic_text(draft)
    if not scene and not initial_image:
        raise ProviderOutputError("The planned LTX prompt did not describe a visible scene")
    user = json.dumps(
        {
            "model": model,
            "mode": "image-to-video" if initial_image or continuation else "text-to-video",
            "shot_duration_seconds": duration_us / 1_000_000,
            "scene": scene,
            **({"continue_from_previous_shot": True} if continuation else {}),
            **({"required_camera_travel": camera} if camera else {}),
        },
        ensure_ascii=False,
    )
    parts: list[dict[str, Any]] = []
    if initial_image and image_rewriter is not None:
        parts = [
            {"type": "text", "text": user},
            {"type": "image_url", "image_url": {"url": _reference_url(initial_image)}},
        ]
    system = _LTX_REWRITE
    schema = LtxDescription.model_json_schema()
    for _ in range(2):
        if parts and image_rewriter is not None:
            raw = image_rewriter.complete(
                system=system,
                user=parts,
                schema=schema,
                max_tokens=512,
                thinking=False,
                temperature=0,
                presence_penalty=0,
            )
        else:
            raw = llm.json_completion(
                system=system, user=user, response_schema=schema, temperature=0
            )
        try:
            prompt = _photographic_text(LtxDescription.model_validate(raw).description)
        except ValidationError as error:
            raise ProviderOutputError("LTX rewrite returned an invalid shot description") from error
        described_camera = explicit_camera_slide(prompt)
        if prompt and (not camera or not described_camera or described_camera == camera):
            return prompt
        system = _LTX_REWRITE + (
            " Return a visible scene and preserve the required physical camera travel exactly."
        )
    raise ProviderOutputError("LTX rewrite did not preserve the planned scene or camera travel")
