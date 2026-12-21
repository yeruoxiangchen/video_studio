"""Bounded model-selected tools. Editing keeps its existing LangGraph route."""

from __future__ import annotations

import json
import re
from typing import Literal, Self

from pydantic import BaseModel, ConfigDict, Field, model_validator

from camcat.agent.scoped_edit import ClipGain, literal_timeline_edit
from camcat.domain.project import AudioTrack, EditingProjectV2, VideoSegment, VideoTrack
from camcat.domain.shotcut import Plan as ShotcutPlan
from camcat.editing.policies import explicit_source_range
from camcat.editing.spoken_edges import quoted_edge_trim
from camcat.editing.text import instruction_clauses, mask_quoted_text, negated_prefix
from camcat.localization.schemas import DubRequest, TranslateRequest
from camcat.schemas import AgentEditRequest, EditingSessionResponse, JobResponse
from camcat.services.providers import QwenChatClient


class LocalizationAction(TranslateRequest):
    model_config = ConfigDict(extra="forbid")
    base_version: int = Field(default=1, ge=1)
    action: Literal["edit", "translate", "dub", "translate_and_dub", "clarify"]
    allow_duration_rewrite: bool = False
    original_audio_volume: float = Field(default=0, ge=0, le=1)
    message: str = Field(default="", max_length=500)


class RoutingDecision(LocalizationAction):
    edit_instruction: str | None = Field(default=None, min_length=1, max_length=8000)


class AfterEditLocalization(LocalizationAction):
    action: Literal["translate", "dub", "translate_and_dub"]


class StreamEditRequest(AgentEditRequest):
    after_edit: AfterEditLocalization | None = None
    shotcut_plan: ShotcutPlan | None = None
    code_mode: bool = False

    @model_validator(mode="after")
    def exclusive_editor(self) -> Self:
        if self.code_mode and (self.after_edit or self.shotcut_plan is not None):
            raise ValueError("代码剪辑、手工参数和翻译配音请分次提交。")
        return self


class AgentDispatchResponse(BaseModel):
    action: Literal["edit", "translate", "dub", "translate_and_dub", "clarify"]
    message: str
    session: EditingSessionResponse
    job: JobResponse | None = None
    edit_instruction: str | None = None
    after_edit: AfterEditLocalization | None = None


_LANGUAGES = {
    "英文": "en",
    "英语": "en",
    "中文": "zh",
    "日文": "ja",
    "日语": "ja",
    "法语": "fr",
    "西班牙语": "es",
    "english": "en",
    "chinese": "zh",
    "japanese": "ja",
    "french": "fr",
    "spanish": "es",
}
_LANGUAGE_NAMES = "|".join(_LANGUAGES)
_LANGUAGE_CAPTIONS = re.compile(
    r"(?:(?:请|只|仅|帮我|给(?:原片|这段视频|视频|当前视频))\s*)*"
    rf"(?:生成|添加|加上|制作|输出|提供)\s*(?P<zh>{_LANGUAGE_NAMES})\s*字幕"
    r"|(?:please\s+)?(?:only\s+)?(?:generate|add|produce|create)\s+"
    rf"(?P<en>{_LANGUAGE_NAMES})\s+(?:subtitles?|captions?)(?:\s+only)?",
    re.IGNORECASE,
)
_PRESERVE_MEDIA = re.compile(
    r"(?:请)?(?:保留|保持|不改动|不要改动)\s*"
    r"(?:(?:所有|全部|原有|原片|视频|中文)?(?:画面|原声|音频|视频))"
    r"(?:和(?:中文|原有)?(?:原声|画面|音频))?(?:不变|不动)?"
    r"|(?:keep|preserve)\s+(?:all\s+|the\s+)*(?:original\s+)?"
    r"(?:picture|visuals?|video|audio|sound)(?:\s+and\s+(?:audio|video|sound))?"
    r"|不要(?:配音|改画面)|no\s+(?:dubbing|voiceover)",
    re.IGNORECASE,
)


def _explicit_language_captions(instruction: str) -> RoutingDecision | None:
    clauses = [clause for clause, _ in instruction_clauses(instruction.replace(". ", "。"))]
    requests = [
        (i, m) for i, clause in enumerate(clauses) if (m := _LANGUAGE_CAPTIONS.fullmatch(clause))
    ]
    if len(requests) != 1 or re.search(
        r"[?？]|能否|能不能|假如|如果", mask_quoted_text(instruction)
    ):
        return None
    index, match = requests[0]
    if not all(_PRESERVE_MEDIA.fullmatch(clause) for clause in clauses[index + 1 :]):
        return None
    leading = [clause for clause in clauses[:index] if not _PRESERVE_MEDIA.fullmatch(clause)]
    edit = "，".join(leading)
    if edit and (not explicit_source_range(edit) or negated_prefix(edit)):
        return None
    return RoutingDecision(
        action="translate",
        target_language=_LANGUAGES[(match["zh"] or match["en"]).lower()],
        edit_instruction=edit + "，添加原文字幕。" if edit else None,
    )


def may_request_localization(instruction: str) -> bool:
    text = mask_quoted_text(instruction)
    return bool(
        re.search(
            r"翻译|译制|配音|译成|译为|译文|translate|translation|dubb?(?:ing)?|voice.?over",
            text,
            re.I,
        )
        or _LANGUAGE_CAPTIONS.search(text)
    )


def resolve_action(
    instruction: str, project: EditingProjectV2, llm: QwenChatClient
) -> RoutingDecision:
    if not may_request_localization(instruction):
        # A timing/text edit also invalidates the translated and voiced version.
        # Carry over its language and mix when the user requests just an edge trim.
        metadata = project.metadata.get("localization") or {}
        tracks = {t.track_id for t in project.timeline.tracks}
        if (
            "localization-subtitles" in tracks
            and metadata.get("language")
            and quoted_edge_trim(instruction)
        ):
            saved = metadata.get("original_audio_volumes", {})
            ratios = [
                (s.audio_volume if isinstance(s, VideoSegment) else s.volume) / saved[s.segment_id]
                for t in project.timeline.tracks
                if isinstance(t, (VideoTrack, AudioTrack))
                for s in t.segments
                if saved.get(s.segment_id, 0) > 0
            ]
            return RoutingDecision(
                action="translate_and_dub" if "localization-dialogue" in tracks else "translate",
                target_language=metadata["language"],
                source_track_id=metadata["source_track_id"],
                original_audio_volume=min(1.0, ratios[0]) if ratios else 0,
                edit_instruction=instruction,
            )
        return RoutingDecision(action="edit")
    if isinstance(literal_timeline_edit(project, instruction), ClipGain):
        return RoutingDecision(action="edit")
    if captions := _explicit_language_captions(instruction.strip().rstrip(".。！!")):
        return captions
    literal = re.search(
        r"(?:把|将)(?:当前|剪好后|剪辑后)?的?"
        r"(?:(?:原文|中文)?字幕|(?:记者|主持人|主播|原片|视频)?的?(?:解说|旁白|口播))\s*"
        r"(?:翻译[成为]?|译成|译为)(?P<language>英文|英语|中文|日文|日语|法语|西班牙语)"
        r"(?:字幕)?(?P<dub>[，,\s]*(?:并且|并|再)?(?:用(?P=language))?配音"
        r"(?:[，,\s]*并?替换(?:中文|英文|日文|日语|英语|法语|西班牙语)?原声)?)?[。！!\s]*$",
        mask_quoted_text(instruction),
    )
    if literal:
        edit = instruction[: literal.start()].rstrip("，,；;。 ")
        if (not edit or explicit_source_range(edit)) and not (
            negated_prefix(edit)
            or re.search(r"能否|能不能|是否|可以吗|假如|如果|请问|[?？]", edit)
            or may_request_localization(edit)
        ):
            return RoutingDecision(
                action="translate_and_dub" if literal["dub"] else "translate",
                target_language=_LANGUAGES[literal["language"]],
                edit_instruction=edit + "，添加原文字幕。" if edit else None,
            )
    metadata = project.metadata.get("localization", {})
    result = llm.json_completion(
        system=(
            "Plan spatial/temporal editing and subtitle localization independently. "
            "If the user asks for BOTH an edit and localization, select the localization "
            "action and set edit_instruction to the complete EDIT-ONLY request, in the "
            "user's language. Preserve source constraints, trim times, duration, aspect "
            "ratio and title. Include original spoken subtitles for subsequent translation. "
            "Preserve any explicit request to generate a new replacement clip and all of its "
            "scene and motion requirements. Never add a video generation instruction. "
            "A cut AND a translation are two required steps even without punctuation. "
            "Example: 截取第5秒到第12秒剪成横屏再翻译成英文并配音 => "
            "action=translate_and_dub, edit_instruction="
            "截取原片第5秒到第12秒剪成横屏，添加原文字幕. "
            "For localization alone, including requests referring to an already-edited clip, "
            "edit_instruction MUST be null. Never invent an edit. For edit or clarify set it null. "
            "Return JSON only. "
            "edit: trimming, selecting shots, adding subtitles, or quoted dialogue about "
            "translation. Adjusting the gain of an existing dubbed clip or deleting an existing "
            "subtitle track is also edit. These actions use the current timeline even when a "
            "target language is named; they do not request new translated text or speech. "
            "translate: translate subtitles only, including add/generate subtitles in a "
            "named language without changing picture or audio. dub: voice the existing translated "
            "subtitles. "
            "translate_and_dub: explicitly requested translation AND voiceover, or "
            "explicitly requested dubbing into a different language. "
            "clarify: question, negation, unsupported request, or insufficient target "
            "language for translation. "
            "Do not execute an action the user negates or only asks about. '翻译成英文' is "
            "translate; "
            "'翻译成英文并配音' is translate_and_dub; '给译文配音' is dub; "
            "'剪掉提到配音的片段' is edit. "
            "target_language uses ISO codes en/zh/ja/fr/es, never a language guessed from"
            " the user's input language. "
            "For dub use current_language. For translate without a named language use "
            "current_language if present; otherwise clarify. "
            "Only include glossary mappings explicitly supplied by the user, otherwise {}. "
            "allow_duration_rewrite is true ONLY when explicitly allowed. "
            "original_audio_volume defaults to 0, "
            "0.25 for explicit keep a quiet original. source_track_id is null. "
            "base_version is 1. "
            "message is a concise Chinese description of the selected action. Never "
            "approve review or render."
        ),
        user=json.dumps(
            {
                "instruction": instruction,
                "current_language": metadata.get("language")
                if isinstance(metadata, dict)
                else None,
            },
            ensure_ascii=False,
        ),
        response_schema=RoutingDecision.model_json_schema(),
        temperature=0,
    )
    return RoutingDecision.model_validate(result)


def dubbing_request(action: LocalizationAction, *, version: int) -> DubRequest:
    return DubRequest(
        base_version=version,
        allow_duration_rewrite=action.allow_duration_rewrite,
        original_audio_volume=action.original_audio_volume,
    )
