"""Exercise an actual ComfyUI SDXL worker with and without a reference image."""

import os

import pytest
from videostudio.keyframes import ComfyFrames

pytestmark = [
    pytest.mark.integration,
    pytest.mark.external,
    pytest.mark.skipif(
        not os.getenv("VIDEOSTUDIO_TEST_COMFY"), reason="requires a live SDXL worker"
    ),
]


def test_sdxl_keyframe_and_reference(tmp_path):
    provider = ComfyFrames(os.environ["VIDEOSTUDIO_TEST_COMFY"], "sd_xl_base_1.0.safetensors", 150)
    first = provider.make("studio photograph of a red teapot on a white table", False, 1702)
    assert first.size == (1024, 576)
    edit = provider.make("same red teapot on white table, soft sunset light", False, 1703, first)
    assert edit.size == first.size and edit.tobytes() != first.tobytes()
    first.save(tmp_path / "original.png")
    edit.save(tmp_path / "changed.png")


@pytest.mark.skipif(
    not os.getenv("VIDEOSTUDIO_PLUS_TEAPOT") or not os.getenv("VIDEOSTUDIO_TEST_VISUAL"),
    reason="requires a red teapot image and live visual provider",
)
def test_keyframe_gate_rejects_a_different_subject(tmp_path):
    from pathlib import Path

    from camcat.agent.direction import FrameSpec
    from camcat.config import get_settings
    from camcat.services.object_store import ObjectStore
    from camcat.services.visual_edit_review import VisualEditReviewer
    from videostudio.creation import inspect_frame
    from videostudio.keyframes import normalize_frame

    settings = get_settings().model_copy(
        update={"visual_analysis_base_url": os.environ["VIDEOSTUDIO_TEST_VISUAL"]}
    )
    reviewer = VisualEditReviewer(settings, object_store=ObjectStore(settings))
    still = normalize_frame(
        Path(os.environ["VIDEOSTUDIO_PLUS_TEAPOT"]).read_bytes(), portrait=False
    )
    shot = FrameSpec(opening="a blue bus on a city street", link="new", reference=0)
    assert inspect_frame(reviewer, still, None, shot, tmp_path).verdict == "mismatch"
