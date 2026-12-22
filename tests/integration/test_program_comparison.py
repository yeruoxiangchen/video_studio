"""Real Shotcut MCP, object storage and visual reviewer on two licensed excerpts."""

import os
from datetime import UTC, datetime
from pathlib import Path
from uuid import uuid4

import pytest
from camcat.config import get_settings
from camcat.domain.project import Canvas, EditingProjectV2, MediaSourceRef
from camcat.domain.reducer import reduce_commands
from camcat.localization.source_draft import source_video_commands
from camcat.schemas import EditingSessionResponse
from camcat.services.object_store import ObjectStore
from camcat.services.providers import QwenChatClient
from camcat.services.visual_edit_review import VisualEditReviewer
from videostudio.code_run import produce
from videostudio.narrated import length


@pytest.mark.integration
@pytest.mark.external
def test_real_program_comparison(tmp_path):
    folder = os.getenv("VIDEOSTUDIO_AUDITION_MEDIA")
    if not folder:
        pytest.skip("Set VIDEOSTUDIO_AUDITION_MEDIA to the folder with two Yellowstone excerpts")
    settings = get_settings()
    store = ObjectStore(settings)
    prefix = f"temporary/audition/{uuid4()}/"
    refs = []
    media = []
    try:
        for name in ("bison", "water"):
            movie = Path(folder) / f"clip-{name}.mp4"
            key = prefix + movie.name
            store.upload_file(movie, key, "video/mp4")
            refs.append(
                MediaSourceRef(
                    source_id=name,
                    origin="user_upload",
                    storage_key=key,
                    retention_class="transient_4h",
                    metadata={"has_audio": True},
                )
            )
            media.append(dict(media_id=name, duration_seconds=length(movie, "video")))
        project = EditingProjectV2(
            project_id=str(uuid4()),
            goal="Edit",
            title="Yellowstone",
            canvas=Canvas(width=640, height=360, fps_num=30, fps_den=1),
            sources=refs,
            metadata={"source_media": media},
        )
        session = EditingSessionResponse(
            editing_session_id=uuid4(),
            state_version=1,
            updated_at=datetime.now(UTC),
            state=reduce_commands(project, source_video_commands(project)).project,
        )
        original = session.model_dump()
        candidate, result = produce(
            session,
            "两版择优，直接调用 Shotcut MCP，让第一个镜头和下一个镜头自然叠化，"
            "时长由你决定，保留顺序。",
            store=store,
            root=tmp_path,
            llm=QwenChatClient(settings),
            reviewer=VisualEditReviewer(settings, object_store=store),
        )
        assert original == session.model_dump()
        assert "通过审片的不同剪法共 2 版" in result.feedback[-1], result.feedback
        assert "get_timeline" in result.shotcut_calls and "set_transition" in result.shotcut_calls
        assert [a.tool for a in candidate.effects.actions] == ["set_transition"]
        assert result.effects == candidate.effects
        assert not list(tmp_path.glob("program-*"))
    finally:
        store.delete_prefix(prefix)


@pytest.mark.external
@pytest.mark.integration
def test_dissolve_witness_rejects_a_hard_cut_with_exact_same_duration(tmp_path):
    import subprocess

    from videostudio.shotcut import Cut, Plan, render

    folder = os.getenv("VIDEOSTUDIO_AUDITION_MEDIA")
    if not folder:
        pytest.skip("Set VIDEOSTUDIO_AUDITION_MEDIA to the folder with two Yellowstone excerpts")
    from videostudio.frame_review import dissolve_curve

    original = tmp_path / "both.mp4"
    subprocess.run(
        [
            "ffmpeg",
            "-nostdin",
            "-v",
            "error",
            "-i",
            str(Path(folder) / "clip-bison.mp4"),
            "-i",
            str(Path(folder) / "clip-water.mp4"),
            "-filter_complex",
            "[0:v][1:v]concat=n=2:v=1:a=0[v]",
            "-map",
            "[v]",
            "-threads",
            "2",
            str(original),
        ],
        check=True,
    )
    dissolve = render(
        tmp_path / "mix",
        [Cut(original, 0, 4), Cut(original, 4, 8)],
        Plan.model_validate({"actions": [dict(tool="set_transition", shot=1, duration_s=0.5)]}),
        width=640,
        height=360,
        fps=30,
    )
    abrupt = render(
        tmp_path / "abrupt",
        [Cut(original, 0, 3.5), Cut(original, 4, 8)],
        Plan(actions=[]),
        width=640,
        height=360,
        fps=30,
    )
    assert dissolve.frames == abrupt.frames
    assert dissolve_curve(original, abrupt.movie, 120, 15) is None
    curve = dissolve_curve(original, dissolve.movie, 120, 15)
    assert curve is not None and len(curve) == 3
    assert curve == pytest.approx([0.25, 0.5, 0.75], abs=0.08)
