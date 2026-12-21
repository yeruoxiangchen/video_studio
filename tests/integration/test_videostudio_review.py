"""Actual FFmpeg cut previews, version-bound MCP repairs and real video comparisons."""

import json
import os
from datetime import UTC, datetime
from pathlib import Path
from uuid import uuid4

import pytest
from camcat.agent.trace import capture_tools
from camcat.domain.project import (
    Canvas,
    EditingProjectV2,
    MediaSourceRef,
    TextSegment,
    TextStyle,
    TextTrack,
    TimelineV2,
    VideoSegment,
    VideoTrack,
)
from camcat.domain.reducer import reduce_commands
from camcat.schemas import EditingSessionResponse

pytest.importorskip("mcp")
pytestmark = [
    pytest.mark.integration,
    pytest.mark.skipif(
        not os.getenv("CAMCAT_RESOLVE_TEST_MEDIA"), reason="requires licensed flower"
    ),
]


def footage():
    root = Path(os.environ["CAMCAT_RESOLVE_TEST_MEDIA"])
    meta = json.loads((root / "provenance.json").read_text())
    return {"flower": root / meta["filename"]}


def project(*, alternate: bool = False, caption: bool = True, repeated: bool = True):
    sources = [
        MediaSourceRef(
            source_id="flower",
            origin="user_upload",
            retention_class="transient_4h",
            storage_key="source/private.mp4",
        )
    ]
    if alternate:
        sources.append(
            MediaSourceRef(
                source_id="other",
                origin="user_upload",
                retention_class="transient_4h",
                storage_key="source/alternative.mp4",
            )
        )
    clips = [
        VideoSegment(
            segment_id=f"shot-{i}",
            source_id="flower",
            timeline_start_us=i * 1_200_000,
            timeline_duration_us=1_200_000,
            source_start_us=0,
            source_duration_us=1_200_000,
        )
        for i in range(2 if repeated else 1)
    ]
    tracks = [VideoTrack(track_id="v", name="画面", segments=clips)]
    if caption:
        tracks.append(
            TextTrack(
                track_id="c",
                name="字幕",
                segments=[
                    TextSegment(
                        segment_id="caption",
                        start_us=150_000,
                        duration_us=900_000,
                        text="微风中的花",
                        style=TextStyle(y=0.02, size=24),
                    ),
                ],
            )
        )
    return EditingSessionResponse(
        editing_session_id=uuid4(),
        state_version=3,
        updated_at=datetime.now(UTC),
        state=EditingProjectV2(
            project_id="review",
            title="花",
            goal="检查成片",
            sources=sources,
            canvas=Canvas(width=640, height=360, fps_num=30, fps_den=1),
            timeline=TimelineV2(tracks=tracks),
        ),
    )


def test_caption_repair_and_second_preview_preserve_original(tmp_path):
    from videostudio.review import review_cut

    original = project(repeated=False)
    before = original.model_dump_json()
    with capture_tools() as calls:
        commands, report = review_cut(original, root=tmp_path, media=footage(), repair=True)
    fixed = reduce_commands(original.state, commands).project
    assert original.model_dump_json() == before
    assert fixed.timeline.tracks[1].segments[0].style.y > 0.1
    assert report.initial[0].kind == "subtitle_bounds"
    assert not report.remaining and report.rounds[0].accepted
    names = [c["tool"] for c in calls]
    assert names.count("render_preview") == names.count("inspect_video") == 2
    assert "update_subtitle" in names and "compare_versions" in names
    assert "private.mp4" not in report.model_dump_json()
    assert not list(tmp_path.iterdir())


@pytest.mark.skipif(not os.getenv("VIDEOSTUDIO_REPORTER"), reason="requires CC BY reporter clip")
def test_caption_across_speakers_face_moves_without_changing_timing(tmp_path):
    from videostudio.review import review_cut

    session = project(repeated=False)
    video, title = session.state.timeline.tracks
    video.segments[0] = video.segments[0].model_copy(update={"source_start_us": 1_000_000})
    cue = title.segments[0].model_copy(
        update={
            "text": "火星探测",
            "style": TextStyle(x=0.58, y=0.38, size=24),
        }
    )
    title.segments[0] = cue
    commands, report = review_cut(
        session,
        root=tmp_path,
        media={"flower": Path(os.environ["VIDEOSTUDIO_REPORTER"])},
        repair=True,
    )
    assert [i.kind for i in report.initial] == ["subtitle_face"]
    assert not report.remaining
    moved = reduce_commands(session.state, commands).project.timeline.tracks[1].segments[0]
    assert (moved.start_us, moved.duration_us, moved.text) == (
        cue.start_us,
        cue.duration_us,
        cue.text,
    )
    assert moved.style.y != cue.style.y


def test_overlapping_caption_tracks_are_separated(tmp_path):
    from videostudio.review import review_cut

    session = project(repeated=False)
    title = session.state.timeline.tracks[1]
    title.segments[0] = title.segments[0].model_copy(update={"style": TextStyle(y=0.88, size=22)})
    other = title.model_copy(deep=True, update={"track_id": "c2"})
    other.segments[0] = other.segments[0].model_copy(
        update={
            "segment_id": "other-caption",
            "text": "花开了",
        }
    )
    session.state.timeline.tracks.append(other)
    commands, report = review_cut(session, root=tmp_path, media=footage(), repair=True)
    assert [i.kind for i in report.initial] == ["subtitle_overlap"]
    assert not report.remaining
    revised = reduce_commands(session.state, commands).project.timeline.tracks
    assert revised[1].segments[0].style.y != revised[2].segments[0].style.y


@pytest.mark.skipif(not os.getenv("VIDEOSTUDIO_REPORTER"), reason="requires CC BY reporter clip")
def test_unused_analyzed_scene_is_a_candidate_even_with_one_uploaded_file(tmp_path):
    from videostudio.review import review_cut

    session = project(caption=False)
    session.state.metadata["source_segments"] = [
        {"media_id": "flower", "start_time": 0.25, "end_time": 2.0},
        {"media_id": "flower", "start_time": 12.0, "end_time": 15.0},
    ]
    commands, report = review_cut(
        session,
        root=tmp_path,
        media={"flower": Path(os.environ["VIDEOSTUDIO_REPORTER"])},
        repair=True,
    )
    assert not report.remaining and report.rounds[0].accepted
    revised = reduce_commands(session.state, commands).project.timeline.tracks[0].segments
    assert revised[0].source_start_us == 0
    assert revised[1].source_start_us == 12_000_000


def test_detect_duplicate_in_report_only_mode_and_refuse_missing_alternative(tmp_path):
    from videostudio.review import review_cut

    session = project(caption=False)
    for repair in (False, True):
        with capture_tools() as calls:
            commands, report = review_cut(session, root=tmp_path, media=footage(), repair=repair)
        assert report.repair_requested == repair
        assert not commands and report.remaining[0].kind == "duplicate_shot"
        assert report.remaining[0].shot == 2
        assert report.remaining[0].start_s == 1.2
        assert not any(c["tool"] == "replace_clip" for c in calls)
        assert any(c["tool"] == "search_clips" for c in calls) == repair


@pytest.mark.skipif(not os.getenv("VIDEOSTUDIO_ALTERNATE"), reason="requires another real video")
def test_repeat_and_caption_fixed_in_one_replayable_batch(tmp_path):
    from videostudio.review import review_cut

    session = project(alternate=True)
    media = {**footage(), "other": Path(os.environ["VIDEOSTUDIO_ALTERNATE"])}
    with capture_tools() as calls:
        commands, report = review_cut(session, root=tmp_path, media=media, repair=True)
    result = reduce_commands(session.state, commands).project
    assert not report.remaining
    assert {i.kind for i in report.initial} == {"duplicate_shot", "subtitle_bounds"}
    assert result.timeline.tracks[0].segments[1].source_id == "other"
    assert result.timeline.tracks[0].segments[1].audio_volume == 0
    assert any(
        t.type == "audio" and t.segments[0].source_id == "flower" for t in result.timeline.tracks
    )
    assert len(report.rounds) <= 3
    assert "replace_clip" in [c["tool"] for c in calls]


def test_equivalent_media_is_rejected_after_render(tmp_path):
    from videostudio.review import review_cut

    session = project(alternate=True, caption=False)
    media = {**footage(), "other": Path(os.environ["CAMCAT_RESOLVE_TEST_MEDIA"]) / "source.mp4"}
    commands, report = review_cut(session, root=tmp_path, media=media, repair=True)
    assert not commands
    assert report.remaining and report.remaining[0].kind == "duplicate_shot"
    assert report.rounds and not report.rounds[0].accepted


def test_stop_after_three_rejected_trials_and_retain_evidence(tmp_path):
    from videostudio.review import review_cut

    session = project(repeated=False)
    cue = session.state.timeline.tracks[1].segments[0]
    session.state.timeline.tracks[1].segments[0] = cue.model_copy(
        update={"text": "风", "style": TextStyle(size=400, y=0.01)}
    )
    commands, report = review_cut(session, root=tmp_path, media=footage(), repair=True)
    assert not commands and report.initial == report.remaining
    assert len(report.rounds) == 3 and report.previews == 4
    assert all(not trial.accepted for trial in report.rounds)


@pytest.mark.external
@pytest.mark.skipif(
    not os.getenv("VIDEOSTUDIO_REVIEW_VISUAL") or not os.getenv("VIDEOSTUDIO_ALTERNATE"),
    reason="requires real visual inference and a second video",
)
@pytest.mark.parametrize(
    ("description", "expected"),
    [
        ("画面中央出现红色的花苞或花朵。", True),
        ("画面中有一只昆虫落在花朵上。", False),
    ],
)
def test_qwen_checks_the_composite_before_and_after_replacement(tmp_path, description, expected):
    from camcat.agent.visual_edit import VisualRequirement
    from camcat.config import get_settings
    from camcat.services.object_store import ObjectStore
    from camcat.services.visual_edit_review import VisualEditReviewer
    from videostudio.review import review_cut

    settings = get_settings()
    reviewer = VisualEditReviewer(settings, object_store=ObjectStore(settings))
    session = project(alternate=True, repeated=False, caption=False)
    original = Path(os.environ["VIDEOSTUDIO_ALTERNATE"])
    media = {"flower": original, "other": footage()["flower"]}
    target = VisualRequirement(shot=1, description=description)
    with capture_tools() as calls:
        commands, report = review_cut(
            session,
            root=tmp_path,
            media=media,
            repair=True,
            target=target,
            reviewer=reviewer,
        )
    assert report.initial[0].kind == "visual_mismatch", report
    assert report.rounds and report.rounds[0].accepted == expected, report
    if expected:
        assert not report.remaining
        project_after = reduce_commands(session.state, commands).project
        assert project_after.timeline.tracks[0].segments[0].source_id == "other"
    else:
        assert not commands and report.remaining == report.initial
    assert sum(c["tool"] == "inspect_video" for c in calls) == 2
