"""Pure conversion and validation only. Real Resolve runs in test_resolve_mcp_real.py."""

from datetime import UTC, datetime
from uuid import UUID

import pytest
from camcat.domain.project import (
    Canvas,
    EditingProjectV2,
    MediaSourceRef,
    TimelineV2,
    VideoSegment,
    VideoTrack,
)
from camcat.resolve.context import ResolveError, ResolveTimeline, prepare_edit
from camcat.schemas import EditingSessionResponse


def session(fps_num=25, fps_den=1, first=5_000_000, second=3_000_000):
    cuts = [
        VideoSegment(
            segment_id=f"shot-{i}",
            source_id="camera",
            source_start_us=start,
            source_duration_us=length,
            timeline_start_us=start,
            timeline_duration_us=length,
        )
        for i, (start, length) in enumerate([(0, first), (first, second)])
    ]
    return EditingSessionResponse(
        editing_session_id=UUID(int=1),
        state_version=7,
        updated_at=datetime(2026, 12, 21, tzinfo=UTC),
        state=EditingProjectV2(
            project_id="p",
            title="草稿",
            goal="改稿",
            canvas=Canvas(width=1920, height=1080, fps_num=fps_num, fps_den=fps_den),
            sources=[
                MediaSourceRef(
                    source_id="camera",
                    origin="user_upload",
                    storage_key="private",
                    retention_class="transient_4h",
                )
            ],
            timeline=TimelineV2(tracks=[VideoTrack(track_id="main", name="主轨", segments=cuts)]),
        ),
    )


def timeline(**changes):
    values = {
        "project": "不要把工程名发给模型",
        "timeline": "初剪",
        "fps": "25",
        "start_frame": 90_000,
        "end_frame": 90_200,
        "timecode": "01:00:05:12",
        "video_tracks": 2,
        "audio_tracks": 1,
        "clip": {"track": 1, "start": 90_125, "end": 90_200},
    }
    return ResolveTimeline.model_validate({**values, **changes})


def test_current_clip_becomes_versioned_agent_request_relative_to_timeline_start():
    request = prepare_edit(session(), timeline(), "把当前镜头换成城市夜景，保留原声")
    assert request.model_dump(exclude_defaults=True) == {
        "base_version": 7,
        "instruction": "把第2个镜头换成城市夜景，保留原声",
    }


def test_ntsc_uses_absolute_boundary_rounding_and_not_drop_frame_timecode_math():
    # Rounding 3.014s alone gives 90 frames. The rounded cut boundaries span 91.
    draft = session(30_000, 1001, first=5_020_000, second=3_014_000)
    snapshot = timeline(
        fps="29.97 DF",
        start_frame=107892,
        end_frame=108133,
        timecode="01:00:05;12",
        clip={"track": 1, "start": 108042, "end": 108133},
    )
    assert prepare_edit(draft, snapshot, "替换当前镜头").instruction == "替换第2个镜头"


def test_a_subframe_segment_is_a_local_alignment_error():
    with pytest.raises(ResolveError, match="帧"):
        prepare_edit(session(first=1), timeline(), "替换当前镜头")


@pytest.mark.parametrize(
    ("changes", "reason"),
    [
        ({"clip": None}, "播放头"),
        ({"clip": {"track": 2, "start": 90125, "end": 90200}}, "V1"),
        ({"clip": {"track": 1, "start": 90126, "end": 90200}}, "切点"),
        ({"fps": "30"}, "帧率"),
        ({"fps": "未知"}, "帧率"),
    ],
)
def test_ambiguous_edit_never_guesses_a_shot(changes, reason):
    with pytest.raises(ResolveError, match=reason):
        prepare_edit(session(), timeline(**changes), "替换当前镜头")


def test_only_an_explicit_current_shot_reference_is_resolved():
    with pytest.raises(ResolveError, match="当前镜头"):
        prepare_edit(session(), timeline(), "替换第三个镜头")


def test_offline_prepare_outputs_a_request_understood_by_the_existing_agent(tmp_path, capsys):
    from camcat.agent.scoped_edit import PictureSwap, verify_edit_target
    from camcat.resolve.__main__ import main
    from camcat.schemas import AgentEditRequest

    draft = session()
    state = tmp_path / "session.json"
    snapshot = tmp_path / "timeline.json"
    state.write_text(draft.model_dump_json(by_alias=True), encoding="utf-8")
    snapshot.write_text(timeline().model_dump_json(), encoding="utf-8")
    result = main(
        [
            "prepare",
            "--session",
            str(state),
            "--snapshot",
            str(snapshot),
            "--instruction",
            "把当前镜头换成城市夜景，保留原声",
        ]
    )
    assert result == 0
    request = AgentEditRequest.model_validate_json(capsys.readouterr().out)
    assert request.base_version == draft.state_version
    action = PictureSwap(type="replace_picture", pool="library", shot=2, description="城市夜景")
    verify_edit_target(draft.state, request.instruction, action)
    with pytest.raises(ValueError, match="序号"):
        verify_edit_target(draft.state, request.instruction, action.model_copy(update={"shot": 1}))


def test_invalid_input_does_not_leak_session_or_silently_connect(tmp_path, capsys):
    import json

    from camcat.resolve.__main__ import main

    invalid = tmp_path / "broken.json"
    invalid.write_text('{"private": "do not expose"}', encoding="utf-8")
    assert main(["prepare", "--session", str(invalid), "--instruction", "当前镜头"]) != 0
    output = capsys.readouterr()
    assert not output.out and "do not expose" not in output.err
    assert json.loads(output.err)["code"] == "invalid_session"
