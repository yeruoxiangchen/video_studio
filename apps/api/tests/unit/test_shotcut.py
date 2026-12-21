import pytest
from pydantic import ValidationError


def test_only_direct_requests_use_the_external_editor():
    from videostudio.shotcut import requested

    assert requested("请用 Shotcut 裁剪前两秒，给画面提亮 10%")
    assert requested("直接处理：分割第一段，导出")
    assert not requested("加字幕「用 Shotcut 剪辑」")
    assert not requested("不要用 Shotcut")
    assert not requested("Shotcut 怎么用？")


@pytest.mark.parametrize(
    "action",
    [
        {"tool": "add_clip", "clip_path": "/tmp/video.mp4"},
        {"tool": "render", "output_path": "/tmp/demo"},
        {"tool": "trim_clip", "shot": 0, "start_s": 0, "end_s": 3},
        {"tool": "trim_clip", "shot": 1, "start_s": 2, "end_s": 1},
        {"tool": "volume", "shot": 2, "level": float("inf")},
        {"tool": "brightness", "shot": 1, "level": 2.01},
        {"tool": "remove_segment", "start_s": -1, "end_s": 2},
        {"tool": "split_clip", "shot": 1, "at_s": 0},
        {"tool": "crop", "shot": 1, "left": -1, "right": 0, "top": 0, "bottom": 0},
        {"tool": "set_transition", "shot": 2, "duration_s": 0},
        {"tool": "title", "text": "", "start_s": 0, "end_s": 2},
        {"tool": "fadeInAudio", "shot": 1, "duration_s": 1, "params": {"extra": "test"}},
    ],
)
def test_only_valid_bounded_actions_are_accepted(action):
    from videostudio.shotcut import Plan

    with pytest.raises(ValidationError):
        Plan.model_validate({"actions": [action]})


def test_scoped_edit_defaults_to_non_destructive_export():
    from videostudio.shotcut import Plan

    assert Plan.model_validate({"actions": []}).actions == []


def test_keep_range_cannot_be_translated_as_a_delete():
    from camcat.agent.errors import AgentInputError
    from videostudio.shotcut import Plan, validate_intent

    keep = "用 Shotcut 裁剪第一个镜头，只保留第 0.5 秒到第 3.5 秒，提亮 10%。"
    mistaken = Plan.model_validate(
        {
            "actions": [
                {"tool": "split_clip", "shot": 1, "at_s": 0.5},
                {"tool": "split_clip", "shot": 2, "at_s": 3.5},
                {"tool": "remove_clip", "shot": 2},
            ]
        }
    )
    with pytest.raises(AgentInputError):
        validate_intent(mistaken, keep)
    trim = Plan.model_validate(
        {
            "actions": [
                {"tool": "trim_clip", "shot": 1, "start_s": 0.5, "end_s": 3.5},
                {"tool": "brightness", "shot": 1, "level": 1.1},
            ]
        }
    )
    validate_intent(trim, keep)
    with pytest.raises(AgentInputError):
        validate_intent(trim, keep.replace("3.5", "4.5"))
    with pytest.raises(AgentInputError):
        validate_intent(trim, "用 Shotcut 删除时间线 0.5 到 3.5 秒")


def test_direct_plan_rejects_unlisted_tools_and_programs():
    from camcat.localization.agent import StreamEditRequest

    with pytest.raises(ValidationError):
        StreamEditRequest.model_validate(
            {
                "instruction": "用 Shotcut",
                "base_version": 1,
                "shotcut_plan": {"actions": [{"tool": "render", "output_path": "injected.mp4"}]},
            }
        )


def test_keep_audio_and_caption_times_are_not_video_cuts():
    from videostudio.shotcut import explicit_range

    assert explicit_range("用 Shotcut 保留原声，在第 1 秒到第 2 秒打出标题「片段」") is None
    assert explicit_range("用 Shotcut 删除第二个镜头，0 到 1 秒加字幕「开场」") is None
    assert explicit_range("直接处理：删除时间线 1.25 到 2.75 秒") == (False, 1.25, 2.75)
    assert explicit_range("用 Shotcut 保留第 2 个镜头的 1.25 至 2.75 秒") == (True, 1.25, 2.75)


def test_overlay_timing_cannot_be_invalidated_by_a_later_cut():
    from camcat.domain.shotcut import Plan

    with pytest.raises(ValidationError, match="先剪切"):
        Plan.model_validate(
            {
                "actions": [
                    {"tool": "title", "text": "开头", "start_s": 0, "end_s": 3},
                    {"tool": "remove_segment", "start_s": 1, "end_s": 3},
                ]
            }
        )


def test_overlapping_crossfades_and_overcropping_are_rejected():
    from videostudio.shotcut import Plan, translate

    timeline = {
        "duration_s": 3,
        "clips": [
            {"producer_id": "a", "in_s": 0, "out_s": 1},
            {"producer_id": "b", "in_s": 0, "out_s": 2},
        ],
        "width": 320,
        "height": 180,
    }
    plan = Plan.model_validate(
        {
            "actions": [
                {"tool": "crop", "shot": 1, "left": 180, "right": 170, "top": 0, "bottom": 0},
                {"tool": "set_transition", "shot": 1, "duration_s": 0.7},
            ]
        }
    )
    for action in plan.actions:
        with pytest.raises(ValueError):
            translate(action, timeline, 30)
