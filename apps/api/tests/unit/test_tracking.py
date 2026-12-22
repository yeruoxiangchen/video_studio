"""Object selection, program intent and measurement-based adjustment."""

import pytest
from camcat.agent.errors import AgentInputError
from camcat.domain.shotcut import Plan
from pydantic import ValidationError
from videostudio.frame_intent import check_windows
from videostudio.program import execute


def plan(tool, **kwargs):
    return Plan.model_validate({"actions": [dict(tool=tool, shot=1, **kwargs)]})


def test_description_or_one_seed_box_tracks_across_the_interval():
    program = "edit('track_mosaic',shot=1,target='person in red',start_s=1,end_s=3)"
    proposal = execute(program, [{"shot": 1}])
    actions = proposal.effects.actions
    check_windows("自动跟踪红衣行人并打马赛克", actions)
    assert actions[0].bounds(120, 30) == (30, 90)
    assert plan("track_matte", x=0.2, y=0.1, w=0.3, h=0.6).actions[0].target is None
    assert plan("track_pop", target="dog", pick="left").actions[0].pick == "left"


@pytest.mark.parametrize(
    "args",
    [
        {},
        {"target": " "},
        {"target": "dog", "x": 0.2},
        {"target": "dog", "x": 0, "y": 0, "w": 1, "h": 1},
        {"x": 0.9, "y": 0, "w": 0.2, "h": 1},
        {"x": 0.1, "w": 0.2},
        {"target": "dog", "strength": 1},
        {"target": "dog", "target_detail": 0},
        {"target": "dog", "pick": "no"},
        {"target": "dog", "to_x": 0.9},
    ],
)
def test_ambiguous_or_invalid_target_is_rejected(args):
    with pytest.raises(ValidationError):
        plan("track_blur", **args)


def test_fixed_boxes_and_unrelated_tracking_cannot_satisfy_tracking_intent():
    with pytest.raises(AgentInputError, match="track_mosaic"):
        check_windows("跟踪穿红衣的行人打码", plan("mosaic", x=0.1, w=0.4).actions)
    with pytest.raises(AgentInputError):
        check_windows("跟踪红衣行人，全程打马赛克", plan("track_blur", target="person").actions)
    check_windows("跟踪小狗，保留小狗颜色，背景变成黑白", plan("track_pop", target="dog").actions)
    check_windows("不要跟踪，只模糊左上角", plan("blur", w=0.2, h=0.2).actions)


def test_tuning_is_opt_in_for_explicit_values():
    from videostudio.feedback import goal, proposal

    assert goal(plan("blur", strength=18).actions[0]) is None
    assert goal(plan("track_blur", target="cat", strength=18).actions[0]) is None
    effect = plan("track_blur", target="cat").actions[0]
    assert goal(effect) == 0.45
    assert proposal(effect, 0.28) is None
    assert proposal(effect, 0.72).strength > 16
    assert proposal(plan("blur", strength=96, target_detail=0.2).actions[0], 0.87) is None
    grade = plan("grade", target_luma=0.6).actions[0]
    assert proposal(grade, 0.2).gain == pytest.approx(3.0)
    assert proposal(grade, 0.61) is None
    assert proposal(grade, 0.8).gain < 1


def test_one_registered_mask_and_one_feedback_control_per_shot():
    obj = {"tool": "track_focus", "shot": 1, "target": "dog"}
    for extra in [
        obj,
        {"tool": "background_gray", "shot": 1},
        {"tool": "grade", "shot": 1, "target_luma": 0.6},
    ]:
        with pytest.raises(ValidationError):
            Plan.model_validate({"actions": [obj, extra]})
    with pytest.raises(ValidationError):
        plan("track_pop", target="dog", strength=3)


def test_render_targets_are_absolute_not_relative_and_survive_revision():
    from videostudio.frame_intent import requested_targets

    assert requested_targets("把平均亮度提高 10%，不要把平均亮度设为 40%。") == {}
    assert requested_targets("标题为「平均亮度达到48%」") == {}
    assert requested_targets("平均亮度设为40%，第二个镜头平均亮度设为60%") == {}
    target = "根据成片反馈，让平均亮度达到 48%，保持时长。"
    with pytest.raises(AgentInputError, match="target_luma"):
        check_windows(target, plan("grade", gain=1.48).actions)
    check_windows(target, plan("grade", target_luma=0.48).actions)
    blur = "全程跟踪人脸并模糊，细节保留上限为 35％。"
    with pytest.raises(AgentInputError, match="target_detail"):
        check_windows(blur, plan("track_blur", target="face").actions)
    check_windows(blur, plan("track_blur", target="face", target_detail=0.35).actions)


def test_review_quantities_use_same_scale_as_export_goals():
    from videostudio.frame_review import review_context

    samples = [{"brightness_before": 84.76, "brightness_after": 112.34, "frame": 1}]
    prompt = review_context("平均亮度设为48%", plan("grade", target_luma=0.48).actions, samples)
    assert '"brightness_after": 0.4405' in prompt
    assert samples[0]["brightness_after"] == 112.34


def test_post_cut_registration_handles_global_deletions_but_rejects_retimed_reference():
    from videostudio.feedback import unsupported

    delete = dict(tool="remove_segment", start_s=2, end_s=3)
    effect = dict(tool="blur", shot=1, target_detail=0.4)
    timeline = Plan.model_validate({"actions": [delete, effect]})
    assert not unsupported(timeline, timeline.actions[1])
    changed = Plan.model_validate({"actions": [effect, dict(tool="speed", shot=1, rate=2.0)]})
    assert unsupported(changed, changed.actions[0])


@pytest.mark.parametrize("tool", ["track_mosaic", "track_blur", "track_focus"])
def test_automatic_strength_keeps_its_detail_goal_for_a_second_correction(tool):
    from videostudio.feedback import goal, proposal

    original = plan(tool, target="person").actions[0]
    first = proposal(original, 0.5207)
    assert first is not None
    assert goal(first) == goal(original) == 0.45
    second = proposal(first, 0.4528)
    assert second is not None
    assert second.strength > first.strength
    assert proposal(second, 0.43) is None
    assert proposal(plan(tool, target="person", strength=first.strength).actions[0], 0.52) is None
    assert original.strength is None
