"""Frame coordinates and effect semantics, independent of the rendering engine."""

import pytest
from camcat.domain.shotcut import Plan
from pydantic import ValidationError


def plan(tool, **values):
    return Plan.model_validate({"actions": [{"tool": tool, "shot": 1, **values}]})


def test_frame_windows_are_one_based_inclusive_and_times_are_half_open():
    for params in [
        {"first_frame": 46},
        {"first_frame": 46, "last_frame": 46},
        {"start_s": 1.5, "end_s": 46 / 30},
    ]:
        fx = plan("grade", gain=0.35, **params).actions[0]
        assert fx.bounds(90, 30) == (45, 46)
    assert plan("mono").actions[0].bounds(90, 30) == (0, 90)
    assert plan("invert", first_frame=1, last_frame=90).actions[0].bounds(90, 30) == (0, 90)
    with pytest.raises(ValueError):
        plan("blur", first_frame=91).actions[0].bounds(90, 30)
    with pytest.raises(ValueError):
        plan("mosaic", start_s=0.201, end_s=0.202).actions[0].bounds(90, 30)


@pytest.mark.parametrize(
    "tool,values",
    [
        ("mono", {"first_frame": 0}),
        ("blur", {"first_frame": 6, "last_frame": 3}),
        ("sepia", {"last_frame": 10}),
        ("mono", {"start_s": 1}),
        ("mono", {"end_s": 1, "first_frame": 1}),
        ("invert", {"end_s": float("nan")}),
        ("mosaic", {"x": 0.5, "w": 0.6}),
        ("blur", {"h": 0.6, "to_y": 0.5}),
        ("pip", {"source_shot": 1}),
        ("pip", {"source_shot": 2, "file": "a.mp4"}),
        ("speed", {"rate": 0}),
        ("zoom", {"end_zoom": 17}),
        ("grade", {"contrast": "movie=anything"}),
        ("filter", {"expr": "arbitrary"}),
        ("background_gray", {"model": "/tmp/model"}),
        ("blur", {"strength": -1}),
    ],
)
def test_bad_frame_request_is_refused(tool, values):
    with pytest.raises(ValidationError):
        plan(tool, **values)


def test_frame_layers_are_compiled_before_shotcut_filters_and_after_structural_edits():
    with pytest.raises(ValidationError):
        Plan.model_validate(
            {"actions": [{"tool": "mono", "shot": 1}, {"tool": "remove_clip", "shot": 2}]}
        )
    with pytest.raises(ValidationError):
        Plan.model_validate(
            {
                "actions": [
                    {"tool": "blur", "shot": 1},
                    {"tool": "speed", "shot": 1, "rate": 1.5},
                    {"tool": "speed", "shot": 1, "rate": 2},
                ]
            }
        )
    with pytest.raises(ValidationError):
        Plan.model_validate(
            {"actions": [{"tool": "pip", "source_shot": 2, "shot": 1}, {"tool": "mono", "shot": 2}]}
        )
    assert plan("pip", source_shot=2).actions[0].source_shot == 2


def test_program_can_use_measured_frame_and_region_parameters():
    from videostudio.program import execute

    result = execute(
        "for i in [1, 15, 30]:\n    edit('grade',shot=1,gain=0.7,first_frame=i)\n"
        "edit('mosaic',shot=1,x=0.2,y=0.2,w=0.25,h=0.25,to_x=0.65,strength=12)",
        [{"seconds": 3}],
    )
    assert len(result.effects.actions) == 4
    assert result.effects.actions[1].bounds(90, 30) == (14, 15)


def test_localized_brightness_supplies_arguments_in_the_planning_context():
    from videostudio.frame_intent import frame_arguments

    assert frame_arguments("仅把第 31 帧的亮度降低 70%，其余帧保留。") == {
        "first_frame": 31,
        "gain": 0.3,
    }
    assert frame_arguments("第 5 到第 9 帧反色") == {"first_frame": 5, "last_frame": 9}
    assert not frame_arguments("标题写「第 3 帧」")
    assert not frame_arguments("第 2 帧反色，第 6 帧黑白")
    assert not frame_arguments("不要处理第 5 帧")


def test_preview_review_measures_exact_selected_frame_and_retains_the_requested_goal():
    import numpy as np
    from videostudio.frame_review import compare_frames, review_context

    original = np.full((80, 120, 3), (55, 88, 140), dtype=np.uint8)
    gray = np.full_like(original, 95)
    op = plan("mono", first_frame=10).actions[0]
    evidence = compare_frames(original, gray)
    assert evidence["color_before"] == 85 and evidence["color_after"] == 0
    prompt = review_context("第 10 帧变成黑白", [op], [{"frame": 10, **evidence}])
    assert "第 10 帧变成黑白" in prompt and "mono" in prompt and "color_after" in prompt


def test_single_frame_program_request_uses_the_exposure_tool():
    from videostudio.frame_intent import frame_arguments

    assert frame_arguments("只把第 4 帧提亮 12.5%") == {"first_frame": 4, "gain": 1.125}
    assert frame_arguments("第 30 帧的设置，保持亮度不变。") == {"first_frame": 30}


@pytest.mark.parametrize(
    "native,key,level,target,parameter",
    [
        ("volume", "level", -12, "audio_gain", "db"),
        ("brightness", "level", 1.2, "grade", "gain"),
        ("audio_gain", "level", -4, "audio_gain", "db"),
    ],
)
def test_native_scoped_calls_compile_to_frame_tools(native, key, level, target, parameter):
    from videostudio.program import execute

    p = execute(f"edit('{native}',shot=1,{key}={level},start_s=1,end_s=2)", [{}])
    effect = p.effects.actions[0]
    assert effect.tool == target and getattr(effect, parameter) == level
    assert effect.bounds(90, 30) == (30, 60)


def test_conflicting_volume_arguments_and_missing_fields_help_the_next_revision():
    from camcat.agent.errors import AgentInputError
    from videostudio.program import execute

    with pytest.raises(AgentInputError, match="level"):
        execute("edit('audio_gain',shot=1,db=-4,level=-5,start_s=0,end_s=1)", [{}])
    with pytest.raises(AgentInputError, match="rate"):
        execute("edit('speed',shot=1)", [{}])
