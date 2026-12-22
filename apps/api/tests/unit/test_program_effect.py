"""Generated Python is part of a reviewed frame operation, never an in-process plugin."""

import pytest
from camcat.agent.errors import AgentInputError
from camcat.domain.shotcut import Plan
from pydantic import ValidationError
from videostudio.program import execute


def test_python_effect_carries_its_window_and_reviewed_source():
    source = """def effect(frame, t):
    y, x = np.indices(frame.shape[:2])
    wipe = (x / frame.shape[1]) < t
    return np.where(wipe[:, :, None], 255 - frame, frame)
edit('python_fx',shot=1,first_frame=2,last_frame=4)"""
    plan = execute(source, [{}]).effects
    effect = plan.actions[0]
    assert effect.bounds(8, 20) == (1, 4)
    assert "np.where" in effect.code and "edit(" not in effect.code
    assert Plan.model_validate_json(plan.model_dump_json()) == plan


@pytest.mark.parametrize(
    "expr",
    [
        "open('/etc/hosts')",
        "np.load('a.npy')",
        "cv2.imread('/file')",
        "frame.__class__",
        "np.ctypeslib",
        "frame.tofile('x')",
        "np.random.rand(1)",
        "frame.data",
        "np.fromfile('x')",
        "exec('pass')",
        "effect(frame,t)",
    ],
)
def test_untrusted_effect_rejected_at_generation_and_reload(expr):
    code = "def effect(frame, t):\n    return " + expr
    with pytest.raises(AgentInputError):
        execute(code + "\nedit('python_fx', shot=1)", [{}])
    with pytest.raises(ValidationError):
        Plan.model_validate({"actions": [{"tool": "python_fx", "shot": 1, "code": code}]})


@pytest.mark.parametrize(
    "source",
    [
        "def effect(frame,t):\n    return frame",
        "edit('python_fx',shot=1)",
        "def effect(frame,t=print(1)):\n    return frame\nedit('python_fx',shot=1)",
        "def effect(frame,t):\n    while True: pass\n    return frame\nedit('python_fx',shot=1)",
        "def effect(frame,t):\n    return frame\nedit('python_fx',shot=1,code='x')",
    ],
)
def test_unused_or_malformed_frame_code_is_never_silently_accepted(source):
    with pytest.raises(AgentInputError):
        execute(source, [{}])


def test_codegen_corrects_a_mistaken_scalar_constructor_before_launch():
    with pytest.raises(AgentInputError, match="元组"):
        execute(
            "def effect(frame,t):\n    frame[:]=np.uint8(0,0,255)\n"
            "    return frame\nedit('python_fx',shot=1)",
            [{}],
        )


@pytest.mark.parametrize("count", ["h", "1000", "int(t)", "np.arange(9)"])
def test_frame_loop_rejects_unbounded_or_runtime_trips(count):
    code = f"""def effect(frame,t):
    h,w = frame.shape[:2]
    for i in range({count}):
        frame[i]=0
    return frame
edit('python_fx',shot=1)"""
    with pytest.raises(AgentInputError):
        execute(code, [{}])


def test_fixed_region_ignores_the_part_the_user_wants_preserved():
    from videostudio.frame_review import check_placement

    with pytest.raises(AgentInputError, match="左半边"):
        check_placement("画面左半边染成纯蓝，右半边保持原图。", [dict(x=0.75, y=0.5)])
    check_placement("画面左半边染成纯蓝，右半边保持原图。", [dict(x=0.25, y=0.5)])


def test_frame_only_edits_get_the_window_aware_tools():
    from videostudio.code_run import author_prompt

    prompt = author_prompt("只把第一个镜头的第 36 帧变成黑白，保留其他帧和完整原声。")
    assert "first_frame" in prompt and "apply_filter" not in prompt
    assert "apply_filter" in author_prompt("给整段提亮 10%")


def test_explicit_colors_and_growth_have_absolute_units():
    from videostudio.code_run import author_prompt

    prompt = author_prompt("自定义特效，纯绿色色块宽度每秒增加画宽的 35%")
    assert "(0, 255, 0)" in prompt and "0.35" in prompt


def test_spatial_warps_can_use_vectorized_coordinates_without_a_named_filter():
    from videostudio.code_run import author_prompt, only_publish

    prompt = author_prompt("让画面像水波一样左右扭动，水平偏移按正弦波变化。")
    assert "np.meshgrid" in prompt and "cv2.remap" in prompt
    assert "np.sin(" not in prompt
    assert only_publish("生成湖面水波荡漾的远景，直接导出成片。")


def test_alternating_translation_checks_user_numbering_on_pixel_pairs():
    import numpy as np
    from videostudio.frame_review import check_pixels, pixel_metrics

    brief = "横向切成上下八条等高横带，奇数带向右循环平移宽度的 8%，偶数带向左循环平移。"
    before = np.random.default_rng(47).integers(0, 256, (256, 320, 3), dtype=np.uint8)
    for sign in (1, -1):
        after = np.vstack(
            [
                np.roll(row, sign * (25 if i % 2 == 0 else -25), axis=1)
                for i, row in enumerate(np.split(before, 8))
            ]
        )
        measurements = [pixel_metrics(before, after, brief)]
        if sign > 0:
            check_pixels(brief, measurements)
        else:
            with pytest.raises(AgentInputError, match="奇数"):
                check_pixels(brief, measurements)


def test_the_model_emits_one_statement_per_line_in_bounded_effect_programs():
    from videostudio.code_run import EffectScript

    for line in ["x = 1\n" * 3, "x =" + "0" * 400, chr(96) * 3 + "python"]:
        with pytest.raises(ValidationError):
            EffectScript.model_validate(dict(setup=[], body=[line], targets=[{"shot": 1}]))
    script = EffectScript.model_validate(
        dict(
            setup=[],
            body=["out = 255 - frame", "return out"],
            targets=[{"shot": 1, "first_frame": 5}, {"shot": 2}],
        )
    )
    plan = execute(script.code, [{}, {}]).effects
    assert [a.shot for a in plan.actions] == [1, 2]
    assert plan.actions[0].first_frame == 5
    assert plan.actions[0].code == plan.actions[1].code
