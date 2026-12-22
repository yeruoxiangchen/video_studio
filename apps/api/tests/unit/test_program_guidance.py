from pathlib import Path

import cv2
import numpy as np
import pytest
from camcat.agent.errors import AgentInputError
from videostudio import frame_intent, frame_review


def test_counting_origin_is_not_another_requested_frame():
    brief = "仅第16到第45帧左右镜像，其余帧保留，按第1帧开始计数。"
    assert frame_intent.frame_arguments(brief) == {"first_frame": 16, "last_frame": 45}


def test_shortcuts_preserve_scope_and_leave_ambiguous_briefs_to_the_writer():
    from videostudio.program import execute
    from videostudio.program_guidance import scoped_program

    text = "第0.3秒至第1.2秒内将音量降低5分贝，从第2秒至第2.8秒做左右镜像。其余保持原样。"
    code = scoped_program(text)
    assert code
    ops = execute(code, [{}]).effects.actions
    assert [(a.tool, a.start_s, a.end_s) for a in ops] == [
        ("audio_gain", 0.3, 1.2),
        ("mirror", 2, 2.8),
    ]
    assert ops[0].db == -5
    for extra in ("不要", "加上字幕「第二章」。", "只在右半边", "反色后再做", "别做第2到4帧黑白，"):
        assert scoped_program(extra + text) is None
    assert scoped_program("第3到9帧黑白，取消，改成倒放") is None


def test_move_then_filter_binds_to_new_position():
    from videostudio.program_guidance import move_program

    brief = (
        "用 Shotcut MCP 将第一个镜头移到最后，只对调整后第二个镜头做上下翻转。"
        "三个镜头都完整使用，不要转场。"
    )
    code = move_program(brief, 3)
    assert code and "clips[0]" in code and "to_position=3" in code
    assert code.endswith("edit('flip',shot=2)")
    assert not move_program(brief.replace("只对", "不要对"), 3)
    assert not move_program(brief + "加一个标题。", 3)


def test_background_recolor_must_keep_picture():
    before = np.tile(np.arange(190, dtype=np.uint8)[None, :, None], (96, 1, 3))
    after = np.full_like(before, 255)
    pairs = [frame_review.compare_frames(before, after)] * 3
    with pytest.raises(AgentInputError, match="亮度"):
        frame_review.check_pixels("保留行人的原色，背景变黑白。", pairs)
    frame_review.check_pixels("背景变成纯白，做成闪白特效。", pairs)
    frame_review.check_pixels("背景黑白。", [frame_review.compare_frames(before, before)] * 3)


def test_black_removal_requires_an_explicit_request_and_one_internal_run(tmp_path: Path):
    from videostudio.program_guidance import black_cut

    clip = tmp_path / "sample.avi"
    w = cv2.VideoWriter(str(clip), cv2.VideoWriter_fourcc(*"MJPG"), 20, (96, 54))
    for n in range(100):
        w.write(np.full((54, 96, 3), 0 if 30 <= n < 40 or 70 <= n < 84 else 113, np.uint8))
    w.release()
    brief = "自动定位并剪掉中间的纯黑画面故障。其余保持原样。"
    assert black_cut(brief, clip, 0.5, 2.5) == (1.0, 1.5)
    assert black_cut("不要剪掉纯黑画面故障", clip, 0, 3) is None
    assert black_cut("加标题「剪掉纯黑画面故障」", clip, 0, 3) is None
    assert black_cut("从第1秒到2秒剪掉黑场", clip, 0, 3) is None
    assert black_cut(brief + "再把视频反色。", clip, 0, 3) is None
    with pytest.raises(AgentInputError, match="黑场"):
        black_cut(brief, clip, 0, 5)
    with pytest.raises(AgentInputError, match="黑场"):
        black_cut(brief, clip, 1.5, 1)


def test_custom_bands_bind_only_declared_effects_and_leave_center_untouched():
    from videostudio.program import execute
    from videostudio.program_guidance import band_program

    text = (
        "自定义逐帧特效。画面左侧四分之一宽度变成黑白，右侧四分之一宽度反色，"
        "中间一半保持原样，全程生效。"
    )
    code = band_program(text)
    assert code and "0.25" in code and "0.75" in code and "frame.copy()" in code
    (op,) = execute(code, [{}]).effects.actions
    assert op.tool == "python_fx"
    assert band_program(text + "上半部分保持彩色。") is None
    assert band_program(text.replace("四分之一", "三分之二")) is None


def test_subject_requires_semantic_selection_without_inventing_gender():
    from videostudio.program_guidance import subject_tool

    assert subject_tool("橙色背心工人保留原色，背景变黑白。") == "track_pop"
    assert subject_tool("只给绿外套顾客加马赛克，保留其他人和背景。") == "track_mosaic"
    assert subject_tool("不要给行人加马赛克。") is None
    assert subject_tool("人物的左上角加马赛克。") is None
    assert subject_tool("给行人加马赛克，镜头倒放。") is None


@pytest.mark.parametrize("verb", ["只把", "只将"])
def test_preposed_verb_binds_to_the_following_interval(verb: str):
    from videostudio.program_guidance import scoped_program

    code = scoped_program(f"{verb}第0.3秒到1.4秒变成黑白。第2至3秒上下翻转。")
    assert code and "mono" in code and "flip" in code


def test_standard_publish_suffix_keeps_the_exact_edit():
    from videostudio.program_guidance import scoped_program, subject_tool

    assert subject_tool("橙色背心工人保留原色，背景变黑白。 导出视频。") == "track_pop"
    assert scoped_program("第12到15帧黑白。 导出视频。")
    assert not scoped_program("第12到15帧黑白。 导出视频并提高亮度。")


def test_clothing_color_vetoes_a_contradictory_initial_box():
    from services.local_models.subject_choice import clothing_conflict

    # RGB crops. A small green accessory must not turn a brown coat into a green one.
    brown = np.full((100, 64, 3), (110, 77, 38), np.uint8)
    brown[4:10, 8:56] = (30, 153, 70)
    teal = np.full_like(brown, (49, 132, 120))
    gray = np.full_like(brown, 108)
    for target in ("person wearing a green jacket", "green coat customer"):
        assert clothing_conflict(target, brown)
        assert not clothing_conflict(target, teal)
        assert not clothing_conflict(target, gray)
    assert not clothing_conflict("person holding a green bag", brown)
    assert not clothing_conflict("person wearing a green and red shirt", brown)
    assert not clothing_conflict("worker in an orange vest", np.full_like(brown, (235, 80, 20)))


def test_monochrome_evidence_separates_boundary_frames_from_in_scope_frames():
    from camcat.domain.frame_effect import Look
    from videostudio.frame_review import mono_evidence

    op = Look(shot=1, tool="mono", first_frame=7, last_frame=32)
    original = np.full((30, 40, 3), (90, 53, 138), np.uint8)
    gray = cv2.cvtColor(cv2.cvtColor(original, cv2.COLOR_BGR2GRAY), cv2.COLOR_GRAY2BGR)
    keep = frame_review.compare_frames(original, original)
    changed = frame_review.compare_frames(original, gray)
    samples = [dict(frame=n, **(keep if n in (6, 33) else changed)) for n in [6, 7, 19, 32, 33]]
    proof = mono_evidence(op, samples, 90, 30)
    assert "7" in proof and "32" in proof and "区间外" in proof
    assert not mono_evidence(op, samples[1:], 90, 30)
    with pytest.raises(AgentInputError, match="灰度"):
        mono_evidence(op, [dict(frame=m["frame"], **keep) for m in samples], 90, 30)


def test_full_person_search_keeps_the_jacket_as_a_property_not_a_mask():
    from services.local_models.subject_choice import detection_label

    assert detection_label("customer in a dark green jacket") == "person"
    assert detection_label("person wearing an orange vest") == "person"
    assert detection_label("green jacket customer") == "person"
    assert detection_label("green jacket") == "green jacket"
    assert detection_label("green handbag") == "green handbag"
    assert detection_label("customer holding a jacket") == "customer holding a jacket"


def test_generated_array_swaps_snapshot_each_slice_and_keep_other_statements():
    from videostudio.program import execute
    from videostudio.program_guidance import protect_swaps

    source = """def effect(frame, t):
    out = frame.copy()
    h, w = frame.shape[:2]
    roi = out[:, w//4:3*w//4]
    roi[:,:,0], roi[:,:,2] = roi[:,:,2], roi[:,:,0]
    return out
edit('python_fx',shot=1)"""
    patched = protect_swaps(source)
    assert "roi[:,:,2].copy(), roi[:,:,0].copy()" in patched
    assert "h, w = frame.shape[:2]" in patched
    assert protect_swaps(patched) == patched
    (op,) = execute(patched, [{}]).effects.actions
    assert ".copy()" in op.code
    separate = source.replace("= roi[:,:,2], roi[:,:,0]", "= src[:,:,2], src[:,:,0]")
    assert protect_swaps(separate) == separate
    assert protect_swaps("x[1:], x[:-1] = x[:-1], x[1:]") == "x[1:], x[:-1] = x[:-1], x[1:]"


def test_pre_entry_masks_stop_at_absence_a_cut_or_a_different_person():
    from services.local_models.subject_choice import same_entry

    mask = np.zeros((54, 96), np.uint8)
    mask[18:50, 16:35] = 255
    other = np.roll(mask, 36, axis=1)
    person = np.full((54, 96, 3), (40, 122, 95), np.uint8)
    prompt = "person wearing a green coat"
    assert same_entry(mask, np.roll(mask, 3, axis=0), person, prompt)
    assert not same_entry(mask, np.zeros_like(mask), person, prompt)
    assert not same_entry(mask, other, person, prompt)
    assert not same_entry(mask, np.full_like(mask, 255), person, prompt)
    assert not same_entry(mask, mask, np.full_like(person, (135, 30, 14)), prompt)


def test_entry_history_covers_three_seconds_of_hd_proxies_with_bounded_storage():
    from services.local_models.subject_choice import entry_history

    assert entry_history(30, 540, 960) == 90
    assert entry_history(12, 432, 768) == 36
    assert 0 < entry_history(120, 960, 960) * 960 * 960 * 4 <= 192 << 20
