"""Policy and timeline invariants for autonomous film direction."""

import pytest


@pytest.mark.parametrize(
    ("text", "active"),
    [
        ("自动创作一条关于雨后清晨的短片", True),
        ("制作一条10秒的横屏视频，包含三个镜头", True),
        ("生成一个12秒的视频", True),
        ("帮我剪一部旅行短片", True),
        ("自动优化成片，第二个镜头要有白色花朵。", True),
        ("给视频加字幕「自动创作一条关于猫的短片」", False),
        ("只检查成片，不要自动修复", False),
        ("不要自动创作，先给我想法", False),
        ("把第一个镜头裁短两秒", False),
        ("生成一段2秒横屏视频，一朵小花", False),
    ],
)
def test_direction_is_scoped(text, active):
    from camcat.agent.direction import direct_request

    assert direct_request(text) is active


def test_explicit_limits_override_the_model():
    from camcat.agent.direction import Policy

    p = Policy.read("自动创作一条8秒短片，只用上传的素材，不要配乐，不要字幕，不要导出。")
    assert not p.library and not p.generate and not p.music and not p.captions
    assert p.total_us == 8_000_000 and not p.export
    q = Policy.read("自动创作，总时长4秒，禁止生成，使用素材库。")
    assert not q.generate and q.library and q.export
    assert Policy.read("自动创作，禁止使用素材库，生成新画面").generate
    assert not Policy.read("自动创作，禁止使用素材库，生成新画面").library


def test_duration_budget_is_exact_including_fractional_rates():
    from camcat.agent.direction import durations

    result = durations([3, 4, 3], 7_000_000, 30, 1)
    assert sum(result) == 7_000_000
    assert result == [2_100_000, 2_800_000, 2_100_000]
    parts = durations([1, 1, 1], 6_000_000, 30_000, 1001)
    assert sum(parts) == 6_006_000
    assert all(s > 0 for s in parts)
    with pytest.raises(ValueError):
        durations([1, 1], 50_000, 30, 1)


def test_director_cannot_trade_one_bug_for_another_or_leave_target_unresolved():
    from videostudio.quality import Finding, improves

    a = Finding(
        kind="narrative", shot=1, segment_id="a", start_s=0, end_s=2, evidence="开头顺序错误"
    )
    b = a.model_copy(update={"kind": "pacing", "segment_id": "b"})
    c = a.model_copy(update={"kind": "silent_audio"})
    assert improves([a, b], [b], target="a")
    assert not improves([a, b], [b], target="b")
    assert not improves([a, b], [c], target="a")


def test_ratio_respects_each_replacement_and_user_footage():
    from camcat.agent.direction import within_budget

    assert within_budget(["user_upload", "licensed_library"], [3, 1], True, 0.25)
    assert not within_budget(["user_upload", "licensed_library"], [2, 2], True, 0.25)
    assert not within_budget(["generated_video", "generated_video"], [2, 2], True, 0.25)
    assert within_budget(["generated_video", "generated_video"], [2, 2], False, 0.25)
    assert not within_budget(["user_upload", "generated_video"], [1, 3], True, 0.25)


def test_film_read_requires_one_explicit_verdict_per_shot():
    from camcat.agent.direction import Screening

    item = {"shot": 1, "verdict": "matches", "evidence": "红花"}
    result = Screening.model_validate({"shots": [item, item], "notes": [], "story": "红花变白花"})
    with pytest.raises(ValueError):
        result.check_coverage(2)
    with pytest.raises(ValueError):
        result.check_coverage(1)


def test_audio_silence_is_measured_from_decoded_audio():
    import numpy as np
    from videostudio.sound import audio_metrics

    empty = audio_metrics(np.zeros(16000, dtype=np.float32))
    assert empty.silent and empty.peak_db <= -80
    voiced = audio_metrics(0.2 * np.sin(np.arange(16000) * 0.05))
    assert not voiced.silent and -15 < voiced.peak_db < -12


def test_rejected_drafts_do_not_enter_delivery_queue():
    from camcat.agent.graph import CamCatGraph

    state = {
        "film_plan": {"title": "海边的黄昏"},
        "cut_review": {"remaining": [{"kind": "visual_mismatch"}]},
        "query_text": "自动创作，然后导出视频。",
    }
    assert not CamCatGraph.will_export(state)
    state["cut_review"]["remaining"] = []
    state["query_text"] = "自动创作一条短片"
    assert CamCatGraph.will_export(state)
    state["query_text"] = "自动创作一条短片，只要预览，暂不导出"
    assert not CamCatGraph.will_export(state)
    state.pop("cut_review")
    state["query_text"] = "自动创作一条短片"
    assert not CamCatGraph.will_export(state)


def test_caption_revision_targets_only_named_caption():
    from videostudio.live import _caption_revision, eligible

    request = "把第一条字幕改为「花语」，保留其他镜头和配乐。"
    assert eligible(request)
    assert _caption_revision(request) == {"tool": "rewrite_caption", "index": 1, "text": "花语"}
    assert _caption_revision("请把第10句字幕换成“再见”，然后导出视频。")["index"] == 10
    assert _caption_revision("不要把第一条字幕改成「出发」。") is None
    assert _caption_revision("把第一条字幕改为「出发」，再删掉第二条。") is None
    assert _caption_revision("把第一条字幕改为「出发」，第二条改为「到达」。") is None


def test_source_exclusions_and_text_are_binding():
    from camcat.agent.direction import Policy
    from camcat.agent.errors import AgentInputError

    spec = Policy.read(
        "自动创作一段4秒的短片，字幕写「不要配乐」，加上配乐，不要调用模型生成画面。"
    )
    assert spec.music and spec.captions_required and not spec.generate
    assert not Policy.read("自动创作一条视频，不要加背景音乐，不要加字幕").music
    assert Policy.read("自动创作，完全使用我上传的视频").originals_only
    assert not Policy.read("自动创作，只使用已上传的素材").generate
    assert not Policy.read("自动创作，只用素材库，字幕写着「生成1秒视频」").generate
    with pytest.raises(AgentInputError):
        Policy.read("自动创作，13个镜头")


def test_one_shot_revision_does_not_authorize_swaps_or_text_changes():
    from camcat.agent.direction import Policy

    revision = Policy.read(
        "自动优化成片，只把第二个镜头的画面改为向日葵。请重新生成第二个镜头，禁止检索素材库，字幕与音乐保持原样。"
    )
    assert revision.focus == 2 and revision.regenerate and revision.lock_text
    assert revision.captions and revision.music
    assert Policy.read("自动创作，禁止检索素材库，字幕写「出发」，配乐舒缓。").captions
    assert not Policy.read("自动创作，不要转场、字幕和音乐").music
    assert not revision.library
    assert Policy.read("自动创作，第二个镜头生成海边日出。").focus is None
    assert not Policy.read("自动优化成片，第二个镜头不要重新生成").regenerate


def test_named_sources_override_model_suggestions():
    from camcat.agent.direction import Policy

    spec = Policy.read("自动创作一条短片，第一个镜头从素材库检索花苞，第二个镜头生成一朵花。")
    assert spec.sources == {1: "library", 2: "generate"}
    assert Policy.read("自动创作，第一个镜头不要生成，第二个镜头优先从素材库找。").sources == {}
    assert not spec.permits_replacement(
        ["licensed_library", "generated_video"], [1, 1], False, 1, "generated_video"
    )


def test_repair_budget_before_acquiring_new_footage():
    from camcat.agent.direction import Policy

    spec = Policy.read("自动创作，素材库画面占比不超过25%")
    origins = ["user_upload", "user_upload", "licensed_library"]
    durations = [2, 1, 1]
    assert spec.permits_replacement(origins, durations, True, 2, "generated_video")
    assert not spec.permits_replacement(origins, durations, True, 1, "generated_video")
    assert not spec.permits_replacement(origins, durations, True, 2, "licensed_library")
    assert spec.permits_replacement(origins, durations, True, 3, "user_upload")
