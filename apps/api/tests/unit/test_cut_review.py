"""Control-flow and acceptance conditions for the final-cut review."""

import pytest


@pytest.mark.parametrize(
    ("text", "repair", "shot"),
    [
        ("检查成片", False, None),
        ("请复检成片并自动修复，然后导出视频。", True, None),
        ("检查成片并修复，第二个镜头必须出现一朵白花。", True, 2),
        ("只检查成片，不要自动修复", False, None),
        ("检查成片，片尾画面需要看到海边。", False, "last"),
    ],
)
def test_review_scope(text, repair, shot):
    from camcat.agent.cut_review import review_request

    request = review_request(text)
    assert request is not None and request.repair is repair
    assert (request.target.shot if request.target else None) == shot


@pytest.mark.parametrize(
    "text",
    [
        "不要检查成片",
        "给视频加字幕「复检成片并自动修复」",
        "帮我生成视频",
        "先裁剪第1个镜头再检查成片",
        "检查成片并重新配音",
    ],
)
def test_other_requests_do_not_lose_their_edit_intent(text):
    from camcat.agent.cut_review import review_request

    assert review_request(text) is None


def test_reject_repair_that_trades_one_problem_for_another():
    from videostudio.quality import Finding, improves

    a = Finding(kind="duplicate_shot", segment_id="v", start_s=2, end_s=4, shot=2, evidence="重复")
    b = a.model_copy(update={"kind": "subtitle_face", "segment_id": "c"})
    c = a.model_copy(update={"kind": "visual_uncertain"})
    assert improves([a, b], [b])
    assert not improves([a, b], [c])
    assert not improves([a], [a])


def test_replacement_must_also_match_the_requested_subject():
    from videostudio.quality import Finding, improves

    repeated = Finding(
        kind="duplicate_shot", segment_id="v", start_s=2, end_s=4, shot=2, evidence="重复"
    )
    missing = repeated.model_copy(update={"kind": "visual_mismatch"})
    assert not improves([repeated, missing], [missing], target="v")
    assert improves([repeated, missing], [], target="v")


@pytest.mark.parametrize(
    ("state", "expected"),
    [
        ({"query_text": "加字幕并导出视频"}, True),
        ({"query_text": "只加入这段字幕"}, False),
        ({"generated_video_source": {"source_id": "a"}}, True),
        ({"query_text": "不要导出视频", "generated_video_source": {"source_id": "a"}}, False),
        ({"query_text": "导出视频", "defer_render": True}, False),
        ({"query_text": "导出视频", "intent": {"preview_only": True}}, False),
    ],
)
def test_automatic_preview_follows_agent_delivery(state, expected):
    from camcat.agent.graph import CamCatGraph

    assert CamCatGraph.will_export(state) == expected


def test_generated_scene_does_not_inherit_inferred_upload_requirement():
    from camcat.editing.requirements import delivery_constraints

    flags = {"use_all_sources": True}
    brief = "生成一段2秒横屏视频，一朵白花。不要字幕，导出视频。"
    constraints = delivery_constraints(brief, flags, standalone_generation=True)
    assert not constraints.use_all_sources
    assert constraints.subtitles == "forbid"
    assert delivery_constraints(brief, flags).use_all_sources
    assert delivery_constraints("使用全部原片", standalone_generation=True).use_all_sources


@pytest.mark.parametrize(("scale", "percent"), [(1.00124, 0.124), (0.97, -3.0), (1, 0)])
def test_motion_report_explains_scale_and_displacement_in_frame_units(scale, percent):
    import json

    from services.local_models.camera_motion import with_background_evidence

    data = {
        "working_width": 384,
        "working_height": 216,
        "scale_change": scale,
        "valid_pairs": 1,
        "total_pairs": 1,
        "steps": [{"center_dx": 0.0001, "center_dy": -0.001, "scale": scale, "inlier_fraction": 1}],
    }
    evidence = with_background_evidence([{"role": "user", "content": []}], [data])
    motion = json.loads(evidence[-1]["content"][-1]["text"])["measured_background_motion"][0]
    assert motion["scale_change_pct"] == pytest.approx(percent)
    assert motion["steps"][0]["center_shift_px"] == [0.04, -0.22]
    assert data["scale_change"] == scale
    data.update(scale_change=None, valid_pairs=0, steps=[])
    evidence = with_background_evidence([{"role": "user", "content": []}], [data])
    assert (
        json.loads(evidence[-1]["content"][-1]["text"])["measured_background_motion"][0][
            "scale_change_pct"
        ]
        is None
    )
