"""Bounds must hold as the number of scenes grows, including ragged final groups."""

import pytest
from videostudio.critic import Card, Note, context, plan, search_memory
from videostudio.critic_scan import excerpt, parse_srt, picks


def test_hour_and_tail_have_a_single_root_and_bounded_fanout():
    levels = plan(121)
    assert [len(layer) for layer in levels] == [13, 2, 1]
    for layer in levels:
        assert max(map(len, layer)) <= 10
        assert [i for group in layer for i in group] == list(range(layer[-1][-1] + 1))
    assert plan(1) == []


def test_recall_uses_matching_scene_time_and_never_copies_a_whole_script():
    cards = [
        Card(
            start=i * 30,
            end=i * 30 + 30,
            note=Note(summary="出发" if i != 1 else "海龟游向水面", issue="ok", focus=0, query=""),
            key=str(i),
            level=0,
        )
        for i in range(19)
    ]
    assert search_memory(cards, "海龟")[0].start == 30
    assert not search_memory(cards, "不存在")
    assert len(search_memory(cards, "出发")) <= 5
    assert len(context("目标" * 5000, cards[:10], "词" * 30000)) <= 6000
    with pytest.raises(ValueError):
        context("brief", cards, "")


def test_focus_samples_edges_and_activity_and_limits_the_replay():
    frames = picks(60, [17, 21, 37])
    assert len(frames) == 12
    assert frames == sorted(set(frames))
    assert {0, 17, 21, 37, 59} <= set(frames)
    assert picks(1, []) == [0]
    assert excerpt(1, 9, 3) == (0, 3)
    for center in (-1, 20, float("nan")):
        with pytest.raises(ValueError):
            excerpt(center, 5, 20)
    with pytest.raises(ValueError):
        excerpt(2, 30, 60)


def test_caption_can_straddle_scene_boundary():
    assert parse_srt("1\r\n00:00:29,750 --> 00:00:32,000\r\nSea\r\nturtle\r\n") == [
        (29.75, 32, "Sea turtle")
    ]
    with pytest.raises(ValueError):
        parse_srt("1\n00:01:35,000 --> 00:00:34,800\nwrong")


def test_repeat_includes_a_still_lead_in_but_excludes_static_backgrounds():
    import numpy as np
    from videostudio.critic_scan import repeats

    still = np.zeros((9, 16), np.uint8)
    prefix = [still] * 90
    action = [np.eye(9, 16, k=i, dtype=np.uint8) * 220 for i in range(12)]
    assert not repeats(prefix)
    hits = repeats(prefix + action + [still + 60] * 80 + [still] * 4 + action)
    assert (hits[0].first, hits[0].second, hits[0].seconds) == (43, 91, 8)


def test_only_confirmed_faults_can_trigger_code_regeneration():
    from videostudio.code_run import film_correction
    from videostudio.critic import Finding, Verdict

    finding = Finding(
        tool="compare_clips",
        issue="repeat",
        windows=[(10, 16), (95, 101)],
        query="",
        verdict=Verdict(status="uncertain", reason="镜头相似", suggestion="换镜"),
    )
    assert not film_correction([finding])
    error = finding.model_copy(
        update={"verdict": finding.verdict.model_copy(update={"status": "confirmed"})}
    )
    correction = film_correction([finding, error])
    assert "95" in correction and "换镜" in correction


def test_black_section_between_two_shots_is_queued_even_across_a_chapter_boundary():
    import numpy as np
    from videostudio.critic_scan import dark_intervals

    dark = np.zeros((9, 16), np.uint8)
    light = dark + 95
    assert dark_intervals([dark] * 6 + [light] * 591 + [dark] * 7 + [light] * 5 + [dark] * 5) == [
        (298.5, 302)
    ]
    assert not dark_intervals([light, dark, light])


def test_replay_moves_inside_a_repeat_instead_of_only_comparing_an_intro():
    from videostudio.critic import repeat_windows
    from videostudio.critic_scan import Match

    assert repeat_windows(Match(first=8, second=148, seconds=20)) == [(15, 21), (155, 161)]


def test_generated_timecodes_cannot_override_measured_intervals():
    from videostudio.code_run import film_correction
    from videostudio.critic import Finding, Verdict, anchor

    note = Note(summary="视频在2.5秒处出现黑屏", focus=2.5, query="黑屏", issue="continuity")
    fixed = anchor(note, 0, 30, [(28.5, 32)])
    assert "2.5秒" not in fixed.summary and 28.5 <= fixed.focus < 30
    error = Finding(
        tool="get_video_clip",
        windows=[(26.5, 32.5)],
        observed=[(28.5, 32)],
        issue="unclear",
        query="black interval",
        verdict=Verdict(status="confirmed", reason="在2.5秒处发生黑屏", suggestion="请修复"),
    )
    correction = film_correction([error])
    assert "28.5" in correction and "2.5秒" not in correction


def test_same_location_is_replayed_once_even_when_model_and_detector_agree():
    from videostudio.critic import anchor

    note = Note(summary="画面在 0:02 切到黑帧。", focus=2, query="", issue="continuity")
    grounded = anchor(note, 0, 600, [(298.5, 302)])
    assert "0:02" not in grounded.summary
    assert 298.5 <= grounded.focus <= 302


@pytest.mark.parametrize("span", ["2.0秒至3.5秒", "26.5-32.5秒"])
def test_text_drops_clip_clock_ranges_without_losing_the_observation(span):
    from videostudio.critic import Verdict

    result = Verdict(status="confirmed", reason=f"视频在{span}之间有黑屏。", suggestion="")
    assert result.reason == "视频在该处有黑屏。"


def test_agent_receives_source_times_instead_of_the_comparison_layout():
    from videostudio.code_run import film_correction
    from videostudio.critic import Finding, Verdict

    error = Finding(
        tool="compare_clips",
        issue="repeat",
        query="",
        windows=[(17, 23), (66, 72)],
        observed=[(14, 26), (63, 75)],
        verdict=Verdict(status="confirmed", reason="视频上下分屏重复", suggestion="删除下方画面"),
    )
    task = film_correction([error])
    assert "分屏" not in task and "下方" not in task
    assert "14" in task and "63" in task and "75" in task
