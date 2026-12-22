from videostudio.program_audition import aligned_windows, audition_request


def test_opt_in_directive_cannot_be_triggered_by_visible_copy_or_negative():
    assert audition_request("两版择优，给第一段做轻微推近。") == (2, "给第一段做轻微推近。")
    assert audition_request("多版择优。保留时间线")[0] == 3
    for brief in ("不要多版择优", "加上字幕「三版择优」", "保留三版", "把第三版放在开头"):
        assert audition_request(brief) == (1, brief)


def test_comparison_of_different_cut_lengths_contains_each_ending_at_normal_speed():
    a, b = aligned_windows(90, 63)
    assert a[0][0] == b[0][0] == 0
    assert a[-1][1] == 90 and b[-1][1] == 63
    assert all(abs((y - x) - (w - z)) < 1e-6 for (x, y), (z, w) in zip(a, b, strict=True))
    a, b = aligned_windows(8, 11)
    assert a[-1][1] == 8 and b[-1][1] == 11
    assert sum(y - x for x, y in a) == sum(y - x for x, y in b)


def test_duplicate_program_ignores_extra_read_only_mcp_calls_but_keeps_render_options():
    from dataclasses import replace

    from videostudio.program import execute
    from videostudio.program_audition import edit_key

    a = execute("edit('set_transition',shot=1,duration_s=0.6)", [{}, {}])
    b = execute("edit('set_transition',shot=1,duration_s=0.3)", [{}, {}])
    assert edit_key(a) != edit_key(b)
    assert edit_key(a) == edit_key(replace(a, shotcut_calls=["get_timeline", "set_transition"]))
    assert edit_key(a) != edit_key(replace(a, order=[2, 1]))
    assert edit_key(a) != edit_key(replace(a, clear=True))


def test_duel_uses_the_changed_transition_even_far_from_the_midpoint():
    from camcat.domain.shotcut import Blend, Plan
    from videostudio.program_audition import edit_events

    plan = Plan(actions=[Blend(shot=2, tool="set_transition", duration_s=0.8)])
    events = edit_events(plan, [10, 12, 68], 30)
    assert events == [21.6]
    for a, b in ((89.2, 89.55), (90, 90)):
        left, right = aligned_windows(a, b, events)
        for windows in (left, right):
            assert any(x < 21.6 < y for x, y in windows)
            assert all(i[1] <= j[0] for i, j in zip(windows, windows[1:], strict=False))


def test_near_edge_events_do_not_double_count_the_same_footage():
    from videostudio.reel_motion import viewing_windows

    for events in [[7.1], [32.7]]:
        windows = viewing_windows(40, events)
        assert all(i[1] <= j[0] for i, j in zip(windows, windows[1:], strict=False))
        assert any(i <= events[0] < j for i, j in windows)


def test_judge_controls_count_abstentions_separately_from_incorrect_choices():
    from scripts.benchmark_program_judge import outcome

    assert outcome("narrative", {"composition": "clean"}) == "abstain"
    assert outcome("rhythm", {"rhythm": "fault"}) == "wrong"
    assert outcome("composition", {"composition": "clean"}) == "correct"
    assert outcome("identical", {}) == "correct"
    assert outcome("identical", {"composition": "clean"}) == "wrong"


def test_motion_evidence_separates_a_frozen_cut_from_real_movement():
    import numpy as np
    from videostudio.program_audition import still_fraction

    shot = [np.full((48, 64, 3), i * 6, dtype=np.uint8) for i in range(20)]
    assert still_fraction(shot) == 0
    assert still_fraction([shot[0]] * 10 + [shot[15]] * 10) > 0.9
    assert still_fraction([shot[0]]) is None


def test_motion_guard_requires_real_time_instruction_and_large_stillness_gap():
    from videostudio.program_audition import moving_side

    assert moving_side("动作要连续流畅", 0.03, 0.92) == 0
    assert moving_side("Play in real time", 0.99, 0.03) == 1
    assert moving_side("动作要连续流畅，结尾定格五秒", 0.03, 0.92) is None
    assert moving_side("为两张产品照片配字幕", 0.03, 0.92) is None
    assert moving_side("标题写上「动作要连续流畅」", 0.03, 0.92) is None
    assert moving_side("动作要连续流畅", 0.62, 0.85) is None
    assert moving_side("动作要连续流畅", None, 0.99) is None


def test_measured_freeze_disqualifies_only_a_fully_sampled_film_but_keeps_raw_votes():
    from videostudio.program_audition import ProgramMatch
    from videostudio.reel_judge import Verdict

    same = Verdict(reason="", rhythm="tie", composition="tie", narrative="tie")
    match = ProgramMatch(a="moving", b="still", forward=same, reverse=same, stills=(0.02, 0.91))
    resolved = match.resolve_motion("动作要连续流畅", 9)
    assert match.motion_guard is None
    assert not resolved.votes() and resolved.decisions() == {"rhythm": "moving"}
    stable = ProgramMatch(
        a="moving",
        b="still",
        stills=(0.02, 0.91),
        forward=same.model_copy(update={"rhythm": "second"}),
        reverse=same.model_copy(update={"rhythm": "first"}),
    )
    guarded = stable.resolve_motion("动作要连续流畅", 9)
    assert guarded.votes() == {"rhythm": "still"}
    assert guarded.decisions() == {"rhythm": "moving"}
    assert stable.resolve_motion("动作要连续流畅", 24) == stable
    assert match.resolve_motion("动作要连续流畅", 2) == match


def test_anchor_excerpts_are_chronological_and_cover_both_ends_of_a_real_time_sample():
    from videostudio.program_audition import anchor_ranges

    first, middle, end = anchor_ranges(54)
    assert first.start == 0
    assert first.stop <= middle.start <= 27 < middle.stop <= end.start
    assert end.stop == 54
    a, b, c = anchor_ranges(1)
    assert list(a) == list(b) == list(c) == [0]


def test_measured_dissolve_leaves_order_and_quoted_copy_in_the_picture_review():
    from videostudio.code_run import visual_goal

    brief = "先看到雪地，再到河边，两个镜头之间加一段自然叠化，叠化时长由你决定，保留镜头顺序。"
    assert "叠化" in visual_goal(brief)
    goal = visual_goal(brief, verified_dissolve=True)
    assert "叠化" not in goal and "雪地" in goal and "河边" in goal and "保留镜头顺序" in goal
    assert "「叠化」" in visual_goal(
        "保留标题「叠化」，自然叠化到下一个镜头。", verified_dissolve=True
    )


def test_creative_direction_varies_only_unconstrained_dissolves():
    from videostudio.program_audition import direction

    suggestions = [direction("自然叠化，时长由你决定。", i) for i in range(3)]
    assert all("叠化" in text for text in suggestions)
    assert len(set(suggestions)) == 3
    assert "叠化" not in direction("在两段之间加0.3秒叠化。", 1)
    assert "叠化" not in direction("加字幕「叠化」", 1)
    assert "叠化" not in direction("不要叠化", 1)
