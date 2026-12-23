"""Source recovery, blind cut review and transactional sequence repairs."""

from videostudio.narrated import Evidence, Reel, Visual, Word
from videostudio.reel_plan import Beat, Story
from videostudio.reel_review import Advice


def scene():
    r = Reel(brief="Edit in chronological order.", voice="a.wav", pictures=["a.mp4"], fps=25)
    d = Evidence(
        duration=20,
        words=[Word(text=f"Pick flower {i}", at=4 * i, end=4 * i + 3) for i in range(5)],
        visuals=[
            Visual(
                path="a.mp4",
                width=1280,
                height=720,
                seconds=5,
                offset=8 * i,
                description="flowers",
                text="",
            )
            for i in range(1, 37)
        ],
        sounds={},
    )
    s = Story(
        beats=[
            Beat(first_word=i, title="Story", asset=a, layout="full", sound=0)
            for i, a in enumerate([1, 4, 2, 3, 5], 1)
        ]
    )
    return r, d, s


def correction(i, a):
    return Advice(shot=i, issue="mismatch", replacement=a, reason="Flower")


def test_search_keeps_unseen_tails_and_broadens_beyond_neighbours():
    from videostudio.reel_recall import search_rounds, unexamined

    _, d, _ = scene()
    pool = unexamined([], 120, 25, [d.visuals[0].model_copy(update=dict(offset=1.5, seconds=2))])
    assert any(w.start == 3.52 and w.end == 5.8 for w in pool)
    rounds = search_rounds(pool, (33, 50))
    assert len(rounds) > 1 and all(32 < (w.start + w.end) / 2 < 51 for w in rounds[0])
    assert any(w.start > 80 for w in rounds[1])
    assert len(set(w.start for g in rounds for w in g)) == sum(map(len, rounds)) <= 24


def test_actions_require_real_spoken_evidence_but_no_title_match_or_free_first_pass_slot():
    from videostudio.reel_recall import Gap, grounded_gaps

    _, d, s = scene()
    s.bridges[3] = 150

    def gap(i, phrase, a=0):
        return Gap(shot=i, quote=phrase, asset=a, reason="Check")

    valid = gap(2, "Pick flower")
    assert grounded_gaps(
        s,
        d,
        [gap(1, "Drop flower"), valid, gap(3, "flower"), gap(4, "flower", 37), gap(5, "flower", 5)],
    ) == [valid]
    assert not grounded_gaps(s, d, [valid, gap(2, "flower", 3)])


def test_batch_preserves_unrelated_takes_and_rejects_partial_fixes():
    from videostudio.reel_passage import groups, recut

    r, d, s = scene()
    s.source_frames[1] = 2
    fixes = [correction(4, 4), correction(2, 2), correction(3, 3)]
    assert [[x.shot for x in g] for g in groups(s, fixes)] == [[2, 3, 4]]
    candidate = recut(r, d, s, fixes)
    assert [b.asset for b in candidate.beats] == [1, 2, 3, 4, 5]
    assert candidate.source_frames == {1: 2}
    assert recut(r, d, s, [correction(2, 2), correction(3, 3)]) is None
    assert recut(r, d, s, [correction(2, 2), correction(4, 4)]) is None
    assert recut(r, d, candidate, [correction(2, 3), correction(3, 2)]) is None
    s.bridges[3] = 150
    assert not groups(s, fixes) and recut(r, d, s, fixes) is None


def test_one_regressed_shot_or_an_order_effect_vetoes_a_group():
    from videostudio.reel_passage import PassageVote, agree

    def vote(choice, first, second):
        return PassageVote(better=choice, reason="moves", first_wins=first, second_wins=second)

    a = vote("second", [], [2, 3])
    b = vote("first", [2, 3], [])
    assert agree([a, b], [2, 3])
    assert not agree([a, a], [2, 3])
    assert not agree([a, vote("first", [2], [3])], [2, 3])
    assert not agree([a, vote("first", [1], [])], [2, 3])
    assert not agree([a, vote("first", [], [])], [2, 3])


def test_pace_vote_requires_independent_local_support_in_both_orders():
    from videostudio.reel_judge import CutCheck, Match, Verdict
    from videostudio.reel_review import Vote

    f = Verdict(reason="movement", rhythm="second", composition="first", narrative="tie")
    b = Verdict(reason="movement", rhythm="first", composition="second", narrative="tie")
    m = Match(a="long", b="short", forward=f, reverse=b)
    check = CutCheck(
        window=(1, 5),
        forward=Vote(better="second", reason="motion"),
        reverse=Vote(better="tie", reason="unclear"),
    )
    assert m.votes() == {"rhythm": "short", "composition": "long"}
    assert m.model_copy(update={"cut_check": check}).votes() == {"composition": "long"}
    ok = check.model_copy(update={"reverse": Vote(better="first", reason="motion")})
    assert m.model_copy(update={"cut_check": ok}).votes() == m.votes()


def test_learn_viewer_weights_without_learning_the_cut_name_and_keep_technical_vetoes():
    import pytest
    from videostudio.reel_judge import Match, Metrics, Verdict, rank
    from videostudio.reel_preferences import fit

    a = Verdict(reason="moves", rhythm="first", composition="tie", narrative="second")
    b = Verdict(reason="slower", rhythm="second", composition="tie", narrative="first")
    m = Match(a="fast", b="slow", forward=a, reverse=b)
    films = [
        dict(
            id="one", edits={"fast": {}, "slow": {}}, matches=[dict(a=m.a, b=m.b, votes=m.votes())]
        )
    ]
    choices = {"one": dict(votes={"fast": 0, "slow": 3})}
    profile = fit(films, choices)
    assert profile.narrative > profile.rhythm and profile.decisions == 3
    metrics = {"fast": Metrics(cuts=17), "slow": Metrics(cuts=8)}
    assert rank(metrics, [m]).selected == "fast"
    assert rank(metrics, [m], profile).selected == "slow"
    metrics["slow"] = Metrics(cuts=8, black_seconds=2)
    assert rank(metrics, [m], profile).selected == "fast"
    with pytest.raises(ValueError):
        fit(films, {"one": dict(votes={"fast": 0, "slow": 0})})


def test_blind_annotation_of_an_extra_cut_prioritises_unseen_action():
    from videostudio.reel_judge import cut_window
    from videostudio.reel_plan import Insert, compile_story

    r, d, s = scene()
    original = compile_story(r, d, s)
    s.inserts[1] = Insert(at=50, asset=6)
    s.inserts[4] = Insert(at=350, asset=7)
    timed = compile_story(r, d, s)
    assert cut_window(timed, timed, []) is None
    assert cut_window(original, timed, [(0, 4)]) == cut_window(timed, original, [(0, 4)])
    a, b = cut_window(original, timed, [(0, 4)])
    assert a < 14 < b and a > 9


def test_recover_both_sides_of_an_inversion_only_with_an_ordered_brief():
    from videostudio.reel_passage import inverted

    r, d, s = scene()
    assert [(x.shot, x.replacement) for x in inverted(r, d, s)] == [(2, 2), (3, 3), (4, 4)]
    assert not inverted(r.model_copy(update=dict(brief="allow flashbacks")), d, s)
    s.bridges[3] = 150
    assert not inverted(r, d, s)


def test_narrative_recheck_targets_only_the_contested_tail():
    from videostudio.reel_arc import Anchor
    from videostudio.reel_judge import cutaway
    from videostudio.reel_plan import Insert

    r, d, a = scene()
    b = a.model_copy(update={"inserts": {2: Insert(at=150, asset=7)}})
    cue = Anchor(shot=2, focus="Pick flower", assets=[4], stage="action")
    assert cutaway(r, d, a, b, [cue]) == (cue, (6.0, 8.0))
    assert cutaway(r, d, b, a, [cue]) == (cue, (6.0, 8.0))
    assert cutaway(r, d, a, b, [cue.model_copy(update={"assets": [4, 7]})]) is None


def test_earlier_recovered_take_can_reanchor_its_preceding_neighbour():
    from videostudio.reel_recall import companion_pool

    r, d, s = scene()
    beats = [
        b.model_copy(update=dict(asset=i)) for i, b in zip([3, 4, 6, 7, 8], s.beats, strict=True)
    ]
    s = s.model_copy(update={"beats": beats})
    assert companion_pool(r, d, s, correction(2, 2)) == (1, [1])
    assert companion_pool(r, d, s, correction(3, 5)) is None
    assert companion_pool(r, d, s, correction(4, 10)) == (5, list(range(11, 37)))
    s.bridges[1] = 12
    assert companion_pool(r, d, s, correction(2, 2)) is None


def test_position_bias_needs_an_independent_read_and_consistent_losses_are_final():
    from videostudio.reel_passage import PassageVote, should_isolate

    choose_top = PassageVote(better="first", first_wins=[3], second_wins=[], reason="moves")
    choose_bottom = PassageVote(better="second", first_wins=[], second_wins=[3], reason="moves")
    assert should_isolate([choose_top, choose_top], [2, 3])
    assert not should_isolate([choose_top, choose_bottom], [2, 3])
    assert not should_isolate([choose_bottom, choose_top], [2, 3])
    mixed = choose_top.model_copy(update={"second_wins": [3], "first_wins": [2]})
    assert not should_isolate([choose_top, mixed], [2, 3])


def test_fault_injection_only_rotates_distinct_unprotected_neighbours():
    import pytest

    from scripts.benchmark_reel_repairs import rotate

    r, d, s = scene()
    changed = rotate(r, d, s, 2, 3)
    assert [b.asset for b in changed.beats] == [1, 2, 3, 4, 5]
    assert s.beats[1].asset == 4
    with pytest.raises(ValueError):
        rotate(r, d, s, 4, 3)
    s.bridges[3] = 150
    with pytest.raises(ValueError):
        rotate(r, d, s, 2, 2)


def test_focus_cannot_add_subjects_or_switch_rows():
    from videostudio.reel_recall import Gap, Missing, queries

    gaps = [
        Gap(shot=2, quote="close look at a yellow bird", asset=0, reason="no bird"),
        Gap(shot=3, quote="spread the wings", asset=0, reason="wings folded"),
    ]
    assert queries(
        gaps,
        [
            Missing(shot=2, subject="yellow bird"),
            Missing(shot=3, subject="yellow bird"),
            Missing(shot=4, subject="fly"),
        ],
    ) == {2: "yellow bird", 3: "spread the wings"}


def test_cross_encoder_requires_a_clear_win_and_protects_each_neighbour():
    from videostudio.reel_alignment import Relevance, supports_passage

    win = Relevance(first=0.06, second=0.92)
    loss = Relevance(first=0.84, second=0.13)
    weak = Relevance(first=0.11, second=0.16)
    assert win.winner() == "second" and loss.winner() == "first" and weak.winner() == "tie"
    assert supports_passage([win, win])
    assert not supports_passage([win, loss])
    assert not supports_passage([weak, weak])
    assert not supports_passage([win, Relevance(first=0.58, second=0.43)])


def test_long_benchmark_separates_new_sources_and_untouched_holdouts():
    from scripts.benchmark_reel_sequences import cases_for

    cases = cases_for("long")
    assert len({x["id"] for x in cases}) == 8
    assert [x["id"] for x in cases if x.get("split") == "holdout"] == ["band", "dive"]
    assert all(x["source"].startswith("https://") and x["credit"] for x in cases)
    for case in cases_for("field"):
        ranges = [s["source"] for s in case["steps"]]
        assert all(a < b for a, b in ranges)
        assert all(a[1] <= b[0] for a, b in zip(ranges, ranges[1:], strict=False))


def test_trim_only_a_sustained_loss_of_visibility_and_keep_playback_natural():
    from videostudio.reel_alignment import visible_window

    high = [0.78, 0.82, 0.71, 0.74, 0.55, 0.5]
    full = high + [0.01, 0.01, 0.02, 0.01]
    assert visible_window(full, 100, 100, 25) == (0, 60)
    assert visible_window(full[::-1], 100, 100, 25) == (40, 100)
    assert visible_window(full, 100, 180, 25) is None
    assert visible_window([0.7] * 9 + [0.01], 100, 100, 25) is None
    assert visible_window([0.8] * 4 + [0.01] * 2 + [0.8] * 4, 100, 100, 25) is None
    assert visible_window([0.04] * 6 + [0.01] * 4, 100, 100, 25) is None
