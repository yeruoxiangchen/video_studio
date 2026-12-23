"""Long-range cues must guide the edit without turning predicted captions into votes."""

from videostudio.narrated import Evidence, Reel, Visual, Word
from videostudio.reel_plan import Beat, Insert, Story


def example():
    r = Reel(
        brief="Show a process in chronological order.", voice="a.wav", pictures=["a.mp4"], fps=25
    )
    d = Evidence(
        duration=36,
        words=[Word(text=f"Line {i}", at=4 * i, end=4 * i + 3) for i in range(9)],
        visuals=[
            Visual(
                path="a.mp4",
                width=1280,
                height=720,
                seconds=5,
                offset=8 * i,
                description="step",
                text="",
            )
            for i in range(1, 11)
        ],
        sounds={},
    )
    s = Story(
        beats=[
            Beat(first_word=i, title="title", asset=i, layout="full", sound=0) for i in range(1, 10)
        ]
    )
    return r, d, s


def test_retain_only_grounded_unambiguous_spoken_moments():
    from videostudio.reel_arc import Anchor, clean_arc

    _, d, s = example()

    def cue(i, assets):
        return Anchor(shot=i, focus="  make dough  ", stage="action", assets=assets)

    s.bridges[5] = 400
    s.beats[6] = s.beats[6].model_copy(update={"asset": 0})
    suggestions = [
        cue(8, [8]),
        cue(2, [0, 3, 3, 11]),
        cue(5, [2]),
        cue(7, [3]),
        cue(33, [1]),
        cue(3, [0]),
        cue(8, [9]),
    ]
    assert clean_arc(s, d, suggestions) == [
        Anchor(shot=2, focus="make dough", stage="action", assets=[3])
    ]


def test_a_later_reveal_is_saved_and_an_unproposed_action_can_enter_the_beam():
    from videostudio.reel_arc import Anchor
    from videostudio.reel_options import cast_shots

    r, d, s = example()
    reveal = Anchor(shot=9, focus="finished boat", stage="payoff", assets=[9])
    build = Anchor(shot=4, focus="attach sail", stage="action", assets=[4])
    s.beats[3] = s.beats[3].model_copy(update={"asset": 9})
    r = r.model_copy(update={"brief": "From timber to boat. Show the result at the end."})
    assert cast_shots(r, d, s, {}, False, [build, reveal]) == list(range(1, 10))
    assert cast_shots(r, d, s, {}, False, [])[3] == 9


def test_recut_does_not_use_the_payoff_as_an_early_accent_insert():
    from videostudio.reel_arc import Anchor
    from videostudio.reel_options import Coverage, alternative

    r, d, s = example()
    r = r.model_copy(update={"brief": "Keep the outcome for last"})
    cue = Anchor(shot=9, focus="finished boat", stage="payoff", assets=[10])
    sheet = {2: Coverage(shot=2, preferred=2, alternative=10, link="continue")}
    result = alternative(r, d, s, sheet, [150], True, [cue])
    assert 2 not in result.inserts
    assert result.beats[-1].asset == 10


def test_disagreement_accounts_for_inserts_and_spends_rewatch_on_an_unseen_scene():
    from videostudio.reel_arc import Anchor, audit_arc, dispute

    r, d, s = example()
    cues = [Anchor(shot=i, focus="step", stage="action", assets=[i]) for i in [1, 3, 5, 6]]
    r = r.model_copy(update={"duration": 27})
    other = s.model_copy(deep=True)
    for i in (1, 3, 5, 6):
        other.beats[i - 1] = other.beats[i - 1].model_copy(update={"asset": 10})
    other.inserts.update({3: Insert(at=190, asset=3), 6: Insert(at=448, asset=6)})
    a = audit_arc(r, d, s, cues)
    b = audit_arc(r, d, other, cues)
    assert a == {1: 3.0, 3: 3.0, 5: 3.0, 6: 3.0}
    assert b == {1: 0, 3: 1.4, 5: 0, 6: 0.08}
    view = [(0, 4.5), (10, 15), (22.5, 27)]
    assert dispute(cues, a, b, [0, 3, 6, 9, 12, 15, 18, 21, 24, 27], view).shot == 6
    assert dispute(cues, a, a, [0, 3, 6, 9, 12, 15, 18, 21, 24, 27], view) is None


def test_local_viewing_order_must_agree_and_cannot_double_count_narrative():
    from videostudio.reel_judge import Match, Rewatch, Verdict
    from videostudio.reel_review import Vote

    def verdict(k):
        return Verdict(reason="evidence", rhythm="tie", composition="tie", narrative=k)

    yes = Vote(better="first", reason="visible")
    no = Vote(better="second", reason="visible")
    review = Rewatch(shot=2, window=(3.0, 5.0), forward=yes, reverse=yes)
    m = Match(
        a="first-cut",
        b="second-cut",
        forward=verdict("tie"),
        reverse=verdict("tie"),
        rewatch=review,
    )
    assert m.votes() == {}
    m = m.model_copy(update={"rewatch": review.model_copy(update={"reverse": no})})
    assert m.votes() == {"narrative": "first-cut"}
    m = m.model_copy(update={"forward": verdict("second"), "reverse": verdict("first")})
    assert m.votes() == {}


def test_same_predicted_take_does_not_remove_a_distinct_edit():
    from videostudio.reel_arc import Anchor
    from videostudio.reel_options import options

    r, d, s = example()
    s.beats[3] = s.beats[3].model_copy(update={"asset": 6})
    r = r.model_copy(update={"brief": "Follow the craft from start to finish."})
    arc = [Anchor(shot=4, focus="detail", stage="action", assets=[4])]
    cuts = options(r, d, s, {}, [], arc)
    assert cuts["flow"].beats[3].asset == 4
    # If both directed paths coincide, keep another viable, distinct interpretation.
    assert cuts["accent"].beats[3].asset == 6


def test_new_voice_uses_recorded_sentences_and_preserves_their_independent_times(tmp_path):
    import wave

    from scripts.benchmark_reel_sequences import join_read

    for i, n in enumerate([12000, 16000], 1):
        with wave.open(str(tmp_path / f"{i}.wav"), "wb") as f:
            f.setparams((1, 2, 8000, 0, "NONE", "NONE"))
            f.writeframes(bytes(n * 2))
    track = tmp_path / "joined.wav"
    spans = join_read(tmp_path, 2, track)
    assert spans == [(0, 1.5), (2, 4)]
    with wave.open(str(track), "rb") as f:
        assert f.getnframes() == 32000


def test_focus_must_quote_spoken_content_even_if_the_model_suggests_a_plausible_creature():
    from videostudio.reel_arc import spoken_focus

    assert not spoken_focus("A cougar in the snow", "The wolf population grew.")
    assert spoken_focus("Wolf population", "the WOLF population grew.")
    assert spoken_focus("切好配菜", "先 切 好，配 菜。")
    assert not spoken_focus("...", "Now we begin.")


def test_label_diagnostics_distinguish_pool_gaps_timing_and_which_version_was_chosen():
    from scripts.benchmark_reel_sequences import alignment_report

    cues = [dict(source=[n, n + 1]) for n in (0, 2, 4, 6, 8)]
    pool = [dict(offset=2.0, seconds=3.0), dict(offset=6.0, seconds=3.0)]

    def take(shown):
        return [{"shown": a, "aligned": b} for a, b in shown]

    cuts = {
        "original": take([(0, 0), (0, 0), (2, 0.49), (2, 1.5), (0, 0)]),
        "flow": take([(0, 0), (2, 1), (2, 1), (0, 0), (1, 1)]),
        "final": take([(0, 0), (0, 0), (2, 0.49), (2, 1.5), (1, 0.5)]),
    }
    result = alignment_report(cues, pool, cuts, "original")
    assert result["outcomes"] == ["outside", "unused", "mistimed", "aligned", "aligned"]
    assert result["best"] == 3 and result["selected"] == 1 and result["final"] == 2
    assert result["offered"] == 4


def test_verified_ballots_separate_ties_and_reject_mismatched_film():
    import pytest

    from scripts.benchmark_reel_votes import tally

    film = dict(
        id="one", ballot_id="video1", choice=dict(selected="flow"), edits=dict(original={}, flow={})
    )
    a = {"one": dict(order=["flow", "original"], choice="flow", letter="A", ballot_id="video1")}
    b = {"one": dict(order=["original", "flow"], choice=None, letter=None, ballot_id="video1")}
    t = tally([film], [a, b])
    assert t["decisions"] == 1 and t["agreements"] == 1 and t["ties"] == 1
    assert t["films"]["one"]["votes"] == {"original": 0, "flow": 1}
    with pytest.raises(ValueError):
        tally([film], [{"one": dict(a["one"], letter="B")}])
    with pytest.raises(ValueError):
        tally([film], [{"one": dict(a["one"], ballot_id="different")}])
    with pytest.raises(ValueError):
        tally([film], [{"one": dict(b["one"], order=["flow", "flow"])}])


def test_ordered_film_uses_only_agreements_shared_by_every_longest_chain():
    from videostudio.reel_arc import stable_chain

    # Both 18 and 12 would give equally plausible timelines. Neither is a safe lock.
    assert stable_chain({1: 4.0, 3: 18.0, 4: 12.0, 8: 25.0, 9: 29.0}) == {1, 8, 9}
    assert stable_chain({1: 2.0, 2: 3.0}) == set()
    assert stable_chain({1: 2.0, 3: 22.0, 4: 4.0, 5: 5.0, 7: 6.0}) == {1, 4, 5, 7}


def test_correct_a_false_visual_match_only_with_neighbouring_step_agreements():
    from videostudio.reel_arc import Anchor
    from videostudio.reel_options import Coverage, align_actions

    r, d, s = example()
    cues = [
        Anchor(shot=i, focus="fold corner", stage="action", assets=ids)
        for i, ids in [(1, [1]), (2, [4, 8]), (3, [4, 7]), (4, [4]), (5, [5])]
    ]
    sheet = {i: Coverage(shot=i, preferred=i, alternative=0, link="continue") for i in (1, 3, 4, 5)}
    adjusted = align_actions(r, d, s, sheet, cues)
    assert {c.shot: c.assets for c in adjusted} == {1: [1], 3: [3], 4: [4], 5: [5]}
    assert (
        align_actions(r.model_copy(update={"brief": "Use flashbacks"}), d, s, sheet, cues) == cues
    )
    assert align_actions(r, d, s, {}, cues) == cues


def test_embedded_caption_requires_persistent_strokes_not_a_flash_or_corner_logo():
    import cv2
    import numpy as np
    from videostudio.reel_scan import profile

    blank = np.zeros((288, 512, 3), dtype=np.uint8)

    def frame(x, y, text="Keeping the folds together"):
        return cv2.putText(
            blank.copy(), text, (x, y), cv2.FONT_HERSHEY_SIMPLEX, 0.53, (240, 240, 240), 1
        )

    bottom = frame(90, 242)
    top = frame(90, 43)
    logo = frame(4, 248, "TV")
    assert profile([blank, bottom, blank]).caption_band == "none"
    assert profile([bottom, bottom]).caption_band == "bottom"
    assert profile([top, top]).caption_band == "top"
    assert profile([logo, logo]).caption_band == "none"


def test_embedded_subtitle_on_insert_moves_whole_headline_without_touching_sound():
    from videostudio.reel_plan import compile_story
    from videostudio.reel_scan import Profile

    r, d, s = example()
    r = r.model_copy(update={"width": 960, "height": 540})
    s.beats[0] = s.beats[0].model_copy(update={"layout": "cinema"})
    s.inserts[1] = Insert(at=45, asset=10)
    raw = compile_story(r, d, s)
    p = Profile(
        motion=0,
        direction=0,
        dark=0,
        light=0.4,
        focus_x=0.5,
        focus_y=0.5,
        faces=0,
        top=0.25,
        bottom=0.27,
        caption_band="bottom",
    )
    d.visuals[-1] = d.visuals[-1].model_copy(update={"profile": p})
    assert compile_story(r, d, s) == raw
    d.visuals[-1] = d.visuals[-1].model_copy(update={"text": "Fold along the dotted line"})
    fixed = compile_story(r, d, s)
    d.visuals[-1] = d.visuals[-1].model_copy(update={"profile": None})
    raw = compile_story(r, d, s)
    assert next(x for x in raw.layers if x.id == "shot1_title").rect[1] > 0.6
    assert next(x for x in fixed.layers if x.id == "shot1_title").rect[1] < 0.2
    assert raw.audio == fixed.audio and raw.edl()["video_items"] == fixed.edl()["video_items"]


def test_agreed_position_limits_neighbours_but_does_not_override_a_valid_action():
    from videostudio.reel_arc import Anchor
    from videostudio.reel_options import Coverage, align_actions

    r, d, s = example()
    sheet = {i: Coverage(shot=i, preferred=i, alternative=0, link="continue") for i in (1, 3, 5)}
    cues = [Anchor(shot=3, focus="add water", stage="action", assets=[4, 5])]
    assert align_actions(r, d, s, sheet, cues)[0].assets == [4]


def test_replacement_continues_into_the_next_head_until_its_insert_only():
    from videostudio.reel import continue_replacement
    from videostudio.reel_plan import compile_story

    r, d, s = example()
    s.beats[1] = s.beats[1].model_copy(update={"asset": 3})
    s.inserts[3] = Insert(at=250, asset=10, source_frame=5)
    s.source_frames[6] = 10
    d.visuals[2] = d.visuals[2].model_copy(update={"seconds": 6})
    fixed = continue_replacement(r, d, s, 2)
    assert fixed.source_frames == {3: 100, 6: 10}
    assert fixed.inserts == s.inserts
    before, after = [compile_story(r, d, take) for take in (s, fixed)]
    assert before.audio == after.audio
    assert [u.id for u, v in zip(before.layers, after.layers, strict=True) if u != v] == [
        "shot3_media"
    ]
    assert not s.source_frames.get(3)
    assert continue_replacement(r, d, s, 3).source_frames == {3: 100, 6: 10}


def test_replacement_cannot_replay_an_adjacent_short_source_or_move_unrelated_shots():
    from videostudio.reel import continue_replacement

    r, d, s = example()
    s.beats[1] = s.beats[1].model_copy(update={"asset": 3})
    assert continue_replacement(r, d, s, 2) is None
    assert continue_replacement(r, d, s, 3) is None
    assert continue_replacement(r, d, s, 1) == s
    s.inserts[2] = Insert(at=150, asset=8)
    assert continue_replacement(r, d, s, 3) == s


def test_one_remaining_edit_cannot_count_as_a_blind_preference():
    import pytest

    from scripts.benchmark_reel_votes import tally

    film = dict(
        id="same", ballot_id="cut", choice=dict(selected="original"), edits=dict(original={})
    )
    pick = dict(order=["original"], choice="original", letter="A", ballot_id="cut")
    with pytest.raises(ValueError, match="两版"):
        tally([film], [{"same": pick}])
