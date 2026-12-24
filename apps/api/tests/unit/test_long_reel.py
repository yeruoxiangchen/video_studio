"""Long narration must preserve time, chapter boundaries and the one shared mix."""

import pytest
from pydantic import ValidationError
from videostudio.narrated import Reel, Word


def recipe(**extra):
    return Reel(brief="Chronological documentary", voice="read.wav", pictures=["lake.mp4"], **extra)


def test_accept_long_voice_and_explicit_duration_but_respect_hourly_render_budget():
    assert recipe(duration=501.25).duration == 501.25
    assert recipe(fps=60, duration=3600).duration == 3600
    with pytest.raises(ValidationError):
        recipe(duration=3601)


def test_long_path_also_handles_a_sped_up_long_voice():
    from videostudio.long_audio import validate_duration

    assert validate_duration(recipe(duration=125), 230)
    assert validate_duration(recipe(duration=185), 140)
    assert not validate_duration(recipe(), 180)
    with pytest.raises(ValueError):
        validate_duration(recipe(duration=100), 230)
    with pytest.raises(ValueError):
        validate_duration(recipe(), 3601)


def test_long_transcript_is_covered_once_including_a_long_pause():
    from videostudio.long_audio import phrasing

    words = [
        Word(
            text=f"The {i}.",
            at=i * 0.7 + (22 if i > 500 else 0),
            end=i * 0.7 + 0.4 + (22 if i > 500 else 0),
        )
        for i in range(960)
    ]
    phrases = phrasing(words, 700, 25, 17500)
    assert 60 < len(phrases) <= 480
    assert phrases[0].start == 0 and phrases[-1].end == 17500
    assert all(
        a.end == b.start and b.end > b.start for a, b in zip(phrases, phrases[1:], strict=False)
    )
    assert max(s.end - s.start for s in phrases) <= 25 * 16
    assert sum(len(p.line.split()) for p in phrases) == 1920
    assert any(not p.line for p in phrases)


def test_an_hour_of_narration_keeps_shot_and_frame_budgets_bounded():
    from videostudio.long_audio import phrasing

    words = [Word(text="Yeah.", at=i * 0.5, end=i * 0.5 + 0.3) for i in range(7200)]
    plan = phrasing(words, 3600, 60, 216000)
    assert plan[-1].end == 216000 and 300 <= len(plan) <= 480
    assert sum(p.line.count("Yeah.") for p in plan) == 7200


def test_source_ranges_exclude_dark_transition_and_keep_final_short_take():
    from videostudio.long_source import ranges

    spans = ranges(0, 30, [(9, 11)])
    assert len(spans) == 3 and spans[0][0] == 0
    assert all(b <= 9 or a >= 11 for a, b in spans)
    assert ranges(30, 34, []) == [(30, 34)]


def test_path_selection_compares_whole_order_instead_of_greedy_reuse():
    from videostudio.long_plan import route

    costs = [{1: 0.8, 2: 0.7}, {2: 0.9, 3: 0.4}, {3: 0.95, 4: 0.3}]
    assert route(costs, True) == [1, 2, 3]
    assert route([{2: 1, 1: 0.9}, {2: 1, 3: 0.1}], True) == [1, 2]


def test_shot_renderer_respects_frame_grid_and_rejects_unsupported_animation():
    from videostudio.composition import Composition, Layer, Sound
    from videostudio.long_render import groups

    clip = Layer(id="a", kind="picture", source="lake.mp4", start=0, end=100)
    label = Layer(id="b", kind="text", start=0, end=40, text="The lake")
    audio = Sound(id="voice", role="voice", source="read.wav", start=0, end=100)
    score = Composition(
        renderer="shots",
        width=640,
        height=360,
        frames=100,
        fps=25,
        layers=[clip, label],
        audio=[audio],
    )
    assert groups(score) == [(clip, label)]
    with pytest.raises(ValueError):
        groups(score.model_copy(update={"layers": [clip.model_copy(update={"start": 1})]}))
    with pytest.raises(ValueError):
        groups(score.model_copy(update={"layers": [clip.model_copy(update={"to_angle": 20})]}))


def test_long_score_keeps_one_continuous_voice_track_and_frame_safe_source_offsets():
    from videostudio.long_audio import Phrase
    from videostudio.long_reel import compile_cut
    from videostudio.narrated import Evidence, Visual
    from videostudio.reel_plan import Beat, Story

    r = recipe(fps=30)
    v = Visual(
        path="lake.mp4",
        offset=1.33312,
        seconds=6.64,
        width=1280,
        height=720,
        description="shore",
        text="",
    )
    d = Evidence(words=[Word(text="The shore.", at=0, end=3)], duration=15, visuals=[v], sounds={})
    b = Beat(first_word=1, asset=1, title="The shore", layout="cinema", sound=0)
    story = Story(beats=[b, b])
    parts = [
        Phrase(start=0, end=225, first=1, line="The shore."),
        Phrase(start=225, end=450, first=2, line=""),
    ]
    result = compile_cut(r, d, parts, story)
    assert [s.role for s in result.audio] == ["voice"]
    assert result.audio[0].end == 450
    assert [x.kind for x in result.layers] == ["picture", "text", "picture"]
    assert result.layers[0].fit == "ambient"
    clip = result.layers[-1]
    assert clip.offset >= v.offset
    assert clip.offset + 7.5 * clip.playback_rate <= v.offset + v.seconds + 1e-6


def test_repair_cannot_recycle_another_shot_or_break_a_requested_sequence():
    from videostudio.long_review import replacements

    assert replacements([3, 6, 8], 1, [8, 3, 5, 2, 7, 4, 6, 9], True) == [5, 7, 4]
    assert replacements([3, 6, 8], 1, [8, 3, 5, 2, 7, 4, 6, 9], False) == [5, 2, 7, 4, 9]
    assert replacements([1, 2, 3], 1, [1, 2, 3], True) == []


def test_voice_lock_requires_the_recording_to_match_across_the_whole_excerpt():
    import numpy as np
    from videostudio.long_audio import locate

    rng = np.random.default_rng(18)
    original = rng.uniform(0, 1, 19000)
    assert locate(original, original[512:12512] * 0.63 + 2) == pytest.approx(5.12)
    assert locate(original, rng.uniform(0, 1, 10000)) is None
    assert locate(original, np.ones(12000)) is None
    assert locate(original, np.concatenate([original[:10000], original[13000:15000]])) is None


def test_copy_edit_is_scoped_to_the_reviewed_chapter_and_preserves_quotes():
    from videostudio.long_review import apply_titles
    from videostudio.reel_plan import Correction

    text = ["A", "Hunting", "The last word"]
    edits = [
        Correction(shot=1, title="Out of bounds", asset=0),
        Correction(shot=2, title="Winter feeding", asset=0),
        Correction(shot=3, title="An invented ending", asset=0),
    ]
    assert apply_titles('End with "The last word".', text, {2, 3}, edits) == [
        "A",
        "Winter feeding",
        "The last word",
    ]
    assert text[1] == "Hunting"


def test_repair_reopens_the_previous_source_after_a_premature_scene_switch():
    from videostudio.long_review import expand
    from videostudio.narrated import Visual

    def asset(name, description):
        return Visual(
            path=name, seconds=10, width=1280, height=720, description=description, text=""
        )

    bank = [
        asset("road.mp4", "Cyclists on a road"),
        asset("road.mp4", "Rider in front of the spectators"),
        asset("air.mp4", "Skydiver"),
        asset("air.mp4", "Parachutes"),
        asset("air.mp4", "Aircraft"),
    ]
    choices = expand([1, 3, 4], 1, [3, 4, 5], False, bank, "The rider comes back.")
    assert 2 in choices and 5 in choices
    assert not set(choices) & {1, 3, 4}


def test_weak_english_headlines_require_a_voice_only_rewrite():
    from videostudio.long_review import weak_headline

    assert weak_headline("Historical hunting scenes", "of snow for access to food.")
    assert weak_headline("Hump Stores Energy for Winter", "There is bone and muscle in that hump.")
    assert not weak_headline("Bison in winter", "The bison must survive the winter.")
    assert not weak_headline("冬季觅食", "The bison must survive the winter.")


def test_check_all_sides_of_a_change_of_source_even_if_individual_shots_look_plausible():
    from videostudio.long_review import transitions

    assert transitions(["ride", "ride", "ride", "jump", "jump", "jump"]) == {2, 3}
    assert transitions(["same"] * 20) == set()


def test_a_blind_check_can_resolve_one_tie_but_cannot_override_contrary_evidence():
    from videostudio.long_review import supported_change

    assert supported_change("second", "first", "related", "direct")
    assert supported_change("second", "tie", "unrelated", "direct")
    assert not supported_change("second", "tie", "related", "related")
    assert not supported_change("first", "first", "unrelated", "direct")
    assert not supported_change("tie", "tie", "unrelated", "direct")


def test_slowest_legal_tempo_cannot_round_past_the_recording():
    from videostudio.narrated import Evidence
    from videostudio.reel_plan import frame_count

    d = Evidence(words=[], visuals=[], sounds={}, duration=101.437)
    r = recipe(duration=202.874, fps=25)
    assert frame_count(r, d) / r.fps * 0.5 <= d.duration


def test_shorter_than_one_second_remains_eligible_for_the_short_path():
    from videostudio.long_audio import validate_duration

    assert not validate_duration(recipe(), 0.75)


def test_terminal_repair_always_checks_the_same_sources_tail():
    from videostudio.long_review import expand
    from videostudio.narrated import Visual

    v = Visual(path="jump.mp4", seconds=10, width=640, height=360, description="jump", text="")
    bank = [v] * 24 + [v.model_copy(update={"path": "cover.mp4"})]
    assert 24 in expand([14, 15], 1, [12, 11, 16, 17], False, bank, "They touch down.")[:2]


def test_repeated_adjacent_headline_is_shown_once():
    from videostudio.long_audio import Phrase
    from videostudio.long_reel import compile_cut
    from videostudio.narrated import Evidence, Visual
    from videostudio.reel_plan import Beat, Story

    v = Visual(
        path="lake.mp4", offset=0, seconds=12, width=640, height=360, description="shore", text=""
    )
    d = Evidence(words=[], duration=15, visuals=[v], sounds={})
    b = Beat(first_word=1, asset=1, title="At the shore", layout="cinema", sound=0)
    parts = [
        Phrase(start=0, end=225, first=1, line="The shoreline bends."),
        Phrase(start=225, end=450, first=2, line="Further along the shore."),
    ]
    score = compile_cut(recipe(), d, parts, Story(beats=[b, b]))
    assert [x.kind for x in score.layers] == ["picture", "text", "picture"]


def test_terminal_search_keeps_the_action_before_the_end_card():
    from videostudio.long_review import expand
    from videostudio.narrated import Visual
    from videostudio.reel_scan import Profile

    v = Visual(path="food.mp4", seconds=10, width=640, height=360, description="bowl", text="")
    fade = Profile(
        motion=0,
        direction=0,
        dark=0.5,
        light=0.3,
        focus_x=0.5,
        focus_y=0.5,
        faces=0,
        bottom=0,
        top=0,
    )
    bank = [v] * 9 + [v.model_copy(update={"profile": fade})]
    assert expand([4, 5], 1, [6, 7, 8, 10], True, bank, "A first taste.")[0] == 9


def test_silent_b_roll_is_not_a_failed_speech_match():
    from videostudio.long_audio import Phrase
    from videostudio.long_review import Check, speech_mismatches

    shots = [
        Phrase(start=0, end=150, first=1, line=""),
        Phrase(start=150, end=301, first=1, line="The herd moves on."),
    ]
    view = Check(visible="snow", fit="unrelated", layout="clear")
    assert speech_mismatches(shots, [view, view]) == [2]
