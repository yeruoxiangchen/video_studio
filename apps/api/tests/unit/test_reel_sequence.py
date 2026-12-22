import numpy as np
import pytest
from videostudio.narrated import Evidence, Reel, Visual, Word
from videostudio.reel_plan import Beat, Story, compile_story


def picture(path: str, start: float = 0, length: float = 5) -> Visual:
    return Visual.model_validate(
        dict(
            path=path,
            offset=start,
            seconds=length,
            width=1280,
            height=720,
            description="ridge",
            text="",
        )
    )


def sequence() -> tuple[Reel, Evidence, Story]:
    r = Reel(
        voice="read.wav",
        brief="A mountain walk",
        pictures=["trip.mp4"],
        fps=25,
        width=1280,
        height=720,
    )
    d = Evidence(
        duration=12,
        words=[Word(text="Mountain", at=i, end=i + 0.36) for i in range(12)],
        visuals=[
            picture("trip.mp4", 90, 3),
            picture("trip.mp4", 203, 7),
            picture("trip.mp4", 280, 6),
        ],
        sounds={},
    )
    s = Story(
        beats=[
            Beat(first_word=n, asset=i, title=t, layout="full", sound=0)
            for i, (n, t) in enumerate([(1, "Dawn"), (5, "Ridge"), (9, "Summit")], 1)
        ]
    )
    return r, d, s


def test_long_source_uses_actual_in_points_even_when_a_slice_is_retimed():
    r, d, s = sequence()
    score = compile_story(r, d, s)
    clips = score.edl()["video_items"]
    assert [(x["source_in_s"], x["source_out_s"]) for x in clips] == [
        (90, 93),
        (203, 207),
        (280, 284),
    ]
    assert clips[0]["speed"] == 0.75
    assert [x["source"] for x in clips] == ["trip.mp4"] * 3
    with pytest.raises(ValueError):
        compile_story(r, d.model_copy(update={"visuals": [*d.visuals, picture("wrong.mp4")]}), s)


def test_scene_sampling_covers_the_end_and_prefers_usable_footage():
    from videostudio.reel_scan import Window, select_windows

    candidates = [
        Window(start=i * 5, end=i * 5 + 4, quality=0 if i % 2 == 0 else 1) for i in range(12)
    ]
    selected = select_windows(candidates, 3)
    assert len(selected) == 3
    assert all(w.quality == 1 for w in selected)
    assert selected[0].start < 20 and 20 <= selected[1].start < 40 and selected[2].start >= 40


def test_motion_separates_a_black_gap_from_an_action_and_a_still():
    from videostudio.reel_scan import profile

    frames = []
    for x in range(10, 58, 6):
        img = np.full((90, 160, 3), 45, np.uint8)
        img[20:60, x : x + 40] = 220
        frames.append(img)
    moving = profile(frames)
    static = profile([frames[0]] * 8)
    gap = profile([np.zeros_like(frames[0])] * 8)
    assert moving.motion > static.motion
    assert moving.direction > 0
    assert gap.dark == 1 and moving.dark == 0
    assert moving.focus_x < 0.5


def test_audio_landmarks_find_real_attacks_and_ignore_flat_silence():
    from videostudio.reel_options import attacks, split_at

    sr = 8000
    samples = np.zeros(sr * 4, dtype=np.float32)
    assert attacks(samples, sr, 25) == []
    for i in (1.65, 3.1):
        samples[int(i * sr) : int(i * sr) + 800] = np.sin(np.arange(800) * 0.38)
    peaks = attacks(samples, sr, 25)
    assert any(abs(at - 41) <= 2 for at in peaks)
    assert split_at(0, 100, 25, peaks) in peaks
    assert split_at(0, 40, 25, peaks) is None


def test_alternate_edits_recut_the_actual_picture_track_and_lock_audio_and_copy():
    from videostudio.reel_options import Coverage, options
    from videostudio.reel_review import Advice, apply_advice

    r, d, s = sequence()
    choices = {
        i: Coverage(shot=i, preferred=i, alternative=(i + 1) % 3 + 1, link="contrast")
        for i in range(1, 4)
    }
    cuts = options(r, d, s, choices, [44, 144, 244])
    assert len(cuts) == 3
    scores = [compile_story(r, d, story) for story in cuts.values()]
    assert all(c.audio == scores[0].audio and c.frames == 300 for c in scores)

    def titles(c):
        return [
            (layer.text, layer.start, layer.end)
            for layer in c.layers
            if layer.id.endswith("_title")
        ]

    assert all(titles(c) == titles(scores[0]) for c in scores)
    assert len({c.model_dump_json() for c in scores}) == 3
    assert len(scores[-1].edl()["video_items"]) > 3
    assert any(layer.start in {44, 144} for layer in scores[-1].layers if layer.source)
    for film in scores:
        rows = [layer for layer in film.layers if layer.source]
        assert rows[0].start == 0 and rows[-1].end == 300
        assert all(left.end == right.start for left, right in zip(rows, rows[1:], strict=False))
        assert all(
            any(
                a <= layer.offset
                and layer.offset + (layer.end - layer.start) * layer.playback_rate / r.fps
                <= z + 1e-6
                for a, z in [(90, 93), (203, 210), (280, 286)]
            )
            for layer in rows
        )
    scene = list(cuts.values())[-1]
    fixed = apply_advice(scene, Advice(shot=1, issue="cropped", replacement=0, reason="cut off"), 3)
    assert 1 not in fixed.inserts and fixed.beats[0].layout == "light"
    assert fixed.beats[1:] == scene.beats[1:]
    assert fixed.inserts == {k: v for k, v in scene.inserts.items() if k != 1}


def test_missing_alternative_never_invents_footage_or_replaces_a_title_card():
    from videostudio.reel_options import Coverage, options

    r, d, s = sequence()
    protected = s.beats[1].model_copy(update={"asset": 0, "title": "Silence"})
    s = s.model_copy(update={"beats": [s.beats[0], protected, s.beats[2]]})
    variants = options(
        r, d, s, {1: Coverage(shot=1, preferred=99, alternative=0, link="continue")}, []
    )
    for story in variants.values():
        assert story.beats[1] == protected
        assert not story.inserts and story.beats[0].asset == 1
        compile_story(r, d, story)
    assert len(options(r.model_copy(update={"versions": 1}), d, s, {}, [])) == 1


def test_preview_keeps_time_in_seconds_and_uses_the_master_mix():
    from videostudio.compose import proxy_recipe

    r, d, s = sequence()
    full = compile_story(r, d, s)
    proxy = proxy_recipe(full)
    assert proxy["width"] <= 640 and proxy["height"] <= 640
    assert proxy["fps"] == 10 and proxy["frames"] == 120
    assert proxy["audio"] == []
    shots = [p for p in proxy["layers"] if p["source"]]
    assert [p["start"] for p in shots] == [0, 40, 80]
    assert [p["offset"] for p in shots] == [90, 203, 280]
    assert full.width == 1280 and full.layers[0].end == 100


def test_end_of_chapter_reserves_space_before_next_spoken_line():
    from videostudio.reel_plan import fit_chapter

    r, d, s = sequence()
    cues = [
        w.model_copy(update={"at": t, "end": t + 0.05})
        for w, t in zip(
            d.words, [0.0, 0.4, 1.3, 1.9, 2.0, 2.2, 2.5, 2.8, 4.0, 4.2, 5.0, 5.5], strict=True
        )
    ]
    d = d.model_copy(update={"words": cues})
    late = s.beats[1].model_copy(update={"first_word": 4})
    ready = fit_chapter(r, d, [s.beats[0], late], 4)
    assert [b.first_word for b in ready] == [1, 3]
    assert ready[1].title == late.title and ready[1].asset == late.asset
    assert fit_chapter(r, d, ready, 4) == ready


def test_pacing_moves_crowded_interior_cuts_in_both_directions():
    from videostudio.reel_plan import boundaries, fit_chapter

    r, d, s = sequence()
    d = d.model_copy(
        update={
            "words": [
                w.model_copy(update={"at": t})
                for w, t in zip(
                    d.words,
                    [0.0, 0.08, 0.2, 0.34, 0.68, 1.4, 1.6, 2.3, 3.0, 4.0, 5.0, 5.5],
                    strict=True,
                )
            ]
        }
    )
    beats = [b.model_copy(update={"first_word": j}) for j, b in enumerate(s.beats, 1)]
    resolved = fit_chapter(r, d, beats, 5)
    assert [b.first_word for b in resolved] == [1, 4, 5]
    assert [b.title for b in resolved] == [b.title for b in beats]
    boundaries(r, d, Story(beats=resolved))


def test_chapter_without_sfx_cannot_add_nonexistent_sound():
    from videostudio.reel_plan import fit_chapter

    r, d, s = sequence()
    bad = s.beats[1].model_copy(update={"sound": 4})
    assert fit_chapter(r, d, [s.beats[0], bad], 8)[1].sound == 0


def test_judging_ignores_position_bias_and_never_rewards_extra_cuts_alone():
    from videostudio.reel_judge import Match, Metrics, Verdict, rank

    first = Verdict(rhythm="first", composition="first", narrative="first", reason="holds subject")
    second = Verdict(
        rhythm="second", composition="second", narrative="second", reason="holds subject"
    )
    metrics = {"original": Metrics(cuts=4), "flow": Metrics(cuts=18)}
    bias = Match(a="original", b="flow", forward=second, reverse=second)
    assert rank(metrics, [bias]).selected == "original"
    same = bias.model_copy(update={"reverse": first})
    assert rank(metrics, [same]).selected == "flow"
    metrics["flow"] = Metrics(cuts=18, black_seconds=2.1)
    assert rank(metrics, [same]).selected == "original"
    metrics["flow"] = Metrics(cuts=18, reused_fraction=0.7)
    assert rank(metrics, [same]).selected == "original"


def test_reuse_is_measured_over_the_union_of_source_time_not_asset_ids():
    from videostudio.reel_judge import reused_fraction

    r, d, s = sequence()
    assert reused_fraction(compile_story(r, d, s)) == 0
    d = d.model_copy(
        update={
            "visuals": [picture("trip.mp4", 90), picture("trip.mp4", 92), picture("trip.mp4", 90)]
        }
    )
    assert reused_fraction(compile_story(r, d, s)) == pytest.approx(0.5)


def test_screening_windows_cover_opening_conflict_and_ending_without_overlap():
    from videostudio.reel_judge import viewing_windows

    assert viewing_windows(10, []) == [(0, 10)]
    windows = viewing_windows(106, [17, 44, 45, 79])
    assert windows[0][0] == 0 and windows[-1][1] == 106
    assert any(a < 45 < b for a, b in windows)
    assert sum(b - a for a, b in windows) <= 15
    assert all(a[1] <= b[0] for a, b in zip(windows, windows[1:], strict=False))


def test_more_time_for_a_long_story_keeps_previously_observed_views():
    from videostudio.reel_scan import Window, select_windows

    cues = [Window(i * 4, i * 4 + 3, 0.01 * i) for i in range(100)]
    assert set(select_windows(cues, 20)) <= set(select_windows(cues, 36))


def test_duplicate_word_by_word_captions_merge_without_losing_a_sound_or_a_card():
    from videostudio.reel_plan import consolidate

    r, d, s = sequence()
    d = d.model_copy(update={"visuals": [picture("trip.mp4", 2, 6)]})
    burst = [s.beats[0].model_copy(update={"first_word": i + 1}) for i in range(5)]
    burst += [
        burst[-1].model_copy(update={"first_word": 6, "sound": 1}),
        burst[-1].model_copy(update={"first_word": 8, "asset": 0}),
    ]
    r = r.model_copy(update={"sounds": ["click.wav"]})
    joined = consolidate(r, d, Story(beats=burst))
    assert [b.first_word for b in joined.beats] == [1, 6, 8]
    assert joined.beats[1].sound == 1 and joined.beats[2].asset == 0


def test_fresh_coverage_uses_different_angles_and_avoids_a_repeat_into_next_shot():
    from videostudio.reel_options import Coverage, options

    r, d, s = sequence()
    s = s.model_copy(
        update={"beats": [b.model_copy(update={"asset": 2, "layout": "light"}) for b in s.beats]}
    )
    sheet = {i: Coverage(shot=i, preferred=2, alternative=i, link="continue") for i in (1, 2, 3)}
    opts = options(r, d, s, sheet, [44, 144, 244])
    assert len(set(b.asset for b in opts["flow"].beats)) == 3
    for i, insert in opts.get("accent", s).inserts.items():
        assert insert.asset != opts["accent"].beats[i].asset


def test_excerpt_preserves_insert_and_cannot_pull_in_an_adjacent_headline():
    from videostudio.reel import excerpt
    from videostudio.reel_plan import Insert

    r, d, s = sequence()
    s = s.model_copy(update={"inserts": {2: Insert(at=146, asset=1)}})
    clip = excerpt(compile_story(r, d, s), 100, 200)
    assert [(x.start, x.end) for x in clip.layers if x.source] == [(0, 46), (46, 100)]
    assert [x.text for x in clip.layers if x.kind == "text"] == ["Ridge"]
    assert clip.audio[0].offset == 4 and clip.frames == 100


def test_cutaway_reserves_unused_source_time_instead_of_replaying_the_next_shot():
    from videostudio.reel_judge import reused_fraction
    from videostudio.reel_plan import Insert, source_windows

    r, d, s = sequence()
    with_cut = s.model_copy(update={"inserts": {1: Insert(at=50, asset=3)}})
    prepared = source_windows(r, d, with_cut)
    clips = compile_story(r, d, prepared)
    assert reused_fraction(clips) == 0
    assert clips.edl()["video_items"][-1]["source_in_s"] == 282


def test_comparison_focuses_on_footage_differences_even_for_matching_cut_points():
    from videostudio.reel_judge import differences, passage

    r, d, s = sequence()
    changed = s.model_copy(
        update={"beats": [s.beats[0], s.beats[1].model_copy(update={"asset": 1}), s.beats[2]]}
    )
    a, b = compile_story(r, d, s), compile_story(r, d, changed)
    assert differences(a, a) == []
    assert differences(a, b) == [6]
    notes = passage(a, d, [(5, 7)])
    assert len(notes) == 1 and "ridge" in str(notes).lower()


def test_music_passage_has_real_time_cuts_without_invented_words_or_stale_headlines():
    from videostudio.reel_pacing import phrases
    from videostudio.reel_plan import boundaries, speech_lines

    r, d, s = sequence()
    d = d.model_copy(
        update={
            "duration": 45,
            "words": [
                w.model_copy(
                    update={
                        "at": w.at + (33 if i >= 6 else 0),
                        "end": w.end + (33 if i >= 6 else 0),
                    }
                )
                for i, w in enumerate(d.words)
            ],
        }
    )
    points = phrases(r, d)
    bridges = {i: p.frame for i, p in enumerate(points, 1) if p.frame is not None}
    assert 6 <= len(bridges) <= 11
    cut = Story(
        beats=[
            s.beats[i % 3].model_copy(update={"first_word": p.start + 1})
            for i, p in enumerate(points)
        ],
        bridges=bridges,
    )
    ticks = boundaries(r, d, cut)
    assert max(b - a for a, b in zip(ticks, ticks[1:], strict=False)) <= 7 * r.fps
    assert " ".join(filter(None, speech_lines(cut, d.words))) == " ".join(w.text for w in d.words)
    score = compile_story(r, d, cut)
    assert all(
        not any(x.kind == "text" and x.start <= f < x.end for x in score.layers)
        for f in bridges.values()
    )
    assert [x.start for x in score.layers if x.source] == ticks[:-1]
    assert score.audio[0].end == 1125
    with pytest.raises(ValueError):
        boundaries(r, d, cut.model_copy(update={"bridges": {2: 30}}))


def test_per_word_story_is_regrouped_at_a_sentence_and_respects_quoted_copy():
    from videostudio.reel_pacing import phrases, requires_retiming

    r, d, s = sequence()
    r = r.model_copy(update={"brief": 'End with "The Summit".'})
    d = d.model_copy(
        update={
            "duration": 30,
            "words": [
                Word(text="walk." if i % 8 == 7 else "keep", at=i / 2, end=i / 2 + 0.4)
                for i in range(60)
            ],
        }
    )
    crowded = Story(
        beats=[s.beats[i % 3].model_copy(update={"first_word": i + 1}) for i in range(60)]
    )
    assert requires_retiming(r, d, crowded)
    points = phrases(r, d)
    assert [p.start for p in points[:4]] == [0, 8, 16, 24]
    assert 6 < len(points) < 11


def test_last_word_before_a_pause_is_not_a_headline_of_its_own():
    from videostudio.reel_pacing import phrases

    r, d, _ = sequence()
    d = d.model_copy(
        update={
            "duration": 12,
            "words": [
                Word(text=text, at=at, end=at + 0.27)
                for text, at in zip(
                    [
                        "Water",
                        "can",
                        "be",
                        "loud",
                        "and",
                        "raging",
                        "and",
                        "fast.",
                        "Then",
                        "the",
                        "lake.",
                    ],
                    [0, 0.43, 0.85, 1.35, 1.8, 2.1, 2.65, 3.1, 7.6, 8.3, 9.5],
                    strict=True,
                )
            ],
        }
    )
    assert [p.start for p in phrases(r, d)] == [0, 8]


def test_replay_audit_detects_crossed_audio_and_measures_gaps_in_output_seconds():
    from scripts.benchmark_reel_sequences import audit

    r, d, s = sequence()
    film = compile_story(r, d, s)
    facts = audit(film, film)
    assert facts["longest_shot"] == 4 and facts["shots"] == 3
    different = film.model_copy(
        update={"audio": [film.audio[0].model_copy(update={"source": "other.wav"})]}
    )
    with pytest.raises(ValueError, match="混音"):
        audit(film, different)


def test_overused_shots_can_draw_unseen_same_subject_angles_without_crossing_subjects():
    from videostudio.reel_judge import reused_fraction
    from videostudio.reel_options import Coverage, add_angles, options

    r, d, s = sequence()
    d = d.model_copy(update={"visuals": [picture("trip.mp4", i * 10, 4) for i in range(1, 7)]})
    s = s.model_copy(update={"beats": [b.model_copy(update={"asset": 1}) for b in s.beats]})
    sheet = {i: Coverage(shot=i, link="continue", preferred=1, alternative=0) for i in (1, 2, 3)}
    sheet = add_angles(d, s, sheet, [(1, 2), (1, 3), (1, 99), (5, 6), (1, 1)])
    for k, cut in options(r, d, s, sheet, []).items():
        assert all(0 < b.asset < 4 for b in cut.beats)
        if k != "original":
            assert reused_fraction(compile_story(r, d, cut)) == 0


def test_wide_content_on_a_phone_keeps_its_edges_and_counts_the_background_once():
    from videostudio.reel_options import options

    r, d, s = sequence()
    r = r.model_copy(update={"width": 720, "height": 1280})
    take = options(r, d, s, {}, [])["flow"]
    film = compile_story(r, d, take)
    frames = [x for x in film.layers if x.source]
    assert all(x.fit == "ambient" for x in frames)
    assert all(x.rect[2] == 1 for x in frames)
    assert len(film.edl()["video_items"]) == 3
    assert all(x["layout"]["fit"] == "contain" for x in film.edl()["video_items"])


def test_candidate_never_spans_a_short_merged_cut_or_a_low_contrast_colour_change():
    from videostudio.reel_scan import Window, continuous_window

    # A weak cut from snowy woods to green grass lies inside the same candidate.
    forest = Window(19.6, 26.4, 0.8)
    assert continuous_window(forest, [22.2], 25, 0.2) == Window(22.4, 26.4, 0.8)
    assert continuous_window(forest, [15, 26.6], 25, 0.2) == forest
    assert continuous_window(Window(41.6, 45.8, 1), [44.8], 25, 0.2) == Window(41.6, 44.6, 1)
    assert continuous_window(Window(2, 4, 1), [3], 25, 0.2) is None


def test_repair_checks_actual_spoken_subject_even_with_a_metaphorical_caption():
    from videostudio.reel_review import repair_goal

    assert "Yellowstone Lake" in repair_goal(
        "An Inland Ocean", "This is Yellowstone Lake.", "wildlife", False
    )
    assert "An Inland Ocean" in repair_goal(
        "An Inland Ocean", "This is Yellowstone Lake.", "wildlife", False
    )
    assert repair_goal("old text", "next speaker", "winter wildlife", True) == "winter wildlife"


def test_second_opinion_checks_only_spoken_substitutions_with_an_agreed_alternative():
    from videostudio.reel_options import Coverage
    from videostudio.reel_review import disputed_shots, restore_choice

    _, d, original = sequence()
    changed = original.model_copy(
        update={
            "beats": [
                b.model_copy(update={"asset": j})
                for b, j in zip(original.beats, [2, 3, 1], strict=True)
            ],
            "bridges": {2: 100},
        }
    )
    sheet = {
        i: Coverage(shot=i, preferred=preferred, alternative=0, link="continue")
        for i, preferred in [(1, 1), (2, 2), (3, 1)]
    }
    items = disputed_shots(original, changed, sheet, d)
    assert list(items) == [1]
    suggestion = restore_choice(items, 1, "wrong landscape")
    assert suggestion.shot == 1 and suggestion.replacement == 1
    assert restore_choice(items, 9, "not a shot") is None
    assert not disputed_shots(original, original, sheet, d)


def test_subject_repair_needs_visible_evidence_in_both_presentations():
    from videostudio.reel_review import SubjectCheck, prefer_revision

    old, new = "A pedestrian walks beside a car", "A tram approaches the platform"
    check = SubjectCheck(
        first_scene=old, second_scene=new, first_fit="related", second_fit="direct"
    )
    other = SubjectCheck(
        first_scene=new, second_scene=old, first_fit="direct", second_fit="related"
    )
    assert prefer_revision(check.vote().better, other.vote().better)
    assert new in check.vote().reason and old in check.vote().reason
    for first, second in (
        ("direct", "direct"),
        ("related", "unrelated"),
        ("unclear", "direct"),
        ("unrelated", "unrelated"),
    ):
        undecided = check.model_copy(update={"first_fit": first, "second_fit": second})
        assert undecided.vote().better == "tie"
        assert not prefer_revision(check.vote().better, undecided.vote().better)


def test_review_replay_only_offers_a_before_after_for_changes_that_reached_the_master():
    from scripts.benchmark_reel_sequences import repair_windows

    trials = [
        dict(shot=1, start=0, end=25, accepted=False),
        dict(shot=2, start=25, end=87, accepted=True),
    ]
    assert repair_windows(trials, 25) == [dict(shot=2, start=1, end=3.48)]


def test_unvoiced_cutaways_can_draw_same_source_unused_angles_without_taking_a_spoken_shot():
    from videostudio.reel_options import Coverage, bridge_angles, cast_shots

    r, d, s = sequence()
    d = d.model_copy(
        update={
            "visuals": [*d.visuals, picture("another.mp4")],
            "words": [*d.words[:3], *d.words[8:]],
        }
    )
    r = r.model_copy(update={"pictures": [*r.pictures, "another.mp4"]})
    story = Story(
        beats=[
            s.beats[0],
            s.beats[0].model_copy(update={"first_word": 4}),
            s.beats[2].model_copy(update={"first_word": 4}),
        ],
        bridges={2: 100},
    )
    sheet = {i: Coverage(shot=i, preferred=1, alternative=0, link="continue") for i in (1, 2)}
    updated = bridge_angles(d, story, sheet, {1: [2], 2: [2, 2, 0, 3, 4, 101]})
    assert updated[1].angles == [] and updated[2].angles == [2]
    assert sheet[2].angles == []
    assert cast_shots(r, d, story, updated, False) == [1, 2, 3]


def test_step_coverage_measures_the_shown_source_interval_at_playback_speed():
    from scripts.benchmark_reel_sequences import step_coverage

    r, d, s = sequence()
    film = compile_story(r, d, s)
    # 90..93 is slowed to fill 0..4. Its last .75 seconds occupy 3..4 on screen.
    steps = [
        dict(label="opening", source=[92.25, 93], voice=[3.25, 4]),
        dict(label="late", source=[92.25, 93], voice=[4, 7]),
        dict(label="missing", source=[103, 119], voice=[1, 3]),
    ]
    result = step_coverage(film, steps)
    assert [row["shown"] for row in result] == [1, 1, 0]
    assert [row["aligned"] for row in result] == [0.75, 0, 0]


def test_repeated_camera_positions_make_space_for_short_distinct_steps():
    from videostudio.reel_scan import Window, diversify

    # Long repeats at a desk surround a short demonstration with two closeups.
    candidates = [Window(4 * i, 4 * i + 3, 1) for i in range(8)]
    frames = np.repeat(np.array([16, 20, 18, 90, 190, 120, 16, 215]), 4).reshape(-1, 1)
    coarse = [candidates[i] for i in (0, 1, 2, 3, 6, 7)]
    selected = diversify(coarse, candidates, frames, 1)
    assert len(selected) == len(coarse)
    assert selected == sorted(selected, key=lambda x: x.start)
    assert {candidates[0], *candidates[3:6], candidates[-1]}.issubset(selected)
    assert diversify(coarse, candidates, np.zeros_like(frames), 1) == coarse
    assert diversify(coarse, candidates, np.arange(32).reshape(-1, 1) * 30, 1) == coarse


def test_only_spend_extra_capacity_on_new_views_in_a_repetitive_film():
    from videostudio.reel_scan import Window, diversify

    pool = [Window(i * 4, i * 4 + 3, 1) for i in range(10)]
    first = pool[:5] + [pool[-1]]
    frames = np.repeat([0, 1, 2, 3, 80, 100, 140, 165, 190, 220], 4).reshape(-1, 1)
    picks = diversify(first, pool, frames, 1, capacity=7)
    assert len(picks) == 7 and set(pool[4:]).issubset(picks)
    assert diversify(first, pool, frames * 60, 1, capacity=7) == first


def test_diverse_views_prefer_a_usable_action_over_a_similar_brief_flash():
    from videostudio.reel_scan import Window, diversify

    pool = [Window(i * 5, i * 5 + 4, 1) for i in range(8)]
    pool[4] = Window(20, 21.5, 0.6)
    first = [pool[i] for i in [0, 1, 3, 6, 7]]
    frames = np.repeat([10, 10, 10, 10, 120, 110, 240, 250], 5).reshape(-1, 1)
    selected = diversify(first, pool, frames, 1)
    assert pool[5] in selected and pool[4] not in selected


def test_spoken_steps_explicitly_in_time_order_keep_sentence_boundaries():
    from videostudio.reel_pacing import phrases, requires_retiming

    r, d, s = sequence()
    r = r.model_copy(update={"brief": "按时间顺序演示修理步骤"})
    d = d.model_copy(
        update={
            "duration": 30,
            "words": [
                Word(text="tools." if i % 6 == 5 else "prep", at=i, end=i + 0.65) for i in range(30)
            ],
        }
    )
    assert requires_retiming(r, d, s)
    assert [p.start for p in phrases(r, d)] == [0, 6, 12, 18, 24]
    for other in (
        "Don't use chronological order.",
        "不用按时间顺序，按颜色剪",
        "A colorful montage",
    ):
        assert not requires_retiming(r.model_copy(update={"brief": other}), d, s)


def test_ordered_cut_does_not_jump_to_a_later_step_and_then_go_back():
    from videostudio.reel_judge import Metrics, backtracks, rank
    from videostudio.reel_options import Coverage, alternative

    r, d, s = sequence()
    r = r.model_copy(update={"brief": "Show the process in chronological order."})
    wrong = s.model_copy(
        update={
            "beats": [
                s.beats[0].model_copy(update={"asset": 3}),
                *s.beats[1:],
            ]
        }
    )
    sheet = {1: Coverage(shot=1, preferred=3, alternative=1, link="establish")}
    cut = alternative(r, d, wrong, sheet, [50], True)
    assert cut.beats[0].asset == 1 and 1 not in cut.inserts
    assert backtracks(compile_story(r, d, wrong)) == 1
    assert backtracks(compile_story(r, d, cut)) == 0
    chosen = rank(
        {"skip": Metrics(cuts=2, backtracks=1), "ordered": Metrics(cuts=2, short_seconds=0.2)}, []
    )
    assert chosen.selected == "ordered" and chosen.excluded == {"skip": ["backtracks"]}


def test_source_clock_recovers_a_missing_intermediate_step_only_with_consensus():
    from videostudio.reel_options import cast_shots, source_clock

    r, d, s = sequence()
    r = r.model_copy(update={"brief": "Show the process in chronological order."})
    d = d.model_copy(
        update={"duration": 24, "visuals": [picture("trip.mp4", 100 + i * 4, 4) for i in range(6)]}
    )
    d = d.model_copy(update={"words": [Word(text="step", at=i, end=i + 0.35) for i in range(24)]})
    beats = [
        s.beats[0].model_copy(update={"first_word": i * 4 + 1, "asset": k})
        for i, k in enumerate([1, 2, 1, 4, 5, 6])
    ]
    story = Story(beats=beats)
    assert source_clock(r, d, story) == pytest.approx([100, 104, 108, 112, 116, 120])
    assert cast_shots(r, d, story, {}, False) == [1, 2, 3, 4, 5, 6]
    assert not source_clock(r.model_copy(update={"brief": "quick montage"}), d, story)
    unsynced = d.model_copy(
        update={"visuals": [picture("trip.mp4", k) for k in [50, 38, 49, 84, 100, 105]]}
    )
    assert not source_clock(r, unsynced, story)


@pytest.mark.parametrize(
    "brief",
    [
        "Show the events in reverse chronological order.",
        "请不要按时间顺序。",
        "不按步骤剪，先放结果。",
        "标题写「按步骤操作」",
        "按时间顺序，不对，改成倒叙。",
    ],
)
def test_reverse_negated_or_quoted_chronology_does_not_steer_planning(brief):
    from videostudio.narrated import ordered_steps

    r, _, _ = sequence()
    assert not ordered_steps(r.model_copy(update={"brief": brief}))


def test_missing_subject_search_targets_the_unique_visible_title_not_a_wrong_shot_number():
    from videostudio.reel_recall import title_misses
    from videostudio.reel_review import Advice

    _, d, s = sequence()
    a = Advice(
        shot=1, issue="mismatch", replacement=2, reason="Title says 'Summit' but shows a tent"
    )
    assert list(title_misses(s, d, [a])) == [3]
    assert not title_misses(s, d, [a.model_copy(update={"issue": "cropped"})])
    assert not title_misses(s.model_copy(update={"bridges": {3: 200}}), d, [a])
    twice = s.model_copy(update={"beats": [s.beats[2], *s.beats[1:]]})
    assert not title_misses(twice, d, [a])


def test_source_recall_avoids_seen_spans_and_short_excerpts():
    from videostudio.reel_recall import unexamined

    pool = unexamined(
        [4, 8, 12, 16], 20, 25, [picture("trip.mp4", 0, 3.85), picture("trip.mp4", 8.4, 3)]
    )
    assert [(w.start, w.end) for w in pool] == [(4.2, 7.8), (12.2, 15.8), (16.2, 19.8)]


def test_missing_label_uses_spoken_title_when_subject_candidate_is_a_sentence_fragment():
    from videostudio.reel_recall import Missing, search_term

    info = {4: {"title": "Steam engine", "spoken": "-century steam engine pulls away."}}
    assert search_term(info, Missing(shot=4, subject="century")) == "Steam engine"
    assert search_term(info, Missing(shot=4, subject="engine")) == "engine"
    assert not search_term(info, Missing(shot=2, subject="engine"))
    info[4]["spoken"] = "A journey begins."
    assert not search_term(info, Missing(shot=4, subject="journey"))
