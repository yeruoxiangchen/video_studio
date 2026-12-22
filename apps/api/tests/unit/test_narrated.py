from pathlib import Path

import pytest
from pydantic import ValidationError


def test_sources_are_relative_and_distinct(tmp_path: Path):
    from videostudio.narrated import Reel, resolve

    (tmp_path / "source.jpg").touch()
    assert resolve(tmp_path, "source.jpg") == tmp_path / "source.jpg"
    for name in ("../source.jpg", "/source.jpg", "dir/../source.jpg", "https://example.org/a"):
        with pytest.raises(ValueError):
            resolve(tmp_path, name)
    with pytest.raises(ValidationError):
        Reel(brief="story", voice="read.wav", pictures=["a.jpg", "a.jpg"])
    with pytest.raises(ValidationError):
        Reel(brief="story", voice="read.wav", pictures=["a.jsx"])


def test_word_clock_preserves_word_order_and_excludes_empty_timing():
    from videostudio.narrated import words

    timing = words(
        {
            "segments": [
                {
                    "text": "Hi there",
                    "words": [
                        {"start": 0.2, "end": 0.45, "word": "Hi "},
                        {"start": 0.45, "end": 0.45, "word": ""},
                        {"start": 0.48, "end": 0.86, "word": "there"},
                    ],
                }
            ]
        },
        1.0,
    )
    assert [(w.text, w.at) for w in timing] == [("Hi", 0.2), ("there", 0.48)]
    with pytest.raises(ValueError):
        words({"segments": []}, 3)
    with pytest.raises(ValueError):
        words({"segments": [{"start": 3, "end": 4, "text": "out of range"}]}, 1)


def test_director_compiles_time_anchored_scenes_and_tracks_source_rate():
    from videostudio.narrated import Evidence, Reel, Visual, Word
    from videostudio.reel_plan import Beat, Story, boundaries, compile_story

    reel = Reel(
        voice="read.wav",
        brief="tea",
        music="music.wav",
        pictures=["a.mp4", "b.png"],
        sounds=["bell.wav"],
        fps=30,
        duration=4,
    )
    data = Evidence(
        duration=5,
        words=[Word(text="one", at=0, end=0.3), Word(text="two", at=2.5, end=4)],
        visuals=[
            Visual(path="a.mp4", seconds=1, width=500, height=500, description="cup", text=""),
            Visual(path="b.png", seconds=None, width=720, height=1280, description="tea", text=""),
        ],
        sounds={"music.wav": 10, "bell.wav": 0.45},
    )
    beats = [
        Beat(first_word=1, asset=1, title="$2,000", layout="light", sound=1),
        Beat(first_word=2, asset=2, title="Fresh tea", layout="full", sound=0),
    ]
    story = Story(beats=beats)
    assert boundaries(reel, data, story) == [0, 60, 120]
    score = compile_story(reel, data, story)
    assert score.frames == 120
    assert score.audio[0].speed == 1.25 and score.audio[0].end == 120
    assert {a.source for a in score.audio} == {"read.wav", "music.wav", "bell.wav"}
    assert [v.source for v in score.layers if v.source] == reel.pictures
    assert score.edl()["video_items"][0]["source_out_s"] <= 1
    assert any(v.counter_from == 0 and v.text == "$2,000" for v in score.layers)
    for update in [{"first_word": 1}, {"first_word": 4}, {"asset": 87}, {"sound": 5}]:
        bad = Story(beats=[beats[0], beats[1].model_copy(update=update)])
        with pytest.raises(ValueError):
            compile_story(reel, data, bad)


def test_video_retime_keeps_edl_in_source_seconds():
    from videostudio.composition import Composition, Layer, Sound

    layer = Layer(
        kind="picture", id="scene", source="detail.mp4", start=0, end=60, playback_rate=0.5
    )
    take = Composition(
        width=1080,
        height=1920,
        fps=30,
        frames=60,
        layers=[layer],
        audio=[Sound(id="read", start=0, end=60, source="read.wav", role="voice")],
    )
    row = take.edl()["video_items"][0]
    assert row["source_out_s"] == 1 and row["speed"] == 0.5
    with pytest.raises(ValidationError):
        Layer(kind="picture", id="scene", source="still.png", start=0, end=60, playback_rate=0.5)


def test_chapter_budget_never_drops_a_signoff_or_splits_a_compound_number():
    from videostudio.narrated import Word
    from videostudio.reel_plan import chapters

    tokens = [
        Word(text="detail." if i % 9 == 8 else "detail", at=i * 0.44, end=i * 0.44 + 0.40)
        for i in range(134)
    ]
    tokens[26] = Word(text="$4", at=11.44, end=11.8)
    tokens[27] = Word(text=",000", at=11.88, end=12.1)
    blocks = chapters(tokens)
    assert len(blocks) >= 4
    assert max(b - a for a, b in blocks) <= 38
    assert [i for a, b in blocks for i in range(a, b)] == list(range(len(tokens)))
    assert all(a != 27 for a, b in blocks)
    assert chapters(tokens[:5]) == [(0, 5)]


def test_evidence_gates_local_repairs_and_rejects_position_bias():
    from videostudio.reel_plan import Beat, Story
    from videostudio.reel_review import Advice, apply_advice, prefer_revision

    a = Beat(first_word=1, asset=2, title="Tea", layout="full", sound=1)
    b = Beat(first_word=8, asset=0, title="Stop", layout="night", sound=0)
    story = Story(beats=[a, b])
    proposal = Advice(shot=1, issue="cropped", reason="The top is cut off", replacement=0)
    fixed = apply_advice(story, proposal, 2)
    assert fixed.beats[1] == b and fixed.beats[0] == a.model_copy(update={"layout": "light"})
    assert apply_advice(story, proposal.model_copy(update={"shot": 2}), 2) == story
    assert (
        apply_advice(story, proposal.model_copy(update={"issue": "mismatch", "replacement": 4}), 2)
        == story
    )
    assert prefer_revision("second", "first")
    for pair in [("first", "first"), ("second", "second"), ("second", "tie"), ("first", "second")]:
        assert not prefer_revision(*pair)


def test_unspoken_duplicate_card_is_replaced_by_its_own_words():
    from videostudio.narrated import Word
    from videostudio.reel_plan import Beat, Story, align_titles

    tokens = [
        Word(text=text, at=i, end=i + 0.5)
        for i, text in enumerate(["The", "cost", "is", "$4", ",000", "Stop."])
    ]
    card = Beat(first_word=1, asset=0, title="Stop", layout="night", sound=0)
    story = Story(beats=[card, card.model_copy(update={"first_word": 6})])
    aligned = align_titles(story, tokens)
    assert aligned.beats[0].title == "The cost is $4,000"
    assert aligned.beats[1] == story.beats[1]


def test_explicit_quotes_survive_bad_asr_and_copy_edits():
    from videostudio.reel_plan import locked_title

    brief = 'End on “that’s Orbea” and show "$2,000" and "Week One".'
    assert locked_title(brief, "That's ORBEA.", "That's Corbia.") == "that’s Orbea"
    assert locked_title(brief, "$2,000", "Two thousand") == "$2,000"
    assert locked_title(brief, "Week One!", "Another day") == "Week One"
    assert locked_title(brief, "new", "A better line") == "A better line"


def test_narrated_command_accepts_a_brief_manifest_without_a_timeline():
    from videostudio.cli import _parser

    parsed = _parser().parse_args(
        ["narrate", "--reel", "project.json", "--media-root", "inputs", "--output-dir", "cut"]
    )
    assert parsed.reel == Path("project.json") and parsed.output_dir == Path("cut")


def test_delivery_keeps_the_sources_relative_and_rejects_mislabeled_media(tmp_path: Path):
    from videostudio.reel_job import media_name, validate_upload

    assert media_name(5, "../tea with milk.png", "image") == "005-tea_with_milk.png"
    bad = tmp_path / "bad.png"
    bad.write_bytes(b"wrong file format")
    with pytest.raises(ValueError):
        validate_upload(bad)
    with pytest.raises(ValueError):
        media_name(2, "a.jpg", "audio")


def test_narrate_upload_queues_an_owned_job():
    from camcat.api import app

    endpoint = app.openapi()["paths"]["/api/v1/narrated-reels"]["post"]
    assert "202" in endpoint["responses"]
    assert "multipart/form-data" in endpoint["requestBody"]["content"]


def test_explicit_background_claim_is_not_subject_color_or_negation():
    from videostudio.reel_review import background_goal

    assert background_goal("Same white background") == "white"
    assert background_goal("white bottle on a black backdrop") == "black"
    assert background_goal("同样的白色背景") == "white"
    for ambiguous in [
        "white tube",
        "不要白色背景",
        "no white background",
        "black and white background",
    ]:
        assert background_goal(ambiguous) is None


def test_background_support_excludes_canvas_and_center_subject():
    import numpy as np
    from videostudio.composition import Layer
    from videostudio.reel_review import background_support

    # Square black photo centered in a white 16:9 frame with a white item in the middle.
    frame = np.full((90, 160, 3), 255, np.uint8)
    frame[:, 35:125] = 0
    frame[18:72, 53:107] = 255
    layer = Layer(id="shot", start=0, end=4, kind="picture", fit="contain", source="a.jpg")
    assert background_support(frame, layer, 1.0, "white") == 0
    assert background_support(frame, layer, 1.0, "black") == 1


def test_replacement_options_keep_source_ids_and_exclude_original_and_conflicts():
    from videostudio.narrated import Evidence, Visual
    from videostudio.reel_review import alternatives

    labels = ["white studio", "white tube on black background", "white surface", "clock"]
    d = Evidence(
        duration=1,
        words=[],
        sounds={},
        visuals=[
            Visual(path=f"{i}.jpg", width=200, height=200, seconds=None, description=text, text="")
            for i, text in enumerate(labels)
        ],
    )
    assert [row["asset"] for row in alternatives(d, 1, "white")] == [3]


def test_model_renders_retain_provenance_and_export_frame_aligned_titles():
    from videostudio.narrated import Evidence, Reel, Visual, Word
    from videostudio.reel_plan import Beat, Story, compile_story, title_srt

    reel = Reel(
        brief="show a phone",
        pictures=["slide.mp4"],
        voice="read.wav",
        graphics={"slide.mp4": ["media/phone.glb"]},
    )
    story = Story(
        beats=[
            Beat(first_word=1, asset=1, title="开场", layout="light", sound=0),
            Beat(first_word=2, asset=0, title="Finish", layout="dark", sound=0),
        ]
    )
    data = Evidence(
        duration=3,
        visuals=[
            Visual(
                path="slide.mp4",
                seconds=1,
                width=320,
                height=240,
                description="A phone on a table",
                text="",
            )
        ],
        words=[Word(text="Hi", at=0, end=1), Word(text="Bye", at=1.5, end=3)],
        sounds={},
    )
    score = compile_story(reel, data, story)
    assert score.edl()["video_items"] == []
    graphic = next(g for g in score.edl()["graphic_items"] if g["kind"] == "render")
    assert graphic["models"] == ["media/phone.glb"]
    assert "phone on a table" in graphic["description"]
    captions = title_srt(score)
    assert "00:00:00,000 --> 00:00:01,500\n开场" in captions
    assert "00:00:01,500 --> 00:00:03,000\nFinish" in captions
    for invalid in [{"other.png": ["a.glb"]}, {"slide.mp4": ["../a.glb"]}, {"slide.mp4": []}]:
        with pytest.raises(ValidationError):
            Reel.model_validate({**reel.model_dump(), "graphics": invalid})


def test_revision_cannot_destroy_a_valid_shot_with_a_too_short_video():
    from videostudio.narrated import Visual

    clip = Visual(path="short.mp4", seconds=0.5, width=96, height=96, description="tea", text="")
    assert not clip.can_fill(151, 30)
    assert clip.can_fill(150, 30)
    assert clip.model_copy(update={"seconds": None}).can_fill(800, 30)


def test_title_score_preserves_word_boundaries_order_and_amount():
    from scripts.score_reel import title_read

    assert title_read("The Table", "Background\nTHE\ntable.") is True
    assert title_read("that's Rulvas", "That’s Rulvas") is True
    assert not title_read("one", "phone")
    assert not title_read("The Table", "Table\nThe")
    assert not title_read("$4,000", "$400")
    assert not title_read("$4,000", "4,000")
    assert not title_read("...", "")


def test_ocr_checks_light_and_dark_ink_without_using_per_renderer_coordinates():
    import numpy as np

    from scripts.score_reel import ink_planes

    ramp = np.array([[[4, 4, 4], [128, 128, 128], [253, 253, 253]]], dtype=np.uint8)
    light, dark = ink_planes(ramp)
    assert light.tolist() == [[255, 255, 0]]
    assert dark.tolist() == [[0, 255, 255]]


def test_fast_title_gets_a_nearby_word_when_the_previous_shot_has_time():
    from videostudio.narrated import Evidence, Reel, Visual, Word
    from videostudio.reel_plan import Beat, Story, boundaries, reading_time

    r = Reel(brief="End teaser", pictures=["product.jpg"], voice="read.wav")
    d = Evidence(
        duration=2.4,
        sounds={},
        visuals=[
            Visual(
                path="product.jpg", seconds=None, width=64, height=64, description="cup", text=""
            )
        ],
        words=[
            Word(text=text, at=at, end=at + 0.2)
            for text, at in zip(
                ["photos", "two", "weeks", "of", "waiting."],
                [0, 1.4, 1.68, 1.96, 2.12],
                strict=True,
            )
        ],
    )
    one = Beat(asset=1, first_word=1, title="30 photos", layout="light", sound=0)
    last = one.model_copy(update={"first_word": 5, "title": "Waiting"})
    s = Story(beats=[one, last])
    result = reading_time(r, d, s)
    assert result.beats == [one, last.model_copy(update={"first_word": 2})]
    assert boundaries(r, d, result) == [0, 42, 72]
    assert reading_time(r, d, result) == result
    # No earlier boundary is feasible if it would split the amount into two shots.
    d.words[1] = d.words[1].model_copy(update={"text": ",000"})
    assert reading_time(r, d, s) == s


def test_reused_video_gets_unused_frames_and_repair_keeps_other_in_points():
    from videostudio.narrated import Evidence, Reel, Visual, Word
    from videostudio.reel_plan import Beat, Story, compile_story, source_windows
    from videostudio.reel_review import Advice, apply_advice

    reel = Reel(voice="a.wav", brief="demo", pictures=["a.mp4", "b.png"], fps=25)
    data = Evidence(
        duration=6,
        words=[Word(text="a", at=i, end=i + 1) for i in (0, 2, 4)],
        visuals=[
            Visual(path="a.mp4", seconds=8, width=320, height=180, description="one", text=""),
            Visual(path="b.png", seconds=None, width=320, height=180, description="two", text=""),
        ],
        sounds={},
    )
    draft = Story(
        beats=[Beat(first_word=i, asset=1, title="one", layout="light", sound=0) for i in (1, 2, 3)]
    )
    ready = source_windows(reel, data, draft)

    def offsets(s: Story):
        return [p["source_in_s"] for p in compile_story(reel, data, s).edl()["video_items"]]

    assert offsets(ready) == [0, 2, 3]
    update = Advice(shot=2, issue="mismatch", replacement=2, reason="subject")
    assert offsets(apply_advice(ready, update, 2)) == [0, 0, 3]
    assert apply_advice(ready, update.model_copy(update={"replacement": 1}), 2) == ready


def test_cjk_chapters_keep_a_complete_sentence_when_the_next_wont_fit():
    from videostudio.narrated import Word
    from videostudio.reel_plan import chapters

    phrases = ["词"] * 22 + ["尾。"]
    texts = phrases * 4
    words = [Word(text=t, at=i * 0.23, end=(i + 1) * 0.23) for i, t in enumerate(texts)]
    assert chapters(words) == [(0, 23), (23, 46), (46, 69), (69, 92)]


def test_chapter_normalizes_only_unambiguous_word_numbering():
    from videostudio.reel_plan import Beat, Chapter, anchor_chapter

    beat = Beat(first_word=1, title="Look", layout="light", asset=1, sound=0)

    def chapter(*cues: int):
        return Chapter(beats=[beat.model_copy(update={"first_word": n}) for n in cues])

    assert anchor_chapter(chapter(1, 5), 105, 113) == chapter(106, 110).beats
    assert anchor_chapter(chapter(106, 110), 105, 113) == chapter(106, 110).beats
    for invalid in [chapter(1, 110), chapter(106, 114), chapter(2, 3)]:
        with pytest.raises(ValueError):
            anchor_chapter(invalid, 105, 113)


def test_quoted_closing_line_belongs_on_last_shot_even_after_repeated_asr():
    from videostudio.reel_plan import Beat, Story, closing_line

    start = Beat(first_word=1, title="共同的家园", asset=1, sound=0, layout="full")
    end = start.model_copy(update={"first_word": 7, "title": "守护未来", "asset": 2})
    story = Story(beats=[start, end])
    for brief, title in [
        ("结尾落在“共同的家园”。", "共同的家园"),
        ('End with "The Future".', "The Future"),
        ("最后显示「回家」。", "回家"),
    ]:
        assert closing_line(brief, story).beats == [start, end.model_copy(update={"title": title})]
    for other in [
        "开头说“你好”。",
        "结尾不要显示“再见”。",
        'Do not end with "hi".',
        "在片尾显示视频。",
    ]:
        assert closing_line(other, story) == story
