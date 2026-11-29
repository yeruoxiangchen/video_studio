import pytest
from camcat.domain.project import AudioTrack, Canvas, EditingProjectV2, MediaSourceRef, VideoTrack
from camcat.domain.reducer import reduce_commands
from camcat.editing.cutaway import CutawaySpan, cutaway_commands, validate_cutaway


@pytest.mark.parametrize(
    ("instruction", "subject"),
    [
        (
            "截取原片第 3 秒到第 20 秒，片头记者出镜的部分，改成与其内容相关的资料画面再切回原片。",
            "记者",
        ),
        ("将开头主持人露脸的镜头换为相关素材，然后切回原视频", "主持人"),
        ("片头记者出镜的部分不要替换成资料画面，直接切回原片", None),
        ("给片头加标题“片头记者出镜的部分改成资料画面再切回原片”", None),
    ],
)
def test_explicit_spoken_cutaway_remains_routable_when_model_omits_optional_field(
    instruction, subject
):
    from camcat.editing.cutaway import explicit_opening_subject

    assert explicit_opening_subject(instruction) == subject


def media(key, origin):
    return MediaSourceRef(
        source_id=key,
        storage_key=key + ".mp4",
        origin=origin,
        retention_class="library" if origin == "licensed_library" else "transient_4h",
    )


def test_replacing_opening_preserves_the_entire_speech_interval_without_extending_video():
    original = media("news", "user_upload")
    stock = media("illustration", "licensed_library")
    project = EditingProjectV2(
        project_id="draft",
        title="news",
        goal="edit",
        canvas=Canvas(width=960, height=540, fps_num=25, fps_den=1),
        sources=[original],
    )
    span = CutawaySpan(source_id="news", start_us=3_000_000, cut_us=7_960_000, end_us=20_000_000)
    result = reduce_commands(project, cutaway_commands(span, stock, 4_000_000)).project
    videos = [t for t in result.timeline.tracks if isinstance(t, VideoTrack)]
    assert len(videos) == 1
    illustration, resumed = videos[0].segments
    assert (
        illustration.source_id,
        illustration.timeline_start_us,
        illustration.timeline_duration_us,
        illustration.source_duration_us,
        illustration.audio_volume,
    ) == ("illustration", 0, 4_960_000, 4_000_000, 0)
    assert (
        resumed.source_id,
        resumed.timeline_start_us,
        resumed.source_start_us,
        resumed.source_duration_us,
        resumed.audio_volume,
    ) == ("news", 4_960_000, 7_960_000, 12_040_000, 0)
    (speech,) = [s for t in result.timeline.tracks if isinstance(t, AudioTrack) for s in t.segments]
    assert (
        speech.source_id,
        speech.timeline_start_us,
        speech.source_start_us,
        speech.source_duration_us,
        speech.timeline_duration_us,
    ) == ("news", 0, 3_000_000, 17_000_000, 17_000_000)
    validate_cutaway(result, span, stock.source_id)
    damaged = result.model_copy(deep=True)
    damaged.timeline.tracks[:] = [
        t for t in damaged.timeline.tracks if not isinstance(t, AudioTrack)
    ]
    with pytest.raises(ValueError, match="解说"):
        validate_cutaway(damaged, span, stock.source_id)


def test_short_stock_and_unobserved_cutback_cannot_be_submitted_as_a_completed_edit():
    with pytest.raises(ValueError):
        CutawaySpan(source_id="news", start_us=3, cut_us=20, end_us=20)
    span = CutawaySpan(source_id="news", start_us=0, cut_us=5_000_000, end_us=9_000_000)
    with pytest.raises(ValueError, match="资料"):
        cutaway_commands(span, media("short", "licensed_library"), 1_000_000)


def test_translated_render_keeps_source_cues_editable_but_draws_only_the_translation():
    from camcat.domain.localization import hidden_duplicate_caption_ids
    from camcat.domain.project import TextSegment, TextTrack, TimelineV2

    src = TextSegment(segment_id="source-word", start_us=0, duration_us=1_000_000, text="下一点")
    dst = src.model_copy(update={"segment_id": "translation", "text": "Next."})
    project = EditingProjectV2(
        project_id="captions",
        title="news",
        goal="edit",
        canvas=Canvas(width=960, height=540, fps_num=25, fps_den=1),
        metadata={
            "localization": {
                "source_track_id": "source",
                "target_track_id": "target",
                "subtitle_mode": "translated",
            }
        },
        timeline=TimelineV2(
            tracks=[
                TextTrack(track_id="source", name="中文", segments=[src]),
                TextTrack(track_id="target", name="英语", segments=[dst]),
            ]
        ),
    )
    assert hidden_duplicate_caption_ids(project) == {src.segment_id}


def test_review_must_include_every_asr_fragment_and_respect_the_crop_clock():
    from camcat.services.cutaway import Phrase, speech_captions
    from camcat.services.providers import ProviderOutputError

    rows = [
        {"start": 0.0, "end": 0.8, "text": "看点"},
        {"start": 1.0, "end": 2.3, "text": "第二点"},
    ]
    with pytest.raises(ProviderOutputError):
        speech_captions(rows, [Phrase(first=1, last=1, text="第二点")], 2_000_000)
    cues = speech_captions(rows, [Phrase(first=0, last=1, text="看点。第二点。")], 2_000_000)
    assert (cues[0].start_us, cues[0].duration_us) == (0, 2_000_000)


def test_contextual_illustration_uses_a_visible_subject_without_attributing_event_footage():
    from camcat.services.cutaway import grounded_illustration

    garden = {"description": "A blooming flower. Text on screen reads 'Europa News'."}
    moon = {"description": "A close view of Europa's icy surface. Text credits the telescope."}
    instruction = "换成与解说内容相关的资料画面再切回原片"
    assert grounded_illustration(instruction, ["Europa"], [garden, moon]) == (moon, "Europa")
    assert grounded_illustration(instruction, ["Europa atmosphere", "Lander"], [garden, moon]) == (
        moon,
        "Europa",
    )
    assert grounded_illustration(instruction, ["Europa"], [garden]) is None
    assert grounded_illustration("必须是这次登陆的现场实拍", ["Europa"], [moon]) is None


def test_model_corrects_text_in_measured_speech_groups_without_renumbering_or_omitting_audio():
    from camcat.services.cutaway import grouped_speech, reading_schema

    rows = [
        {"start": 0.0, "end": 0.8, "text": "看点"},
        {"start": 0.8, "end": 3.9, "text": "首先"},
        {"start": 3.9, "end": 8.7, "text": "一次性完成"},
        {"start": 8.7, "end": 12.8, "text": "这一任务"},
        {"start": 15.8, "end": 17.0, "text": "第二点"},
    ]
    groups = grouped_speech(rows)
    assert groups == [(0, 0), (1, 2), (3, 3), (4, 4)]
    schema = reading_schema(5, len(groups))
    dialogue = schema["properties"]["dialogue"]
    assert dialogue["required"] == ["cue0", "cue1", "cue2", "cue3"]
    assert dialogue["additionalProperties"] is False
    assert schema["properties"]["matches_subject"]["minItems"] == 5


def test_proofread_clip_edge_fragment_shares_a_dubbing_window_with_adjacent_speech():
    from camcat.services.cutaway import Phrase, speech_captions

    rows = [{"start": 0, "end": 0.98}, {"start": 0.98, "end": 8.78}, {"start": 15.83, "end": 16.97}]
    phrases = [
        Phrase(first=0, last=0, text="看点"),
        Phrase(first=1, last=1, text="首先是这次任务"),
        Phrase(first=2, last=2, text="第二点"),
    ]
    cues = speech_captions(rows, phrases, 17_000_000)
    assert len(cues) == 2
    assert cues[0].text == "看点。首先是这次任务"
    assert cues[0].start_us == 0 and cues[0].duration_us >= 8_780_000
    assert cues[1].start_us == 15_830_000
