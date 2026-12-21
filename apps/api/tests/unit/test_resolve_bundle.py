from camcat.domain.project import TextStyle
from camcat.resolve.bundle import flatten_cues, srt_text
from camcat.timeline.schemas import CompiledTextSegment, CompiledTextTrack


def test_bilingual_tracks_form_one_ordered_srt_without_overlapping_items():
    def track(name, start, end, text):
        return CompiledTextTrack(
            track_id=name,
            name=name,
            segments=[
                CompiledTextSegment(
                    segment_id=name,
                    start_frame=start,
                    duration_frames=end - start,
                    text=text,
                    style=TextStyle(),
                )
            ],
        )

    cues = flatten_cues([track("zh", 0, 40, "画面"), track("en", 20, 60, "Picture")])
    assert [(cue.start, cue.end, cue.text) for cue in cues] == [
        (0, 20, "画面"),
        (20, 40, "画面\nPicture"),
        (40, 60, "Picture"),
    ]
    text = srt_text(cues, 30000, 1001)
    assert "00:00:00,667 --> 00:00:01,335\n画面\nPicture" in text
    assert "00:00:01,335 --> 00:00:02,002" in text
