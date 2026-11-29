import pytest
from camcat.agent.errors import AgentInputError
from camcat.domain.project import (
    AudioSegment,
    AudioTrack,
    Canvas,
    EditingProjectV2,
    MediaSourceRef,
    TextSegment,
    TextTrack,
    TimelineV2,
    VideoSegment,
    VideoTrack,
)
from camcat.domain.reducer import reduce_commands
from camcat.editing.spoken_edges import quoted_edge_trim, spoken_edge_commands
from camcat.localization.agent import resolve_action


def project():
    def source(key, origin):
        return MediaSourceRef(
            source_id=key,
            storage_key=key,
            origin=origin,
            retention_class="library" if origin == "licensed_library" else "transient_4h",
        )

    def caption(key, start, duration, text):
        return TextSegment(segment_id=key, start_us=start, duration_us=duration, text=text)

    return EditingProjectV2(
        project_id="example",
        title="example",
        goal="cut",
        canvas=Canvas(width=960, height=540, fps_num=25, fps_den=1),
        sources=[source("news", "user_upload"), source("stock", "licensed_library")],
        timeline=TimelineV2(
            tracks=[
                VideoTrack(
                    track_id="pictures",
                    name="picture",
                    segments=[
                        VideoSegment(
                            segment_id="overlay",
                            source_id="stock",
                            source_start_us=250000,
                            source_duration_us=3200000,
                            timeline_start_us=0,
                            timeline_duration_us=4000000,
                            speed=0.8,
                        ),
                        VideoSegment(
                            segment_id="return",
                            source_id="news",
                            source_start_us=7000000,
                            source_duration_us=6000000,
                            timeline_start_us=4000000,
                            timeline_duration_us=6000000,
                        ),
                    ],
                ),
                AudioTrack(
                    track_id="original",
                    name="speech",
                    role="dialogue",
                    segments=[
                        AudioSegment(
                            segment_id="voice",
                            source_id="news",
                            source_start_us=3000000,
                            source_duration_us=10000000,
                            timeline_start_us=0,
                            timeline_duration_us=10000000,
                        ),
                    ],
                ),
                TextTrack(
                    track_id="zh",
                    name="原文",
                    segments=[
                        caption("a", 0, 5000000, "开场。我们介绍月球。"),
                        caption("b", 5000000, 3100000, "月球是一颗卫星。"),
                        caption("c", 9000000, 1000000, "下一个话题"),
                    ],
                ),
            ]
        ),
        metadata={
            "source_segments": [
                {
                    "media_id": "news",
                    "start_time": 2.0,
                    "transcript_cues": [
                        {"start": 0.1, "end": 1.8, "text": "这是开场"},
                    ],
                }
            ]
        },
    )


@pytest.mark.parametrize(
    "instruction",
    [
        "在当前版本上，剪掉开头的“开场。”和结尾的“下一个话题”，只保留中间完整的解说。",
        "把片头的「开场」和片尾的「下一个话题」剪掉。",
    ],
)
def test_remove_spoken_edges_from_existing_edit(instruction):
    doc = project()
    edges = quoted_edge_trim(instruction)
    assert edges is not None
    after = reduce_commands(doc, spoken_edge_commands(doc, *edges)).project
    video, audio, text = after.timeline.tracks
    assert [(s.source_id, s.source_start_us, s.timeline_duration_us) for s in video.segments] == [
        ("stock", 890000, 3200000),
        ("news", 7000000, 4100000),
    ]
    assert (audio.segments[0].source_start_us, audio.segments[0].timeline_duration_us) == (
        3800000,
        7300000,
    )
    assert [(s.start_us, s.duration_us, s.text) for s in text.segments] == [
        (0, 4200000, "我们介绍月球。"),
        (4200000, 3100000, "月球是一颗卫星。"),
    ]
    assert doc.timeline.tracks[-1].segments[0].text == "开场。我们介绍月球。"


def test_partial_cue_requires_a_recorded_speech_boundary():
    doc = project()
    doc.metadata["source_segments"] = []
    with pytest.raises(AgentInputError, match="时码"):
        spoken_edge_commands(doc, "开场", "下一个话题")
    with pytest.raises(AgentInputError, match="开头"):
        spoken_edge_commands(doc, "不存在", "下一个话题")


def test_revision_inherits_existing_dub_from_the_current_version():
    doc = project()
    doc.metadata["localization"] = {"source_track_id": "zh", "language": "en"}
    doc.timeline.tracks.extend(
        [
            TextTrack(track_id="localization-subtitles", name="en"),
            AudioTrack(track_id="localization-dialogue", name="dub", role="dialogue"),
        ]
    )
    instruction = "剪掉开头的“开场”和结尾的“下一个话题”。"
    result = resolve_action(instruction, doc, None)
    assert (
        result.action,
        result.edit_instruction,
        result.target_language,
        result.source_track_id,
    ) == (
        "translate_and_dub",
        instruction,
        "en",
        "zh",
    )
    assert quoted_edge_trim("不要剪掉开头的“开场”和结尾的“下一个话题”。") is None
    assert quoted_edge_trim("只把字幕开头的“开场”和结尾的“下一个话题”删掉。") is None
    assert quoted_edge_trim(instruction + "再加一段背景音乐。") is None
