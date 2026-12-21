"""Original-footage draft for direct localization, using the existing ASR mapping."""

from uuid import NAMESPACE_URL, uuid5

from camcat.domain.commands import AddTrack, DomainEditCommand, RemoveTrack
from camcat.domain.localization import collect_cues
from camcat.domain.project import EditingProjectV2, TextSegment, TextTrack, VideoSegment, VideoTrack
from camcat.domain.reducer import reduce_commands
from camcat.editing.captions import source_captions
from camcat.editing.cutaway import DIALOGUE_CAPTIONS
from camcat.localization.plans import TEXT_TRACK


def source_video_commands(project: EditingProjectV2) -> list[DomainEditCommand]:
    """Arrange measured uploads in source order when no video has been placed yet."""
    commands: list[DomainEditCommand] = []
    if not any(isinstance(t, VideoTrack) and t.segments for t in project.timeline.tracks):
        media = {str(m.get("media_id")): m for m in project.metadata.get("source_media", [])}
        clips: list[VideoSegment] = []
        cursor = 0
        for source in project.sources:
            item = media.get(source.source_id, {})
            duration = round(float(item.get("duration_seconds", 0)) * 1_000_000)
            if duration <= 0:
                continue
            clips.append(
                VideoSegment(
                    segment_id=str(
                        uuid5(NAMESPACE_URL, f"{project.project_id}:localize:{source.source_id}")
                    ),
                    source_id=source.source_id,
                    source_start_us=0,
                    source_duration_us=duration,
                    timeline_start_us=cursor,
                    timeline_duration_us=duration,
                )
            )
            cursor += duration
        if clips:
            commands.append(
                AddTrack(
                    track=VideoTrack(track_id="localization-originals", name="原片", segments=clips)
                )
            )
    return commands


def source_draft_commands(
    project: EditingProjectV2, *, fit_dubbing: bool = False
) -> list[DomainEditCommand]:
    if any(isinstance(t, TextTrack) and t.segments for t in project.timeline.tracks):
        return []
    commands = source_video_commands(project)
    draft = reduce_commands(project, commands).project if commands else project
    # Event-context windows overlap the primary segmentation and are retrieval evidence.
    # Preserve that evidence in project metadata while using primary windows for captions.
    captions = primary_source_captions(draft)
    cues = speech_windows(draft, captions) if fit_dubbing else speech_phrases(captions)
    if not cues:
        raise ValueError("当前没有识别字幕，请上传带口播的原片，或先添加原文字幕")
    commands.append(
        AddTrack(track=TextTrack(track_id="localization-source", name="识别原文", segments=cues))
    )
    collect_cues(reduce_commands(project, commands).project, track_id="localization-source")
    return commands


def primary_source_captions(
    project: EditingProjectV2,
) -> dict[tuple[str, str, int, int], TextSegment]:
    caption_input = project.model_copy(
        update={
            "metadata": {
                **project.metadata,
                "source_segments": [
                    item
                    for item in project.metadata.get("source_segments", [])
                    if item.get("trigger_type") != "event_context"
                ],
            }
        }
    )
    return source_captions(caption_input)


def prepare_edited_dialogue(
    project: EditingProjectV2,
    track_id: str | None,
    *,
    fresh_agent_edit: bool = False,
    use_recorded_speech: bool = False,
) -> list[DomainEditCommand]:
    """Group untouched ASR fragments into speech windows within their edited clips."""
    track = next(
        (
            t
            for t in project.timeline.tracks
            if isinstance(t, TextTrack)
            and t.track_id != TEXT_TRACK
            and (track_id is None or t.track_id == track_id)
        ),
        None,
    )
    if not track or not track.segments or track.track_id == DIALOGUE_CAPTIONS:
        return []
    if (
        fresh_agent_edit
        and use_recorded_speech
        and sum(isinstance(t, TextTrack) for t in project.timeline.tracks) == 1
    ):
        # The edit explicitly requested original speech. Retrieval-window transcripts
        # may overlap; always build this new track from the primary ASR timecodes.
        recorded = primary_source_captions(project)
        if recorded:
            phrases = speech_windows(project, recorded)
            if phrases == track.segments:
                return []
            return [
                RemoveTrack(track_id=track.track_id),
                AddTrack(track=track.model_copy(update={"segments": phrases})),
            ]
    selected = {cue.segment_id: cue for cue in track.segments}
    captions = {}
    for key, original in source_captions(project).items():
        cue = selected.get(original.segment_id)
        if cue is None:
            continue
        if (cue.text, cue.start_us, cue.duration_us) != (
            original.text,
            original.start_us,
            original.duration_us,
        ):
            return []  # Preserve manual corrections and timing.
        captions[key] = cue
    if {c.segment_id for c in captions.values()} != set(selected):
        # A planner may copy genuine ASR text with its own cue IDs and estimated times.
        # On a fresh machine edit, use the source speech timestamps for those captions.
        transcript = {
            str(c["text"]).strip()
            for item in project.metadata.get("source_segments", [])
            if item.get("trigger_type") != "event_context"
            for c in item.get("transcript_cues", [])
            if c.get("text")
        }
        if not fresh_agent_edit or not all(c.text.strip() in transcript for c in selected.values()):
            return []
        captions = primary_source_captions(project)
        if not captions:
            return []
    phrases = speech_windows(project, captions)
    if phrases == track.segments:
        return []
    return [
        RemoveTrack(track_id=track.track_id),
        AddTrack(track=track.model_copy(update={"segments": phrases})),
    ]


def speech_windows(
    project: EditingProjectV2, captions: dict[tuple[str, str, int, int], TextSegment]
) -> list[TextSegment]:
    clip_by_cue = {cue.segment_id: key[0] for key, cue in captions.items()}
    clip_ends = {
        clip.segment_id: clip.timeline_start_us + clip.timeline_duration_us
        for video in project.timeline.tracks
        if isinstance(video, VideoTrack)
        for clip in video.segments
    }
    phrases = speech_phrases(captions)
    for i, phrase in enumerate(phrases):
        # Borrow trailing silence, bounded by the next utterance, cut, and phrase length.
        end = clip_ends[clip_by_cue[phrase.segment_id]]
        if i + 1 < len(phrases):
            end = min(end, phrases[i + 1].start_us)
        duration = min(2 * phrase.duration_us, end - phrase.start_us)
        if duration > phrase.duration_us:
            phrases[i] = phrase.model_copy(update={"duration_us": duration})
    return phrases


def speech_phrases(captions: dict[tuple[str, str, int, int], TextSegment]) -> list[TextSegment]:
    """Rejoin ASR split at visual boundaries without crossing clips or long pauses."""
    phrases: list[TextSegment] = []
    previous_clip = ""
    for key, cue in sorted(captions.items(), key=lambda pair: (pair[1].start_us, pair[0])):
        previous = phrases[-1] if phrases else None
        end = cue.start_us + cue.duration_us
        if (
            previous is not None
            and previous_clip == key[0]
            and 0 <= cue.start_us - (previous.start_us + previous.duration_us) <= 500_000
            and end - previous.start_us <= 12_000_000
            and len(previous.text) + len(cue.text) <= 200
            and not previous.text.rstrip().endswith(("。", "！", "？", ".", "!", "?"))
        ):
            boundary = previous.text[-1:] + cue.text[:1]
            separator = "" if any("\u3400" <= c <= "\u9fff" for c in boundary) else " "
            phrases[-1] = previous.model_copy(
                update={
                    "duration_us": end - previous.start_us,
                    "text": previous.text.rstrip() + separator + cue.text.lstrip(),
                }
            )
        else:
            phrases.append(cue)
        previous_clip = key[0]
    return phrases
