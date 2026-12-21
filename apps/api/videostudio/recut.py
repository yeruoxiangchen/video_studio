"""Local, reversible timeline edits. Never re-time or drop unrelated tracks."""

from __future__ import annotations

from camcat.agent.visual_edit import primary_segments, separate_embedded_audio
from camcat.domain.commands import (
    DomainEditCommand,
    RegisterSource,
    ReplaceSegmentMedia,
    TrimSegment,
    UpdateAudioSegment,
    UpdateTextSegment,
)
from camcat.domain.project import AudioTrack, EditingProjectV2, TextTrack, VideoSegment
from camcat.timeline.frames import frame_to_us, us_to_frame

from videostudio.preview import Previews
from videostudio.production import Take


def locked(project: EditingProjectV2, clip: VideoSegment) -> bool:
    return clip.speed != 1 or any(
        clip.segment_id in {t.left_segment_id, t.right_segment_id}
        for t in project.timeline.transitions
    )


def change_picture(
    project: EditingProjectV2, clip: VideoSegment, take: Take, previews: Previews
) -> list[DomainEditCommand]:
    if locked(project, clip) or take.end - take.start < clip.source_duration_us:
        return []
    if take.ref.source_id == clip.source_id and take.start == clip.source_start_us:
        return []
    source = previews.source(take.ref)
    if not source.ref.video_codec or source.ref.duration_us < take.start + clip.source_duration_us:
        return []
    commands: list[DomainEditCommand] = []
    if all(s.source_id != take.ref.source_id for s in project.sources):
        commands.append(RegisterSource(source=take.ref))
    audio = previews.loaded[clip.source_id].ref.audio_codec
    commands.extend(separate_embedded_audio(project, clip, clip, has_audio=bool(audio)))
    commands.append(
        ReplaceSegmentMedia(
            segment_id=clip.segment_id,
            source_id=take.ref.source_id,
            source_start_us=take.start,
            source_duration_us=clip.source_duration_us,
        )
    )
    return commands


def swap(
    project: EditingProjectV2, shot: int, other: int, previews: Previews
) -> list[DomainEditCommand]:
    clips = primary_segments(project)
    if shot == other or not 1 <= other <= len(clips):
        return []
    refs = {s.source_id: s for s in project.sources}
    a, b = clips[shot - 1], clips[other - 1]

    def alter(first: VideoSegment, second: VideoSegment) -> list[DomainEditCommand]:
        ref = refs[second.source_id]
        end = previews.loaded[ref.source_id].ref.duration_us
        return change_picture(project, first, Take(ref, second.source_start_us, end, ""), previews)

    left = alter(a, b)
    right = alter(b, a)
    return left + right if left and right else []


def adjust_pacing(
    project: EditingProjectV2, shot: int, other: int, delta: float, previews: Previews
) -> list[DomainEditCommand]:
    """Shift a boundary by whole frames, holding programme length constant."""
    clips = primary_segments(project)
    if abs(shot - other) != 1 or not 1 <= other <= len(clips):
        return []
    if any(isinstance(t, AudioTrack) and t.role != "bgm" for t in project.timeline.tracks):
        return []
    first = min(shot, other) - 1
    left, right = clips[first : first + 2]
    if any(
        locked(project, s) or (s.audio_volume and previews.loaded[s.source_id].ref.audio_codec)
        for s in [left, right]
    ):
        return []
    if left.source_id == right.source_id:
        return []
    rate = (project.canvas.fps_num, project.canvas.fps_den)
    change = frame_to_us(us_to_frame(round(abs(delta) * 1e6), *rate), *rate)
    if (delta < 0) == (shot < other):
        change = -change
    result: list[DomainEditCommand] = []
    for clip, amount in ((left, change), (right, -change)):
        length = clip.source_duration_us + amount
        if (
            not amount
            or length < 350_000
            or length + clip.source_start_us > previews.loaded[clip.source_id].ref.duration_us
        ):
            return []
        result.append(
            TrimSegment(
                segment_id=clip.segment_id,
                source_start_us=clip.source_start_us,
                source_duration_us=length,
            )
        )
    cut = right.timeline_start_us
    for track in project.timeline.tracks:
        if isinstance(track, TextTrack):
            # The reducer validates after each edit. Shorten the donating caption
            # before extending its neighbour so they never overlap mid-batch.
            for cue in sorted(track.segments, key=lambda c: c.start_us, reverse=change > 0):
                end = cue.start_us + cue.duration_us
                if cue.start_us == cut or end == cut:
                    duration = cue.duration_us + (change if end == cut else -change)
                    if duration < 250_000:
                        return []
                    result.append(
                        UpdateTextSegment(
                            segment_id=cue.segment_id,
                            start_us=cue.start_us + (change if cue.start_us == cut else 0),
                            duration_us=duration,
                        )
                    )
                elif cue.start_us < max(cut, cut + change) and end > min(cut, cut + change):
                    return []
    return result


def mix_down(project: EditingProjectV2) -> list[DomainEditCommand]:
    return [
        UpdateAudioSegment(segment_id=cue.segment_id, volume=cue.volume * 0.45)
        for track in project.timeline.tracks
        if isinstance(track, AudioTrack) and track.role == "bgm"
        for cue in track.segments
        if cue.volume > 0.04
    ]
