"""Translate human-facing shot numbers and seconds into checked domain commands."""

from __future__ import annotations

import math
from uuid import uuid4

from camcat.domain.commands import (
    AddTrack,
    DomainEditCommand,
    InsertSegment,
    ReplaceSegmentMedia,
    SetTransition,
    TrimSegment,
)
from camcat.domain.project import TextSegment, TextTrack
from camcat.resolve.context import ResolveError
from camcat.schemas import EditingSessionResponse

from videostudio.draft import shot_at


def micros(seconds: float) -> int:
    if not math.isfinite(seconds) or not 0 <= seconds < 1e10:
        raise ResolveError("invalid_time", "请使用非负的秒数。")
    return round(seconds * 1e6)


def trim(session: EditingSessionResponse, shot: int, start_s: float, end_s: float) -> TrimSegment:
    clip = shot_at(session, shot)
    start, end = micros(start_s), micros(end_s)
    if not 0 <= start < end <= clip.timeline_duration_us:
        raise ResolveError("invalid_trim", "保留区间必须位于当前镜头内。")
    left = round(start * clip.speed)
    right = clip.source_duration_us if end == clip.timeline_duration_us else round(end * clip.speed)
    return TrimSegment(
        segment_id=clip.segment_id,
        source_start_us=clip.source_start_us + left,
        source_duration_us=right - left,
    )


def replace(
    session: EditingSessionResponse, shot: int, source_id: str, source_start_s: float
) -> ReplaceSegmentMedia:
    clip = shot_at(session, shot)
    if not any(
        s.source_id == source_id and s.origin != "generated_audio" for s in session.state.sources
    ):
        raise ResolveError("unknown_source", "请从素材结果中选择可用的视频。")
    return ReplaceSegmentMedia(
        segment_id=clip.segment_id,
        source_id=source_id,
        source_start_us=micros(source_start_s),
        source_duration_us=clip.source_duration_us,
    )


def transition(
    session: EditingSessionResponse, after_shot: int, duration_s: float
) -> SetTransition:
    left, right = shot_at(session, after_shot), shot_at(session, after_shot + 1)
    existing = next(
        (
            e.transition_id
            for e in session.state.timeline.transitions
            if e.left_segment_id == left.segment_id and e.right_segment_id == right.segment_id
        ),
        None,
    )
    return SetTransition(
        transition_id=existing or str(uuid4()),
        left_segment_id=left.segment_id,
        right_segment_id=right.segment_id,
        transition_type="dissolve",
        duration_us=micros(duration_s),
    )


def subtitle(
    session: EditingSessionResponse, text: str, start_s: float, end_s: float
) -> list[DomainEditCommand]:
    start, end = micros(start_s), micros(end_s)
    text = text.strip()
    if not text or len(text) > 500 or end <= start or "\x00" in text:
        raise ResolveError("invalid_subtitle", "请检查字幕文字和时长。")
    segment = TextSegment(
        segment_id=str(uuid4()), text=text, start_us=start, duration_us=end - start
    )
    track = next((t for t in session.state.timeline.tracks if isinstance(t, TextTrack)), None)
    if not track:
        return [AddTrack(track=TextTrack(track_id=str(uuid4()), name="字幕", segments=[segment]))]
    if any(c.start_us < end and c.start_us + c.duration_us > start for c in track.segments):
        raise ResolveError("subtitle_overlap", "字幕与原有条目重叠。")
    before = next((c.segment_id for c in track.segments if c.start_us >= end), None)
    return [InsertSegment(track_id=track.track_id, segment=segment, before_segment_id=before)]
