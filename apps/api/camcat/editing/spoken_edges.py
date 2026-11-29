"""Trim quoted edge dialogue on the current edit, using its original speech clock."""

import re
from collections.abc import Sequence

from camcat.agent.errors import AgentInputError
from camcat.domain.commands import (
    DomainEditCommand,
    InsertSegment,
    RemoveSegment,
    TrimSegment,
    UpdateAudioSegment,
    UpdateTextSegment,
)
from camcat.domain.project import (
    AudioSegment,
    AudioTrack,
    EditingProjectV2,
    TextSegment,
    TextTrack,
    VideoSegment,
    VideoTrack,
)
from camcat.editing.text import instruction_clauses, mask_quoted_text

_QUOTE = r"""[“「『‘"']([^”」』’"'\n]{1,150})[”」』’"']"""
_PAIR = re.compile(
    r"(?P<before>剪掉|剪去|裁掉|删掉|删除|去掉|移除|去除)?\s*(?:把|将)?\s*"
    r"(?:开头|片头)(?:的)?\s*"
    + _QUOTE
    + r"\s*(?:和|以及|还有|、|[，,]\s*(?:再|也)?(?:剪掉|删掉|去掉)?)\s*"
    r"(?:结尾|片尾|末尾)(?:的)?\s*"
    + _QUOTE
    + r"\s*(?:都|一起)?(?P<after>剪掉|剪去|裁掉|删掉|删除|去掉|移除|去除)?"
)
_CONTEXT = re.compile(
    r"(?:请|麻烦|帮我|继续|请帮我|请继续|再|直接)?"
    r"(?:在?(?:当前|这个|这条|这份|这一|这|现有|上一个|上一)(?:的)?"
    r"(?:版(?:本)?|成片|草稿|剪辑|时间线)+(?:的)?(?:基础)?(?:上|里|中)?(?:继续|再)?)?"
    r"|(?:只|仅)?保留中间(?:的)?(?:完整)?(?:的)?(?:解说|口播|内容|部分|片段|正文)"
    r"|(?:画面(?:也|一起|同步)(?:剪短|裁剪|剪掉)|(?:一起|同步)裁剪画面)"
    r"|保留(?:现有的?|原有的?|原来的?)?(?:资料画面|镜头)(?:和切回原片的顺序|和切回原片|顺序)?"
)


def quoted_edge_trim(instruction: str) -> tuple[str, str] | None:
    """Recognize an explicit paired deletion. Other editing instructions stay with the planner."""
    match = _PAIR.search(instruction)
    if not match or not (match["before"] or match["after"]):
        return None
    if not mask_quoted_text(instruction)[match.start() : match.end()].strip():
        return None
    rest = instruction[: match.start()] + "，" + instruction[match.end() :]
    if (
        "？" in rest
        or "?" in rest
        or any(not _CONTEXT.fullmatch(clause) for clause, _ in instruction_clauses(rest))
    ):
        return None
    return match[2], match[3]


def _letters(text: str) -> str:
    return "".join(c.casefold() for c in text if c.isalnum())


def _remove_edge(text: str, quote: str, *, opening: bool) -> str:
    chars = [re.escape(c) for c in quote if c.isalnum()]
    pattern = r"[\W_]*" + r"[\W_]*".join(chars) + r"[\W_]*"
    match = re.search(("^" + pattern) if opening else (pattern + "$"), text, re.IGNORECASE)
    if not chars or not match:
        edge = "开头" if opening else "结尾"
        raise AgentInputError(
            f"当前草稿{edge}的原文与“{quote}”不匹配，请核对原文字幕。", code="speech_edge_text"
        )
    return (text[match.end() :] if opening else text[: match.start()]).strip()


def _split_time(project: EditingProjectV2, cue: TextSegment, quote: str, *, opening: bool) -> int:
    """Map an ASR phrase boundary back to the edit, even beneath a silent B-roll shot."""
    source_ids = {s.source_id for s in project.sources if s.origin == "user_upload"}
    clips: list[AudioSegment | VideoSegment] = [
        s
        for t in project.timeline.tracks
        if isinstance(t, AudioTrack) and t.role == "dialogue"
        for s in t.segments
        if s.source_id in source_ids and not s.loop
    ]
    if not clips:
        clips = [
            s
            for t in project.timeline.tracks
            if isinstance(t, VideoTrack)
            for s in t.segments
            if s.source_id in source_ids
        ]
    times: set[int] = set()
    phrase = _letters(quote)
    for window in project.metadata.get("source_segments", []):
        for row in window.get("transcript_cues", []):
            words = _letters(str(row.get("text") or ""))
            if not (words.endswith(phrase) if opening else words.startswith(phrase)):
                continue
            source_us = round((window["start_time"] + row["end" if opening else "start"]) * 1e6)
            for clip in clips:
                offset = source_us - clip.source_start_us
                if (
                    clip.source_id != window.get("media_id")
                    or not 0 <= offset <= clip.source_duration_us
                ):
                    continue
                speed = clip.speed if isinstance(clip, VideoSegment) else 1.0
                at = clip.timeline_start_us + round(offset / speed)
                if cue.start_us < at < cue.start_us + cue.duration_us:
                    times.add(at)
    # Overlapping analysis windows sometimes report the same break a few frames apart.
    if not times or max(times) - min(times) > 250_000:
        raise AgentInputError(
            f"“{quote}”位于合并字幕内，缺少唯一的原声时码，请指定成片切点。",
            code="speech_edge_timing",
        )
    return sorted(times)[len(times) // 2]


def spoken_edge_commands(
    project: EditingProjectV2, opening: str, ending: str
) -> list[DomainEditCommand]:
    source_track = (project.metadata.get("localization") or {}).get("source_track_id")
    texts = [
        t
        for t in project.timeline.tracks
        if isinstance(t, TextTrack)
        and t.segments
        and (t.track_id == source_track if source_track else t.track_id != "localization-subtitles")
    ]
    if len(texts) != 1:
        raise AgentInputError(
            "请先确定当前剪辑的原文字幕轨，再按首尾台词剪辑。", code="speech_edge_track"
        )
    cues = texts[0].segments
    first, last = cues[0], cues[-1]
    revised = {s.segment_id: s.text for s in cues}
    revised[first.segment_id] = _remove_edge(first.text, opening, opening=True)
    revised[last.segment_id] = _remove_edge(revised[last.segment_id], ending, opening=False)
    kept = [s for s in cues if revised[s.segment_id]]
    if not kept:
        raise AgentInputError("移除这两处台词后没有可保留的解说。", code="speech_edge_empty")
    start = (
        _split_time(project, first, opening, opening=True)
        if revised[first.segment_id]
        else kept[0].start_us
    )
    end = (
        _split_time(project, last, ending, opening=False)
        if revised[last.segment_id]
        else kept[-1].start_us + kept[-1].duration_us
    )
    if end <= start:
        raise AgentInputError("两处台词的时码无法构成有效的保留区间。", code="speech_edge_timing")

    commands: list[DomainEditCommand] = []
    primary = next((t for t in project.timeline.tracks if isinstance(t, VideoTrack)), None)
    for track in project.timeline.tracks:
        segments: Sequence[AudioSegment | TextSegment | VideoSegment] = track.segments
        for i, seg in enumerate(segments):
            at = seg.start_us if isinstance(seg, TextSegment) else seg.timeline_start_us
            size = seg.duration_us if isinstance(seg, TextSegment) else seg.timeline_duration_us
            left, right = max(at, start), min(at + size, end)
            if left >= right or revised.get(seg.segment_id) == "":
                commands.append(RemoveSegment(track_id=track.track_id, segment_id=seg.segment_id))
                continue
            offset, duration, new_at = left - at, right - left, left - start
            if isinstance(seg, TextSegment):
                commands.append(
                    UpdateTextSegment(
                        segment_id=seg.segment_id,
                        start_us=new_at,
                        duration_us=duration,
                        text=revised.get(seg.segment_id, seg.text),
                    )
                )
            elif isinstance(seg, AudioSegment):
                if seg.loop and offset and offset % seg.source_duration_us:
                    raise AgentInputError(
                        "切点在循环音频内部，请先拆分这段循环音轨。", code="speech_edge_audio"
                    )
                fade_in = min(duration, max(0, seg.fade_in_us - offset))
                fade_out = min(duration - fade_in, max(0, seg.fade_out_us - (at + size - right)))
                commands.append(
                    UpdateAudioSegment(
                        segment_id=seg.segment_id,
                        timeline_start_us=new_at,
                        timeline_duration_us=duration,
                        source_start_us=seg.source_start_us + (0 if seg.loop else offset),
                        source_duration_us=seg.source_duration_us
                        if seg.loop or size == duration
                        else duration,
                        fade_in_us=fade_in,
                        fade_out_us=fade_out,
                    )
                )
            elif isinstance(seg, VideoSegment):
                source_start = seg.source_start_us + round(offset * seg.speed)
                source_end = (
                    seg.source_start_us + seg.source_duration_us
                    if right == at + size
                    else seg.source_start_us + round((right - at) * seg.speed)
                )
                if track is primary:
                    if duration != size:
                        commands.append(
                            TrimSegment(
                                segment_id=seg.segment_id,
                                source_start_us=source_start,
                                source_duration_us=source_end - source_start,
                            )
                        )
                elif duration != size or new_at != at:
                    adjusted = seg.model_copy(
                        update={
                            "timeline_start_us": new_at,
                            "timeline_duration_us": duration,
                            "source_start_us": source_start,
                            "source_duration_us": source_end - source_start,
                        }
                    )
                    anchor = (
                        track.segments[i + 1].segment_id if i + 1 < len(track.segments) else None
                    )
                    commands.extend(
                        [
                            RemoveSegment(track_id=track.track_id, segment_id=seg.segment_id),
                            InsertSegment(
                                track_id=track.track_id, segment=adjusted, before_segment_id=anchor
                            ),
                        ]
                    )
    return commands
