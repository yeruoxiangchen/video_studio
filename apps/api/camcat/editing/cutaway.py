"""Replace pictures over continuous source dialogue, in a single timeline edit."""

import re
from typing import Self

from pydantic import BaseModel, Field, model_validator

from camcat.domain.commands import AddTrack, DomainEditCommand, RegisterSource
from camcat.domain.project import (
    AudioSegment,
    AudioTrack,
    EditingProjectV2,
    EvidenceRef,
    MediaSourceRef,
    VideoSegment,
    VideoTrack,
)
from camcat.editing.text import mask_quoted_text, negated_prefix

DIALOGUE_CAPTIONS = "cutaway-source-captions"
MIN_STOCK_SPEED = 0.8


def explicit_opening_subject(instruction: str) -> str | None:
    """Resolve an explicitly named opening appearance and return; leave other edits to the model."""
    text = mask_quoted_text(instruction)
    match = re.search(
        r"(?:片头|开头)(?:的)?\s*([\w·]{1,16}?)\s*(?:出镜|露脸|面对镜头)"
        r"[^。！？；\n]{0,28}?(?:改成|改为|换为|换成|替换)"
        r"[^。！？；\n]{0,40}?(?:资料画面|资料镜头|素材|[Bb]-?[Rr]oll)"
        r"[^。！？；\n]{0,20}?切回(?:到)?原(?:片|视频|镜头|画面)",
        text,
    )
    if (
        not match
        or negated_prefix(match[0])
        or negated_prefix(text[max(0, match.start() - 4) : match.start()])
    ):
        return None
    return match[1]


class CutawaySpan(BaseModel):
    source_id: str
    start_us: int = Field(ge=0)
    cut_us: int
    end_us: int

    @model_validator(mode="after")
    def internal_cut(self) -> Self:
        if not self.start_us < self.cut_us < self.end_us:
            raise ValueError("原片内需要有可见的片头和切回镜头")
        return self


def permits_generation_fallback(instruction: str) -> bool:
    text = mask_quoted_text(instruction)
    if re.search(r"[?？]|是否|能否|能不能|\b(?:can|could|would)\s+(?:you|we)\b", text, re.I):
        return False
    for match in re.finditer(
        r"(?:找不到|没找到|未找到|没有合适|检索不到|无合适)(?P<zh>[^。！？；\n]{0,44}?)"
        r"(?:(?:才允许|再|就|才|则|允许|可以|可|直接)\s*){1,2}"
        r"(?:(?:调用(?:本地)?模型|用AI)\s*)?(?:重新)?生成"
        r"|\b(?:if|when|only if)\s+(?:there\s+is\s+no|no suitable|nothing|none)"
        r"(?P<en>[^.!?;\n]{0,65}?)\bgenerate\b",
        text,
        re.IGNORECASE,
    ):
        condition = match["zh"] or match["en"] or ""
        after = text[match.end() : match.end() + 36]
        other_media = r"(?:字幕|配音|音轨|\b(?:subtitles?|captions?|voiceovers?|audio)\b)"
        if (
            not negated_prefix(condition)
            and not re.search(other_media, condition, re.I)
            and not re.match(
                rf"\s*(?:新的?|中英双语|英文|中文|english\s+)?{other_media}", after, re.I
            )
        ):
            return True
    return False


def cutaway_commands(
    span: CutawaySpan,
    stock: MediaSourceRef,
    available_us: int,
    *,
    reason: str = "",
) -> list[DomainEditCommand]:
    opening = span.cut_us - span.start_us
    tail = span.end_us - span.cut_us
    duration = span.end_us - span.start_us
    used = min(available_us, opening)
    minimum = opening if stock.origin == "generated_video" else MIN_STOCK_SPEED * opening
    if stock.origin not in {"licensed_library", "generated_video"} or used < minimum:
        raise ValueError("相关资料片段的可用时长不足以覆盖出镜镜头")
    illustration = VideoSegment(
        segment_id="cutaway-picture",
        source_id=stock.source_id,
        source_start_us=0,
        source_duration_us=used,
        timeline_start_us=0,
        timeline_duration_us=opening,
        speed=used / opening,
        audio_volume=0,
        reason=reason,
        evidence=[EvidenceRef(kind="observed_source_cut", metadata=span.model_dump())],
    )
    resumed = VideoSegment(
        segment_id="cutaway-return",
        source_id=span.source_id,
        source_start_us=span.cut_us,
        source_duration_us=tail,
        timeline_start_us=opening,
        timeline_duration_us=tail,
        audio_volume=0,
    )
    dialogue = AudioSegment(
        segment_id="cutaway-original-dialogue",
        source_id=span.source_id,
        source_start_us=span.start_us,
        source_duration_us=duration,
        timeline_start_us=0,
        timeline_duration_us=duration,
    )
    return [
        RegisterSource(source=stock),
        AddTrack(
            track=VideoTrack(
                track_id="cutaway-video", name="画面", segments=[illustration, resumed]
            )
        ),
        AddTrack(
            track=AudioTrack(
                track_id="cutaway-dialogue", name="原片解说", role="dialogue", segments=[dialogue]
            )
        ),
    ]


def validate_cutaway(project: EditingProjectV2, span: CutawaySpan, stock_id: str) -> None:
    duration = span.end_us - span.start_us
    opening = span.cut_us - span.start_us
    videos = [s for t in project.timeline.tracks if isinstance(t, VideoTrack) for s in t.segments]
    if len(videos) != 2 or project.timeline.transitions:
        raise ValueError("画面应由资料镜头直接切回原片")
    first, tail = videos
    if (
        first.source_id,
        first.timeline_start_us,
        first.timeline_duration_us,
        first.audio_volume,
    ) != (stock_id, 0, opening, 0) or (
        tail.source_id,
        tail.source_start_us,
        tail.timeline_start_us,
        tail.timeline_duration_us,
        tail.source_duration_us,
        tail.speed,
        tail.audio_volume,
    ) != (span.source_id, span.cut_us, opening, duration - opening, duration - opening, 1, 0):
        raise ValueError("资料镜头必须等时替换，切回原片时须恢复同一源时间")
    speech = [s for t in project.timeline.tracks if isinstance(t, AudioTrack) for s in t.segments]
    if len(speech) != 1 or (
        speech[0].source_id,
        speech[0].source_start_us,
        speech[0].source_duration_us,
        speech[0].timeline_start_us,
        speech[0].timeline_duration_us,
        speech[0].volume,
    ) != (span.source_id, span.start_us, duration, 0, duration, 1):
        raise ValueError("原片解说必须从指定起点连续覆盖整个剪辑区间")
