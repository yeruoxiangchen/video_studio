"""Map a read-only Resolve snapshot to videostudio's existing, versioned edit contract."""

from __future__ import annotations

from fractions import Fraction
from typing import Annotated

from pydantic import BaseModel, BeforeValidator, ConfigDict, Field, model_validator

from camcat.agent.visual_edit import primary_segments
from camcat.domain.project import VideoSegment
from camcat.schemas import AgentEditRequest, EditingSessionResponse
from camcat.timeline.frames import us_range_to_frames


class ResolveError(Exception):
    def __init__(self, code: str, message: str) -> None:
        super().__init__(message)
        self.code = code


def _whole_frame(value: object) -> object:
    # Resolve declares GetStart/GetEnd as float even when subframe precision is disabled.
    return int(value) if isinstance(value, float) and value.is_integer() else value


FramePosition = Annotated[int, BeforeValidator(_whole_frame)]


class CurrentClip(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, strict=True)

    item_id: str | None = None
    track: int = Field(ge=1)
    start: FramePosition
    end: FramePosition


class ResolveTimeline(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, strict=True)

    project_id: str | None = None
    timeline_id: str | None = None
    project: str = Field(min_length=1)
    timeline: str = Field(min_length=1)
    fps: str = Field(min_length=1)
    start_frame: int
    end_frame: int
    timecode: str | None
    video_tracks: int = Field(ge=0)
    audio_tracks: int = Field(ge=0)
    clip: CurrentClip | None

    @model_validator(mode="after")
    def check_bounds(self) -> ResolveTimeline:
        if self.end_frame < self.start_frame:
            raise ValueError("Invalid timeline bounds")
        if self.clip and not (
            self.clip.track <= self.video_tracks
            and self.start_frame <= self.clip.start < self.clip.end <= self.end_frame
        ):
            raise ValueError("Current clip is outside the timeline")
        return self


def _rate(label: str) -> Fraction:
    # Resolve can append DF to the nominal rate. Frame offsets need no SMPTE parsing.
    try:
        fps = Fraction(label.strip().upper().removesuffix("DF").strip())
    except (ValueError, ZeroDivisionError) as exc:
        raise ResolveError("unsupported_fps", "无法读取达芬奇时间线的帧率。") from exc
    return {Fraction("29.97"): Fraction(30000, 1001), Fraction("59.94"): Fraction(60000, 1001)}.get(
        fps, fps
    )


def prepare_edit(
    session: EditingSessionResponse, timeline: ResolveTimeline, instruction: str
) -> AgentEditRequest:
    """Resolve an explicit reference locally. No editorial data is sent to a provider."""
    if instruction.count("当前镜头") != 1:
        raise ResolveError("missing_target", "请在改稿指令中用一次「当前镜头」指定目标。")
    ordinal, _ = match_shot(session, timeline)
    return AgentEditRequest(
        base_version=session.state_version,
        instruction=instruction.replace("当前镜头", f"第{ordinal}个镜头"),
    )


def match_shot(
    session: EditingSessionResponse, timeline: ResolveTimeline
) -> tuple[int, VideoSegment]:
    clip = timeline.clip
    if not clip:
        raise ResolveError("no_clip", "请把播放头停在待修改的镜头上。")
    if clip.track != 1:
        raise ResolveError("wrong_track", "当前只支持匹配达芬奇 V1 和 videostudio 主视频轨。")
    canvas = session.state.canvas
    if _rate(timeline.fps) != Fraction(canvas.fps_num, canvas.fps_den):
        raise ResolveError("fps_mismatch", "达芬奇与 videostudio 草稿帧率不同，请先对齐。")
    target = (clip.start - timeline.start_frame, clip.end - clip.start)
    for ordinal, segment in enumerate(primary_segments(session.state), start=1):
        try:
            bounds = us_range_to_frames(
                segment.timeline_start_us,
                segment.timeline_duration_us,
                canvas.fps_num,
                canvas.fps_den,
            )
        except ValueError as exc:
            raise ResolveError(
                "subframe_cut", f"videostudio 第{ordinal}个镜头在当前帧率下不足一帧。"
            ) from exc
        if target == bounds:
            return ordinal, segment
    raise ResolveError("cut_mismatch", "当前镜头的切点与草稿不一致，请检查两边的版本。")
