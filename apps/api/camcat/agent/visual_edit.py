"""Typed feedback and narrowly scoped corrections to a draft's pictures."""

from __future__ import annotations

import re
from typing import Annotated, Literal
from uuid import uuid4

from pydantic import Field, StringConstraints

from camcat.agent.errors import AgentInputError
from camcat.domain.commands import AddTrack, DomainEditCommand, SetVideoAudioVolume
from camcat.domain.project import (
    AudioSegment,
    AudioTrack,
    EditingProjectV2,
    StrictModel,
    VideoSegment,
    VideoTrack,
)
from camcat.editing.text import instruction_clauses

ReviewText = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=400)]


class VisualRequirement(StrictModel):
    shot: Literal["last"] | Annotated[int, Field(ge=1)]
    description: ReviewText


class VisualVerdict(StrictModel):
    verdict: Literal["matches", "mismatch", "uncertain"]
    evidence: ReviewText


class VisualFeedback(VisualVerdict):
    segment_id: str
    source_id: str
    source_start_us: int
    source_duration_us: int
    timeline_start_us: int
    timeline_duration_us: int
    has_audio: bool


class SearchMaterial(StrictModel):
    type: Literal["search_material"]
    query: ReviewText


class ReplacePicture(StrictModel):
    type: Literal["replace_picture"]
    source_id: str
    source_start_us: int = Field(ge=0)


class AskUser(StrictModel):
    type: Literal["ask_user"]
    question: ReviewText


class VisualRevisionDecision(StrictModel):
    action: Annotated[SearchMaterial | ReplacePicture | AskUser, Field(discriminator="type")]


def explicit_visual_requirement(instruction: str) -> VisualRequirement | None:
    """Preserve an explicit first/last-shot requirement when intent extraction omits it."""
    matches = []
    for clause, _ in instruction_clauses(instruction):
        match = re.fullmatch(
            r"(开头|片头|结尾|片尾)(?:的)?(?:镜头|画面)\s*"
            r"(?:必须|务必|需要|要)\s*((?:能|清楚|清晰地|明显)*"
            r"(?:看到|看见|拍到|出现|展示|呈现).{1,380})",
            clause,
        )
        if match:
            matches.append(match.groups())
    if len(matches) != 1:
        return None
    position, description = matches[0]
    return VisualRequirement(
        shot=1 if position in {"开头", "片头"} else "last", description=description
    )


def primary_segments(project: EditingProjectV2) -> list[VideoSegment]:
    return next(
        (track.segments for track in project.timeline.tracks if isinstance(track, VideoTrack)), []
    )


def review_segment(project: EditingProjectV2, requirement: VisualRequirement) -> VideoSegment:
    segments = primary_segments(project)
    index = -1 if requirement.shot == "last" else requirement.shot - 1
    if not segments or index >= len(segments):
        raise AgentInputError(
            "无法定位需要核对的镜头，请指定片段。", code="visual_review_clarification"
        )
    return segments[index]


def separate_embedded_audio(
    project: EditingProjectV2, picture: VideoSegment, sound: VideoSegment, *, has_audio: bool
) -> list[DomainEditCommand]:
    """Keep the sound's original window while muting the visual source being swapped."""
    commands: list[DomainEditCommand] = []
    if picture.audio_volume:
        commands.append(SetVideoAudioVolume(segment_id=picture.segment_id, audio_volume=0))
    if not has_audio or not sound.audio_volume:
        return commands
    offset = picture.timeline_start_us - sound.timeline_start_us
    duration = picture.timeline_duration_us
    if sound.speed != 1 or offset < 0 or offset + duration > sound.timeline_duration_us:
        raise AgentInputError(
            "这个镜头的原声需要跨片段或变速处理，请确认要保留的音频范围。",
            code="visual_review_clarification",
        )
    start = sound.source_start_us + offset
    for track in project.timeline.tracks:
        if not isinstance(track, AudioTrack):
            continue
        for audio in track.segments:
            existing_offset = picture.timeline_start_us - audio.timeline_start_us
            if (
                audio.source_id == sound.source_id
                and audio.volume == sound.audio_volume
                and not (audio.loop or audio.fade_in_us or audio.fade_out_us)
                and 0 <= existing_offset <= audio.timeline_duration_us - duration
                and audio.source_start_us + existing_offset == start
            ):
                return commands
    identifier = f"picture-audio-{uuid4().hex}"
    commands.append(
        AddTrack(
            track=AudioTrack(
                track_id=identifier,
                name="保留原声",
                role="dialogue",
                segments=[
                    AudioSegment(
                        segment_id=f"{identifier}-segment",
                        source_id=sound.source_id,
                        timeline_start_us=picture.timeline_start_us,
                        timeline_duration_us=duration,
                        source_start_us=start,
                        source_duration_us=duration,
                        volume=sound.audio_volume,
                    )
                ],
            )
        )
    )
    return commands
