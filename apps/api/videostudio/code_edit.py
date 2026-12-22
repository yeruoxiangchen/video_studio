"""Apply proposals to a disposable snapshot. Only LangGraph's CAS node persists it."""

from __future__ import annotations

from dataclasses import dataclass, field
from functools import partial
from typing import Literal
from uuid import uuid4

from camcat.agent.errors import AgentInputError
from camcat.agent.visual_edit import primary_segments
from camcat.domain.commands import (
    DomainEditCommand,
    MoveSegment,
    RemoveSegment,
    SetCodeRevision,
    SplitSegment,
)
from camcat.domain.frame_effect import Box, Layer, Window
from camcat.domain.project import EditingProjectV2, StrictModel, VideoTrack
from camcat.domain.reducer import reduce_commands
from camcat.domain.shotcut import Action, Blend, CodeRevision, Drop, Fade, Plan, Title
from camcat.resolve.context import ResolveError
from camcat.schemas import EditingSessionResponse
from camcat.timeline.validator import content_hash

from videostudio.delivery import authorized
from videostudio.edit import micros, trim
from videostudio.live import PendingEdit, execute_edits
from videostudio.program import Proposal


@dataclass
class Candidate:
    state: EditingProjectV2
    commands: list[DomainEditCommand]
    effects: Plan
    shotcut_calls: list[str] = field(default_factory=list)


class Order(StrictModel):
    numbers: list[int]


def binding(project: EditingProjectV2) -> str:
    return content_hash([project.canvas.model_dump(), project.timeline.model_dump(mode="json")])


def previous(project: EditingProjectV2) -> CodeRevision | None:
    raw = project.metadata.get("code_revision")
    if not raw:
        return None
    revision = CodeRevision.model_validate(raw)
    return revision if revision.timeline_hash == binding(project) else None


def remember(
    candidate: Candidate,
    source: str,
    backend: Literal["shotcut", "remotion"],
    feedback: list[str],
    attempts: int,
) -> SetCodeRevision:
    return SetCodeRevision(
        revision=CodeRevision(
            source=source,
            backend=backend,
            effects=candidate.effects,
            timeline_hash=binding(candidate.state),
            feedback=feedback,
            attempts=attempts,
            shotcut_calls=candidate.shotcut_calls,
        )
    )


def _standalone(project: EditingProjectV2) -> VideoTrack:
    tracks = [t for t in project.timeline.tracks if t.segments]
    if len(tracks) != 1 or not isinstance(tracks[0], VideoTrack) or project.timeline.transitions:
        raise AgentInputError("主轨关联了其他轨道或转场，不能单独改变顺序。", code="linked_tracks")
    return tracks[0]


def remove_interval(
    session: EditingSessionResponse, start_s: float, end_s: float
) -> list[DomainEditCommand]:
    track = _standalone(session.state)
    shots = primary_segments(session.state)
    start, end = micros(start_s), micros(end_s)
    total = sum(s.timeline_duration_us for s in shots)
    if not 0 <= start < end <= total or end - start == total:
        raise ValueError("删除范围必须在时间线内，且至少保留一段画面。")
    commands: list[DomainEditCommand] = []
    for i, shot in enumerate(shots, 1):
        length = shot.timeline_duration_us
        left = max(0, start - shot.timeline_start_us)
        right = min(length, end - shot.timeline_start_us)
        if right <= left:
            continue
        if left == 0 and right == length:
            commands.append(RemoveSegment(track_id=track.track_id, segment_id=shot.segment_id))
        elif left == 0:
            commands.append(trim(session, i, right / 1e6, length / 1e6))
        else:
            if right < length:
                commands.append(
                    SplitSegment(
                        segment_id=shot.segment_id,
                        right_segment_id=str(uuid4()),
                        at_source_us=shot.source_start_us + round(right * shot.speed),
                    )
                )
            commands.append(trim(session, i, 0, left / 1e6))
    return commands


def _arrange(project: EditingProjectV2, order: list[int]) -> list[DomainEditCommand]:
    track = _standalone(project)
    ids = [s.segment_id for s in primary_segments(project)]
    wanted = [ids[i - 1] for i in order]
    commands: list[DomainEditCommand] = [
        RemoveSegment(track_id=track.track_id, segment_id=s) for s in ids if s not in wanted
    ]
    current = [s for s in ids if s in wanted]
    for i, target in enumerate(wanted):
        if current[i] != target:
            commands.append(
                MoveSegment(
                    track_id=track.track_id, segment_id=target, before_segment_id=current[i]
                )
            )
            current.remove(target)
            current.insert(i, target)
    return commands


def _same_slot(a: Action, b: Action) -> bool:
    if a.tool != b.tool:
        return False
    if isinstance(a, Title) and isinstance(b, Title):
        return a.start_s == b.start_s
    if not (hasattr(a, "shot") and hasattr(b, "shot") and a.shot == b.shot):
        return False
    if isinstance(a, Window) and isinstance(b, Window):
        if isinstance(a, Layer) and isinstance(b, Layer) and a.source_shot != b.source_shot:
            return False
        if isinstance(a, Box) and isinstance(b, Box) and (a.x, a.y) != (b.x, b.y):
            return False
        return (a.first_frame, a.last_frame or a.first_frame, a.start_s, a.end_s) == (
            b.first_frame,
            b.last_frame or b.first_frame,
            b.start_s,
            b.end_s,
        )
    return True


def _merge(
    draft: EditingProjectV2,
    final: EditingProjectV2,
    proposal: Proposal,
    commands: list[DomainEditCommand],
) -> Plan:
    original = previous(draft)
    before = primary_segments(draft)
    after = primary_segments(final)
    positions = {s.segment_id: i for i, s in enumerate(after, 1)}
    effects: list[Action] = []
    if original and not proposal.clear:
        inherited = {s.segment_id: s.segment_id for s in before}
        for command in commands:
            if isinstance(command, SplitSegment):
                inherited[command.right_segment_id] = inherited.get(
                    command.segment_id, command.segment_id
                )
        children: dict[str, list[int]] = {}
        for segment_id, position in positions.items():
            children.setdefault(inherited.get(segment_id, segment_id), []).append(position)
        for effect in original.effects.actions:
            if isinstance(effect, Title):
                effects.append(effect)
                continue
            if isinstance(effect, Drop) or not 1 <= effect.shot <= len(before):
                raise AgentInputError("请先清除旧效果再重排。", code="program_stale")
            indices = children.get(before[effect.shot - 1].segment_id, [])
            if not indices:
                continue
            if isinstance(effect, Window):
                if isinstance(effect, Layer):
                    donors = children.get(before[effect.source_shot - 1].segment_id, [])
                    if not donors:
                        continue
                    if len(donors) > 1:
                        raise AgentInputError(
                            "图层素材已分割，请清除旧效果再指定图层。", code="program_stale"
                        )
                    effect = effect.model_copy(update={"source_shot": donors[0]})
                if effect.first_frame is not None or effect.start_s is not None:
                    old, new = before[effect.shot - 1], after[indices[0] - 1]
                    if len(indices) > 1 or (
                        old.source_id,
                        old.source_start_us,
                        old.source_duration_us,
                    ) != (new.source_id, new.source_start_us, new.source_duration_us):
                        raise AgentInputError(
                            "剪切会改变原效果帧号，请清除旧效果并重新指定。", code="program_stale"
                        )
            if isinstance(effect, Blend):
                if effect.shot == len(before) or indices[-1] + 1 not in children.get(
                    before[effect.shot].segment_id, []
                ):
                    continue
                indices = indices[-1:]
            elif isinstance(effect, Fade):
                indices = indices[:1] if effect.tool.startswith("fadeIn") else indices[-1:]
            effects.extend(effect.model_copy(update={"shot": i}) for i in indices)
    for change in proposal.effects.actions:
        if (
            not hasattr(change, "shot")
            and not isinstance(change, Title)
            or change.tool in {"trim_clip", "move_clip", "remove_clip", "split_clip"}
        ):
            raise AgentInputError("结构编辑请使用 arrange 或 cut_clip。", code="program_edit")
        if (hasattr(change, "shot") and change.shot > len(positions)) or (
            isinstance(change, Layer) and change.source_shot > len(positions)
        ):
            raise AgentInputError("效果引用的镜头不存在。", code="program_shot")
        effects = [x for x in effects if not _same_slot(x, change)]
        effects.append(change)
    effects.sort(
        key=lambda item: (
            -1
            if item.tool.startswith("background_")
            else 2
            if isinstance(item, Title)
            else int(isinstance(item, Blend))
        )
    )
    return Plan(actions=effects)


def apply_program(base: EditingSessionResponse, proposal: Proposal) -> Candidate:
    project = base.state
    commands: list[DomainEditCommand] = []
    if proposal.order and proposal.order != list(range(1, len(primary_segments(project)) + 1)):
        order = proposal.order
        if proposal.shotcut_calls:
            commands = _arrange(project, order)
        else:
            commands = authorized(
                "arrange_clips",
                base.state_version,
                Order(numbers=order),
                partial(_arrange, project, order),
            )
        if commands:
            project = reduce_commands(project, commands).project
    if proposal.edits:
        snapshot = base.model_copy(update={"state": project})
        if "trim_clip" in proposal.shotcut_calls and len(proposal.edits) == 1:
            # The external trim already ran. Mirror its receipt into the versioned draft.
            change = proposal.edits[0]
            pending = PendingEdit(snapshot)
            try:
                command = trim(snapshot, change["shot"], change["start_s"], change["end_s"])
                pending.commit(snapshot, "cut_clip", [command])
            except ResolveError as exc:
                raise AgentInputError(str(exc), code=exc.code) from exc
            edits = pending.commands
        else:
            edits = execute_edits(snapshot, actions=proposal.edits)
        if edits:
            project = reduce_commands(project, edits).project
            commands.extend(edits)
    return Candidate(
        project, commands, _merge(base.state, project, proposal, commands), proposal.shotcut_calls
    )
