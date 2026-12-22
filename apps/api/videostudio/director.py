"""Closed-loop production on a single authorized project snapshot."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import UTC, datetime
from functools import partial
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any
from uuid import UUID

from camcat.agent.direction import Decision, FilmPlan, Screening, structured
from camcat.agent.errors import AgentInputError
from camcat.agent.visual_edit import primary_segments
from camcat.domain.commands import DomainEditCommand, UpdateTextSegment
from camcat.domain.project import EditingProjectV2, StrictModel, TextTrack
from camcat.domain.reducer import reduce_commands
from camcat.schemas import EditingSessionResponse

from videostudio.creation import request_for_shot
from videostudio.delivery import authorized
from videostudio.preview import Previews
from videostudio.production import Production, Selection, Take, available, catalog, check_budget
from videostudio.quality import CutReport, Finding, Trial, improves
from videostudio.recut import adjust_pacing, change_picture, locked, mix_down, swap
from videostudio.sound import Levels, read_levels


class Pass(StrictModel):
    number: int


@dataclass
class ReviewResult:
    issues: list[Finding]
    screening: Screening
    levels: Levels


DECIDE = (
    "Act as the editor after watching an actual film. Pick ONE operation from allowed for the "
    "flagged shot. Use the evidence, not the filename. If two pictures are in reverse order, "
    "choose swap_shots and give the other_shot number. If a matching unused candidate exists "
    "choose replace_clip with its positive candidate id. search_library needs a concise visual "
    "search query in instruction. If no available footage meets the requirement choose "
    "generate_video and write a precise corrected English picture prompt in instruction. Never "
    "relax the subject requirement. For pacing transfer time from a neighboring shot using "
    "signed change_s for this shot and other_shot. For a wrong caption supply corrected text "
    "only. Use stop when evidence is ambiguous or no permitted fix works. Use 0 and empty "
    "strings for unused parameters. Explain the choice in one short Chinese sentence."
)


def failed_retake(
    action: str, issue: Finding, remaining: list[Finding], error: AgentInputError
) -> Trial | None:
    """Preserve a real, already screened cut if the provider fails during a repair."""
    if action != "generate_video" or error.error_code not in {
        "generation_provider",
        "generation_timeout",
        "generation_media",
        "keyframe_review",
    }:
        return None
    return Trial(
        tool="generate_video",
        target=issue.segment_id,
        accepted=False,
        remaining=remaining,
        reason=error.public_message,
    )


class Director(Production):
    def watch(self, project: EditingProjectV2, plan: FilmPlan, previews: Previews) -> ReviewResult:
        session = EditingSessionResponse(
            editing_session_id=UUID(self.session),
            state=project,
            state_version=self.version,
            updated_at=datetime.now(UTC),
        )
        slot = Pass(number=previews.count + 1)
        video, timeline = authorized(
            "render_preview", self.version, slot, lambda: previews.render(session)
        )
        clips = primary_segments(project)

        def inspect() -> ReviewResult:
            issues = previews.inspect(session, video, timeline)
            levels = read_levels(video)
            shots = []
            for i, (clip, scene) in enumerate(zip(clips, plan.scenes, strict=True), 1):
                shots.append(
                    {
                        "shot": i,
                        "start": round(clip.timeline_start_us / 1e6, 3),
                        "end": round((clip.timeline_start_us + clip.timeline_duration_us) / 1e6, 3),
                        "picture": request_for_shot(self.brief, i, scene.picture)
                        if plan.design
                        else scene.picture,
                        "captions": [
                            cue.text
                            for t in project.timeline.tracks
                            if isinstance(t, TextTrack)
                            for cue in t.segments
                            if cue.start_us < clip.timeline_start_us + clip.timeline_duration_us
                            and cue.start_us + cue.duration_us > clip.timeline_start_us
                        ],
                    }
                )
            seen = self.reviewer.review_film(
                video,
                brief=self.brief,
                story=self.brief if plan.design else plan.story,
                shots=shots,
            )

            def flag(index: int, kind: str, evidence: str, target: str | None = None) -> None:
                c = clips[index - 1]
                item = Finding.model_validate(
                    {
                        "kind": kind,
                        "shot": index,
                        "segment_id": target or c.segment_id,
                        "start_s": c.timeline_start_us / 1e6,
                        "end_s": (c.timeline_start_us + c.timeline_duration_us) / 1e6,
                        "evidence": evidence,
                    }
                )
                if not any(x.key == item.key for x in issues):
                    issues.append(item)

            sources = {source.source_id: source for source in project.sources}
            for i, clip in enumerate(clips, 1):
                creation = sources[clip.source_id].metadata.get("creation")
                if not creation or not plan.design:
                    continue
                grade = creation["candidates"][creation["selected"] - 1]
                if grade["verdict"] == "mismatch":
                    flag(i, "visual_mismatch", grade["evidence"])
            for observation in seen.shots:
                if observation.verdict != "matches":
                    flag(
                        observation.shot,
                        "visual_mismatch"
                        if observation.verdict == "mismatch"
                        else "visual_uncertain",
                        observation.evidence,
                    )
            for note in seen.notes:
                target = None
                if note.kind == "caption_content":
                    if seen.shots and any(
                        o.shot == note.shot and o.verdict != "matches" for o in seen.shots
                    ):
                        continue
                    shot = clips[note.shot - 1]
                    target = next(
                        (
                            cue.segment_id
                            for t in project.timeline.tracks
                            if isinstance(t, TextTrack)
                            for cue in t.segments
                            if cue.start_us < shot.timeline_start_us + shot.timeline_duration_us
                            and cue.start_us + cue.duration_us > shot.timeline_start_us
                        ),
                        None,
                    )
                    if not target:
                        continue
                flag(note.shot, note.kind, note.evidence, target)
            if levels.silent and self.policy.music_required and self.policy.music:
                flag(1, "silent_audio", "用户要求配乐，但合成音轨为静音。", "mix")
            if levels.clipped:
                flag(1, "audio_level", "音轨中存在持续接近满幅的采样点。", "mix")
            return ReviewResult(issues, seen, levels)

        return authorized("inspect_video", self.version, slot, inspect)

    def decide(
        self,
        project: EditingProjectV2,
        plan: FilmPlan,
        issue: Finding,
        current: ReviewResult,
        attempted: list[Decision],
        options: dict[int, Take],
    ) -> Decision | None:
        if self.policy.focus and issue.shot != self.policy.focus:
            return None
        if self.policy.lock_text and (
            issue.kind == "caption_content" or issue.kind.startswith("subtitle_")
        ):
            return None
        if issue.kind.startswith("subtitle_"):
            return Decision(
                action="update_subtitle",
                candidate=0,
                other_shot=0,
                change_s=0,
                instruction="",
                reason="移到空闲的字幕安全区域。",
            )
        if issue.kind in ("silent_audio", "audio_level"):
            return Decision(
                action="mix_audio",
                candidate=0,
                other_shot=0,
                change_s=0,
                instruction="",
                reason="根据合成音轨的实际电平调整配乐。",
            )
        if issue.kind == "visual_uncertain":
            return None
        clips = primary_segments(project)
        clip = clips[issue.shot - 1]
        allowed = []
        if issue.kind == "caption_content":
            allowed.append("update_subtitle")
        elif not locked(project, clip):
            if issue.kind == "pacing" and len(clips) > 1 and not self.policy.focus:
                allowed.append("adjust_pacing")
            if (
                not self.policy.focus
                and not self.policy.sources
                and len(clips) > 1
                and not any(d.action == "swap_shots" for d in attempted)
            ):
                allowed.append("swap_shots")
            if options:
                allowed.append("replace_clip")
            if (
                self.retrieval
                and self.permitted(project, issue.shot, "licensed_library")
                and not any(d.action == "search_library" for d in attempted)
            ):
                allowed.append("search_library")
            if (
                self.generator
                and self.permitted(project, issue.shot, "generated_video")
                and clip.source_duration_us <= 7_500_000
                and sum(d.action == "generate_video" for d in attempted) < 2
            ):
                allowed.append("generate_video")
            if self.policy.focus == issue.shot and self.policy.regenerate:
                if "generate_video" not in allowed:
                    return None
                return Decision(
                    action="generate_video",
                    candidate=0,
                    other_shot=0,
                    change_s=0,
                    instruction=plan.scenes[issue.shot - 1].prompt,
                    reason="按要求重新生成指定镜头，保留其他镜头、字幕和配乐。",
                )
        if not allowed:
            return None
        advice = structured(
            self.llm,
            Decision,
            DECIDE,
            {
                "brief": self.brief,
                "target": issue.model_dump(),
                "required": [
                    request_for_shot(self.brief, i, s.picture) if plan.design else s.picture
                    for i, s in enumerate(plan.scenes, 1)
                ],
                "seen": current.screening.model_dump(),
                "allowed": allowed + ["stop"],
                "unused": [v.card(k) for k, v in list(options.items())[:32]],
                "rejected": [d.model_dump() for d in attempted],
            },
        )
        if advice.action == "stop":
            return None
        if advice.action not in allowed:
            return None
        if advice.action == "update_subtitle" and any(
            d.instruction == advice.instruction for d in attempted
        ):
            return None
        if advice.action in {"swap_shots", "adjust_pacing"} and len(clips) == 2:
            advice = advice.model_copy(update={"other_shot": 3 - issue.shot})
        return advice

    def permitted(self, project: EditingProjectV2, shot: int, origin: str) -> bool:
        refs = {s.source_id: s.origin for s in project.sources}
        clips = primary_segments(project)
        return self.policy.permits_replacement(
            [refs[c.source_id] for c in clips],
            [c.timeline_duration_us for c in clips],
            "user_upload" in refs.values(),
            shot,
            origin,
        )

    def propose(
        self,
        project: EditingProjectV2,
        plan: FilmPlan,
        issue: Finding,
        decision: Decision,
        previews: Previews,
        options: dict[int, Take],
        turn: int,
        attempted: list[Decision],
    ) -> list[DomainEditCommand]:
        action = decision.action
        shot = issue.shot
        clip = primary_segments(project)[shot - 1]
        scene = plan.scenes[shot - 1]
        length = clip.source_duration_us
        if action == "swap_shots":
            return authorized(
                action,
                self.version,
                decision,
                lambda: swap(project, shot, decision.other_shot, previews),
            )
        if action == "adjust_pacing":
            return authorized(
                action,
                self.version,
                decision,
                lambda: adjust_pacing(
                    project, shot, decision.other_shot, decision.change_s, previews
                ),
            )
        if action == "update_subtitle":
            cue = next(
                (
                    c
                    for t in project.timeline.tracks
                    if isinstance(t, TextTrack)
                    for c in t.segments
                    if c.segment_id == issue.segment_id
                ),
                None,
            )
            if not cue:
                return []
            if issue.kind == "caption_content":
                if (
                    cue.text in self.brief
                    or not decision.instruction.strip()
                    or len(decision.instruction) > 100
                ):
                    return []
                edit = UpdateTextSegment(
                    segment_id=cue.segment_id, text=decision.instruction.strip()
                )
            else:
                places = [y for y in (0.88, 0.22, 0.68) if (cue.style.x, cue.style.y) != (0.5, y)]
                if len(attempted) >= len(places):
                    return []
                edit = UpdateTextSegment(segment_id=cue.segment_id, x=0.5, y=places[len(attempted)])
            return authorized(action, self.version, edit, lambda: [edit])
        if action == "mix_audio":
            if self.policy.preserve_audio or self.policy.mute:
                return []
            if issue.kind == "silent_audio":
                total = sum(s.timeline_duration_us for s in primary_segments(project))
                return self.music(project, total, "calm")
            return authorized(action, self.version, decision, lambda: mix_down(project))
        take = None
        if action == "replace_clip":
            take = options.get(decision.candidate)
        if action == "search_library":
            take = self.search(
                shot, scene, length, {s.source_id for s in project.sources}, decision.instruction
            )
        if action == "generate_video":
            take = self.generate(project, shot, scene, length, turn + 1, decision.instruction)
        if take is None:
            return []
        ref = take
        return authorized(
            "replace_clip",
            self.version,
            Selection(shot=shot, duration_us=length, query=ref.ref.source_id),
            lambda: change_picture(project, clip, ref, previews),
        )

    def review(
        self, project: EditingProjectV2, plan: FilmPlan
    ) -> tuple[list[DomainEditCommand], dict[str, Any]]:
        self.board = plan.design
        if self.board:
            self.board.validate_shots(len(plan.scenes))
        if not primary_segments(project) or len(primary_segments(project)) != len(plan.scenes):
            raise AgentInputError("分镜和主轨的镜头数量不一致。", code="director_coverage")
        if not check_budget(project, self.policy):
            raise AgentInputError("当前分镜超出了原片与外部素材的占比要求。", code="director_ratio")
        with TemporaryDirectory(dir=self.root) as work:
            previews = Previews(Path(work), self.store, None, None, None)
            best = self.watch(project, plan, previews)
            initial = best.issues
            edits: list[DomainEditCommand] = []
            history: list[Trial] = []
            provider_failure = ""
            tried: dict[tuple[str, str], list[Decision]] = {}
            blocked: set[tuple[str, str]] = set()
            while best.issues and len(history) < 3:
                issue = next((i for i in best.issues if i.key not in blocked), None)
                if issue is None:
                    break
                attempts = tried.setdefault(issue.key, [])
                options: dict[int, Take] = {}
                if issue.kind in ("narrative", "visual_mismatch", "duplicate_shot"):
                    clips = primary_segments(project)
                    length = clips[issue.shot - 1].source_duration_us
                    parameters = Selection(
                        shot=issue.shot,
                        duration_us=length,
                        query=plan.scenes[issue.shot - 1].picture,
                    )
                    options = authorized(
                        "search_clips",
                        self.version,
                        parameters,
                        partial(available, catalog(project), clips, length),
                    )
                    options = {
                        k: v
                        for k, v in options.items()
                        if not any(d.candidate == k for d in attempts)
                        and self.permitted(project, issue.shot, v.ref.origin)
                    }
                decision = self.decide(project, plan, issue, best, attempts, options)
                if not decision or decision.action == "stop":
                    blocked.add(issue.key)
                    continue
                try:
                    commands = self.propose(
                        project,
                        plan,
                        issue,
                        decision,
                        previews,
                        options,
                        len(history) + 1,
                        attempts,
                    )
                except AgentInputError as exc:
                    failed = failed_retake(decision.action, issue, best.issues, exc)
                    if failed is None:
                        raise
                    history.append(failed)
                    provider_failure = failed.reason
                    break
                attempts.append(decision)
                candidate = reduce_commands(project, commands).project if commands else project
                accepted = False
                checked = best
                if commands and check_budget(candidate, self.policy):
                    checked = self.watch(candidate, plan, previews)
                    accepted = authorized(
                        "compare_versions",
                        self.version,
                        Pass(number=previews.count),
                        partial(improves, best.issues, checked.issues, target=issue.segment_id),
                    )
                history.append(
                    Trial(
                        tool=decision.action,
                        target=issue.segment_id,
                        accepted=accepted,
                        remaining=checked.issues,
                        reason=decision.reason,
                    )
                )
                if accepted:
                    edits.extend(commands)
                    project = candidate
                    best = checked
                elif (not commands or issue.kind == "caption_content") and decision.action in {
                    "update_subtitle",
                    "mix_audio",
                }:
                    blocked.add(issue.key)
            report = CutReport(
                repair_requested=True,
                initial=initial,
                remaining=best.issues,
                rounds=history,
                previews=previews.count,
                checked_frames=previews.checked,
                semantic_shot=None,
            )
            summary = report.summary()
            if provider_failure:
                summary += " 重拍中止。" + provider_failure
            if report.remaining and self.policy.export:
                summary += " 已保留草稿，自动导出暂停。"
            final = primary_segments(project)
            origins = {s.source_id: s.origin for s in project.sources}
            creations = {
                s.source_id: s.metadata["creation"]
                for s in project.sources
                if "creation" in s.metadata
            }
            detail = {
                **report.model_dump(mode="json"),
                "summary": summary,
                "story": best.screening.story,
                "audio": best.levels.model_dump(),
                "observations": [o.model_dump() for o in best.screening.shots],
                "scenes": [
                    {
                        "shot": i,
                        "picture": scene.picture,
                        "start_s": v.timeline_start_us / 1e6,
                        "end_s": (v.timeline_start_us + v.timeline_duration_us) / 1e6,
                        "origin": origins[v.source_id],
                        **(
                            {"creation": creations[v.source_id]} if v.source_id in creations else {}
                        ),
                    }
                    for i, (v, scene) in enumerate(zip(final, plan.scenes, strict=True), 1)
                ],
            }
            return edits, detail
