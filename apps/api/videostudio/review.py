"""Preview, propose a single focused repair and keep only verified improvements."""

from __future__ import annotations

import asyncio
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

from camcat.agent.errors import AgentInputError
from camcat.agent.visual_edit import (
    VisualRequirement,
    primary_segments,
    review_segment,
    separate_embedded_audio,
)
from camcat.domain.commands import DomainEditCommand, ReplaceSegmentMedia, UpdateTextSegment
from camcat.domain.project import TextTrack, VideoTrack
from camcat.domain.reducer import reduce_commands
from camcat.schemas import EditingSessionResponse
from camcat.services.object_store import ObjectStore
from camcat.services.visual_edit_review import VisualEditReviewer
from camcat.timeline.schemas import CompiledTimelineV2
from mcp import ClientSession
from mcp.server.fastmcp import FastMCP

from videostudio import edit
from videostudio.draft import shot_at
from videostudio.live import connected, invoke
from videostudio.mcp_utils import READ, WRITE
from videostudio.preview import Previews
from videostudio.quality import CutReport, Finding, Trial, improves
from videostudio.server import describe


class Review:
    def __init__(self, session: EditingSessionResponse, previews: Previews):
        self.current = session
        self.previews = previews
        self.commands: list[DomainEditCommand] = []
        self.proposal: list[DomainEditCommand] = []
        self.tried: set[tuple[str, str]] = set()
        self.matches: dict[int, list[tuple[str, int]]] = {}
        self.tried_clips: set[tuple[str, str, int]] = set()
        self.known: list[Finding] = []
        self.observed: list[Finding] | None = None
        self.output: tuple[Path, CompiledTimelineV2] | None = None
        self.server = FastMCP("videostudio", log_level="WARNING")
        self.register()

    def draft(self) -> EditingSessionResponse:
        if not self.proposal:
            return self.current
        project = reduce_commands(self.current.state, self.proposal).project
        return self.current.model_copy(update={"state": project})

    def check(self, version: int) -> None:
        if version != self.current.state_version or self.proposal:
            raise ValueError("当前版本或待检查的方案已变化。")

    def alternatives(self, shot: int) -> list[tuple[str, int]]:
        clip = shot_at(self.current, shot)
        project = self.current.state
        used = [s for t in project.timeline.tracks if isinstance(t, VideoTrack) for s in t.segments]
        edges = project.timeline.transitions
        if clip.speed != 1 or any(
            clip.segment_id in (t.left_segment_id, t.right_segment_id) for t in edges
        ):
            return []
        length = clip.source_duration_us
        windows: dict[str, list[int]] = {}
        for scene in project.metadata.get("source_segments", []):
            start = round(float(scene["start_time"]) * 1_000_000)
            end = round(float(scene["end_time"]) * 1_000_000)
            if start >= 0 and end - start >= length:
                windows.setdefault(str(scene["media_id"]), []).append(start)
        options: list[tuple[str, int]] = []
        for ref in project.sources:
            if ref.origin not in {"user_upload", "generated_video"}:
                continue
            sid = ref.source_id
            if not self.previews.store and sid not in self.previews.local:
                continue
            occupied = [s for s in used if s.source_id == sid]
            starts = windows.get(sid) or ([] if occupied else [0])
            for start in dict.fromkeys(starts):
                if (clip.segment_id, sid, start) in self.tried_clips:
                    continue
                if any(
                    s.source_start_us < start + length
                    and start < s.source_start_us + s.source_duration_us
                    for s in occupied
                ):
                    continue
                source = self.previews.source(ref)
                if source.ref.video_codec and source.ref.duration_us >= start + length:
                    options.append((sid, start))
                if len(options) == 3:
                    return options
        return options

    def register(self) -> None:
        @self.server.tool(annotations=READ)
        def get_timeline() -> dict[str, Any]:
            """Read the authorized version and visible shot numbers."""
            return describe(self.current, 1)

        @self.server.tool(annotations=READ)
        async def render_preview(base_version: int) -> dict[str, Any]:
            """Render a temporary composite with the actual subtitles, transitions and audio."""
            if base_version != self.current.state_version:
                raise ValueError("错误的草稿版本。")
            self.output = await asyncio.to_thread(self.previews.render, self.draft())
            return {"pass_id": self.previews.count, "frames": self.output[1].frame_count}

        @self.server.tool(annotations=READ)
        async def inspect_video(pass_id: int) -> dict[str, Any]:
            """Inspect only the latest verified preview, never a model-supplied URL."""
            if not self.output or pass_id != self.previews.count:
                raise ValueError("无效的预览。")
            self.observed = await asyncio.to_thread(
                self.previews.inspect, self.draft(), *self.output
            )
            self.output = None
            if not self.proposal:
                self.known = self.observed
            return {"issues": [i.model_dump(mode="json") for i in self.observed]}

        @self.server.tool(annotations=READ)
        async def search_clips(shot: int) -> dict[str, Any]:
            """Find unused shots long enough to cover this cut in the current project."""
            self.matches[shot] = await asyncio.to_thread(self.alternatives, shot)
            return {
                "candidates": [
                    {"source_id": sid, "source_start_us": start}
                    for sid, start in self.matches[shot]
                ]
            }

        @self.server.tool(annotations=WRITE)
        def replace_clip(
            base_version: int, shot: int, source_id: str, source_start_us: int
        ) -> dict[str, Any]:
            """Swap picture only. Preserve the existing dialogue, gain and cut points."""
            self.check(base_version)
            if (source_id, source_start_us) not in self.matches.get(shot, []):
                raise ValueError("替换素材不在本次可用范围内。")
            clip = shot_at(self.current, shot)
            has_audio = bool(self.previews.loaded[clip.source_id].ref.audio_codec)
            self.observed = None
            self.proposal = [
                *separate_embedded_audio(self.current.state, clip, clip, has_audio=has_audio),
                edit.replace(self.current, shot, source_id, source_start_us / 1_000_000),
            ]
            self.tried_clips.add((clip.segment_id, source_id, source_start_us))
            return {"pending": True}

        @self.server.tool(annotations=WRITE)
        def update_subtitle(base_version: int, segment_id: str, y: float) -> dict[str, Any]:
            """Move a flagged caption to a safe anchor, preserving text and timing."""
            self.check(base_version)
            if y not in (0.88, 0.22, 0.68) or not any(
                i.segment_id == segment_id and i.kind.startswith("subtitle_") for i in self.known
            ):
                raise ValueError("无效的字幕位置或目标。")
            self.observed = None
            self.proposal = [UpdateTextSegment(segment_id=segment_id, x=0.5, y=y)]
            self.tried.add((segment_id, str(y)))
            return {"pending": True}

        @self.server.tool(annotations=WRITE)
        def compare_versions(base_version: int) -> dict[str, Any]:
            """Keep a trial only if it removed problems without introducing a new one."""
            if (
                base_version != self.current.state_version
                or not self.proposal
                or self.output
                or self.observed is None
            ):
                raise ValueError("无法比较预览。")
            target = self.proposal[-1]
            if not isinstance(target, (ReplaceSegmentMedia, UpdateTextSegment)):
                raise ValueError("缺少本轮要检查的画面或字幕。")
            accepted = improves(self.known, self.observed, target=target.segment_id)
            if accepted:
                self.current = self.draft()
                self.commands.extend(self.proposal)
                self.known = self.observed
            self.proposal = []
            self.matches.clear()
            return {"accepted": accepted}

    async def propose(
        self,
        client: ClientSession,
        issue: Finding,
        base: int,
    ) -> Trial | None:
        if issue.kind.startswith("subtitle_"):
            cue = next(
                (
                    s
                    for track in self.current.state.timeline.tracks
                    if isinstance(track, TextTrack)
                    for s in track.segments
                    if s.segment_id == issue.segment_id
                ),
                None,
            )
            if not cue:
                return None
            for y in (0.88, 0.22, 0.68):
                if (cue.style.x, cue.style.y) == (0.5, y) or (cue.segment_id, str(y)) in self.tried:
                    continue
                await invoke(
                    client,
                    "update_subtitle",
                    {
                        "base_version": base,
                        "segment_id": cue.segment_id,
                        "y": y,
                    },
                )
                return Trial(
                    tool="update_subtitle", target=cue.segment_id, accepted=False, remaining=[]
                )
        elif issue.kind in {"duplicate_shot", "visual_mismatch"}:
            found = await invoke(client, "search_clips", {"shot": issue.shot})
            if candidates := found["candidates"]:
                await invoke(
                    client,
                    "replace_clip",
                    {
                        "base_version": base,
                        "shot": issue.shot,
                        **candidates[0],
                    },
                )
                return Trial(
                    tool="replace_clip", target=issue.segment_id, accepted=False, remaining=[]
                )
        return None

    async def run(self, client: ClientSession, repair: bool) -> CutReport:
        timeline = await invoke(client, "get_timeline", {})
        base = timeline["base_version"]

        async def watch() -> list[Finding]:
            preview = await invoke(client, "render_preview", {"base_version": base})
            result = await invoke(client, "inspect_video", {"pass_id": preview["pass_id"]})
            return [Finding.model_validate(v) for v in result["issues"]]

        initial = await watch()
        best = initial
        history: list[Trial] = []
        while repair and best and len(history) < 3:
            for issue in best:
                trial = await self.propose(client, issue, base)
                if trial:
                    break
            else:
                break
            checked = await watch()
            decision = await invoke(client, "compare_versions", {"base_version": base})
            if decision["accepted"]:
                best = checked
            history.append(
                trial.model_copy(
                    update={
                        "accepted": decision["accepted"],
                        "remaining": checked,
                    }
                )
            )
        target = self.previews.target
        return CutReport(
            repair_requested=repair,
            initial=initial,
            remaining=best,
            rounds=history,
            previews=self.previews.count,
            checked_frames=self.previews.checked,
            semantic_shot=(
                len(primary_segments(self.current.state)) if target.shot == "last" else target.shot
            )
            if target
            else None,
        )


def review_cut(
    session: EditingSessionResponse,
    *,
    root: Path,
    repair: bool,
    media: dict[str, Path] | None = None,
    store: ObjectStore | None = None,
    reviewer: VisualEditReviewer | None = None,
    target: VisualRequirement | None = None,
) -> tuple[list[DomainEditCommand], CutReport]:
    if not primary_segments(session.state):
        raise AgentInputError("请先在主轨放入视频。", code="review_empty")
    if target and not reviewer:
        raise AgentInputError("请配置视觉服务后再检查指定画面。", code="review_provider")
    if target:
        review_segment(session.state, target)
    root.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=root) as folder:
        previews = Previews(Path(folder), store, media, reviewer, target)
        task = Review(session, previews)
        report = connected(task.server, lambda client: task.run(client, repair))
        return task.commands, report
