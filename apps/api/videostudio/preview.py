"""Build short-lived previews from server-owned media with the delivery renderer."""

from __future__ import annotations

from pathlib import Path

from camcat.agent.visual_edit import VisualRequirement, review_segment
from camcat.domain.project import EditingProjectV2, MediaSourceRef, TextTrack
from camcat.rendering.build import RenderBuildService
from camcat.rendering.doctor import inspect_capabilities
from camcat.rendering.ffmpeg_renderer import FFmpegRenderer
from camcat.rendering.fingerprint import MediaFingerprintError, fingerprint_media
from camcat.rendering.materialization import MaterializedMedia, MaterializedSources
from camcat.rendering.policy import render_profile_for_project
from camcat.rendering.verification import verify_output
from camcat.schemas import EditingSessionResponse
from camcat.services.object_store import ObjectStore
from camcat.services.visual_edit_review import VisualEditReviewer
from camcat.timeline.compiler import TimelineCompilerV2
from camcat.timeline.schemas import CompiledTimelineV2

from videostudio.quality import Finding, inspect_preview


def preview_project(project: EditingProjectV2) -> EditingProjectV2:
    canvas = project.canvas
    ratio = min(1.0, 768 / max(canvas.width, canvas.height))
    if ratio == 1.0:
        return project
    draft = project.model_copy(deep=True)
    tracks = []
    for track in draft.timeline.tracks:
        if isinstance(track, TextTrack):
            cues = []
            for cue in track.segments:
                style = cue.style.model_copy(
                    update={
                        "size": max(1, round(cue.style.size * ratio)),
                        "border_width": cue.style.border_width * ratio,
                    }
                )
                cues.append(cue.model_copy(update={"style": style}))
            track = track.model_copy(update={"segments": cues})
        tracks.append(track)
    return draft.model_copy(
        update={
            "canvas": canvas.model_copy(
                update={
                    "width": max(16, round(canvas.width * ratio / 2) * 2),
                    "height": max(16, round(canvas.height * ratio / 2) * 2),
                }
            ),
            "timeline": draft.timeline.model_copy(update={"tracks": tracks}),
        }
    )


class Previews:
    def __init__(
        self,
        work: Path,
        store: ObjectStore | None,
        media: dict[str, Path] | None,
        reviewer: VisualEditReviewer | None,
        target: VisualRequirement | None,
    ):
        self.work = work
        self.store = store
        self.local = media or {}
        self.reviewer = reviewer
        self.target = target
        self.loaded: MaterializedSources = {}
        self.clean: tuple[EditingProjectV2, Path] | None = None
        self.count = self.checked = 0
        self.capabilities = inspect_capabilities(
            work, renderer_implementation_version=FFmpegRenderer.VERSION
        )

    def source(self, ref: MediaSourceRef) -> MaterializedMedia:
        if ref.source_id not in self.loaded:
            if self.store is not None:
                path = self.work / f"input-{len(self.loaded)}.media"
                self.store.download_file(ref.storage_key, path)
            else:
                path = self.local[ref.source_id]
            file = fingerprint_media(
                path,
                media_id=ref.source_id,
                storage_key=ref.storage_key,
                retention_class=ref.retention_class,
            )
            if ref.origin in {"generated_video", "generated_audio"} and (
                ref.metadata.get("sha256") and file.ref.sha256 != ref.metadata["sha256"]
            ):
                raise MediaFingerprintError("生成素材与项目记录不一致。")
            self.loaded[ref.source_id] = file
        return self.loaded[ref.source_id]

    def render(self, session: EditingSessionResponse) -> tuple[Path, CompiledTimelineV2]:
        project = preview_project(session.state)
        output, timeline = self._render(session, project, self.work / f"pass-{self.count}")
        if timeline.text_tracks:
            # A caption can hide the very face we need to find. Cache the picture
            # layer while trying different text positions on this same video.
            tracks = [t for t in project.timeline.tracks if not isinstance(t, TextTrack)]
            clean = project.model_copy(
                update={"timeline": project.timeline.model_copy(update={"tracks": tracks})}
            )
            if self.clean is None or self.clean[0] != clean:
                path, _ = self._render(session, clean, self.work / f"picture-{self.count}")
                self.clean = clean, path
        else:
            self.clean = None
        self.count += 1
        return output, timeline

    def _render(
        self, session: EditingSessionResponse, project: EditingProjectV2, directory: Path
    ) -> tuple[Path, CompiledTimelineV2]:
        used = {
            clip.source_id
            for track in project.timeline.tracks
            if track.type != "text"
            for clip in track.segments
        }
        sources = {s.source_id: self.source(s) for s in project.sources if s.source_id in used}
        profile = render_profile_for_project(project, "preview")
        timeline = TimelineCompilerV2(profile).compile(
            session_id=session.editing_session_id,
            state_version=session.state_version,
            project=project,
            sources=sources,
        )
        directory.mkdir()
        build = RenderBuildService().create(
            directory / "build",
            timeline=timeline,
            profile=profile,
            capability=self.capabilities,
        )
        output = directory / "cut.mp4"
        FFmpegRenderer().render(build, sources, output)
        verify_output(build, output)
        return output, timeline

    def inspect(
        self, session: EditingSessionResponse, video: Path, timeline: CompiledTimelineV2
    ) -> list[Finding]:
        issues, frames = inspect_preview(video, timeline, self.clean[1] if self.clean else None)
        self.checked += frames
        if not self.target:
            return issues
        shot = review_segment(session.state, self.target)
        start = shot.timeline_start_us / 1e6
        end = start + shot.timeline_duration_us / 1e6
        if self.reviewer is None:
            raise ValueError("内容复检需要视觉服务。")
        verdict = self.reviewer.review_preview(
            video, start=start, end=end, description=self.target.description
        )
        if verdict.verdict != "matches":
            issues.append(
                Finding(
                    kind="visual_uncertain"
                    if verdict.verdict == "uncertain"
                    else "visual_mismatch",
                    segment_id=shot.segment_id,
                    shot=len(timeline.video_tracks[0].segments)
                    if self.target.shot == "last"
                    else self.target.shot,
                    start_s=start,
                    end_s=end,
                    evidence=verdict.evidence,
                )
            )
        return issues
