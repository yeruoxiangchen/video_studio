"""Publish a separate Shotcut edit without changing the saved web timeline."""

from __future__ import annotations

from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

from camcat.domain.project import Transform
from camcat.domain.shotcut import CodeRevision
from camcat.models import Job
from camcat.rendering.fingerprint import sha256_file
from camcat.rendering.materialization import MaterializedSources
from camcat.rendering.verification import VerificationLevel
from camcat.repositories import JobRepository
from camcat.services.object_store import ObjectStore
from camcat.timeline.schemas import CompiledTimelineV2

from videostudio.code_project import finish
from videostudio.shotcut import Cut, Plan, render


def needs_mixdown(timeline: CompiledTimelineV2) -> bool:
    """Preserve existing overlays, soundtrack, effects and gaps in the base cut."""
    if (
        len(timeline.video_tracks) != 1
        or timeline.transitions
        or any(track.segments for track in timeline.text_tracks)
        or any(track.segments for track in timeline.audio_tracks)
    ):
        return True
    cursor = 0
    for segment in timeline.video_tracks[0].segments:
        if (
            segment.timeline_start_frame != cursor
            or segment.speed != 1
            or segment.audio_volume != 1
            or segment.transform != Transform()
        ):
            return True
        cursor += segment.timeline_duration_frames
    return cursor != timeline.frame_count


def publish(
    *,
    job: Job,
    jobs: JobRepository,
    store: ObjectStore,
    timeline: CompiledTimelineV2,
    sources: MaterializedSources,
    job_dir: Path,
    original_render: Path | None,
    expires_at: datetime | None,
    timeout: float,
    heartbeat: Callable[[], None],
) -> dict[str, Any]:
    plan = Plan.model_validate(job.payload["shotcut_plan"])
    if expires_at is not None and expires_at <= datetime.now(UTC):
        raise ValueError("原片已过期，请重新上传。")
    canvas = timeline.canvas
    fps = canvas.fps_num / canvas.fps_den
    cuts: list[Cut] = []
    segments = timeline.video_tracks[0].segments
    for i, segment in enumerate(segments):
        if original_render is None:
            start = segment.visible_source_start_us / 1e6
            cuts.append(
                Cut(
                    sources[segment.source_id].local_path,
                    start,
                    start + segment.visible_source_duration_us / 1e6,
                )
            )
        else:
            # Partition the already verified master once, including gaps and transitions.
            begin = segment.timeline_start_frame if i else 0
            end = (
                segments[i + 1].timeline_start_frame
                if i + 1 < len(segments)
                else timeline.frame_count
            )
            cuts.append(Cut(original_render, begin / fps, end / fps))
    jobs.checkpoint(job, "shotcut_started", {"operations": len(plan.actions)})
    with TemporaryDirectory(dir=job_dir, prefix="shotcut-") as tmp:
        result = render(
            Path(tmp),
            cuts,
            plan,
            width=canvas.width,
            height=canvas.height,
            fps=fps,
            timeout=timeout,
            heartbeat=heartbeat,
        )
        heartbeat()
        jobs.checkpoint(job, "shotcut_verified", {"tools": result.tools, "frames": result.frames})
        revision = None
        if raw := job.payload.get("code_revision"):
            revision = CodeRevision.model_validate(raw)
            result = finish(result, revision, Path(tmp), heartbeat, timeout)
            jobs.checkpoint(job, "program_exported", {"backend": revision.backend})
        sid = str(timeline.session_id)
        if expires_at is not None and expires_at <= datetime.now(UTC):
            raise ValueError("原片已过期，请重新上传。")
        output_key = f"renders/{sid}/v{timeline.state_version}/{job.id}.mp4"
        # This ZIP contains source footage. Retain it with the session inputs.
        prefix = "temporary" if expires_at is not None else "generated"
        archive_key = f"{prefix}/localization/{sid}/shotcut/{job.id}.zip"
        store.upload_file(result.archive, archive_key, "application/zip")
        if expires_at is not None and expires_at <= datetime.now(UTC):
            store.delete_key(archive_key)
            raise ValueError("原片已过期，请重新上传。")
        store.upload_file(result.movie, output_key, "video/mp4")
        jobs.checkpoint(job, "artifact_uploaded", {"output_key": output_key})
        return {
            "session_id": sid,
            "state_version": timeline.state_version,
            "state_hash": timeline.state_hash,
            "compiled_timeline_hash": timeline.compiled_hash,
            "output_key": output_key,
            "renderer": revision.backend if revision else "shotcut",
            **({"code_backend": revision.backend} if revision else {}),
            "shotcut_tools": result.tools,
            "tracking": result.timeline.get("tracking", []),
            "feedback": result.timeline.get("feedback", []),
            "shotcut_plan": plan.model_dump(mode="json"),
            "shotcut_archive_key": archive_key,
            "shotcut_expires_at": expires_at.isoformat() if expires_at else None,
            "shotcut_mixdown": original_render is not None,
            "duration_seconds": result.frames / fps,
            "width": canvas.width,
            "height": canvas.height,
            "file_size": result.movie.stat().st_size,
            "output_sha256": sha256_file(result.movie),
            "verification_status": VerificationLevel.DECODE_VALID.value,
            "full_decode_succeeds": True,
            "expected_frames": result.expected,
            "actual_frames": result.frames,
            "frame_delta": result.frames - result.expected,
            "duration_delta_seconds": result.frames / fps - result.timeline["duration_s"],
        }
