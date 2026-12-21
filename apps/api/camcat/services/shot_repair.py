"""Run an editor-selected local effect as a job on the render worker."""

import hashlib
import json
import time
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any
from uuid import UUID

from camcat.agent.errors import AgentInputError
from camcat.agent.shot_repair import ShotEffect
from camcat.database import SessionLocal
from camcat.domain.project import MediaSourceRef
from camcat.media.ffmpeg import probe
from camcat.media.shot_effects import apply_shot_effect
from camcat.models import Job, JobKind, JobStatus
from camcat.repositories import JobRepository, StateRepository
from camcat.services.object_store import ObjectStore


def source_prefix(session_id: str, source: MediaSourceRef) -> str:
    root = "generated" if source.retention_class == "generated" else "temporary"
    prefix = f"{root}/localization/{UUID(session_id)}/generated-video/"
    if (
        source.origin != "generated_video"
        or not source.storage_key.startswith(prefix)
        or "/" in source.storage_key.removeprefix(prefix)
    ):
        raise ValueError("generated shot does not belong to this session")
    return prefix


def submit_shot_effect(
    owner_id: str, session_id: str, source: MediaSourceRef, effect: ShotEffect
) -> tuple[MediaSourceRef, str]:
    source_prefix(session_id, source)
    payload = {
        "operation": "repair_generated_shot",
        "session_id": session_id,
        "source": source.model_dump(mode="json"),
        "effect": effect.model_dump(mode="json"),
    }
    digest = hashlib.sha256(
        json.dumps(
            [source.storage_key, source.metadata.get("sha256"), payload["effect"]], sort_keys=True
        ).encode()
    ).hexdigest()
    with SessionLocal() as db:
        StateRepository(db).current(UUID(session_id), owner_id=owner_id)
        job_id = (
            JobRepository(db)
            .enqueue(
                owner_id=owner_id,
                kind=JobKind.RENDER,
                payload=payload,
                idempotency_key=f"shot-effect-v1:{digest}",
            )
            .id
        )
    deadline = time.monotonic() + 360
    while time.monotonic() < deadline:
        with SessionLocal() as db:
            job = db.get(Job, job_id)
            if job is None:
                raise LookupError("repair job disappeared")
            if job.status == JobStatus.SUCCEEDED:
                if not job.result:
                    raise ValueError("completed repair has no result")
                return MediaSourceRef.model_validate(job.result["source"]), str(job_id)
            if job.status not in {JobStatus.QUEUED, JobStatus.RUNNING}:
                raise AgentInputError(
                    job.error or "局部修复任务已停止。", code="shot_repair_failed"
                )
        time.sleep(1)
    raise AgentInputError(f"等待局部修复任务 {job_id} 超时。", code="shot_repair_timeout")


def render_shot_effect(
    job: Job, jobs: JobRepository, object_store: ObjectStore, root: Path
) -> dict[str, Any]:
    source = MediaSourceRef.model_validate(job.payload["source"])
    effect = ShotEffect.model_validate(job.payload["effect"])
    prefix = source_prefix(job.payload["session_id"], source)
    root.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=root) as directory:
        src, out = Path(directory) / "source.mp4", Path(directory) / "edited.mp4"
        object_store.download_file(source.storage_key, src)
        jobs.checkpoint(job, "source_loaded", {"source_id": source.source_id})
        apply_shot_effect(src, out, effect)
        original, edited = probe(src), probe(out)
        if (original.width, original.height, original.has_audio) != (
            edited.width,
            edited.height,
            edited.has_audio,
        ) or abs(original.video_duration - edited.video_duration) > 0.001:
            raise ValueError("picture repair changed source geometry, timing or audio streams")
        with out.open("rb") as stream:
            digest = hashlib.file_digest(stream, "sha256").hexdigest()
        key = f"{prefix}repair-{digest}.mp4"
        jobs.checkpoint(job, "effect_verified", {"sha256": digest})
        object_store.upload_file(out, key, "video/mp4")
    derived = source.model_copy(
        update={
            "source_id": f"repair-{digest[:32]}",
            "storage_key": key,
            "metadata": {
                **source.metadata,
                "sha256": digest,
                "derived_from": source.source_id,
                "shot_effect": effect.model_dump(mode="json"),
                "repair_job_id": str(job.id),
            },
        }
    )
    return {"source": derived.model_dump(mode="json")}
