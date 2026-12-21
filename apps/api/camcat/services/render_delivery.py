from typing import Any
from uuid import UUID

from sqlalchemy.orm import Session

from camcat.domain.project import EditingProjectV2
from camcat.localization.plans import validate_dubbed_state
from camcat.models import Job, JobKind
from camcat.rendering.policy import render_profile_for_project
from camcat.repositories import JobRepository
from camcat.schemas import RenderRequest


def delivery_key(session_id: UUID, version: int, quality: str = "standard") -> str:
    return f"agent-export:{session_id}:{version}:{quality}"


def enqueue_render(
    db: Session,
    session_id: UUID,
    owner_id: str,
    document: dict[str, Any],
    request: RenderRequest,
    *,
    automatic: bool = False,
) -> Job:
    project = EditingProjectV2.model_validate(document)
    validate_dubbed_state(project, allow_detached=True)
    if not any(track.type == "video" and track.segments for track in project.timeline.tracks):
        raise ValueError("剪辑计划没有片段，无法渲染")
    profile = render_profile_for_project(project, request.quality_profile)
    key = delivery_key(session_id, request.base_version, request.quality_profile)
    return JobRepository(db).enqueue(
        owner_id=owner_id,
        kind=JobKind.RENDER,
        commit=not automatic,
        idempotency_key=key if automatic else None,
        payload={
            "session_id": str(session_id),
            "version": request.base_version,
            "renderer": request.renderer,
            "quality_profile": request.quality_profile,
            "render_profile": profile.model_dump(mode="json", by_alias=True),
        },
    )
