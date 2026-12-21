from __future__ import annotations

from typing import Any
from uuid import UUID

from sqlalchemy import select

from camcat.database import SessionLocal
from camcat.domain.commands import DomainEditCommand
from camcat.domain.state_patch import PatchConflict
from camcat.models import EditingSession
from camcat.repositories import StateRepository
from camcat.schemas import RenderRequest
from camcat.services.render_delivery import enqueue_render


class StatePersistenceService:
    """Side-effect boundary used only by the LangGraph persistence node."""

    def persist(
        self,
        *,
        session_id: str,
        owner_id: str,
        base_version: int,
        commands: list[DomainEditCommand],
        reason: str,
        plan_version: int | None = None,
    ) -> tuple[int, dict[str, Any]]:
        with SessionLocal() as db:
            state, _ = StateRepository(db).apply_commands(
                session_id=UUID(session_id),
                owner_id=owner_id,
                base_version=base_version,
                commands=commands,
                actor="camcat-agent",
                reason=reason,
                plan_version=plan_version,
            )
            return state.version, state.document

    def deliver(
        self,
        *,
        session_id: str,
        owner_id: str,
        base_version: int,
        commands: list[DomainEditCommand],
        reason: str,
        plan_version: int | None = None,
        export: bool = True,
        shotcut_plan: dict[str, Any] | None = None,
    ) -> tuple[int, dict[str, Any], str | None]:
        sid = UUID(session_id)
        with SessionLocal.begin() as db:
            repo = StateRepository(db)
            if commands:
                state, _ = repo.apply_commands(
                    session_id=sid,
                    owner_id=owner_id,
                    base_version=base_version,
                    commands=commands,
                    actor="camcat-agent",
                    reason=reason,
                    plan_version=plan_version,
                    commit=False,
                )
            else:
                db.scalar(
                    select(EditingSession)
                    .where(EditingSession.id == sid, EditingSession.owner_id == owner_id)
                    .with_for_update()
                )
                _, state = repo.current(sid, owner_id=owner_id)
                if state.version != base_version:
                    raise PatchConflict(
                        expected_version=base_version, current_version=state.version
                    )
            job = (
                enqueue_render(
                    db,
                    sid,
                    owner_id,
                    state.document,
                    RenderRequest(base_version=state.version),
                    automatic=True,
                    shotcut_plan=shotcut_plan,
                )
                if export
                else None
            )
            return state.version, state.document, str(job.id) if job else None
