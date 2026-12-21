"""Submit one scoped revision through videostudio's existing LangGraph endpoint."""

from __future__ import annotations

from uuid import uuid4

import httpx
from pydantic import ValidationError

from camcat.agent.visual_edit import primary_segments
from camcat.resolve.context import ResolveError, ResolveTimeline, match_shot, prepare_edit
from camcat.schemas import AgentEditRequest, EditingSessionResponse


def revision_request(
    session: EditingSessionResponse, target: ResolveTimeline, instruction: str
) -> AgentEditRequest:
    from camcat.agent.scoped_edit import _explicit_positions, edit_family

    request = prepare_edit(session, target, instruction)
    if not (target.project_id and target.timeline_id and target.clip and target.clip.item_id):
        raise ResolveError("missing_ids", "请重新读取带工程和镜头 ID 的快照。")
    positions = _explicit_positions(
        request.instruction, len(primary_segments(session.state)), picture=True
    )
    if edit_family(request.instruction) != "replace_picture" or len(positions) != 1:
        raise ResolveError("wrong_instruction", "revise 只接受单个镜头的画面替换指令。")
    return request


def verify_revision(
    before: EditingSessionResponse, after: EditingSessionResponse, target: ResolveTimeline
) -> None:
    shot, old = match_shot(before, target)
    updated_shot, new = match_shot(after, target)
    previous = primary_segments(before.state)
    revised = primary_segments(after.state)
    if (
        before.editing_session_id != after.editing_session_id
        or before.state.project_id != after.state.project_id
        or after.state_version != before.state_version + 1
        or before.state.canvas != after.state.canvas
        or shot != updated_shot
        or old.segment_id != new.segment_id
        or (old.source_id, old.source_start_us, old.source_duration_us)
        == (new.source_id, new.source_start_us, new.source_duration_us)
        or previous[: shot - 1] != revised[: shot - 1]
        or previous[shot:] != revised[shot:]
    ):
        raise ResolveError(
            "unexpected_revision", "改稿结果与单镜头替换不符，请检查 videostudio 新版本。"
        )


def revise(
    api_url: str, before: EditingSessionResponse, target: ResolveTimeline, instruction: str
) -> EditingSessionResponse:
    request = revision_request(before, target, instruction)
    url = f"{api_url.rstrip('/')}/api/v1/editing/sessions/{before.editing_session_id}/agent"
    # POST can persist a version. A lost reply must never trigger an automatic resubmission.
    try:
        with httpx.Client(timeout=300, trust_env=False, follow_redirects=False) as client:
            response = client.post(
                url,
                json=request.model_dump(exclude_defaults=True),
                headers={"X-Request-ID": str(uuid4())},
            )
        if response.status_code == 409:
            raise ResolveError("stale_session", "videostudio 草稿已更新，请重新读取会话。")
        response.raise_for_status()
        updated = EditingSessionResponse.model_validate_json(response.content)
    except (httpx.HTTPError, httpx.InvalidURL, ValidationError) as exc:
        raise ResolveError(
            "agent_request_failed", "未取得有效结果，请先检查 videostudio 草稿版本。"
        ) from exc
    verify_revision(before, updated, target)
    return updated
