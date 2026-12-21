"""Private, one-use capabilities for the graph's generation and delivery nodes."""

from __future__ import annotations

import asyncio
from collections.abc import Callable
from typing import Any

from camcat.agent.errors import AgentInputError
from camcat.domain.project import MediaSourceRef, StrictModel
from camcat.media.orbit import OrbitMotion
from mcp import ClientSession
from mcp.server.fastmcp import FastMCP
from pydantic import BaseModel, Field

from videostudio.live import connected, invoke
from videostudio.mcp_utils import READ, WRITE

Delivery = tuple[int, dict[str, Any], str | None]


class Shot(StrictModel):
    duration_us: int = Field(gt=0)
    portrait: bool
    prompt: str = Field(min_length=1)
    negative_prompt: str


class Orbit(StrictModel):
    duration_us: int = Field(gt=0)
    portrait: bool
    motion: OrbitMotion


class Export(StrictModel):
    base_version: int = Field(ge=1)


def _dispatch[T](
    name: str,
    version: int,
    payload: BaseModel,
    operation: Callable[..., T],
    receipt: Callable[[T], dict[str, Any]],
) -> T:
    # The MCP client gets a receipt. Storage credentials, reference media, the
    # project and the service result never cross the protocol boundary.
    server = FastMCP("videostudio", log_level="WARNING")
    result: list[T] = []
    failure: list[Exception] = []
    requested = payload.model_dump(mode="json")

    @server.tool(
        name=name,
        annotations=READ
        if name
        in {"search_clips", "search_library", "inspect_video", "compare_versions", "render_preview"}
        else WRITE,
    )
    async def run(base_version: int, parameters: dict[str, Any]) -> dict[str, Any]:
        """Execute the graph-approved operation once on the pinned project version."""
        if base_version != version or parameters != requested or result or failure:
            raise ValueError("Unexpected operation or version")
        validated = type(payload).model_validate(parameters)
        try:
            value = await asyncio.to_thread(operation, **dict(validated))
        except Exception as exc:
            failure.append(exc)
            # Keep provider details out of MCP responses and preserve the original
            # exception type (including HTTP 409 conflicts) at the API boundary.
            raise ValueError("videostudio operation failed") from None
        result.append(value)
        return receipt(value)

    async def call(client: ClientSession) -> T:
        try:
            await invoke(client, name, {"base_version": version, "parameters": requested})
        except AgentInputError:
            if failure:
                raise failure[0] from None
            raise
        return result[0]

    return connected(server, call)


def authorized[T](name: str, version: int, payload: BaseModel, operation: Callable[[], T]) -> T:
    """The validated parameters and their pre-authorized implementation are bound for one call."""
    return _dispatch(name, version, payload, lambda **_: operation(), lambda _: {"completed": True})


def generate_source(
    provider: Callable[..., MediaSourceRef],
    *,
    base_version: int,
    duration_us: int,
    portrait: bool,
    motion: OrbitMotion | None = None,
    prompt: str = "",
    negative_prompt: str = "",
    **context: Any,
) -> MediaSourceRef:
    """Pass shot parameters over MCP while keeping guides and idempotency keys private."""
    shot: Shot | Orbit
    if motion:
        shot = Orbit(motion=motion, duration_us=duration_us, portrait=portrait)
    else:
        shot = Shot(
            prompt=prompt,
            negative_prompt=negative_prompt,
            duration_us=duration_us,
            portrait=portrait,
        )
    return _dispatch(
        "render_orbit" if motion else "generate_video",
        base_version,
        shot,
        lambda **args: provider(**context, **args),
        lambda source: {"source_id": source.source_id, "origin": source.origin},
    )


def render_video(
    deliver: Callable[..., Delivery], *, base_version: int, **context: Any
) -> Delivery:
    """Save and enqueue in the existing single transaction, without a second render."""
    return _dispatch(
        "render_video",
        base_version,
        Export(base_version=base_version),
        lambda **args: deliver(**context, **args),
        lambda data: {"version": data[0], "render_job_id": data[2]},
    )
