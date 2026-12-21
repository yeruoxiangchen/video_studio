"""Local videostudio MCP tools scoped to one exported edit. Studio remains a separate client."""

from __future__ import annotations

import asyncio
from pathlib import Path
from typing import Any

from mcp.server.fastmcp import FastMCP, Image
from mcp.server.fastmcp.exceptions import ToolError
from pydantic import ValidationError
from videostudio.mcp_utils import READ, WRITE, jpeg, tool_errors

from camcat.rendering.fingerprint import sha256_file
from camcat.resolve.assembly import AssemblyReceipt
from camcat.resolve.bundle import TimelineBundle, load_bundle
from camcat.resolve.client import ResolveClient
from camcat.resolve.context import ResolveError
from camcat.resolve.interchange import PackageReceipt, package_timeline
from camcat.schemas import EditingSessionResponse


def _session(path: Path) -> EditingSessionResponse:
    try:
        return EditingSessionResponse.model_validate_json(path.read_bytes())
    except (OSError, ValidationError) as exc:
        raise ResolveError("invalid_session", "无法读取 videostudio 会话文件。") from exc


def _frame(root: Path, bundle: TimelineBundle, shot: int) -> bytes:
    if not 1 <= shot <= len(bundle.shots):
        raise ToolError("unknown_shot")
    segment = bundle.shots[shot - 1]
    file = root / segment.file
    if file.is_symlink() or not file.is_file() or sha256_file(file) != bundle.hashes[segment.file]:
        raise ToolError("bundle_changed")
    frame = segment.frames // 2
    seek_us = frame * bundle.canvas.fps_den * 1_000_000 // bundle.canvas.fps_num
    return jpeg(file, seek_us)


def build_server(
    session_file: Path, root: Path, output_dir: Path | None, project: str | None
) -> FastMCP:
    root = root.resolve()
    bundle = load_bundle(root, _session(session_file))
    server = FastMCP(
        "videostudio",
        instructions="Use get_timeline before referencing shot numbers or exporting an edit.",
        log_level="WARNING",
    )

    def current(version: int | None = None) -> EditingSessionResponse:
        if version is not None and version != bundle.base_version:
            raise ToolError("stale_session")
        session = _session(session_file)
        bundle.require_session(session)
        manifest = TimelineBundle.model_validate_json((root / "timeline.json").read_bytes())
        if manifest != bundle:
            raise ToolError("bundle_changed")
        return session

    @server.tool(annotations=READ)
    def get_timeline(first_shot: int = 1) -> dict[str, Any]:
        """Read the edit version and up to 24 shots, numbered from 1. Times are frames."""
        with tool_errors():
            current()
        if not 1 <= first_shot <= len(bundle.shots):
            raise ToolError("unknown_shot")
        page = bundle.shots[first_shot - 1 : first_shot + 23]
        return {
            "base_version": bundle.base_version,
            "frames": bundle.frames,
            "fps_num": bundle.canvas.fps_num,
            "fps_den": bundle.canvas.fps_den,
            "shot_count": len(bundle.shots),
            "shots": [
                {"shot": i, "start": cut.start, "frames": cut.frames}
                for i, cut in enumerate(page, start=first_shot)
            ],
            "audio_roles": [stem.role for stem in bundle.audio],
            "subtitle_count": len(bundle.cues),
        }

    @server.tool(annotations=READ, structured_output=False)
    async def get_shot_frame(shot: int) -> Image:
        """Get a JPEG of the middle frame of one videostudio shot, numbered from 1."""
        with tool_errors():
            current()
            return Image(data=await asyncio.to_thread(_frame, root, bundle, shot), format="jpeg")

    @server.tool(annotations=READ)
    async def resolve_probe() -> dict[str, Any]:
        """Read local DaVinci Studio availability via native ResolveMCP. Optional for OTIOZ."""
        with tool_errors():
            app = await ResolveClient().probe()
            return {
                "product": app.product,
                "version": app.version,
                "has_project": app.project is not None,
                "has_timeline": app.timeline is not None,
            }

    if output_dir is not None:

        @server.tool(annotations=WRITE)
        async def export_otioz(base_version: int) -> PackageReceipt:
            """Create one portable offline DaVinci OTIOZ, MP4 preview and optional sidecar SRT."""
            with tool_errors():
                return await asyncio.to_thread(
                    package_timeline, root, current(base_version), output_dir
                )

    if project:
        attempted = False

        @server.tool(annotations=WRITE)
        async def assemble_in_resolve(base_version: int) -> AssemblyReceipt:
            """Use native ResolveMCP once to create a timeline in the preapproved open project."""
            nonlocal attempted
            with tool_errors():
                session = current(base_version)
                if attempted:
                    raise ToolError("check_existing_timeline")
                attempted = True
                return await ResolveClient().assemble(root, session, project)

    return server
