"""Workstation-only client for Blackmagic's native ResolveMCP executable."""

from __future__ import annotations

import asyncio
import json
import os
import sys
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal
from uuid import uuid4

from pydantic import BaseModel, Field, ValidationError
from pydantic_settings import BaseSettings, SettingsConfigDict

from camcat.resolve.assembly import (
    AssemblyReceipt,
    RenderJob,
    RenderStatus,
    assembly_script,
    check_assembly,
    read_job,
    read_status,
    render_script,
    status_script,
)
from camcat.resolve.context import ResolveError, ResolveTimeline
from camcat.resolve.headless import (
    READ_APPLICATION,
    ApplicationInfo,
    WorkspaceItem,
    open_project_script,
    parse_application,
    read_open_project,
)
from camcat.resolve.overlay import OverlayPlan, validate_plan
from camcat.resolve.write import OverlayReceipt, apply_script, verify_receipt
from camcat.schemas import EditingSessionResponse

if TYPE_CHECKING:
    from mcp.types import CallToolResult

# Resolve injects project into run_script. Never interpolate instructions, names or paths.
READ_TIMELINE = """
if not project:
    result = {"missing": "project"}
else:
    tl = project.GetCurrentTimeline()
    if not tl:
        result = {"missing": "timeline"}
    else:
        item = tl.GetCurrentVideoItem()
        result = {
            "project_id": project.GetUniqueId(),
            "timeline_id": tl.GetUniqueId(),
            "project": project.GetName(),
            "timeline": tl.GetName(),
            "fps": str(tl.GetSettings()["timelineFrameRate"] or ""),
            "start_frame": tl.GetStartFrame(),
            "end_frame": tl.GetEndFrame(),
            "timecode": tl.GetCurrentTimecode() or None,
            "video_tracks": tl.GetTrackCount("video"),
            "audio_tracks": tl.GetTrackCount("audio"),
            "clip": {
                "item_id": item.GetUniqueId(),
                "track": item.GetTrackTypeAndIndex()[1],
                "start": item.GetStart(),
                "end": item.GetEnd(),
            } if item else None,
        }
"""


def _native_path() -> Path:
    if sys.platform == "win32":
        return Path(os.getenv("PROGRAMFILES", "C:/Program Files")) / (
            "Blackmagic Design/DaVinci Resolve/ResolveMCP.exe"
        )
    if sys.platform == "darwin":
        return Path(
            "/Applications/DaVinci Resolve/DaVinci Resolve.app/Contents/Applications/ResolveMCP"
        )
    return Path("/opt/resolve/bin/ResolveMCP")


class ResolveSettings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="CAMCAT_RESOLVE_", env_file=".env", extra="ignore")

    mcp_path: Path = Field(default_factory=_native_path)
    timeout_seconds: int = Field(default=30, ge=1, le=120)

    def executable(self) -> Path:
        path = self.mcp_path.expanduser()
        if not path.is_absolute() or not path.is_file() or not os.access(path, os.X_OK):
            raise ResolveError(
                "resolve_mcp_missing",
                f"找不到可执行的 ResolveMCP（{path}）。请在安装 Studio 21.1+ 的剪辑机上运行，"
                "或设置 CAMCAT_RESOLVE_MCP_PATH 为程序的绝对路径。",
            )
        return path


class ResolveStatus(BaseModel):
    server: str
    version: str
    tools: list[str]
    status: Any


def require_tools(names: set[str]) -> None:
    missing = {"get_resolve_status", "run_script"} - names
    if missing:
        raise ResolveError("missing_tools", "ResolveMCP 缺少工具 " + ", ".join(sorted(missing)))


def decode_tool_result(structured: dict[str, Any] | None, text: list[str]) -> Any:
    if structured is not None:
        return structured
    content = "\n".join(text).strip()
    if not content:
        raise ResolveError("empty_response", "ResolveMCP 没有返回内容。")
    try:
        return json.loads(content)
    except json.JSONDecodeError:
        # Some status responses are plain text. Snapshots always go through schema validation.
        return content


def read_reply(reply: CallToolResult) -> Any:
    if reply.isError:
        raise ResolveError("tool_failed", "MCP 工具调用失败，请检查 Studio 和当前工程。")
    value = decode_tool_result(
        reply.structuredContent, [part.text for part in reply.content if part.type == "text"]
    )
    if isinstance(value, dict) and value.get("error"):
        raise ResolveError("script_error", "脚本执行失败，请检查 Resolve Studio 和当前项目。")
    return value


def parse_timeline(value: Any) -> ResolveTimeline:
    data = value.get("result", value) if isinstance(value, dict) else value
    if isinstance(data, dict) and data.get("missing") == "project":
        raise ResolveError("no_project", "请先在 Resolve Studio 打开项目。")
    if isinstance(data, dict) and data.get("missing") == "timeline":
        raise ResolveError("no_timeline", "请先在当前达芬奇项目里打开一条时间线。")
    try:
        return ResolveTimeline.model_validate(data)
    except ValidationError as exc:
        raise ResolveError("bad_timeline", "返回的时间线数据不完整或帧范围无效。") from exc


class ResolveClient:
    def __init__(self, settings: ResolveSettings | None = None) -> None:
        self.settings = settings or ResolveSettings()

    async def status(self) -> ResolveStatus:
        return await self._call("get_resolve_status")

    async def probe(self, *, wait: int = 0) -> ApplicationInfo:
        if not 0 <= wait <= 300:
            raise ResolveError("invalid_wait", "请指定 0 到 300 秒的启动等待时间。")
        try:
            async with asyncio.timeout(wait or None):
                while True:
                    try:
                        reply = await self._call("run_script", script=READ_APPLICATION)
                    except ResolveError as exc:
                        if not wait or exc.code not in {
                            "connection_failed",
                            "timeout",
                            "tool_failed",
                            "script_error",
                        }:
                            raise
                        await asyncio.sleep(2)
                    else:
                        return parse_application(reply.status)
        except TimeoutError as exc:
            raise ResolveError(
                "resolve_not_ready",
                f"等待 {wait} 秒后仍未读到应用状态，请检查 Studio 启动日志、授权和本机脚本权限。",
            ) from exc

    async def open_project(self, name: str, *, from_id: str | None = None) -> WorkspaceItem:
        reply = await self._write(open_project_script(name, from_id), "达芬奇当前工程")
        return read_open_project(reply.status, name)

    async def inspect(self) -> ResolveTimeline:
        reply = await self._call("run_script")
        return parse_timeline(reply.status)

    async def apply(self, plan: OverlayPlan, current: EditingSessionResponse) -> OverlayReceipt:
        await asyncio.to_thread(validate_plan, plan, current)
        reply = await self._write(apply_script(plan), plan.spec.copy_name)
        return verify_receipt(plan, reply.status)

    async def assemble(
        self, root: Path, current: EditingSessionResponse, project: str
    ) -> AssemblyReceipt:
        from camcat.resolve.bundle import load_bundle

        bundle = await asyncio.to_thread(load_bundle, root, current)
        reply = await self._write(assembly_script(bundle, root.resolve(), project), bundle.name)
        return check_assembly(bundle, reply.status)

    async def render(self, receipt: AssemblyReceipt, output_dir: Path, preset: str) -> RenderJob:
        try:
            output_dir.mkdir(parents=True, exist_ok=False)
        except OSError as exc:
            raise ResolveError("render_dir", "请选择可新建的空目录，避免覆盖已有成片。") from exc
        script = render_script(receipt, output_dir.resolve(), preset)
        reply = await self._write(script, f"{receipt.name} 的渲染队列")
        return read_job(receipt, reply.status)

    async def render_status(self, job: RenderJob) -> RenderStatus:
        reply = await self._call("run_script", script=status_script(job))
        return read_status(job, reply.status)

    async def _write(self, script: str, target: str) -> ResolveStatus:
        try:
            return await self._call("run_script", script=script)
        except ResolveError as exc:
            if exc.code in {"resolve_mcp_missing", "sdk_missing", "missing_tools"}:
                raise
            raise ResolveError(
                "apply_uncertain",
                f"写入结果未知（{exc.code}），请先检查 {target}，避免重复写入。",
            ) from exc

    async def _call(
        self,
        tool: Literal["get_resolve_status", "run_script"],
        *,
        script: str = READ_TIMELINE,
    ) -> ResolveStatus:
        path = self.settings.executable()
        try:
            from mcp import ClientSession, StdioServerParameters
            from mcp.client.stdio import stdio_client
        except ImportError as exc:
            raise ResolveError("sdk_missing", "请安装 videostudio 的 resolve 可选依赖。") from exc

        # The SDK supplies basic OS variables. Only add local session/Resolve settings.
        keys = (
            "DISPLAY",
            "WAYLAND_DISPLAY",
            "XDG_RUNTIME_DIR",
            "XAUTHORITY",
            "BMD_RESOLVE_APP_PATH",
            "BMD_RESOLVE_PYTHON_PATH",
            "TMPDIR",
        )
        server = StdioServerParameters(
            command=str(path), env={key: os.environ[key] for key in keys if key in os.environ}
        )
        timeout = self.settings.timeout_seconds
        arguments: dict[str, Any] = {}
        if tool == "run_script":
            arguments = {
                "script": script,
                "timeout": min(60, timeout),
            }
        try:
            # Native MCP may write raw RPC payloads to stderr. Do not pipe or log them.
            with open(os.devnull, "w") as quiet:
                async with (
                    asyncio.timeout(timeout),
                    stdio_client(server, errlog=quiet) as streams,
                    ClientSession(*streams) as session,
                ):
                    hello = await session.initialize()
                    page = await session.list_tools()
                    names = {entry.name for entry in page.tools}
                    while page.nextCursor:
                        page = await session.list_tools(cursor=page.nextCursor)
                        names.update(entry.name for entry in page.tools)
                    require_tools(names)
                    reply = await session.call_tool(
                        tool, arguments, meta={"videostudio/requestId": str(uuid4())}
                    )
        except Exception as exc:
            # anyio task groups may wrap the original failure on context exit.
            cause = exc
            while isinstance(cause, ExceptionGroup) and len(cause.exceptions) == 1:
                cause = cause.exceptions[0]
            if isinstance(cause, ResolveError):
                raise cause from None
            if isinstance(cause, TimeoutError):
                raise ResolveError("timeout", f"ResolveMCP 在 {timeout} 秒内未响应。") from exc
            raise ResolveError(
                "connection_failed", "ResolveMCP 通信失败，请检查程序路径、版本和本机访问权限。"
            ) from exc
        return ResolveStatus(
            server=hello.serverInfo.name,
            version=hello.serverInfo.version,
            tools=sorted(names),
            status=read_reply(reply),
        )
