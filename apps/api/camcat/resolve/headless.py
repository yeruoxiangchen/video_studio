"""Start Linux Resolve in the foreground and decode a read-only application probe."""

from __future__ import annotations

import os
import re
import sys
from pathlib import Path
from typing import Never

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from camcat.resolve.context import ResolveError

# Native run_script injects resolve and project. The project manager can have no timeline.
READ_APPLICATION = """
tl = project.GetCurrentTimeline() if project else None
result = {
    "product": resolve.GetProductName(),
    "version": resolve.GetVersionString(),
    "project": {"name": project.GetName(), "id": project.GetUniqueId()} if project else None,
    "timeline": {"name": tl.GetName(), "id": tl.GetUniqueId()} if tl else None,
}
"""


class WorkspaceItem(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    name: str = Field(min_length=1)
    id: str = Field(min_length=1)


class ApplicationInfo(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    product: str = Field(min_length=1)
    version: str
    project: WorkspaceItem | None
    timeline: WorkspaceItem | None


def parse_application(value: object) -> ApplicationInfo:
    data = value.get("result", value) if isinstance(value, dict) else value
    try:
        app = ApplicationInfo.model_validate(data)
    except ValidationError as exc:
        raise ResolveError("bad_application", "原生脚本未返回完整的达芬奇应用状态。") from exc
    release = re.match(r"^(\d{1,3})\.(\d{1,3})(?:[. ]|$)", app.version)
    if not release or (app.timeline and app.project is None):
        raise ResolveError("bad_application", "请检查达芬奇版本和工程状态。")
    if (int(release[1]), int(release[2])) < (21, 1):
        raise ResolveError("resolve_version", "请使用 DaVinci Resolve Studio 21.1 或更高版本。")
    return app


def headless_command(mcp_path: Path, platform: str) -> tuple[str, str]:
    if platform != "linux":
        raise ResolveError("linux_only", "headless 命令仅用于 Linux。")
    if not mcp_path.is_absolute():
        raise ResolveError("resolve_mcp_missing", "请指定 ResolveMCP 的绝对路径。")
    return str(mcp_path.with_name("resolve")), "-nogui"


def launch_headless(mcp_path: Path) -> Never:
    command = headless_command(mcp_path, sys.platform)
    # Keep the caller's display and GPU selection, without injecting videostudio's Python modules.
    env = os.environ.copy()
    for key in ("PYTHONPATH", "PYTHONHOME", "VIRTUAL_ENV"):
        env.pop(key, None)
    try:
        os.execve(command[0], command, env)
    except OSError as exc:
        raise ResolveError(
            "resolve_launch_failed", f"无法启动 {command[0]}，请检查 Studio 安装和执行权限。"
        ) from exc


_OPEN_PROJECT = """
def open_existing(manager, target, source_id):
    current = manager.GetCurrentProject()
    if source_id is not None and (not current or current.GetUniqueId() != source_id):
        return {"problem": "project_in_use"}
    if current and current.GetName() == target:
        selected = current
    else:
        if current:
            if source_id is None:
                return {"problem": "project_in_use"}
            if current.IsRenderingInProgress():
                return {"problem": "render_busy"}
        if target not in (manager.GetProjectListInCurrentFolder() or []):
            return {"problem": "project_not_found"}
        selected = manager.LoadProject(target)
    active = manager.GetCurrentProject()
    if not selected or not active:
        return {"problem": "project_readback"}
    return {"name": selected.GetName(), "id": selected.GetUniqueId(),
            "active_id": active.GetUniqueId()}
"""


def open_project_script(name: str, from_id: str | None) -> str:
    if not name.strip() or "\x00" in name or (from_id is not None and not from_id.strip()):
        raise ResolveError("invalid_project", "请指定有效的工程名称和来源标识。")
    args = f"{ascii(name)}, {ascii(from_id)}"
    return _OPEN_PROJECT + f"\nresult = open_existing(resolve.GetProjectManager(), {args})\n"


def read_open_project(value: object, name: str) -> WorkspaceItem:
    data = value.get("result", value) if isinstance(value, dict) else value
    if isinstance(data, dict):
        errors = {
            "project_in_use": "当前工程与预期不符。请先用 probe 核对工程并保存已有工作。",
            "render_busy": "当前工程正在渲染，请在任务结束后切换。",
            "project_not_found": "当前工程库文件夹中没有这个名称的工程。",
        }
        problem = data.get("problem")
        if isinstance(problem, str) and problem in errors:
            raise ResolveError(problem, errors[problem])
        uid = data.get("id")
        if (
            problem is None
            and isinstance(uid, str)
            and uid
            and uid == data.get("active_id")
            and data.get("name") == name
        ):
            return WorkspaceItem(name=name, id=uid)
    raise ResolveError("project_readback", "工程打开结果不明确，请用 probe 核对当前工程。")
