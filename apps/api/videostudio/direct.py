"""An interactive Shotcut MCP session for Monty. Keep only replayable, typed changes."""

from __future__ import annotations

import asyncio
import time
from pathlib import Path
from typing import Any

import anyio
from camcat.agent.errors import AgentInputError
from camcat.agent.trace import record_tool
from camcat.domain.shotcut import (
    Action,
    Blend,
    Brightness,
    Crop,
    Fade,
    Gain,
    Move,
    Plan,
    Remove,
    Title,
    Trim,
)

from videostudio.program import Proposal, execute
from videostudio.shotcut import Cut, session, stage, translate


def receipt(tool: str, args: dict[str, Any], timeline: dict[str, Any], fps: float) -> Action | None:
    """Validate the exact server arguments and bind producer IDs to the corresponding shot."""
    if tool in {"get_timeline", "project_info"} and not args:
        return None
    if tool not in {
        "append_text_overlay",
        "move_clip",
        "remove_clip",
        "trim_clip",
        "apply_filter",
        "set_transition",
    }:
        raise ValueError("请删除这条调用。宿主自动保存和导出，只能用文档中的查询和剪辑工具。")
    action: Action
    if tool == "append_text_overlay":
        action = Title.model_validate({**args, "tool": "title"}, strict=True)
    else:
        pid = args.get("from_producer_id" if tool == "set_transition" else "producer_id")
        pos = next((c["position"] for c in timeline["clips"] if c["producer_id"] == pid), None)
        if not pos:
            raise ValueError(
                "请从 get_timeline 读取真实的 producer_id，不传路径、项目名或输出参数。"
            )
        if tool == "apply_filter":
            raw = {**args["params"], "tool": args["filter_name"], "shot": pos}
            action = Plan.model_validate({"actions": [raw]}, strict=True).actions[0]
            if not isinstance(action, (Brightness, Gain, Fade, Crop)):
                raise ValueError("apply_filter 只接受 Shotcut 原生滤镜。")
        elif tool == "set_transition":
            action = Blend(tool="set_transition", shot=pos, duration_s=args["duration_s"])
        elif tool == "move_clip":
            action = Move(tool="move_clip", shot=pos, position=args["to_position"])
        elif tool == "remove_clip":
            action = Remove(tool="remove_clip", shot=pos)
        elif tool == "trim_clip":
            start = timeline["clips"][pos - 1]["in_s"]
            action = Trim(
                tool="trim_clip",
                shot=pos,
                start_s=args["in_s"] - start,
                end_s=args["out_s"] - start,
            )
        else:
            raise ValueError("当前项目不允许此 Shotcut 工具。")
    # This also checks duration, non-empty cuts, adjacency and crop bounds.
    if translate(action, timeline, fps) != (tool, args):
        raise ValueError("请按原生工具签名传参，核对镜头编号与相邻关系。")
    return action


def execute_direct(
    source: str,
    facts: list[dict[str, Any]],
    root: Path,
    cuts: list[Cut],
    width: int,
    height: int,
    fps: float,
) -> Proposal:
    """Run model control flow against a disposable project, not the authoritative timeline."""
    spans, _ = stage(root, cuts)

    async def run() -> Proposal:
        async with asyncio.timeout(100), session(root, []) as call:
            await call("create_project", width=width, height=height, fps=fps)
            for path, start, end in spans:
                await call("add_clip", clip_path=path, in_s=start, out_s=end)
            current = await call("get_timeline")

            async def invoke(
                tool: str, args: dict[str, Any]
            ) -> tuple[dict[str, Any], Action | None]:
                nonlocal current
                change = receipt(tool, args, current, fps)
                started = time.monotonic()
                status = "failed"
                try:
                    result = await call(tool, **args)
                    status = "completed"
                finally:
                    record_tool(tool, status, (time.monotonic() - started) * 1000)
                if tool == "get_timeline":
                    current = result
                elif isinstance(change, (Trim, Move, Remove, Blend)):
                    current = await call("get_timeline")
                result.pop("project_path", None)
                for clip in result.get("clips", []):
                    clip.pop("clip_path", None)
                return result, change

            def direct(tool: str, args: dict[str, Any]) -> tuple[dict[str, Any], Action | None]:
                return anyio.from_thread.run(invoke, tool, args)

            return await anyio.to_thread.run_sync(execute, source, facts, direct)

    try:
        return asyncio.run(run())
    except TimeoutError as exc:
        raise AgentInputError("Shotcut MCP 编程会话超时。", code="program_timeout") from exc
