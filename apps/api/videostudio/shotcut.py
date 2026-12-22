"""Use the published shotcut-mcp server over stdio for a portable, editable cut."""

from __future__ import annotations

import asyncio
import importlib.util
import json
import math
import os
import re
import shutil
import subprocess
import sys
import zipfile
from collections.abc import AsyncIterator, Awaitable, Callable
from contextlib import asynccontextmanager
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

from camcat.agent.direction import structured
from camcat.agent.errors import AgentInputError
from camcat.agent.visual_edit import primary_segments
from camcat.domain.frame_effect import FRAME_TOOLS, FrameAction, Window
from camcat.domain.project import EditingProjectV2, StrictModel
from camcat.domain.shotcut import (
    Action,
    Blend,
    Brightness,
    Crop,
    Drop,
    Fade,
    Gain,
    Index,
    Move,
    Remove,
    Split,
    Title,
    Trim,
)
from camcat.domain.shotcut import Plan as Plan
from camcat.editing.text import mask_quoted_text, negated_prefix
from camcat.rendering.fingerprint import probe_json
from camcat.services.providers import QwenChatClient
from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client
from pydantic import Field

from videostudio.frame_intent import check_windows
from videostudio.tracking import MaskStore


def requested(instruction: str) -> bool:
    text = mask_quoted_text(instruction).strip()
    return bool(
        re.match(
            r"^(?:请|帮我|请帮我)?\s*(?:(?:使用|用|通过|调用)\s*shotcut(?![a-z0-9_])(?!.{0,5}(?:怎么|如何))|shotcut\s*[:：]|直接处理\s*[:：])",
            text,
            re.I,
        )
    )


class RangeDetails(StrictModel):
    shot: Index
    effects: list[Brightness | Gain | Crop | Fade | Blend | Title | FrameAction] = Field(
        max_length=31
    )


def explicit_range(brief: str) -> tuple[bool, float, float] | None:
    text = mask_quoted_text(brief)
    keep = re.search(r"(?:保留|留下|裁剪到|截取|选取|\bkeep\b)", text, re.I)
    remove = re.search(r"(?:删除|删掉|去掉|移除|去除|\bremove\b)", text, re.I)
    if bool(keep) == bool(remove):
        return None
    edit = keep or remove
    assert edit
    if negated_prefix(text[: edit.start()]):
        return None
    tail = text[edit.end() :]
    intervals = list(
        re.finditer(
            r"(?:第\s*)?(\d+(?:\.\d+)?)\s*(?:秒|s)?\s*(?:到|至|[-~～]|to)\s*"
            r"(?:第\s*)?(\d+(?:\.\d+)?)\s*(?:秒|s)",
            tail,
            re.I,
        )
    )
    if len(intervals) != 1 or not re.fullmatch(
        r"\s*(?:时间线|全片|第\s*[\d一二三四五六七八九十]+\s*(?:个?镜头|段|个?片段))?"
        r"\s*(?:的|上|从|from)?\s*",
        tail[: intervals[0].start()],
        re.I,
    ):
        return None
    start, end = map(float, intervals[0].groups())
    if end <= start:
        raise AgentInputError("结束时间必须晚于开始时间。", code="shotcut_range")
    return bool(keep), start, end


def validate_intent(plan: Plan, brief: str, fps: float = 30) -> None:
    """Reject an inverted cut before persisting or rendering anything."""
    check_windows(brief, plan.actions, fps)
    if not plan.actions or any(isinstance(a, Title) and a.text not in brief for a in plan.actions):
        raise AgentInputError(
            "请说明镜头编号、处理方式和参数，标题请给出原文。", code="shotcut_plan"
        )
    interval = explicit_range(brief)
    if not interval:
        return
    keep, start, end = interval
    correct = Trim if keep else Drop
    wrong = (Drop, Remove) if keep else (Trim,)
    if any(isinstance(a, wrong) for a in plan.actions) or not any(
        isinstance(a, correct) and a.start_s == start and a.end_s == end for a in plan.actions
    ):
        raise AgentInputError(
            "剪辑计划与指定的保留或删除区间不符，请使用直接处理面板。", code="shotcut_range"
        )


def plan_edit(llm: QwenChatClient, project: EditingProjectV2, brief: str) -> Plan:
    """The model controls moves and numbers, never an executable, path or URL."""
    durations = [s.timeline_duration_us / 1e6 for s in primary_segments(project)]
    if not durations:
        raise AgentInputError("请先上传要处理的视频。", code="shotcut_empty")
    if re.fullmatch(r"\s*(?:请)?用\s*shotcut\s*导出(?:工程|视频|当前剪辑)?[。.]?\s*", brief, re.I):
        return Plan(actions=[])
    system = (
        "Plan only explicitly requested edits. Use the fewest operations. "
        "只保留/截取/裁剪到 A 至 B 秒 = trim_clip(start_s=A, end_s=B). "
        "删除 A 到 B 秒 = remove_segment(start_s=A, end_s=B). "
        "Never split and remove to select a range. Use split_clip only for explicit 分割. "
        "shot is 1-based in the CURRENT sequence "
        "after previous actions. Trim selects a retained range relative to that clip. "
        "Split at_s is also clip-relative. remove_segment and title use timeline seconds. "
        "move_clip position is the final 1-based slot. Apply cuts first, then effects, "
        "then set_transition (crossfade AFTER shot, shortens total time), then titles. "
        "brightness is a multiplier (10% brighter means 1.1), volume is dB, crop margins "
        "are pixels. fadeInBrightness/fadeOutBrightness are picture fades. Title text must "
        "be copied verbatim. Do not invent edits. Return [] for unsupported requests. "
        + FRAME_TOOLS
    )
    # Constrained decoding enforces the JSON shape. The model still needs the tool
    # descriptions and field names in its context to choose the right branch.
    inputs = {
        "brief": brief,
        "clip_durations_s": durations,
        "fps": project.canvas.fps_num / project.canvas.fps_den,
        "effects": {
            "brightness": "画面提亮或变暗，shot, level 是亮度倍数",
            "volume": "原声音量，shot, level 是有正负号的分贝值",
            "crop": "画面裁边，shot, left, top, right, bottom",
            "fadeInBrightness / fadeOutBrightness": "画面淡入或淡出，shot, duration_s",
            "fadeInAudio / fadeOutAudio": "声音淡入或淡出，shot, duration_s",
            "set_transition": "与下一个镜头叠化，shot, duration_s",
            "title": "仅在用户要求标题时使用，start_s, end_s, text",
        },
    }
    interval = explicit_range(brief)
    if interval and not re.search(
        r"分割|切开|重排|移到|交换|split|move_clip", mask_quoted_text(brief), re.I
    ):
        # Never let the model turn a specified retained interval into a deletion.
        keep, start, end = interval
        extra = structured(
            llm,
            RangeDetails,
            system + ' The range is already fixed. Return {"shot":1,"effects":[]} with the '
            "requested shot number and ONLY additional effects. For example: "
            '{"shot":2,"effects":[{"tool":"brightness","shot":2,"level":1.25}]}. '
            "For timeline deletion always use shot 1. No captions unless requested.",
            {**inputs, "fixed_cut": "trim_clip" if keep else "remove_segment"},
        )
        cut: Action = (
            Trim(tool="trim_clip", shot=extra.shot, start_s=start, end_s=end)
            if keep
            else Drop(tool="remove_segment", start_s=start, end_s=end)
        )
        plan = Plan(actions=[cut, *extra.effects])
    else:
        plan = structured(
            llm,
            Plan,
            system + ' Use {"actions":[{"tool":"volume","shot":1,"level":-3}]} format. '
            "In addition to effects, the timeline tools are trim_clip(shot,start_s,end_s), "
            "remove_segment(start_s,end_s), split_clip(shot,at_s), remove_clip(shot) and "
            "move_clip(shot,position).",
            inputs,
        )
    validate_intent(plan, brief, project.canvas.fps_num / project.canvas.fps_den)
    return plan


@dataclass(frozen=True)
class Cut:
    path: Path
    start: float
    end: float


@dataclass(frozen=True)
class Export:
    movie: Path
    archive: Path
    tools: list[str]
    timeline: dict[str, Any]
    frames: int
    expected: int


class LocalExport(StrictModel):
    movie: Path
    archive: Path
    duration_seconds: float
    tools: list[str]


def edit_files(root: Path, videos: list[str], plan_path: Path | None, output: Path) -> LocalExport:
    """Run without a database or model. Keep intermediate media links private."""
    from camcat.resolve.stage import local_media

    from videostudio.draft import local_session

    if output.exists() or output.is_symlink():
        raise FileExistsError(output)
    plan = Plan.model_validate_json(plan_path.read_bytes()) if plan_path else Plan(actions=[])
    project = local_session(root, videos).state
    canvas = project.canvas
    fps = canvas.fps_num / canvas.fps_den
    paths = {s.source_id: local_media(root, s.storage_key) for s in project.sources}
    cuts = [
        Cut(paths[s.source_id], 0, s.source_duration_us / 1e6) for s in primary_segments(project)
    ]
    output.parent.mkdir(exist_ok=True, parents=True)
    with TemporaryDirectory(dir=output.parent, prefix=".shotcut-") as folder:
        result = render(Path(folder), cuts, plan, width=canvas.width, height=canvas.height, fps=fps)
        output.mkdir()
        return LocalExport(
            movie=result.movie.rename(output / result.movie.name),
            archive=result.archive.rename(output / result.archive.name),
            duration_seconds=result.frames / fps,
            tools=result.tools,
        )


def translate(action: Action, timeline: dict[str, Any], fps: float) -> tuple[str, dict[str, Any]]:
    if isinstance(action, Window):
        raise ValueError("逐帧效果需在 Shotcut 合成前生成素材。")
    clips = timeline["clips"]
    total = timeline["duration_s"]
    if isinstance(action, (Title, Drop)):
        if action.end_s > total + 0.001 or (action.end_s - action.start_s) * fps < 1:
            raise ValueError("指定范围超出时间线时长或不足一帧。")
        if isinstance(action, Title):
            return "append_text_overlay", action.model_dump(exclude={"tool"})
        if round((total - action.end_s + action.start_s) * fps) < 1:
            raise ValueError("删除后时间线为空。")
        return action.tool, action.model_dump(exclude={"tool"})
    if action.shot > len(clips):
        raise ValueError("镜头编号超出范围。")
    clip = clips[action.shot - 1]
    duration = clip["out_s"] - clip["in_s"]
    p = {"producer_id": clip["producer_id"]}
    if isinstance(action, Trim):
        if action.end_s > duration + 0.001 or (action.end_s - action.start_s) * fps < 1:
            raise ValueError("裁剪范围超出镜头时长或不足一帧。")
        p.update(in_s=clip["in_s"] + action.start_s, out_s=clip["in_s"] + action.end_s)
    elif isinstance(action, Split):
        if min(action.at_s, duration - action.at_s) * fps < 1:
            raise ValueError("分割后每段至少要有一帧。")
        p["at_s"] = action.at_s
    elif isinstance(action, Remove):
        if len(clips) == 1:
            raise ValueError("不能删除最后一个镜头。")
    elif isinstance(action, Move):
        if action.position > len(clips):
            raise ValueError("移动位置超过镜头数。")
        p["to_position"] = action.position
    elif isinstance(action, Blend):
        if action.shot == len(clips) or action.duration_s * fps < 1:
            raise ValueError("叠化需要两个相邻镜头和至少一帧的过渡。")
        right = clips[action.shot]
        if action.duration_s * 2 > min(duration, right["out_s"] - right["in_s"]):
            raise ValueError("叠化时长不能超过相邻镜头中较短一段的一半。")
        p = {
            "from_producer_id": clip["producer_id"],
            "to_producer_id": clips[action.shot]["producer_id"],
            "duration_s": action.duration_s,
        }
    else:
        if isinstance(action, Crop) and (
            action.left + action.right >= timeline["width"]
            or action.top + action.bottom >= timeline["height"]
        ):
            raise ValueError("裁掉的边距超过画面大小。")
        if isinstance(action, Fade) and not 1 <= action.duration_s * fps <= duration * fps + 0.01:
            raise ValueError("淡入淡出时长超出镜头范围。")
        return "apply_filter", {
            **p,
            "filter_name": action.tool,
            "params": action.model_dump(exclude={"shot", "tool"}),
        }
    return action.tool, p


type Call = Callable[..., Awaitable[dict[str, Any]]]


@asynccontextmanager
async def session(root: Path, tools: list[str]) -> AsyncIterator[Call]:
    """One real stdio MCP connection per project. Close both transports before re-raising."""
    env = {
        k: os.environ[k]
        for k in (
            "PATH",
            "PYTHONPATH",
            "FONTCONFIG_FILE",
            "LANG",
            "LD_LIBRARY_PATH",
            "XDG_CACHE_HOME",
            "TMPDIR",
            "MPLCONFIGDIR",
        )
        if k in os.environ
    }
    env.update(
        SHOTCUT_MCP_WORKDIR=str(root),
        MELT_BIN=os.environ.get("VIDEOSTUDIO_MELT_BIN", "melt"),
        QT_QPA_PLATFORM="offscreen",
        PYTHONDONTWRITEBYTECODE="1",
        HOME=str(root),
    )
    params = StdioServerParameters(
        command=sys.executable, args=["-B", "-m", "shotcut_mcp.server"], env=env, cwd=root
    )
    async with stdio_client(params) as (read, write), ClientSession(read, write) as client:
        await client.initialize()
        advertised = {x.name for x in (await client.list_tools()).tools}

        async def call(tool: str, **options: Any) -> dict[str, Any]:
            if tool not in advertised:
                raise ValueError(f"shotcut-mcp 缺少 {tool}")
            args = {"name": "edit"} if tool == "create_project" else {"project_name": "edit"}
            result = await client.call_tool(tool, {**args, **options})
            if result.isError or not result.content or result.content[0].type != "text":
                raise ValueError(f"shotcut-mcp 执行 {tool} 失败。")
            data: dict[str, Any] = json.loads(result.content[0].text)
            if "error" in data:
                raise ValueError(f"shotcut-mcp 的 {tool} 失败 ({data.get('code', 'error')})。")
            tools.append(tool)
            return data

        try:
            yield call
        except Exception as exc:
            error = exc
        else:
            return
    raise error


async def execute(
    root: Path,
    spans: list[tuple[str, float, float]],
    plan: Plan,
    width: int,
    height: int,
    fps: float,
    tools: list[str],
    masks: MaskStore,
) -> dict[str, Any]:
    async with session(root, tools) as call:

        async def create(items: list[tuple[str, float, float]]) -> dict[str, Any]:
            await call("create_project", width=width, height=height, fps=fps)
            for path, start, end in items:
                await call("add_clip", clip_path=path, in_s=start, out_s=end)
            return await call("get_timeline")

        actions = plan.actions
        frame_ops = [a for a in actions if isinstance(a, FrameAction)]
        if frame_ops:
            from videostudio.frame_fx import materialize

            structural = (Trim, Drop, Split, Remove, Move)
            cuts = [a for a in actions if isinstance(a, structural)]
            if cuts:
                if actions[: len(cuts)] != cuts:
                    raise ValueError("逐帧处理前请先完成所有剪切和重排。")
                timeline = await create(spans)
                for cut in cuts:
                    tool, args = translate(cut, timeline, fps)
                    await call(tool, **args)
                    timeline = await call("get_timeline")
                allowed = {s[0] for s in spans}
                spans = [(c["clip_path"], c["in_s"], c["out_s"]) for c in timeline["clips"]]
                if any(s[0] not in allowed for s in spans):
                    raise ValueError("Shotcut 引用了未知素材。")
            spans, mapping = await materialize(root, spans, frame_ops, width, height, fps, masks)
            actions = []
            for item in plan.actions:
                if isinstance(item, (Window, Trim, Drop, Split, Remove, Move)):
                    continue
                if not isinstance(item, Title):
                    if item.shot not in mapping:
                        raise ValueError("镜头编号超出范围。")
                    item = item.model_copy(update={"shot": mapping[item.shot]})
                actions.append(item)
        timeline = await create(spans)
        for action in actions:
            tool, arguments = translate(action, timeline, fps)
            if isinstance(action, Title):
                arguments["font_size"] = min(220, max(18, round(height * 0.063)))
            await call(tool, **arguments)
            timeline = await call("get_timeline")
        await call("render", output_path="output.mp4", preset="mp4-project")
        return timeline


def stage(root: Path, cuts: list[Cut]) -> tuple[list[tuple[str, float, float]], dict[Path, str]]:
    media = root / "media"
    media.mkdir(parents=True, exist_ok=False)
    lookup: dict[Path, str] = {}
    spans = []
    for cut in cuts:
        src = cut.path.resolve(strict=True)
        if not 0 <= cut.start < cut.end or not math.isfinite(cut.end):
            raise ValueError("输入范围无效。")
        if src not in lookup:
            name = f"media/clip-{len(lookup) + 1:03d}.mp4"
            lookup[src] = name
            try:
                os.link(src, root / name)
            except OSError:
                shutil.copyfile(src, root / name)
        spans.append((lookup[src], cut.start, cut.end))
    return spans, lookup


def render(
    root: Path,
    cuts: list[Cut],
    plan: Plan,
    *,
    width: int,
    height: int,
    fps: float,
    timeout: float = 600,
    heartbeat: Callable[[], None] | None = None,
    on_trial: Callable[[Path, int], None] | None = None,
) -> Export:
    if not cuts or not 0 < fps <= 240 or width % 2 or height % 2:
        raise ValueError("缺少视频或输出规格无效。")
    if importlib.util.find_spec("shotcut_mcp") is None:
        raise RuntimeError("请在渲染环境中安装 shotcut-mcp==0.2.1。")
    if not shutil.which(os.environ.get("VIDEOSTUDIO_MELT_BIN", "melt")):
        raise RuntimeError("找不到 MLT 的 melt，请安装或配置 VIDEOSTUDIO_MELT_BIN。")
    root = root.resolve()
    spans, lookup = stage(root, cuts)
    tools: list[str] = []

    async def run() -> dict[str, Any]:
        async with asyncio.timeout(timeout):
            from videostudio.feedback import reviewed_render

            async def candidate(folder: Path, options: Plan, masks: MaskStore) -> dict[str, Any]:
                return await execute(folder, spans, options, width, height, fps, tools, masks)

            task = asyncio.create_task(
                reviewed_render(root, plan, width, height, fps, candidate, on_trial)
            )
            try:
                while not task.done():
                    done, _ = await asyncio.wait({task}, timeout=20)
                    if not done and heartbeat:
                        heartbeat()
                return await task
            finally:
                if not task.done():
                    task.cancel()
                    await asyncio.gather(task, return_exceptions=True)

    timeline = asyncio.run(run())
    movie = root / "output.mp4"
    meta = probe_json(movie, count_frames=True)
    video = next(s for s in meta["streams"] if s["codec_type"] == "video")
    frames = int(video["nb_read_frames"])
    expected = round(timeline["duration_s"] * fps)
    if (
        (video["width"], video["height"]) != (width, height)
        or abs(frames - expected) > 1
        or frames < 1
    ):
        raise ValueError(f"Shotcut 输出与时间线不符，预期 {expected} 帧，得到 {frames} 帧。")
    subprocess.run(
        [
            "ffmpeg",
            "-nostdin",
            "-v",
            "error",
            "-xerror",
            "-i",
            str(movie),
            "-map",
            "0:v:0",
            "-map",
            "0:a?",
            "-f",
            "null",
            "-",
        ],
        check=True,
        capture_output=True,
        timeout=timeout,
    )
    archive = root / "shotcut.zip"
    with zipfile.ZipFile(archive, "w") as z:
        z.write(root / "edit.mlt", "edit.mlt")
        for state in root.glob("edit*.json"):
            z.write(state, state.name)
        used = {c["clip_path"] for c in timeline["clips"]}
        receipt = root / "frame-effects.json"
        if receipt.is_file():
            z.write(receipt, receipt.name)
            evidence = json.loads(receipt.read_text())
            for key in ("tracking", "feedback", "pixels"):
                if evidence.get(key):
                    timeline[key] = evidence[key]
        for name in [
            *lookup.values(),
            *(p.relative_to(root).as_posix() for p in sorted((root / "media").glob("fx-*.mp4"))),
        ]:
            if name in used:
                z.write(root / name, name)
    timeline.pop("project_path", None)
    return Export(movie, archive, tools, timeline, frames, expected)
