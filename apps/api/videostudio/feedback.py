"""Tune bounded parameters against decoded Shotcut exports. Never rewrite a user's fixed value."""

import asyncio
import json
import math
import os
from collections.abc import Awaitable, Callable
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

import cv2
import numpy as np
from camcat.domain.frame_effect import Grade, Region, Tracked, goal
from camcat.domain.shotcut import Blend, Drop, Plan, Title

from videostudio.frame_fx import FFMPEG, input_args, terminate
from videostudio.frame_graph import Graph, even
from videostudio.tracking import MaskStore

type Adjustable = Grade | Region | Tracked
type Candidate = Callable[[Path, Plan, MaskStore], Awaitable[dict[str, Any]]]


def error(op: Adjustable, value: float) -> float:
    target = goal(op)
    assert target is not None
    if isinstance(op, Grade):
        return max(0.0, abs(value - target) - 0.025)
    return max(0.0, value - target)


def proposal(op: Adjustable, value: float) -> Adjustable | None:
    target = goal(op)
    if target is None or error(op, value) == 0:
        return None
    if isinstance(op, Grade):
        gain = min(3.0, max(0.01, round(max(0.1, op.gain) * target / max(value, 0.01), 4)))
        return op.model_copy(update={"gain": gain}) if gain != op.gain else None
    old = op.strength or 16
    # Detail normally falls sublinearly with radius. A proportional step alone
    # can exhaust the two retries while staying above the requested upper bound.
    strength = min(96, max(old + 4, math.ceil(old * min(8.0, 1.35 * (value / target) ** 1.65))))
    if strength <= old:
        return None
    # An automatically chosen strength must not look like a fixed user request
    # on the next trial. Keep the original goal explicit across both retries.
    return op.model_copy(update={"strength": strength, "target_detail": target})


async def sample(
    args: list[str], start: int, step: int, size: int, w: int, h: int, prefix: str = ""
) -> np.ndarray:
    # Subsample by frame number rather than decoder timestamps. 32 samples bound
    # memory even for a multi-minute input. Never decode beyond the last sample.
    vf = (
        f"{prefix}trim=start_frame={start}:end_frame={start + (size - 1) * step + 1},"
        f"select='not(mod(n,{step}))',scale={w}:{h}:flags=area,format=gray"
    )
    proc = await asyncio.create_subprocess_exec(
        *FFMPEG,
        *args,
        "-an",
        "-filter_threads",
        "2",
        "-vf",
        vf,
        "-fps_mode",
        "passthrough",
        "-frames:v",
        str(size),
        "-threads",
        "1",
        "-f",
        "rawvideo",
        "-",
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.PIPE,
    )
    try:
        data, _ = await proc.communicate()
        if proc.returncode or len(data) != size * w * h:
            raise ValueError("成片复检采样未能对齐。")
        return np.frombuffer(data, np.uint8).reshape(size, h, w)
    finally:
        await terminate(proc)


def box_masks(op: Region, indices: range, count: int, w: int, h: int) -> np.ndarray:
    masks = np.zeros((len(indices), h, w), np.uint8)
    for k, i in enumerate(indices):
        t = i / max(1, count - 1)
        x = op.x if op.to_x is None else op.x + t * (op.to_x - op.x)
        y = op.y if op.to_y is None else op.y + t * (op.to_y - op.y)
        masks[k, round(y * h) : round((y + op.h) * h), round(x * w) : round((x + op.w) * w)] = 255
    return masks


def detail(before: np.ndarray, after: np.ndarray, masks: np.ndarray) -> dict[str, Any]:
    values = []
    protected = []
    kernel = np.ones((5, 5), np.uint8)
    for a, b, m in zip(before, after, masks, strict=True):
        keep = cv2.dilate(m, kernel) < 16
        roi = cv2.erode(m, kernel) > 240
        if keep.sum() >= 64:
            protected.append(float(cv2.absdiff(a, b)[keep].mean()))
        if roi.sum() < 64:
            continue

        def texture(x: np.ndarray, region: np.ndarray = roi) -> float:
            dx = cv2.absdiff(x[:, 1:], x[:, :-1])
            dy = cv2.absdiff(x[1:], x[:-1])
            return float(dx[region[:, 1:]].mean() + dy[region[1:]].mean()) / 2

        base = texture(a)
        if base > 1.0:
            values.append(texture(b) / base)
    outside = round(float(np.percentile(protected, 95)), 4) if protected else 0.0
    # Low-texture regions and unregistered references give no reliable tuning signal.
    reliable = len(values) >= min(3, len(before)) and outside <= 8
    return {
        "value": round(float(np.percentile(values, 75)), 4) if reliable else None,
        "samples": len(values),
        "protected_p95": outside,
    }


async def measure(
    op: Adjustable,
    folder: Path,
    timeline: dict[str, Any],
    masks: MaskStore,
    width: int,
    height: int,
    fps: float,
) -> dict[str, Any]:
    clip = masks.spans[op.shot - 1]
    count = round((clip[2] - clip[1]) * fps)
    i, j = op.bounds(count, fps)
    step = max(1, math.ceil((j - i) / 32))
    indices = range(0, j - i, step)
    w, h = (even(s * min(1, 512 / max(width, height))) for s in (width, height))
    track = next(x for x in timeline["clips"] if x["clip_path"] == f"media/fx-{op.shot:03d}.mp4")
    start = round(track["timeline_start_s"] * fps) + i
    after = await sample(
        ["-threads", "2", "-i", str(folder / "output.mp4")], start, step, len(indices), w, h
    )
    if isinstance(op, Grade):
        return {"value": round(float(after.mean()) / 255, 4), "samples": len(after)}
    if isinstance(op, Tracked):
        regions = await sample(
            ["-threads", "2", "-i", str(masks.path(op.shot))], 0, step, len(indices), w, h
        )
        if op.tool == "track_focus":
            regions = np.where(regions.max(axis=(1, 2), keepdims=True) > 128, 255 - regions, 0)
    else:
        regions = box_masks(op, indices, j - i, w, h)
    graph = Graph(width, height, fps, count, False)
    before = await sample(
        input_args(folder, clip), i, step, len(indices), w, h, f"{graph.grid},{graph.canvas},"
    )
    return await asyncio.to_thread(detail, before, after, regions)


def unsupported(plan: Plan, op: Adjustable) -> bool:
    # A different clock, overlay, or geometric transform would invalidate our
    # source-to-output correspondence. Preserve the edit and expose the reason.
    return any(
        isinstance(a, (Title, Blend))
        or (
            a is not op
            and not isinstance(a, Drop)
            and a.shot == op.shot
            and a.tool
            not in {
                "trim_clip",
                "remove_clip",
                "remove_segment",
                "split_clip",
                "move_clip",
                "volume",
                "audio_gain",
                "fadeInAudio",
                "fadeOutAudio",
            }
        )
        for a in plan.actions
    )


async def reviewed_render(
    root: Path,
    plan: Plan,
    width: int,
    height: int,
    fps: float,
    render: Candidate,
    on_trial: Callable[[Path, int], None] | None = None,
) -> dict[str, Any]:
    with TemporaryDirectory(dir=root, prefix="review-") as work:
        cache = MaskStore(Path(work))
        result = await render(root, plan, cache)
        controls = {
            k: op
            for k, op in enumerate(plan.actions)
            if isinstance(op, (Grade, Region, Tracked)) and goal(op) is not None
        }
        if not controls:
            return result
        logs: dict[int, dict[str, Any]] = {
            k: dict(
                shot=op.shot,
                tool=op.tool,
                goal=goal(op),
                selected=0,
                trials=[],
                metric="luma" if isinstance(op, Grade) else "detail",
                status="combined" if unsupported(plan, op) else "pending",
            )
            for k, op in controls.items()
        }
        best: dict[int, float] = {}
        options = plan
        for attempt in range(3):
            folder = root if not attempt else cache.root / f"trial-{attempt}"
            if attempt:
                (folder / "media").mkdir(parents=True)
                for source in (root / "media").glob("clip-*.mp4"):
                    os.link(source, folder / "media" / source.name)
                result = await render(folder, options, cache)
            if on_trial is not None:
                await asyncio.to_thread(on_trial, folder / "output.mp4", attempt)
            updates = list(options.actions)
            costs = {}
            for k, control in controls.items():
                op = options.actions[k]
                assert isinstance(op, (Grade, Region, Tracked))
                log = logs[k]
                if log["status"] == "combined":
                    continue
                measurement = await measure(op, folder, result, cache, width, height, fps)
                parameter = op.gain if isinstance(op, Grade) else op.strength or 16
                log["trials"].append(dict(parameter=parameter, **measurement))
                value = measurement["value"]
                costs[k] = math.inf if value is None else error(control, value)
                if value is not None and (change := proposal(op, value)):
                    updates[k] = change
            if best and (
                any(costs[k] > v + 1e-6 for k, v in best.items())
                or not any(costs[k] < v - 1e-6 for k, v in best.items())
            ):
                break
            best = costs
            chosen = result
            if attempt:
                for source in [
                    folder / "output.mp4",
                    folder / "edit.mlt",
                    folder / "frame-effects.json",
                    *folder.glob("edit*.json"),
                    *(folder / "media").glob("fx-*.mp4"),
                ]:
                    os.replace(source, root / source.relative_to(folder))
            for k, value in costs.items():
                logs[k].update(
                    selected=attempt,
                    status=(
                        "unmeasurable"
                        if not math.isfinite(value)
                        else "met"
                        if value == 0
                        else "limit"
                    ),
                )
            if updates == options.actions:
                break
            options = Plan(actions=updates)
        path = root / "frame-effects.json"
        receipt = json.loads(path.read_text())
        receipt.update(feedback=list(logs.values()))
        path.write_text(json.dumps(receipt, ensure_ascii=False, indent=2))
        return chosen
