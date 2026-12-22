"""Register tracking input on the exact Shotcut grid. No raw paths cross the provider API."""

import asyncio
import json
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import httpx
from camcat.domain.frame_effect import Tracked
from camcat.rendering.fingerprint import probe_json

from videostudio.frame_graph import Graph


@dataclass
class MaskStore:
    """Job-local immutable masks shared by successive strength trials only."""

    root: Path
    receipts: dict[int, dict[str, Any]] = field(default_factory=dict)
    spans: list[tuple[str, float, float]] = field(default_factory=list)

    def path(self, shot: int) -> Path:
        return self.root / f"mask-{shot}.mkv"

    async def get(
        self, root: Path, clip: tuple[str, float, float], graph: Graph, op: Tracked
    ) -> Path:
        path = self.path(op.shot)
        if op.shot not in self.receipts:
            self.receipts[op.shot] = await make_mask(root, clip, graph, op, path)
        return path


async def request_mask(
    source: Path, mask: Path, op: Tracked, frames: int, fps: float
) -> dict[str, Any]:
    url = os.environ.get("VIDEOSTUDIO_TRACK_URL", "").rstrip("/")
    if not url:
        raise ValueError("跟踪和精细分割需要配置 VIDEOSTUDIO_TRACK_URL 并启动本地跟踪服务。")
    selection: dict[str, Any] = dict(target=op.target, pick=op.pick, frames=frames, fps=fps)
    if op.pad:
        selection["pad"] = op.pad
    if op.x is not None and op.y is not None and op.w and op.h:
        selection["box"] = [op.x, op.y, op.x + op.w, op.y + op.h]
    try:
        async with httpx.AsyncClient(
            trust_env=False, timeout=httpx.Timeout(1200, connect=8)
        ) as client:
            with source.open("rb") as f:
                async with client.stream(
                    "POST",
                    f"{url}/v1/mask",
                    files={"video": ("input.mp4", f, "video/mp4")},
                    data={"selection": json.dumps(selection)},
                ) as response:
                    if response.status_code == 422:
                        raise ValueError(
                            "跟踪服务未能定位目标，请检查英文描述、起始画面或指定起始框。"
                        )
                    response.raise_for_status()
                    receipt = json.loads(response.headers.get("X-VideoStudio-Mask", "null"))
                    if (
                        not isinstance(receipt, dict)
                        or receipt.get("frames") != frames
                        or not (0 < receipt.get("visible", 0) <= frames)
                    ):
                        raise ValueError("跟踪服务未返回有效的逐帧记录。")
                    with mask.open("xb") as out:
                        async for chunk in response.aiter_bytes():
                            out.write(chunk)
    except httpx.HTTPError as exc:
        raise ValueError("目标跟踪服务不可用，请核对地址、模型和运行状态。") from exc
    meta = await asyncio.to_thread(probe_json, mask, count_frames=True)
    video: dict[str, Any] = next((s for s in meta["streams"] if s["codec_type"] == "video"), {})
    if video.get("codec_name") != "ffv1" or int(video.get("nb_read_frames", 0)) != frames:
        raise ValueError("跟踪遮罩的编码或帧数与请求不一致。")
    return dict(receipt)


async def make_mask(
    root: Path, clip: tuple[str, float, float], graph: Graph, op: Tracked, mask: Path
) -> dict[str, Any]:
    from videostudio.frame_fx import FFMPEG, input_args, terminate

    start, stop = op.bounds(graph.count, graph.fps)
    if stop - start > 9000:
        raise ValueError("单次目标跟踪最多处理 9000 帧，请分段处理。")
    source = root / f"tracker-{op.shot}.mp4"
    scale = min(1, 960 / max(graph.width, graph.height))
    w, h = (max(2, round(d * scale / 2) * 2) for d in (graph.width, graph.height))
    filters = (
        f"{graph.grid},trim=start_frame={start}:end_frame={stop},setpts=PTS-STARTPTS,"
        f"{graph.canvas},scale={w}:{h}"
    )
    try:
        proc = await asyncio.create_subprocess_exec(
            *FFMPEG,
            *input_args(root, clip),
            "-an",
            "-filter_threads",
            "2",
            "-vf",
            filters,
            "-c:v",
            "libx264",
            "-threads",
            "2",
            "-crf",
            "14",
            "-preset",
            "veryfast",
            "-frames:v",
            str(stop - start),
            "-r",
            str(graph.fps),
            str(source),
            stderr=asyncio.subprocess.PIPE,
        )
        try:
            await proc.communicate()
            if proc.returncode:
                raise ValueError("跟踪输入转换失败。")
        finally:
            await terminate(proc)
        request = op.model_copy(update={"pad": max(1, round(op.pad * scale))}) if op.pad else op
        receipt = await request_mask(source, mask, request, stop - start, graph.fps)
        return {**receipt, "shot": op.shot, "start_frame": start + 1, "tool": op.tool}
    finally:
        source.unlink(missing_ok=True)
