"""Materialize only changed producers. Shotcut still owns the timeline and final render."""

import asyncio
import json
import os
from collections.abc import Sequence
from contextlib import suppress
from pathlib import Path

import cv2
import numpy as np
from camcat.domain.frame_effect import FrameAction, Layer, Tracked
from camcat.rendering.fingerprint import probe_json

from videostudio.frame_graph import Graph
from videostudio.tracking import MaskStore

type Span = tuple[str, float, float]
FFMPEG = ("ffmpeg", "-nostdin", "-v", "error", "-xerror", "-filter_complex_threads", "2")


def input_args(root: Path, clip: Span) -> list[str]:
    name, start, end = clip
    return [
        "-threads",
        "2",
        "-ss",
        f"{start:.9f}",
        "-t",
        f"{end - start:.9f}",
        "-i",
        str(root / name),
    ]


async def terminate(proc: asyncio.subprocess.Process) -> None:
    if proc.returncode is None:
        with suppress(ProcessLookupError):
            proc.kill()
        await proc.communicate()


async def mask_video(root: Path, clip: Span, graph: Graph, path: Path) -> None:
    """PP-HumanSeg's two-class output is a soft mask, registered to the same CFR grid."""
    model = Path(os.environ.get("VIDEOSTUDIO_SEGMENTER", ""))
    if not model.is_file():
        raise ValueError("人物背景处理需要配置 VIDEOSTUDIO_SEGMENTER 指向 PP-HumanSeg 模型。")
    if graph.count > 9000:
        raise ValueError("每个镜头的人像分割最多处理 9000 帧。")
    net = cv2.dnn.readNet(str(model))
    size = 192

    def infer(data: bytes) -> bytes:
        pixels = np.frombuffer(data, dtype=np.uint8).reshape(size, size, 3)
        blob = cv2.dnn.blobFromImage(pixels, 1 / 127.5, (size, size), (127.5,) * 3, swapRB=True)
        net.setInput(blob)
        return bytes(np.clip(net.forward()[0, 1] * 255, 0, 255).astype(np.uint8))

    decoder = await asyncio.create_subprocess_exec(
        *FFMPEG,
        *input_args(root, clip),
        "-an",
        "-filter_threads",
        "2",
        "-vf",
        f"{graph.grid},{graph.canvas},scale={size}:{size},format=bgr24",
        "-pix_fmt",
        "bgr24",
        "-threads",
        "1",
        "-r",
        str(graph.fps),
        "-frames:v",
        str(graph.count),
        "-f",
        "rawvideo",
        "-",
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.DEVNULL,
    )
    try:
        assert decoder.stdout
        with path.open("xb") as out:
            for _ in range(graph.count):
                raw = await decoder.stdout.readexactly(size * size * 3)
                out.write(await asyncio.to_thread(infer, raw))
        # Drain stdout before waiting. Some rawvideo muxers otherwise default to
        # 25 fps and can leave the child blocked writing an extra duplicate.
        remaining, _ = await decoder.communicate()
        if remaining or decoder.returncode:
            raise ValueError("人物分割解码失败。")
    except (asyncio.IncompleteReadError, cv2.error) as error:
        raise ValueError("人物分割失败，请核对视频和模型文件。") from error
    finally:
        await terminate(decoder)


async def materialize(
    root: Path,
    spans: list[Span],
    actions: Sequence[FrameAction],
    width: int,
    height: int,
    fps: float,
    masks: MaskStore,
) -> tuple[list[Span], dict[int, int]]:
    if masks.spans and masks.spans != spans:
        raise ValueError("自动调参期间时间线发生变化，请重新生成。")
    masks.spans = spans
    if any(a.shot > len(spans) for a in actions):
        raise ValueError("效果镜头不存在。")
    donors = {a.source_shot for a in actions if isinstance(a, Layer)}
    if any(i > len(spans) for i in donors):
        raise ValueError("找不到图层素材，请检查镜头编号。")
    result: list[Span] = []
    mapping = {}
    for shot, clip in enumerate(spans, 1):
        if shot in donors:
            continue
        mapping[shot] = len(result) + 1
        selected = [a for a in actions if a.shot == shot]
        if not selected:
            result.append(clip)
            continue
        count = round((clip[2] - clip[1]) * fps)
        for action in selected:
            action.bounds(count, fps)
        meta = await asyncio.to_thread(probe_json, root / clip[0])
        audio = any(s["codec_type"] == "audio" for s in meta["streams"])
        graph = Graph(width, height, fps, count, audio)
        inputs = input_args(root, clip)
        layers = [a for a in selected if isinstance(a, Layer)]
        for layer in layers:
            inputs.extend(input_args(root, spans[layer.source_shot - 1]))
        portrait = [a for a in selected if a.tool.startswith("background_")]
        if portrait and (len(portrait) > 1 or portrait[0] != selected[0]):
            raise ValueError("人物分割请放在该镜头效果的第一步，每个镜头一次。")
        filename = f"media/fx-{shot:03d}.mp4"
        out = root / filename
        mask = root / f"mask-{shot}.gray"
        try:
            if isinstance(selected[0], Tracked):
                path = await masks.get(root, clip, graph, selected[0])
                inputs.extend(["-threads", "2", "-i", str(path)])
            if portrait:
                await mask_video(root, clip, graph, mask)
                inputs.extend(
                    [
                        "-f",
                        "rawvideo",
                        "-pixel_format",
                        "gray",
                        "-video_size",
                        "192x192",
                        "-framerate",
                        str(fps),
                        "-i",
                        str(mask),
                    ]
                )
            args = graph.build(selected, len(layers) + 1)
            proc = await asyncio.create_subprocess_exec(
                *FFMPEG,
                *inputs,
                *args,
                "-c:v",
                "libx264",
                "-threads",
                "2",
                "-crf",
                "13",
                "-preset",
                "veryfast",
                "-pix_fmt",
                "yuv420p",
                "-r",
                str(fps),
                "-movflags",
                "+faststart",
                str(out),
                stderr=asyncio.subprocess.PIPE,
            )
            try:
                _, err = await proc.communicate()
                if proc.returncode:
                    detail = err.decode(errors="replace").replace(str(root), ".")[-360:]
                    raise ValueError(f"镜头 {shot} 的 FFmpeg 处理失败。{detail}")
            finally:
                await terminate(proc)
        finally:
            mask.unlink(missing_ok=True)
        streams = (await asyncio.to_thread(probe_json, out))["streams"]
        video = next(s for s in streams if s["codec_type"] == "video")
        if int(video.get("nb_frames", 0)) != graph.count:
            raise ValueError(f"镜头 {shot} 的处理帧数与预期 {graph.count} 不符。")
        result.append((filename, 0, graph.count / fps))
    receipt = {
        "fps": fps,
        "width": width,
        "height": height,
        "actions": [a.model_dump(exclude_none=True) for a in actions],
        "output_shots": mapping,
        "tracking": list(masks.receipts.values()),
    }
    (root / "frame-effects.json").write_text(json.dumps(receipt, ensure_ascii=False, indent=2))
    return result, mapping
