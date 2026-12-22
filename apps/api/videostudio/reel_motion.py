"""Read short chronological sequences from the rendered output, at bounded resolution."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

Span = tuple[float, float]
RATE = 6


def viewing_windows(duration: float, events: list[float]) -> list[Span]:
    if duration <= 15:
        return [(0, duration)]
    # Always see both ends. Spend the middle window on the densest disagreement.
    centers = [
        duration / 2,
        *(min(duration - 7.5, max(7.5, e)) for e in events if 4.5 <= e <= duration - 4.5),
    ]
    center = max(
        centers, key=lambda t: (sum(abs(t - e) < 2.5 for e in events), -abs(t - duration / 2))
    )
    return [(0, 4.5), (center - 3, center + 3), (duration - 4.5, duration)]


def motion(video: Path, windows: list[Span]) -> list[np.ndarray]:
    """Uniformly sample each requested span. Never pad a failed decode with stills."""
    cap = cv2.VideoCapture(str(video))
    frames: list[np.ndarray] = []
    try:
        fps = cap.get(cv2.CAP_PROP_FPS)
        count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        if not fps or not count:
            raise ValueError("审片视频不可读。")
        for left, right in windows:
            n = max(1, round(round(min(15, right - left) * RATE, 8)))
            positions = [
                min(count - 1, int((left + (right - left) * i / n) * fps)) for i in range(n)
            ]
            next_frame = positions[0]
            cap.set(cv2.CAP_PROP_POS_FRAMES, next_frame)
            for index in positions:
                if index < next_frame:
                    frames.append(frames[-1])
                    continue
                while next_frame < index:
                    if not cap.grab():
                        raise ValueError("无法解码审片序列。")
                    next_frame += 1
                success, frame = cap.read()
                if not success:
                    raise ValueError("无法读取审片序列。")
                next_frame += 1
                h, w = frame.shape[:2]
                scale = 512 / max(h, w)
                dims = 2 * round(w * scale / 2), 2 * round(h * scale / 2)
                frames.append(cv2.resize(frame, dims, interpolation=cv2.INTER_AREA))
    finally:
        cap.release()
    return frames


def show(path: Path, first: list[np.ndarray], second: list[np.ndarray] | None = None) -> str:
    h, w = first[0].shape[:2]
    axis = 0 if w >= h else 1
    dims = (w, h) if second is None else ((w, h * 2) if axis == 0 else (2 * w, h))
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter.fourcc(*"mp4v"), RATE, dims)
    if not writer.isOpened():
        raise ValueError("无法创建审片视频。")
    try:
        if second is None:
            for frame in first:
                writer.write(frame)
        else:
            for a, b in zip(first, second, strict=True):
                writer.write(np.concatenate((a, b), axis=axis))
    finally:
        writer.release()
    return "first = top, second = bottom" if axis == 0 else "first = left, second = right"
