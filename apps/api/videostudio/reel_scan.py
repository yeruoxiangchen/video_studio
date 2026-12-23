"""Measure changes over time and select bounded, time-distributed shots for the VLM."""

from __future__ import annotations

import math
import subprocess
from bisect import bisect_left, bisect_right
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import cv2
import numpy as np
from camcat.domain.project import StrictModel
from camcat.media.ffmpeg import detect_scene_cuts
from camcat.media.segmentation import build_segments

from videostudio.quality import face_boxes


@dataclass(frozen=True)
class Window:
    start: float
    end: float
    quality: float


Band = Literal["none", "top", "bottom", "both"]


class Profile(StrictModel):
    motion: float
    direction: float
    dark: float
    light: float
    focus_x: float
    focus_y: float
    faces: int
    bottom: float
    top: float
    caption_band: Band = "none"


def caption_band(frames: list[np.ndarray]) -> Band:
    """Persistent lines of small bright strokes. Ignore corners and isolated flashes."""
    if len(frames) < 2:
        return "none"
    h, w = frames[0].shape[:2]
    if h < 90 or w < 120:
        return "none"
    kernel = np.ones((7, 7), np.uint8)
    last = None
    occupied = [False, False]
    for image in frames:
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        detail = cv2.morphologyEx(gray, cv2.MORPH_TOPHAT, kernel)
        ink = (gray > 150) & (detail > 67)
        if last is not None:
            stable = (ink & last)[:, w // 8 : 7 * w // 8]
            counts = stable.sum(axis=1)
            for j, ratio in enumerate((0.05, 0.73)):
                y = int(h * ratio)
                line = counts[y : y + int(h * 0.22)]
                if np.convolve(line, np.ones(6), mode="valid").max() >= 0.14 * w:
                    occupied[j] = True
        last = ink
    if all(occupied):
        return "both"
    return "top" if occupied[0] else "bottom" if occupied[1] else "none"


def select_windows(windows: list[Window], budget: int) -> list[Window]:
    if not windows or budget < 1:
        return []
    count = min(len(windows), budget)
    if count > 20:
        coarse = select_windows(windows, 20)
        others = [w for w in windows if w not in coarse]
        return sorted(coarse + select_windows(others, count - 20), key=lambda w: w.start)
    # Spread the budget over time, even when one scene contains dozens of brief cuts.
    start, end = windows[0].start, windows[-1].end
    bins: list[list[Window]] = [[] for _ in range(count)]
    for w in windows:
        idx = int(((w.start + w.end) / 2 - start) * count / (end - start))
        bins[min(count - 1, idx)].append(w)
    selected = [max(g, key=lambda w: w.quality) for g in bins if g]
    remaining = sorted((w for w in windows if w not in selected), key=lambda w: -w.quality)
    selected.extend(remaining[: count - len(selected)])
    return sorted(selected, key=lambda w: w.start)


def profile(frames: list[np.ndarray], *, faces: bool = False) -> Profile:
    """Use optical flow plus edges and detected faces as a proxy for subject position."""
    gray = [
        cv2.cvtColor(cv2.resize(f, (160, 90), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY)
        for f in frames
    ]
    if not gray:
        raise ValueError("没有可用的画面样本。")
    speeds, horizontal = [], []
    for a, b in zip(gray, gray[1:], strict=False):
        flow = cv2.calcOpticalFlowFarneback(a, b, None, 0.5, 3, 17, 3, 5, 1.1, 0)
        mag = cv2.magnitude(flow[..., 0], flow[..., 1])
        speeds.append(min(1.0, float(np.mean(mag)) / 3))
        horizontal.append(float(flow[..., 0].mean()))
    density = np.zeros((90, 160), np.float32)
    count = 0
    detector = (
        cv2.CascadeClassifier(
            str(Path(cv2.__file__).parent / "data" / "haarcascade_frontalface_default.xml")
        )
        if faces
        else None
    )
    for i, im in enumerate(gray):
        edges = cv2.Canny(im, 45, 110).astype(np.float32) / 255
        weights = edges + abs(im.astype(np.float32) - float(np.median(im))) / 512
        if detector is not None and i in {0, len(gray) // 2, len(gray) - 1}:
            for x, y, x2, y2 in face_boxes(frames[i], detector):
                count += 1
                weights[int(y * 90) : math.ceil(y2 * 90), int(x * 160) : math.ceil(x2 * 160)] += 8
        density += weights
    total = float(density.sum())
    levels = [float(im.mean()) for im in gray]
    return Profile(
        motion=round(float(np.mean(speeds)), 4) if speeds else 0,
        direction=round(float(np.mean(horizontal)), 4) if horizontal else 0,
        dark=round(sum(x < 18 for x in levels) / len(levels), 4),
        light=round(float(np.mean(levels)) / 255, 4),
        focus_x=round(float(density.sum(axis=0) @ (np.arange(160) + 0.5)) / (160 * total), 4)
        if total
        else 0.5,
        focus_y=round(float(density.sum(axis=1) @ (np.arange(90) + 0.5)) / (90 * total), 4)
        if total
        else 0.5,
        bottom=round(float(density[59:81].sum()) / total, 4) if total else 0,
        top=round(float(density[9:31].sum()) / total, 4) if total else 0,
        faces=count,
        caption_band=caption_band(frames),
    )


def preview_profile(path: Path) -> Profile:
    cap = cv2.VideoCapture(str(path))
    frames: list[np.ndarray] = []
    try:
        while len(frames) < 20:
            ok, f = cap.read()
            if not ok:
                break
            frames.append(f)
    finally:
        cap.release()
    return profile(frames, faces=True)


def continuous_window(window: Window, cuts: list[float], fps: int, padding: float) -> Window | None:
    """Keep the longest unbroken take even if the first pass merged a short scene."""
    left = window.start
    parts = []
    for cut in cuts:
        if not window.start < cut < window.end:
            continue
        right = math.floor((cut - padding) * fps + 1e-7) / fps
        parts.append((left, right))
        left = math.ceil((cut + padding) * fps - 1e-7) / fps
    parts.append((left, window.end))
    a, b = max(parts, key=lambda part: part[1] - part[0])
    return Window(a, b, window.quality) if b - a >= 1.15 else None


def diversify(
    selected: list[Window],
    candidates: list[Window],
    thumbnails: np.ndarray,
    rate: int,
    *,
    capacity: int = 0,
) -> list[Window]:
    """Spend repeated views on new actions, keeping both ends and respecting the VLM cap."""
    if len(selected) < 4 or len(candidates) <= len(selected):
        return selected

    def descriptor(w: Window) -> np.ndarray:
        ticks = [
            min(len(thumbnails) - 1, round((w.start + t * (w.end - w.start)) * rate))
            for t in (0.25, 0.5, 0.75)
        ]
        return np.asarray(np.median(thumbnails[ticks], axis=0), dtype=np.float32).ravel()

    def gap(a: np.ndarray, b: np.ndarray) -> float:
        return float(np.mean(np.abs(a - b)))

    descriptors = {w: descriptor(w) for w in selected}
    kept = [selected[0], selected[-1]]
    for w in sorted(selected[1:-1], key=lambda w: -w.quality):
        if min(gap(descriptors[w], descriptors[k]) for k in kept) >= 12:
            kept.append(w)
    # Small reappearances (a reaction or a return to the speaker) are intentional.
    if len(kept) > 0.75 * len(selected):
        return selected
    pool = [w for w in candidates if w not in descriptors]
    if not pool:
        return selected
    others = np.stack([descriptor(w) for w in pool])
    nearest = np.full(len(pool), np.inf)

    def update(view: np.ndarray) -> None:
        np.minimum(nearest, np.abs(others - view).mean(axis=1), out=nearest)

    for w in kept:
        update(descriptors[w])
    # A brief flash is often a transition. Prefer a usable hold at similar novelty.
    utility = np.array([min(1.0, (w.end - w.start) / 3) for w in pool])
    while len(kept) < max(capacity, len(selected)):
        if nearest.max() < 12:
            break
        index = int(np.argmax(np.where(nearest >= 12, nearest * utility, -1)))
        kept.append(pool[index])
        update(others[index])
    for w in selected:
        if len(kept) < len(selected) and w not in kept:
            kept.append(w)
    return sorted(kept, key=lambda w: w.start)


def make_proxy(path: Path, proxy: Path, rate: int = 5) -> None:
    """Single low-res source pass, also used by offline review replay."""
    subprocess.run(
        [
            "ffmpeg",
            "-v",
            "error",
            "-nostdin",
            "-y",
            "-threads",
            "3",
            "-filter_threads",
            "2",
            "-protocol_whitelist",
            "file",
            "-i",
            str(path),
            "-an",
            "-vf",
            f"fps={rate},scale=256:256:force_original_aspect_ratio=decrease:force_divisible_by=2,setsar=1",
            "-pix_fmt",
            "yuv420p",
            "-threads",
            "2",
            "-preset",
            "veryfast",
            "-c:v",
            "libx264",
            str(proxy),
        ],
        timeout=240,
        check=True,
    )


def scan(
    path: Path, proxy: Path, duration: float, fps: int, limit: int, *, capacity: int = 0
) -> list[Window]:
    """One low-res scan and a fixed number of source seeks, independent of output length."""
    rate = 5
    make_proxy(path, proxy, rate)
    cuts = detect_scene_cuts(proxy, threshold=0.24)
    # A cut between pictures with similar luminance can still replace the entire
    # subject. Confirm weaker scene scores by a large change of colour distribution.
    weak = {round(x * rate) for x in detect_scene_cuts(proxy, threshold=0.135)}
    boundaries = set(cuts)
    scenes = build_segments(
        duration=duration, fixed_window=8, minimum_duration=1.6, scene_cuts=cuts
    )
    cap = cv2.VideoCapture(str(proxy))
    quality: list[float] = []
    thumbnails = []
    prev = None
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            thumbnails.append(cv2.resize(frame, (12, 8), interpolation=cv2.INTER_AREA))
            if len(quality) in weak or len(quality) + 1 in weak:
                hist = cv2.calcHist(
                    [frame], [0, 1, 2], None, [12, 12, 12], [0, 256, 0, 256, 0, 256]
                )
                hist /= hist.sum()
                if (
                    len(quality) in weak
                    and prev is not None
                    and cv2.compareHist(hist, prev, cv2.HISTCMP_BHATTACHARYYA) > 0.57
                ):
                    boundaries.add(len(quality) / rate)
                prev = hist
            g = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            mean = float(g.mean())
            quality.append(
                min(float(g.std()) / 50, 1) * 0.55
                + min(float(cv2.Laplacian(g, cv2.CV_32F).var()) / 170, 1) * 0.45
                - (1.5 if mean < 18 or mean > 244 else 0)
            )
    finally:
        cap.release()
    if not quality:
        raise ValueError("视频代理中没有有效画面。")
    candidates = []
    for scene in scenes:
        # Avoid cutting right into a fade or borrowing a frame from the next scene.
        a = math.ceil((scene.start + 0.2) * fps) / fps
        z = math.floor((min(scene.end, duration) - 0.2) * fps) / fps
        if z - a < 1.15:
            continue
        q = quality[math.ceil(a * rate) : int(z * rate)]
        if q:
            candidates.append(Window(a, z, float(np.mean(q)) + min(z - a, 5) * 0.06))
    usable = [w for w in candidates if w.quality > 0.08]
    ordered = sorted(boundaries)
    pool = usable or candidates
    trims = {
        w: continuous_window(
            w, ordered[bisect_right(ordered, w.start) : bisect_left(ordered, w.end)], fps, 1 / rate
        )
        for w in pool
    }
    selected = [v for w in select_windows(pool, limit) if (v := trims[w]) is not None]
    return diversify(
        selected, [v for v in trims.values() if v], np.asarray(thumbnails), rate, capacity=capacity
    )
