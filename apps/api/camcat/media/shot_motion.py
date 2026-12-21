"""Time-resolved image motion for short generated shots sent to visual review."""

import json
from pathlib import Path
from typing import Any, Literal

import cv2
import numpy as np
from numpy.typing import NDArray


def _motion_window(frames: list[NDArray[np.uint8]], start: float, fps: float) -> dict[str, Any]:
    from services.local_models.camera_motion import background_motion

    profile = background_motion(np.stack(frames), per_frame=True)
    count = len(frames) - 1
    steps = [s for s in profile["steps"] if s["inlier_fraction"] >= 0.35]
    window: dict[str, Any] = {
        "seconds": [round(start, 2), round(start + count / fps, 2)],
        "coverage": round(len(steps) / count, 2),
    }
    if len(steps) < 4 or len(steps) / count < 0.7:
        return window
    for source, key in (
        ("center_dx", "image_dx_pct_s"),
        ("center_dy", "image_dy_pct_s"),
        ("upper_dx", "upper_dx_pct_s"),
        ("lower_dx", "lower_dx_pct_s"),
    ):
        values = [s[source] for s in steps if source in s]
        if len(values) >= 0.7 * count:
            window[key] = round(float(np.median(values)) * fps * 100, 1)
    window["expansion_pct_s"] = round(
        float(np.median([s["scale"] - 1 for s in steps])) * fps * 100, 1
    )
    # Missing a long stretch makes cadence ambiguous. Interpolate only isolated gaps.
    indices = [s["pair"] for s in steps]
    if max(np.diff([-1, *indices, count])) <= 3:
        dy = np.interp(np.arange(count), indices, [s["center_dy"] * 100 for s in steps])
        track = np.r_[0.0, np.cumsum(dy)]
        t = np.arange(count + 1)
        residual = track - np.polyval(np.polyfit(t, track, 1), t)
        window["vertical_residual_rms_pct"] = round(float(np.sqrt(np.mean(residual**2))), 2)
        signs = np.sign(dy[np.abs(dy) > 0.1])
        window["vertical_reversals"] = int(np.count_nonzero(np.diff(signs)))
    return window


def shot_motion_windows(path: Path) -> list[dict[str, Any]]:
    capture = cv2.VideoCapture(str(path), cv2.CAP_FFMPEG, [cv2.CAP_PROP_N_THREADS, 2])
    try:
        native_fps = float(capture.get(cv2.CAP_PROP_FPS))
        if not np.isfinite(native_fps) or native_fps < 1:
            return []
        stride = max(1, round(native_fps / 24))
        fps = native_fps / stride
        size = max(4, round(fps))
        frames: list[NDArray[np.uint8]] = []
        windows = []
        index, start = 0, 0.0
        while capture.grab():
            if index % stride == 0:
                ok, frame = capture.retrieve()
                if not ok:
                    break
                frames.append(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
                if len(frames) == size + 1:
                    windows.append(_motion_window(frames, start, fps))
                    start = index / native_fps
                    frames = frames[-1:]
            index += 1
        if len(frames) >= 5:
            windows.append(_motion_window(frames, start, fps))
        return windows
    finally:
        capture.release()


def clip_is_frozen(path: Path) -> bool:
    """Require a complete decode within the tolerance for repeated encoded frames."""
    capture = cv2.VideoCapture(str(path), cv2.CAP_FFMPEG, [cv2.CAP_PROP_N_THREADS, 2])
    try:
        reported_frames = capture.get(cv2.CAP_PROP_FRAME_COUNT)
        if not np.isfinite(reported_frames) or reported_frames < 2:
            return False
        expected = int(reported_frames)
        ok, first = capture.read()
        if not ok:
            return False
        for _ in range(1, expected):
            ok, frame = capture.read()
            if not ok or frame.shape != first.shape:
                return False
            difference = cv2.absdiff(first, frame)
            # Check local differences as well as average drift so small moving objects
            # and brief flashes survive a large, otherwise still background.
            if (
                difference.max() > 32
                or difference.mean() > 0.5
                or cv2.blur(difference, (8, 8)).max() > 8
            ):
                return False
        return not capture.grab()
    finally:
        capture.release()


def horizontal_camera_direction(windows: list[dict[str, Any]]) -> Literal["left", "right"] | None:
    """Infer horizontal direction from coherent screen drift, without assigning motion type."""
    stable = [w for w in windows if w.get("coverage", 0) >= 0.7 and "image_dx_pct_s" in w]
    if len(stable) < 2 or len(stable) * 4 < len(windows) * 3:
        return None
    active = [w for w in stable if abs(w["image_dx_pct_s"]) >= 1.0]
    if len(active) < 2 or len(active) * 2 < len(stable):
        return None
    signs = set()
    for window in active:
        dx = float(window["image_dx_pct_s"])
        # Decline cases dominated by approach, zoom or vertical movement.
        if (
            abs(window.get("expansion_pct_s", 0)) > abs(dx)
            or abs(window.get("image_dy_pct_s", 0)) > abs(dx) / 2
        ):
            return None
        signs.add(dx < 0)
    return ("right" if True in signs else "left") if len(signs) == 1 else None


def radial_background_change(
    windows: list[dict[str, Any]],
) -> Literal["growing", "shrinking"] | None:
    """Identify a reliable scale change dominant over translation in the image plane."""
    signs = []
    for window in windows:
        if window.get("coverage", 0) < 0.7 or "expansion_pct_s" not in window:
            continue
        drift = max(abs(window.get("image_dx_pct_s", 0)), abs(window.get("image_dy_pct_s", 0)))
        scale = window["expansion_pct_s"]
        if abs(scale) >= max(2.0, 2 * drift):
            signs.append(scale > 0)
    if len(signs) < 2 or len(signs) * 4 < len(windows) * 3 or len(set(signs)) != 1:
        return None
    return "growing" if signs[0] else "shrinking"


def motion_evidence(
    path: Path, *, camera_slide: Literal["slide_left", "slide_right"] | None = None
) -> str:
    return describe_motion(shot_motion_windows(path), camera_slide)


def describe_motion(
    windows: list[dict[str, Any]], camera_slide: Literal["slide_left", "slide_right"] | None
) -> str:
    evidence = (
        "\nPer-frame measurements of peripheral image features, in successive time windows: "
        + json.dumps(windows, separators=(",", ":"))
        + ". dx/dy are screen motion in percent of width/height per second; positive = "
        "right/down. Positive expansion means the scene grows. Upper and lower describe "
        "image regions, not object identity or known depth. Repeated vertical reversals "
        "and residual RMS describe bobbing about the local drift. Infer motion using these "
        "and visible landmarks together. A sparse visual sample can miss rapid movement. "
        "Low coverage gives no conclusion. These measurements do not establish scene, gait "
        "identity, realism or lighting events."
    )
    if camera_slide is None:
        return evidence
    camera, drift = ("right", "left") if camera_slide == "slide_right" else ("left", "right")
    evidence += (
        f" The original request places the CAMERA travelling {camera}. With fixed heading, "
        f"a stationary landmark should drift {drift} IN THE IMAGE. Describe camera travel "
        "and screen displacement separately. A stationary prop can sweep across the image "
        "without moving on its support. Identify the actual near and far landmarks before "
        "comparing their apparent speeds. Use parallax to distinguish a truck from a pan; "
        "common drift alone cannot prove a truck. The requested direction is a target only."
    )
    for window in windows:
        observations = []
        for key, region in (("upper_dx_pct_s", "upper"), ("lower_dx_pct_s", "lower")):
            if key in window:
                dx = window[key]
                direction = "left" if dx < 0 else "right" if dx > 0 else "still"
                observations.append(f"{region}: {abs(dx):g}% width/s {direction}")
        if observations:
            start, end = window["seconds"]
            evidence += f" Measured screen motion {start:g}-{end:g}s: " + ", ".join(observations)
            evidence += "."
    return evidence


def light_event_evidence(
    path: Path,
    at_ms: int,
    *,
    x_percent: int = 50,
    y_percent: int = 50,
    tolerance_s: float = 0.5,
) -> dict[str, bool]:
    """Corroborate a claimed transient at its reported time on decoded frames."""
    capture = cv2.VideoCapture(str(path), cv2.CAP_FFMPEG, [cv2.CAP_PROP_N_THREADS, 2])
    evidence = {"bright_stroke": False, "illumination_pulse": False}
    try:
        fps = capture.get(cv2.CAP_PROP_FPS)
        if not np.isfinite(fps) or fps <= 0:
            return evidence
        first = max(0, round((at_ms / 1000 - 1.2) * fps))
        last = min(
            int(capture.get(cv2.CAP_PROP_FRAME_COUNT)), round((at_ms / 1000 + 1.2) * fps) + 1
        )
        if last <= first:
            return evidence
        capture.set(cv2.CAP_PROP_POS_FRAMES, first)
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
        tiles, strokes, times = [], [], []
        for index in range(first, last):
            ok, frame = capture.read()
            if not ok:
                break
            h, w = frame.shape[:2]
            gray = cv2.resize(
                cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY),
                (384, max(8, round(384 * h / w))),
                interpolation=cv2.INTER_AREA,
            )
            tiles.append(cv2.resize(gray, (4, 4), interpolation=cv2.INTER_AREA).astype(float))
            h, w = gray.shape
            cx, cy = round(w * x_percent / 100), round(h * y_percent / 100)
            region = gray[max(0, cy - h // 4) : cy + h // 4, max(0, cx - w // 4) : cx + w // 4]
            contrast = cv2.morphologyEx(region, cv2.MORPH_TOPHAT, kernel)
            _, _, stats, _ = cv2.connectedComponentsWithStats((contrast >= 40).astype(np.uint8))
            regions = stats[1:]
            length = np.hypot(regions[:, cv2.CC_STAT_WIDTH], regions[:, cv2.CC_STAT_HEIGHT])
            area = regions[:, cv2.CC_STAT_AREA]
            thin = length[(area >= 10) & (area <= 3.5 * length)]
            strokes.append(float(thin.max(initial=0)) / np.hypot(*gray.shape))
            times.append(index / fps)
    finally:
        capture.release()
    if len(times) < 3:
        return evidence
    t, levels, lines = np.array(times), np.stack(tiles), np.array(strokes)
    # The visual model samples sparsely. Allow a half-second error in peak localization.
    for i in np.flatnonzero(np.abs(t - at_ms / 1000) <= tolerance_s):
        before = (t < t[i] - 0.07) & (t >= t[i] - 0.75)
        after = (t > t[i] + 0.07) & (t <= t[i] + 0.75)
        adjacent = before | after
        if (
            adjacent.any()
            and lines[i] >= 0.055
            and lines[i] - np.percentile(lines[adjacent], 20) >= 0.025
        ):
            evidence["bright_stroke"] = True
        onset = before & (t >= t[i] - 0.2)
        if onset.any() and after.any():
            baseline = np.maximum(
                np.percentile(levels[onset], 20, axis=0), np.percentile(levels[after], 20, axis=0)
            )
            if np.count_nonzero(levels[i] - baseline >= 12) >= 4:
                evidence["illumination_pulse"] = True
    return evidence
