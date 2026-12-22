"""Independent decoded checks, also run on unchanged control exports to measure false passes."""

import argparse
import json
import math
import subprocess
from collections import Counter
from pathlib import Path
from typing import Any

import cv2
import numpy as np


def frames(path: Path, limit: int = 512) -> np.ndarray:
    capture = cv2.VideoCapture(str(path))
    result = []
    try:
        scale = min(1.0, limit / max(1, capture.get(3), capture.get(4)))
        while True:
            ok, pic = capture.read()
            if not ok:
                break
            if scale < 1:
                pic = cv2.resize(pic, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
            result.append(pic)
    finally:
        capture.release()
    if not result:
        raise ValueError("No video frames")
    return np.stack(result)


def pcm(path: Path) -> np.ndarray:
    return np.frombuffer(
        subprocess.check_output(
            [
                "ffmpeg",
                "-nostdin",
                "-v",
                "error",
                "-i",
                str(path),
                "-map",
                "0:a:0",
                "-ac",
                "1",
                "-ar",
                "16000",
                "-f",
                "f32le",
                "-",
            ]
        ),
        dtype="<f4",
    )


def diff(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.abs(a.astype(np.float32) - b).mean())


def dist(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    return np.array([diff(u, v) for u, v in zip(a, b, strict=True)])


def mono(a: np.ndarray) -> np.ndarray:
    return np.stack([cv2.cvtColor(f, cv2.COLOR_BGR2GRAY) for f in a])


def chroma(a: np.ndarray) -> float:
    return float(np.ptp(a, axis=-1).mean())


def detail(a: np.ndarray) -> float:
    y = mono(a).astype(np.float32)
    return float((np.abs(np.diff(y, axis=1)).mean() + np.abs(np.diff(y, axis=2)).mean()) / 2)


def ratio(a: float, b: float) -> float:
    return a / max(b, 1e-6)


def ruler(what: str, fps: int) -> np.ndarray:
    tick = np.arange(3 * fps)
    if what == "reverse":
        return tick[::-1]
    if what == "freeze":
        tick[fps : 2 * fps] = fps
    if what == "speed":
        return np.r_[tick[:fps], tick[fps : 2 * fps : 2], tick[2 * fps :]]
    if what == "slow":
        return tick.repeat(2)
    if what == "quarter":
        return tick.repeat(4)
    if what == "fast":
        return tick[::4]
    if what == "cut_reverse":
        return np.r_[tick[12:24], tick[24:48][::-1], tick[48:60]]
    if what == "transition":
        return np.arange(round(5.5 * fps))
    return tick


def audio_check(
    kind: str,
    clip: str,
    mapping: np.ndarray,
    fps: int,
    original: Path,
    output: Path,
    m: dict[str, float],
) -> bool:
    a, b = pcm(original), pcm(output)
    m["audio_drift_ms"] = abs(len(b) / 16000 - len(mapping) / fps) * 1000
    if m["audio_drift_ms"] > 65 or np.std(a) > 0.003 and np.std(b) < 0.0005:
        return False
    if kind == "attenuate":
        levels = []
        for second in range(3):
            k = second * 16000
            block = slice(k + 1700, k + 14300)
            before = np.std(a[block])
            if before < 0.0001:
                return False
            levels.append(20 * math.log10(max(1e-6, np.std(b[block]) / before)))
        m["middle_db"] = levels[1]
        m["outside_db"] = max(abs(levels[0]), abs(levels[2]))
        return abs(levels[1] + 12) < 1 and m["outside_db"] < 0.8
    if clip == "clock":
        # Independent tone changes every second. Estimate dominant frequency around
        # each planned segment's midpoint, including the true sound under a freeze.
        sequence = (np.arange(3 * fps) if kind == "freeze" else mapping) // fps
        errors = []
        for block in np.split(np.arange(len(sequence)), np.flatnonzero(np.diff(sequence)) + 1):
            center = int((block.mean() + 0.5) * 16000 / fps)
            radius = min(1800, int(0.35 * len(block) * 16000 / fps))
            chunk = b[center - radius : center + radius]
            peak = np.argmax(np.abs(np.fft.rfft(chunk * np.hanning(len(chunk)), n=16000)))
            errors.append(abs(peak - (440 + 220 * sequence[block[0]])))
        m["max_tone_error_hz"] = float(max(errors))
        return max(errors) < 15
    if kind not in {"transition", "speed", "slow", "reverse"} and np.std(a) > 0.002:
        m["level_delta_db"] = 20 * math.log10(float(np.std(b) / np.std(a)))
        return abs(m["level_delta_db"]) < 1
    return True


def subject(
    kind: str,
    clip: str,
    a: np.ndarray,
    b: np.ndarray,
    insert: np.ndarray | None,
    m: dict[str, float],
) -> bool:
    # Interior boxes annotated on the source before scoring. No predicted masks as labels.
    boxes = {
        "portrait_a": ((0.30, 0.44, 0.39, 0.55), (0.79, 0.08, 0.97, 0.85)),
        "portrait_b": ((0.38, 0.25, 0.48, 0.44), (0.06, 0.12, 0.22, 0.82)),
        "driver": ((0.27, 0.37, 0.32, 0.47), (0.77, 0.22, 0.96, 0.58)),
    }

    def sample(x: np.ndarray, coords: tuple[float, ...]) -> np.ndarray:
        left, t, r, d = coords
        h, w = x.shape[1:3]
        return x[:, int(t * h) : int(d * h), int(left * w) : int(r * w)]

    person, wall = boxes[clip.removesuffix("_pattern")]
    p, q = sample(a, person), sample(b, person)
    bg, new = sample(a, wall), sample(b, wall)
    m["face_mae"] = diff(p, q)
    m["face_p95"] = float(np.percentile(dist(p, q), 95))
    if kind == "background_replace":
        assert insert is not None
        m["background_mae"] = diff(sample(insert, wall), new)
        m["background_delta"] = diff(bg, new)
        right = m["background_mae"] < 12 and m["background_delta"] > 12
    elif kind == "background_gray":
        m["background_color_ratio"] = ratio(chroma(new), chroma(bg))
        m["face_color_ratio"] = ratio(chroma(q), chroma(p))
        right = m["background_color_ratio"] < 0.4 and m["face_color_ratio"] > 0.65
    else:
        # A uniform wall has little measurable texture. Compare to independent
        # Gaussian smoothing in background boxes, and reject inconclusive cases.
        target = np.stack([cv2.GaussianBlur(f, (0, 0), 6.4) for f in a])
        target = sample(target, wall)
        m["background_detail_ratio"] = ratio(detail(new), detail(bg))
        m["blur_signal"] = diff(bg, target)
        m["blur_error"] = diff(new, target)
        right = (
            m["blur_signal"] >= 1.5
            and m["blur_error"] < 0.8 * m["blur_signal"]
            and m["background_detail_ratio"] < 0.8
        )
    return right and m["face_mae"] < 10 and m["face_p95"] < 18


def image_check(
    kind: str,
    clip: str,
    f: int,
    a: np.ndarray,
    b: np.ndarray,
    insert: np.ndarray | None,
    m: dict[str, float],
) -> bool:
    h, w = a.shape[1:3]
    if kind in {"single", "mono", "invert", "mirror", "blur", "sequence", "pip"}:
        i, j = {
            "single": (f, f + 1),
            "blur": (f // 2, 5 * f // 2),
            "pip": (f // 2, 5 * f // 2),
        }.get(kind, (f, 2 * f))
        mask = np.ones(len(a), bool)
        mask[i:j] = False
        if kind == "invert":
            mask[:] = True
            mask[[0, -1]] = False
        if kind == "sequence":
            mask[5 * f // 2 :] = False
        m["protected_max_mae"] = float(dist(a[mask], b[mask]).max())
        if m["protected_max_mae"] > 7:
            return False
        if kind == "single":
            m["gain"] = ratio(float(mono(b[i:j]).mean()), float(mono(a[i:j]).mean()))
            return abs(m["gain"] - 0.3) < 0.09
        if kind == "invert":
            src, dst = mono(a[[0, -1]]), mono(b[[0, -1]])
            m["inverted_mae"] = diff(255 - src, dst)
            return m["inverted_mae"] < 22 and diff(src, dst) > 25
        if kind == "mono":
            m["max_chroma"] = max(chroma(x) for x in b[i:j])
            return (
                m["max_chroma"] < 5 and chroma(a[i:j]) > 8 and diff(mono(a[i:j]), mono(b[i:j])) < 6
            )
        if kind == "mirror":
            m["ref_mae"] = diff(a[i:j, :, ::-1], b[i:j])
            return m["ref_mae"] < 7 and diff(a[i:j], b[i:j]) > 8
        if kind == "sequence":
            center = np.s_[i:j, h // 4 : 3 * h // 4, w // 4 : 3 * w // 4]
            m["detail_ratio"] = ratio(detail(b[center]), detail(a[center]))
            m["tail_ratio"] = ratio(float(b[-1].mean()), float(a[-1].mean()))
            return chroma(b[i:j]) < 5 and m["detail_ratio"] < 0.72 and m["tail_ratio"] < 0.22
    if kind in {"blur", "moving_mosaic", "pip"}:
        start, end = (0, len(a)) if kind == "moving_mosaic" else (f // 2, 5 * f // 2)
        inside = []
        outside = []
        matches = []
        for t in range(start, end):
            progress = (t - start) / max(1, end - start - 1)
            x, width = {
                "blur": (0.25, 0.5),
                "moving_mosaic": (0.625 * progress, 0.375),
                "pip": (0.125 + 0.375 * progress, 0.5),
            }[kind]
            x0, x1 = round(w * x), round(w * (x + width))
            y0, y1 = h // 4, 3 * h // 4
            keep = np.ones((h, w), bool)
            keep[y0 - 3 : y1 + 3, max(0, x0 - 3) : x1 + 3] = False
            outside.append(diff(a[t][keep], b[t][keep]))
            left = np.s_[y0 + 4 : y1 - 4, x0 + 4 : x1 - 4]
            orig, actual = a[t][left], b[t][left]
            inside.append((orig, actual))
            if kind == "pip":
                assert insert is not None
                ref = cv2.resize(insert[t - start], (w // 2, h // 2), interpolation=cv2.INTER_AREA)
                matches.append(diff(ref[4:-4, 4:-4], actual))
        raw, changed = map(np.stack, zip(*inside, strict=True))
        m.update(outside_p95=float(np.percentile(outside, 95)), inside_mae=diff(raw, changed))
        if kind == "pip":
            m["insert_mae"] = float(np.mean(matches))
            return m["outside_p95"] < 6 and m["insert_mae"] < 11 and m["inside_mae"] > 12
        m["detail_ratio"] = ratio(detail(changed), detail(raw))
        return (
            m["outside_p95"] < 6
            and m["inside_mae"] > 2
            and m["detail_ratio"] < (0.45 if kind == "blur" else 0.8)
        )
    if kind in {"zoom", "rotate"}:
        errors = []
        for k in [0, len(a) // 2, len(a) - 1]:
            t = k / (len(a) - 1)
            rot = cv2.getRotationMatrix2D(
                ((w - 1) / 2, (h - 1) / 2),
                -180 * t if kind == "rotate" else 0,
                1 + 0.6 * t if kind == "zoom" else 1,
            )
            ref = cv2.warpAffine(a[k], rot, (w, h))
            errors.append(diff(ref, b[k]))
        m.update(
            start_mae=errors[0], mid_mae=errors[1], end_mae=errors[2], end_change=diff(a[-1], b[-1])
        )
        return max(errors) < 14 and errors[2] < m["end_change"] * 0.55
    if kind.startswith("background_"):
        return subject(kind, clip, a, b, insert, m)
    if kind == "key":
        center = b[:, h // 4 + 6 : 3 * h // 4 - 6, w // 4 + 6 : 3 * w // 4 - 6]
        outside = np.ones((h, w), bool)
        outside[h // 4 - 6 : 3 * h // 4 + 6, w // 4 - 6 : 3 * w // 4 + 6] = False
        m["red_fraction"] = float(
            ((center[..., 2] > 205) & (center[..., 1] < 35) & (center[..., 0] < 35)).mean()
        )
        m["outside_mae"] = diff(a[:, outside], b[:, outside])
        return m["red_fraction"] > 0.98 and m["outside_mae"] < 6
    if kind == "transition":
        assert insert is not None
        mid = round(2.75 * f)
        left = a[mid, :, ::-1]
        right = insert[mid - round(2.5 * f)]
        m["crossfade_mae"] = diff(cv2.addWeighted(left, 0.5, right, 0.5, 0), b[mid])
        return (
            m["crossfade_mae"] < 17
            and diff(b[0], a[0, :, ::-1]) < 7
            and diff(b[-1], insert[-1]) < 7
        )
    if kind == "title":
        e = dist(mono(a), mono(b))
        m["visible_delta"] = float(e[f + 1 : 2 * f - 1].mean())
        m["hidden_delta"] = float(np.r_[e[: f - 1], e[2 * f + 1 :]].mean())
        return chroma(b) < 5 and m["visible_delta"] > m["hidden_delta"] + 0.5
    if kind == "flip":
        return diff(a[:, ::-1], b) < 7 and diff(a, b) > 8
    if kind == "sharpen":
        m["detail_ratio"] = ratio(detail(b), detail(a))
        return m["detail_ratio"] > 1.05 and diff(a, b) < 18
    if kind == "denoise":
        m["noise_ratio"] = ratio(diff(b[1:], b[:-1]), diff(a[1:], a[:-1]))
        return m["noise_ratio"] < 0.93
    if kind == "vignette":
        center = np.s_[:, 2 * h // 5 : 3 * h // 5, 2 * w // 5 : 3 * w // 5]
        corner = np.s_[:, : h // 6, : w // 6]
        for k, box in [("corner", corner), ("center", center)]:
            m[k] = ratio(float(b[box].mean()), float(a[box].mean()))
        return 0.8 < m["center"] < 1.15 and m["corner"] < m["center"] - 0.15
    if kind == "sepia":
        m["warmth"] = float(b[..., 2].mean() - b[..., 0].mean())
        return m["warmth"] > 12 and diff(a, b) > 7
    if kind == "vintage":
        m["delta"] = diff(a, b)
        return m["delta"] > 6 and diff(mono(a), mono(b)) < 45
    if kind == "desaturate":
        m["color_ratio"] = ratio(chroma(b), chroma(a))
        return abs(m["color_ratio"] - 0.4) < 0.14 and diff(mono(a), mono(b)) < 7
    if kind == "attenuate":
        return diff(a, b) < 6
    raise ValueError(f"Unknown check {kind}")


def verify(
    row: dict[str, Any],
    base: Path,
    edited: Path,
    insert_path: Path | None,
    sound: bool,
    a: np.ndarray,
) -> dict[str, Any]:
    m: dict[str, float] = {}
    f, kind, clip = row["fps"], row["check"], row["clip"]
    same = base == edited
    b = a if same else frames(edited)
    mapping = ruler(kind, f)
    checks = {"geometry": a.shape[1:] == b.shape[1:], "length": len(b) == len(mapping)}
    m.update(expected_frames=len(mapping), actual_frames=len(b))
    if all(checks.values()):
        if row["group"] == "time":
            err = dist(a[mapping], b)
            m.update(aligned_mae=float(err.mean()), aligned_p95=float(np.percentile(err, 95)))
            valid = m["aligned_mae"] < 5 and m["aligned_p95"] < 9
            if len(a) == len(b):
                if kind == "freeze":
                    m["frozen_motion"] = diff(b[f + 1 : 2 * f], b[f : 2 * f - 1])
                    m["change"] = diff(b[f : 2 * f], a[f : 2 * f])
                    valid &= m["frozen_motion"] < 1.2 and m["change"] > 0.8
                else:
                    valid &= diff(a, b) > m["aligned_mae"] + 1
            checks["retime"] = valid
        else:
            extra = frames(insert_path) if insert_path else None
            if extra is not None and len(extra) != len(a):
                # Donors have their own fps. Compare at corresponding instants,
                # using the centre of each output frame's exposure.
                times = (np.arange(len(a)) + 0.5) / len(a)
                extra = extra[(times * len(extra)).astype(int)]
            checks["pixels"] = image_check(kind, clip, f, a, b, extra, m)
        if sound:
            checks["audio"] = audio_check(kind, clip, mapping, f, base, edited, m)
    return {
        "passed": bool(all(checks.values())),
        "failed": [k for k, v in checks.items() if not v],
        "metrics": {k: round(float(v), 4) for k, v in m.items()},
    }


def score(root: Path, media: dict[str, Any]) -> list[dict[str, Any]]:
    cv2.setNumThreads(1)
    rows = [json.loads(s) for s in (root / "runs.jsonl").read_text().splitlines()]
    verdicts = []
    last = ""
    for row in rows:
        if row["group"] == "control":
            continue
        name = row["clip"]

        def baseline(n: str) -> Path:
            return root / f"{n}-control" / "output.mp4"

        summary = {k: row[k] for k in ("name", "group", "check", "clip", "actions", "insert")}
        try:
            if "error" in row:
                raise ValueError(row["error"])
            if name != last:
                a = frames(baseline(name))
                last = name
            donor = baseline(row["insert"]) if row["insert"] else None
            sound = media[name]["audio"] != "silent"
            control = verify(row, baseline(name), baseline(name), donor, sound, a)
            summary["unchanged_passed"] = control["passed"]
            summary.update(verify(row, baseline(name), root / row["output"], donor, sound, a))
        except Exception as error:
            summary.update(passed=False, failed=["execution"], error=str(error)[:250])
        verdicts.append(summary)
        if not summary["passed"] or summary.get("unchanged_passed"):
            print(
                summary["name"],
                summary["failed"],
                summary.get("error", summary.get("metrics")),
                "false pass" if summary.get("unchanged_passed") else "",
                flush=True,
            )
    return verdicts


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("sources", type=Path)
    parser.add_argument("out", type=Path)
    options = parser.parse_args()
    data = score(options.out, json.loads((options.sources / "sources.json").read_text()))
    (options.out / "scores.json").write_text(json.dumps(data, indent=2, ensure_ascii=False))
    print(Counter((x["group"], x["passed"]) for x in data))
