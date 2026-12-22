"""Independent pixel checks on the Intel renders, without reading predicted masks."""

import argparse
import json
from pathlib import Path

import cv2
import numpy as np

# (zero-based frame, x, y) on the 384 x 216 contact sheet of the 12 fps inputs.
# Manually selected on the source before measuring the exported pixels.
SPOTS = {
    "shop": [
        (151, 331, 123),
        (174, 309, 85),
        (201, 292, 75),
        (251, 297, 72),
        (297, 232, 60),
        (350, 196, 58),
        (415, 226, 55),
        (470, 222, 55),
        (528, 207, 51),
        (612, 254, 44),
        (706, 242, 42),
        (768, 246, 33),
    ],
    "work": [
        (51, 148, 120),
        (75, 194, 68),
        (160, 180, 154),
        (225, 98, 83),
        (317, 122, 72),
        (418, 160, 188),
        (464, 90, 108),
        (495, 236, 87),
        (516, 341, 88),
        (619, 107, 78),
        (720, 118, 119),
        (831, 135, 94),
    ],
}
POINTS = {k: {i: (2 * x, 2 * y) for i, x, y in rows} for k, rows in SPOTS.items()}


def selected(key, frame):
    return frame in POINTS[key] if key in POINTS else frame % 12 == 5


def chroma(image):
    return float(np.ptp(image, axis=2).mean())


def audit_frame(key, frame, before, after):
    if not selected(key, frame):
        return None
    if key in POINTS:
        x, y = POINTS[key][frame]
        if key == "work":
            roi = np.s_[y - 8 : y + 8, x - 8 : x + 8]
            return dict(
                vest_chroma_ratio=chroma(after[roi]) / max(chroma(before[roi]), 1),
                background_chroma=chroma(after[20:112, 450:610]),
            )
        change = cv2.absdiff(before, after)
        return dict(
            head_mae=float(change[y - 15 : y + 15, x - 15 : x + 15].mean()),
            shelf_mae=float(change[12:110, 0:140].mean()),
        )
    gray = cv2.cvtColor(after, cv2.COLOR_BGR2GRAY)
    if key == "drive":
        return dict(luma=float(gray.mean() / 255))
    if key == "table":
        return dict(mask_fraction=float((gray > 127).mean()))
    if key != "portrait":
        raise ValueError("Unrecognized film")
    # A fixed central face patch and a distant blank wall. This independent
    # derivative measurement has different units from the feedback controller.
    patch = gray[142:213, 337:402].astype(np.float32)
    wall = np.s_[48:352, 612:741]
    return dict(
        face_gradient=float(np.abs(np.diff(patch, axis=0)).mean()),
        wall_mae=float(cv2.absdiff(before[wall], after[wall]).mean()),
    )


def audit(key, folder, frames):
    inputs = {"original": folder / "input.mp4", "final": folder / "delivery/output.mp4"}
    if (folder / "trial-0.mp4").exists():
        inputs["initial"] = folder / "trial-0.mp4"
    readers = {k: cv2.VideoCapture(str(p)) for k, p in inputs.items()}
    samples = []
    try:
        for r in readers.values():
            if not r.isOpened() or abs(r.get(cv2.CAP_PROP_FPS) - 12) > 0.001:
                raise ValueError(f"{key} requires the benchmark 12 fps input and output")
        for i in range(frames):
            if not all(r.grab() for r in readers.values()):
                raise ValueError(f"{key} ended before frame {i + 1}")
            if not selected(key, i):
                continue
            pics = {k: r.retrieve()[1] for k, r in readers.items()}
            if any(pic is None or pic.shape != (432, 768, 3) for pic in pics.values()):
                raise ValueError("Expected 768 x 432 decoded frames")
            samples.append(
                {
                    k: audit_frame(key, i, pics["original"], im)
                    for k, im in pics.items()
                    if k != "original" or key in {"portrait", "drive"}
                }
            )
        if any(r.grab() for r in readers.values()):
            raise ValueError(f"{key} has extra frames")
    finally:
        for r in readers.values():
            r.release()
    if not samples or (key in POINTS and len(samples) != len(POINTS[key])):
        raise ValueError("Missing annotated sample")
    statistic = np.median if key in POINTS else np.mean
    return dict(
        frames=frames,
        samples=len(samples),
        statistic=statistic.__name__,
        values={
            version: {
                metric: round(float(statistic([s[version][metric] for s in samples])), 5)
                for metric in sample
            }
            for version, sample in samples[0].items()
        },
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    folder = parser.parse_args().run
    cv2.setNumThreads(1)
    result = {}
    for row in (folder / "scores.jsonl").read_text().splitlines():
        receipt = json.loads(row)
        key = receipt["case"]
        result[key] = audit(key, folder / key, receipt["frames"])
    output = json.dumps(result, indent=2)
    (folder / "pixel-audit.json").write_text(output)
    print(output)
