"""Evaluate unprompted frames against Long-RVOS validation masks, independent of the edit."""

import argparse
import asyncio
import json
import subprocess
import time
from pathlib import Path

import cv2
import numpy as np
from camcat.domain.frame_effect import Tracked
from videostudio.tracking import request_mask

# Each phrase describes object 1. We never pass later labels to either model.
DEVELOPMENT = {
    "b4a5ada352": "man in an orange shirt",
    "0102096b4c": "white rabbit",
    "046ee6aa1a": "white car",
    "5d2c735adb": "man in khaki clothes",
    "15377fe081": "small black dog",
    "39db436191": "white sheep",
}
EVALUATION = {
    "de36065b5f": "small tiger",
    "e070461751": "man in a yellow shirt",
    "0fd001ef6e": "man with glasses playing pool",
    "092ba1d6df": "quadcopter drone",
    "2cfdc294c5": "man in a hat on a boat",
    "0a323786a7": "guitar",
    "3c1a33d13b": "black cat",
}
FRESH = {
    "f28ffef32c": "woman in a green sweater",
    "8b0e20e373": "man in black clothes",
    "8086f00d3d": "woman in purple clothes",
    "e29fbdf03c": "woman in white clothes",
}
FPS = 5


def prepare(corpus: Path, seq: str, names: list[str], out: Path):
    path = corpus / "JPEGImages" / seq
    image = cv2.imread(str(path / (names[0] + ".jpg")))
    h, w = image.shape[:2]
    scale = min(1, 768 / max(h, w))
    w, h = [int(round(n * scale / 2)) * 2 for n in (w, h)]
    args = [
        "ffmpeg",
        "-nostdin",
        "-loglevel",
        "error",
        "-f",
        "image2pipe",
        "-framerate",
        str(FPS),
        "-c:v",
        "mjpeg",
        "-threads",
        "2",
        "-i",
        "-",
        "-an",
        "-filter_threads",
        "2",
        "-vf",
        f"scale={w}:{h}",
        "-pix_fmt",
        "yuv420p",
        "-c:v",
        "libx264",
        "-crf",
        "15",
        "-preset",
        "veryfast",
        "-threads",
        "2",
        str(out),
    ]
    with subprocess.Popen(args, stdin=subprocess.PIPE) as proc:
        for name in names:
            proc.stdin.write((path / f"{name}.jpg").read_bytes())
        proc.stdin.close()
        if proc.wait():
            raise RuntimeError("Failed to prepare " + seq)


def boundary(a, b):
    # Symmetric contour matching with a tolerance 0.8% of the image diagonal.
    r = max(1, round(np.hypot(*a.shape) * 0.008))
    disk = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))
    lines = [cv2.subtract(v, cv2.erode(v, np.ones((3, 3), np.uint8))) for v in (a, b)]
    p, q = [
        float((u & cv2.dilate(v, disk)).sum()) / max(1, int(u.sum()))
        for u, v in [lines, lines[::-1]]
    ]
    return 2 * p * q / max(1e-9, p + q)


def measures(a, b):
    p = int((a & b).sum())
    return dict(
        iou=p / max(1, int((a | b).sum())),
        boundary=boundary(a, b),
        recall=p / max(1, int(a.sum())),
        precision=p / max(1, int(b.sum())),
    )


def score(ann: Path, names: list[str], path: Path | None):
    cap = cv2.VideoCapture(str(path)) if path else None
    metrics = []
    try:
        for k, name in enumerate(names):
            if cap:
                ok, bgr = cap.read()
                if not ok:
                    raise ValueError("Missing mask")
            label = ann / f"{name}.png"
            if not k or not label.exists():
                continue
            a = (cv2.imread(str(label), 0) > 127).astype(np.uint8)
            if not a.any():
                continue
            b = (
                np.zeros_like(a)
                if not cap
                else (
                    cv2.resize(bgr[:, :, 0], a.shape[::-1], interpolation=cv2.INTER_LINEAR) > 127
                ).astype(np.uint8)
            )
            metrics.append(dict(frame=k + 1, label=name, **measures(a, b)))
    finally:
        if cap:
            cap.release()
    if not metrics:
        raise ValueError("No unprompted annotated frames")
    totals = {
        name: float(np.mean([row[name] for row in metrics]))
        for name in ("iou", "boundary", "precision", "recall")
    }
    totals.update(annotations=len(metrics), hits=sum(m["iou"] >= 0.5 for m in metrics))
    return totals, metrics


def seed(ann: Path, name: str):
    a = cv2.imread(str(ann / f"{name}.png"), 0)
    h, w = a.shape
    x, y, bw, bh = cv2.boundingRect((a > 127).astype(np.uint8))
    return dict(x=x / w, y=y / h, w=min(1 - x / w, bw / w), h=min(1 - y / h, bh / h))


async def run(flags):
    cv2.setNumThreads(1)
    root = flags.corpus
    source = json.loads((root / "meta_expressions.json").read_text())["videos"]
    original = {**DEVELOPMENT, **EVALUATION}
    table = {
        "dev": DEVELOPMENT,
        "eval": EVALUATION,
        "all": original,
        "fresh": FRESH,
        "extended": {**original, **FRESH},
    }[flags.split]
    flags.out.mkdir(parents=True, exist_ok=False)
    for seq, target in table.items():
        if flags.only and seq not in flags.only:
            continue
        ann = root / "Annotations" / seq / "1"
        first = sorted(ann.glob("*.png"))[0].stem
        names = source[seq]["frames"]
        names = names[names.index(first) :]
        box = seed(ann, first)
        clip = flags.out / (seq + ".mp4")
        prepare(root, seq, names, clip)
        for mode in flags.modes:
            code = seq + "-" + mode
            mask = flags.out / (code + ".mkv")
            selection = {"target": target} if mode == "text" else box
            op = Tracked(tool="track_matte", shot=1, **selection)
            row = dict(
                seq=seq,
                mode=mode,
                phrase=target,
                first=first,
                box=box,
                frames=len(names),
                split="fresh" if seq in FRESH else "dev" if seq in DEVELOPMENT else "eval",
            )
            print("start", code, len(names), flush=True)
            then = time.monotonic()
            try:
                row["tracking"] = await request_mask(clip, mask, op, len(names), FPS)
            except ValueError as error:
                # A failed model run gets zero for every scored annotation.
                row["error"] = str(error)[:180]
            row["seconds"] = round(time.monotonic() - then, 2)
            summary, measurements = score(ann, names, None if "error" in row else mask)
            row.update(summary)
            (flags.out / (code + ".json")).write_text(json.dumps(measurements, indent=2))
            with (flags.out / "scores.jsonl").open("a") as stream:
                print(json.dumps(row, ensure_ascii=False), file=stream)
            print(
                code,
                round(row["iou"], 3),
                round(row["boundary"], 3),
                row.get("error", ""),
                flush=True,
            )
            if row.get("error") and "不可用" in row["error"]:
                raise RuntimeError("Tracking service unavailable")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("corpus", type=Path)
    cli.add_argument("out", type=Path)
    cli.add_argument("--split", choices=["dev", "eval", "all", "fresh", "extended"], default="all")
    cli.add_argument("--modes", choices=["box", "text"], nargs="+", default=["box", "text"])
    cli.add_argument("--only", nargs="+")
    asyncio.run(run(cli.parse_args()))
