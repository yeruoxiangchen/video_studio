"""Compare visible headlines against one locked timeline, independent of the renderer."""

from __future__ import annotations

import argparse
import json
import re
import subprocess
import unicodedata
from pathlib import Path
from typing import Any

import cv2
import numpy as np


def tokens(text: str) -> list[str]:
    value = unicodedata.normalize("NFKC", text).casefold().replace("’", "'")
    return re.findall(r"[$¥€£%]|\d+(?:[.,]\d+)*|[^\W_]+(?:'[^\W_]+)*", value)


def title_read(expected: str, visible: str) -> bool:
    target, actual = tokens(expected), tokens(visible)
    return bool(target) and any(
        actual[i : i + len(target)] == target for i in range(len(actual) - len(target) + 1)
    )


def ink_planes(frame: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Apply identical full-frame masks for light and dark lettering."""
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    return np.where(gray > 200, 0, 255).astype(np.uint8), np.where(gray < 64, 0, 255).astype(
        np.uint8
    )


def read(frame: np.ndarray, language: str) -> str:
    return (
        subprocess.run(
            ["tesseract", "stdin", "stdout", "-l", language, "--psm", "11"],
            input=cv2.imencode(".png", frame)[1].tobytes(),
            stdout=subprocess.PIPE,
            check=True,
            timeout=45,
        )
        .stdout.decode("utf-8")
        .strip()
    )


def score(path: Path, timeline: dict[str, Any], language: str) -> dict[str, Any]:
    rows = []
    video = cv2.VideoCapture(str(path))
    try:
        if not video.isOpened() or any(
            abs(video.get(prop) - timeline[key]) > 0.01
            for prop, key in [
                (cv2.CAP_PROP_FPS, "fps"),
                (cv2.CAP_PROP_FRAME_COUNT, "frames"),
                (cv2.CAP_PROP_FRAME_WIDTH, "width"),
                (cv2.CAP_PROP_FRAME_HEIGHT, "height"),
            ]
        ):
            raise ValueError(f"{path.name} 需要与参考时间线使用相同帧率、帧数和分辨率。")
        for layer in timeline["layers"]:
            if layer["kind"] != "text" or not layer["id"].endswith("_title"):
                continue
            middle = (layer["start"] + layer["end"] - 1) // 2
            video.set(cv2.CAP_PROP_POS_FRAMES, middle)
            ok, frame = video.read()
            if not ok:
                raise ValueError(f"无法读取第 {middle} 帧。")
            expected = layer["text"]
            visible = read(frame, language)
            raw = title_read(expected, visible)
            mode = "original"
            if not raw:
                scale = min(1, 960 / max(frame.shape))
                smaller = cv2.resize(frame, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
                for name, mask in zip(("light", "dark"), ink_planes(smaller), strict=True):
                    extra = read(mask, language)
                    if title_read(expected, extra):
                        mode, visible = name, extra
                        break
            rows.append(
                dict(
                    id=layer["id"],
                    frame=middle,
                    expected=expected,
                    visible=visible,
                    mode=mode,
                    raw=raw,
                    match=title_read(expected, visible),
                )
            )
    finally:
        video.release()
    if not rows:
        raise ValueError("参考时间线没有旁白成片标题。")
    return dict(
        matched=sum(row["match"] for row in rows),
        raw_matches=sum(row["raw"] for row in rows),
        total=len(rows),
        rows=rows,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("timeline", type=Path)
    parser.add_argument("video", type=Path)
    parser.add_argument("--lang", default="eng")
    args = parser.parse_args()
    report = score(args.video, json.loads(args.timeline.read_bytes()), args.lang)
    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
