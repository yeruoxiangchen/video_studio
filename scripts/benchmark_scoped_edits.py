"""Measure both modified and protected pixels. Reject non-discriminating inputs."""

import argparse
import json
from pathlib import Path
from typing import Any

import cv2
import httpx
import numpy as np

from scripts.benchmark_frame_agent import edit, upload
from scripts.score_frame_fx import frames

CASES = {
    "gray": "只将第8帧至第33帧变为黑白，按第1帧开始计数。其他帧保持原样。",
    "bands": "自定义逐帧特效。左侧三分之一宽度反色，右侧25%宽度上下翻转。其余保持原样。",
    "channels": "自定义逐帧特效。只对正中间一半宽度交换红色通道和蓝色通道，"
    "绿色通道保持原样，左右各四分之一宽度完全不变，全程生效。",
}


def reference(key: str, before: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    expected = before.copy()
    region = np.zeros(before.shape[:3], bool)
    width = before.shape[2]
    if key == "gray":
        for i in range(7, 33):
            expected[i] = cv2.cvtColor(before[i], cv2.COLOR_BGR2GRAY)[..., None]
        region[7:33] = True
    elif key == "bands":
        a, b = width // 3, 3 * width // 4
        expected[:, :, :a] = 255 - before[:, :, :a]
        expected[:, :, b:] = before[:, ::-1, b:]
        region[:, :, :a] = True
        region[:, :, b:] = True
    elif key == "channels":
        a, b = width // 4, 3 * width // 4
        expected[:, :, a:b] = before[:, :, a:b, ::-1]
        region[:, :, a:b] = True
    else:
        raise ValueError(key)
    return expected, region


def assess(key: str, before: np.ndarray, after: np.ndarray) -> dict[str, Any]:
    if len(before) != 90:
        raise ValueError("请使用 90 帧、30 fps 的素材。")
    if after.shape != before.shape:
        return {"outcome": "fail", "reason": "frame count or canvas mismatch"}
    expected, region = reference(key, before)

    def peak(part: np.ndarray, mask: np.ndarray) -> float:
        errors = np.abs(part.astype(np.int16) - expected).mean(axis=-1)
        return max(float(e[m].mean()) for e, m in zip(errors, mask, strict=True) if m.any())

    control = peak(before, region)
    changed = peak(after, region)
    protected = peak(after, ~region)
    checks = {}
    if key == "channels":
        # A collapse of R and B to the same value can hide in a low global MAE.
        diff = before[..., 2].astype(np.int16) - before[..., 0]
        strong = region & (np.abs(diff) >= 32)
        if strong.any():
            produced = after[..., 2].astype(np.int16) - after[..., 0]
            checks["reversed_fraction"] = float(
                (np.sign(produced[strong]) == -np.sign(diff[strong])).mean()
            )
    if control <= 10 or (key == "channels" and not checks):
        outcome = "inconclusive"
    else:
        outcome = (
            "pass"
            if changed <= 10 and protected <= 7 and checks.get("reversed_fraction", 1) >= 0.90
            else "fail"
        )
    return dict(
        outcome=outcome,
        untouched_control=round(control, 3),
        edited_peak=round(changed, 3),
        protected_peak=round(protected, 3),
        **checks,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--api", required=True)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    before = frames(args.source, 480)
    cap = cv2.VideoCapture(str(args.source))
    try:
        if abs(cap.get(cv2.CAP_PROP_FPS) - 30) > 0.02 or len(before) != 90:
            parser.error("请使用 90 帧、30 fps 的素材。")
    finally:
        cap.release()
    args.out.mkdir(parents=True)
    with httpx.Client(base_url=args.api, timeout=480, trust_env=False) as client:
        job = upload(client, [args.source])
        for key, brief in CASES.items():
            item: dict[str, Any] = dict(task=key, instruction=brief)
            control = assess(key, before, before)
            if control["outcome"] == "inconclusive":
                item.update(outcome="inconclusive", untouched_control=control["untouched_control"])
            else:
                path = args.out / key
                try:
                    receipt = edit(client, job, brief, path)
                    item["attempts"] = receipt["attempts"]
                    item.update(assess(key, before, frames(path / "output.mp4", 480)))
                except (ValueError, RuntimeError, httpx.HTTPError) as exc:
                    item.update(outcome="fail", error=type(exc).__name__)
            with (args.out / "scores.jsonl").open("a", encoding="utf-8") as out:
                print(json.dumps(item, ensure_ascii=False), file=out)
            print(key, item["outcome"], flush=True)


if __name__ == "__main__":
    main()
