"""Long-RVOS inspired presence/volume IoU on full supplied sequences, excluding the prompt."""

import argparse
import json
from pathlib import Path
from typing import Any

import cv2
import numpy as np


def summarize_presence(
    metrics: list[dict[str, Any]], predictions: set[int], count: int
) -> dict[str, Any]:
    actual = {a["frame"] for a in metrics}
    predicted = predictions - {1}
    intersection = actual & predicted
    union = actual | predicted
    gaps = [r for r in metrics if r["frame"] > 2 and r["frame"] - 1 not in actual]
    # All Long-RVOS clips here are reconstructed at 5 fps. A new gap
    # terminates this window even if another appearance is one frame away.
    hits = {r["frame"] for r in metrics if r["iou"] >= 0.5}
    streaks = []
    for gap in gaps:
        best = current = 0
        for step in range(gap["frame"], gap["frame"] + 5):
            if step not in actual:
                break
            current = current + 1 if step in hits else 0
            best = max(best, current)
        streaks.append(best)
    return dict(
        visible=len(actual),
        absent=count - 1 - len(actual),
        missed=len(actual - predicted),
        spurious=len(predicted - actual),
        temporal_iou=len(intersection) / len(union),
        video_iou=sum(r["iou"] for r in metrics if r["frame"] in intersection) / len(union),
        reappearances=len(gaps),
        recovered=sum(r["iou"] >= 0.5 for r in gaps),
        within_second=sum(n >= 1 for n in streaks),
        sustained=sum(n >= 3 for n in streaks),
        initial_iou=metrics[0]["iou"],
    )


def score(folder: Path, row: dict[str, Any]) -> dict[str, Any]:
    name = row["seq"] + "-" + row["mode"]
    metrics = json.loads((folder / (name + ".json")).read_text())
    if row["annotations"] != len(metrics):
        raise ValueError("Per-frame metrics incomplete")
    present = set()
    if not row.get("error"):
        cap = cv2.VideoCapture(str(folder / (name + ".mkv")))
        try:
            for i in range(1, row["frames"] + 1):
                ok, mask = cap.read()
                if not ok:
                    raise ValueError("Mask sequence incomplete")
                if mask[:, :, 0].max() >= 128:
                    present.add(i)
        finally:
            cap.release()
    return {**row, **summarize_presence(metrics, present, row["frames"])}


def aggregate(rows: list[dict[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for split in ("dev", "eval", "fresh", "all"):
        for mode in ("text", "box"):
            items = [
                r for r in rows if r["mode"] == mode and (split == "all" or r["split"] == split)
            ]
            if not items:
                continue
            summary = dict(
                count=len(items),
                frames=sum(a["frames"] for a in items),
                selection_hits=sum(a["initial_iou"] >= 0.5 for a in items),
            )
            for label in (
                "visible",
                "absent",
                "missed",
                "spurious",
                "reappearances",
                "recovered",
                "within_second",
                "sustained",
                "hits",
            ):
                summary[label] = sum(r[label] for r in items)
            for metric in ("iou", "boundary", "precision", "recall", "video_iou", "temporal_iou"):
                summary[metric] = float(np.mean([r[metric] for r in items]))
            result[f"{split}_{mode}"] = summary
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    args = parser.parse_args()
    cv2.setNumThreads(1)
    folder = args.directory
    rows = [
        score(folder, json.loads(line))
        for line in (folder / "scores.jsonl").read_text().splitlines()
    ]
    summary = aggregate(rows)
    (folder / "tracking.json").write_text(
        json.dumps(dict(summary=summary, rows=rows), ensure_ascii=False, indent=2)
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
