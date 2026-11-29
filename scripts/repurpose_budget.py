"""Compile draft source ranges to a runtime budget using actual source context only."""

from __future__ import annotations

import copy
import math


def fit_source_budget(draft: dict, source_duration: float, target: float) -> tuple[dict, list]:
    result = copy.deepcopy(draft)
    clips = result.get("clips", [])
    if not clips or not math.isfinite(target) or target <= 0:
        raise ValueError("No feasible positive runtime budget")
    for clip in clips:
        start, end = clip["start"], clip["end"]
        if not (
            math.isfinite(start) and math.isfinite(end) and 0 <= start < end <= source_duration
        ):
            raise ValueError("Draft outside actual source bounds")
    remaining = target - sum(c["end"] - c["start"] for c in clips)
    if remaining < 0:
        # Preserve the opening and closing when middle shots provide enough room.
        middle = sorted(
            range(1, len(clips) - 1),
            key=lambda i: clips[i]["end"] - clips[i]["start"],
            reverse=True,
        )
        edges = sorted(
            set([0, len(clips) - 1]),
            key=lambda i: clips[i]["end"] - clips[i]["start"],
            reverse=True,
        )
        for index in middle + edges:
            clip = clips[index]
            duration = clip["end"] - clip["start"]
            remove = min(-remaining, max(0, duration - min(1.0, duration)))
            clip["end"] -= remove
            remaining += remove
            if remaining >= -1e-6:
                break
    else:
        for index in reversed(range(len(clips))):
            clip = clips[index]
            others = [c for i, c in enumerate(clips) if i != index]
            following = min(
                [source_duration] + [c["start"] for c in others if c["start"] >= clip["end"]]
            )
            add = min(remaining, max(0, following - clip["end"]))
            clip["end"] += add
            remaining -= add
            preceding = max([0] + [c["end"] for c in others if c["end"] <= clip["start"]])
            add = min(remaining, max(0, clip["start"] - preceding))
            clip["start"] -= add
            remaining -= add
            if remaining <= 1e-6:
                break
    if abs(remaining) > 1e-6:
        raise ValueError("No feasible source-only runtime budget; model must choose other ranges")
    changes = [
        {
            "index": i,
            "before": {k: before[k] for k in ("start", "end")},
            "after": {k: after[k] for k in ("start", "end")},
        }
        for i, (before, after) in enumerate(zip(draft["clips"], clips, strict=True))
        if before != after
    ]
    return result, changes
