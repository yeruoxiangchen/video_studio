"""Probe the actual Code Agent judge with known faults on licensed Yellowstone clips."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
from camcat.config import get_settings
from camcat.services.object_store import ObjectStore
from camcat.services.visual_edit_review import VisualEditReviewer
from videostudio.program_audition import duel
from videostudio.reel_motion import RATE, motion, show

# Source files, attribution and license pages in documentary_reels.json. All four
# have been inspected during development. Use new footage for a held-out estimate.
CASES = {
    "water": (
        [20.2, 42, 109.6],
        "Start with a waterfall, cut to swimming ducks, finish on a person fishing.",
    ),
    "bison": (
        [12.4, 100.3, 173.5],
        "Show a grazing herd on green grass, a bison in snow, then "
        "a young calf among green shrubs.",
    ),
    "geysers": (
        [243.4, 249.2, 327.1],
        "Show a bubbling pool, a geyser eruption, then tourists watching.",
    ),
    "range": (
        [20, 219, 301],
        "Open on a bear walking, then show a small bird on a bush and finally the yellow bus.",
    ),
}


# Keep the original difficult case. Its first three seconds span a scene change.
# The follow-up differs only in the in-point found by continuous_window.
CASES["range_safe"] = ([22.4, 219, 301], CASES["range"][1])


def outcome(target: str, votes: dict[str, str]) -> str:
    if target == "identical":
        return "wrong" if votes else "correct"
    if target not in votes:
        return "abstain"
    return "correct" if votes[target] == "clean" else "wrong"


def run(name: str, source: Path, work: Path, reviewer: VisualEditReviewer) -> None:
    work.mkdir(parents=True)
    starts, brief = CASES[name]
    brief += (
        " Each shot should move smoothly in real time. Keep the subjects clearly visible in frame."
    )
    clips = [motion(source, [(start, start + 3)]) for start in starts]
    good = [frame for clip in clips for frame in clip]
    h, w = good[0].shape[:2]
    controls = {
        "rhythm": [frame for clip in clips for frame in [clip[0]] * len(clip)],
        "composition": [cv2.resize(frame[: h // 3, : w // 3], (w, h)) for frame in good],
        "narrative": [frame for clip in reversed(clips) for frame in clip],
        "identical": good,
    }
    reference = work / "reference.mp4"
    show(reference, good)
    results = {}
    cache = {}
    for target, frames in controls.items():
        assert len(good) == len(frames) == RATE * 9
        changed = work / f"{target}.mp4"
        show(changed, frames)
        match = duel(
            reviewer,
            brief,
            work / "pair.mp4",
            (reference, changed),
            (9.0, 9.0),
            [],
            ("clean", "fault"),
            cache,
        )
        result = outcome(target, match.decisions())
        results[target] = dict(
            result=result,
            model_only=outcome(target, match.votes()),
            votes=match.votes(),
            record=match.model_dump(),
            observations=[
                o.model_dump() for (p, _), o in cache.items() if p in (reference, changed)
            ],
        )
        (work / "judgments.json").write_text(json.dumps(results, indent=2, ensure_ascii=False))
        print(name, target, result, match.votes(), match.motion_guard, flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("sources", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--case", action="append", choices=list(CASES))
    args = parser.parse_args()
    settings = get_settings()
    reviewer = VisualEditReviewer(settings, object_store=ObjectStore(settings))
    for name in args.case or CASES:
        run(name, args.sources / (name.removesuffix("_safe") + ".mp4"), args.out / name, reviewer)


if __name__ == "__main__":
    main()
