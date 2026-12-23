"""Compare full exports from the same previews, retaining both improvements and regressions."""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path
from typing import Any

from videostudio.composition import Composition
from videostudio.reel_judge import differences

from scripts.benchmark_reel_sequences import audit, ballot_id, cases_for, describe, write_report


def changes(before: dict[str, Any], after: dict[str, Any]) -> dict[str, Any]:
    if any(before[k] != after[k] for k in ("id", "ballot_id", "steps")):
        raise ValueError("片名编号、候选视频或标注不一致，无法比较。")
    saved, lost = [], []
    seconds = 0.0
    for step, a, b in zip(
        before["steps"],
        before["step_coverage"]["final"],
        after["step_coverage"]["final"],
        strict=True,
    ):
        seconds += b["aligned"] - a["aligned"]
        if a["aligned"] < 0.5 <= b["aligned"]:
            saved.append(step["label"])
        if b["aligned"] < 0.5 <= a["aligned"]:
            lost.append(step["label"])
    return dict(saved=saved, lost=lost, seconds=round(seconds, 3))


def compare_exports(
    case: dict[str, Any], earlier: Path, newer: Path, output: Path
) -> tuple[dict[str, Any], dict[str, Any] | None]:
    key = case["id"]
    folders = [base / key for base in (earlier, newer)]
    old, new = [describe(case, folder) for folder in folders]
    before, after = [
        Composition.model_validate_json((folder / "delivery/project/timeline.json").read_bytes())
        for folder in folders
    ]
    delta = changes(old, new)
    audit(before, after)
    if (before.width, before.height) != (after.width, after.height):
        raise ValueError("成片尺寸不一致。")
    row = dict(
        id=key,
        before=old["alignment"]["final"],
        after=new["alignment"]["final"],
        total=len(new["steps"]),
        changed=before != after,
        **delta,
    )
    if before == after:
        return row, None
    folder = output / key
    folder.mkdir()
    for variant, source in zip(("before", "final"), folders, strict=True):
        shutil.copyfile(source / "delivery/final.mp4", folder / f"{variant}.mp4")
    film = dict(
        **case,
        paired=delta,
        ballot_id=ballot_id(folder, ["before", "final"]),
        source_seconds=new["source_seconds"],
        seconds=new["seconds"],
        edits=dict(before=old["final"], final=new["final"]),
        choice=dict(selected="final"),
        matches=[],
        jumps=differences(before, after),
        step_coverage=dict(
            before=old["step_coverage"]["final"], final=new["step_coverage"]["final"]
        ),
    )
    film["steps"] = new["steps"]
    return row, film


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("earlier", type=Path)
    parser.add_argument("newer", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument(
        "--suite", choices=("revoiced", "documentary", "field", "long"), default="long"
    )
    args = parser.parse_args()
    args.output.mkdir(parents=True)
    summary, comparisons = [], []
    for case in cases_for(args.suite):
        row, pair = compare_exports(case, args.earlier, args.newer, args.output)
        summary.append(row)
        if pair:
            comparisons.append(pair)
    (args.output / "changes.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2))
    if comparisons:
        write_report(args.output, comparisons)
    print(f"{len(comparisons)} of {len(summary)} timelines changed.")


if __name__ == "__main__":
    main()
