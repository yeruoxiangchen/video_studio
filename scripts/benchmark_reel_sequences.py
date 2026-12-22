"""Replay real narrated films and produce an offline, time-synchronized comparison."""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
from pathlib import Path
from typing import Any

from videostudio.composition import Composition
from videostudio.narrated import Reel, length
from videostudio.reel_judge import Comparison, rank, reused_fraction


def step_coverage(film: Composition, steps: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Score labelled source footage against the voice clock, only after editing."""
    results = []
    for step in steps:
        a, b = step["source"]
        left, right = step["voice"]
        shown = aligned = 0.0
        for layer in film.layers:
            if not layer.source:
                continue
            start = layer.start / film.fps
            begin = start + max(0, a - layer.offset) / layer.playback_rate
            end = min(layer.end / film.fps, start + (b - layer.offset) / layer.playback_rate)
            shown += max(0, end - begin)
            aligned += max(0, min(end, right) - max(begin, left))
        results.append(dict(shown=round(shown, 3), aligned=round(aligned, 3)))
    return results


def audit(film: Composition, reference: Composition) -> dict[str, Any]:
    if (film.frames, film.fps, film.audio) != (reference.frames, reference.fps, reference.audio):
        raise ValueError("时长、帧率和混音必须一致。")
    holds = [(layer.end - layer.start) / film.fps for layer in film.layers if layer.source]
    return dict(
        shots=len(holds),
        longest_shot=round(max(holds, default=0), 2),
        subsecond_shots=sum(x < 1 for x in holds),
        reused_fraction=reused_fraction(film),
    )


def repair_windows(trials: list[dict[str, Any]], fps: int) -> list[dict[str, Any]]:
    return [
        dict(shot=row["shot"], start=row["start"] / fps, end=row["end"] / fps)
        for row in trials
        if row["accepted"]
    ]


def prepare(case: dict[str, Any], sources: Path, folder: Path) -> None:
    folder.mkdir(parents=True)
    source = folder / "source.mp4"
    src = sources / (case["id"] + ".mp4")
    try:
        os.link(src, source)
    except OSError:
        shutil.copyfile(src, source)
    left, right = case["audio_range_s"]
    seconds = right - left
    subprocess.run(
        [
            "ffmpeg",
            "-nostdin",
            "-v",
            "error",
            "-threads",
            "2",
            "-ss",
            str(left),
            "-i",
            str(source),
            "-vn",
            "-t",
            str(seconds),
            "-ar",
            "48000",
            "-ac",
            "2",
            "-af",
            f"afade=in:d=0.1,afade=out:st={seconds - 0.25:.3f}:d=0.25",
            str(folder / "read.wav"),
        ],
        check=True,
    )
    r = Reel(
        brief=case["brief"],
        pictures=[source.name],
        voice="read.wav",
        fps=25,
        width=case["width"],
        height=case["height"],
    )
    (folder / "reel.json").write_text(r.model_dump_json(indent=2))
    credits = {key: case[key] for key in ("source", "credit", "license", "audio_range_s")}
    (folder / "credits.json").write_text(json.dumps(credits, ensure_ascii=False, indent=2))


def describe(case: dict[str, Any], root: Path) -> dict[str, Any]:
    project = root / "delivery" / "project"
    report = Comparison.model_validate_json((project / "comparison.json").read_bytes())
    master = Composition.model_validate_json((project / "timeline.json").read_bytes())
    if rank(report.metrics, report.matches) != report.selection:
        raise ValueError("保存的选择与双向比较记录不一致。")
    variants = project / "variants"
    steps = case.get("steps", [])
    coverage = {"final": step_coverage(master, steps)}
    rows = {}
    for name, m in report.metrics.items():
        if name not in {"original", "flow", "accent"}:
            raise ValueError("未识别的方案名。")
        film = Composition.model_validate_json((variants / f"{name}-timeline.json").read_bytes())
        coverage[name] = step_coverage(film, steps)
        rows[name] = {**m.model_dump(), **audit(film, master)}
        if not (variants / f"{name}.mp4").is_file():
            raise FileNotFoundError(name)
    review = json.loads((project / "review.json").read_bytes())
    story = json.loads((project / "story.json").read_bytes())
    evidence = json.loads((project / "evidence.json").read_bytes())
    reel = json.loads((project / "reel.json").read_bytes())
    if (reel["brief"], reel["width"], reel["height"]) != (
        case["brief"],
        case["width"],
        case["height"],
    ):
        raise ValueError("工程与题目不匹配。")
    return dict(
        **case,
        source_seconds=length(root / "inputs" / "source.mp4", "video"),
        windows=len(evidence["visuals"]),
        seconds=master.frames / master.fps,
        final=audit(master, master),
        edits=rows,
        step_coverage=coverage,
        choice=report.selection.model_dump(),
        matches=[dict(a=m.a, b=m.b, votes=m.votes(), windows=m.windows) for m in report.matches],
        bridges=len(story.get("bridges", {})),
        repairs=sum(a["accepted"] for a in review["trials"]),
        trials=len(review["trials"]),
        repair_windows=repair_windows(review["trials"], master.fps),
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument(
        "--sources", type=Path, help="Prepare the selected cases from local MP4 files."
    )
    parser.add_argument("--render", action="store_true", help="Run the configured real providers.")
    parser.add_argument("--report", action="store_true", help="Read existing deliveries only.")
    parser.add_argument("--case", action="append")
    args = parser.parse_args()
    cases = json.loads(Path(__file__).with_name("documentary_reels.json").read_bytes())
    if args.case:
        cases = [c for c in cases if c["id"] in args.case]
        if {c["id"] for c in cases} != set(args.case):
            parser.error("Unknown case")
    results = []
    for case in cases:
        folder = args.root / case["id"]
        media = folder / "inputs"
        if args.sources:
            prepare(case, args.sources, media)
        if args.render:
            from camcat.config import get_settings
            from videostudio.reel import narrate

            reel = Reel.model_validate_json((media / "reel.json").read_bytes())
            narrate(
                reel,
                media,
                folder / "delivery",
                get_settings(),
                lambda p, name=case["id"]: print(name, round(p, 4), flush=True),
            )
            shutil.copyfile(media / "credits.json", folder / "delivery/project/credits.json")
        if args.report:
            results.append(describe(case, folder))
    if results:
        payload = json.dumps(results, ensure_ascii=False, indent=2)
        (args.root / "results.json").write_text(payload)
        template = Path(__file__).with_name("sequence_report.html").read_text()
        (args.root / "index.html").write_text(
            template.replace("__DATA__", payload.replace("<", "\\u003c"))
        )


if __name__ == "__main__":
    main()
