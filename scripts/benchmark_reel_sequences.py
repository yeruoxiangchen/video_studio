"""Replay real narrated films and produce an offline, time-synchronized comparison."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import wave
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


def alignment_report(
    steps: list[dict[str, Any]],
    visuals: list[dict[str, Any]],
    coverage: dict[str, list[dict[str, Any]]],
    selected: str,
) -> dict[str, Any]:
    """Separate missed source windows from downstream selection or timing errors."""
    counts = {k: sum(x["aligned"] >= 0.5 for x in rows) for k, rows in coverage.items()}
    outcomes = []
    for step, stats in zip(steps, coverage["final"], strict=True):
        left, right = step["source"]
        seen = any(
            x["offset"] < right and x["offset"] + (x["seconds"] or 0) > left for x in visuals
        )
        if stats["aligned"] >= 0.5:
            outcomes.append("aligned")
        elif stats["shown"] > 0:
            outcomes.append("mistimed")
        else:
            outcomes.append("unused" if seen else "outside")
    return dict(
        outcomes=outcomes,
        offered=len(steps) - outcomes.count("outside"),
        selected=counts[selected],
        best=max(v for k, v in counts.items() if k != "final"),
        final=counts["final"],
    )


def ballot_id(folder: Path, names: list[str]) -> str:
    """Bind a ballot to preview content, irrespective of presentation order."""
    batch = hashlib.sha256()
    for name in sorted(names):
        with (folder / f"{name}.mp4").open("rb") as stream:
            batch.update(name.encode())
            batch.update(hashlib.file_digest(stream, "sha256").digest())
    return batch.hexdigest()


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


def join_read(folder: Path, count: int, target: Path) -> list[tuple[float, float]]:
    """A WAV per spoken step. The speech clock comes only from sample counts."""
    spans = []
    with wave.open(str(target), "wb") as out:
        for index in range(1, count + 1):
            with wave.open(str(folder / f"{index}.wav"), "rb") as src:
                params = (src.getnchannels(), src.getsampwidth(), src.getframerate())
                if index == 1:
                    channels, width, rate = params
                    out.setparams((*params, 0, "NONE", "NONE"))
                elif params != (channels, width, rate):
                    raise ValueError("每句旁白的采样格式必须相同。")
                else:
                    out.writeframesraw(bytes((rate // 2) * channels * width))
                start = out.tell()
                out.writeframesraw(src.readframes(src.getnframes()))
                spans.append((start / rate, out.tell() / rate))
    return spans


def prepare(case: dict[str, Any], sources: Path, folder: Path) -> None:
    folder.mkdir(parents=True)
    source = folder / "source.mp4"
    src = sources / (case["id"] + ".mp4")
    try:
        os.link(src, source)
    except OSError:
        shutil.copyfile(src, source)
    if "audio_range_s" not in case:
        spans = join_read(sources / case["id"], len(case["steps"]), folder / "read.wav")
        (folder / "voice.json").write_text(json.dumps(spans))
    else:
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
    credits = {
        key: case[key]
        for key in ("source", "credit", "license", "audio_range_s", "media", "notice")
        if key in case
    }
    if "narrator" in case:
        credits["changes"] = "New edit with replacement narration and titles."
    (folder / "credits.json").write_text(json.dumps(credits, ensure_ascii=False, indent=2))


def describe(case: dict[str, Any], root: Path) -> dict[str, Any]:
    project = root / "delivery" / "project"
    report = Comparison.model_validate_json((project / "comparison.json").read_bytes())
    master = Composition.model_validate_json((project / "timeline.json").read_bytes())
    if rank(report.metrics, report.matches, report.profile) != report.selection:
        raise ValueError("保存的选择与双向比较记录不一致。")
    variants = project / "variants"
    steps = case.get("steps", [])
    if "audio_range_s" not in case:
        spans = json.loads((root / "inputs" / "voice.json").read_bytes())
        steps = [dict(s, voice=t) for s, t in zip(steps, spans, strict=True)]
        case = dict(case, steps=steps)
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
    passages = review.get("passages", [])
    searches = review.get("recovery", {}).get("searches", [])
    attempts = review["trials"] + [
        dict(row, shot=f"{row['shots'][0]}–{row['shots'][-1]}") for row in passages
    ]
    return dict(
        **case,
        source_seconds=length(root / "inputs" / "source.mp4", "video"),
        windows=len(evidence["visuals"]),
        seconds=master.frames / master.fps,
        final=audit(master, master),
        edits=rows,
        ballot_id=ballot_id(variants, list(rows)),
        alignment=alignment_report(steps, evidence["visuals"], coverage, report.selection.selected),
        arc=[
            dict(**a.model_dump(), start=review["boundaries"][a.shot - 1] / master.fps)
            for a in report.arc
        ],
        step_coverage=coverage,
        choice=report.selection.model_dump(),
        prior_choice=report.prior_selection.selected if report.prior_selection else None,
        profile=report.profile.model_dump() if report.profile else None,
        source_searches=len(searches),
        confirmed_clips=sum(bool(q["confirmed"]) for q in searches),
        passages=passages,
        cut_checks=sum(m.cut_check is not None for m in report.matches),
        matches=[
            dict(
                a=m.a,
                b=m.b,
                votes=m.votes(),
                windows=m.windows,
                rewatch=m.rewatch.model_dump() if m.rewatch else None,
                cut_check=m.cut_check.model_dump() if m.cut_check else None,
            )
            for m in report.matches
        ],
        bridges=len(story.get("bridges", {})),
        repairs=sum(a["accepted"] for a in attempts),
        trials=len(attempts),
        repair_windows=repair_windows(attempts, master.fps),
    )


def cases_for(suite: str) -> list[dict[str, Any]]:
    if suite == "long":
        return [*cases_for("revoiced"), *cases_for("field")]
    if suite not in {"revoiced", "documentary", "field"}:
        raise ValueError("未知的实拍测试集。")
    data: list[dict[str, Any]] = json.loads(
        Path(__file__).with_name(f"{suite}_reels.json").read_bytes()
    )
    return data


def write_report(root: Path, results: list[dict[str, Any]]) -> None:
    payload = json.dumps(results, ensure_ascii=False, indent=2)
    (root / "results.json").write_text(payload)
    template = Path(__file__).with_name("sequence_report.html").read_text()
    (root / "index.html").write_text(template.replace("__DATA__", payload.replace("<", "\\u003c")))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument(
        "--sources", type=Path, help="Prepare the selected cases from local MP4 files."
    )
    parser.add_argument("--render", action="store_true", help="Run the configured real providers.")
    parser.add_argument("--report", action="store_true", help="Read existing deliveries only.")
    parser.add_argument("--case", action="append")
    parser.add_argument(
        "--suite", choices=("documentary", "revoiced", "field", "long"), default="documentary"
    )
    args = parser.parse_args()
    cases = cases_for(args.suite)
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
        write_report(args.root, results)


if __name__ == "__main__":
    main()
