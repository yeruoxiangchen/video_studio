"""Replay a fixed candidate set, or audit a 2–3 shot order fault on real footage."""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path
from tempfile import TemporaryDirectory

from camcat.config import get_settings
from camcat.services.providers import QwenVisualAnalysisClient
from videostudio.composition import Composition
from videostudio.narrated import Evidence, Reel, length, resolve
from videostudio.reel import finish, render
from videostudio.reel_alignment import rater
from videostudio.reel_judge import Comparison, calibrate
from videostudio.reel_plan import Story, boundaries, compile_story, source_windows
from videostudio.reel_review import Advice, apply_advice
from videostudio.reel_scan import make_proxy


def rotate(r: Reel, d: Evidence, story: Story, first: int, size: int) -> Story:
    numbers = range(first, first + size)
    if size not in (2, 3) or first < 1 or first + size - 1 > len(story.beats):
        raise ValueError("请选择相邻的两个或三个有效镜头。")
    assets = [story.beats[n - 1].asset for n in numbers]
    if (
        not all(assets)
        or len(set(assets)) != size
        or any(n in story.bridges or n in story.inserts for n in numbers)
    ):
        raise ValueError("需选取没有过场、插镜或重复素材的画面。")
    revised = story
    for n, a in zip(numbers, assets[1:] + assets[:1], strict=True):
        revised = apply_advice(
            revised, Advice(shot=n, issue="mismatch", replacement=a, reason=""), len(d.visuals)
        )
    planned = source_windows(r, d, revised)
    frames = revised.source_frames.copy()
    for n in numbers:
        if offset := planned.source_frames.get(n):
            frames[n] = offset
    return revised.model_copy(update={"source_frames": frames})


def measure_repair(
    r: Reel, d: Evidence, clean: Story, disturbed: Story, final: Story, first: int, size: int
) -> dict[str, object]:
    reference, edited = compile_story(r, d, clean), compile_story(r, d, final)
    ticks = boundaries(r, d, clean)
    if (
        reference.audio != edited.audio
        or boundaries(r, d, final) != ticks
        or [b.title for b in clean.beats] != [b.title for b in final.beats]
    ):
        raise ValueError("时间线、声音或标题被意外更改。")
    changed = [
        i
        for i, (a, b) in enumerate(zip(clean.beats, final.beats, strict=True), 1)
        if a != b
        or clean.inserts.get(i) != final.inserts.get(i)
        or clean.source_frames.get(i, 0) != final.source_frames.get(i, 0)
    ]
    numbers = list(range(first, first + size))
    return dict(
        shots=numbers,
        original=[clean.beats[i - 1].asset for i in numbers],
        disturbed=[disturbed.beats[i - 1].asset for i in numbers],
        final=[final.beats[i - 1].asset for i in numbers],
        restored=sum(i not in changed for i in numbers),
        outside=[i for i in changed if i not in numbers],
        exact=not changed,
        start=ticks[first - 1] / r.fps,
        end=ticks[first + size - 1] / r.fps,
    )


def replay(folder: Path, out: Path, first: int | None, size: int) -> None:
    """The input is a trusted, locally generated benchmark directory."""
    old = folder / "delivery/project"
    r = Reel.model_validate_json((old / "reel.json").read_bytes())
    if r.pictures != ["source.mp4"] or r.versions < 2:
        raise ValueError("需要单条原片的多方案基准工程。")
    d = Evidence.model_validate_json((old / "evidence.json").read_bytes())
    previous = json.loads((old / "review.json").read_bytes())
    if "catalog_size" in previous:
        d = d.model_copy(update={"visuals": d.visuals[: previous["catalog_size"]]})
    elif previous.get("source_recall"):
        raise ValueError("旧工程缺少首轮素材数量，无法隔离补搜结果。")
    base = Story.model_validate_json((old / "initial.json").read_bytes())
    source = folder / "inputs"
    settings = get_settings()
    out.mkdir(parents=True)
    (out / "inputs").symlink_to(source.resolve(), target_is_directory=True)

    def progress(stage: float) -> None:
        print(round(stage, 4), flush=True)

    with TemporaryDirectory(dir=out) as tmp:
        work = Path(tmp)
        v = work / "variants"
        if first is not None:
            # The reviewer sees neither a correct candidate nor the fault indices.
            v.mkdir()
            story = rotate(r, d, base, first, size)
        else:
            previous_votes = Comparison.model_validate_json((old / "comparison.json").read_bytes())
            if previous_votes.prior_selection is not None:
                raise ValueError("请使用未校准的原始投票，避免重复评审。")
            shutil.copytree(old / "variants", v)
            names = previous_votes.metrics.keys()
            if not set(names) <= {"original", "flow", "accent"}:
                raise ValueError("未识别的方案名。")
            stories = {
                k: Story.model_validate_json((v / f"{k}-story.json").read_bytes()) for k in names
            }
            films = {k: v / f"{k}.mp4" for k in names}
            scores = {k: compile_story(r, d, s) for k, s in stories.items()}
            for k, score in scores.items():
                if score != Composition.model_validate_json(
                    (v / f"{k}-timeline.json").read_bytes()
                ):
                    raise ValueError("候选时间线已发生变化。")
            report = calibrate(
                QwenVisualAnalysisClient(settings),
                r,
                d,
                scores,
                films,
                json.loads((v / "attacks.json").read_bytes()),
                work,
                progress,
                previous_votes,
                stories,
                scorer=rater(settings),
            )
            (work / "comparison.json").write_text(report.model_dump_json(indent=2))
            story = stories[report.selection.selected]
        path = resolve(source, "source.mp4")
        if length(path, "video") >= 12:
            make_proxy(path, work / "scan.mp4")
        score = compile_story(r, d, story)
        master = render(work, source, "first", score, progress, 0.66)
        if first is not None:
            shutil.copyfile(master.movie, out / "corrupt.mp4")
        chosen = finish(r, source, work, settings, d, story, master, progress)
        if first is not None:
            final = Story.model_validate_json((chosen.project / "story.json").read_bytes())
            observed = Evidence.model_validate_json((chosen.project / "evidence.json").read_bytes())
            record = measure_repair(r, observed, base, story, final, first, size)
            (out / "repair.json").write_text(json.dumps(record, indent=2))
        for name in ("draft.json", "credits.json"):
            if (old / name).is_file():
                shutil.copyfile(old / name, chosen.project / name)
        chosen.movie.parent.rename(out / "delivery")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument(
        "--rotate", type=int, help="First 1-based shot to rotate instead of calibrating."
    )
    parser.add_argument("--size", type=int, choices=(2, 3), default=2)
    args = parser.parse_args()
    replay(args.folder, args.out, args.rotate, args.size)
