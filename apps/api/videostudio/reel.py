"""End-to-end narrated production. Publish only the selected, auditable cut."""

from __future__ import annotations

import json
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

from camcat.config import Settings
from camcat.services.providers import QwenChatClient, QwenVisualAnalysisClient

from videostudio.compose import Delivery, compose
from videostudio.composition import Composition
from videostudio.narrated import Evidence, Progress, Reel, inspect
from videostudio.reel_plan import (
    Story,
    boundaries,
    compile_story,
    conform,
    plan,
    reading_time,
    source_windows,
    title_srt,
)
from videostudio.reel_review import (
    apply_advice,
    background_goal,
    color_check,
    compare,
    prefer_revision,
    sample,
    screen,
)


def render(
    work: Path, root: Path, name: str, score: Composition, progress: Progress, stage: float
) -> Delivery:
    path = work / f"{name}.json"
    path.write_text(score.model_dump_json(indent=2))
    return compose(path, root, work / name, heartbeat=lambda: progress(stage))


def finish(
    r: Reel,
    root: Path,
    work: Path,
    settings: Settings,
    d: Evidence,
    story: Story,
    master: Delivery,
    progress: Progress,
) -> Delivery:
    client = QwenVisualAnalysisClient(settings)
    observations = screen(client, r, d, story, master.movie, work, progress)
    ticks = boundaries(r, d, story)
    records: list[dict[str, Any]] = []
    selected = story
    for finding in observations:
        revised = apply_advice(selected, finding, len(d.visuals))
        if revised == selected:
            continue
        index = finding.shot
        left, right = ticks[index - 1 : index + 1]
        replacement = d.visuals[revised.beats[index - 1].asset - 1]
        if not replacement.can_fill(right - left, r.fps):
            continue
        # Render only the affected scene for the ordered comparison. The full mix
        # and every other shot in the validated master stay untouched.
        possible = compile_story(r, d, revised)
        excerpt = Composition(
            width=r.width,
            height=r.height,
            fps=r.fps,
            frames=right - left,
            layers=[
                layer.model_copy(update={"start": 0, "end": right - left})
                for layer in possible.layers
                if layer.start == left and layer.end == right
            ],
            audio=[
                possible.audio[0].model_copy(
                    update={"offset": left * d.duration / ticks[-1], "end": right - left}
                )
            ],
        )
        preview = render(work, root, f"try-{index}", excerpt, progress, 0.79)
        middle = (right - left - 1) // 2
        before = sample(master.movie, [left + middle])[0]
        after = sample(preview.movie, [middle])[0]
        beat = story.beats[index - 1]
        votes = compare(client, before, after, beat.title, work)
        accepted = prefer_revision(votes[0].better, votes[1].better)
        measurement = None
        if goal := background_goal(beat.title):
            old = color_check(
                before, compile_story(r, d, story).layers, d.visuals[beat.asset - 1], left, goal
            )
            new = color_check(
                after, excerpt.layers, d.visuals[revised.beats[index - 1].asset - 1], 0, goal
            )
            measurement = dict(goal=goal, before=old, after=new)
            accepted = accepted and new >= 0.5 and new >= old - 0.05
        records.append(
            dict(
                shot=index,
                start=left,
                end=right,
                accepted=accepted,
                background=measurement,
                before=story.beats[index - 1].model_dump(),
                proposal=revised.beats[index - 1].model_dump(),
                votes=[v.model_dump() for v in votes],
            )
        )
        if accepted:
            selected = revised
        if len(records) == 2:
            break
    chosen = master
    if selected != story:
        final = compile_story(r, d, selected)
        if final.audio != compile_story(r, d, story).audio or boundaries(r, d, selected) != ticks:
            raise ValueError("审片修改越过镜头或声音边界。")
        chosen = render(work, root, "revision", final, progress, 0.88)
    evidence = dict(
        shot_count=len(story.beats),
        boundaries=ticks,
        observations=[a.model_dump() for a in observations],
        trials=records,
        revised=selected != story,
    )
    for name, document in [("evidence", d), ("story", selected), ("initial", story), ("reel", r)]:
        (chosen.project / f"{name}.json").write_text(document.model_dump_json(indent=2))
    (chosen.project / "review.json").write_text(json.dumps(evidence, indent=2, ensure_ascii=False))
    (chosen.project / "titles.srt").write_text(title_srt(compile_story(r, d, selected)))
    progress(0.96)
    return chosen


def narrate(
    r: Reel, root: Path, out: Path, settings: Settings, progress: Progress = lambda _: None
) -> Delivery:
    if out.exists() or out.is_symlink():
        raise FileExistsError(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=out.parent, prefix=".narrate-") as folder:
        work = Path(folder)
        d = inspect(r, root, work, settings, progress)
        writer = QwenChatClient(settings)
        initial = plan(r, d, writer, progress)
        timed = reading_time(r, d, conform(r, d, initial, writer))
        story = source_windows(r, d, timed)
        score = compile_story(r, d, story)
        first = render(work, root, "first", score, progress, 0.58)
        winner = finish(r, root, work, settings, d, story, first, progress)
        (winner.project / "draft.json").write_text(initial.model_dump_json(indent=2))
        winner.movie.parent.rename(out)
    return Delivery(
        movie=out / "final.mp4", project=out / "project", edl=out / "edl.json", frames=score.frames
    )
