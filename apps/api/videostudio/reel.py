"""End-to-end narrated production. Publish only the selected, auditable cut."""

from __future__ import annotations

import json
import subprocess
from functools import partial
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

from camcat.config import Settings
from camcat.services.providers import QwenChatClient, QwenVisualAnalysisClient

from videostudio.compose import Delivery, compose, mix_command, render_proxy
from videostudio.composition import Composition
from videostudio.narrated import Evidence, Progress, Reel, inspect, ordered_steps
from videostudio.reel_arc import plan_arc
from videostudio.reel_judge import backtracks, judge
from videostudio.reel_motion import motion
from videostudio.reel_options import align_actions, attacks, coverage, options
from videostudio.reel_pacing import repace
from videostudio.reel_plan import (
    Story,
    boundaries,
    compile_story,
    conform,
    plan,
    reading_time,
    source_windows,
    speech_lines,
    title_srt,
)
from videostudio.reel_recall import recall_subject
from videostudio.reel_review import (
    Advice,
    apply_advice,
    background_goal,
    color_check,
    compare,
    prefer_revision,
    repair_goal,
    review_substitutions,
    sample,
    screen,
)
from videostudio.sound_cuts import _read


def render(
    work: Path, root: Path, name: str, score: Composition, progress: Progress, stage: float
) -> Delivery:
    path = work / f"{name}.json"
    path.write_text(score.model_dump_json(indent=2))
    return compose(path, root, work / name, heartbeat=lambda: progress(stage))


def audition(
    r: Reel,
    root: Path,
    work: Path,
    settings: Settings,
    d: Evidence,
    base: Story,
    writer: QwenChatClient,
    progress: Progress,
) -> Story:
    if r.versions == 1:
        return base
    arc = plan_arc(writer, r, d, base)
    sheet = coverage(writer, r, d, base, progress)
    arc = align_actions(r, d, base, sheet, arc)
    score = compile_story(r, d, base)
    audio = work / "reference.m4a"
    subprocess.run(mix_command(score, score.assets(root), audio), check=True, timeout=120)
    peaks = attacks(_read(audio, 0, score.frames / score.fps), 16000, r.fps)
    variants = options(r, d, base, sheet, peaks, arc)
    # Several plans may converge. Keep the one real preview and the action
    # trace in that case. With no pair to compare, judge records zero votes.
    directory = work / "variants"
    directory.mkdir()
    scores = {}
    films = {}
    for i, (name, story) in enumerate(variants.items()):
        take = compile_story(r, d, story)
        if take.audio != score.audio or take.frames != score.frames:
            raise ValueError("对比方案必须使用相同混音和时长。")
        scores[name] = take
        films[name] = directory / f"{name}.mp4"
        (directory / f"{name}-story.json").write_text(story.model_dump_json(indent=2))
        (directory / f"{name}-timeline.json").write_text(take.model_dump_json(indent=2))
        stage = 0.52 + 0.08 * i / len(variants)
        progress(stage)
        render_proxy(take, root, films[name], audio, partial(progress, stage))
    report = judge(
        QwenVisualAnalysisClient(settings),
        r,
        d,
        scores,
        films,
        peaks,
        work,
        progress,
        stories=variants,
        arc=arc,
    )
    (work / "comparison.json").write_text(report.model_dump_json(indent=2))
    (directory / "coverage.json").write_text(
        json.dumps({k: v.model_dump() for k, v in sheet.items()}, indent=2, ensure_ascii=False)
    )
    (directory / "attacks.json").write_text(json.dumps(peaks))
    return variants[report.selection.selected]


def excerpt(score: Composition, left: int, right: int) -> Composition:
    voice = score.audio[0]
    return Composition(
        width=score.width,
        height=score.height,
        fps=score.fps,
        frames=right - left,
        layers=[
            layer.model_copy(update={"start": layer.start - left, "end": layer.end - left})
            for layer in score.layers
            if left <= layer.start and layer.end <= right
        ],
        audio=[
            voice.model_copy(
                update={
                    "offset": voice.offset + left * voice.speed / score.fps,
                    "end": right - left,
                }
            )
        ],
    )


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
    found = None
    if (work / "variants").is_dir():
        progress(0.77)
        writer = QwenChatClient(settings)
        lost = review_substitutions(writer, work / "variants", story, d)
        d, found = recall_subject(writer, client, r, d, story, observations, root, work, progress)
        if lost:
            observations = [
                lost,
                *(finding for finding in observations if finding.shot != lost.shot),
            ]
    return revise(r, root, work, client, d, story, master, progress, observations, found)


def continue_replacement(r: Reel, d: Evidence, story: Story, index: int) -> Story | None:
    """If a new take touches itself, continue the action across the title change."""
    asset = story.beats[index - 1].asset
    if not asset or not d.visuals[asset - 1].seconds:
        return story
    previous = story.inserts.get(index - 1)
    follows = index > 1 and (previous.asset if previous else story.beats[index - 2].asset) == asset
    leads = (
        index < len(story.beats)
        and index not in story.inserts
        and story.beats[index].asset == asset
    )
    if not follows and not leads:
        return story
    planned = source_windows(r, d, story).source_frames
    starts = story.source_frames.copy()
    times = boundaries(r, d, story)
    # Move only a contiguous head, never a later occurrence or its cutaway.
    for i in range(index if follows else index + 1, index + 2 if leads else index + 1):
        insert = story.inserts.get(i - 1)
        before = insert.source_frame if insert else starts.get(i - 1, 0)
        length = times[i - 1] - (insert.at if insert else times[i - 2])
        start = planned.get(i, 0)
        if abs(start - before - length) > 1:
            return None
        starts[i] = start
    return story.model_copy(update={"source_frames": starts})


def revise(
    r: Reel,
    root: Path,
    work: Path,
    client: QwenVisualAnalysisClient,
    d: Evidence,
    story: Story,
    master: Delivery,
    progress: Progress,
    observations: list[Advice],
    recalled: Advice | None,
) -> Delivery:
    """Re-render changed shots before deciding whether to keep each suggestion."""
    if recalled:
        observations = [
            recalled,
            *(finding for finding in observations if finding.shot != recalled.shot),
        ]
    ticks = boundaries(r, d, story)
    records: list[dict[str, Any]] = []
    selected = story
    lines = speech_lines(story, d.words)
    for finding in observations:
        revised = apply_advice(selected, finding, len(d.visuals))
        if revised == selected:
            continue
        index = finding.shot
        left, right = ticks[index - 1 : index + 1]
        replacement = d.visuals[revised.beats[index - 1].asset - 1]
        if not replacement.can_fill(right - left, r.fps):
            continue
        if revised.beats[index - 1].asset != selected.beats[index - 1].asset:
            continued = continue_replacement(r, d, revised, index)
            if continued is None:
                continue
            revised = continued
        moved = revised.source_frames.get(index + 1, 0) != selected.source_frames.get(index + 1, 0)
        # The original master is the comparison reference. Never judge an already
        # changed neighbour against the wrong take.
        if moved and (selected.beats[index] != story.beats[index] or index + 1 in story.bridges):
            continue
        end = ticks[index + 1] if moved else right
        possible = compile_story(r, d, revised)
        if ordered_steps(r) and backtracks(possible) > backtracks(compile_story(r, d, selected)):
            continue
        part = excerpt(possible, left, end)
        preview = render(work, root, f"try-{index}", part, progress, 0.79)
        middle = (right - left - 1) // 2
        before = sample(master.movie, [left + middle])[0]
        after = sample(preview.movie, [middle])[0]
        beat = story.beats[index - 1]
        votes = compare(
            client,
            motion(master.movie, [(left / r.fps, right / r.fps)]),
            motion(preview.movie, [(0, (right - left) / r.fps)]),
            repair_goal(beat.title, lines[index - 1], r.brief, index in story.bridges),
            work,
            subject_check=(
                finding.issue == "mismatch"
                and index not in story.bridges
                and bool(lines[index - 1].strip())
                and not background_goal(beat.title)
            ),
        )
        accepted = prefer_revision(votes[0].better, votes[1].better)
        measurement = None
        if index not in story.bridges and (goal := background_goal(beat.title)):
            old = color_check(
                before, compile_story(r, d, story).layers, d.visuals[beat.asset - 1], left, goal
            )
            new = color_check(
                after, part.layers, d.visuals[revised.beats[index - 1].asset - 1], 0, goal
            )
            measurement = dict(goal=goal, before=old, after=new)
            accepted = accepted and new >= 0.5 and new >= old - 0.05
        neighbour = []
        if moved and accepted:
            # Compare only the shifted head. An unchanged insert must not mask a regression.
            stop = revised.inserts[index + 1].at if index + 1 in revised.inserts else end
            neighbour = compare(
                client,
                motion(master.movie, [(right / r.fps, stop / r.fps)]),
                motion(preview.movie, [((right - left) / r.fps, (stop - left) / r.fps)]),
                repair_goal(story.beats[index].title, lines[index], r.brief, False),
                work,
                subject_check=True,
            )
            accepted = not prefer_revision(neighbour[1].better, neighbour[0].better)
        records.append(
            dict(
                shot=index,
                continuation=index + 1 if moved else None,
                neighbour_votes=[v.model_dump() for v in neighbour],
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
        if len(records) == 2 + int(recalled is not None):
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
        source_recall=recalled.model_dump() if recalled else None,
        trials=records,
        revised=selected != story,
    )
    for name, document in [("evidence", d), ("story", selected), ("initial", story), ("reel", r)]:
        (chosen.project / f"{name}.json").write_text(document.model_dump_json(indent=2))
    (chosen.project / "review.json").write_text(json.dumps(evidence, indent=2, ensure_ascii=False))
    (chosen.project / "titles.srt").write_text(title_srt(compile_story(r, d, selected)))
    for entry in ("comparison.json", "variants"):
        if (work / entry).exists():
            (work / entry).rename(chosen.project / entry)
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
        initial = plan(r, d, writer, lambda v: progress(0.38 + (v - 0.38) * 0.6))
        progress(0.48)
        timed = reading_time(r, d, conform(r, d, initial, writer))
        base = source_windows(r, d, repace(r, d, timed, writer, progress))
        story = audition(r, root, work, settings, d, base, writer, progress)
        score = compile_story(r, d, story)
        progress(0.66)
        first = render(work, root, "first", score, progress, 0.66)
        winner = finish(r, root, work, settings, d, story, first, progress)
        (winner.project / "draft.json").write_text(initial.model_dump_json(indent=2))
        winner.movie.parent.rename(out)
    return Delivery(
        movie=out / "final.mp4", project=out / "project", edl=out / "edl.json", frames=score.frames
    )
