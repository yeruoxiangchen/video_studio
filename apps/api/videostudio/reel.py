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
from videostudio.critic import Film, review
from videostudio.narrated import Evidence, Progress, Reel, inspect, ordered_steps
from videostudio.reel_alignment import rater, relevance, supports_passage, without_titles
from videostudio.reel_arc import plan_arc
from videostudio.reel_judge import backtracks, judge
from videostudio.reel_motion import motion
from videostudio.reel_options import align_actions, attacks, coverage, options
from videostudio.reel_pacing import repace
from videostudio.reel_passage import (
    agree,
    assess_stage,
    assignments,
    compare_passage,
    groups,
    inverted,
    isolate,
    match_neighbours,
    preserves_inserts,
    reached,
    recut,
    should_isolate,
)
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
from videostudio.reel_preferences import Preferences
from videostudio.reel_recall import Recovery, recover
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
from videostudio.reel_titles import proofread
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
    original = base
    base = proofread(writer, r, d, base)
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
    titles = [
        dict(shot=i, before=a.title, after=b.title)
        for i, (a, b) in enumerate(zip(original.beats, base.beats, strict=True), 1)
        if a.title != b.title
    ]
    (directory / "headlines.json").write_text(json.dumps(titles, ensure_ascii=False, indent=2))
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
        scorer=rater(settings),
        profile=Preferences.model_validate_json(Path(path).read_bytes())
        if (path := settings.videostudio_reel_preferences)
        else None,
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

    def assess(take: Story, movie: Path, stage: float) -> Film:
        ticks = boundaries(r, d, take)
        lines = speech_lines(take, d.words)
        script = [
            (ticks[i] / r.fps, ticks[i + 1] / r.fps, f"#{i + 1} {beat.title} {lines[i]}")
            for i, beat in enumerate(take.beats)
        ]
        return review(client, movie, work / "critic", r.brief, script, partial(progress, stage))

    first = assess(story, master.movie, 0.67)
    observations = screen(client, r, d, story, master.movie, work, progress, first)
    found = Recovery()
    if (work / "variants").is_dir():
        progress(0.77)
        writer = QwenChatClient(settings)
        lost = review_substitutions(writer, work / "variants", story, d)
        if lost:
            observations = [
                lost,
                *(finding for finding in observations if finding.shot != lost.shot),
            ]
        d, found = recover(
            writer, client, r, d, story, observations, root, work, progress, rater(settings)
        )
    chosen = revise(
        r, root, work, client, d, story, master, progress, observations, found, settings
    )
    result = first
    if chosen.movie != master.movie:
        (chosen.project / "critic-before.json").write_text(first.model_dump_json(indent=2))
        selected = Story.model_validate_json((chosen.project / "story.json").read_bytes())
        result = assess(selected, chosen.movie, 0.96)
    (chosen.project / "critic.json").write_text(result.model_dump_json(indent=2))
    return chosen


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
    recovery: Recovery,
    settings: Settings,
) -> Delivery:
    """Re-render changed shots before deciding whether to keep each suggestion."""
    confirmed = {q.confirmed for q in recovery.searches if q.confirmed}
    recalled = [a for a in recovery.fixes if a.replacement in confirmed]
    fixes = {a.shot: a for a in [*recalled, *recovery.fixes]}
    observations = [*fixes.values(), *(a for a in observations if a.shot not in fixes)]
    ticks = boundaries(r, d, story)
    records: list[dict[str, Any]] = []
    selected = story
    scorer = rater(settings)
    reference = compile_story(r, d, story)
    lines = speech_lines(story, d.words)
    passages: list[dict[str, Any]] = []
    locked: set[int] = set()
    rotations = inverted(r, d, story) if (work / "variants").is_dir() else []
    neighbours = {}
    if scorer and (work / "variants").is_dir() and not ordered_steps(r):
        neighbours = match_neighbours(
            scorer,
            story,
            reference,
            ticks,
            master.movie,
            lines,
            {x.shot for x in recovery.gaps},
            progress,
        )
    scheduled = (
        assignments(story, neighbours)
        + groups(story, rotations)
        + groups(story, [*recovery.fixes, *recovery.companions])
        + groups(story, observations)
    )
    for batch in scheduled:
        if len(passages) >= 2:
            break
        if any(x.shot in locked for x in batch):
            continue
        candidate = recut(r, d, selected, batch)
        if not candidate:
            continue
        numbers = [a.shot for a in batch]
        left, right = ticks[numbers[0] - 1], ticks[numbers[-1]]
        part = excerpt(compile_story(r, d, candidate), left, right)
        preview = render(work, root, f"batch-{numbers[0]}", part, progress, 0.79)
        decision = compare_passage(client, r, d, story, numbers, master.movie, preview.movie, work)
        isolated = None
        if should_isolate(decision, numbers):
            isolated = isolate(
                client,
                QwenChatClient(settings),
                r,
                d,
                story,
                numbers,
                master.movie,
                preview.movie,
                work,
                progress,
            )
        resolved = isolated.votes if isolated else decision
        keep = agree(resolved, numbers)
        scores = {}
        if scorer:
            for n in numbers:
                a, b = ticks[n - 1 : n + 1]
                original_span = (a / r.fps, b / r.fps)
                revised_span = ((a - left) / r.fps, (b - left) / r.fps)
                scores[n] = relevance(
                    scorer,
                    lines[n - 1],
                    without_titles(motion(master.movie, [original_span]), reference, original_span),
                    without_titles(motion(preview.movie, [revised_span]), part, revised_span),
                )
            if not preserves_inserts(story, scores) or any(
                s.winner() == "first" for s in scores.values()
            ):
                keep = False
            elif should_isolate(resolved, numbers) and supports_passage(list(scores.values())):
                keep = True
        passages.append(
            dict(
                shots=numbers,
                start=left,
                end=right,
                before=[selected.beats[n - 1].asset for n in numbers],
                proposal=[candidate.beats[n - 1].asset for n in numbers],
                votes=[v.model_dump() for v in decision],
                isolated=isolated.model_dump() if isolated else None,
                relevance={k: s.model_dump() for k, s in scores.items()},
                protected_inserts=[
                    n for n, s in scores.items() if n in story.inserts and s.winner() != "second"
                ],
                accepted=keep,
            )
        )
        # A rejected swap cannot be applied later one half at a time.
        locked.update(numbers)
        if keep:
            selected = candidate
    for finding in observations:
        if finding.shot in locked:
            continue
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
        if moved and (
            index + 1 in locked
            or selected.beats[index] != story.beats[index]
            or index + 1 in story.bridges
        ):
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
        old_frames = motion(master.movie, [(left / r.fps, right / r.fps)])
        new_frames = motion(preview.movie, [(0, (right - left) / r.fps)])
        votes = compare(
            client,
            old_frames,
            new_frames,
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
        support = None
        stages = None
        if scorer and finding.replacement in confirmed and lines[index - 1].strip():
            clean_old = without_titles(old_frames, reference, (left / r.fps, right / r.fps))
            clean_new = without_titles(new_frames, part, (0, (right - left) / r.fps))
            line = lines[index - 1]
            support = relevance(scorer, line, clean_old, clean_new)
            rejected = prefer_revision(votes[1].better, votes[0].better)
            if support.winner() == "first" or not preserves_inserts(story, {index: support}):
                accepted = False
            elif support.winner() == "second" and not rejected:
                accepted = True
            elif (
                not accepted
                and not rejected
                and any(
                    q.confirmed == finding.replacement
                    and q.shot == index
                    and q.follow_up
                    and q.follow_up.adopted
                    for q in recovery.searches
                )
            ):
                # Both shots may show the right setting. Inspect the actual
                # ending of each export separately before breaking a tie.
                progress(0.79)
                original_stage = assess_stage(client, clean_old, line, work)
                progress(0.79)
                revised_stage = assess_stage(client, clean_new, line, work)
                stages = dict(before=original_stage.model_dump(), after=revised_stage.model_dump())
                accepted = reached(original_stage.status, revised_stage.status, support, rejected)
        measurement = None
        if index not in story.bridges and (goal := background_goal(beat.title)):
            old = color_check(before, reference.layers, d.visuals[beat.asset - 1], left, goal)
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
                stages=stages,
                relevance=support.model_dump() if support else None,
                before=story.beats[index - 1].model_dump(),
                proposal=revised.beats[index - 1].model_dump(),
                votes=[v.model_dump() for v in votes],
            )
        )
        if accepted:
            selected = revised
        if len(records) >= 2 + len(recalled):
            break
    chosen = master
    if selected != story:
        final = compile_story(r, d, selected)
        if final.audio != reference.audio or boundaries(r, d, selected) != ticks:
            raise ValueError("审片修改越过镜头或声音边界。")
        chosen = render(work, root, "revision", final, progress, 0.88)
    evidence = dict(
        shot_count=len(story.beats),
        catalog_size=len(d.visuals) - len(confirmed),
        boundaries=ticks,
        observations=[a.model_dump() for a in observations],
        source_recall=recalled[0].model_dump() if recalled else None,
        recovery=recovery.model_dump(),
        passages=passages,
        neighbour_scores=neighbours,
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
        if max(d.duration, r.duration or 0) > 180:
            from videostudio.long_reel import produce

            winner = produce(r, root, work, settings, d, progress)
        else:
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
        movie=out / "final.mp4", project=out / "project", edl=out / "edl.json", frames=winner.frames
    )
