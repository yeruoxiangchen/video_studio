"""Long narration uses the same evidence, delivery, and review contracts as short reels."""

from __future__ import annotations

import json
import math
from functools import partial
from pathlib import Path
from typing import Any

from camcat.config import Settings
from camcat.services.providers import QwenChatClient, QwenVisualAnalysisClient

from videostudio.compose import Delivery, _validate
from videostudio.composition import Composition, Layer
from videostudio.critic import Film, review
from videostudio.long_audio import Phrase, phrasing, voice_lock
from videostudio.long_plan import EditPlan, plan, story
from videostudio.long_render import groups, join, part, render
from videostudio.long_review import (
    Check,
    check_transitions,
    expand,
    identify,
    observe,
    proofread,
    select_alternate,
    speech_mismatches,
    supported_change,
    urgency,
    watch_options,
)
from videostudio.narrated import Evidence, Progress, Reel
from videostudio.reel_alignment import without_titles
from videostudio.reel_motion import motion
from videostudio.reel_plan import Story, frame_count, soundtrack, title_srt
from videostudio.reel_review import compare, prefer_revision


def compile_cut(r: Reel, d: Evidence, parts: list[Phrase], take: Story) -> Composition:
    layers = []
    ticks = [0] + [p.end for p in parts]
    for i, (phrase, beat) in enumerate(zip(parts, take.beats, strict=True), 1):
        v = d.visuals[beat.asset - 1]
        length = (phrase.end - phrase.start) / r.fps
        first = math.ceil(v.offset * r.fps - 1e-7)
        available = v.offset + v.seconds - first / r.fps if v.seconds else length
        speed = min(1, available / length)
        if i in take.source_frames:
            first = take.source_frames[i]
            speed = d.duration * r.fps / ticks[-1]
            available = length
        if speed < 0.1:
            raise ValueError(f"第 {i} 段素材不足以覆盖旁白。")
        skip = math.floor(max(0, available - length) * r.fps / 2) if v.seconds else 0
        aspect = v.width * r.height / (v.height * r.width)
        graphic = v.path in r.graphics
        layers.append(
            Layer(
                id=f"shot{i}_media",
                kind="graphic" if graphic else "picture",
                source=v.path,
                start=phrase.start,
                end=phrase.end,
                offset=(first + skip) / r.fps,
                playback_rate=speed,
                fit="cover" if 0.86 <= aspect <= 1.16 else "ambient",
                models=r.graphics.get(v.path, []),
                description=v.description[:600],
            )
        )
        fragment = i > 1 and phrase.line.isascii() and len(phrase.line.split()) == 1
        duplicate = i > 1 and beat.title.casefold() == take.beats[i - 2].title.casefold()
        if (fragment or duplicate or not phrase.line) and beat.title not in r.brief:
            continue
        layers.append(
            Layer(
                id=f"shot{i}_title",
                kind="text",
                start=phrase.start,
                end=min(phrase.end, phrase.start + round(r.fps * max(3.6, len(beat.title) / 10))),
                rect=(0.052, 0.048 if beat.layout == "upper" else 0.75, 0.896, 0.2),
                text=beat.title,
                font=r.font,
                size=round(min(r.width, r.height) * 0.062),
                color="#FFF9ED",
            )
        )
    return Composition(
        renderer="shots",
        width=r.width,
        height=r.height,
        frames=ticks[-1],
        fps=r.fps,
        layers=layers,
        audio=soundtrack(r, d, take, ticks),
    )


def assess(
    client: QwenVisualAnalysisClient,
    movie: Path,
    work: Path,
    r: Reel,
    edit: EditPlan,
    progress: Progress,
    stage: float,
) -> Film:
    captions = [
        (p.start / r.fps, p.end / r.fps, f"#{i} {p.line}") for i, p in enumerate(edit.phrases, 1)
    ]
    return review(client, movie, work / "critic", r.brief, captions, partial(progress, stage))


def rough(
    r: Reel,
    root: Path,
    work: Path,
    d: Evidence,
    edit: EditPlan,
    client: QwenVisualAnalysisClient,
    progress: Progress,
) -> tuple[list[Path], Film]:
    initial = story(r, d, edit, edit.versions[edit.selected])
    score = compile_cut(r, d, edit.phrases, initial)
    current = 0

    def beat() -> None:
        nonlocal current
        current += 1
        progress(0.655 + 0.025 * current / len(edit.phrases))

    movie = work / "initial.mp4"
    assets = score.assets(root)
    # Cache only within one job. A retake may use an asset absent from the first render.
    parts = render(score, assets, work, movie, beat)
    _validate(movie, score.frames, score.width, score.height, score.frames / score.fps)
    before = assess(client, movie, work, r, edit, progress, 0.685)
    return parts, before


def aligned(r: Reel, d: Evidence, edit: EditPlan, start: float) -> Story:
    """Retain the narration clock across cuts, including when the user changed the tempo."""
    n = edit.phrases[-1].end
    rate = d.duration * r.fps / n
    keys = []
    positions = {}
    for i, p in enumerate(edit.phrases, 1):
        frame = math.floor(start * r.fps + p.start * rate + 1e-7)
        center = (frame + (p.end - p.start) * rate / 2) / r.fps
        positions[i] = frame
        keys.append(
            min(
                (abs(center - v.offset - (v.seconds or 0) / 2), j)
                for j, v in enumerate(d.visuals, 1)
            )[1]
        )
    return story(r, d, edit, keys).model_copy(update={"source_frames": positions})


def recut(
    r: Reel,
    root: Path,
    work: Path,
    d: Evidence,
    edit: EditPlan,
    client: QwenVisualAnalysisClient,
    writer: QwenChatClient,
    parts: list[Path],
    before: Film,
    checks: list[Check],
    progress: Progress,
) -> tuple[Story, list[Path], list[dict[str, Any]]]:
    ids = edit.versions[edit.selected].copy()
    current = story(r, d, edit, ids)
    output = parts.copy()
    trials: list[dict[str, Any]] = []
    goals = check_transitions(
        writer, edit, checks, [d.visuals[i - 1].path for i in ids], progress, 0.771
    )
    order = sorted(
        range(len(ids)), key=lambda k: urgency(k, edit, checks[k], before, r.fps), reverse=True
    )
    progress(0.773)
    lock = voice_lock(r, root)
    if lock is not None:
        # An exact recording match beats a lexical guess about the source time. Repair the
        # entire run together: splicing individually matched shots could repeat a speaker.
        candidate = aligned(r, d, edit, lock)
        score = compile_cut(r, d, edit.phrases, candidate)
        assets = score.assets(root)
        first = groups(compile_cut(r, d, edit.phrases, current))
        touched = []
        for i, pair in enumerate(groups(score)):
            if pair == first[i]:
                continue
            progress(0.79 + 0.08 * i / len(ids))
            touched.append(i + 1)
            output[i] = work / f"locked-{i}.mp4"
            part(score, pair, assets, output[i])
        if touched:
            trials.append(
                dict(
                    shot=touched[0],
                    shots=touched,
                    accepted=True,
                    source_offset=lock,
                    reason="原声在整段素材上连续匹配，按同一时间轴纠正选镜偏移。",
                    kind="audio_sync",
                )
            )
        return candidate, output, trials

    budget = min(12, max(5, len(ids) // 16))
    for k in order:
        if len(trials) >= budget:
            break
        p = edit.phrases[k]
        issue = checks[k]
        goal = p.line
        if not p.line or (trials and urgency(k, edit, issue, before, r.fps) == 0):
            continue
        options = expand(ids, k, edit.choices[k], edit.ordered, d.visuals, p.line)
        options = [i for i in options if d.visuals[i - 1].can_fill(p.end - p.start + 1, r.fps)]
        move = issue.layout == "obscured" and issue.fit != "unrelated"
        if not move and not options:
            continue
        progress(0.79 + 0.08 * len(trials) / budget)
        old = current.beats[k]
        if move:
            replacement = old.model_copy(
                update={"layout": "cinema" if old.layout == "upper" else "upper"}
            )
            reason = "将标题移出主体所在区域。"
        else:
            proposal = select_alternate(writer, r, d, edit, k, issue, options)
            proposal = watch_options(
                client, root, work, d, goal, proposal, options, (p.end - p.start) / r.fps
            )
            key = proposal.pick
            alternate = story(r, d, edit, [*ids[:k], key, *ids[k + 1 :]])
            replacement = alternate.beats[k]
            reason = proposal.reason
        candidate = current.model_copy(
            update={"beats": [*current.beats[:k], replacement, *current.beats[k + 1 :]]}
        )
        score = compile_cut(r, d, edit.phrases, candidate)
        test = work / f"trial-{k}.mp4"
        part(score, groups(score)[k], score.assets(root), test)
        windows = [(0.0, (p.end - p.start) / r.fps)]
        frames = motion(parts[k], windows)
        revision = motion(test, windows)
        if not move:
            span = (p.start / r.fps, p.end / r.fps)
            frames = without_titles(frames, compile_cut(r, d, edit.phrases, current), span)
            revision = without_titles(revision, score, span)
        votes = compare(client, frames, revision, goal[:480], work, subject_check=not move)
        accepted = prefer_revision(votes[0].better, votes[1].better)
        proof = None
        if not move and not accepted and issue.fit == "unrelated":
            proof = identify(client, work, revision, goal)
            accepted = supported_change(votes[0].better, votes[1].better, issue.fit, proof.fit)
        trials.append(
            dict(
                shot=k + 1,
                kind="layout" if move else "replace",
                original=ids[k],
                proposed=replacement.asset,
                goal=goal,
                transition_focus=goals.get(k),
                independent=proof.model_dump() if proof else None,
                reason=reason,
                votes=[v.model_dump() for v in votes],
                accepted=accepted,
            )
        )
        if accepted:
            ids[k] = replacement.asset
            current = candidate
            output[k] = test
    return current, output, trials


def finish(
    r: Reel,
    root: Path,
    work: Path,
    settings: Settings,
    d: Evidence,
    edit: EditPlan,
    parts: list[Path],
    before: Film,
    checks: list[Check],
    progress: Progress,
) -> Delivery:
    client = QwenVisualAnalysisClient(settings)
    initial = story(r, d, edit, edit.versions[edit.selected])
    take, updated, trials = recut(
        r, root, work, d, edit, client, QwenChatClient(settings), parts, before, checks, progress
    )
    original_titles = [b.title for b in take.beats]
    titles = proofread(QwenChatClient(settings), r, edit, original_titles, progress)
    if titles != original_titles:
        previous_groups = groups(compile_cut(r, d, edit.phrases, take))
        take = take.model_copy(
            update={
                "beats": [
                    b.model_copy(update={"title": t})
                    for b, t in zip(take.beats, titles, strict=True)
                ]
            }
        )
        revised = compile_cut(r, d, edit.phrases, take)
        assets = revised.assets(root)
        for i, pair in enumerate(groups(revised)):
            if previous_groups[i] == pair:
                continue
            progress(0.879)
            updated[i] = work / f"headline-{i}.mp4"
            part(revised, pair, assets, updated[i])
            trials.append(
                dict(
                    kind="headline",
                    shot=i + 1,
                    accepted=True,
                    original=original_titles[i],
                    proposed=titles[i] if pair[1] else "",
                    reason="按相邻旁白纠正标题。",
                )
            )
    changed = {k for k, (a, b) in enumerate(zip(parts, updated, strict=True)) if a != b}
    score = compile_cut(r, d, edit.phrases, take)
    movie = work / "initial.mp4"
    candidate_checks = checks
    if changed:
        progress(0.88)
        movie = work / "candidate.mp4"
        join(score, updated, work / "mix.m4a", movie)
        _validate(movie, score.frames, score.width, score.height, score.frames / score.fps)
    after = assess(client, movie, work, r, edit, progress, 0.91)
    if changed:
        candidate_checks = observe(
            client, r, edit, movie, work, progress, previous=checks, changed=changed
        )

        check_transitions(
            QwenChatClient(settings),
            edit,
            candidate_checks,
            [d.visuals[b.asset - 1].path for b in take.beats],
            progress,
            0.955,
        )

    def new_faults() -> bool:
        for f in after.flags:
            if f.verdict.status != "confirmed":
                continue
            if not any(
                b.issue == f.issue
                and b.verdict.status == "confirmed"
                and b.target[0] < f.target[1]
                and b.target[1] > f.target[0]
                for b in before.flags
            ):
                return True
        return len(speech_mismatches(edit.phrases, candidate_checks)) > len(
            speech_mismatches(edit.phrases, checks)
        )

    package = work / "delivery"
    project = package / "project"
    project.mkdir(parents=True)
    observations = candidate_checks
    if changed and new_faults():
        (project / "critic-rejected.json").write_text(after.model_dump_json(indent=2))
        for trial in trials:
            if trial["accepted"]:
                trial.update(accepted=False, rollback="复审发现新的明确问题或更多无关画面。")
        take = initial
        score = compile_cut(r, d, edit.phrases, take)
        observations = checks
        after = before
        movie = work / "initial.mp4"
        changed.clear()
    progress(0.96)
    for name, data in [
        ("critic-before", before),
        ("critic", after),
        ("initial", initial),
        ("story", take),
        ("long-plan", edit),
        ("timeline", score),
        ("evidence", d),
        ("reel", r),
    ]:
        (project / f"{name}.json").write_text(data.model_dump_json(indent=2))
    report = dict(
        shot_count=len(parts),
        boundaries=[0] + [p.end for p in edit.phrases],
        before=[c.model_dump() for c in checks],
        observations=[c.model_dump() for c in observations],
        candidate=[c.model_dump() for c in candidate_checks],
        trials=trials,
        revised=bool(changed),
        changed_shots=sorted(k + 1 for k in changed),
        unmatched_speech=speech_mismatches(edit.phrases, observations),
    )
    (project / "review.json").write_text(json.dumps(report, indent=2, ensure_ascii=False))
    (project / "titles.srt").write_text(title_srt(score))
    edl = package / "edl.json"
    edl.write_text(json.dumps(score.edl(), indent=2, ensure_ascii=False))
    master = package / "final.mp4"
    master.hardlink_to(movie)
    return Delivery(movie=master, project=project, edl=edl, frames=score.frames)


def produce(
    r: Reel, root: Path, work: Path, settings: Settings, d: Evidence, progress: Progress
) -> Delivery:
    parts = phrasing(d.words, d.duration, r.fps, frame_count(r, d))
    edit = plan(r, d, parts, QwenChatClient(settings), progress)
    client = QwenVisualAnalysisClient(settings)
    paths, before = rough(r, root, work, d, edit, client, progress)
    checks = observe(client, r, edit, work / "initial.mp4", work, progress)
    return finish(r, root, work, settings, d, edit, paths, before, checks, progress)
