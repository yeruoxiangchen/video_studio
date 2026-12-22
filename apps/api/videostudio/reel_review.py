"""Screen decoded cuts. Reject local revisions unless both viewing orders agree."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any, Literal

import cv2
import numpy as np
from camcat.domain.project import StrictModel
from camcat.services.providers import QwenVisualAnalysisClient
from pydantic import Field

from videostudio.composition import Layer
from videostudio.narrated import Evidence, Progress, Reel, Visual, read_video
from videostudio.reel_plan import Story, boundaries, catalog, compile_story


class Advice(StrictModel):
    shot: int = Field(ge=0)
    issue: Literal["ok", "cropped", "obscured", "mismatch"]
    replacement: int = Field(ge=0)
    reason: str = Field(max_length=250)


class Vote(StrictModel):
    better: Literal["first", "second", "tie"]
    reason: str = Field(max_length=220)


def prefer_revision(forward: str, backward: str) -> bool:
    return forward == "second" and backward == "first"


def apply_advice(story: Story, advice: Advice, count: int) -> Story:
    if not 1 <= advice.shot <= len(story.beats):
        return story
    beats = list(story.beats)
    i = advice.shot - 1
    beat = beats[i]
    if not beat.asset:
        return story
    if advice.issue in {"cropped", "obscured"} and beat.layout == "full":
        beats[i] = beat.model_copy(update={"layout": "light"})
    elif advice.issue == "mismatch" and 1 <= advice.replacement <= count:
        beats[i] = beat.model_copy(update={"asset": advice.replacement})
    offsets = story.source_frames.copy()
    if beats[i].asset != beat.asset:
        offsets.pop(advice.shot, None)
    return Story(beats=beats, source_frames=offsets)


def sample(video: Path, indices: list[int]) -> list[np.ndarray]:
    cap = cv2.VideoCapture(str(video))
    frames = []
    try:
        for ix in indices:
            cap.set(cv2.CAP_PROP_POS_FRAMES, ix)
            ok, frame = cap.read()
            if not ok:
                raise ValueError("成片抽帧失败。")
            height, width = frame.shape[:2]
            scale = 512 / max(width, height)
            frames.append(
                cv2.resize(
                    frame,
                    (2 * round(width * scale / 2), 2 * round(height * scale / 2)),
                    interpolation=cv2.INTER_AREA,
                )
            )
    finally:
        cap.release()
    return frames


def sequence(frames: list[np.ndarray], path: Path) -> None:
    h, w = frames[0].shape[:2]
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter.fourcc(*"mp4v"), 4, (w, h))
    if not writer.isOpened():
        raise ValueError("无法编码审片画面。")
    try:
        for frame in frames:
            for _ in range(4):
                writer.write(frame)
    finally:
        writer.release()


class Alternative(StrictModel):
    asset: int = Field(ge=0)
    reason: str = Field(max_length=180)


def background_goal(title: str) -> str | None:
    """Only literal, unambiguous background descriptions justify a pixel check."""
    title = title.lower()
    if re.search(r"\b(no|not|without|never|avoid|isn't|don't)\b|[非不无没别]|避免", title):
        return None
    if re.search(
        r"\b(?:white|black)(?:\s+(?:and|or)\s+|[- /&]+)(?:black|white)\b|黑白|白黑", title
    ):
        return None
    matches = []
    for name, char in (("white", "白"), ("black", "黑")):
        pattern = rf"\b{name}[\s-]+(?:background|backdrop)\b|{char}色?(?:的)?(?:背景|底)"
        if re.search(pattern, title):
            matches.append(name)
    return matches[0] if len(matches) == 1 else None


def background_support(frame: np.ndarray, layer: Layer, aspect: float, goal: str) -> float:
    """Fraction of pixels near inner photo edges supporting a neutral backdrop."""
    height, width = frame.shape[:2]
    x, y, w, h = [(a + b) / 2 for a, b in zip(layer.rect, layer.to_rect or layer.rect, strict=True)]
    x, y, w, h = x * width, y * height, w * width, h * height
    if layer.fit == "contain":
        # Exclude the canvas visible around a letterboxed source.
        px, py = min(w, h * aspect), min(h, w / aspect)
        x, y, w, h = x + (w - px) / 2, y + (h - py) / 2, px, py
    a, b = max(0, round(x)), min(width, round(x + w))
    c, e = max(0, round(y)), min(height, round(y + h))
    if min(b - a, e - c) < 20:
        return 0.5
    panel = frame[c:e, a:b]
    rows, cols = np.indices(panel.shape[:2])
    edge = np.minimum(
        np.minimum(rows, e - c - 1 - rows) / (e - c), np.minimum(cols, b - a - 1 - cols) / (b - a)
    )
    pixels = panel[(edge >= 0.04) & (edge <= 0.14)]
    match = pixels.min(axis=1) >= 205 if goal == "white" else pixels.max(axis=1) <= 50
    return round(float(match.mean()), 4)


def color_check(
    frame: np.ndarray, layers: list[Layer], asset: Visual, start: int, goal: str
) -> float:
    picture = next(layer for layer in layers if layer.start == start and layer.source)
    return background_support(frame, picture, asset.width / asset.height, goal)


def alternatives(d: Evidence, original: int, goal: str) -> list[dict[str, Any]]:
    return [
        row
        for row in catalog(d)
        if row["asset"] != original
        and re.search(rf"\b{goal}\b", row["description"].lower())
        and background_goal(row["description"]) in (None, goal)
    ]


def check_claims(
    client: QwenVisualAnalysisClient,
    r: Reel,
    d: Evidence,
    s: Story,
    frames: list[np.ndarray],
    work: Path,
    times: list[int],
) -> list[Advice]:
    findings = []
    layers = compile_story(r, d, s).layers
    for i, beat in enumerate(s.beats):
        goal = background_goal(beat.title)
        if not goal or not beat.asset:
            continue
        source = d.visuals[beat.asset - 1]
        support = color_check(frames[i], layers, source, times[i], goal)
        if support > 0.10:
            continue
        options = alternatives(d, beat.asset, goal)
        if not options:
            findings.append(
                Advice(
                    shot=i + 1,
                    issue="mismatch",
                    replacement=0,
                    reason=f"Check {goal} backdrop. No matching alternatives.",
                )
            )
            continue
        clip = work / "claim.mp4"
        sequence([frames[i]], clip)
        result = read_video(
            client,
            clip,
            Alternative,
            f'The title "{beat.title}" describes the PHOTO background. '
            f"Inspect the photo inside the frame, ignoring the outer page. "
            f"Pick the closest alternative showing the same type of subject with a {goal} "
            "background. Return 0 if the current photo is correct or there is no close match. "
            "Keep the product category and shape. Explain your choice. Data: "
            + json.dumps(dict(subject=source.description, candidates=options), ensure_ascii=False),
            180,
        )
        findings.append(
            Advice(
                shot=i + 1,
                issue="mismatch",
                replacement=result.asset if any(a["asset"] == result.asset for a in options) else 0,
                reason=f"Photo should have a {goal} background. {result.reason}",
            )
        )
        if len(findings) == 2:
            break
    return findings


def screen(
    client: QwenVisualAnalysisClient,
    r: Reel,
    d: Evidence,
    s: Story,
    video: Path,
    work: Path,
    progress: Progress,
) -> list[Advice]:
    times = boundaries(r, d, s)
    frames = sample(video, [(a + b - 1) // 2 for a, b in zip(times, times[1:], strict=False)])
    findings = check_claims(client, r, d, s, frames, work, times)
    flagged = {a.shot for a in findings}
    for start in range(0, len(frames), 4):
        batch = frames[start : start + 4]
        shots = {str(i + 1): s.beats[i].model_dump() for i in range(start, start + len(batch))}
        progress(0.68 + 0.08 * start / len(frames))
        clip = work / "review.mp4"
        sequence(batch, clip)
        evidence = json.dumps(dict(shots=shots, assets=catalog(d)), ensure_ascii=False)
        report = read_video(
            client,
            clip,
            Advice,
            "Review one middle frame per shot, in the supplied order. Report the most "
            "serious VISIBLE "
            "defect in these exact frames. A cropped subject or text banner covering the "
            "subject in layout full "
            "can be reframed. Select mismatch only for an obviously wrong picture, with "
            "replacement set to a "
            "better available asset number. Never judge intentional title cards as missing media. "
            "Use the global shot key (not the asset number). For a good cut return shot "
            "0, issue ok, replacement 0. "
            "Give concise, concrete visual evidence. Data: " + evidence,
            240,
        )
        if report.issue == "ok" or (str(report.shot) in shots and report.shot not in flagged):
            findings.append(report)
    return findings


def compare(
    client: QwenVisualAnalysisClient,
    original: np.ndarray,
    revision: np.ndarray,
    title: str,
    work: Path,
) -> list[Vote]:
    path = work / "compare.mp4"
    votes = []
    for order in [[original, revision], [revision, original]]:
        sequence(order, path)
        votes.append(
            read_video(
                client,
                path,
                Vote,
                "You see two versions of the same moment, first then second. Choose the "
                "image that best matches the literal caption and then judge "
                "subject visibility, composition and text readability. The reported "
                "concern may be wrong. "
                "If there is no clear improvement choose tie. Avoid rewarding a "
                "different or missing subject. "
                "Look at the actual photograph, ignoring the surrounding page color. "
                "Caption: " + title,
                220,
            )
        )
    return votes
