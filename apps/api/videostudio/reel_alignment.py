"""Independent, order-free relevance scores for short disputed passages."""

from __future__ import annotations

import base64
from statistics import median
from typing import Literal

import cv2
import numpy as np
from camcat.config import Settings
from camcat.domain.project import StrictModel
from camcat.services.providers import QwenRerankerClient
from pydantic import Field

from videostudio.composition import Composition


class Relevance(StrictModel):
    first: float = Field(ge=0, le=1)
    second: float = Field(ge=0, le=1)

    def winner(self) -> Literal["first", "second", "tie"]:
        if max(self.first, self.second) < 0.5 or abs(self.first - self.second) < 0.2:
            return "tie"
        return "first" if self.first > self.second else "second"


def supports_passage(scores: list[Relevance]) -> bool:
    """A large improvement cannot offset an appreciable loss on a neighbouring line."""
    clear = any(s.winner() == "second" for s in scores)
    repeated = sum(s.second - s.first >= 0.2 for s in scores) >= 2
    return (clear or repeated) and all(s.second >= s.first - 0.1 for s in scores)


def rater(settings: Settings) -> QwenRerankerClient | None:
    return QwenRerankerClient(settings) if settings.videostudio_reel_rerank else None


def document(sheet: np.ndarray) -> dict[str, str]:
    ok, data = cv2.imencode(".jpg", sheet)
    if not ok:
        raise ValueError("无法编码复核画面。")
    return dict(image_base64="data:image/jpeg;base64," + base64.b64encode(data.tobytes()).decode())


def strip(frames: list[np.ndarray]) -> dict[str, str]:
    # Three chronological views keep the document atomic and do not give a
    # longer hold more votes. Use JPEG so local media never need a public URL.
    samples = [frames[int(t * len(frames))] for t in (0.15, 0.5, 0.85)]
    h, w = frames[0].shape[:2]
    return document(np.concatenate(samples, axis=0 if w >= h else 1))


def visible_window(
    values: list[float], frames: int, needed: int, fps: int
) -> tuple[int, int] | None:
    """Only cut a contiguous weak edge. Keep the middle of an action intact."""
    if len(values) != 10:
        return None
    # Use a relative drop here. Absolute relevance varies widely across queries.
    for flipped, row in [(False, values), (True, values[::-1])]:
        peak = median(sorted(row, reverse=True)[:4])
        if peak < 0.15:
            continue
        weak = 0
        for score in reversed(row):
            if score >= 0.3 * peak:
                break
            weak += 1
        if weak < 3:
            continue
        keep = max(round(frames * (10 - weak) / 10), round(0.6 * needed), round(1.5 * fps))
        if keep > frames * 0.8 or median(row[: 10 - weak]) < 0.7 * peak:
            continue
        return (frames - keep, frames) if flipped else (0, keep)
    return None


def visibility(client: QwenRerankerClient, term: str, frames: list[np.ndarray]) -> list[float]:
    return client.rerank(
        {"text": term}, [document(frames[int((i + 0.5) * len(frames) / 10)]) for i in range(10)]
    )


def relevance(
    client: QwenRerankerClient, spoken: str, first: list[np.ndarray], second: list[np.ndarray]
) -> Relevance:
    a, b = client.rerank({"text": spoken[:480]}, [strip(first), strip(second)])
    return Relevance(first=a, second=b)


def without_titles(
    frames: list[np.ndarray], score: Composition, span: tuple[float, float]
) -> list[np.ndarray]:
    """Hide added text in the critic's copy only, including the animated entrance."""
    start, end = span
    labels = [
        x
        for x in score.layers
        if x.kind == "text" and x.start < end * score.fps and x.end > start * score.fps
    ]
    result = []
    for i, frame in enumerate(frames):
        t = (start + (end - start) * i / len(frames)) * score.fps
        h, w = frame.shape[:2]
        image = frame.copy()
        for layer in labels:
            if not layer.start <= round(t, 5) < layer.end:
                continue
            rects = (layer.rect, layer.to_rect or layer.rect)
            x1 = max(0, int(min(x for x, _, _, _ in rects) * w) - 1)
            y1 = max(0, int(min(y for _, y, _, _ in rects) * h) - 1)
            x2 = int(max(x + width for x, _, width, _ in rects) * w) + 2
            y2 = int(max(y + height for _, y, _, height in rects) * h) + 2
            image[y1:y2, x1:x2] = 24
        result.append(image)
    return result
