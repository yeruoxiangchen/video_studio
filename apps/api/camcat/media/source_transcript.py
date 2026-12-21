"""Project timed ASR from the original audio onto retrieval windows."""

from __future__ import annotations

import math
from collections.abc import Iterable
from typing import Any

from camcat.media.segmentation import SegmentBoundary

TRANSCRIPTION_CHUNK_SECONDS = 30


def timed_transcript(payload: dict[str, Any]) -> bool:
    return isinstance(payload.get("segments"), list) or isinstance(payload.get("words"), list)


def _bounds(item: dict[str, Any]) -> tuple[float, float] | None:
    try:
        start, end = float(item["start"]), float(item["end"])
    except (KeyError, TypeError, ValueError):
        return None
    return (start, end) if math.isfinite(start + end) and 0 <= start <= end else None


def transcript_for_window(
    chunks: Iterable[tuple[float, dict[str, Any]]], window: SegmentBoundary
) -> dict[str, Any]:
    segments: list[dict[str, Any]] = []
    evidence: dict[str, Any] = {}
    for offset, payload in chunks:
        for name in ("model", "language", "language_probability", "normalization"):
            if name in payload:
                evidence.setdefault(name, payload[name])
        for cue in payload.get("segments") or payload.get("words") or []:
            if not isinstance(cue, dict):
                continue
            text = str(cue.get("text") or cue.get("word") or "").strip()
            bounds = _bounds(cue)
            if not text or bounds is None:
                continue
            start, end = (offset + t for t in bounds)
            if end <= window.start or start >= window.end:
                continue
            # Keep complete utterances verbatim. Split a crossing utterance only at
            # recorded word timestamps. A midpoint gives each word one primary owner.
            words = []
            for word in cue.get("words", []):
                if not isinstance(word, dict) or not word.get("word"):
                    continue
                times = _bounds(word)
                if times is None:
                    continue
                left, right = (offset + t for t in times)
                if window.start <= (left + right) / 2 < window.end:
                    words.append({**word, "start": left, "end": right})
            if start < window.start or end > window.end:
                if cue.get("words"):
                    if not words:
                        continue
                    text = "".join(str(word["word"]) for word in words).strip()
                    start, end = words[0]["start"], words[-1]["end"]
                elif not window.start <= (start + end) / 2 < window.end:
                    continue
            start = round(max(start, window.start) - window.start, 6)
            end = round(min(end, window.end) - window.start, 6)
            if text and end > start:
                segments.append(
                    {
                        "text": text,
                        "start": start,
                        "end": end,
                        "words": [
                            {
                                **word,
                                "start": round(max(word["start"], window.start) - window.start, 6),
                                "end": round(min(word["end"], window.end) - window.start, 6),
                            }
                            for word in words
                        ],
                    }
                )
    probabilities = [
        float(word["probability"])
        for cue in segments
        for word in cue["words"]
        if isinstance(word.get("probability"), (int, float)) and 0 <= word["probability"] <= 1
    ]
    if probabilities:
        low = sum(p < 0.6 for p in probabilities)
        evidence["quality"] = {
            "word_count": len(probabilities),
            "mean_word_probability": sum(probabilities) / len(probabilities),
            "low_confidence_word_count": low,
            "review_threshold": 0.6,
            "review_recommended": low > 0,
        }
    return {**evidence, "text": " ".join(cue["text"] for cue in segments), "segments": segments}
