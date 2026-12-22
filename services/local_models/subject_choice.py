"""Fuse text/crop evidence without changing a spatial cue into a re-identification rule."""

import re

import numpy as np


def grounding_phrase(phrase: str) -> str:
    """Recall people by clothing. Leave transient gestures for crop and video review."""
    head = re.match(
        r"^((?:(?:a|the) )?(?:woman|man|person|worker|child|boy|girl) (?:in|wearing) "
        r"[^,]*?\b(?:shirt|t-shirt|top|hoodie|sweater|coat|jacket|hat|vest|dress|clothes|uniform))"
        r",?\s+(?:(?:(?:who|that) )?(?:is )?[a-z]+ing\b"
        r"|with (?:his |her |their )?(?:hands?|arms?) (?:raised|up|folded|crossed)\b)",
        phrase.strip(),
        re.I,
    )
    return head[1] if head else phrase


def subject_extent(phrase: str, boxes: np.ndarray, scores: np.ndarray, chosen: int) -> int:
    """An attribute may select the person while the requested extent is the whole person."""
    if not re.match(
        r"^(?:(?:a|the) )?(?:woman|man|person|worker|child|boy|girl) (?:in|wearing) ",
        phrase.strip(),
        re.I,
    ):
        return chosen
    x, y, r, b = boxes[chosen]
    w, h = r - x, b - y
    widths = boxes[:, 2] - boxes[:, 0]
    heights = boxes[:, 3] - boxes[:, 1]
    shared = np.minimum(boxes[:, 2:], [r, b]) - np.maximum(boxes[:, :2], [x, y])
    # A shirt and torso have nearly the same horizontal span. Reject groups
    # enclosing multiple people, and partially overlapping bystanders.
    enclosing = (
        (scores >= scores[chosen] + 0.12)
        & (shared.clip(min=0).prod(axis=1) >= w * h * 0.90)
        & (heights >= h * 1.35)
        & (heights <= h * 3.5)
        & (widths <= w * 1.55)
    )
    ids = np.flatnonzero(enclosing)
    return int(ids[0]) if ids.size == 1 else chosen


def choose(
    boxes: np.ndarray,
    scores: np.ndarray,
    logits: np.ndarray,
    pick: str,
    similarities: np.ndarray | None,
) -> int | None:
    if scores.size == 0 or scores.max() < 0.23:
        return None
    # SigLIP raw logits are not detector probabilities. Use a capped preference
    # among proposals. On an empty opening shot even the top DINO box may be
    # a shelf, or the right class wearing the wrong clothes.
    rank = scores + 0.85 / (1 + np.exp(-np.clip(logits + 4, -40, 40)))
    area = (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])
    allowed = (area >= 16) & (scores >= max(0.14, float(scores.max()) - 0.32))
    if similarities is not None:
        allowed &= (similarities >= 0.73) & ((scores >= 0.44) | (logits >= -7))
        rank += 2.0 * similarities
        ids = np.flatnonzero(allowed)
        if len(ids) > 1:
            top = np.sort(rank[ids])
            if top[-1] - top[-2] < 0.15:
                return None
    elif pick != "best":
        allowed &= rank >= rank.max() - 0.24
        centers = boxes[:, 0] + boxes[:, 2]
        rank = {"left": -centers, "right": centers, "largest": area}[pick]
    ids = np.flatnonzero(allowed)
    if not ids.size:
        return None
    best = int(ids[rank[ids].argmax()])
    # Wait for the subject to enter. The threshold is specific to the pinned
    # SigLIP checkpoint and prompt templates. Re-detection has a reference crop.
    if similarities is None and logits[best] < -7:
        return None
    return best
