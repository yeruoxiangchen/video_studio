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


# OpenCV hue bins, with a tolerance for lighting and compression. Only reject
# strong contradictory evidence. A grey crop is not evidence for another color.
_HUES = {
    "red": (0, 11),
    "orange": (15, 12),
    "yellow": (30, 12),
    "green": (65, 26),
    "blue": (112, 22),
    "purple": (144, 18),
    "pink": (164, 16),
}


def detection_label(phrase: str) -> str:
    """Use person boxes for a person in a garment, keeping the full phrase for SigLIP."""
    person = r"(?:person|customer|worker|man|woman|pedestrian|shopper)"
    item = r"(?:jacket|coat|shirt|t-shirt|vest|sweater|hoodie|top|dress)"
    desc = r"(?:(?:light|dark|bright) )?(?:" + "|".join(_HUES) + r") (?:safety )?" + item
    if re.fullmatch(
        rf"(?:(?:a|the) )?(?:{person} (?:wearing|in) (?:an? )?{desc}|{desc} {person})", phrase, re.I
    ):
        return "person"
    return phrase


def clothing_conflict(phrase: str, rgb: np.ndarray) -> bool:
    """A brightly colored torso can contradict an otherwise plausible first detection."""
    import cv2

    text = phrase.casefold()
    colors = re.findall(r"\b(" + "|".join(_HUES) + r")\b", text)
    if len(colors) != 1 or not re.search(
        rf"\b{colors[0]} (?:safety |winter |long |short )?"
        r"(?:shirt|t-shirt|jacket|vest|coat|hoodie|sweater|top|dress)\b",
        text,
    ):
        return False
    h, w = rgb.shape[:2]
    if min(h, w) < 15:
        return False
    patch = rgb[h // 5 : 3 * h // 5, w // 5 : 4 * w // 5]
    hue, sat, val = cv2.split(cv2.cvtColor(patch, cv2.COLOR_RGB2HSV))
    visible = (sat >= 65) & (val >= 48)
    if visible.mean() < 0.22:
        return False
    center, tolerance = _HUES[colors[0]]
    delta = np.abs(hue[visible].astype(np.int16) - center)
    return bool((np.minimum(delta, 180 - delta) <= tolerance).mean() < 0.08)


def same_entry(previous: np.ndarray, candidate: np.ndarray, rgb: np.ndarray, phrase: str) -> bool:
    """Only continue across a visible, overlapping and color-compatible entry."""
    import cv2

    a, b = previous >= 128, candidate >= 128
    area = int(b.sum())
    if area < 16 or not 0.4 * a.sum() <= area <= 1.9 * a.sum():
        return False
    if (a & b).sum() < 0.45 * min(a.sum(), area):
        return False
    x, y, w, h = cv2.boundingRect(b.astype(np.uint8))
    return not clothing_conflict(phrase, rgb[y : y + h, x : x + w])


def entry_history(fps: float, height: int, width: int) -> int:
    """Reserve space for each RGB image and its 8-bit matte, up to three seconds."""
    return min(round(3 * fps), (192 << 20) // (4 * height * width))
