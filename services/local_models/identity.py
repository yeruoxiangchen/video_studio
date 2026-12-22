"""A shot-local, immutable DINOv2 reference independent of SAM's propagation memory."""

from dataclasses import dataclass
from typing import Literal

import cv2
import numpy as np


@dataclass(frozen=True)
class Evidence:
    support: float
    contrast: float
    point: tuple[float, float] | None

    @property
    def weak(self) -> bool:
        return self.support < 0.31 or self.contrast < 0.115

    @property
    def convincing(self) -> bool:
        return self.support >= 0.415 and self.contrast >= 0.24


@dataclass
class Incumbent:
    """A rejected identity needs a strong match to re-enter the output."""

    rejected: bool = False

    def usable(self, current: Evidence | None) -> bool:
        if current and current.convincing:
            self.rejected = False
        return current is not None and not self.rejected


def decide(
    current: Evidence | None, candidate: Evidence | None
) -> Literal["keep", "uncertain", "missing", "recover", "replace"]:
    """A nonempty replacement has to beat an existing mask on both tests."""
    if current is not None and not current.weak:
        return "keep"
    if candidate is not None and candidate.convincing:
        if current is None:
            return "recover"
        if (
            candidate.support - current.support >= 0.12
            and candidate.contrast - current.contrast >= 0.08
        ):
            return "replace"
    return "missing" if current is None else "uncertain"


def allow_switch(
    current: Evidence, old_crop: float, new_crop: float, area_ratio: float = 1
) -> bool:
    """Only override a visible subject on severe drift + a clearer close-up match."""
    return (
        current.support < 0.20
        and new_crop >= 0.30
        and new_crop - old_crop >= 0.05
        and 0.2 <= area_ratio <= 5
    )


def foreground(mask: np.ndarray, shape: tuple[int, int]) -> np.ndarray:
    heat = cv2.resize(mask.astype(np.float32), (shape[1], shape[0]), interpolation=cv2.INTER_AREA)
    return heat > heat.max() * 0.55


@dataclass(frozen=True)
class Signature:
    positive: np.ndarray
    negatives: np.ndarray
    localized: bool

    @classmethod
    def capture(cls, grid: np.ndarray, mask: np.ndarray):
        inside = foreground(mask, grid.shape[:2])
        if not inside.any():
            raise ValueError("No foreground in identity reference")
        outer = cv2.dilate(inside.astype(np.uint8), np.ones((3, 3), np.uint8))
        center = grid[inside].mean(axis=0)
        # A small bank of *other* appearances prevents the background and
        # neighbours in the initial frame from becoming replacement targets.
        # Under a 2 x 2 patch footprint, a high peak may only describe the
        # background of a tiny object. Keep SAM's track but abstain from clicks.
        footprint = np.count_nonzero(mask >= 128) * inside.size / mask.size
        return cls(
            center / max(1e-7, np.linalg.norm(center)), grid[outer == 0][::3].copy(), footprint >= 4
        )

    def compare(self, grid: np.ndarray, mask: np.ndarray) -> Evidence:
        h, w = grid.shape[:2]
        positive = grid @ self.positive
        if len(self.negatives):
            context = (grid.reshape(h * w, -1) @ self.negatives.T).max(axis=1).reshape(h, w)
            diff = positive - 0.65 * context
        else:
            diff = positive
        inside = foreground(mask, (h, w))
        support = float(positive[inside].mean()) if inside.any() else 0.0
        contrast = float(np.percentile(diff[inside], 75)) if inside.any() else 0.0
        point = None
        y, x = np.unravel_index(diff.argmax(), diff.shape)
        peak = diff[y, x]
        if self.localized and len(self.negatives) and peak >= 0.305 and positive[y, x] >= 0.43:
            # Do not choose between equally strong but spatially separate matches.
            _, parts = cv2.connectedComponents((diff >= peak * 0.70).astype(np.uint8))
            rival = diff[parts != parts[y, x]]
            if not rival.size or peak - rival.max() > 0.035:
                point = (float(x + 0.5) * mask.shape[1] / w, float(y + 0.5) * mask.shape[0] / h)
        return Evidence(support, contrast, point)
