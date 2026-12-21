"""Run-local visual observations bound to the actual cut and the worker's media lineage."""

from __future__ import annotations

import hashlib
import json
from typing import Any

from pydantic import ValidationError

from camcat.agent.shot_repair import ShotEffect
from camcat.agent.video_generation import ShotQuestion
from camcat.domain.project import MediaSourceRef, VideoSegment


class ShotObservationContext:
    def __init__(
        self,
        shots: list[tuple[MediaSourceRef, VideoSegment]],
        *,
        instruction: str,
        checks: list[str],
        questions: list[ShotQuestion],
        model: str,
        scope: str,
        requirement: str,
        canvas: dict[str, Any] | None = None,
    ) -> None:
        self.shots = shots
        layout = [
            s.model_dump(
                include={
                    "segment_id",
                    "timeline_start_us",
                    "timeline_duration_us",
                    "source_start_us",
                    "source_duration_us",
                    "speed",
                    "transform",
                }
            )
            for _, s in shots
        ]
        packet = [
            "blind-thirds-v1",
            scope,
            model,
            canvas,
            instruction,
            requirement,
            checks,
            [q.model_dump() for q in questions],
            layout,
        ]
        self.key = hashlib.sha256(json.dumps(packet, sort_keys=True).encode()).hexdigest()
        self.media = [[s.source_id, s.metadata.get("sha256")] for s, _ in shots]
        self.duration = sum(s.timeline_duration_us for _, s in shots)
        self.mode = "fresh"
        self.reused = False
        self.notes: list[dict[str, Any]] = []
        self.windows: list[dict[str, Any]] = []

    @property
    def snapshot(self) -> dict[str, Any]:
        return {
            "key": self.key,
            "media": self.media,
            "windows": self.windows,
            "answers": self.notes if self.mode != "unchanged_windows" else [],
        }

    @property
    def cacheable(self) -> bool:
        return bool(self.media) and all(
            isinstance(digest, str) and len(digest) == 64 for _, digest in self.media
        )

    def record(self, answers: list[dict[str, str]], opening: str, ending: str) -> None:
        self.notes = list(answers)
        third = self.duration // 3
        self.windows = [
            {"start_us": 0, "end_us": third, "observation": opening},
            {"start_us": self.duration - third, "end_us": self.duration, "observation": ending},
        ]

    def confirmation_window(self) -> tuple[float, float] | None:
        """Keep unobserved time and a margin at the ends of reused observations."""
        if self.mode != "unchanged_windows":
            return None
        start = max((w["end_us"] for w in self.windows if w["start_us"] == 0), default=0)
        end = min(
            (w["start_us"] for w in self.windows if w["end_us"] == self.duration),
            default=self.duration,
        )
        if not 0 <= start < end <= self.duration:
            return None
        start = max(0, start - 350_000)
        end = min(self.duration, end + 350_000)
        if self.duration - (end - start) < 500_000:
            return None
        return start / 1e6, end / 1e6

    def restore(
        self, prior: dict[str, Any], repair: dict[str, Any], registry: dict[str, MediaSourceRef]
    ) -> None:
        if not self.cacheable or self.key != prior.get("key") or repair.get("action") == "new_take":
            return
        old = prior.get("media", [])
        if len(old) != len(self.media):
            return
        changed = [i for i, media in enumerate(self.media) if media != old[i]]
        if not changed:
            self.windows = prior.get("windows", [])
            self.notes = prior.get("answers", []) or self.windows
            if self.notes:
                self.mode = "same_picture" if prior.get("answers") else "unchanged_windows"
            return
        if len(changed) != 1 or repair.get("action") != "apply_local":
            return
        i = changed[0]
        source, segment = self.shots[i]
        parent_id, digest = old[i]
        parent = registry.get(parent_id)
        job = source.metadata.get("repair_job_id")
        if (
            not job
            or not digest
            or parent is None
            or parent.metadata.get("sha256") != digest
            or source.metadata.get("derived_from") != parent_id
            or repair.get("job_id") != job
            or repair.get("source_id") != parent_id
            or repair.get("result_source_id") != source.source_id
            or repair.get("segment_id") != segment.segment_id
        ):
            return
        raw_effect = source.metadata.get("shot_effect")
        if not raw_effect:
            return
        try:
            effect = ShotEffect.model_validate(raw_effect)
        except ValidationError:
            return
        offset = sum(s.timeline_duration_us for _, s in self.shots[:i])
        lo = max(effect.start_us, segment.source_start_us)
        hi = min(effect.end_us, segment.source_start_us + segment.source_duration_us)
        start = offset + (lo - segment.source_start_us) / segment.speed
        end = offset + (hi - segment.source_start_us) / segment.speed
        self.windows = [
            w
            for w in prior.get("windows", [])
            if lo >= hi or w["end_us"] <= start or w["start_us"] >= end
        ]
        if self.windows:
            self.mode = "unchanged_windows"
            self.notes = list(self.windows)
