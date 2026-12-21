"""Typed, shot-relative observations. Only the server binds them to media."""

from typing import Literal, Self

from pydantic import Field, model_validator

from camcat.domain.project import StrictModel

LocalTool = Literal[
    "lightning",
    "flash",
    "brighten",
    "darken",
    "monochrome",
    "increase_saturation",
    "reduce_saturation",
]


class EffectLocation(StrictModel):
    x_percent: int = Field(default=50, ge=0, le=100)
    y_percent: int = Field(default=30, ge=0, le=100)
    size_percent: int = Field(default=45, ge=5, le=100)


class ShotEffect(EffectLocation):
    tool: LocalTool
    start_us: int = Field(ge=0)
    end_us: int = Field(gt=0)

    @model_validator(mode="after")
    def ordered(self) -> Self:
        if self.end_us <= self.start_us:
            raise ValueError("empty source interval")
        return self


class RepairObservation(EffectLocation):
    tool: LocalTool | Literal["new_take"]
    shot: int = Field(ge=1)
    start_ms: int = Field(ge=0)
    end_ms: int = Field(gt=0)
    evidence: str = Field(min_length=1, max_length=500)

    @model_validator(mode="after")
    def ordered(self) -> Self:
        if self.end_ms <= self.start_ms:
            raise ValueError("empty observed interval")
        return self

    def bind(
        self, *, source_start_us: int, duration_us: int, timeline_duration_us: int | None = None
    ) -> ShotEffect:
        visible_us = duration_us if timeline_duration_us is None else timeline_duration_us
        if self.tool == "new_take" or visible_us <= 0 or self.end_ms * 1000 > visible_us:
            raise ValueError("observation cannot be applied within this shot")
        return ShotEffect(
            tool=self.tool,
            start_us=source_start_us + self.start_ms * 1000 * duration_us // visible_us,
            end_us=source_start_us + self.end_ms * 1000 * duration_us // visible_us,
            x_percent=self.x_percent,
            y_percent=self.y_percent,
            size_percent=self.size_percent,
        )


class RepairDecision(StrictModel):
    action: Literal["apply_local", "new_take", "ask_user"]
    reason: str = Field(min_length=1, max_length=400)


class ExistingShotRequest(StrictModel):
    """Small routing decision scoped to the actual shots in the current timeline."""

    modify_picture: bool
    shot: int = Field(ge=1)
