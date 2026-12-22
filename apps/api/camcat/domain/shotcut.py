"""Only these typed operations can reach the external Shotcut process."""

from typing import Annotated, Literal, Self

from pydantic import Field, model_validator

from camcat.domain.frame_effect import FrameAction, Layer, Tracked, Window, goal
from camcat.domain.project import StrictModel

Index = Annotated[int, Field(ge=1, le=256)]
Seconds = Annotated[float, Field(ge=0, le=86400, allow_inf_nan=False)]
Length = Annotated[float, Field(gt=0, le=86400, allow_inf_nan=False)]
Margin = Annotated[int, Field(ge=0, le=7680)]


class Range(StrictModel):
    tool: str
    start_s: Seconds
    end_s: Length

    @model_validator(mode="after")
    def valid_range(self) -> Self:
        if self.end_s <= self.start_s:
            raise ValueError("结束时间必须晚于开始时间。")
        return self


class Trim(Range):
    tool: Literal["trim_clip"]
    shot: Index


class Drop(Range):
    tool: Literal["remove_segment"]


class Split(StrictModel):
    tool: Literal["split_clip"]
    shot: Index
    at_s: Length


class Remove(StrictModel):
    tool: Literal["remove_clip"]
    shot: Index


class Move(StrictModel):
    tool: Literal["move_clip"]
    shot: Index
    position: Index


class Blend(StrictModel):
    tool: Literal["set_transition"]
    shot: Index
    duration_s: Length


class Fade(StrictModel):
    tool: Literal["fadeInBrightness", "fadeOutBrightness", "fadeInAudio", "fadeOutAudio"]
    shot: Index
    duration_s: Length


class Brightness(StrictModel):
    tool: Literal["brightness"]
    shot: Index
    level: float = Field(ge=0, le=2, allow_inf_nan=False)


class Gain(StrictModel):
    tool: Literal["volume"]
    shot: Index
    level: float = Field(ge=-60, le=12, allow_inf_nan=False)


class Crop(StrictModel):
    tool: Literal["crop"]
    shot: Index
    left: Margin
    top: Margin
    right: Margin
    bottom: Margin


class Title(Range):
    tool: Literal["title"]
    text: str = Field(min_length=1, max_length=256)


Action = Annotated[
    Trim
    | Drop
    | Split
    | Remove
    | Move
    | Blend
    | Fade
    | Brightness
    | Gain
    | Crop
    | Title
    | FrameAction,
    Field(discriminator="tool"),
]


class Plan(StrictModel):
    actions: list[Action] = Field(max_length=32)

    @model_validator(mode="after")
    def validate_order(self) -> Self:
        # The server anchors titles to the current timeline clock and transitions
        # to adjacent producers. Later structural edits can invalidate either.
        anchored = False
        titled = False
        donors = {a.source_shot for a in self.actions if isinstance(a, Layer)}
        retimed: set[int] = set()
        pictured: set[int] = set()
        adjusted: set[int] = set()
        for action in self.actions:
            if (
                isinstance(action, (Window, Blend, Fade, Brightness, Gain, Crop))
                and action.shot in donors
            ):
                raise ValueError("图层素材不能同时作为主画面处理。")
            if isinstance(action, Window):
                anchored = True
                if (isinstance(action, Tracked) or action.tool.startswith("background_")) and (
                    action.shot in pictured
                ):
                    raise ValueError("同一镜头只能有一个分割操作，并须放在逐帧效果的第一步。")
                pictured.add(action.shot)
                if goal(action) is not None:
                    if action.shot in adjusted:
                        raise ValueError("同一镜头每次只能自动调整一个参数。")
                    adjusted.add(action.shot)
                if action.tool in ("speed", "reverse", "freeze"):
                    if action.shot in retimed:
                        raise ValueError("一个镜头只允许一次变速、倒放或定格。")
                    retimed.add(action.shot)
            if isinstance(action, (Title, Blend)):
                if titled and isinstance(action, Blend):
                    raise ValueError("请先添加转场，再按成片时间添加标题。")
                anchored = True
                titled |= isinstance(action, Title)
            elif anchored and isinstance(action, (Trim, Drop, Split, Remove, Move)):
                raise ValueError("请先剪切或重排，再添加效果、转场和标题。")
        return self


class CodeRevision(StrictModel):
    """A receipt for a reviewed cut. Saved source is never executed on reload."""

    source: str = Field(min_length=1, max_length=8192)
    backend: Literal["shotcut", "remotion"]
    effects: Plan
    timeline_hash: str = Field(pattern=r"^[a-f0-9]{64}$")
    feedback: list[str] = Field(max_length=5)
    attempts: int = Field(ge=1, le=5)
    shotcut_calls: list[str] = Field(default_factory=list, max_length=64)
