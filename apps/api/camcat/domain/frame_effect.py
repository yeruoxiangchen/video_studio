"""Typed, clip-relative operations on the project frame grid."""

import math
from typing import Annotated, Literal, Self

from pydantic import Field, field_validator, model_validator

from camcat.domain.pixel_code import parse_effect
from camcat.domain.project import StrictModel

Shot = Annotated[int, Field(ge=1, le=256, strict=True)]
Frame = Annotated[int, Field(ge=1, le=20_736_000, strict=True)]
Time = Annotated[float, Field(ge=0, le=86400, allow_inf_nan=False)]
Fraction = Annotated[float, Field(ge=0, le=1, allow_inf_nan=False)]
Size = Annotated[float, Field(gt=0, le=1, allow_inf_nan=False)]
Magnification = Annotated[float, Field(ge=1, le=8, allow_inf_nan=False)]
Detail = Annotated[float, Field(ge=0.05, le=0.95, allow_inf_nan=False)]
Strength = Annotated[int, Field(ge=2, le=96, strict=True)]


class Window(StrictModel):
    shot: Shot
    first_frame: Frame | None = None
    last_frame: Frame | None = None
    start_s: Time | None = None
    end_s: Time | None = None

    @model_validator(mode="after")
    def validate_window(self) -> Self:
        if self.start_s is not None or self.end_s is not None:
            if self.first_frame is not None or self.last_frame is not None:
                raise ValueError("帧号和秒数请只选一种。")
            if self.start_s is None or self.end_s is None or self.end_s <= self.start_s:
                raise ValueError("请给出完整的起止秒数，结束时间须晚于开始。")
        if self.last_frame is not None and (
            self.first_frame is None or self.last_frame < self.first_frame
        ):
            raise ValueError("请从第 1 帧开始计数，末帧不得早于首帧。")
        return self

    def bounds(self, count: int, fps: float) -> tuple[int, int]:
        """Convert inclusive user frame numbers or [start_s,end_s) to [i,j)."""
        if self.first_frame is not None:
            start, stop = self.first_frame - 1, self.last_frame or self.first_frame
        elif self.start_s is not None and self.end_s is not None:
            start = math.ceil(self.start_s * fps - 1e-7)
            stop = math.ceil(self.end_s * fps - 1e-7)
        else:
            start, stop = 0, count
        if not 0 <= start < stop <= count:
            raise ValueError(f"镜头 {self.shot} 的效果超出 1–{count} 帧或未覆盖任何一帧。")
        return start, stop


class Look(Window):
    tool: Literal[
        "mono",
        "invert",
        "sepia",
        "mirror",
        "flip",
        "vintage",
        "sharpen",
        "denoise",
        "vignette",
        "freeze",
        "reverse",
        "background_blur",
        "background_gray",
    ]


class Grade(Window):
    tool: Literal["grade"]
    target_luma: Detail | None = None
    gain: float = Field(default=1, ge=0, le=3, allow_inf_nan=False)
    contrast: float = Field(default=1, ge=0, le=3, allow_inf_nan=False)
    saturation: float = Field(default=1, ge=0, le=3, allow_inf_nan=False)
    gamma: float = Field(default=1, ge=0.1, le=4, allow_inf_nan=False)


class Box(Window):
    x: Fraction = 0
    y: Fraction = 0
    w: Size = 1
    h: Size = 1
    to_x: Fraction | None = None
    to_y: Fraction | None = None

    @model_validator(mode="after")
    def inside(self) -> Self:
        if max(self.x, self.to_x or 0) + self.w > 1 or max(self.y, self.to_y or 0) + self.h > 1:
            raise ValueError("起点和终点的矩形都须在画面范围内。")
        return self


class Region(Box):
    tool: Literal["blur", "mosaic"]
    strength: Strength = 16
    target_detail: Detail | None = None


class Tracked(Window):
    """One subject, described in words or selected on the first active frame."""

    tool: Literal["track_matte", "track_mosaic", "track_blur", "track_pop", "track_focus"]
    target: str | None = Field(default=None, min_length=1, max_length=120)
    pick: Literal["best", "left", "right", "largest"] = "best"
    x: Fraction | None = None
    y: Fraction | None = None
    w: Size | None = None
    h: Size | None = None
    strength: Strength | None = None
    target_detail: Detail | None = None
    pad: int = Field(default=0, ge=0, le=48, strict=True)

    @model_validator(mode="after")
    def validate_seed(self) -> Self:
        coords = self.x, self.y, self.w, self.h
        if self.target is not None:
            if not self.target.strip() or any(v is not None for v in coords):
                raise ValueError("目标英文短语和起始框二选一。")
        elif (
            self.x is None
            or self.y is None
            or self.w is None
            or self.h is None
            or self.x + self.w > 1
            or self.y + self.h > 1
            or self.pick != "best"
        ):
            raise ValueError("请描述目标，或给出指定区间第一帧内的完整 x,y,w,h 比例。")
        if self.tool in {"track_matte", "track_pop"} and (
            self.strength is not None or self.target_detail is not None
        ):
            raise ValueError("黑白遮罩与保留主体颜色无需强度参数。")
        return self


def goal(op: Window) -> float | None:
    if isinstance(op, Grade):
        return op.target_luma
    if (
        isinstance(op, Tracked)
        and op.tool in {"track_blur", "track_mosaic", "track_focus"}
        and op.strength is None
        and op.target_detail is None
    ):
        return 0.45
    return op.target_detail if isinstance(op, (Region, Tracked)) else None


class Zoom(Window):
    tool: Literal["zoom"]
    start_zoom: Magnification = 1
    end_zoom: Magnification
    x: Fraction = 0.5
    y: Fraction = 0.5


class Rotate(Window):
    tool: Literal["rotate"]
    degrees: float = Field(ge=-720, le=720, allow_inf_nan=False)
    end_degrees: float | None = Field(default=None, ge=-720, le=720, allow_inf_nan=False)


class Layer(Box):
    tool: Literal["pip", "chroma_key", "background_replace"]
    source_shot: Shot
    opacity: Size = 1
    key: str = Field(default="#00ff00", pattern=r"^#[0-9a-fA-F]{6}$")
    similarity: float = Field(default=0.16, ge=0.01, le=0.8, allow_inf_nan=False)

    @model_validator(mode="after")
    def different_shots(self) -> Self:
        if self.source_shot == self.shot:
            raise ValueError("图层素材与主画面不能是同一个镜头。")
        if self.tool == "background_replace" and (self.w != 1 or self.h != 1 or self.opacity != 1):
            raise ValueError("替换背景使用完整画布和不透明背景。")
        return self


class Speed(Window):
    tool: Literal["speed"]
    rate: float = Field(ge=0.25, le=4, allow_inf_nan=False)


class AudioGain(Window):
    tool: Literal["audio_gain"]
    db: float = Field(ge=-96, le=12, allow_inf_nan=False)


class PythonEffect(Window):
    tool: Literal["python_fx"]
    code: str = Field(min_length=1, max_length=4096)

    @field_validator("code")
    @classmethod
    def valid_code(cls, value: str) -> str:
        parse_effect(value)
        return value


FrameAction = (
    Look | Grade | Region | Tracked | Zoom | Rotate | Layer | Speed | AudioGain | PythonEffect
)

FRAME_TOOLS = """以下是逐帧工具，所有工具必填 shot (1 起)。
可选 first_frame/last_frame（含末帧，只填 first_frame 就是单帧），
或 start_s 和 end_s（镜头内秒，左闭右开），全段省略范围。范围按本轮剪切后、变速前计算。
“第 1 秒到第 2 秒”使用 start_s=1,end_s=2，秒数直接照抄，不能减一。
mono 黑白，invert 反色，sepia 褐色，vintage 复古，mirror 左右镜像，flip 上下翻转，
sharpen 锐化，denoise 降噪，
vignette 暗角，freeze 定格画面保留原声，reverse 音画倒放，
background_gray 仅背景黑白，background_blur 仅背景虚化。
grade(gain=1,contrast=1,saturation=1,gamma=1) 亮度/对比度/饱和度/伽马倍数，audio_gain(db) 分贝。
blur 或 mosaic 可选 strength 整数2–96，区域 x,y,w,h 为左上角与宽高比例 0–1，
默认全屏，可加 to_x,to_y 线性移动。居中使用 x=(1-w)/2,y=(1-h)/2。
跟踪真实物体请用 track_mosaic 打码，track_blur 模糊目标，track_pop 保留目标原色其余黑白，
track_focus 保留主体清晰虚化背景，track_matte 输出白色目标与黑色背景的分割遮罩。
跟踪必填 target 英文短语如 'person in a red shirt'，可选 pick='left'/'right'/'largest'。
仅用户明确指定起始框时才用 x,y,w,h 代替 target。每镜头最多一个跟踪操作，排在其他画面处理前。
跟踪模糊和打码默认省略 strength 让成片反馈自动调强度，指定 strength 时固定。
用户要求自动调整时，模糊/马赛克可给 target_detail=0.45（最大细节保留比），
grade 可给 target_luma 指定目标平均亮度比例，范围均为 0.05 至 0.95。
同时指定时间、位置和强度时，将这些参数全部写在同一次 edit 中。
zoom(end_zoom, start_zoom=1, x=0.5, y=0.5) 推拉中心与倍率 1–8。
rotate(degrees, end_degrees 可选) 顺时针度数。
pip(source_shot,x,y,w,h) 画中画，chroma_key(source_shot,key='#00ff00',similarity=0.16) 绿幕抠像，
background_replace(source_shot) 替换人物背景，图层镜头只作素材，不再串接。
speed(rate) 音画同步变速 0.25–4。
逐帧效果在原生滤镜前应用，变速/倒放/定格每镜头最多一个，最后应用。"""
