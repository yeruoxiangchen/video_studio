"""An editable, frame-indexed score. Generate both the render and EDL from this model."""

from __future__ import annotations

from pathlib import Path
from typing import Annotated, Any, Literal, Self

from camcat.domain.project import StrictModel
from pydantic import Field, FiniteFloat, model_validator

Rect = tuple[FiniteFloat, FiniteFloat, FiniteFloat, FiniteFloat]
Seconds = Annotated[FiniteFloat, Field(ge=0)]
Color = Annotated[str, Field(pattern=r"^#[0-9A-Fa-f]{6}$")]


def _relative(name: str) -> None:
    if Path(name).is_absolute() or ".." in Path(name).parts or any(c in name for c in "\\?#:%\x00"):
        raise ValueError("素材引用必须是根目录内的相对路径。")


class Span(StrictModel):
    id: str = Field(pattern=r"^[\w-]{1,64}$")
    start: int = Field(ge=0)
    end: int = Field(gt=0)

    def times(self, fps: int) -> dict[str, Any]:
        return dict(
            id=self.id, track=self.id, record_in_s=self.start / fps, record_out_s=self.end / fps
        )


class Layer(Span):
    """Stack in list order. Motion endpoints describe the first and last visible frames."""

    kind: Literal["fill", "picture", "graphic", "text"]
    source: str | None = None
    offset: Seconds = 0
    playback_rate: FiniteFloat = Field(default=1, ge=0.1, le=4)
    rect: Rect = (0, 0, 1, 1)
    to_rect: Rect | None = None
    fit: Literal["contain", "cover", "ambient"] = "cover"
    angle: FiniteFloat = 0
    to_angle: FiniteFloat | None = None
    opacity: FiniteFloat = Field(default=1, ge=0, le=1)
    color: Color = "#111111"
    text: str = Field(default="", max_length=500)
    font: str | None = None
    size: int = Field(default=80, ge=1, le=2000)
    counter_from: int | None = None
    count_frames: int = Field(default=0, ge=0)
    description: str = Field(default="", max_length=600)
    models: list[str] = Field(default_factory=list, max_length=8)
    invert: bool = False
    blur: int = Field(default=0, ge=0, le=80)

    @model_validator(mode="after")
    def check_fields(self) -> Self:
        for rect in [self.rect, self.to_rect]:
            if rect and (min(rect[2:]) <= 0 or max(map(abs, rect)) > 32):
                raise ValueError("画面尺寸必须为正且在画布范围附近。")
        if bool(self.source) != (self.kind in ("picture", "graphic")):
            raise ValueError("图片、视频和预渲染图层必须提供文件。")
        if self.playback_rate != 1 and (
            not self.source or Path(self.source).suffix.lower() not in {".mp4", ".webm", ".mov"}
        ):
            raise ValueError("变速画面只支持视频。")
        if self.kind == "text" and not self.text.strip():
            raise ValueError("字幕不能为空。")
        if self.font and self.kind != "text":
            raise ValueError("仅文字层可指定字体。")
        if self.models and self.kind != "graphic":
            raise ValueError("模型来源仅用于预渲染图层。")
        if self.counter_from is not None:
            if self.kind != "text" or not 1 <= self.count_frames < self.end - self.start:
                raise ValueError("计数器需在文字层结束前到达目标。")
            self.counter_value()
        return self

    def counter_value(self) -> int:
        return int(self.text.removeprefix("$").replace(",", ""))

    def layout(self, fps: int) -> dict[str, Any]:
        layout: dict[str, Any] = dict(fit=self.fit, rect=list(self.rect), opacity=self.opacity)
        if self.fit == "ambient":
            layout.update(fit="contain", backdrop="blurred")
        if self.to_rect or self.to_angle is not None or self.angle:
            layout["keyframes"] = [
                dict(t=self.start / fps, rect=list(self.rect), rotation_deg=self.angle),
                dict(
                    t=(self.end - 1) / fps,
                    rect=list(self.to_rect or self.rect),
                    rotation_deg=self.to_angle if self.to_angle is not None else self.angle,
                ),
            ]
        return layout


class Sound(Span):
    role: Literal["voice", "music", "sfx", "ambience"]
    source: str = Field(min_length=1)
    offset: Seconds = 0
    speed: FiniteFloat = Field(default=1, ge=0.5, le=2)
    gain_db: FiniteFloat = Field(default=0, ge=-96, le=18)
    fade_in: Seconds = 0
    fade_out: Seconds = 0


class Composition(StrictModel):
    renderer: Literal["remotion", "shots"] = "remotion"
    width: int = Field(ge=16, le=4096, multiple_of=2)
    height: int = Field(ge=16, le=4096, multiple_of=2)
    frames: int = Field(gt=0, le=216000)
    fps: int = Field(ge=1, le=120)
    layers: list[Layer] = Field(min_length=1, max_length=1024)
    audio: list[Sound] = Field(min_length=1, max_length=128)

    @model_validator(mode="after")
    def validate_tracks(self) -> Self:
        seen = set()
        items: list[Layer | Sound] = [*self.layers, *self.audio]
        for item in items:
            if item.id in seen or not item.start < item.end <= self.frames:
                raise ValueError(f"{item.id} 标识重复或帧区间无效。")
            seen.add(item.id)
            if item.source:
                _relative(item.source)
            if isinstance(item, Layer):
                position = item.offset * self.fps
                if abs(position - round(position)) > 1e-6:
                    raise ValueError(f"{item.id} 的视频入点必须对齐到帧。")
                for name in [item.font, *item.models]:
                    if name:
                        _relative(name)
            elif item.fade_in + item.fade_out > (item.end - item.start) / self.fps:
                raise ValueError("淡入和淡出超出音频片段长度。")
        return self

    def assets(self, root: Path) -> dict[str, Path]:
        from camcat.rendering.fingerprint import probe_json

        root = root.resolve(strict=True)
        assets: dict[str, Path] = {}
        durations: dict[str, float] = {}

        def add(name: str, extensions: set[str]) -> Path:
            p = (root / name).resolve()
            if not p.is_relative_to(root) or not p.is_file() or p.suffix.lower() not in extensions:
                raise ValueError(f"素材路径或格式无效，{name}")
            assets[name] = p
            return p

        items: list[Layer | Sound] = [*self.layers, *self.audio]
        for item in items:
            sound = isinstance(item, Sound)
            if isinstance(item, Layer):
                if item.font:
                    add(item.font, {".ttf", ".otf", ".woff2"})
                for model in item.models:
                    add(model, {".glb"})
            if not item.source:
                continue
            p = add(
                item.source,
                {".wav", ".mp3", ".flac", ".m4a"}
                if sound
                else {".mp4", ".webm", ".mov", ".png", ".jpg", ".jpeg", ".webp"},
            )
            if p.suffix.lower() in {".png", ".jpg", ".jpeg", ".webp"}:
                if item.offset:
                    raise ValueError("图片没有素材入点。")
                continue
            if item.source not in durations:
                meta = probe_json(p)
                kind = "audio" if sound else "video"
                stream = next((s for s in meta["streams"] if s["codec_type"] == kind), None)
                if not stream:
                    raise ValueError(f"{item.id} 缺少 {kind} 轨道。")
                durations[item.source] = float(stream.get("duration", meta["format"]["duration"]))
            speed = item.speed if isinstance(item, Sound) else item.playback_rate
            if (
                item.offset + (item.end - item.start) * speed / self.fps
                > durations[item.source] + 0.0001
            ):
                raise ValueError(f"{item.id} 超出可用素材时长。")
        return assets

    def edl(self) -> dict[str, Any]:
        fps = self.fps
        data: dict[str, Any] = {
            "schema": "avbp-edl/1.0",
            "timeline": dict(
                width=self.width,
                height=self.height,
                fps=fps,
                duration_s=self.frames / fps,
                render_file="final.mp4",
                tool="VideoStudio / Remotion / FFmpeg",
            ),
            "tracks": [],
            "audio_items": [],
            "video_items": [],
            "text_items": [],
            "graphic_items": [],
            "effects": [],
            "transitions": [],
        }
        for layer in self.layers:
            group = {"text": "text", "fill": "graphic", "graphic": "graphic", "picture": "video"}[
                layer.kind
            ]
            data["tracks"].append(
                dict(id=layer.id, kind="graphics" if group == "graphic" else group)
            )
            details = layer.times(fps)
            details.update(layout=layer.layout(fps))
            if group == "text":
                details.update(
                    text=layer.text,
                    color=layer.color,
                    role="caption",
                    font=dict(
                        family=Path(layer.font).stem if layer.font else "sans-serif",
                        size_px=layer.size,
                    ),
                )
                if layer.counter_from is not None:
                    details.update(
                        role="number",
                        counter={
                            "from": layer.counter_from,
                            "to": layer.counter_value(),
                            "duration_s": layer.count_frames / fps,
                            "format": layer.text,
                        },
                    )
            elif group == "graphic":
                details.update(
                    kind="solid" if layer.kind == "fill" else "render",
                    description=layer.description or layer.color,
                )
                if layer.models:
                    details.update(models=layer.models)
            else:
                details.update(
                    source=layer.source,
                    source_in_s=layer.offset,
                    source_out_s=layer.offset
                    + (layer.end - layer.start) * layer.playback_rate / fps,
                    speed=layer.playback_rate,
                    role="full_frame" if layer.rect == (0, 0, 1, 1) else "overlay",
                )
            if group != "text" and layer.text:
                details.update(
                    text_content=layer.text,
                    text_spans=[
                        dict(
                            text=layer.text,
                            record_in_s=layer.start / fps,
                            record_out_s=layer.end / fps,
                        )
                    ],
                )
            for intent, value in (("invert", layer.invert), ("blur", layer.blur)):
                if value:
                    data["effects"].append(
                        dict(
                            target=layer.id,
                            intent=intent,
                            params={"value": value},
                            record_in_s=layer.start / fps,
                            record_out_s=layer.end / fps,
                        )
                    )
            data[group + "_items"].append(details)
        for sound in self.audio:
            data["tracks"].append(dict(id=sound.id, kind="audio"))
            data["audio_items"].append(
                dict(
                    **sound.times(fps),
                    source=sound.source,
                    role=sound.role,
                    source_in_s=sound.offset,
                    source_out_s=sound.offset + (sound.end - sound.start) * sound.speed / fps,
                    speed=sound.speed,
                    gain_db=sound.gain_db,
                    fade_in_s=sound.fade_in,
                    fade_out_s=sound.fade_out,
                )
            )
        return data
