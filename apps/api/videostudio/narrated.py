"""Gather word timing and visual evidence for a narrated film."""

from __future__ import annotations

import json
import math
import subprocess
from collections.abc import Callable
from pathlib import Path
from typing import Any, Literal, Self

from camcat.config import Settings
from camcat.domain.project import StrictModel
from camcat.rendering.fingerprint import probe_json
from camcat.services.providers import QwenAsrClient, QwenVisualAnalysisClient
from pydantic import Field, FiniteFloat, model_validator

from videostudio.composition import _relative

PREVIEW_SECONDS = 5
VIDEO = {".mov", ".mp4", ".webm"}
IMAGE = {".jpg", ".jpeg", ".png", ".webp"}
AUDIO = {".wav", ".mp3", ".m4a", ".flac"}
Progress = Callable[[float], None]


class Reel(StrictModel):
    brief: str = Field(min_length=1, max_length=12000)
    voice: str
    pictures: list[str] = Field(min_length=1, max_length=32)
    graphics: dict[str, list[str]] = Field(default_factory=dict)
    music: str | None = None
    sounds: list[str] = Field(default_factory=list, max_length=16)
    font: str | None = None
    duration: FiniteFloat | None = Field(default=None, ge=1, le=180)
    width: int = Field(default=1080, ge=320, le=1920, multiple_of=2)
    height: int = Field(default=1920, ge=320, le=1920, multiple_of=2)
    fps: Literal[24, 25, 30, 60] = 30

    @model_validator(mode="after")
    def validate_input(self) -> Self:
        groups = [(self.pictures, IMAGE | VIDEO), ([self.voice, *self.sounds], AUDIO)]
        if self.music:
            groups.append(([self.music], AUDIO))
        if self.font:
            groups.append(([self.font], {".ttf", ".otf", ".woff2"}))
        seen = set()
        if not self.brief.strip():
            raise ValueError("请输入创作要求。")
        for names, extensions in groups:
            for name in names:
                _relative(name)
                if (
                    str(Path(name)) != name
                    or name in seen
                    or Path(name).suffix.lower() not in extensions
                ):
                    raise ValueError("素材名称重复、路径不规范或类型不支持。")
                seen.add(name)
        for rendered, models in self.graphics.items():
            if rendered not in self.pictures or not 1 <= len(models) <= 8:
                raise ValueError("每个预渲染画面需要对应的素材和 1 至 8 个模型。")
            for model in models:
                _relative(model)
                if Path(model).suffix.lower() != ".glb":
                    raise ValueError("预渲染模型须为 GLB 文件。")
        return self


def resolve(root: Path, name: str) -> Path:
    _relative(name)
    root = root.resolve()
    path = (root / name).resolve()
    if not path.is_relative_to(root) or not path.is_file():
        raise ValueError("未找到项目内的素材。")
    return path


class Word(StrictModel):
    text: str
    at: FiniteFloat
    end: FiniteFloat


def words(packet: dict[str, Any], duration: float) -> list[Word]:
    timeline: list[Word] = []
    for segment in packet.get("segments") or [packet]:
        for w in segment.get("words") or [segment]:
            text = str(w.get("word", w.get("text", ""))).strip()
            if not text:
                continue
            start, end = float(w.get("start", -1)), float(w.get("end", -1))
            if not 0 <= start < duration or not start <= end <= duration + 0.2:
                raise ValueError("转录缺少可用时间戳。")
            if timeline and start < timeline[-1].at:
                raise ValueError("转录时间顺序无效。")
            timeline.append(Word(text=text, at=start, end=min(end, duration)))
    if not timeline:
        raise ValueError("未识别到旁白内容。")
    return timeline


class Description(StrictModel):
    description: str = Field(min_length=1, max_length=300)
    text: str = Field(max_length=256)


class Visual(Description):
    path: str
    width: int
    height: int
    seconds: float | None

    def can_fill(self, frames: int, fps: int) -> bool:
        return self.seconds is None or self.seconds / (frames / fps) >= 0.1


class Evidence(StrictModel):
    words: list[Word]
    duration: float
    visuals: list[Visual]
    sounds: dict[str, float]


def read_video[T: StrictModel](
    client: QwenVisualAnalysisClient, path: Path, model: type[T], prompt: str, limit: int
) -> T:
    with path.open("rb") as f:
        response = client.request(
            "POST",
            "/v1/analyze",
            data={
                "model": client.model,
                "prompt": prompt,
                "response_schema": json.dumps(model.model_json_schema(), ensure_ascii=False),
                "max_tokens": str(limit),
            },
            files={"video": ("preview.mp4", f, "video/mp4")},
        )
    return model.model_validate(response.get("analysis", response))


def length(path: Path, stream: str) -> float:
    meta = probe_json(path)
    track = next((s for s in meta["streams"] if s["codec_type"] == stream), None)
    if not track:
        raise ValueError("素材缺少所需的音视频轨道。")
    value = float(track.get("duration") or meta.get("format", {}).get("duration", 0))
    if not math.isfinite(value) or value <= 0:
        raise ValueError("无法读取素材时长。")
    return value


def describe(client: QwenVisualAnalysisClient, path: Path, name: str, preview: Path) -> Visual:
    stream = next((s for s in probe_json(path)["streams"] if s["codec_type"] == "video"), None)
    if not stream:
        raise ValueError("无法读取画面。")
    still = path.suffix.lower() in IMAGE
    seconds = None if still else length(path, "video")
    filters = (
        "scale=512:512:force_original_aspect_ratio=decrease,"
        "pad=512:512:(ow-iw)/2:(oh-ih)/2:color=gray,setsar=1"
    )
    # Only a short, silent proxy leaves the renderer. Never send the source path.
    subprocess.run(
        [
            "ffmpeg",
            "-v",
            "error",
            "-nostdin",
            "-y",
            "-threads",
            "2",
            "-protocol_whitelist",
            "file",
            *(["-loop", "1", "-framerate", "2"] if still else []),
            "-i",
            str(path),
            "-an",
            "-t",
            "2" if still else str(PREVIEW_SECONDS),
            "-vf",
            "fps=2," + filters,
            "-threads",
            "2",
            "-pix_fmt",
            "yuv420p",
            "-c:v",
            "libx264",
            str(preview),
        ],
        check=True,
        timeout=65,
    )
    seen = read_video(
        client,
        preview,
        Description,
        "In English, identify the main visible subject, its action, background, "
        "placement and colors in at most 24 words. "
        "Ignore gray padding. In text copy only clearly legible embedded titles or "
        "logos, else empty. Do not guess.",
        224,
    )
    return Visual(
        path=name,
        width=stream["width"],
        height=stream["height"],
        seconds=seconds,
        **seen.model_dump(),
    )


def inspect(
    reel: Reel, root: Path, work: Path, settings: Settings, progress: Progress = lambda _: None
) -> Evidence:
    voice = resolve(root, reel.voice)
    duration = length(voice, "audio")
    if duration > 180 or not 0.5 <= duration / (reel.duration or duration) <= 2:
        raise ValueError("旁白最长 180 秒，目标时长需在原时长的 0.5 到 2 倍之间。")
    for models in reel.graphics.values():
        for model in models:
            resolve(root, model)
    if reel.font:
        resolve(root, reel.font)
    sounds = {
        s: length(resolve(root, s), "audio")
        for s in reel.sounds + ([reel.music] if reel.music else [])
    }
    progress(0.05)
    timing = words(QwenAsrClient(settings).transcribe(voice), duration)
    progress(0.10)
    client = QwenVisualAnalysisClient(settings)
    pictures = []
    for index, name in enumerate(reel.pictures, 1):
        pictures.append(describe(client, resolve(root, name), name, work / "visual.mp4"))
        progress(0.1 + 0.28 * index / len(reel.pictures))
    return Evidence(words=timing, duration=duration, visuals=pictures, sounds=sounds)
