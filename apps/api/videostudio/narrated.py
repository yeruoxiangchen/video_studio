"""Gather word timing and visual evidence for a narrated film."""

from __future__ import annotations

import json
import math
import re
import subprocess
from collections.abc import Callable
from pathlib import Path
from typing import Any, Literal, Self

from camcat.config import Settings
from camcat.domain.project import StrictModel
from camcat.editing.text import instruction_clauses, negated_prefix
from camcat.rendering.fingerprint import probe_json
from camcat.services.providers import QwenAsrClient, QwenVisualAnalysisClient
from pydantic import Field, FiniteFloat, model_validator

from videostudio.composition import _relative
from videostudio.reel_scan import Profile, Window, preview_profile, scan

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
    duration: FiniteFloat | None = Field(default=None, ge=1, le=3600)
    width: int = Field(default=1080, ge=320, le=1920, multiple_of=2)
    height: int = Field(default=1920, ge=320, le=1920, multiple_of=2)
    fps: Literal[24, 25, 30, 60] = 30
    versions: Literal[1, 2, 3] = 3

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


def ordered_steps(r: Reel) -> bool:
    """A single source with an explicit request to preserve the order of events."""
    if len(r.pictures) != 1 or Path(r.pictures[0]).suffix.lower() not in VIDEO:
        return False
    ordered = False
    for clause, _ in instruction_clauses(r.brief):
        reverse = re.search(r"倒叙|倒序|逆序|reverse (?:chronological|source) order", clause, re.I)
        if reverse:
            if not negated_prefix(clause[: reverse.start()]):
                ordered = False
            continue
        match = re.search(
            r"chronological order|source order|step[ -]by[ -]step|"
            r"(?:按照?|遵循|保持)(?:原片|拍摄|时间|事件|操作|工序|步骤)(?:的)?(?:先后)?顺序|按步骤",
            clause,
            re.I,
        )
        if match:
            prefix = clause[: match.start()]
            ordered = not (negated_prefix(prefix) or re.search(r"不(?:再|用)?$|无需|避免", prefix))
    return ordered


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
    offset: FiniteFloat = Field(default=0, ge=0)
    profile: Profile | None = None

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


def describe(
    client: QwenVisualAnalysisClient,
    path: Path,
    name: str,
    preview: Path,
    window: Window | None = None,
) -> Visual:
    stream = next((s for s in probe_json(path)["streams"] if s["codec_type"] == "video"), None)
    if not stream:
        raise ValueError("无法读取画面。")
    still = path.suffix.lower() in IMAGE
    seconds = None if still else length(path, "video")
    if window:
        seconds = window.end - window.start
    filters = "scale=512:512:force_original_aspect_ratio=decrease:force_divisible_by=2,setsar=1"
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
            *(["-ss", str(window.start)] if window else []),
            "-i",
            str(path),
            "-an",
            "-t",
            "2" if still else str(seconds if window else PREVIEW_SECONDS),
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
        "placement, motion from start to end and colors in at most 32 words. "
        "In text copy only clearly legible embedded titles or "
        "logos, else empty. Do not guess.",
        224,
    )
    return Visual(
        path=name,
        width=stream["width"],
        height=stream["height"],
        seconds=seconds,
        offset=window.start if window else 0,
        profile=preview_profile(preview),
        **seen.model_dump(),
    )


def scan_path(work: Path, index: int) -> Path:
    return work / (f"scan-{index}.mp4" if index else "scan.mp4")


def inspect(
    reel: Reel, root: Path, work: Path, settings: Settings, progress: Progress = lambda _: None
) -> Evidence:
    voice = resolve(root, reel.voice)
    duration = length(voice, "audio")
    from videostudio.long_audio import validate_duration

    long_form = validate_duration(reel, duration)
    for models in reel.graphics.values():
        for model in models:
            resolve(root, model)
    if long_form:
        from videostudio.long_source import inspect_long

        return inspect_long(reel, root, work, settings, duration, progress)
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
    files = {name: resolve(root, name) for name in reel.pictures}
    durations = {
        name: length(p, "video")
        for name, p in files.items()
        if p.suffix.lower() in VIDEO and name not in reel.graphics
    }
    long = [name for name, t in durations.items() if t >= 12]
    extra = ((36 if reel.versions > 1 else 40) - len(files)) // max(1, len(long))
    for index, (name, path) in enumerate(files.items()):
        windows: list[Window | None] = [None]
        if name in long:
            budget = min(36, max(20, math.ceil((reel.duration or duration) / 2.5)))
            count = min(budget, 1 + extra, math.ceil(durations[name] / 8))
            takes = scan(
                path,
                scan_path(work, index),
                durations[name],
                reel.fps,
                count,
                capacity=min(36, 1 + extra),
            )
            if takes:
                windows = list(takes)
        for j, window in enumerate(windows):
            progress(0.1 + 0.28 * (index + j / len(windows)) / len(files))
            pictures.append(describe(client, path, name, work / "visual.mp4", window))
    progress(0.38)
    return Evidence(words=timing, duration=duration, visuals=pictures, sounds=sounds)
