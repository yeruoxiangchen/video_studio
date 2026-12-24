"""Time-addressed evidence for the film critic. Only one decoded window stays in RAM."""

from __future__ import annotations

import hashlib
import math
import re
import subprocess
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
from camcat.domain.project import StrictModel
from camcat.rendering.fingerprint import probe_json

WINDOW = 30
HZ = 2
FRAMES = 12
WIDTH, HEIGHT = 320, 180
Caption = tuple[float, float, str]


def parse_srt(text: str) -> list[Caption]:
    def seconds(stamp: str) -> float:
        if not re.fullmatch(r"\d{2,}:[0-5]\d:[0-5]\d[,.]\d{3}", stamp):
            raise ValueError("字幕时间码格式无效。")
        h, m, s = stamp.replace(",", ".").split(":")
        return int(h) * 3600 + int(m) * 60 + float(s)

    rows = []
    for block in re.split(r"\n\s*\n", text.replace("\r", "").strip()):
        lines = block.splitlines()
        if lines and lines[0].isdigit():
            lines.pop(0)
        if len(lines) < 2:
            raise ValueError("字幕缺少时间轴或正文。")
        start, end = map(seconds, lines[0].split(" --> "))
        if start >= end:
            raise ValueError("字幕区间无效。")
        rows.append((start, end, " ".join(lines[1:])))
    return rows


def excerpt(center: float, seconds: float, duration: float) -> tuple[float, float]:
    if not 0 <= center < duration or not 0 < seconds <= 12:
        raise ValueError("请指定片内时间和最多 12 秒的回看长度。")
    left = max(0.0, min(center - seconds / 2, duration - seconds))
    return left, min(duration, left + seconds)


def picks(size: int, cuts: list[int]) -> list[int]:
    """Anchor both ends, strong shot changes and then the least covered intervals."""
    chosen = {0, size - 1, *cuts[:6]}
    while len(chosen) < min(size, FRAMES):
        ordered = sorted(chosen)
        _, middle = max(
            (b - a, (a + b) // 2) for a, b in zip(ordered[:-1], ordered[1:], strict=True)
        )
        chosen.add(middle)
    return sorted(chosen)


class Match(StrictModel):
    first: float
    second: float
    seconds: float


def repeats(samples: list[np.ndarray]) -> list[Match]:
    """Index low-resolution visual signatures, then check a moving sequence, not a still."""
    frames = np.stack(samples).astype(np.int16)
    keys = np.packbits(frames[:, :, 1:] > frames[:, :, :-1], axis=1)
    seen: dict[bytes, list[int]] = defaultdict(list)
    ends: dict[int, int] = {}
    hits = []
    change = np.r_[0, np.cumsum(np.mean(np.abs(np.diff(frames, axis=0)), axis=(1, 2)))]
    for j, bits in enumerate(keys):
        if change[min(j + HZ * 5, len(change) - 1)] - change[j] < 1:
            continue
        bucket = seen[bits.tobytes()]
        for i in bucket[:4]:
            if j - i < HZ * WINDOW or j < ends.get(j - i, 0):
                continue
            n = 0
            while (
                j + n < len(frames)
                and i + n < j
                and np.mean(np.abs(frames[i + n] - frames[j + n])) <= 3
            ):
                n += 1
            ends[j - i] = j + n
            lead = 0
            while (
                n >= HZ
                and lead < min(i, 8 * HZ, j - i - n)
                and np.mean(np.abs(frames[i - lead - 1] - frames[j - lead - 1])) <= 3
            ):
                lead += 1
            if n + lead >= 5 * HZ and np.mean(np.ptp(frames[i - lead : i + n], axis=0)) >= 10:
                hits.append(
                    Match(first=(i - lead) / HZ, second=(j - lead) / HZ, seconds=(n + lead) / HZ)
                )
        if len(bucket) < 4:
            bucket.append(j)
    selected: list[Match] = []
    for hit in sorted(hits, key=lambda m: -m.seconds):
        if all(abs(m.second - hit.second) >= max(6, m.seconds) for m in selected):
            selected.append(hit)
        if len(selected) == 8:
            break
    return selected


@dataclass
class Scene:
    start: float
    end: float
    cuts: list[float]
    times: list[float]
    images: list[Path]
    signature: str
    audio: str


def dark_intervals(samples: list[np.ndarray]) -> list[tuple[float, float]]:
    """Interior black runs of at least a second. Let the critic judge intentional fades."""
    dark = np.mean(np.stack(samples) < 20, axis=(1, 2)) > 0.97
    transitions = np.diff(np.r_[False, dark, False].astype(int))
    return [
        (float(a / HZ), float(b / HZ))
        for a, b in zip(np.where(transitions == 1)[0], np.where(transitions == -1)[0], strict=True)
        if a > 0 and b < len(dark) and b - a >= HZ
    ]


def scan(video: Path, work: Path) -> tuple[list[Scene], list[Match], list[tuple[float, float]]]:
    meta = probe_json(video)
    stream = next((s for s in meta["streams"] if s["codec_type"] == "video"), None)
    if not stream:
        raise ValueError("审片需要视频轨道。")
    duration = float(stream.get("duration") or meta.get("format", {}).get("duration", 0))
    if not math.isfinite(duration) or duration <= 0:
        raise ValueError("视频时长无效。")
    sound = any(s["codec_type"] == "audio" for s in meta["streams"])
    packet_file, audio = work / "packets", work / "audio"
    # Fingerprint all encoded video packets too. A change between sparse samples must
    # invalidate its window even if none of the keyframes happened to cover it.
    args = [
        "ffmpeg",
        "-v",
        "error",
        "-nostdin",
        "-xerror",
        "-threads",
        "4",
        "-i",
        str(video),
        "-map",
        "0:v:0",
        "-c",
        "copy",
        "-f",
        "framehash",
        str(packet_file),
    ]
    if sound:
        args += ["-map", "0:a:0", "-ac", "1", "-ar", "8000", "-f", "s16le", str(audio)]
    args += [
        "-map",
        "0:v:0",
        "-vf",
        f"fps={HZ}:round=up,scale={WIDTH}:{HEIGHT}:force_original_aspect_ratio=decrease,"
        f"pad={WIDTH}:{HEIGHT}:(ow-iw)/2:(oh-ih)/2",
        "-pix_fmt",
        "bgr24",
        "-threads",
        "2",
        "-f",
        "rawvideo",
        "pipe:1",
    ]
    size = WIDTH * HEIGHT * 3
    count = HZ * WINDOW
    scenes: list[Scene] = []
    samples: list[np.ndarray] = []
    with subprocess.Popen(args, stdout=subprocess.PIPE) as proc:
        assert proc.stdout is not None
        while chunk := proc.stdout.read(count * size):
            frames = np.frombuffer(chunk, dtype=np.uint8).reshape((-1, HEIGHT, WIDTH, 3))
            start = len(scenes) * WINDOW
            if start >= duration:
                continue
            tiny = [
                cv2.resize(
                    cv2.cvtColor(f, cv2.COLOR_BGR2GRAY), (16, 9), interpolation=cv2.INTER_AREA
                )
                for f in frames
            ]
            samples.extend(tiny)
            delta = np.mean(np.abs(np.diff(np.stack(tiny).astype(np.int16), axis=0)), axis=(1, 2))
            cuts = [int(i) + 1 for i in np.argsort(-delta) if delta[i] >= 30]
            indices = picks(len(frames), cuts)
            images = [work / f"{start}-{i}.jpg" for i in indices]
            for path, idx in zip(images, indices, strict=True):
                if not cv2.imwrite(str(path), frames[idx]):
                    raise OSError("无法保存审片关键帧。")
            scenes.append(
                Scene(
                    start,
                    min(start + WINDOW, duration),
                    sorted(start + i / HZ for i in cuts),
                    [start + i / HZ for i in indices],
                    images,
                    hashlib.sha256(chunk).hexdigest(),
                    "no audio stream",
                )
            )
        if proc.wait(timeout=60):
            raise ValueError("审片素材解码失败。")
    if not scenes or abs(len(samples) / HZ - duration) > 1:
        raise ValueError("视频解码长度与时间轴不匹配。")
    digests = [hashlib.sha256(s.signature.encode()) for s in scenes]
    with packet_file.open() as packets:
        unit = 0.0
        for line in packets:
            if line.startswith("#tb"):
                a, b = line.split(":")[1].split("/")
                unit = int(a) / int(b)
            elif not line.startswith("#"):
                fields = line.split(",")
                i = min(len(scenes) - 1, max(0, int(int(fields[2]) * unit / WINDOW)))
                digests[i].update(line.encode())
        if not unit:
            raise ValueError("缺少视频时间基。")
    if sound:
        with audio.open("rb") as source:
            for scene, key in zip(scenes, digests, strict=True):
                pcm = source.read(WINDOW * 16000)
                key.update(pcm)
                signal = np.frombuffer(pcm, dtype="<i2").astype(float) / 32768
                scene.audio = "no samples"
                if len(signal):
                    rms = 20 * math.log10(max(1e-6, np.mean(signal**2) ** 0.5))
                    scene.audio = f"RMS {rms:.1f} dBFS, peak {np.max(np.abs(signal)):.3f}"
    for scene, key in zip(scenes, digests, strict=True):
        scene.signature = key.hexdigest()
    return scenes, repeats(samples), dark_intervals(samples)
