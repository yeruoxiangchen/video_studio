"""One voice clock. Bound ASR calls independently of edit chapters and media cuts."""

from __future__ import annotations

import bisect
import re
import subprocess
import wave
from pathlib import Path

import numpy as np
from camcat.domain.project import StrictModel
from camcat.services.providers import QwenAsrClient

from videostudio.narrated import Progress, Reel, Word, words

RATE = 16000


def validate_duration(r: Reel, seconds: float) -> bool:
    target = r.duration or seconds
    if not 0 < seconds <= 3600 or not 0.5 <= seconds / target <= 2:
        raise ValueError("旁白最长 3600 秒，目标时长需在原时长的 0.5 到 2 倍之间。")
    return max(seconds, target) > 180


def transcribe(
    client: QwenAsrClient, voice: Path, work: Path, duration: float, progress: Progress
) -> list[Word]:
    """Cut a mono analysis copy at quiet points. Keep the original audio for delivery."""
    pcm = work / "voice-analysis.pcm"
    subprocess.run(
        [
            "ffmpeg",
            "-v",
            "error",
            "-nostdin",
            "-i",
            str(voice),
            "-vn",
            "-ac",
            "1",
            "-ar",
            str(RATE),
            "-f",
            "s16le",
            str(pcm),
        ],
        check=True,
        timeout=300,
    )
    count = pcm.stat().st_size // 2
    start = 0
    timeline: list[Word] = []
    with pcm.open("rb") as stream:
        while start < count:
            progress(0.04 + 0.085 * start / count)
            stop = count
            if count - start > 95 * RATE:
                # Use the quietest 120 ms inside the next boundary band.
                band = start + 65 * RATE
                stream.seek(2 * band)
                samples = np.frombuffer(stream.read(2 * 18 * RATE), dtype="<i2").astype(float)
                energy = np.sum(samples.reshape(-1, 320) ** 2, axis=1)
                stop = band + (int(np.argmin(np.convolve(energy, np.ones(6), "valid"))) + 3) * 320
            stream.seek(start * 2)
            chunk = work / "speech.wav"
            with wave.open(str(chunk), "wb") as out:
                out.setnchannels(1)
                out.setsampwidth(2)
                out.setframerate(RATE)
                out.writeframes(stream.read((stop - start) * 2))
            packet = client.transcribe(chunk)
            if packet.get("segments") or packet.get("text"):
                for w in words(packet, (stop - start) / RATE):
                    if start / RATE + w.at < duration:
                        timeline.append(
                            Word(
                                text=w.text,
                                at=start / RATE + w.at,
                                end=min(duration, start / RATE + w.end),
                            )
                        )
            start = stop
    if not timeline:
        raise ValueError("未识别到旁白内容。")
    return timeline


class Phrase(StrictModel):
    start: int
    end: int
    first: int
    line: str


def phrasing(tokens: list[Word], duration: float, fps: int, frames: int) -> list[Phrase]:
    """Prefer pauses and punctuation. Cover the entire edit, including silent bridges."""
    starts = [min(frames - 1, round(w.at * frames / duration)) for w in tokens]
    target = max(7.6, frames / fps / 420)
    # Keep a fixed number of slots and search around a global grid. This prevents
    # accumulated drift and leaves room for text layers even on a one-hour timeline.
    count = max(1, min(480, round(frames / fps / target)))
    cuts = [0]
    for k in range(1, count):
        ideal = round(k * frames / count)
        margin = round(min(2.4, frames / count / fps * 0.28) * fps)
        lo, hi = (
            bisect.bisect_left(starts, ideal - margin),
            bisect.bisect_right(starts, ideal + margin),
        )

        def cost(i: int, ideal: int = ideal) -> float:
            pause = tokens[i].at - tokens[i - 1].end
            punctuation = bool(re.search(r"[。！？.?!]$", tokens[i - 1].text))
            return abs(starts[i] - ideal) / fps - 1.8 * punctuation - 2.5 * min(0.9, max(0, pause))

        options = [i for i in range(max(1, lo), hi) if not re.match(r"^[.,，。]\d", tokens[i].text)]
        cuts.append(starts[min(options, key=cost)] if options else ideal)
    cuts.append(frames)
    result = []
    for left, right in zip(cuts, cuts[1:], strict=False):
        a, b = bisect.bisect_left(starts, left), bisect.bisect_left(starts, right)
        text = " ".join(w.text for w in tokens[a:b])
        text = re.sub(r"(?<=[\u3400-\u9fff])\s+(?=[\u3400-\u9fff])", "", text)
        result.append(Phrase(start=left, end=right, first=a + 1, line=text))
    return result


def locate(source: np.ndarray, voice: np.ndarray) -> float | None:
    """Normalized correlation at 100 Hz, verified on independent parts of the recording."""
    n = len(voice)
    if n < 3000 or n > len(source):
        return None
    centered = voice - voice.mean()
    if centered.std() < 1e-4:
        return None
    energy = np.cumsum(np.r_[0.0, source**2])
    sums = np.cumsum(np.r_[0.0, source])
    variance = energy[n:] - energy[:-n] - (sums[n:] - sums[:-n]) ** 2 / n
    length = 1 << (len(source) + n - 2).bit_length()
    corr = np.fft.irfft(np.fft.rfft(source, length) * np.fft.rfft(centered[::-1], length), length)
    scores = corr[n - 1 : len(source)] / np.sqrt(np.maximum(1e-8, variance) * np.sum(centered**2))
    best = int(np.argmax(scores))
    if scores[best] < 0.92:
        return None
    for pair in np.array_split(np.column_stack((source[best : best + n], voice)), 6):
        if min(pair.std(axis=0)) < 1e-4 or np.corrcoef(pair.T)[0, 1] < 0.82:
            return None
    return best / 100


def voice_lock(r: Reel, root: Path) -> float | None:
    """Only trust an actual audio match in an ordered, single-source edit."""
    from camcat.rendering.fingerprint import probe_json

    from videostudio.narrated import ordered_steps, resolve

    if not ordered_steps(r):
        return None
    original = resolve(root, r.pictures[0])
    if not any(s["codec_type"] == "audio" for s in probe_json(original)["streams"]):
        return None

    def envelope(path: Path) -> np.ndarray:
        samples = subprocess.check_output(
            [
                "ffmpeg",
                "-v",
                "error",
                "-nostdin",
                "-i",
                str(path),
                "-vn",
                "-ac",
                "1",
                "-ar",
                "4000",
                "-f",
                "s16le",
                "pipe:1",
            ],
            timeout=300,
        )
        pcm = np.frombuffer(samples, dtype="<i2")
        blocks = pcm[: len(pcm) // 40 * 40].reshape(-1, 40)
        return np.log1p(np.mean(blocks.astype(np.float32) ** 2, axis=1)).astype(float)

    return locate(envelope(original), envelope(resolve(root, r.voice)))
