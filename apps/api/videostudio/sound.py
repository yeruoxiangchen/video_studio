"""Real mix measurements and a small original instrumental bed for a film."""

from __future__ import annotations

import hashlib
import math
import subprocess
import wave
from pathlib import Path
from typing import Any

import numpy as np
from camcat.domain.project import AudioSegment, AudioTrack, MediaSourceRef, StrictModel
from camcat.services.object_store import ObjectStore
from numpy.typing import NDArray


class Levels(StrictModel):
    peak_db: float
    rms_db: float
    silent: bool
    clipped: bool


def audio_metrics(signal: NDArray[Any]) -> Levels:
    def db(value: float) -> float:
        return round(20 * math.log10(max(value, 1e-6)), 2)

    peak = db(float(np.max(np.abs(signal), initial=0)))
    rms = db(math.sqrt(float(np.mean(signal**2)))) if signal.size else -120.0
    return Levels(
        peak_db=peak,
        rms_db=rms,
        silent=peak < -60,
        clipped=bool(signal.size and np.mean(np.abs(signal) >= 0.999) > 0.002),
    )


def read_levels(path: Path) -> Levels:
    raw = subprocess.run(
        [
            "ffmpeg",
            "-loglevel",
            "error",
            "-nostdin",
            "-i",
            str(path),
            "-vn",
            "-ac",
            "1",
            "-ar",
            "16000",
            "-f",
            "f32le",
            "pipe:1",
        ],
        capture_output=True,
        timeout=90,
        check=True,
    )
    return audio_metrics(np.frombuffer(raw.stdout, dtype="<f4"))


def score(path: Path, seconds: float, mood: str) -> None:
    """Layer a sustained chord and a soft struck melody with a stereo echo."""
    rate = 24000
    chords, tempo = {
        "bright": ([(50, 57, 66, 69), (47, 54, 62, 66), (43, 50, 59, 64), (45, 52, 61, 69)], 112),
        "tense": ([(45, 52, 60, 71), (41, 48, 57, 64), (43, 50, 58, 65), (40, 47, 56, 62)], 88),
        "calm": ([(48, 55, 64, 71), (45, 52, 60, 67), (41, 48, 57, 64), (43, 50, 59, 62)], 76),
    }[mood]
    pcm = np.zeros((math.ceil(seconds * rate), 2), dtype=np.float64)
    step = 30 / tempo
    for n in range(math.ceil(seconds / step)):
        chord = chords[(n // 8) % len(chords)]
        start = round(n * step * rate)
        slot = (2, 3, 1, 2, 3, 2, 1, 3)[n % 8]
        for pitch, pad in ([(p, True) for p in chord] if n % 8 == 0 else []) + [
            (chord[slot] + 12, False)
        ]:
            count = min(len(pcm) - start, round(rate * step * (11 if pad else 5)))
            t = np.arange(count) / rate
            phase = 2 * np.pi * 440 * 2 ** ((pitch - 69) / 12) * t
            if pad:
                sound = 0.068 * np.sin(phase) * (1 - np.exp(-12 * t)) * np.exp(-0.63 * t)
            else:
                sound = (
                    0.12
                    * (np.sin(phase) + 0.24 * np.sin(2.004 * phase))
                    * (1 - np.exp(-160 * t))
                    * np.exp(-3.6 * t)
                )
            sound *= np.minimum(1, (count / rate - t) / 0.045)
            pcm[start : start + count] += sound[:, None] * np.array(
                [0.9, 1.0] if slot % 2 else [1.0, 0.86]
            )
    delay = int(rate * step * 1.5)
    pcm[delay:] += 0.16 * pcm[:-delay, ::-1]
    t = np.arange(len(pcm)) / rate
    pcm *= np.clip(np.minimum(t / 0.07, (seconds - t) / min(0.65, seconds / 3)), 0, 1)[:, None]
    with wave.open(str(path), "wb") as f:
        f.setnchannels(2)
        f.setsampwidth(2)
        f.setframerate(rate)
        f.writeframes((pcm.clip(-1, 1) * 32767).astype("<i2").tobytes())


def soundtrack(
    store: ObjectStore,
    path: Path,
    session: str,
    duration: int,
    mood: str,
    *,
    persistent: bool,
    under_speech: bool,
) -> tuple[MediaSourceRef, AudioTrack]:
    score(path, duration / 1e6, mood)
    with path.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    sid = "music-" + digest[:24]
    prefix = "generated" if persistent else "temporary"
    key = f"{prefix}/localization/{session}/soundtrack/{sid}.wav"
    store.upload_file(path, key, "audio/wav")
    ref = MediaSourceRef(
        source_id=sid,
        origin="generated_audio",
        storage_key=key,
        retention_class="generated" if persistent else "transient_4h",
        metadata={
            "filename": "配乐.wav",
            "duration_us": duration,
            "media_type": "audio",
            "sha256": digest,
            "mood": mood,
        },
    )
    track = AudioTrack(
        track_id="score-" + sid,
        name="原创配乐",
        role="bgm",
        segments=[
            AudioSegment(
                segment_id="cue-" + sid,
                source_id=sid,
                timeline_start_us=0,
                timeline_duration_us=duration,
                source_start_us=0,
                source_duration_us=duration,
                volume=0.15 if under_speech else 0.7,
            )
        ],
    )
    return ref, track
