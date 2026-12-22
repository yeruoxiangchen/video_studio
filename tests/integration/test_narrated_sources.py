"""Live ASR and visual evidence from the configured media pair."""

import os
from pathlib import Path

import pytest


@pytest.mark.external
def test_narrated_evidence(tmp_path: Path):
    base = os.getenv("VIDEOSTUDIO_REEL_TEST_MEDIA")
    if not base:
        pytest.skip("Set VIDEOSTUDIO_REEL_TEST_MEDIA to the local audio and image fixture folder")
    from camcat.config import get_settings
    from videostudio.narrated import Reel, inspect

    reel = Reel(brief="Tell a product story.", voice="voice.wav", pictures=["product.jpg"])
    evidence = inspect(reel, Path(base), tmp_path, get_settings())
    assert evidence.words and evidence.words[-1].at < evidence.duration
    assert evidence.visuals[0].description.strip()
    assert evidence.visuals[0].path == "product.jpg"


@pytest.mark.integration
def test_loudness_filter_cannot_extend_25fps_mono_voice_to_next_tenth(tmp_path: Path):
    import subprocess

    from camcat.rendering.fingerprint import probe_json
    from videostudio.compose import mix_command
    from videostudio.composition import Composition, Layer, Sound

    voice = tmp_path / "voice.wav"
    mixed = tmp_path / "mix.m4a"
    subprocess.run(
        [
            "ffmpeg",
            "-v",
            "error",
            "-nostdin",
            "-f",
            "lavfi",
            "-i",
            "sine=frequency=432:duration=26.629292:sample_rate=48000",
            str(voice),
        ],
        check=True,
    )
    score = Composition(
        width=1280,
        height=720,
        fps=25,
        frames=666,
        layers=[Layer(id="fill", kind="fill", start=0, end=666)],
        audio=[
            Sound(
                id="read",
                role="voice",
                source=voice.name,
                start=0,
                end=666,
                speed=26.629292 / 26.64,
            )
        ],
    )
    subprocess.run(mix_command(score, {voice.name: voice}, mixed), check=True)
    track = probe_json(mixed)["streams"][0]
    assert track["channels"] == 2
    assert abs(float(track["duration"]) - 26.64) < 0.02
