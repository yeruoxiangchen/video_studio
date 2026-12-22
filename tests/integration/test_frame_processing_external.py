"""Verify the decoded master after FFmpeg + third-party stdio MCP + MLT."""

import json
import os
import shutil
import subprocess
import zipfile

import cv2
import numpy as np
import pytest
from videostudio.shotcut import Cut, Plan, render

pytestmark = [
    pytest.mark.integration,
    pytest.mark.external,
    pytest.mark.skipif(
        not shutil.which(os.environ.get("VIDEOSTUDIO_MELT_BIN", "melt")),
        reason="needs Shotcut melt",
    ),
]


def fixture(path, color):
    subprocess.run(
        [
            "ffmpeg",
            "-nostdin",
            "-loglevel",
            "error",
            "-f",
            "lavfi",
            "-i",
            f"color={color}:s=320x180:r=24:d=3",
            "-f",
            "lavfi",
            "-i",
            "sine=f=450:d=3:r=48000",
            "-c:v",
            "libx264",
            "-threads",
            "2",
            "-c:a",
            "aac",
            str(path),
        ],
        check=True,
    )
    return Cut(path, 0, 3)


def frames(result):
    capture = cv2.VideoCapture(str(result.movie))
    try:
        return np.stack([capture.read()[1] for _ in range(result.frames)])
    finally:
        capture.release()


def test_only_one_frame_changes_after_trim(tmp_path):
    red = fixture(tmp_path / "red.mp4", "red")
    plan = Plan.model_validate(
        {
            "actions": [
                {"tool": "trim_clip", "shot": 1, "start_s": 0.5, "end_s": 2.5},
                {"tool": "mono", "shot": 1, "first_frame": 24},
                {"tool": "volume", "shot": 1, "level": -3},
            ]
        }
    )
    result = render(tmp_path / "out", [red], plan, width=320, height=180, fps=24)
    assert result.frames == 48
    values = frames(result).mean((1, 2))
    assert np.flatnonzero(values[:, 2] - values[:, 0] < 12).tolist() == [23]
    assert {"trim_clip", "apply_filter", "render"} <= set(result.tools)
    with zipfile.ZipFile(result.archive) as project:
        assert json.loads(project.read("frame-effects.json"))["actions"][0]["first_frame"] == 24
        assert "media/fx-001.mp4" in project.namelist()
        assert b"fx-001.mp4" in project.read("edit.mlt")
        assert "media/clip-001.mp4" not in project.namelist()


@pytest.mark.skipif(not os.getenv("VIDEOSTUDIO_SEGMENTER"), reason="needs PP-HumanSeg weights")
def test_person_mask_uses_project_rate_and_disposes_scratch(tmp_path):
    from pathlib import Path

    flower = Path(os.environ["CAMCAT_RESOLVE_TEST_MEDIA"]) / "mdn-cc0-flower.mp4"
    plan = Plan.model_validate({"actions": [{"tool": "background_gray", "shot": 1}]})
    result = render(
        tmp_path / "out", [Cut(flower, 0, 2)], plan, width=320, height=180, fps=12, timeout=45
    )
    assert result.frames == 24
    assert np.median(np.ptp(frames(result), axis=3)) < 6
    assert not list((tmp_path / "out").glob("mask-*"))


def test_moving_picture_and_partial_speed_keep_audio(tmp_path):
    red = fixture(tmp_path / "red.mp4", "red")
    blue = fixture(tmp_path / "blue.mp4", "blue")
    plan = Plan.model_validate(
        {
            "actions": [
                {"tool": "pip", "shot": 1, "source_shot": 2, "w": 0.5, "h": 0.5, "to_x": 0.5},
                {"tool": "speed", "shot": 1, "rate": 2, "start_s": 1, "end_s": 2},
            ]
        }
    )
    result = render(tmp_path / "out", [red, blue], plan, width=320, height=180, fps=24)
    assert result.frames == 60 and len(result.timeline["clips"]) == 1
    pixels = frames(result)
    assert pixels[0, 30, 30, 0] > 210 and pixels[-1, 30, 30, 0] < 18
    assert pixels[0, 30, -30, 0] < 18 and pixels[-1, 30, -30, 0] > 210
    assert pixels[:, 145, :, 2].mean() > 220
    sound = subprocess.check_output(
        [
            "ffmpeg",
            "-v",
            "error",
            "-i",
            str(result.movie),
            "-map",
            "0:a:0",
            "-ac",
            "1",
            "-ar",
            "48000",
            "-f",
            "f32le",
            "-",
        ]
    )
    audio = np.frombuffer(sound, dtype="<f4")
    assert 2.45 < len(audio) / 48000 < 2.56
    assert all(np.std(part) > 0.025 for part in np.array_split(audio, 10))
