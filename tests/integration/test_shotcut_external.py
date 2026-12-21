"""Run the real third-party stdio server, melt, and decode the result."""

import json
import math
import os
import subprocess
import sys
import zipfile
from array import array
from pathlib import Path

import pytest

pytestmark = [
    pytest.mark.integration,
    pytest.mark.external,
    pytest.mark.skipif(
        not os.getenv("VIDEOSTUDIO_MELT_BIN"), reason="requires Shotcut melt and shotcut-mcp"
    ),
]


def test_local_shotcut_command_runs_without_services_and_preserves_existing_outputs(tmp_path):
    plan = tmp_path / "steps.json"
    plan.write_text(
        json.dumps(
            {
                "actions": [
                    {"tool": "trim_clip", "shot": 1, "start_s": 1, "end_s": 3},
                    {"tool": "fadeOutBrightness", "shot": 1, "duration_s": 0.4},
                ]
            }
        )
    )
    output = tmp_path / "take"
    command = [
        sys.executable,
        "-m",
        "videostudio",
        "shotcut",
        "--media-root",
        os.environ["CAMCAT_RESOLVE_TEST_MEDIA"],
        "--video",
        "mdn-cc0-flower.mp4",
        "--plan",
        str(plan),
        "--output-dir",
        str(output),
    ]
    completed = subprocess.run(command, capture_output=True, text=True, timeout=60)
    assert completed.returncode == 0, completed.stderr[-400:]
    receipt = json.loads(completed.stdout)
    assert receipt["duration_seconds"] == pytest.approx(2, abs=0.05)
    assert receipt["tools"][-1] == "render"
    assert (output / "output.mp4").stat().st_size > 0
    assert zipfile.is_zipfile(output / "shotcut.zip")
    before = (output / "output.mp4").stat().st_mtime_ns
    second = subprocess.run(command, capture_output=True, text=True, timeout=30)
    assert second.returncode != 0 and json.loads(second.stderr)["code"] == "output_exists"
    assert (output / "output.mp4").stat().st_mtime_ns == before


def test_external_edit_and_portable_project(tmp_path):
    from videostudio.shotcut import Cut, Plan, render

    src = Path(os.environ["CAMCAT_RESOLVE_TEST_MEDIA"]) / "mdn-cc0-flower.mp4"
    plan = Plan.model_validate(
        {
            "actions": [
                {"tool": "trim_clip", "shot": 1, "start_s": 0.25, "end_s": 4.25},
                {"tool": "split_clip", "shot": 1, "at_s": 2},
                {"tool": "move_clip", "shot": 2, "position": 1},
                {"tool": "brightness", "shot": 1, "level": 1.12},
                {"tool": "volume", "shot": 1, "level": -6},
                {"tool": "crop", "shot": 2, "top": 10, "bottom": 10, "left": 10, "right": 10},
                {"tool": "fadeInBrightness", "shot": 1, "duration_s": 0.3},
                {"tool": "fadeOutAudio", "shot": 2, "duration_s": 0.3},
                {"tool": "set_transition", "shot": 1, "duration_s": 0.4},
                {"tool": "title", "text": "春日 · Bloom", "start_s": 0.25, "end_s": 1.55},
            ]
        }
    )
    result = render(tmp_path / "work", [Cut(src, 0, 4.8)], plan, width=640, height=360, fps=30)
    assert result.frames == 108
    assert result.tools.count("apply_filter") == 5
    assert result.tools[-1] == "render" and "get_timeline" in result.tools
    assert result.timeline["clips"][0]["in_s"] == 2.25
    with zipfile.ZipFile(result.archive) as z:
        assert "edit.mlt" in z.namelist()
        assert b"media/" in z.read("edit.mlt")
        assert str(tmp_path).encode() not in z.read("edit.mlt")
        z.extractall(tmp_path / "reopen")
    subprocess.run(
        [
            os.environ["VIDEOSTUDIO_MELT_BIN"],
            "-quiet",
            "edit.mlt",
            "-consumer",
            "avformat:again.mp4",
            "vcodec=libx264",
            "acodec=aac",
            "real_time=-1",
            "terminate_on_pause=1",
        ],
        cwd=tmp_path / "reopen",
        check=True,
        timeout=90,
        capture_output=True,
    )
    info = json.loads(
        subprocess.check_output(
            [
                "ffprobe",
                "-v",
                "error",
                "-show_entries",
                "stream=codec_type,nb_frames",
                "-of",
                "json",
                tmp_path / "reopen" / "again.mp4",
            ]
        )
    )
    assert any(int(s["nb_frames"]) == 108 for s in info["streams"] if s["codec_type"] == "video")
    assert any(s["codec_type"] == "audio" for s in info["streams"])


def test_bad_range_never_publishes_a_partial_movie(tmp_path):
    from videostudio.shotcut import Cut, Plan, render

    src = Path(os.environ["CAMCAT_RESOLVE_TEST_MEDIA"]) / "mdn-cc0-flower.mp4"
    plan = Plan.model_validate(
        {"actions": [{"tool": "remove_segment", "start_s": 0.2, "end_s": 12}]}
    )
    with pytest.raises(ValueError, match="时长|范围"):
        render(tmp_path / "work", [Cut(src, 0, 3)], plan, width=640, height=360, fps=30)
    assert not list(tmp_path.glob("**/output.mp4"))


def test_missing_render_program_explains_which_path_to_configure(tmp_path, monkeypatch):
    from videostudio.shotcut import Cut, Plan, render

    src = Path(os.environ["CAMCAT_RESOLVE_TEST_MEDIA"]) / "mdn-cc0-flower.mp4"
    monkeypatch.setenv("VIDEOSTUDIO_MELT_BIN", str(tmp_path / "missing-melt"))
    with pytest.raises(RuntimeError, match="VIDEOSTUDIO_MELT_BIN"):
        render(tmp_path / "work", [Cut(src, 0, 1)], Plan(actions=[]), width=320, height=180, fps=30)
    assert not (tmp_path / "work" / "media").exists()


def test_filters_change_pixels_and_pcm_not_just_project_metadata(tmp_path):
    from videostudio.shotcut import Cut, Plan, render

    # Compare three copies of the same gray card, white border and constant test tone.
    src = tmp_path / "test-card.mp4"
    subprocess.run(
        [
            "ffmpeg",
            "-v",
            "error",
            "-f",
            "lavfi",
            "-i",
            "color=gray:s=320x180:r=30:d=1,drawbox=color=white:thickness=14",
            "-f",
            "lavfi",
            "-i",
            "sine=frequency=400:duration=1:sample_rate=48000",
            "-ac",
            "2",
            "-c:a",
            "aac",
            "-c:v",
            "libx264",
            src,
        ],
        check=True,
    )
    plan = Plan.model_validate(
        {
            "actions": [
                {"tool": "brightness", "shot": 2, "level": 1.2},
                {"tool": "volume", "shot": 2, "level": -6},
                {"tool": "crop", "shot": 3, "left": 20, "right": 20, "top": 20, "bottom": 20},
            ]
        }
    )
    result = render(tmp_path / "card", [Cut(src, 0, 1)] * 3, plan, width=320, height=180, fps=30)

    def pixels(t):
        return subprocess.check_output(
            [
                "ffmpeg",
                "-v",
                "error",
                "-ss",
                str(t),
                "-i",
                result.movie,
                "-frames:v",
                "1",
                "-pix_fmt",
                "gray",
                "-f",
                "rawvideo",
                "-",
            ]
        )

    first, second, third = [pixels(t) for t in (0.5, 1.5, 2.5)]
    middle = 90 * 320 + 160
    edge = 90 * 320 + 6
    assert second[middle] > first[middle] + 15
    assert first[edge] > 240 and third[edge] < 172
    samples = array(
        "h",
        subprocess.check_output(
            [
                "ffmpeg",
                "-v",
                "error",
                "-i",
                result.movie,
                "-ac",
                "1",
                "-ar",
                "48000",
                "-f",
                "s16le",
                "-",
            ]
        ),
    )

    def power(offset):
        return sum(s * s for s in samples[offset + 12000 : offset + 36000])

    assert 10 * math.log10(power(48000) / power(0)) == pytest.approx(-6, abs=0.5)
    assert 10 * math.log10(power(96000) / power(0)) == pytest.approx(0, abs=0.5)
