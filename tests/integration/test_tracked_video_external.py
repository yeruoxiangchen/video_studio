"""Real tracking, mask compositing and measurement on the MCP delivery."""

import json
import os
import zipfile
from pathlib import Path

import cv2
import numpy as np
import pytest
from camcat.domain.shotcut import Plan
from videostudio.shotcut import Cut, render

pytestmark = pytest.mark.external


def test_tracking_and_output_feedback(tmp_path):
    source = os.getenv("VIDEOSTUDIO_TRACK_MEDIA")
    if not source or not os.getenv("VIDEOSTUDIO_TRACK_URL"):
        pytest.skip("Needs the local SAM 2 service and the Intel head-pose female source")
    cuts = [Cut(Path(source), 0, 4)]
    plan = Plan.model_validate(
        {
            "actions": [
                dict(
                    tool="track_blur",
                    shot=1,
                    target="person",
                    strength=2,
                    target_detail=0.35,
                    start_s=0.5,
                    end_s=3.5,
                )
            ]
        }
    )
    export = render(tmp_path, cuts, plan, width=640, height=360, fps=12)
    with zipfile.ZipFile(export.archive) as z:
        receipt = json.loads(z.read("frame-effects.json"))
        assert all("mask-" not in p and "clip-" not in p for p in z.namelist())
    info = receipt["tracking"][0]
    assert info["frames"] == 36 and info["visible"] >= 30
    assert info["identity"]["model"] == "dinov2-small"
    assert info["identity"]["checks"] >= 2
    assert info["identity"]["switches"] == 0
    trace = receipt["feedback"][0]
    assert 2 <= len(trace["trials"]) <= 3
    assert trace["selected"] > 0
    assert trace["status"] == "met"
    assert trace["trials"][0]["value"] > trace["trials"][trace["selected"]]["value"]
    assert export.tools.count("render") == len(trace["trials"])
    assert export.frames == 48
    assert not list(tmp_path.glob("mask-*"))
    cap = cv2.VideoCapture(str(export.movie))
    original = cv2.VideoCapture(str(cuts[0].path))
    error = []
    for _ in range(48):
        ok, b = cap.read()
        assert ok
        ok, a = original.read()
        assert ok
        error.append(cv2.absdiff(cv2.resize(a, (640, 360)), b).mean())
    cap.release()
    original.release()
    assert np.mean(error[10:38]) > np.mean(error[:5] + error[-5:]) + 0.7


def test_feedback_adjusts_exposure_on_final_mp4_and_preserves_time_window(tmp_path):
    source = os.getenv("VIDEOSTUDIO_TRACK_MEDIA")
    if not source:
        pytest.skip("Needs the Intel head-pose female source")
    action = dict(tool="grade", shot=1, start_s=1, end_s=2, gain=0.5, target_luma=0.50)
    seen = []

    def capture(path, index):
        seen.append((index, path.stat().st_size))

    cut = render(
        tmp_path,
        [Cut(Path(source), 0, 3)],
        Plan.model_validate({"actions": [action]}),
        width=512,
        height=288,
        fps=12,
        on_trial=capture,
    )
    measured = []
    cap = cv2.VideoCapture(str(cut.movie))
    for _ in range(36):
        ok, frame = cap.read()
        assert ok
        measured.append(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY).mean() / 255)
    cap.release()
    trace = json.loads((tmp_path / "frame-effects.json").read_text())["feedback"][0]
    assert trace["status"] == "met" and trace["selected"] > 0
    assert len(seen) == len(trace["trials"]) and all(length > 0 for _, length in seen)
    assert abs(np.mean(measured[12:24]) - 0.5) < 0.03
    assert abs(np.mean(measured[:12]) - np.mean(measured[24:])) < 0.12


@pytest.mark.parametrize("tool", ["track_matte", "track_pop", "track_mosaic", "track_focus"])
def test_seeded_mask_is_applied_to_the_correct_side(tmp_path, tool):
    source = os.getenv("VIDEOSTUDIO_TRACK_MEDIA")
    if not source or not os.getenv("VIDEOSTUDIO_TRACK_URL"):
        pytest.skip("Needs the local SAM 2 service and the Intel head-pose female source")
    action = dict(tool=tool, shot=1, x=0.19, y=0.05, w=0.56, h=0.95, start_s=0.5, end_s=1.5)
    if tool in ("track_mosaic", "track_focus"):
        action["strength"] = 28
    cut = render(
        tmp_path,
        [Cut(Path(source), 6, 8)],
        Plan.model_validate({"actions": [action]}),
        width=512,
        height=288,
        fps=12,
    )
    assert cut.frames == 24
    cap = cv2.VideoCapture(str(cut.movie))
    src = cv2.VideoCapture(source)
    src.set(cv2.CAP_PROP_POS_FRAMES, 72)
    for i in range(24):
        _, edited = cap.read()
        _, frame = src.read()
        base = cv2.resize(frame, (512, 288), interpolation=cv2.INTER_AREA)
        delta = cv2.absdiff(base, edited)
        face = np.s_[127:150, 155:197]
        wall = np.s_[32:235, 408:494]
        if i not in range(6, 18):
            assert delta.mean() < 5
        elif tool == "track_matte":
            assert edited[wall].mean() < 8 and edited[face].mean() > 235
        elif tool == "track_pop":
            assert np.ptp(edited[wall], axis=2).mean() < 4 and delta[face].mean() < 8
        elif tool == "track_mosaic":
            assert delta[wall].mean() < 5 and delta[face].mean() > 4
        else:
            assert delta[face].mean() < 7
    cap.release()
    src.release()
