"""Upload a real ambiguous scene and check delivered pixels against the selected instance."""

import json
import os
import subprocess
from pathlib import Path

import cv2
import httpx
import numpy as np
import pytest

from scripts.benchmark_frame_agent import edit, upload
from scripts.benchmark_subject_review import CASES
from scripts.benchmark_tracking import measures

pytestmark = pytest.mark.external


@pytest.mark.parametrize("case", ["cub", "spectator"])
def test_selected_instance_in_the_mcp_export(tmp_path, case):
    url = os.getenv("VIDEOSTUDIO_IDENTITY_API")
    folder = os.getenv("VIDEOSTUDIO_IDENTITY_CLIPS")
    data = os.getenv("VIDEOSTUDIO_IDENTITY_CORPUS")
    if not (url and folder and data):
        pytest.skip(
            "Set VIDEOSTUDIO_IDENTITY_API, VIDEOSTUDIO_IDENTITY_CLIPS and "
            "VIDEOSTUDIO_IDENTITY_CORPUS for the uploaded Long-RVOS edit"
        )
    seq, _ = CASES[case]
    subject = (
        "一开始在大老虎和另一只小老虎之间的那只小老虎"
        if case == "cub"
        else "画面最右边穿黄色上衣、抬手遮阳的男观众"
    )
    brief = f"全程跟踪{subject}，精细分割，只输出目标的黑白遮罩，目标为白色，背景为纯黑色。"
    source = tmp_path / f"{case}.mp4"
    subprocess.run(
        [
            "ffmpeg",
            "-nostdin",
            "-v",
            "error",
            "-threads",
            "2",
            "-i",
            str(Path(folder) / f"{seq}.mp4"),
            "-t",
            "6",
            "-filter_threads",
            "2",
            "-vf",
            "fps=30",
            "-an",
            "-threads",
            "2",
            "-preset",
            "veryfast",
            "-crf",
            "14",
            "-c:v",
            "libx264",
            str(source),
        ],
        check=True,
    )
    dest = tmp_path / case
    with httpx.Client(base_url=url, timeout=1200, trust_env=False) as client:
        row = edit(client, upload(client, [source]), brief, dest)
    assert row["frames"] == 180 and "track_matte" in row["source"]
    # 5 fps benchmark input held for six frames at 30 fps. Skip the selection frame.
    ann = Path(data) / "Annotations" / seq / "1"
    meta = json.loads((Path(data) / "meta_expressions.json").read_text())["videos"]
    names = meta[seq]["frames"]
    start = names.index(sorted(ann.glob("*.png"))[0].stem)
    capture = cv2.VideoCapture(str(dest / "output.mp4"))
    values = []
    try:
        for i in range(180):
            assert capture.grab()
            if i < 6 or i % 6 != 2:
                continue
            tag = ann / (names[start + i // 6] + ".png")
            if not tag.exists():
                continue
            truth = (cv2.imread(str(tag), 0) > 127).astype(np.uint8)
            ok, image = capture.retrieve()
            assert ok
            grey = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
            # The original 4:3 clip is pillarboxed in the 16:9 delivery.
            h, w = grey.shape
            aspect = truth.shape[1] / truth.shape[0]
            cw, ch = min(w, round(h * aspect)), min(h, round(w / aspect))
            x, y = (w - cw) // 2, (h - ch) // 2
            pred = cv2.resize(grey[y : y + ch, x : x + cw], truth.shape[::-1])
            values.append(measures(truth, (pred > 127).astype(np.uint8))["iou"])
    finally:
        capture.release()
    print(case, "attempts", row["attempts"], "labelled_frames", len(values), "IoU", np.mean(values))
    assert len(values) == 29 and np.mean(values) >= 0.5
