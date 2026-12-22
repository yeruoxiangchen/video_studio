"""Measure the actual downloaded MP4s from the two fixed Playwright Plus briefs."""

import os
from pathlib import Path

import cv2
import numpy as np
import pytest

pytestmark = pytest.mark.integration


def frames(path: Path) -> np.ndarray:
    cap = cv2.VideoCapture(str(path))
    result = []
    try:
        assert cap.isOpened(), path
        assert cap.get(cv2.CAP_PROP_FPS) == 30
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            result.append(cv2.resize(frame, (480, 270), interpolation=cv2.INTER_AREA))
    finally:
        cap.release()
    assert len(result) == 120
    return np.stack(result)


@pytest.mark.skipif(not os.getenv("VIDEOSTUDIO_PRODUCT_MP4"), reason="needs product.mp4")
def test_red_teapot_stays_visible_and_gets_larger():
    widths = []
    for image in frames(Path(os.environ["VIDEOSTUDIO_PRODUCT_MP4"])):
        h, s, v = cv2.split(cv2.cvtColor(image, cv2.COLOR_BGR2HSV))
        mask = (((h < 13) | (h > 167)) & (s > 105) & (v > 45)).astype(np.uint8)
        boxes = cv2.connectedComponentsWithStats(mask)[2][1:]
        assert len(boxes), f"no red subject at frame {len(widths)}"
        x, y, w, height, area = boxes[boxes[:, -1].argmax()]
        assert area > 500
        assert x > 1 and y > 1 and x + w < 479 and y + height < 269, len(widths)
        widths.append(w / 480)
    first, second = np.median(widths[:60]), np.median(widths[60:])
    print(f"Red subject width fractions {first:.3f} -> {second:.3f}")
    assert second > 1.15 * first


@pytest.mark.skipif(not os.getenv("VIDEOSTUDIO_CUP_MP4"), reason="needs plus.mp4 and retake.mp4")
def test_local_retake_changes_only_requested_interval():
    original = Path(os.environ["VIDEOSTUDIO_CUP_MP4"])
    first = frames(original).astype(np.float32)
    edited = frames(original.with_name("retake.mp4"))
    error = np.abs(first - edited).mean(axis=(1, 2, 3))
    print(f"First shot max frame MAE {error[:60].max():.2f}, second mean {error[60:].mean():.2f}")
    # Separate H.264 encodes can differ slightly near a cut.
    assert error[:60].max() < 3
    assert error[60:].mean() > 10


@pytest.mark.skipif(not os.getenv("VIDEOSTUDIO_PRODUCT_MP4"), reason="needs product.mp4")
def test_review_pair_keeps_reference_fixed_and_plays_entire_candidate(tmp_path):
    from camcat.media.ffmpeg import extract_visual_review_clip
    from PIL import Image
    from videostudio.creation import comparison_clip

    source = Path(os.environ["VIDEOSTUDIO_PRODUCT_MP4"])
    candidate = tmp_path / "candidate.mp4"
    extract_visual_review_clip(source, candidate, start=2, end=4)
    reference = tmp_path / "frame.png"
    Image.fromarray(frames(source)[0, :, :, ::-1]).save(reference)
    video = comparison_clip(candidate, reference, portrait=False)
    reader = cv2.VideoCapture(str(video))
    try:
        assert reader.get(cv2.CAP_PROP_FRAME_COUNT) / reader.get(cv2.CAP_PROP_FPS) == pytest.approx(
            2, abs=0.1
        )
        ok, start = reader.read()
        assert ok
        reader.set(cv2.CAP_PROP_POS_MSEC, 1400)
        ok, later = reader.read()
        assert ok
        left, right = np.hsplit(cv2.absdiff(start, later), 2)
        assert left.mean() < 2
        assert right.mean() > 2
    finally:
        reader.release()
