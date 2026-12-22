"""Geometry, protected reference and branch acceptance use no model or target labels."""

import numpy as np

from services.local_models.identity import Evidence, Signature, allow_switch, decide


def test_full_frame_correspondence_rejects_context_and_preserves_the_first_ref() -> None:
    frame = np.zeros((8, 12, 3), np.float32)
    frame[:] = [0, 1, 0]
    frame[3:5, 2:4] = [1, 0, 0]
    mask = np.zeros((80, 120), np.uint8)
    mask[30:50, 20:40] = 255
    locked = Signature.capture(frame, mask)
    original = locked.positive.copy()
    frame[:] = [0, 1, 0]
    assert locked.compare(frame, mask).point is None
    frame[3:5, 8:10] = [1, 0, 0]
    moved = locked.compare(frame, mask)
    assert moved.point and 80 <= moved.point[0] < 100
    assert moved.support < 0.1
    assert np.array_equal(locked.positive, original)
    # Two equally good but spatially separated candidates need human review.
    frame[3:5, 2:4] = [1, 0, 0]
    assert locked.compare(frame, mask).point is None


def test_drift_repair_must_have_an_independent_margin_over_the_incumbent() -> None:
    good = Evidence(0.75, 0.46, (22, 44))
    drift = Evidence(0.11, 0.04, (22, 44))
    assert decide(good, good) == "keep"
    assert decide(drift, good) == "replace"
    assert decide(drift, drift) == "uncertain"
    assert decide(None, drift) == "missing"
    assert decide(None, good) == "recover"
    assert decide(good, None) == "keep"


def test_uncertain_full_frame_reference_has_no_false_background_match() -> None:
    grid = np.zeros((5, 6, 3), np.float32)
    grid[:] = [0, 0, 1]
    template = Signature.capture(grid, np.full((30, 30), 255, np.uint8))
    assert template.compare(grid, np.zeros((30, 30), np.uint8)).point is None


def test_nonempty_switch_needs_strong_drift_and_crop_confirmation() -> None:
    # The full canvas can favour a distractor even when the track is correct.
    assert not allow_switch(Evidence(0.40, 0.06, None), 0.55, 0.26)
    assert not allow_switch(Evidence(0.23, 0.06, None), 0.57, 0.74)
    assert not allow_switch(Evidence(0.14, 0.04, None), 0.57, 0.51)
    assert not allow_switch(Evidence(0.14, 0.04, None), 0.13, 0.19)
    assert allow_switch(Evidence(0.14, 0.04, None), 0.29, 0.59)
    assert not allow_switch(Evidence(0.14, 0.04, None), 0.29, 0.79, area_ratio=25)


def test_tiny_subjects_have_context_dominated_tokens_and_cannot_prompt_recovery() -> None:
    features = np.zeros((12, 12, 3), np.float32)
    features[:] = [0, 1, 0]
    features[2, 4] = [1, 0, 0]
    mask = np.zeros((120, 120), np.uint8)
    mask[20:30, 40:50] = 255
    anchor = Signature.capture(features, mask)
    assert anchor.compare(features, mask).point is None


def test_losing_the_challenger_must_not_automatically_restore_a_rejected_track() -> None:
    from services.local_models.identity import Incumbent

    track = Incumbent()
    weak = Evidence(0.14, 0.05, None)
    assert track.usable(weak)
    track.rejected = True
    assert not track.usable(weak)
    assert not track.usable(None)
    assert not track.usable(Evidence(0.34, 0.14, None))
    assert track.usable(Evidence(0.64, 0.31, None))
    assert not track.rejected
