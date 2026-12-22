"""Do not award a passing edit to a source that already looks monochrome."""

import numpy as np


def test_counterfactual_scoring_requires_a_visible_edit_and_protected_frames():
    from scripts.benchmark_scoped_edits import assess

    # One-based frames 8 to 33, inclusive.
    source = np.full((90, 24, 40, 3), (50, 90, 180), np.uint8)
    edited = source.copy()
    edited[7:33] = 112
    assert assess("gray", source, edited)["outcome"] == "pass"
    assert assess("gray", source, source)["outcome"] == "fail"
    edited[6] = 112
    assert assess("gray", source, edited)["outcome"] == "fail"
    gray = np.full_like(source, 110)
    assert assess("gray", gray, gray)["outcome"] == "inconclusive"


def test_in_place_channel_collapse_fails_even_on_muted_footage():
    from scripts.benchmark_scoped_edits import assess

    source = np.full((90, 24, 40, 3), (100, 101, 102), np.uint8)
    source[:, 6:18, 10:30] = (71, 90, 109)
    wrong = source.copy()
    wrong[:, :, 10:30, 0] = source[:, :, 10:30, 2]
    assert assess("channels", source, wrong)["outcome"] == "fail"
    wrong[:, :, 10:30, 2] = source[:, :, 10:30, 0]
    assert assess("channels", source, wrong)["outcome"] == "pass"
