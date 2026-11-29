"""Duration compilation uses real source bounds and records each changed time range."""

import pytest

from scripts.repurpose_budget import fit_source_budget


def test_model_source_end_time_is_not_mistaken_for_output_duration():
    draft = {
        "clips": [{"start": 10.48, "end": 27.84}, {"start": 27.84, "end": 67.6}],
        "end_title": "Butter",
        "narration": "",
    }
    result, changes = fit_source_budget(draft, 182.6, 32)
    assert sum(c["end"] - c["start"] for c in result["clips"]) == pytest.approx(32)
    assert result["clips"][0] == draft["clips"][0]
    assert changes and draft["clips"][1]["end"] == 67.6


def test_short_draft_uses_available_source_context_without_speed_changes():
    draft = {"clips": [{"start": 2, "end": 6}, {"start": 8, "end": 10}]}
    result, changes = fit_source_budget(draft, 14, 10)
    assert sum(c["end"] - c["start"] for c in result["clips"]) == pytest.approx(10)
    assert all(0 <= c["start"] < c["end"] <= 14 for c in result["clips"])
    assert changes


def test_out_of_bounds_and_infeasible_plans_remain_errors():
    with pytest.raises(ValueError, match="bounds"):
        fit_source_budget({"clips": [{"start": 0, "end": 11}]}, 10, 8)
    with pytest.raises(ValueError, match="feasible"):
        fit_source_budget({"clips": [{"start": 0, "end": 10}]}, 10, 20)
