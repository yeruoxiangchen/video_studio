"""Offline judge contracts: grounded scores, blind prompts and reproducible resumption."""

import copy

import pytest

from scripts.judge_protocol import (
    CASE_RUBRICS,
    audit_verdict,
    blind_payload,
    fingerprint,
    repurpose_instruction,
    score_coverage,
    validate_plan,
)


def test_prompt_keeps_actual_output_but_hides_old_scores_and_retrieval_labels():
    case = {
        "id": "r1",
        "kind": "retrieval",
        "query": "a dog running",
        "hypothesis": "actual selected clip",
        "labels": ["gold-video"],
        "old_reward": 1.0,
        "baseline_name": "accepted",
        "model_name": "producer",
    }
    payload = blind_payload(case)
    assert payload == {"query": "a dog running", "hypothesis": "actual selected clip"}


def test_scored_dimension_requires_a_supplied_evidence_id():
    dimensions = CASE_RUBRICS["retrieval"]
    result = {
        "dimensions": [
            {"name": n, "score": 5, "evidence": ["invented-frame"], "reason": "matches"}
            for n in dimensions
        ]
    }
    with pytest.raises(ValueError, match="evidence"):
        audit_verdict(result, "retrieval", {"output@1.000"})
    for row in result["dimensions"]:
        row["evidence"] = ["output@1.000"]
    assert audit_verdict(result, "retrieval", {"output@1.000"}) == result


def test_unassessable_has_null_score_and_reason():
    result = {
        "dimensions": [
            {"name": n, "score": None, "evidence": [], "reason": "No readable detail"}
            for n in CASE_RUBRICS["editing"]
        ]
    }
    assert audit_verdict(result, "editing", set()) == result
    result["dimensions"][0]["score"] = 6
    with pytest.raises(ValueError):
        audit_verdict(result, "editing", set())


def test_missing_or_duplicate_dimensions_are_an_error():
    with pytest.raises(ValueError, match="dimensions"):
        audit_verdict({"dimensions": []}, "translation", {"source_text"})


def test_reuse_key_changes_with_model_protocol_and_evidence():
    case = {"kind": "editing", "instruction": "shorten", "media_sha256": "aaa"}
    original = copy.deepcopy(case)
    key = fingerprint(case, "model@revision", "rubric1")
    assert key == fingerprint(original, "model@revision", "rubric1")
    assert key != fingerprint(case, "model@newrevision", "rubric1")
    assert key != fingerprint(case, "model@revision", "rubric2")
    case["media_sha256"] = "bbb"
    assert key != fingerprint(case, "model@revision", "rubric1")


def test_repurpose_preserves_full_creative_brief_and_allows_trimming():
    brief = "Deliver a 9:16 trailer, exactly 30 seconds. Use original dialogue."
    instruction = repurpose_instruction(brief)
    assert brief in instruction
    assert "完整原片" not in instruction
    assert "裁剪" in instruction


def test_model_plan_must_use_real_source_bounds_and_target_runtime():
    good = {
        "clips": [
            {"start": 2.0, "end": 8.0, "caption": "one"},
            {"start": 12.0, "end": 16.0, "caption": "two"},
        ]
    }
    assert validate_plan(good, 20, 10) == good
    bad = copy.deepcopy(good)
    bad["clips"][0]["end"] = 25
    with pytest.raises(ValueError, match="bounds"):
        validate_plan(bad, 20, 10)
    with pytest.raises(ValueError, match="duration"):
        validate_plan(good, 20, 15)


def test_report_keeps_missing_and_unassessable_separate_from_scored():
    rows = [
        {
            "case_id": "a",
            "state": "scored",
            "verdict": {
                "dimensions": [{"name": "visible", "score": 5}, {"name": "unseen", "score": None}]
            },
        },
        {"case_id": "b", "state": "error"},
    ]
    actual = score_coverage(["a", "b", "c"], rows)
    assert actual == {
        "expected": 3,
        "scored": 1,
        "errors": ["b"],
        "missing": ["c"],
        "unassessable_dimensions": 1,
    }
