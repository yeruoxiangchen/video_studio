"""Numeric cases for proposal fusion and conservative reacquisition."""

import numpy as np

from services.local_models.subject_choice import choose


def test_clothing_with_an_action_can_recall_both_people_for_visual_review() -> None:
    from services.local_models.subject_choice import grounding_phrase

    assert grounding_phrase("man in yellow shirt raising hand to shade eyes") == (
        "man in yellow shirt"
    )
    assert grounding_phrase("woman wearing a blue coat who is waving") == (
        "woman wearing a blue coat"
    )
    assert grounding_phrase("man in a hat on a boat") == "man in a hat on a boat"
    assert grounding_phrase("woman in a green sweater") == "woman in a green sweater"
    assert grounding_phrase("dog catching a ball") == "dog catching a ball"
    assert grounding_phrase("boy in blue running shoes") == "boy in blue running shoes"
    assert grounding_phrase("man in a green jacket with his arms raised") == (
        "man in a green jacket"
    )


def test_nearby_same_class_proposals_can_be_disambiguated_by_appearance():
    boxes = np.array([[10, 0, 55, 55], [80, 0, 120, 55]])
    scores = np.array([0.75, 0.73])
    assert choose(boxes, scores, np.array([-6.0, -3.0]), "best", None) == 1
    assert choose(boxes, scores, np.array([-6.0, -6.0]), "left", None) == 0
    assert choose(boxes, scores, np.array([-6.0, -6.0]), "right", None) == 1
    assert choose(boxes, scores, np.array([-6.0, -6.0]), "largest", None) == 0


def test_wait_for_entry_when_the_detector_only_matches_the_background_or_class():
    boxes = np.array([[10, 10, 60, 90], [10, 10, 50, 40]])
    scores = np.array([0.78, 0.21])
    assert choose(boxes, scores, np.array([-12.0, -9.0]), "best", None) is None
    assert choose(boxes, scores, np.array([-2.5, -9.0]), "best", None) == 0


def test_person_prompt_uses_the_enclosing_person_instead_of_the_matching_coat():
    from services.local_models.subject_choice import subject_extent

    boxes = np.array([[30, 10, 80, 110], [32, 49, 78, 110], [0, 0, 160, 120]])
    scores = np.array([0.66, 0.27, 0.88])
    assert subject_extent("woman in a green coat", boxes, scores, 1) == 0
    assert subject_extent("green coat", boxes, scores, 1) == 1
    assert subject_extent("woman's face", boxes, scores, 1) == 1
    assert subject_extent("woman in a green coat", boxes, scores, 0) == 0
    assert subject_extent("man in black", boxes, scores, 0) == 0


def test_lost_instance_requires_visual_agreement_even_if_position_matches():
    boxes = np.array([[0, 0, 55, 55], [75, 0, 120, 55]])
    scores = np.array([0.86, 0.77])
    sim = np.array([-4.0, -4.0])
    assert choose(boxes, scores, sim, "left", np.array([0.41, 0.89])) == 1
    assert choose(boxes, scores, sim, "left", np.array([0.51, 0.36])) is None
    assert choose(boxes, scores, sim, "best", np.array([0.8, 0.8])) is None


def test_missing_and_spurious_masks_are_both_counted_in_spatiotemporal_quality():
    from scripts.score_tracking import summarize_presence

    # Frame 1 is the shared selection frame. GT at 2, 4. Predictions at 2, 3.
    scores = [{"frame": 2, "iou": 0.8}, {"frame": 4, "iou": 0.0}]
    row = summarize_presence(scores, {1, 2, 3}, 5)
    assert row["missed"] == row["spurious"] == 1
    assert row["absent"] == 2 and row["visible"] == 2
    assert row["temporal_iou"] == 1 / 3
    assert row["video_iou"] == 0.8 / 3
    assert row["reappearances"] == 1 and row["recovered"] == 0


def test_recovery_window_stops_at_next_disappearance_and_counts_sustained_hits() -> None:
    from scripts.score_tracking import summarize_presence

    metrics = [
        {"frame": f, "iou": v}
        for f, v in [(2, 1), (4, 0), (6, 0), (7, 0.7), (8, 0.8), (9, 0.6), (11, 0.8)]
    ]
    row = summarize_presence(metrics, {1, 2, 7, 8, 9, 11}, 11)
    assert row["reappearances"] == 3
    assert row["recovered"] == 1
    assert row["within_second"] == 2
    assert row["sustained"] == 1


def test_audit_of_real_films_uses_fixed_locations_independent_of_the_model():
    from scripts.score_long_edits import audit_frame

    raw = np.zeros((432, 768, 3), np.uint8)
    edited = raw.copy()
    edited[235:257, 650:675] = 200
    result = audit_frame("shop", 151, raw, edited)
    assert result["head_mae"] > 70 and result["shelf_mae"] == 0
    assert audit_frame("shop", 150, raw, edited) is None
    assert audit_frame("drive", 5, raw, raw + 51)["luma"] == 0.2
