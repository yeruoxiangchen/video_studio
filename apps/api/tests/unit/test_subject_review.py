"""Only the coordinates chosen consistently from observed candidates can replace a target."""

from typing import Any, Literal

import pytest
from camcat.domain.frame_effect import Tracked
from videostudio.program import execute
from videostudio.subject_review import Vote, corrected_program, resolve, validate_options


def vote(
    position: Literal["leftmost", "rightmost", "between", "none"] = "none",
    match: Literal["yes", "no", "uncertain"] = "yes",
) -> Vote:
    return Vote(position=position, reason="能看到候选的衣服", match=match)


def test_localization_requires_an_explicit_unique_separated_region() -> None:
    options = [[0.4, 0, 0.55, 0.5], [0.8, 0, 0.95, 0.5]]
    right = vote("rightmost")
    assert resolve("最右边的人", options, [right, right]) == 1
    assert resolve("中间的人", options, [right, right]) is None
    assert resolve("穿黄衣服的观众", options, [right, right]) is None
    assert resolve("最右边的人", options, [right, vote()]) is None
    assert resolve("最右边的人", options, [right, vote("rightmost", "uncertain")]) is None
    assert resolve("最右边的人", options[::-1], [right, right]) is None
    assert resolve("最右边的人", [options[0], [0.42, 0.1, 0.55, 0.52]], [right, right]) is None
    trio = [options[1], options[0], [0, 0.3, 0.14, 0.49]]
    assert resolve("两只之间的那只", trio, [vote("between")] * 3) == 1


def test_without_a_position_the_current_subject_must_be_visibly_wrong() -> None:
    options = [[0.1, 0, 0.32, 0.5], [0.6, 0, 0.8, 0.5]]
    assert resolve("穿蓝衣的观众", options, [vote(match="no"), vote()]) == 1
    assert resolve("穿蓝衣的观众", options, [vote(match="uncertain"), vote()]) is None
    assert resolve("两个人", options, [vote(), vote()]) is None
    assert resolve("穿蓝衣的观众", options, []) is None


def test_invalid_and_background_candidates_cannot_enter_program() -> None:
    candidates = [[0.43, 0.12, 0.61, 0.78], [0.55, 0.15, 0.95, 0.98]]
    assert len(validate_options(candidates)) == 2
    for bad in ([0, 0, 5, 6], [0, 0, float("nan"), 0.2], [0.5, 0, 0.5, 0.8], ["0", 0, 1, 1]):
        assert validate_options([candidates[0], bad]) == []
    assert validate_options([[0, 0, 1, 1]]) == []


def test_a_group_or_part_detection_is_not_a_fourth_individual() -> None:
    subjects = [
        [0.490, 0.449, 0.623, 0.599],
        [0.237, 0.279, 0.386, 0.560],
        [0.409, 0.442, 0.524, 0.580],
    ]
    # A fourth proposal can be the group or a fragment between two neighbours.
    assert validate_options([*subjects, [0.24, 0.27, 0.63, 0.60]]) == subjects
    assert validate_options([*subjects, [0.371, 0.378, 0.425, 0.507]]) == subjects
    distant = [0.74, 0.25, 0.79, 0.3]
    assert validate_options([*subjects, distant]) == [*subjects, distant]
    assert validate_options([subjects[0], subjects[0]]) == []


def test_repair_replays_only_the_selected_geometry_and_preserves_every_other_parameter() -> None:
    facts: list[dict[str, Any]] = [{"shot": 1}]
    proposal = execute(
        "arrange([1])\nedit('track_mosaic',shot=1,target='man in red',pick='left',"
        "pad=4,first_frame=11,last_frame=40,target_detail=0.45)",
        facts,
    )
    rect = [0.55, 0.15, 0.95, 0.98]
    fixed = execute(corrected_program(proposal, rect), facts)
    a = fixed.effects.actions[0]
    assert isinstance(a, Tracked)
    assert a.target is None and a.pick == "best"
    assert a.x == 0.55 and a.w == pytest.approx(0.40) and a.h == pytest.approx(0.83)
    assert fixed.order == [1] and a.pad == 4 and a.target_detail == 0.45
    assert (a.first_frame, a.last_frame) == (11, 40)
    with pytest.raises(ValueError):
        corrected_program(fixed, rect)
    with pytest.raises(ValueError):
        corrected_program(proposal, [0, 0, 1.01, 1])
