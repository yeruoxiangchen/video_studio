from uuid import UUID

import pytest
from camcat.resolve.agent import revision_request, verify_revision
from camcat.resolve.context import ResolveError
from test_resolve_context import session, timeline
from test_resolve_overlay import edited, target


def test_submission_is_bound_to_the_current_clip_and_version_and_has_no_project_names():
    request = revision_request(session(), target(), "把当前镜头换成花朵，保留原声")
    assert request.model_dump(exclude_defaults=True) == {
        "base_version": 7,
        "instruction": "把第2个镜头换成花朵，保留原声",
    }
    with pytest.raises(ResolveError, match="快照"):
        revision_request(session(), timeline(), "替换当前镜头")


def test_only_a_new_version_with_the_intended_replacement_can_proceed():
    initial = session()
    after = edited().model_copy(update={"state_version": 8})
    verify_revision(initial, after, target())
    for invalid in [
        after.model_copy(update={"editing_session_id": UUID(int=2)}),
        after.model_copy(update={"state_version": 7}),
        initial.model_copy(update={"state_version": 8}),
    ]:
        with pytest.raises(ResolveError, match="改稿"):
            verify_revision(initial, invalid, target())


def test_a_change_to_another_primary_shot_blocks_local_export():
    after = edited().model_copy(update={"state_version": 8})
    shots = after.state.timeline.tracks[0].segments
    shots[0] = shots[0].model_copy(update={"source_start_us": 2_000_000})
    with pytest.raises(ResolveError, match="改稿"):
        verify_revision(session(), after, target())


@pytest.mark.parametrize(
    "instruction",
    [
        "剪掉当前镜头并删除全部字幕",
        "把当前镜头和第1个镜头换成花朵",
    ],
)
def test_revise_rejects_wider_edits_before_any_session_change(instruction):
    with pytest.raises(ResolveError, match="画面替换"):
        revision_request(session(), target(), instruction)
