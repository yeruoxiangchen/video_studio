"""Test only compilation and receipt validation. No Resolve process is simulated."""

import ast
from pathlib import Path

import pytest
from camcat.resolve.context import ResolveError
from camcat.resolve.overlay import OverlayPlan, overlay_spec
from camcat.resolve.write import apply_script, verify_receipt
from test_resolve_overlay import edited, target


def plan():
    spec = overlay_spec(edited(), target())
    path = Path("/media/剪辑 ');print(1)#\n") / (spec.copy_name + ".mov")
    return OverlayPlan(spec=spec, media_path=path, media_sha256="a" * 64)


def test_only_typed_data_enters_a_fixed_write_script():
    job = plan()
    tree = ast.parse(apply_script(job))
    # Nothing in the filename can introduce code. All parameters form one literal.
    data = ast.literal_eval(tree.body[-1].value.args[-1])
    assert data["path"] == str(job.media_path)
    assert data["clip_id"] == "item-2"
    assert data["clip_info"] == {
        "mediaType": 1,
        "trackIndex": 2,
        "startFrame": 0,
        "endFrame": 75,
        "recordFrame": 90125,
    }
    methods = {
        node.func.attr
        for node in ast.walk(tree)
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Attribute)
        and not node.func.attr.startswith("Get")
    }
    assert {"ImportMedia", "DuplicateTimeline", "AppendToTimeline", "AddTrack"} <= methods
    calls = {
        n.func.attr: n
        for n in ast.walk(tree)
        if isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute)
    }
    assert "GetSettings" in calls and "GetSetting" not in calls
    assert ast.unparse(calls["ImportMedia"].args[0]) == "[{'FilePath': job['path']}]"
    assert not any(name.startswith(("Delete", "SetClip", "SetTrack", "Save")) for name in methods)
    assert not any(isinstance(node, (ast.Import, ast.ImportFrom)) for node in ast.walk(tree))


def evidence(job):
    return {
        "copy_id": "copy",
        "copy_name": job.spec.copy_name,
        "original_id": "resolve-tl",
        "track": 2,
        "start": 90125,
        "end": 90200,
        "same_media": True,
        "audio_unchanged": True,
        "v1_unchanged": True,
        "restored": True,
    }


def test_verified_readback_requires_copy_identity_duration_and_unchanged_tracks():
    job = plan()
    floats = verify_receipt(job, {**evidence(job), "start": 90125.0, "end": 90200.0})
    assert type(floats.start) is int and type(floats.end) is int
    receipt = verify_receipt(job, {"result": evidence(job)})
    assert receipt.copy_id == "copy" and receipt.end - receipt.start == 75
    for bad in (
        {"copy_id": "resolve-tl"},
        {"copy_name": "other"},
        {"track": 1},
        {"start": 90126},
        {"end": 90201},
        {"same_media": False},
        {"audio_unchanged": False},
        {"v1_unchanged": False},
        {"restored": False},
        {"original_id": "other"},
    ):
        with pytest.raises(ResolveError) as problem:
            verify_receipt(job, {**evidence(job), **bad})
        assert problem.value.code == "readback_failed"


@pytest.mark.parametrize(
    "reason", ["target_changed", "track_busy", "duplicate_exists", "import_failed", "append_failed"]
)
def test_native_rejections_keep_the_problem_and_identify_the_copy(reason):
    job = plan()
    with pytest.raises(ResolveError) as problem:
        verify_receipt(job, {"result": {"problem": reason}})
    assert problem.value.code == reason and job.spec.copy_name in str(problem.value)
