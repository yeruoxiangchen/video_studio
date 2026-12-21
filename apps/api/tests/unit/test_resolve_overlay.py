"""Local alignment, media preparation and readback rules. No simulated Resolve service."""

import json
import os
import subprocess
from pathlib import Path

import pytest
from camcat.resolve.context import ResolveError
from camcat.resolve.overlay import OverlayPlan, overlay_spec, validate_plan
from camcat.schemas import EditingSessionResponse
from test_resolve_context import session, timeline


def edited(**changes):
    raw = session().model_dump()
    source = {
        "source_id": "library",
        "origin": "licensed_library",
        "storage_key": "mdn-cc0-flower.mp4",
        "retention_class": "library",
        "metadata": {
            "source_url": "https://github.com/mdn/interactive-examples/blob/"
            "13024db581b08fae11a0ca229497198b9b0534e7/live-examples/media/cc0-videos/flower.mp4",
            "license_name": "CC0-1.0",
            "playback_url": "private-link",
        },
    }
    raw["state"]["sources"].append(source)
    last = raw["state"]["timeline"]["tracks"][0]["segments"][1]
    last.update(source_id="library", source_start_us=1_000_000)
    last.update(changes)
    return EditingSessionResponse.model_validate(raw)


def target(**changes):
    options = {
        "project_id": "resolve-project",
        "timeline_id": "resolve-tl",
        "clip": {"item_id": "item-2", "track": 1, "start": 90125, "end": 90200},
    }
    return timeline(**{**options, **changes})


def test_derive_overlay_from_the_revised_agent_session():
    spec = overlay_spec(edited(), target())
    assert (spec.base_version, spec.shot, spec.segment_id, spec.source_id) == (
        7,
        2,
        "shot-1",
        "library",
    )
    assert (spec.start_frame, spec.frame_count, spec.source_start_us) == (90125, 75, 1_000_000)
    assert "private-link" not in spec.model_dump_json()
    assert spec.copy_name == overlay_spec(edited(), target(timecode="01:00:05:17")).copy_name
    assert spec.copy_name != overlay_spec(edited(), target(timeline_id="other")).copy_name


def test_missing_ids_and_transient_or_unlicensed_media_are_not_durable_outputs():
    with pytest.raises(ResolveError, match="快照"):
        overlay_spec(edited(), timeline())
    with pytest.raises(ResolveError, match="临时"):
        overlay_spec(session(), target())
    draft = edited()
    draft.state.sources[-1].metadata.pop("license_name")
    with pytest.raises(ResolveError, match="授权"):
        overlay_spec(draft, target())


def test_retimed_shot_keeps_the_original_timeline_length():
    spec = overlay_spec(edited(source_duration_us=4_500_000, speed=1.5), target())
    assert spec.speed == 1.5 and spec.frame_count == 75


def test_no_unintended_crop_or_pan_is_dropped():
    with pytest.raises(ResolveError, match="变换"):
        overlay_spec(edited(transform={"x": 0.1}), target())


def test_old_session_or_changed_media_reference_cannot_apply():
    draft = edited()
    plan = OverlayPlan(
        spec=overlay_spec(draft, target()),
        media_path=Path("/local/clip.mov"),
        media_sha256="1" * 64,
    )
    for changed in (
        draft.model_copy(update={"state_version": 8}),
        edited(source_start_us=1_100_000),
    ):
        with pytest.raises(ResolveError) as exc:
            validate_plan(plan, changed)
        assert exc.value.code == "stale_session"


def test_staging_checks_local_media_roots_and_requires_an_explicit_playback_url():
    from camcat.resolve.stage import local_media, playback_url

    source = edited().state.sources[-1]
    with pytest.raises(ResolveError, match="目录"):
        local_media(Path("/work/library"), "../outside.mp4")
    source.metadata.pop("playback_url")
    with pytest.raises(ResolveError, match="播放"):
        playback_url(source)


@pytest.mark.integration
def test_real_ffmpeg_prepares_exact_silent_cut_and_detects_replaced_file(tmp_path, capsys):
    root = os.environ.get("CAMCAT_RESOLVE_TEST_MEDIA")
    if not root:
        pytest.skip("set CAMCAT_RESOLVE_TEST_MEDIA to the licensed MDN media directory")
    from camcat.resolve.__main__ import main

    draft, snapshot = tmp_path / "edited.json", tmp_path / "inspect.json"
    draft.write_text(edited().model_dump_json(), encoding="utf-8")
    snapshot.write_text(target().model_dump_json(), encoding="utf-8")
    assert (
        main(
            [
                "plan",
                "--session",
                str(draft),
                "--snapshot",
                str(snapshot),
                "--media-root",
                root,
                "--output-dir",
                str(tmp_path),
            ]
        )
        == 0
    )
    output = capsys.readouterr()
    assert "private-link" not in output.out
    plan = OverlayPlan.model_validate_json(output.out)
    path = plan.media_path
    assert path.parent == tmp_path
    probe = subprocess.check_output(
        [
            "ffprobe",
            "-v",
            "error",
            "-count_frames",
            "-show_entries",
            "stream=codec_type,nb_read_frames,avg_frame_rate",
            "-of",
            "json",
            str(path),
        ]
    )
    assert json.loads(probe)["streams"] == [
        {"codec_type": "video", "avg_frame_rate": "25/1", "nb_read_frames": "75"}
    ]
    validate_plan(plan, edited())
    saved = tmp_path / "plan.json"
    saved.write_text(output.out, encoding="utf-8")
    newer = edited().model_copy(update={"state_version": 8})
    draft.write_text(newer.model_dump_json(), encoding="utf-8")
    assert main(["apply", "--plan", str(saved), "--session", str(draft)]) == 1
    assert json.loads(capsys.readouterr().err)["code"] == "stale_session"
    path.write_bytes(b"changed after review")
    with pytest.raises(ResolveError) as exc:
        validate_plan(plan, edited())
    assert exc.value.code == "media_changed"


@pytest.mark.integration
def test_short_real_source_never_publishes_a_partial_file(tmp_path):
    root = os.environ.get("CAMCAT_RESOLVE_TEST_MEDIA")
    if not root:
        pytest.skip("set CAMCAT_RESOLVE_TEST_MEDIA to the licensed MDN media directory")
    from camcat.resolve.stage import stage_overlay

    with pytest.raises(ResolveError) as error:
        stage_overlay(
            edited(source_start_us=4_500_000), target(), media_root=Path(root), output_dir=tmp_path
        )
    assert error.value.code == "conform_failed" and not list(tmp_path.iterdir())
