"""Compile the native commands and validate recorded fields without a Resolve server."""

import ast
from pathlib import Path
from uuid import UUID

import pytest
from camcat.domain.project import Canvas
from camcat.resolve.assembly import (
    assembly_script,
    check_assembly,
    read_job,
    read_status,
    render_script,
    status_script,
)
from camcat.resolve.bundle import Cue, Shot, Stem, TimelineBundle
from camcat.resolve.context import ResolveError
from pydantic import ValidationError


def bundle():
    return TimelineBundle(
        session_id=UUID(int=1),
        base_version=2,
        state_digest="a" * 64,
        canvas=Canvas(width=960, height=540, fps_num=25, fps_den=1),
        frames=75,
        shots=[
            Shot(file="shot-0000.mov", start=0, frames=35, segment_id="one"),
            Shot(file="shot-0001.mov", start=35, frames=40, segment_id="two"),
        ],
        audio=[
            Stem(file="audio-00.wav", name="原声", role="original"),
            Stem(file="audio-01.wav", name="旁白", role="dialogue"),
        ],
        cues=[Cue(start=10, end=43, text="Welcome to CamCat.")],
        hashes={
            k: "a" * 64
            for k in (
                "shot-0000.mov",
                "shot-0001.mov",
                "audio-00.wav",
                "audio-01.wav",
                "preview.mp4",
                "captions.srt",
            )
        },
    )


def measurements(plan):
    return {
        "project_id": "p",
        "timeline_id": "tl",
        "name": plan.name,
        "frames": 75,
        "video": [[0, 35], [35, 75]],
        "audio": [[0, 75], [0, 75]],
        "captions": [[10, 43, "Welcome to CamCat."]],
        "restored": True,
        "same_media": True,
    }


def test_assembly_only_takes_paths_as_data_and_does_not_rewrite_existing_tracks():
    folder = Path("/work/O'Brien/new")
    tree = ast.parse(assembly_script(bundle(), folder, "project'\n"))
    data = ast.literal_eval(tree.body[-1].value.args[-1])
    assert data["project"] == "project'\n"
    assert data["shots"] == [
        [str(folder / "shot-0000.mov"), 0, 35],
        [str(folder / "shot-0001.mov"), 35, 40],
    ]
    assert data["subtitle"] == str(folder / "captions.srt")
    calls = {
        node.func.attr
        for node in ast.walk(tree)
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)
    }
    assert {"CreateEmptyTimeline", "AddTrack", "AppendToTimeline", "GetItemListInTrack"} <= calls
    assert {"GetSettings", "SetSettings"} <= calls
    assert not {"GetSetting", "SetSetting"} & calls
    imports = [
        ast.unparse(n.args[0])
        for n in ast.walk(tree)
        if isinstance(n, ast.Call)
        and isinstance(n.func, ast.Attribute)
        and n.func.attr == "ImportMedia"
    ]
    assert imports == ["[{'FilePath': path}]"]
    assert not any(name.startswith(("Delete", "Remove", "StartRendering")) for name in calls)


def test_incorrect_cut_audio_caption_or_restore_state_rejects_assembly():
    plan = bundle()
    receipt = check_assembly(plan, {"result": measurements(plan)})
    assert receipt.timeline_id == "tl" and receipt.frames == 75
    for changes in (
        {"video": [[0, 36], [36, 75]]},
        {"audio": [[0, 75]]},
        {"captions": [[11, 44, "Welcome to CamCat."]]},
        {"captions": [[10, 43, "wrong text"]]},
        {"restored": False},
        {"same_media": False},
        {"frames": 76},
        {"name": "other"},
    ):
        with pytest.raises(ResolveError, match="回读"):
            check_assembly(plan, {**measurements(plan), **changes})


@pytest.mark.parametrize("lane", ["shots", "audio"])
def test_swapping_filenames_does_not_pass_just_because_all_hashes_exist(lane):
    data = bundle().model_dump()
    first, second = data[lane]
    first["file"], second["file"] = second["file"], first["file"]
    with pytest.raises(ValidationError, match="file order"):
        TimelineBundle.model_validate(data)


def test_render_starts_only_the_new_job_and_reports_its_actual_status():
    plan = bundle()
    receipt = check_assembly(plan, measurements(plan))
    tree = ast.parse(render_script(receipt, Path("/work/renders"), "My preset"))
    starts = [
        n
        for n in ast.walk(tree)
        if isinstance(n, ast.Call)
        and isinstance(n.func, ast.Attribute)
        and n.func.attr == "StartRendering"
    ]
    assert len(starts) == 1 and ast.unparse(starts[0].args[0]) == "[job_id]"
    job = read_job(receipt, {"result": {"job_id": "job-1", "started": True}})
    assert job.job_id == "job-1" and job.project_id == "p"
    status = ast.parse(status_script(job))
    assert not any(
        isinstance(n, ast.Attribute) and n.attr == "StartRendering" for n in ast.walk(status)
    )
    state = read_status(job, {"result": {"status": "Rendering", "percent": 35}})
    assert state.status == "Rendering" and state.percent == 35
    with pytest.raises(ResolveError):
        read_job(receipt, {"job_id": "job-2", "started": False})
    with pytest.raises(ResolveError):
        read_status(job, {"result": {}})
