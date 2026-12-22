import json
import os
import subprocess
from pathlib import Path

import cv2
import numpy as np
import pytest
from camcat.rendering.fingerprint import probe_json
from pydantic import ValidationError


def plan():
    return {
        "width": 320,
        "height": 180,
        "fps": 30,
        "frames": 36,
        "layers": [
            {"id": "paper", "kind": "fill", "start": 0, "end": 36, "color": "#eeeeee"},
            {
                "id": "logo",
                "kind": "picture",
                "start": 6,
                "end": 30,
                "source": "media/blue.png",
                "rect": [0, 0, 0.5, 1],
                "to_rect": [0.5, 0, 0.5, 1],
            },
        ],
        "audio": [
            {"id": "read", "role": "voice", "source": "media/voice.wav", "start": 0, "end": 36},
            {
                "id": "ding",
                "role": "sfx",
                "source": "media/voice.wav",
                "start": 15,
                "end": 21,
                "offset": 0.5,
                "gain_db": -12.0,
                "fade_out": 0.05,
            },
        ],
    }


def test_composition_has_one_clock_and_edit_list():
    from videostudio.composition import Composition

    recipe = Composition.model_validate(plan())
    edl = recipe.edl()
    assert edl["timeline"]["duration_s"] == 1.2
    (shot,) = edl["video_items"]
    assert (shot["record_in_s"], shot["record_out_s"]) == (0.2, 1)
    assert shot["layout"]["keyframes"][-1]["rect"] == [0.5, 0.0, 0.5, 1.0]
    sound = edl["audio_items"][1]
    assert (sound["source_in_s"], sound["source_out_s"]) == (0.5, 0.7)
    assert sound["fade_out_s"] == 0.05 and sound["record_in_s"] == 0.5
    for changes in (
        {"source": "../escape.png"},
        {"end": 38},
        {"id": "read"},
        {"to_rect": [0, 0, -1, 1]},
    ):
        invalid = plan()
        invalid["layers"][1].update(changes)
        with pytest.raises(ValidationError):
            Composition.model_validate(invalid)


def test_composition_rejects_external_symlinks(tmp_path: Path):
    from videostudio.composition import Composition

    media = tmp_path / "media"
    media.mkdir()
    (tmp_path / "external.png").write_bytes(b"external")
    (media / "blue.png").symlink_to(tmp_path / "external.png")
    with pytest.raises(ValueError, match="素材"):
        Composition.model_validate(plan()).assets(media)


@pytest.mark.skipif(not os.getenv("VIDEOSTUDIO_REMOTION_TEMPLATE"), reason="需要本地 Remotion")
def test_compose_cli_renders_layer_motion_and_stereo(tmp_path: Path):
    from videostudio.cli import main

    root = tmp_path / "assets"
    (root / "media").mkdir(parents=True)
    assert cv2.imwrite(str(root / "media/blue.png"), np.full((20, 20, 3), (255, 0, 0), np.uint8))
    subprocess.run(
        [
            "ffmpeg",
            "-v",
            "error",
            "-f",
            "lavfi",
            "-i",
            "sine=f=440:d=1.2",
            str(root / "media/voice.wav"),
        ],
        check=True,
    )
    project = tmp_path / "source.json"
    project.write_text(json.dumps(plan()))
    out = tmp_path / "out"
    assert (
        main(
            [
                "compose",
                "--timeline",
                str(project),
                "--media-root",
                str(root),
                "--output-dir",
                str(out),
            ]
        )
        == 0
    )
    movie = out / "final.mp4"
    video, audio = probe_json(movie, count_frames=True)["streams"]
    assert video["codec_name"] == "h264" and int(video["nb_read_frames"]) == 36
    assert audio["codec_name"] == "aac" and audio["channels"] == 2
    assert (out / "edl.json").is_file()
    assert json.loads((out / "project/timeline.json").read_text())["layers"][1]["id"] == "logo"
    cap = cv2.VideoCapture(str(movie))
    try:
        for n, expected in (
            (3, [False, False]),
            (6, [True, False]),
            (29, [False, True]),
            (30, [False, False]),
        ):
            cap.set(cv2.CAP_PROP_POS_FRAMES, n)
            ok, picture = cap.read()
            assert ok and [int(picture[80, x, 2]) < 30 for x in (40, 280)] == expected
    finally:
        cap.release()


def test_local_revision_moves_only_the_requested_text_start():
    from videostudio.composition import Composition
    from videostudio.composition_edit import Retime, revise

    raw = plan()
    raw["layers"].append({"kind": "text", "text": "26%", "id": "discount", "start": 9, "end": 29})
    score = Composition.model_validate(raw)
    edited = revise(score, Retime(layer="discount", seconds=0.2))
    assert edited.layers[-1].start == 15 and edited.layers[-1].end == 29
    assert edited.layers[:-1] == score.layers[:-1]
    assert edited.audio == score.audio and score.layers[-1].start == 9
    for layer, amount in [("read", 0.1), ("other", 0.2), ("discount", -1), ("discount", 1)]:
        with pytest.raises(ValueError):
            revise(score, Retime(layer=layer, seconds=amount))


def test_compose_rejects_unusable_sound_and_fractional_video_inpoints():
    from videostudio.composition import Composition

    empty = plan()
    empty["audio"][0]["source"] = ""
    with pytest.raises(ValidationError):
        Composition.model_validate(empty)
    video = plan()
    video["layers"][1].update(source="clip.mp4", offset=0.012)
    with pytest.raises(ValidationError, match="帧"):
        Composition.model_validate(video)
    video["layers"][1]["offset"] = 0.2
    assert Composition.model_validate(video).edl()["video_items"][0]["source_in_s"] == 0.2
