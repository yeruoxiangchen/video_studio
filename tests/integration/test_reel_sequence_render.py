"""Decode a real Remotion proxy to check source-time mapping, including slow motion."""

import os
import subprocess
from pathlib import Path

import cv2
import pytest

pytestmark = [
    pytest.mark.integration,
    pytest.mark.skipif(
        not os.getenv("VIDEOSTUDIO_REMOTION_TEMPLATE"), reason="needs a Remotion installation"
    ),
]


def test_proxy_and_delivery_render_the_subclip_after_the_requested_in_point(tmp_path: Path):
    from videostudio.compose import compose, mix_command, render_proxy
    from videostudio.composition import Composition, Layer, Sound
    from videostudio.reel_review import sample

    video = tmp_path / "rgb.mp4"
    cmd = ["ffmpeg", "-nostdin", "-v", "error", "-filter_complex_threads", "2"]
    for color in ["red", "lime", "blue"]:
        cmd.extend(["-f", "lavfi", "-i", f"color=c={color}:s=352x198:d=1:r=25"])
    subprocess.run(
        [*cmd, "-filter_complex", "concat=n=3:v=1:a=0", "-threads", "2", str(video)], check=True
    )
    subprocess.run(
        [
            "ffmpeg",
            "-v",
            "error",
            "-f",
            "lavfi",
            "-i",
            "sine=frequency=400:duration=3",
            str(tmp_path / "v.wav"),
        ],
        check=True,
    )
    score = Composition(
        width=352,
        height=198,
        fps=25,
        frames=75,
        audio=[Sound(id="v", role="voice", source="v.wav", start=0, end=75)],
        layers=[
            Layer(
                id="media",
                kind="picture",
                source="rgb.mp4",
                start=0,
                end=75,
                offset=1,
                playback_rate=0.5,
            )
        ],
    )
    mix = tmp_path / "mix.m4a"
    subprocess.run(mix_command(score, score.assets(tmp_path), mix), check=True)
    p = tmp_path / "preview.mp4"
    render_proxy(score, tmp_path, p, mix, lambda: None)
    f = tmp_path / "timeline.json"
    f.write_text(score.model_dump_json())
    delivery = compose(f, tmp_path, tmp_path / "full")
    for movie, fps in [(p, 10), (delivery.movie, 25)]:
        images = sample(movie, [0, int(1.7 * fps), int(2.4 * fps)])
        assert [max(range(3), key=lambda i: cv2.mean(image)[i]) for image in images] == [1, 1, 0]
    from videostudio.reel_judge import measure
    from videostudio.reel_motion import motion, show

    first = motion(p, [(0, 3)])
    second = motion(video, [(0, 3)])
    assert len(first) == len(second) == 18
    assert [max(range(3), key=lambda c: cv2.mean(second[j])[c]) for j in [0, 8, 16]] == [2, 1, 0]
    order = show(tmp_path / "pair.mp4", first, second)
    assert "top" in order
    rgb = sample(tmp_path / "pair.mp4", [0])[0]
    assert cv2.mean(rgb[:100])[1] > 200 and cv2.mean(rgb[-100:])[2] > 200
    assert measure(p, score, []).black_seconds == 0


def test_vertical_ambient_video_shows_both_source_edges_and_live_background(tmp_path: Path):
    from videostudio.compose import compose
    from videostudio.composition import Composition, Layer, Sound
    from videostudio.reel_review import sample

    movie = tmp_path / "panorama.mp4"
    subprocess.run(
        [
            "ffmpeg",
            "-v",
            "error",
            "-threads",
            "2",
            "-f",
            "lavfi",
            "-i",
            "color=c=red:s=640x360:r=25:d=1",
            "-vf",
            "drawbox=x=0:w=80:h=360:color=blue:t=fill,drawbox=x=560:w=80:h=360:color=lime:t=fill",
            "-threads",
            "2",
            str(movie),
        ],
        check=True,
    )
    subprocess.run(
        ["ffmpeg", "-v", "error", "-f", "lavfi", "-i", "sine=f=232:d=1", str(tmp_path / "v.wav")],
        check=True,
    )
    film = Composition(
        width=360,
        height=640,
        frames=25,
        fps=25,
        layers=[Layer(id="m", kind="picture", source=movie.name, start=0, end=25, fit="ambient")],
        audio=[Sound(id="voice", role="voice", source="v.wav", start=0, end=25)],
    )
    timeline = tmp_path / "score.json"
    timeline.write_text(film.model_dump_json())
    frame = sample(compose(timeline, tmp_path, tmp_path / "finished").movie, [12])[0]
    assert frame[256, 10, 0] > 175 and frame[256, -10, 1] > 175
    assert 20 < frame[45, 120, 2] < 190 and frame[256, 120, 2] > 200
