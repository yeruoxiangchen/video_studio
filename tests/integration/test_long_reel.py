"""Verify a real long delivery and the unchanged parts after a targeted revision."""

import json
import os
import subprocess
from pathlib import Path

import pytest
from camcat.rendering.fingerprint import probe_json
from videostudio.composition import Composition
from videostudio.critic import Film

pytestmark = [pytest.mark.integration, pytest.mark.external]


@pytest.mark.skipif(not os.getenv("VIDEOSTUDIO_LONG_DELIVERY"), reason="requires a long delivery")
def test_selected_film_has_a_continuous_clock_and_an_auditable_repair():
    out = Path(os.environ["VIDEOSTUDIO_LONG_DELIVERY"])
    project = out / "project"
    score = Composition.model_validate_json((project / "timeline.json").read_bytes())
    report = json.loads((project / "review.json").read_bytes())
    film = Film.model_validate_json((project / "critic.json").read_bytes())
    video, audio = probe_json(out / "final.mp4", count_frames=True)["streams"]
    assert score.frames == int(video["nb_read_frames"]) == report["boundaries"][-1]
    assert score.frames / score.fps > 180
    assert abs(float(video["duration"]) - score.frames / score.fps) < 1 / score.fps
    assert [(x.start, x.end) for x in score.layers if x.source] == list(
        zip(report["boundaries"][:-1], report["boundaries"][1:], strict=True)
    )
    assert [s.role for s in score.audio].count("voice") == 1
    assert (project / "titles.srt").read_text().strip()
    assert abs(float(audio["duration"]) - score.frames / score.fps) < 0.05
    assert abs(film.scenes[-1].end - score.frames / score.fps) < 0.05
    assert len(report["observations"]) == report["shot_count"]
    assert report["revised"] == any(t["accepted"] for t in report["trials"])
    original = out.parent / "initial.mp4"
    if original.exists():

        def packets(path: Path, track: str) -> list[str]:
            return subprocess.check_output(
                [
                    "ffprobe",
                    "-v",
                    "error",
                    "-select_streams",
                    track,
                    "-show_entries",
                    "packet=pts,duration,data_hash",
                    "-show_data_hash",
                    "sha256",
                    "-of",
                    "compact",
                    str(path),
                ],
                text=True,
                timeout=180,
            ).splitlines()

        assert packets(original, "a:0") == packets(out / "final.mp4", "a:0")
        a, b = packets(original, "v:0"), packets(out / "final.mp4", "v:0")
        assert len(a) == len(b) == score.frames
        for i, (left, right) in enumerate(
            zip(report["boundaries"], report["boundaries"][1:], strict=False), 1
        ):
            if i not in report["changed_shots"]:
                assert a[left:right] == b[left:right]
    if report["revised"]:
        first = Film.model_validate_json((project / "critic-before.json").read_bytes())
        assert any(t["accepted"] for t in report["trials"])
        # Different iterations can have seen *all* of the final windows before.
        # Confirm invalidation against actual video packets, not the number of cache misses.
        assert film.stamp != first.stamp
        assert film.stats.scene_calls + film.stats.reused >= len(film.scenes)
        assert any(old.key != new.key for old, new in zip(first.scenes, film.scenes, strict=True))
        if original.exists():
            for old, new in zip(first.scenes, film.scenes, strict=True):
                start, end = round(old.start * score.fps), round(old.end * score.fps)
                assert (old.key != new.key) == (a[start:end] != b[start:end])
        if any(t["kind"] == "audio_sync" for t in report["trials"]):
            assert len(report["changed_shots"]) > 1
        changed = [
            (report["boundaries"][i - 1] / score.fps, report["boundaries"][i] / score.fps)
            for i in report["changed_shots"]
        ]
        if any(
            all(b <= scene.start or a >= scene.end for a, b in changed) for scene in film.scenes
        ):
            assert film.stats.reused > 0
        assert len(film.scenes) == len(first.scenes)
