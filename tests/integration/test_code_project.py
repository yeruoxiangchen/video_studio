"""Verify the published tools against licensed footage using an actual browser render."""

from __future__ import annotations

import os
import zipfile
from pathlib import Path

import pytest

pytestmark = [pytest.mark.external, pytest.mark.integration]


@pytest.mark.skipif(
    not os.environ.get("VIDEOSTUDIO_REMOTION_TEMPLATE"), reason="needs Remotion CLI and Chrome"
)
def test_editable_code_uses_real_shotcut_and_remotion(tmp_path: Path):
    from camcat.domain.shotcut import CodeRevision
    from camcat.rendering.fingerprint import probe_json
    from videostudio.code_project import finish
    from videostudio.shotcut import Cut, Plan, render

    source = Path(os.environ["CAMCAT_RESOLVE_TEST_MEDIA"]) / "mdn-cc0-flower.mp4"
    effects = Plan(actions=[])
    cut = render(
        tmp_path, [Cut(source, 2, 3), Cut(source, 0, 1)], effects, width=640, height=360, fps=30
    )
    revision = CodeRevision(
        source="arrange([2,1])",
        backend="remotion",
        effects=effects,
        timeline_hash="f" * 64,
        feedback=["两段画面。"],
        attempts=1,
    )
    final = finish(cut, revision, tmp_path, lambda: None, 160)
    assert final.movie != cut.movie
    streams = probe_json(final.movie, count_frames=True)["streams"]
    assert int(next(s["nb_read_frames"] for s in streams if s["codec_type"] == "video")) == 60
    assert any(s["codec_type"] == "audio" for s in streams)
    with zipfile.ZipFile(final.archive) as z:
        assert "edit.mlt" in z.namelist()
        assert "arrange" in z.read("program.txt").decode()
        code = z.read("remotion/src/VideoStudioComposition.tsx").decode()
        assert code.count("<Video") == 2
        assert "node_modules" not in "".join(z.namelist())
        assert str(tmp_path) not in code
