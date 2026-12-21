"""Run a real local vision model, stdio MCP and OTIOZ export on a prepared CamCat bundle."""

import json
import os
from pathlib import Path

import pytest


@pytest.mark.integration
@pytest.mark.external
@pytest.mark.skipif(
    os.getenv("CAMCAT_RESOLVE_MODEL_EXTERNAL") != "1",
    reason="needs the local Qwen planner and a CamCat export bundle",
)
def test_local_qwen_calls_mcp_with_a_real_image_and_exports_the_edit(tmp_path, capsys):
    import opentimelineio as otio
    from camcat.resolve.__main__ import main
    from camcat.resolve.bundle import TimelineBundle

    folder = Path(os.environ["CAMCAT_RESOLVE_BUNDLE"])
    bundle = TimelineBundle.model_validate_json((folder / "timeline.json").read_bytes())
    dest = tmp_path / "from-model"
    assert (
        main(
            [
                "ask",
                "--bundle",
                str(folder),
                "--session",
                os.environ["CAMCAT_RESOLVE_SESSION"],
                "--output-dir",
                str(dest),
                "--instruction",
                "先检查时间线，查看第一个镜头的画面并描述主体，再打包为可导入达芬奇的 OTIOZ。",
            ]
        )
        == 0
    )
    result = json.loads(capsys.readouterr().out)
    assert "data:image/" not in str(result) and "private-url" not in str(result)
    tools = result["tools"]
    assert tools.index("get_timeline") < tools.index("get_shot_frame") < tools.index("export_otioz")
    assert tools.count("export_otioz") == 1
    assert 1 in result["viewed_shots"]
    assert result["answer"].strip()
    archive = dest / result["delivery"]["archive"]
    timeline = otio.adapters.read_from_file(str(archive))
    assert timeline.duration().value == pytest.approx(bundle.frames)
    assert len(timeline.tracks) == 1 + len(bundle.audio)
    assert len(timeline.tracks[0]) == len(bundle.shots)
