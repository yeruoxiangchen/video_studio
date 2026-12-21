"""Two real model edits, version conflicts, and restoring a reviewed program via HTTP."""

from __future__ import annotations

import json
import os
import time
import zipfile
from pathlib import Path
from typing import Any

import httpx
import pytest

pytestmark = [
    pytest.mark.external,
    pytest.mark.integration,
    pytest.mark.skipif(not os.getenv("VIDEOSTUDIO_TEST_API"), reason="requires the running studio"),
]


def _wait(api: httpx.Client, job: str) -> dict[str, Any]:
    deadline = time.monotonic() + 1000
    while time.monotonic() < deadline:
        data = api.get(f"/api/v1/jobs/{job}").raise_for_status().json()
        if data["status"] == "succeeded":
            return dict(data["result"])
        assert data["status"] not in {"failed", "cancelled", "dead_letter"}, data.get("error")
        time.sleep(2)
    raise TimeoutError(job)


def _edit(api: httpx.Client, route: str, version: int, goal: str) -> dict[str, Any]:
    event = ""
    body = {"code_mode": True, "instruction": goal, "base_version": version}
    with api.stream("POST", route + "/agent/stream", json=body) as response:
        response.raise_for_status()
        for line in response.iter_lines():
            if line.startswith("event:"):
                event = line[6:].strip()
            elif line.startswith("data:") and event in {"failed", "completed"}:
                result = json.loads(line[5:])
                assert event == "completed", result.get("message")
                assert result["session"]["state_version"] == version + 1
                return dict(result)
    raise AssertionError("Agent stream ended before the final event")


def test_followup_preserves_grading_after_ripple_delete_and_rollback(tmp_path: Path) -> None:
    with httpx.Client(
        base_url=os.environ["VIDEOSTUDIO_TEST_API"], trust_env=False, timeout=1200
    ) as api:
        upload = os.getenv("VIDEOSTUDIO_TEST_FLOWER_JOB")
        if not upload:
            media = Path(os.environ["CAMCAT_RESOLVE_TEST_MEDIA"]) / "mdn-cc0-flower.mp4"
            with media.open("rb") as video:
                upload = (
                    api.post(
                        "/api/v1/source-media",
                        files={"files": (media.name, video, "video/mp4")},
                        data={"analysis_mode": "keyframes"},
                    )
                    .raise_for_status()
                    .json()["job_id"]
                )
            _wait(api, str(upload))
        project = (
            api.post("/api/v1/projects", json={"name": f"VideoStudio {time.time_ns()}"})
            .raise_for_status()
            .json()
        )
        goal = "第一个镜头只保留第0.5秒到第3.5秒，给这个镜头提亮10%，导出成片。"
        start = (
            api.post(
                "/api/v1/editing/sessions",
                json={
                    "project_id": project["project_id"],
                    "source_job_id": upload,
                    "current_goal": goal,
                },
            )
            .raise_for_status()
            .json()
        )
        route = "/api/v1/editing/sessions/" + start["editing_session_id"]
        first = _edit(api, route, start["state_version"], goal)
        version = first["session"]["state_version"]
        previous = first["session"]["state"]["metadata"]["code_revision"]
        stale = api.post(
            route + "/agent/stream",
            json={
                "base_version": version - 1,
                "code_mode": True,
                "instruction": "删除第二个镜头",
            },
        )
        assert stale.status_code == 409
        second = _edit(
            api, route, version, "删除时间线第1秒到第2秒，其他画面沿用上次调色，导出成片。"
        )
        rollback = (
            api.post(
                route + "/rollback",
                json={
                    "base_version": version + 1,
                    "target_version": version,
                },
            )
            .raise_for_status()
            .json()
        )
        assert rollback["state_version"] == version + 2
        assert rollback["state"]["metadata"]["code_revision"] == previous
        for edit, expected_seconds, count in [(first, 3, 1), (second, 2, 2)]:
            output = _wait(api, edit["render_job_id"])
            assert output["code_backend"] == "shotcut"
            assert output["full_decode_succeeds"]
            assert abs(output["duration_seconds"] - expected_seconds) < 0.05
            # Independent filters on separate shots may be emitted in either order.
            actions = sorted(output["shotcut_plan"]["actions"], key=lambda a: a["shot"])
            assert actions == [
                {"tool": "brightness", "shot": i, "level": 1.1} for i in range(1, count + 1)
            ]
            archive = tmp_path / f"v{edit['session']['state_version']}.zip"
            archive.write_bytes(api.get(output["shotcut_download_url"]).raise_for_status().content)
            with zipfile.ZipFile(archive) as project_zip:
                assert (
                    json.loads(project_zip.read("revision.json"))
                    == edit["session"]["state"]["metadata"]["code_revision"]
                )
