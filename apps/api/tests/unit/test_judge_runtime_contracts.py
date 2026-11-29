"""Regression contracts for the actual isolated worker environments and progress view."""

import os
import subprocess
from pathlib import Path

import pytest

from scripts.judge_status import progress_counts
from scripts.public_benchmark_protocol import SOURCE


def test_transcription_cli_loads_in_the_real_asr_environment():
    python = (
        Path(os.environ.get("CAMCAT_STUDIO_DATA", "/data/zjr/camcat_studio"))
        / "asr-venv/bin/python"
    )
    if not python.is_file():
        pytest.skip("Requires the provisioned isolated ASR runtime")
    result = subprocess.run(
        [str(python), "-B", "-m", "scripts.judge_repurpose_media", "--help"],
        cwd=SOURCE,
        env={**os.environ, "PYTHONDONTWRITEBYTECODE": "1"},
        capture_output=True,
        text=True,
        timeout=20,
    )
    assert result.returncode == 0, result.stderr
    assert "transcribe" in result.stdout


def test_attempted_repurpose_errors_do_not_count_as_success():
    scores = [{"case_id": f"existing-{i}", "state": "scored"} for i in range(89)]
    tasks = [{"task": f"task-{i}", "state": "error"} for i in range(3)]
    assert progress_counts(112, scores, tasks) == {
        "succeeded": 89,
        "failed": 3,
        "pending": 20,
        "processed": 92,
    }


def test_a_repurpose_judge_error_is_counted_once_and_recovery_supersedes_it():
    tasks = [{"task": "sample", "state": "rendered", "judge_state": "error"}]
    scores = [{"case_id": "repurpose-sample", "state": "error"}]
    assert progress_counts(1, scores, tasks)["failed"] == 1
    scores[0]["state"] = "scored"
    assert progress_counts(1, scores, tasks) == {
        "succeeded": 1,
        "failed": 0,
        "pending": 0,
        "processed": 1,
    }
