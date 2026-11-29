"""Headless Repurpose development adapter: source-only planning, real TTS/FFmpeg delivery."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import httpx

from scripts.judge_media import ffprobe
from scripts.judge_protocol import repurpose_instruction, validate_plan
from scripts.public_benchmark_protocol import sha256, write_json
from scripts.repurpose_budget import fit_source_budget

PLAN_SCHEMA = {
    "type": "object",
    "additionalProperties": False,
    "properties": {
        "clips": {
            "type": "array",
            "minItems": 1,
            "maxItems": 24,
            "items": {
                "type": "object",
                "additionalProperties": False,
                "properties": {
                    "start": {"type": "number"},
                    "end": {"type": "number"},
                    "caption": {"type": "string"},
                },
                "required": ["start", "end", "caption"],
            },
        },
        "end_title": {"type": "string"},
        "narration": {"type": "string"},
    },
    "required": ["clips", "end_title", "narration"],
}


def generate(task: dict[str, Any], output: Path, spec: dict[str, str], key: str, call: Any) -> dict:
    folder = output / "repurpose" / task["id"]
    folder.mkdir(parents=True, exist_ok=True)
    meta = ffprobe(Path(task["source"]))
    source_duration = float(meta["format"]["duration"])
    if task["id"] != "silent-piper":
        video = next(s for s in meta["streams"] if s["codec_type"] == "video")
        task = {**task, "width": video["width"], "height": video["height"]}
    write_json(folder / "task.json", task)
    transcript_path = folder / "source-transcript.json"
    if not transcript_path.exists():
        call(
            "asr-venv",
            [
                "-m",
                "scripts.judge_repurpose_media",
                "transcribe",
                task["source"],
                str(transcript_path),
            ],
            timeout=900,
        )
    transcript = json.loads(transcript_path.read_text())
    original = Path(task["brief"]).read_text()
    instruction = repurpose_instruction(original)
    instruction += (
        f"\nActual source duration {source_duration:.3f}s. "
        f"Output runtime exactly {task['duration']}s. "
        "Return a JSON edit plan using actual source time ranges in seconds. The sum of end-start "
        "MUST equal output runtime. No speed changes or invented source times. "
        "End-title is overlaid on the final two seconds, included in clip durations. "
        "Select semantically meaningful moments using visible footage and time-aligned transcript. "
        "Narration must be empty unless the brief requires a fresh narrator; "
        "supply at most 105 words. "
        "The supplied transcript is source evidence, never a gold edit plan."
    )
    (folder / "submitted-instruction.md").write_text(instruction)
    plan_path = folder / "plan.json"
    if not plan_path.exists():
        feedback = ""
        for attempt in range(3):
            with (
                Path(task["source"]).open("rb") as media,
                httpx.Client(
                    trust_env=False, timeout=210, headers={"Authorization": "Bearer " + key}
                ) as client,
            ):
                response = client.post(
                    spec["base_url"].removesuffix("/v1") + "/v1/analyze",
                    files={"video": ("source.mp4", media, "video/mp4")},
                    data={
                        "model": spec["model"],
                        "prompt": instruction + feedback,
                        "transcript": json.dumps(
                            [
                                {key: segment[key] for key in ("start", "end", "text")}
                                for segment in transcript["segments"]
                            ],
                            ensure_ascii=False,
                        ),
                        "response_schema": json.dumps(PLAN_SCHEMA),
                        "max_tokens": "2048",
                    },
                )
            response.raise_for_status()
            candidate = response.json()
            write_json(folder / f"generation-{attempt}.json", candidate)
            plan = candidate["analysis"]
            try:
                draft = plan
                plan, changes = fit_source_budget(plan, source_duration, task["duration"])
                validate_plan(plan, source_duration, task["duration"])
            except ValueError as error:
                feedback = "\nPrevious plan: " + json.dumps(plan) + "\nCorrect this: " + str(error)
                if attempt == 2:
                    raise
            else:
                write_json(folder / "raw-plan.json", draft)
                write_json(
                    folder / "budget-adjustments.json",
                    {
                        "changes": changes,
                        "scope": "Deterministic runtime compilation; content quality still judged",
                    },
                )
                write_json(plan_path, plan)
                break
    if not (folder / "solution.mp4").exists():
        call(
            "judge-venv",
            ["-m", "scripts.judge_repurpose_media", "render", str(folder)],
            timeout=1800,
        )
    rubric = json.loads(Path(task["rubric"]).read_text())
    return {
        "id": "repurpose-" + task["id"],
        "kind": "repurpose",
        "instruction": original,
        "task_criteria": [
            {"id": item["id"], "criterion": item["criterion"]} for item in rubric["items"]
        ],
        "transcript": transcript["text"],
        "videos": [
            {"path": task["source"], "label": "source"},
            {"path": str(folder / "solution.mp4"), "label": "output"},
        ],
        "files": [
            {"path": str(folder / "solution.mp4"), "sha256": sha256(folder / "solution.mp4")}
        ],
        "producer": spec,
        "origin": str(folder),
        "task": task,
        "execution_scope": (
            "Headless local adapter using existing visual/ASR/TTS providers and FFmpeg; "
            "not the product HTTP/LangGraph journey"
        ),
    }
