"""Read-only adapters for the frozen accepted outputs and selected Repurpose materials."""

from __future__ import annotations

import hashlib
import json
import subprocess
import time
from pathlib import Path
from typing import Any

import httpx

from scripts.public_benchmark_protocol import sha256, write_json


def read(path: Path) -> Any:
    return json.loads(path.read_text())


def existing_cases(data: Path, config: dict[str, Any]) -> list[dict[str, Any]]:
    root = data / "benchmarks"
    cases: list[dict[str, Any]] = []
    retrieval = root / "runs" / config["retrieval_run"]
    subset = read(root / "msrvtt-pilot.json")
    media = {item["video_id"]: item["path"] for item in subset["candidates"]}
    rankings = {r["query_id"]: r["prediction"] for r in read(retrieval / "predictions-2048.json")}
    for query in subset["queries"]:
        selected = rankings[query["query_id"]][config["retrieval_rank"] - 1]
        cases.append(
            {
                "id": "retrieval-" + query["query_id"],
                "kind": "retrieval",
                "query": query["text"],
                "videos": [{"path": media[selected], "label": "result"}],
                "origin": str(retrieval),
                "rank": config["retrieval_rank"],
            }
        )
    editing = root / "runs" / config["editing_run"]
    for task in read(editing / "inputs.json")["tasks"]:
        folder = editing / task["id"]
        cases.append(
            {
                "id": task["id"],
                "kind": "editing",
                "instruction": (folder / "original-instruction.md").read_text(),
                "videos": [{"path": str(folder / "solution.mp4"), "label": "output"}]
                + [
                    {
                        "path": str(Path(task["materials"]) / item["file"]),
                        "label": "source-" + Path(item["file"]).stem,
                        "count": 1,
                    }
                    for item in sorted(task["media"], key=lambda x: x["file"])
                ],
                "origin": str(folder),
            }
        )
    loc = root / "runs" / config["localization_run"]
    report = read(loc / "report.json")
    for case in report["cases"]:
        sid = case["sentence_id"]
        actual = read(loc / "samples" / sid / "result.json")
        source = actual["source_text"]
        if actual["asr"]["status"] != "succeeded":
            raise ValueError("Missing original ASR output: " + sid)
        cases.append(
            {
                "id": "asr-" + sid,
                "kind": "asr",
                "source_text": source,
                "hypothesis": actual["asr"]["text"],
                "origin": str(loc / "samples" / sid),
            }
        )
        for arm in ("translation_asr", "translation_gold"):
            if actual[arm]["status"] != "succeeded":
                raise ValueError("Missing original translation: " + sid)
            cases.append(
                {
                    "id": arm + "-" + sid,
                    "kind": "translation",
                    "source_text": source,
                    "hypothesis": actual[arm]["text"],
                    "origin": str(loc / "samples" / sid),
                    "arm": arm,
                }
            )
        dub = actual["dubbing"]
        if dub["status"] != "succeeded":
            raise ValueError("Missing original dubbing: " + sid)
        cases.append(
            {
                "id": "dubbing-" + sid,
                "kind": "dubbing",
                "hypothesis": dub["text"],
                "audio": dub["audio_path"],
                "origin": str(loc / "samples" / sid),
            }
        )
    for video in report["videos"]:
        if video["status"] != "succeeded":
            raise ValueError("Original localization video unavailable")
        cases.append(
            {
                "id": "localized-video-" + video["sentence_id"],
                "kind": "localized_video",
                "instruction": (
                    "Assess visible burned-in English subtitle readability and safe-area layout."
                ),
                "videos": [{"path": video["video"], "label": "output"}],
                "origin": str(loc),
            }
        )
    for case in cases:
        paths = [item["path"] for item in case.get("videos", [])]
        paths.extend([case["audio"]] if "audio" in case else [])
        case["files"] = [{"path": p, "sha256": sha256(Path(p))} for p in paths]
    return cases


def prepare_repurpose(data: Path, config: dict[str, Any]) -> list[dict[str, Any]]:
    spec = config["repurpose"]
    output = data / "judge/materials"
    tree = read(data / "benchmarks/metadata/agentic_tree.json")
    blobs = {x["path"]: x["sha"] for x in tree["tree"] if x["type"] == "blob"}
    if tree["sha"] != spec["source_revision"]:
        raise ValueError("Unexpected upstream tree revision")
    repo = data / "benchmarks/upstream/agentic-vbench/.git"
    tasks = []
    for task in spec["tasks"]:
        folder = output / task["id"]
        folder.mkdir(parents=True, exist_ok=True)
        for relative, name in [
            ("environment/brief.md", "brief.md"),
            ("steps/solve/tests/rubric.json", "rubric.json"),
            ("steps/solve/tests/judge.py", "upstream-judge.py"),
        ]:
            source = f"tasks/agentic_vbench_repurpose/{task['id']}/{relative}"
            content = subprocess.check_output(
                ["git", "--git-dir", str(repo), "show", spec["source_revision"] + ":" + source],
                timeout=60,
            )
            digest = hashlib.sha1(
                b"blob " + str(len(content)).encode() + b"\0" + content
            ).hexdigest()
            if digest != blobs[source]:
                raise ValueError("Upstream task source differs from frozen tree")
            (folder / name).write_bytes(content)
        target = folder / "source.mp4"
        if not target.exists() or sha256(target) != task["sha256"]:
            url = (
                f"https://huggingface.co/datasets/{spec['dataset']}/resolve/"
                f"{spec['dataset_revision']}/materials/{task['file']}"
            )
            partial = target.with_suffix(".part")
            for attempt in range(3):
                try:
                    # Bypass stale signed-redirect caches. Never log the resulting signed URL.
                    with httpx.stream(
                        "GET",
                        url,
                        params={"download": "true", "t": str(int(time.time()))},
                        follow_redirects=True,
                        timeout=90,
                    ) as response:
                        if not response.is_success:
                            raise RuntimeError(
                                f"Public material download HTTP {response.status_code}"
                            )
                        count = 0
                        with partial.open("wb") as stream:
                            for block in response.iter_bytes(1024 * 1024):
                                count += len(block)
                                if count > task["bytes"]:
                                    raise ValueError("Material exceeds frozen size")
                                stream.write(block)
                    break
                except (httpx.HTTPError, RuntimeError):
                    if attempt == 2:
                        raise RuntimeError(
                            "Public material download exhausted 3 attempts"
                        ) from None
                    time.sleep(2**attempt)
            if count != task["bytes"] or sha256(partial) != task["sha256"]:
                raise ValueError("Repurpose source checksum mismatch")
            partial.replace(target)
        tasks.append(
            {
                **task,
                "source": str(target),
                "brief": str(folder / "brief.md"),
                "rubric": str(folder / "rubric.json"),
                "source_sha256": task["sha256"],
                "license": (
                    "Upstream benchmark media; redistribution rights unspecified. "
                    "Local evaluation only."
                ),
            }
        )
    write_json(output / "manifest.json", {**spec, "tasks": tasks})
    return tasks
