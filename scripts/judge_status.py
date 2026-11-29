"""Read-only progress view; successful scores and failed attempts remain distinct."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any


def progress_counts(total: int, scores: list[dict], tasks: list[dict]) -> dict[str, int]:
    succeeded = {row["case_id"] for row in scores if row["state"] == "scored"}
    failed = {row["case_id"] for row in scores if row["state"] != "scored"}
    failed.update(
        "repurpose-" + row["task"]
        for row in tasks
        if row["state"] == "error" or row.get("judge_state") == "error"
    )
    failed -= succeeded
    processed = len(succeeded | failed)
    return {
        "succeeded": len(succeeded),
        "failed": len(failed),
        "pending": max(0, total - processed),
        "processed": processed,
    }


def download_progress(data: Path) -> dict[str, Any]:
    folder = data / "models/Qwen2-Audio-7B-Instruct"
    complete = list(folder.glob("model-*.safetensors"))
    plan = folder / "judge-download-plan.json"
    expected = json.loads(plan.read_text()).get("weights", []) if plan.exists() else []
    digests = {record["sha256"] for record in expected}
    partials = [
        p
        for p in (folder / ".cache/huggingface/download").glob("*.incomplete")
        if not digests or any("." + digest + "." in p.name for digest in digests)
    ]
    downloaded = 0
    for path in [*complete, *partials]:
        try:
            downloaded += path.stat().st_size
        except FileNotFoundError:
            # A completed download is atomically renamed while this view is reading it.
            continue
    return {
        "bytes_on_disk": downloaded,
        "expected_bytes": sum(r["bytes"] for r in expected),
        "complete_shards": len(complete),
        "expected_shards": len(expected),
    }


def main() -> None:
    import os
    import sys

    root = Path(sys.argv[1])
    path = root / "status.json"
    if not path.exists():
        print("队列尚未启动:", root)
        return
    data = Path(os.environ["CAMCAT_STUDIO_DATA"])
    state = json.loads(path.read_text())
    pid = state.get("pid")
    try:
        alive = Path(f"/proc/{pid}/stat").read_text().split()[21] == state.get("start_ticks")
    except FileNotFoundError:
        alive = False
    scores = [
        json.loads(p.read_text())
        for p in (root / "scores").glob("*.json")
        if not p.stem.startswith("calibration-")
    ]
    tasks_path = root / "repurpose-results.json"
    tasks = json.loads(tasks_path.read_text()) if tasks_path.exists() else []
    counts = progress_counts(state.get("total", 0), scores, tasks)
    print("状态:", state["status"], "| 阶段:", state.get("phase"), "| PID:", pid, "| 存活:", alive)
    print(
        f"成功评分: {counts['succeeded']}/{state.get('total', 0)} | "
        f"失败: {counts['failed']} | 待处理: {counts['pending']} | "
        f"已处理（含失败）: {counts['processed']}"
    )
    print(
        "当前:",
        state.get("current"),
        "| 子进程:",
        state.get("child_pid"),
        "| 队列错误:",
        state.get("error"),
    )
    print("GPU候选/最近分配:", state.get("physical_gpus"), "| 资源:", state["gpu_budget"])
    if tasks:
        print("Repurpose:", ", ".join(f"{r['task']}={r['state']}" for r in tasks))
    for row in tasks:
        if row["state"] == "error":
            print("  失败详情:", row["task"], row.get("error"))
    if (
        state.get("phase") == "audio_model_prepare"
        or (data / "models/Qwen2-Audio-7B-Instruct/judge-download-plan.json").exists()
    ):
        download = download_progress(data)
        amount = download["bytes_on_disk"] / 1024**3
        total = download["expected_bytes"] / 1024**3
        size = f"{amount:.2f}/{total:.2f} GiB" if total else f"{amount:.2f} GiB"
        print(
            "音频权重下载（含部分分片）:",
            size,
            "| 已完成分片:",
            download["complete_shards"],
            "/",
            download["expected_shards"] or "?",
        )
    audio = root / "audio-status.json"
    if audio.exists():
        print("音频评分:", audio.read_text().strip())
    print("报告:", root / "report.md")
    print("日志:", root / "queue.log")


if __name__ == "__main__":
    main()
