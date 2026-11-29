"""Serial supplementary evaluation queue with owned services and restart-safe score receipts."""

from __future__ import annotations

import argparse
import csv
import fcntl
import json
import os
import signal
import subprocess
import time
from collections import Counter, defaultdict
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import httpx
from dotenv import dotenv_values

from scripts.judge_evaluator import ModelJudge
from scripts.judge_inputs import existing_cases, prepare_repurpose
from scripts.judge_media import format_checks
from scripts.judge_protocol import PROTOCOL, score_coverage
from scripts.judge_repurpose import generate
from scripts.judge_status import download_progress
from scripts.public_benchmark_protocol import SOURCE, sha256, write_json


class Queue:
    def __init__(self, args: argparse.Namespace) -> None:
        self.args = args
        self.data = Path(os.environ["CAMCAT_STUDIO_DATA"])
        self.output = self.data / "benchmarks/runs/model_judge" / args.tag
        self.output.mkdir(parents=True, exist_ok=True)
        self.lock = (self.output / "controller.lock").open("w")
        fcntl.flock(self.lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        self.config = json.loads(args.config.read_text())
        self.children: list[subprocess.Popen] = []
        self.judge: ModelJudge | None = None
        self.state: dict[str, Any] = {
            "status": "running",
            "phase": "preparing",
            "pid": os.getpid(),
            "start_ticks": Path(f"/proc/{os.getpid()}/stat").read_text().split()[21],
            "tag": args.tag,
            "started_at": datetime.now(UTC).isoformat(),
            "completed": 0,
            "total": 0,
            "protocol": PROTOCOL,
            "automatic_restart": False,
            "gpu_budget": (
                "At most 2 GPUs: native Q4 planner ≤21135 MiB, visual 86%, "
                "audio 84% after both released"
            ),
            "output": str(self.output),
            "scope": self.config["scope"],
            "human_review": "pending",
        }
        for signum in (signal.SIGINT, signal.SIGTERM):
            signal.signal(signum, self.interrupt)

    @staticmethod
    def interrupt(_signum: int, _frame: Any) -> None:
        raise KeyboardInterrupt

    def save(self, **changes: Any) -> None:
        self.state.update(changes, updated_at=datetime.now(UTC).isoformat())
        write_json(self.output / "status.json", self.state)

    def call(self, environment: str, arguments: list[str], *, timeout: int = 1800) -> None:
        log = self.output / "workers.log"
        with log.open("a") as stream:
            child = subprocess.Popen(
                [str(self.data / environment / "bin/python"), "-B", *arguments],
                cwd=SOURCE,
                stdout=stream,
                stderr=subprocess.STDOUT,
                start_new_session=True,
            )
            self.children.append(child)
            self.save(child_pid=child.pid)
            try:
                code = child.wait(timeout=timeout)
                if code:
                    raise RuntimeError(f"{arguments[1:3]} exited {code}; inspect workers.log")
            except subprocess.TimeoutExpired as error:
                raise TimeoutError("Worker stage exceeded its declared time budget") from error
            finally:
                if child.poll() is None:
                    self.stop_child(child)
                self.save(child_pid=None)

    @staticmethod
    def stop_child(child: subprocess.Popen) -> None:
        if child.poll() is not None:
            return
        os.killpg(child.pid, signal.SIGTERM)
        try:
            child.wait(timeout=25)
        except subprocess.TimeoutExpired:
            os.killpg(child.pid, signal.SIGKILL)
            child.wait(timeout=10)

    def start(self, kind: str, gpu: int) -> subprocess.Popen:
        port = 18974 if kind == "planning" else 18972
        with httpx.Client(trust_env=False, timeout=2) as client:
            try:
                client.get(f"http://127.0.0.1:{port}/health")
            except httpx.ConnectError:
                pass
            else:
                raise RuntimeError(
                    f"Port {port} already has a service; do not adopt unrelated processes"
                )
        stream = (self.output / (kind + ".log")).open("a")
        process = subprocess.Popen(
            [
                "bash",
                str(SOURCE / "scripts/studio.sh"),
                "serve-" + kind + "-model",
                "--gpu",
                str(gpu),
            ],
            cwd=SOURCE,
            stdout=stream,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )
        stream.close()
        self.children.append(process)
        self.save(phase="load_" + kind, model_pid=process.pid)
        deadline = time.monotonic() + 1800
        with httpx.Client(trust_env=False, timeout=2) as client:
            while time.monotonic() < deadline:
                if process.poll() is not None:
                    raise RuntimeError(
                        kind + " model exited during loading; inspect " + kind + ".log"
                    )
                try:
                    response = client.get(f"http://127.0.0.1:{port}/health")
                    if response.is_success:
                        self.save(phase=kind + "_ready")
                        return process
                except httpx.HTTPError:
                    pass
                time.sleep(3)
        raise TimeoutError(kind + " model load deadline")

    def select_gpus(self, count: int = 2) -> list[int]:
        deadline = time.monotonic() + 24 * 3600
        while time.monotonic() < deadline:
            raw = subprocess.check_output(
                ["nvidia-smi", "--query-gpu=index,memory.free", "--format=csv,noheader,nounits"],
                text=True,
                timeout=10,
            )
            available = [
                int(row.split(",")[0])
                for row in raw.splitlines()
                if int(row.split(",")[1]) >= 22528
            ]
            if len(available) >= count:
                self.save(physical_gpus=available[:count])
                return available[:count]
            self.save(phase="waiting_for_idle_gpus", idle_gpus=available)
            time.sleep(15)
        raise TimeoutError("Idle GPU waiting deadline")

    def calibration(self) -> None:
        assert self.judge is not None
        good = {
            "id": "calibration-good",
            "kind": "translation",
            "source_text": "柏林并不靠近大海，游船价格不包括游览这座城市的费用。",
            "hypothesis": (
                "Berlin is not near the sea, and the cruise fare excludes visiting the city."
            ),
        }
        bad = {
            **good,
            "id": "calibration-negated",
            "hypothesis": "Berlin is a coastal city and the cruise fare includes all city tours.",
        }
        rows = [self.judge.score(case, retry_errors=self.args.retry_errors) for case in (good, bad)]
        if any(row["state"] != "scored" for row in rows):
            raise RuntimeError("Real judge calibration returned invalid/missing scores")
        scores = [{r["name"]: r["score"] for r in row["verdict"]["dimensions"]} for row in rows]
        passed = (
            scores[0]["meaning_fidelity"] is not None
            and scores[1]["meaning_fidelity"] is not None
            and scores[0]["meaning_fidelity"] > scores[1]["meaning_fidelity"]
        )
        write_json(
            self.output / "calibration.json",
            {
                "passed": passed,
                "scores": scores,
                "scope": "Two declared translation controls; ranking sanity, not human agreement",
            },
        )
        if not passed:
            raise RuntimeError(
                "Judge did not distinguish a correct translation from reversed negation"
            )

    def summary(self, cases: list[dict[str, Any]], repurpose: list[dict]) -> None:
        rows = [
            json.loads(p.read_text())
            for p in sorted((self.output / "scores").glob("*.json"))
            if not p.stem.startswith("calibration-")
        ]
        dimensions: dict[str, list[int]] = defaultdict(list)
        coverage = score_coverage(
            [c["id"] for c in cases]
            + ["repurpose-" + t["id"] for t in self.config["repurpose"]["tasks"]],
            rows,
        )
        errors = []
        for row in rows:
            if row["state"] != "scored":
                errors.append(row["case_id"])
                continue
            group = row.get("arm") or row["kind"]
            for item in row["verdict"]["dimensions"]:
                if item["score"] is not None:
                    dimensions[group + "/" + item["name"]].append(item["score"])
        write_json(
            self.output / "summary.json",
            {
                "expected_existing": len(cases),
                "rows": len(rows),
                "coverage": coverage,
                "errors": errors,
                "repurpose": repurpose,
                "dimensions": {
                    key: {"count": len(scores), "mean_ordinal_1_to_5": sum(scores) / len(scores)}
                    for key, scores in dimensions.items()
                },
                "human_review": "pending",
                "scope": self.config["scope"],
            },
        )
        with (self.output / "human-review.csv").open("w") as stream:
            writer = csv.writer(stream)
            writer.writerow(["case_id", "kind", "score_receipt", "human_accept", "human_notes"])
            for row in rows:
                writer.writerow(
                    [row["case_id"], row["kind"], "scores/" + row["case_id"] + ".json", "", ""]
                )
        lines = [
            "# 离线模型评审补充报告",
            "",
            self.config["scope"],
            "",
            f"已有样本 {len(cases)}；评分回执 {len(rows)}；评分错误 {len(errors)}。",
            f"缺失回执 {len(coverage['missing'])}；"
            f"不可评维度 {coverage['unassessable_dimensions']}。",
            "",
            "| 分组／维度 | 有效评分数 | 平均等级（1–5） |",
            "|---|---:|---:|",
        ]
        for name, scores in sorted(dimensions.items()):
            lines.append(f"| {name} | {len(scores)} | {sum(scores) / len(scores):.3f} |")
        lines += [
            "",
            "Repurpose 逐项执行与格式检查：",
            "",
            "```json",
            json.dumps(repurpose, ensure_ascii=False, indent=2),
            "```",
            "",
            "模型评分和原有 Recall/CER/BLEU/chrF++/WER、选片排序 reward 分别报告。",
            "画面评审基于带时间戳采样；音频评审读取实际配音。人工听看复核填写 human-review.csv。",
            "旧剪辑产物的生产规划模型与本次视觉评审同属 Qwen3.6，存在同模型偏好；",
            "新增 Repurpose 使用 Qwen3.5 生成、Qwen3.6 评审，独立请求且隐藏既有分数。",
        ]
        (self.output / "report.md").write_text("\n".join(lines) + "\n")

    def run(self) -> None:
        repurpose_results: list[dict] = []
        jobs: list[dict[str, Any]] = []
        try:
            self.save()
            jobs = existing_cases(self.data, self.config)
            write_json(self.output / "inputs.json", jobs)
            write_json(self.output / "protocol.json", self.config)
            write_json(
                self.output / "source-receipts.json",
                {
                    str(p.relative_to(SOURCE)): sha256(p)
                    for p in sorted(
                        set((SOURCE / "scripts").glob("*judge*"))
                        | {SOURCE / "scripts/repurpose_budget.py"}
                    )
                    if p.is_file()
                },
            )
            self.save(
                total=len(jobs) + 3,
                by_kind=dict(Counter(c["kind"] for c in jobs)),
                input_sha256=sha256(self.output / "inputs.json"),
            )
            tasks = prepare_repurpose(self.data, self.config)
            if self.args.prepare_only:
                self.save(status="prepared", phase=None)
                return
            gpus = self.select_gpus()
            with (self.output / "audio-download.log").open("a") as stream:
                audio_prepare = subprocess.Popen(
                    [
                        str(self.data / "local-models-venv/bin/python"),
                        "-B",
                        "-u",
                        "-m",
                        "scripts.judge_audio",
                        "prepare",
                        "--config",
                        str(self.args.config),
                    ],
                    cwd=SOURCE,
                    stdout=stream,
                    stderr=subprocess.STDOUT,
                    start_new_session=True,
                )
            self.children.append(audio_prepare)
            self.save(audio_prepare_pid=audio_prepare.pid)
            key = dotenv_values(self.data / "config/local-models.env")[
                "CAMCAT_LOCAL_MODELS_API_KEY"
            ]
            if not key:
                raise RuntimeError("Private local model key is missing")
            planner = self.start("planning", gpus[0])
            self.judge = ModelJudge(self.config["visual_judge"], key, self.output)
            self.save(phase="calibration")
            self.calibration()
            done = 0
            for case in [c for c in jobs if c["kind"] != "dubbing"]:
                self.save(phase="existing_judgement", current=case["id"], completed=done)
                row = self.judge.score(case, retry_errors=self.args.retry_errors)
                done += 1
                self.save(completed=done, last_result=row["state"])
            visual = self.start("visual", gpus[1])
            for task in tasks:
                self.save(phase="repurpose", current=task["id"])
                result = {"task": task["id"]}
                try:
                    case = generate(task, self.output, self.config["producer"], key, self.call)
                    write_json(self.output / "repurpose" / task["id"] / "judge-case.json", case)
                    result.update(
                        state="rendered",
                        format=format_checks(Path(case["videos"][-1]["path"]), case["task"]),
                    )
                    row = self.judge.score(case, retry_errors=self.args.retry_errors)
                    result["judge_state"] = row["state"]
                except Exception as error:
                    result.update(
                        state="error", error_type=type(error).__name__, error=str(error)[:400]
                    )
                repurpose_results.append(result)
                write_json(self.output / "repurpose-results.json", repurpose_results)
                done += 1
                self.save(completed=done)
            self.stop_child(visual)
            self.judge.close()
            self.judge = None
            self.stop_child(planner)
            self.save(phase="audio_model_prepare", current=None)
            download_deadline = time.monotonic() + 4 * 3600
            while audio_prepare.poll() is None:
                self.save(audio_download=download_progress(self.data))
                if time.monotonic() >= download_deadline:
                    raise TimeoutError("Audio model preparation exceeded its 4-hour budget")
                time.sleep(10)
            if audio_prepare.returncode != 0:
                raise RuntimeError("Audio model preparation failed; inspect audio-download.log")
            self.save(phase="audio_judgement")
            gpus = self.select_gpus(count=1)
            self.call(
                "quality-models-venv",
                [
                    "-m",
                    "scripts.judge_audio",
                    "run",
                    "--config",
                    str(self.args.config),
                    "--jobs",
                    str(self.output / "inputs.json"),
                    "--output",
                    str(self.output),
                    "--gpu",
                    str(gpus[0]),
                ],
                timeout=7200,
            )
            self.summary(jobs, repurpose_results)
            errors = json.loads((self.output / "summary.json").read_text())["errors"]
            failed_rep = any(
                r["state"] == "error" or r.get("judge_state") == "error" for r in repurpose_results
            )
            self.save(
                status="complete_with_errors"
                if errors or failed_rep
                else "complete_pending_review",
                phase=None,
                current=None,
                completed=len(jobs) + 3,
            )
        except KeyboardInterrupt:
            self.save(status="cancelled", phase=None, error="Stopped by request")
            raise SystemExit(130) from None
        except Exception as error:
            self.save(status="failed", error_type=type(error).__name__, error=str(error)[:600])
            raise
        finally:
            if self.judge is not None:
                self.judge.close()
            for child in reversed(self.children):
                self.stop_child(child)
            if jobs and self.state["status"] in {"failed", "cancelled"}:
                self.summary(jobs, repurpose_results)
            self.save(resources_released=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--tag", default="judge_v1_20261123")
    parser.add_argument("--config", type=Path, default=SOURCE / "eval/judge_v1.json")
    parser.add_argument("--prepare-only", action="store_true")
    parser.add_argument("--retry-errors", action="store_true")
    args = parser.parse_args()
    if not args.tag.replace("_", "").replace("-", "").isalnum():
        parser.error("tag must contain letters, digits, _ or -")
    Queue(args).run()


if __name__ == "__main__":
    main()
