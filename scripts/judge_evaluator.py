"""OpenEvals-backed semantic evaluation using the actual saved text and frames."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import httpx
from langchain_openai import ChatOpenAI
from openevals.llm import create_llm_as_judge

from scripts.judge_media import frame_sheet, image_block
from scripts.judge_protocol import (
    CASE_RUBRICS,
    PROTOCOL,
    RUBRIC_TEXT,
    Verdict,
    audit_verdict,
    blind_payload,
    fingerprint,
)
from scripts.public_benchmark_protocol import SOURCE, sha256, write_json


class ModelJudge:
    def __init__(self, specification: dict[str, str], key: str, output: Path) -> None:
        self.specification, self.output = specification, output
        self.implementation = "-".join(
            sha256(SOURCE / "scripts" / name)
            for name in ("judge_evaluator.py", "judge_media.py", "judge_protocol.py")
        )
        self.client = httpx.Client(trust_env=False, timeout=300)
        self.model = ChatOpenAI(
            model=specification["model"],
            base_url=specification["base_url"],
            api_key=key,
            http_client=self.client,
            timeout=300,
            max_retries=0,
            temperature=0,
            max_tokens=1800,
            seed=42,
            extra_body={"chat_template_kwargs": {"enable_thinking": False}},
        )

    def close(self) -> None:
        self.client.close()

    def score(self, case: dict[str, Any], *, retry_errors: bool = False) -> dict[str, Any]:
        key = fingerprint(
            case,
            self.specification["model"] + "@" + self.specification["revision"],
            PROTOCOL + self.implementation,
        )
        target = self.output / "scores" / (case["id"] + ".json")
        if target.exists():
            cached = json.loads(target.read_text())
            if cached.get("fingerprint") == key and (
                cached["state"] == "scored" or not retry_errors
            ):
                return cached
        started = time.monotonic()
        row: dict[str, Any] = {
            "case_id": case["id"],
            "kind": case["kind"],
            "fingerprint": key,
            "protocol": PROTOCOL,
            "model": self.specification,
            "arm": case.get("arm"),
            "implementation": self.implementation,
        }
        try:
            payload = blind_payload(case)
            ids = {
                key
                for key in ("source_text", "hypothesis", "reference_text", "transcript")
                if key in payload
            }
            blocks: list[dict[str, Any]] = []
            evidence = []
            for index, media in enumerate(case.get("videos", [])):
                sheet = frame_sheet(
                    Path(media["path"]),
                    self.output / "evidence" / case["id"] / str(index),
                    media["label"],
                    media.get("count", 12),
                )
                ids.update(f["id"] for f in sheet["frames"])
                evidence.append(sheet)
                blocks.extend(
                    [
                        {"type": "text", "text": "Actual frames from " + media["label"]},
                        image_block(Path(sheet["sheet"])),
                    ]
                )
                if case["kind"] == "localized_video":
                    # Provide actual larger frames for subtitle reading as well as the sheet.
                    for frame in sheet["frames"][2::4]:
                        blocks.extend(
                            [
                                {"type": "text", "text": "Subtitle detail: " + frame["id"]},
                                image_block(Path(frame["frame"])),
                            ]
                        )
            instructions = {
                "task": payload,
                "required_dimensions": CASE_RUBRICS[case["kind"]],
                "supplied_evidence_ids": sorted(ids),
            }
            # Save readable prompt; binary/base64 media remains in evidence files.
            write_json(self.output / "prompts" / (case["id"] + ".json"), instructions)
            messages = [
                {"role": "system", "content": RUBRIC_TEXT},
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": json.dumps(instructions, ensure_ascii=False)},
                        *blocks,
                    ],
                },
            ]
            evaluator = create_llm_as_judge(
                prompt=lambda **_kwargs: messages,
                judge=self.model,
                output_schema=Verdict.model_json_schema(),
                structured_output_kwargs={"method": "json_schema"},
            )
            result = evaluator(inputs=payload)
            row.update(
                state="scored", verdict=audit_verdict(result, case["kind"], ids), evidence=evidence
            )
        except Exception as error:
            # Transport errors remain errors, never zero-quality grades or fabricated scores.
            row.update(
                state="error",
                error_type=type(error).__name__,
                error=str(error).split("Request ID")[0][:500],
            )
        row["seconds"] = round(time.monotonic() - started, 3)
        write_json(target, row)
        return row
