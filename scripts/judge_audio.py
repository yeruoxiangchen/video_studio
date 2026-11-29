"""Actual Qwen2-Audio inference; audio is passed to the model, not replaced by ASR text."""

from __future__ import annotations

import argparse
import json
import os
import subprocess
from pathlib import Path

from scripts.judge_protocol import (
    CASE_RUBRICS,
    PROTOCOL,
    RUBRIC_TEXT,
    Verdict,
    audit_verdict,
    fingerprint,
)
from scripts.public_benchmark_protocol import write_json


def prepare(config: dict, root: Path) -> None:
    from huggingface_hub import HfApi, snapshot_download

    spec = config["audio_judge"]
    destination = root / "models/Qwen2-Audio-7B-Instruct"
    try:
        plan = destination / "judge-download-plan.json"
        if not plan.exists():
            info = HfApi(token=False).model_info(
                spec["repository"],
                revision=spec["revision"],
                files_metadata=True,
            )
            weights = []
            for item in info.siblings:
                if item.rfilename.endswith(".safetensors"):
                    lfs = item.lfs
                    digest = lfs.get("sha256") if isinstance(lfs, dict) else lfs.sha256
                    weights.append({"file": item.rfilename, "bytes": item.size, "sha256": digest})
            write_json(plan, {**spec, "weights": weights})
        snapshot_download(
            repo_id=spec["repository"],
            revision=spec["revision"],
            local_dir=destination,
            token=False,
            max_workers=2,
            allow_patterns=["*.json", "*.safetensors", "*.txt", "*.tiktoken", "*.model"],
        )
    except Exception as error:
        # Avoid emitting temporary signed CDN links into run logs.
        raise RuntimeError("Pinned audio model download failed: " + type(error).__name__) from None
    write_json(destination / "judge-source.json", {**spec, "license": "apache-2.0"})


def run(args: argparse.Namespace, config: dict, root: Path) -> None:
    os.environ["CUDA_VISIBLE_DEVICES"] = str(args.gpu)
    os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
    import soundfile as sf
    import torch
    from transformers import AutoProcessor, Qwen2AudioForConditionalGeneration

    from services.local_models.generation import StructuredDecoder

    torch.set_num_threads(4)
    torch.cuda.set_per_process_memory_fraction(0.84, 0)
    folder = root / "models/Qwen2-Audio-7B-Instruct"
    spec = config["audio_judge"]
    receipt = json.loads((folder / "judge-source.json").read_text())
    if receipt["revision"] != spec["revision"]:
        raise ValueError("Unexpected audio judge revision")
    processor = AutoProcessor.from_pretrained(folder, local_files_only=True)
    model = Qwen2AudioForConditionalGeneration.from_pretrained(
        folder,
        local_files_only=True,
        dtype=torch.bfloat16,
        device_map={"": 0},
        attn_implementation="sdpa",
    ).eval()
    decoder = StructuredDecoder(processor.tokenizer, model.config.text_config.vocab_size)
    jobs = json.loads(args.jobs.read_text())
    for index, case in enumerate([x for x in jobs if x["kind"] == "dubbing"]):
        key = fingerprint(case, spec["repository"] + "@" + spec["revision"])
        target = args.output / "scores" / (case["id"] + ".json")
        if target.exists() and json.loads(target.read_text()).get("fingerprint") == key:
            continue
        write_json(
            args.output / "audio-status.json",
            {
                "state": "running",
                "case": case["id"],
                "completed": index,
                "total": 20,
                "gpu": args.gpu,
            },
        )
        wave = args.output / "evidence" / case["id"] / "model-input.wav"
        wave.parent.mkdir(parents=True, exist_ok=True)
        subprocess.run(
            [
                "ffmpeg",
                "-v",
                "error",
                "-nostdin",
                "-y",
                "-i",
                case["audio"],
                "-ac",
                "1",
                "-ar",
                "16000",
                str(wave),
            ],
            check=True,
            capture_output=True,
            timeout=60,
        )
        audio, rate = sf.read(wave, dtype="float32")
        if rate != 16000:
            raise ValueError("Actual audio sample rate mismatch")
        evidence_id = "audio@0.000-" + f"{len(audio) / rate:.3f}"
        prompt = (
            RUBRIC_TEXT
            + "\nRequired dimensions: "
            + str(CASE_RUBRICS["dubbing"])
            + "\nExpected spoken text: "
            + case["hypothesis"]
            + "\nActual supplied audio evidence ID: "
            + evidence_id
            + "\nJudge the actual audible performance. Return JSON schema: "
            + json.dumps(Verdict.model_json_schema())
        )
        messages = [
            {
                "role": "user",
                "content": [
                    {"type": "audio", "audio_url": str(wave)},
                    {"type": "text", "text": prompt},
                ],
            }
        ]
        text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        inputs = processor(text=text, audio=[audio], sampling_rate=rate, return_tensors="pt")
        inputs = inputs.to("cuda:0")
        inputs["input_features"] = inputs["input_features"].to(torch.bfloat16)
        with torch.inference_mode():
            generated = model.generate(
                **inputs,
                max_new_tokens=1400,
                do_sample=False,
                logits_processor=decoder.logits_processor(Verdict.model_json_schema()),
                max_time=180,
            )
        answer = processor.batch_decode(
            generated[:, inputs.input_ids.shape[1] :], skip_special_tokens=True
        )[0]
        verdict = audit_verdict(json.loads(answer), "dubbing", {evidence_id})
        write_json(
            target,
            {
                "case_id": case["id"],
                "kind": "dubbing",
                "state": "scored",
                "fingerprint": key,
                "model": spec,
                "protocol": PROTOCOL,
                "evidence": [{"id": evidence_id, "path": str(wave)}],
                "verdict": verdict,
            },
        )
        del inputs, generated
    write_json(args.output / "audio-status.json", {"state": "complete"})


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=["prepare", "run"])
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--jobs", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--gpu", type=int)
    args = parser.parse_args()
    config = json.loads(args.config.read_text())
    root = Path(os.environ["CAMCAT_STUDIO_DATA"])
    if args.action == "prepare":
        prepare(config, root)
    else:
        run(args, config, root)


if __name__ == "__main__":
    main()
