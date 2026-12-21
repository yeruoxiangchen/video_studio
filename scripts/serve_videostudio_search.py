"""Run the project's real Qwen embedding endpoint alone on a single free Linux GPU."""

from __future__ import annotations

import argparse
import json
import logging
import os
import subprocess
import sys
import threading
from pathlib import Path
from typing import Any


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gpu", type=int, required=True)
    args = parser.parse_args()
    repo = Path(__file__).resolve().parents[1]
    data = Path(os.environ.get("CAMCAT_STUDIO_DATA", "/data/zjr/camcat_studio"))
    out = Path(os.environ.get("VIDEOSTUDIO_DATA", "/data/zjr/videostudio"))
    sys.path[:0] = [str(repo), str(repo / "apps/api"), str(repo / "third_party/qwen3_vl")]
    from videostudio.local_models import local_key

    key = local_key("VIDEOSTUDIO_EMBEDDING_API_KEY")
    if len(key) < 24:
        raise RuntimeError("Set a private embedding key")
    spec = json.loads((repo / "infra/local-models.lock.json").read_text())["embedding"]
    folder = data / "models" / "Qwen3-VL-Embedding-8B"
    recorded = json.loads((folder / "camcat-source.json").read_text())
    if any(recorded[k] != spec[k] for k in ("repository", "revision")):
        raise RuntimeError("Prepare the pinned local embedding model first")
    gpu, free = (
        subprocess.check_output(
            [
                "nvidia-smi",
                "--id=" + str(args.gpu),
                "--query-gpu=uuid,memory.free",
                "--format=csv,noheader,nounits",
            ],
            timeout=12,
            text=True,
        )
        .strip()
        .split(",")
    )
    if int(free) < 22528:
        raise RuntimeError("The selected GPU needs at least 22528 MiB free")
    cache = out / "cache"
    (out / "tmp").mkdir(parents=True, exist_ok=True)
    os.environ.update(
        CUDA_VISIBLE_DEVICES=gpu.strip(),
        CUDA_DEVICE_ORDER="PCI_BUS_ID",
        CAMCAT_LOCAL_MODELS_API_KEY=key,
        HF_HUB_OFFLINE="1",
        TRANSFORMERS_OFFLINE="1",
        TOKENIZERS_PARALLELISM="false",
        TMPDIR=str(out / "tmp"),
        TORCH_HOME=str(cache / "torch"),
        HF_HOME=str(cache / "huggingface"),
        HF_HUB_CACHE=str(cache / "huggingface/hub"),
        TORCH_EXTENSIONS_DIR=str(cache / "torch_extensions"),
        MPLCONFIGDIR=str(cache / "matplotlib"),
        XDG_CACHE_HOME=str(cache),
        CUDA_CACHE_PATH=str(cache / "cuda"),
    )
    import torch
    import uvicorn
    from fastapi import Depends, FastAPI
    from src.models.qwen3_vl_embedding import Qwen3VLEmbedder

    from services.local_models.protocol import StrictVisionErrors, normalize_mrl
    from services.local_models.server import authorize, embedding

    torch.set_num_threads(2)
    torch.cuda.set_per_process_memory_fraction(0.86, 0)
    logger = logging.getLogger("src.models.qwen3_vl_embedding")
    logger.handlers = [StrictVisionErrors()]
    logger.propagate = False
    logging.getLogger("qwen_vl_utils.vision_process").setLevel(logging.WARNING)
    lock = threading.Lock()
    encoder = Qwen3VLEmbedder(
        str(folder),
        max_length=8192,
        min_pixels=4096,
        max_pixels=262144,
        total_pixels=2097152,
        fps=1.0,
        max_frames=16,
        torch_dtype=torch.bfloat16,
        attn_implementation="sdpa",
        local_files_only=True,
        low_cpu_mem_usage=True,
    )

    class SearchEngine:
        root = out

        def embed(self, item: dict[str, Any]) -> list[float]:
            with lock, torch.cuda.device(0), torch.inference_mode():
                vector = encoder.process([item])[0].float().cpu().tolist()
                return normalize_mrl(vector)

    app = FastAPI(title="videostudio visual search", docs_url=None, redoc_url=None)
    app.state.runtime = SearchEngine()
    app.post("/v1/embeddings", dependencies=[Depends(authorize)])(embedding)

    @app.get("/health")
    def health() -> dict[str, Any]:
        return {"embedding": spec["repository"], "dimensions": spec["dimension"]}

    uvicorn.run(app, host="127.0.0.1", port=18975, workers=1, access_log=False)


if __name__ == "__main__":
    main()
