"""Private ComfyUI client. Only the two server-defined SDXL workflows may be submitted."""

from __future__ import annotations

import hashlib
import time
from io import BytesIO
from typing import Any
from uuid import UUID

import httpx
from camcat.agent.errors import AgentInputError
from camcat.services.telemetry import provider_attempt
from PIL import Image, ImageOps

LIMIT = 20 * 1024 * 1024


def frame_size(portrait: bool) -> tuple[int, int]:
    return (576, 1024) if portrait else (1024, 576)


def normalize_frame(content: bytes, *, portrait: bool) -> Image.Image:
    try:
        with Image.open(BytesIO(content)) as image:
            if max(image.size) > 8192 or image.width * image.height > 24_000_000:
                raise ValueError
            rgb = ImageOps.exif_transpose(image).convert("RGB")
            return ImageOps.fit(rgb, frame_size(portrait), method=Image.Resampling.LANCZOS)
    except (Image.DecompressionBombError, ValueError, OSError) as exc:
        raise AgentInputError("分镜图片无效或尺寸过大。", code="generation_reference") from exc


def encode_frame(image: Image.Image) -> bytes:
    out = BytesIO()
    image.save(out, format="PNG")
    return out.getvalue()


def frame_graph(
    *, checkpoint: str, prompt: str, portrait: bool, seed: int, reference: str = ""
) -> dict[str, Any]:
    def node(kind: str, **args: Any) -> dict[str, Any]:
        return {"class_type": kind, "inputs": args}

    width, height = frame_size(portrait)
    graph = {
        "model": node("CheckpointLoaderSimple", ckpt_name=checkpoint),
        "positive": node("CLIPTextEncode", clip=["model", 1], text=prompt),
        "negative": node(
            "CLIPTextEncode",
            clip=["model", 1],
            text="watermark, captions, letters, split screen, collage, grid, deformed, blurry",
        ),
        "latent": node("EmptyLatentImage", width=width, height=height, batch_size=1),
        "sample": node(
            "KSampler",
            model=["model", 0],
            positive=["positive", 0],
            negative=["negative", 0],
            latent_image=["latent", 0],
            seed=seed,
            steps=24,
            cfg=6.0,
            sampler_name="dpmpp_2m",
            scheduler="karras",
            denoise=0.52 if reference else 1.0,
        ),
        "decode": node("VAEDecode", samples=["sample", 0], vae=["model", 2]),
        "save": node("PreviewImage", images=["decode", 0]),
    }
    if reference:
        graph["image"] = node("LoadImage", image=f"{reference} [temp]")
        graph["latent"] = node("VAEEncode", pixels=["image", 0], vae=["model", 2])
    return graph


class ComfyFrames:
    def __init__(self, url: str, checkpoint: str, timeout: float):
        self.url = url
        self.checkpoint = checkpoint
        self.timeout = timeout

    def make(
        self, prompt: str, portrait: bool, seed: int, reference: Image.Image | None = None
    ) -> Image.Image:
        if not self.url:
            raise AgentInputError(
                "分镜创作 Plus 需要设置 CAMCAT_KEYFRAME_COMFY_URL 并加载图像模型。",
                code="keyframe_config",
            )
        with (
            httpx.Client(base_url=self.url, timeout=20, trust_env=False) as client,
            provider_attempt("ComfyUI SDXL", "/prompt", 1, {}) as receipt,
        ):
            try:
                filename = ""
                if reference is not None:
                    content = encode_frame(reference)
                    name = "vs-" + hashlib.sha256(content).hexdigest() + ".png"
                    uploaded = (
                        client.post(
                            "/upload/image",
                            data={"type": "temp"},
                            files={"image": (name, content, "image/png")},
                        )
                        .raise_for_status()
                        .json()
                    )
                    if uploaded["type"] != "temp" or uploaded["name"] != name:
                        raise ValueError("invalid reference upload")
                    filename = name
                graph = frame_graph(
                    checkpoint=self.checkpoint,
                    prompt=prompt,
                    portrait=portrait,
                    seed=seed,
                    reference=filename,
                )
                submitted = client.post("/prompt", json={"prompt": graph}).raise_for_status().json()
                job_id = str(UUID(submitted["prompt_id"]))
                receipt["provider_job_id"] = job_id
                deadline = time.monotonic() + self.timeout
                while time.monotonic() < deadline:
                    history = client.get(f"/history/{job_id}").raise_for_status().json()
                    if job_id in history:
                        job = history[job_id]
                        if job["status"]["status_str"] != "success":
                            raise ValueError("keyframe failed")
                        (item,) = job["outputs"]["save"]["images"]
                        if item["type"] != "temp":
                            raise ValueError("invalid preview")
                        params = {k: item[k] for k in ("filename", "subfolder", "type")}
                        with client.stream("GET", "/view", params=params) as response:
                            response.raise_for_status()
                            data = bytearray()
                            for block in response.iter_bytes(65536):
                                data.extend(block)
                                if len(data) > LIMIT:
                                    raise ValueError("keyframe too large")
                        return normalize_frame(bytes(data), portrait=portrait)
                    time.sleep(0.5)
                raise AgentInputError("分镜图片生成超时。", code="generation_timeout")
            except AgentInputError:
                raise
            except (httpx.HTTPError, TypeError, ValueError, AttributeError, KeyError) as exc:
                raise AgentInputError(
                    "分镜图片生成失败，请检查 ComfyUI 服务、模型与任务记录。",
                    code="generation_provider",
                ) from exc
