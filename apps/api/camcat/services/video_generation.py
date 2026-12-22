"""Submit bounded video jobs to the internal 帧间 Studio worker."""

from __future__ import annotations

import hashlib
import json
import time
from contextlib import suppress
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Annotated, Any, Literal

import httpx
from pydantic import BaseModel, StringConstraints, TypeAdapter, ValidationError

from camcat.agent.errors import AgentInputError
from camcat.agent.video_generation import CameraStep
from camcat.config import Settings, VideoGenerationModel
from camcat.domain.project import MediaSourceRef
from camcat.media.ffmpeg import MediaCommandError, extract_analysis_frame, probe, tilt_up_reframe
from camcat.media.orbit import OrbitMotion, render_orbital_illustration
from camcat.retrieval.service import decode_query_image
from camcat.services.object_store import ObjectStore
from camcat.services.telemetry import provider_attempt

WAN_FPS = 16
WAN_MODEL = "Wan 2.2 TI2V-5B"
MAX_OUTPUT_BYTES = 64 * 1024 * 1024
AssetId = Annotated[str, StringConstraints(pattern=r"^[0-9a-f]{32}$")]
DepthBackend = Literal["ltxv13b_depth", "wan22_fun_depth"]
GenerationBackend = VideoGenerationModel | Literal["minwm_wan21"] | DepthBackend


@dataclass(frozen=True)
class VideoProfile:
    name: str
    fps: int
    frame_stride: int
    steps: int
    guidance: float
    supports_negative_prompt: bool = True


VIDEO_PROFILES: dict[GenerationBackend, VideoProfile] = {
    "wan22": VideoProfile(WAN_MODEL, WAN_FPS, 4, 20, 5.0),
    "ltxv13b": VideoProfile("LTX-Video 13B Distilled FP8", 24, 8, 8, 1.0),
    "ltx23_22b": VideoProfile(
        "LTX-2.3 22B Distilled", 24, 8, 8, 1.0, supports_negative_prompt=False
    ),
    "ltxv13b_depth": VideoProfile("LTX-Video 13B · IC-LoRA 深度运镜", 24, 8, 8, 1.0),
    "minwm_wan21": VideoProfile("Wan 2.1 1.3B · minWM", 16, 4, 50, 8.0),
    "wan22_fun_depth": VideoProfile("Wan 2.2 Fun 5B · 参考运镜", 24, 4, 50, 6.0),
}


class GenerationJob(BaseModel):
    id: AssetId
    model: GenerationBackend
    status: Literal["queued", "dispatching", "running", "succeeded", "failed", "cancelled"]
    outputs: list[AssetId]
    created: float
    started: float | None
    updated: float


class ReferenceUpload(BaseModel):
    id: AssetId


class MotionGuide(BaseModel):
    id: AssetId
    description: str
    width: int
    height: int
    frames: int
    fps: int


class CameraGuideParams(BaseModel):
    prompt: str
    width: int
    height: int
    fps: int
    frames: int
    camera_path: list[CameraStep]


class CameraGuide(GenerationJob):
    params: CameraGuideParams


def frames_for_window(duration_us: int, *, model: GenerationBackend = "wan22") -> int:
    if not 0 < duration_us <= 7_500_000:
        raise AgentInputError(
            "单个生成镜头需在 7.5 秒以内，请指定更短的替换范围。", code="generation_window"
        )
    spec = VIDEO_PROFILES[model]
    stride_us = spec.frame_stride * 1_000_000
    # Round the source up to the temporal grid and leave one frame after the edit.
    blocks = (duration_us * spec.fps + stride_us - 1) // stride_us
    return max(17, spec.frame_stride * blocks + 1)


def submission_attempts(key: str) -> list[dict[str, Any]]:
    """A busy worker may have queued the job before the first response arrives."""
    return [
        {"headers": {"Idempotency-Key": key}, "timeout": httpx.Timeout(20, connect=10, read=wait)}
        for wait in (20, 40, 80)
    ]


class VideoGenerationService:
    def __init__(self, settings: Settings, *, object_store: ObjectStore) -> None:
        self.base_url = settings.video_generation_url
        self.keyframe_url = settings.keyframe_comfy_url
        self.keyframe_checkpoint = settings.keyframe_checkpoint
        self.keyframe_timeout = settings.keyframe_timeout_seconds
        self.creation_candidates = settings.creation_candidates
        self.model = settings.video_generation_model
        self.prompt_strategy = settings.video_prompt_strategy
        self.depth_model: DepthBackend = (
            "ltxv13b_depth" if self.model in {"ltxv13b", "ltx23_22b"} else "wan22_fun_depth"
        )
        self.camera_enabled = settings.camera_generation_enabled
        self.reference_enabled = settings.motion_reference_enabled
        self.generated_depth_enabled = settings.generated_depth_guide_enabled
        self.profile = VIDEO_PROFILES[self.model]
        self.timeout = settings.video_generation_timeout_seconds
        self.object_store = object_store
        self.root = Path(settings.runtime_dir) / "generated-video"

    def motion_guides(self, duration_us: int, *, portrait: bool) -> list[MotionGuide]:
        if not self.reference_enabled or duration_us > 5_000_000:
            return []
        try:
            with httpx.Client(base_url=self.base_url, timeout=15, trust_env=False) as client:
                payload = client.get("/api/motion-guides").raise_for_status().json()
            guides = TypeAdapter(list[MotionGuide]).validate_python(payload["items"])
        except (httpx.HTTPError, ValueError, KeyError) as error:
            raise AgentInputError("运镜参考库读取失败。", code="generation_provider") from error
        return [
            g for g in guides if (g.width, g.height) == ((480, 832) if portrait else (832, 480))
        ]

    def generate(
        self,
        *,
        session_id: str,
        scope: str,
        prompt: str,
        negative_prompt: str,
        duration_us: int,
        portrait: bool,
        attempt: int,
        persistent: bool = False,
        reference: tuple[MediaSourceRef, int] | None = None,
        initial_image: str | None = None,
        camera_finish: Literal["none", "tilt_up"] = "none",
        camera_path: list[CameraStep] | None = None,
        guide: CameraGuide | None = None,
        motion_guide: MotionGuide | None = None,
        generated_depth_guide: CameraGuide | None = None,
    ) -> MediaSourceRef:
        if initial_image and (
            reference or camera_path or guide or motion_guide or generated_depth_guide
        ):
            raise AgentInputError("请为首帧生成选择一种画面参考。", code="generation_reference")
        if camera_path is not None and (
            not self.camera_enabled or reference or guide or camera_finish != "none"
        ):
            raise AgentInputError("相机轨迹工具不可用于当前镜头。", code="generation_configuration")
        if guide and (self.model != "ltxv13b" or reference or camera_finish != "none"):
            raise AgentInputError("运镜视频再生成需要 LTX。", code="generation_configuration")
        model: GenerationBackend = "minwm_wan21" if camera_path is not None else self.model
        if generated_depth_guide is not None:
            if (
                not self.generated_depth_enabled
                or motion_guide
                or guide
                or reference
                or camera_path
                or camera_finish != "none"
                or duration_us > 5_000_000
            ):
                raise AgentInputError(
                    "本次镜头不支持从相机样片提取深度。", code="generation_configuration"
                )
            model = self.depth_model
        if motion_guide is not None:
            if (
                not self.reference_enabled
                or camera_path
                or reference
                or guide
                or camera_finish != "none"
            ):
                raise AgentInputError(
                    "参考运镜工具不可用于当前镜头。", code="generation_configuration"
                )
            model = self.depth_model
        profile = VIDEO_PROFILES[model]
        dimensions = (832, 480)
        if model == "ltx23_22b":
            dimensions = (768, 448)
        elif camera_path is not None:
            dimensions = (512, 288)
        width, height = reversed(dimensions) if portrait else dimensions
        seed = int(hashlib.sha256(scope.encode()).hexdigest()[:8], 16)
        body: dict[str, Any] = {
            "mode": "text-to-video",
            "prompt": prompt,
            "width": width,
            "height": height,
            "frames": frames_for_window(duration_us, model=model),
            "fps": profile.fps,
            "steps": profile.steps,
            "guidance": profile.guidance,
            "seed": seed,
        }
        if profile.supports_negative_prompt:
            body["negative_prompt"] = negative_prompt
        if model != "wan22":
            body["video_model"] = model
        if camera_path is not None:
            body["camera_path"] = [move.model_dump(mode="json") for move in camera_path]
        if motion_guide:
            body["motion_guide_id"] = motion_guide.id
        if generated_depth_guide:
            body["camera_guide_asset_id"] = generated_depth_guide.outputs[0]
        if guide:
            width, height = guide.params.width, guide.params.height
            body.update(
                mode="video-to-video",
                input_asset_id=guide.outputs[0],
                width=width,
                height=height,
                frames=((guide.params.frames - 1 + 7) // 8) * 8 + 1,
                fps=guide.params.fps,
            )
        with (
            httpx.Client(base_url=self.base_url, timeout=20, trust_env=False) as client,
            provider_attempt(profile.name, "/api/jobs", attempt, {}) as receipt,
        ):
            try:
                if initial_image:
                    try:
                        content = decode_query_image(initial_image)
                    except ValueError as error:
                        raise AgentInputError(
                            "首帧图片无效或超过 20 MiB。", code="generation_reference"
                        ) from error
                    uploaded = client.post(
                        "/api/uploads",
                        files={"file": ("first-frame", content, "application/octet-stream")},
                    )
                    body["mode"] = "image-to-video"
                    body["input_asset_id"] = ReferenceUpload.model_validate_json(
                        uploaded.raise_for_status().content
                    ).id
                elif reference:
                    body["mode"] = "image-to-video"
                    body["input_asset_id"] = self._reference_frame(client, *reference)
                fingerprint = json.dumps({"scope": scope, "body": body}, sort_keys=True)
                key = "camcat-video-" + hashlib.sha256(fingerprint.encode()).hexdigest()
                job = self._submit(client, body, key)
                receipt["provider_job_id"] = job.id
                if job.model != model:
                    with suppress(httpx.HTTPError):
                        client.post(f"/api/jobs/{job.id}/cancel").raise_for_status()
                    raise AgentInputError(
                        "生成服务返回的模型与当前配置不符。", code="generation_model_mismatch"
                    )
                done = self._wait(client, job)
                receipt["queue_seconds"] = round((done.started or done.created) - done.created, 3)
                receipt["generation_seconds"] = round(
                    done.updated - (done.started or done.created), 3
                )
                source = self._import_asset(
                    client,
                    done,
                    session_id=session_id,
                    seed=seed,
                    duration_us=duration_us,
                    width=width,
                    height=height,
                    persistent=persistent,
                    camera_finish=camera_finish,
                    camera_path=body.get("camera_path"),
                )
                if body["mode"] == "image-to-video":
                    source.metadata["generation_mode"] = "image-to-video"
                if guide:
                    receipt["camera_guide_job_id"] = guide.id
                    source.metadata.update(
                        generation_mode="video-to-video",
                        camera_guide_job_id=guide.id,
                        camera_guide_asset_id=guide.outputs[0],
                        camera_path=[move.model_dump() for move in guide.params.camera_path],
                    )
                if motion_guide:
                    source.metadata.update(
                        motion_guide_id=motion_guide.id,
                        motion_guide_description=motion_guide.description,
                    )
                if generated_depth_guide:
                    source.metadata.update(
                        generation_mode="camera-depth-to-video",
                        camera_guide_job_id=generated_depth_guide.id,
                        camera_guide_asset_id=generated_depth_guide.outputs[0],
                        camera_path=[
                            m.model_dump() for m in generated_depth_guide.params.camera_path
                        ],
                    )
                return source
            except (httpx.HTTPError, ValidationError, MediaCommandError) as error:
                raise AgentInputError(
                    "视频生成服务本次调用失败，请查看任务记录。", code="generation_provider"
                ) from error

    def camera_guide(self, source: MediaSourceRef) -> CameraGuide:
        meta = source.metadata
        if source.origin != "generated_video":
            raise AgentInputError("请选择已生成的运镜镜头。", code="generation_reference")
        asset: str | None
        if meta.get("generation_backend") == "minwm_wan21":
            ident, asset = meta.get("generation_job_id"), source.source_id
        else:
            ident, asset = meta.get("camera_guide_job_id"), meta.get("camera_guide_asset_id")
        try:
            job_id = TypeAdapter(AssetId).validate_python(ident)
            with httpx.Client(base_url=self.base_url, timeout=20, trust_env=False) as client:
                response = client.get(f"/api/jobs/{job_id}")
                guide = CameraGuide.model_validate_json(response.raise_for_status().content)
        except (httpx.HTTPError, ValidationError) as error:
            raise AgentInputError("原运镜生成任务不可用。", code="generation_reference") from error
        if (
            guide.id != job_id
            or guide.model != "minwm_wan21"
            or guide.status != "succeeded"
            or guide.outputs != [asset]
        ):
            raise AgentInputError("运镜参考与当前素材不匹配。", code="generation_reference")
        return guide

    def _reference_frame(self, client: httpx.Client, source: MediaSourceRef, at_us: int) -> str:
        with TemporaryDirectory(dir=self.root) as directory:
            work = Path(directory)
            path = work / "previous.mp4"
            frame = work / "previous.jpg"
            self.object_store.download_file(source.storage_key, path)
            extract_analysis_frame(path, frame, at=at_us / 1e6)
            with frame.open("rb") as image:
                response = client.post(
                    "/api/uploads", files={"file": (frame.name, image, "image/jpeg")}
                )
        return ReferenceUpload.model_validate_json(response.raise_for_status().content).id

    def orbit_illustration(
        self,
        *,
        session_id: str,
        scope: str,
        motion: OrbitMotion,
        duration_us: int,
        portrait: bool,
        attempt: int,
    ) -> MediaSourceRef:
        width, height = (480, 832) if portrait else (832, 480)
        identity = hashlib.sha256((scope + motion.model_dump_json()).encode()).hexdigest()
        asset_id = identity[:32]
        seed = int(identity[32:40], 16)
        model = "Orbital illustration"
        storage_key = f"temporary/localization/{session_id}/generated-video/{asset_id}.mp4"
        self.root.mkdir(parents=True, exist_ok=True)
        with (
            provider_attempt(model, "render_orbit", attempt, {}) as receipt,
            TemporaryDirectory(dir=self.root) as directory,
        ):
            receipt["provider_job_id"] = asset_id
            output = Path(directory) / "orbit.mp4"
            render_orbital_illustration(
                output,
                motion,
                width=width,
                height=height,
                fps=WAN_FPS,
                frames=frames_for_window(duration_us),
                seed=seed,
            )
            duration = round(probe(output).video_duration * 1e6)
            if duration < duration_us:
                raise MediaCommandError("Orbital illustration is shorter than the cutaway")
            with output.open("rb") as stream:
                digest = hashlib.file_digest(stream, "sha256").hexdigest()
            self.object_store.upload_file(output, storage_key, "video/mp4")
        return MediaSourceRef(
            source_id=asset_id,
            origin="generated_video",
            storage_key=storage_key,
            retention_class="transient_4h",
            metadata={
                "filename": "火星公转示意.mp4",
                "duration_us": duration,
                "sha256": digest,
                "generation_job_id": asset_id,
                "generation_model": model,
                "generation_backend": "render_orbit",
                "seed": seed,
                "orbit": motion.model_dump(mode="json"),
            },
        )

    @staticmethod
    def _submit(client: httpx.Client, body: dict[str, Any], key: str) -> GenerationJob:
        attempts = submission_attempts(key)
        for index, options in enumerate(attempts):
            try:
                response = client.post("/api/jobs", json=body, **options)
                break
            except httpx.TransportError:
                if index == len(attempts) - 1:
                    raise
                time.sleep(0.5 * 2**index)
        return GenerationJob.model_validate_json(response.raise_for_status().content)

    def _wait(self, client: httpx.Client, job: GenerationJob) -> GenerationJob:
        deadline = time.monotonic() + self.timeout
        url = f"/api/jobs/{job.id}"
        while job.status in {"queued", "dispatching", "running"}:
            if time.monotonic() >= deadline:
                with suppress(httpx.HTTPError):
                    client.post(f"{url}/cancel").raise_for_status()
                raise AgentInputError("视频生成超过等待时限。", code="generation_timeout")
            time.sleep(2)
            try:
                response = client.get(url)
            except httpx.TransportError:
                # The worker already owns the acknowledged job. Retry the status read.
                continue
            job = GenerationJob.model_validate_json(response.raise_for_status().content)
        if job.status != "succeeded" or len(job.outputs) != 1:
            raise AgentInputError("生成任务没有产出可用视频。", code="generation_provider")
        return job

    def _import_asset(
        self,
        client: httpx.Client,
        job: GenerationJob,
        *,
        session_id: str,
        seed: int,
        duration_us: int,
        width: int,
        height: int,
        persistent: bool,
        camera_finish: Literal["none", "tilt_up"],
        camera_path: list[dict[str, Any]] | None = None,
    ) -> MediaSourceRef:
        profile = VIDEO_PROFILES[job.model]
        asset_id = job.outputs[0]
        prefix = "generated" if persistent else "temporary"
        extension = "-tilt-up.mp4" if camera_finish == "tilt_up" else ".mp4"
        storage_key = f"{prefix}/localization/{session_id}/generated-video/{asset_id}{extension}"
        self.root.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=self.root) as directory:
            output = Path(directory) / "cutaway.mp4"
            size = 0
            with (
                client.stream("GET", f"/api/assets/{asset_id}") as response,
                output.open("wb") as file,
            ):
                response.raise_for_status()
                for chunk in response.iter_bytes(1024 * 1024):
                    size += len(chunk)
                    if size > MAX_OUTPUT_BYTES:
                        raise AgentInputError("生成文件超过素材大小上限。", code="generation_media")
                    file.write(chunk)
            if camera_finish == "tilt_up":
                reframed = Path(directory) / "reframed.mp4"
                tilt_up_reframe(
                    output,
                    reframed,
                    width=width,
                    height=height,
                    fps=profile.fps,
                    frames=frames_for_window(duration_us, model=job.model),
                )
                output = reframed
            media = probe(output)
            measured_us = round(media.video_duration * 1_000_000)
            if measured_us < duration_us or (media.width, media.height) != (width, height):
                raise AgentInputError(
                    "生成视频的时长或画幅不符合替换要求。", code="generation_media"
                )
            with output.open("rb") as stream:
                digest = hashlib.file_digest(stream, "sha256").hexdigest()
            self.object_store.upload_file(output, storage_key, "video/mp4")
        return MediaSourceRef(
            source_id=asset_id + ("-tilt-up" if camera_finish == "tilt_up" else ""),
            origin="generated_video",
            storage_key=storage_key,
            retention_class="generated" if persistent else "transient_4h",
            metadata={
                "filename": "AI 生成资料画面.mp4",
                "duration_us": measured_us,
                "sha256": digest,
                "generation_job_id": job.id,
                "generation_model": profile.name,
                "generation_backend": job.model,
                "seed": seed,
                **({"camera_path": camera_path} if camera_path is not None else {}),
                **({"camera_finish": camera_finish} if camera_finish != "none" else {}),
            },
        )
