"""Create the exact, versioned video-only operation for one videostudio shot."""

from __future__ import annotations

import hashlib
from pathlib import Path
from uuid import UUID

from pydantic import Field

from camcat.domain.project import MediaSourceRef, StrictModel, Transform
from camcat.resolve.context import ResolveError, ResolveTimeline, match_shot
from camcat.schemas import EditingSessionResponse


class OverlaySpec(StrictModel):
    session_id: UUID
    base_version: int = Field(ge=1)
    target: ResolveTimeline
    shot: int = Field(ge=1)
    segment_id: str
    source_id: str
    source_key_hash: str
    source_start_us: int = Field(ge=0)
    source_duration_us: int = Field(gt=0)
    speed: float = Field(gt=0, allow_inf_nan=False)
    fps_num: int = Field(gt=0)
    fps_den: int = Field(gt=0)
    start_frame: int
    frame_count: int = Field(gt=0)

    @property
    def copy_name(self) -> str:
        # Repeated attempts for one version and target must find the same copy.
        key = (
            self.session_id,
            self.base_version,
            self.target.project_id,
            self.target.timeline_id,
            self.segment_id,
        )
        suffix = hashlib.sha256(repr(key).encode()).hexdigest()[:16]
        return f"videostudio-v{self.base_version}-{suffix}"


class OverlayPlan(StrictModel):
    spec: OverlaySpec
    media_path: Path
    media_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")


def source_for(session: EditingSessionResponse, source_id: str) -> MediaSourceRef:
    source = next(item for item in session.state.sources if item.source_id == source_id)
    if source.retention_class == "transient_4h" or source.origin == "user_upload":
        raise ResolveError("transient_source", "临时上传素材不能转存为剪辑机的长期素材。")
    if source.origin == "licensed_library":
        if not source.metadata.get("license_name") or not source.metadata.get("source_url"):
            raise ResolveError("missing_license", "素材缺少授权或来源记录。")
    elif source.origin != "generated_video":
        raise ResolveError("wrong_media", "覆盖镜头需要视频素材。")
    return source


def overlay_spec(session: EditingSessionResponse, target: ResolveTimeline) -> OverlaySpec:
    shot, segment = match_shot(session, target)
    clip = target.clip
    if not (target.project_id and target.timeline_id and clip and clip.item_id):
        raise ResolveError("missing_ids", "请重新执行 inspect，快照需要包含工程、时间线和片段 ID。")
    source = source_for(session, segment.source_id)
    canvas = session.state.canvas
    duration = clip.end - clip.start
    if segment.transform != Transform():
        raise ResolveError("unsupported_transform", "当前只支持无额外空间变换的覆盖镜头。")
    return OverlaySpec(
        session_id=session.editing_session_id,
        base_version=session.state_version,
        target=target,
        shot=shot,
        segment_id=segment.segment_id,
        source_id=segment.source_id,
        source_key_hash=hashlib.sha256(source.storage_key.encode()).hexdigest(),
        source_start_us=segment.source_start_us,
        source_duration_us=segment.source_duration_us,
        speed=segment.speed,
        fps_num=canvas.fps_num,
        fps_den=canvas.fps_den,
        start_frame=clip.start,
        frame_count=duration,
    )


def media_digest(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def validate_plan(plan: OverlayPlan, current: EditingSessionResponse) -> None:
    if (
        current.editing_session_id != plan.spec.session_id
        or current.state_version != plan.spec.base_version
        or overlay_spec(current, plan.spec.target) != plan.spec
    ):
        raise ResolveError("stale_session", "计划与当前 videostudio 会话不一致，请重新生成计划。")
    path = plan.media_path
    if (
        not path.is_absolute()
        or path.is_symlink()
        or path.name != f"{plan.spec.copy_name}.mov"
        or not path.is_file()
        or media_digest(path) != plan.media_sha256
    ):
        raise ResolveError("media_changed", "计划中的本地媒体已丢失或发生变化。")
