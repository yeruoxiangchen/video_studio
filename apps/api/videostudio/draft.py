"""A local edit branch. Only immutable timeline patches are persisted, never copies of inputs."""

from __future__ import annotations

import os
from datetime import UTC, datetime
from fractions import Fraction
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import Any
from uuid import UUID, uuid4

import jsonpatch
from camcat.agent.visual_edit import primary_segments
from camcat.domain.commands import DomainEditCommand
from camcat.domain.project import (
    Canvas,
    EditingProjectV2,
    MediaSourceRef,
    StrictModel,
    TimelineV2,
    VideoSegment,
    VideoTrack,
)
from camcat.domain.reducer import reduce_commands
from camcat.editing.linked_audio import (
    linked_background_audio_commands,
    linked_source_audio_updates,
)
from camcat.rendering.fingerprint import fingerprint_media, probe_json
from camcat.rendering.materialization import MaterializedSources
from camcat.resolve.context import ResolveError
from camcat.resolve.stage import local_media
from camcat.schemas import EditingSessionResponse
from camcat.timeline.compiler import TimelineCompilerV2
from camcat.timeline.schemas import CompiledTimelineV2, RenderProfile
from camcat.timeline.validator import TimelineValidationError, content_hash
from pydantic import ValidationError


class Revision(StrictModel):
    session_id: UUID
    base_version: int
    before: str
    after: str
    action: str
    created_at: datetime
    operations: list[dict[str, Any]]


class EditReceipt(StrictModel):
    base_version: int
    duration_s: float
    frames: int


def publish(path: Path, payload: str) -> None:
    # Publish complete bytes exactly once. Two stdio processes may share this branch.
    path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, mode="w", encoding="utf-8") as tmp:
        tmp.write(payload)
        tmp.flush()
        os.fsync(tmp.fileno())
        os.link(tmp.name, path)


def local_session(root: Path, videos: list[str]) -> EditingSessionResponse:
    """Reference user-supplied local files in order without ingesting them into the library."""
    clips: list[VideoSegment] = []
    sources: list[MediaSourceRef] = []
    position = 0
    canvas = None
    for i, key in enumerate(videos, 1):
        path = local_media(root, key)
        report = probe_json(path)
        stream = next(
            (
                s
                for s in report["streams"]
                if s.get("codec_type") == "video"
                and not s.get("disposition", {}).get("attached_pic")
            ),
            None,
        )
        if not stream:
            raise ResolveError("invalid_media", "输入素材缺少视频轨。")
        if canvas is None:
            rate = Fraction(stream.get("avg_frame_rate") or "0")
            if rate not in (24, 25, 30, 50, 60, Fraction(30000, 1001), Fraction(60000, 1001)):
                rate = Fraction(30)
            canvas = Canvas(
                width=int(stream["width"]) // 2 * 2,
                height=int(stream["height"]) // 2 * 2,
                fps_num=rate.numerator,
                fps_den=rate.denominator,
            )
        duration = round(float(stream.get("duration") or report["format"]["duration"]) * 1e6)
        source_id = f"video-{i}"
        sources.append(
            MediaSourceRef(
                source_id=source_id,
                origin="user_upload",
                storage_key=key,
                retention_class="transient_4h",
                metadata={"title": path.stem},
            )
        )
        clips.append(
            VideoSegment(
                segment_id=f"shot-{i}",
                source_id=source_id,
                timeline_start_us=position,
                timeline_duration_us=duration,
                source_start_us=0,
                source_duration_us=duration,
            )
        )
        position += duration
    if not canvas:
        raise ResolveError("invalid_media", "请提供本地视频。")
    return EditingSessionResponse(
        editing_session_id=uuid4(),
        state_version=1,
        updated_at=datetime.now(UTC),
        state=EditingProjectV2(
            project_id=str(uuid4()),
            title="videostudio",
            goal="按输入顺序建立本地草稿",
            canvas=canvas,
            sources=sources,
            timeline=TimelineV2(tracks=[VideoTrack(track_id="main", name="画面", segments=clips)]),
        ),
    )


def initialize(session_file: Path, root: Path, videos: list[str]) -> EditReceipt:
    session = local_session(root, videos)
    timeline, _ = Draft(session_file, root, None).compile(session)
    try:
        publish(session_file, session.model_dump_json(by_alias=True, indent=2))
    except FileExistsError as exc:
        raise ResolveError("output_exists", "草稿已存在，请指定新的文件名。") from exc
    return receipt(timeline)


def receipt(timeline: CompiledTimelineV2) -> EditReceipt:
    return EditReceipt(
        base_version=timeline.state_version,
        duration_s=timeline.duration_us / 1e6,
        frames=timeline.frame_count,
    )


def shot_at(session: EditingSessionResponse, shot: int) -> VideoSegment:
    clips = primary_segments(session.state)
    if not 1 <= shot <= len(clips):
        raise ResolveError("unknown_shot", "请用时间线里从 1 开始的镜头编号。")
    return clips[shot - 1]


class Draft:
    def __init__(self, session_file: Path, root: Path, workspace: Path | None):
        self.path = session_file
        self.root = root.resolve()
        self.workspace = workspace
        self._sources: MaterializedSources = {}
        self._stats: dict[str, os.stat_result] = {}

    def current(self, version: int | None = None) -> EditingSessionResponse:
        try:
            session = EditingSessionResponse.model_validate_json(self.path.read_bytes())
            if self.workspace is not None:
                for path in sorted(self.workspace.glob("v[0-9]*.json")):
                    entry = Revision.model_validate_json(path.read_bytes())
                    if (
                        path.name != self._name(session.state_version + 1)
                        or entry.session_id != session.editing_session_id
                        or entry.base_version != session.state_version
                        or entry.before != content_hash(session.state)
                    ):
                        raise ResolveError("stale_session", "草稿或修改记录与版本不符。")
                    raw = session.state.model_dump(mode="json", by_alias=True)
                    updated = EditingProjectV2.model_validate(
                        jsonpatch.apply_patch(raw, entry.operations)
                    )
                    if (
                        updated.model_copy(update={"timeline": session.state.timeline})
                        != session.state
                        or content_hash(updated) != entry.after
                    ):
                        raise ResolveError("invalid_revision", "工作区记录不一致。")
                    session = session.model_copy(
                        update={
                            "state": updated,
                            "state_version": entry.base_version + 1,
                            "updated_at": entry.created_at,
                            "render_job_id": None,
                        }
                    )
        except (OSError, ValidationError, jsonpatch.JsonPatchException) as exc:
            raise ResolveError("invalid_session", "请检查本地草稿与版本记录。") from exc
        if not primary_segments(session.state) or session.state_version < 1:
            raise ResolveError("invalid_session", "草稿需要有效版本和主视频轨。")
        if version is not None and session.state_version != version:
            raise ResolveError("stale_session", "版本已改变，请重新读取时间线。")
        return session

    @staticmethod
    def _name(version: int) -> str:
        return f"v{version:012d}.json"

    def compile(
        self, session: EditingSessionResponse
    ) -> tuple[CompiledTimelineV2, MaterializedSources]:
        required = {
            s.source_id
            for track in session.state.timeline.tracks
            if track.type != "text"
            for s in track.segments
        }
        sources: MaterializedSources = {}
        for ref in session.state.sources:
            key = ref.source_id
            if key not in required:
                continue
            if ref.origin == "licensed_library" and not (
                ref.metadata.get("license_name") and ref.metadata.get("source_url")
            ):
                raise ResolveError("missing_license", "素材缺少来源或授权。")
            path = local_media(self.root, ref.storage_key)
            stat = path.stat()
            if (
                key not in self._sources
                or self._sources[key].local_path != path
                or self._stats[key] != stat
            ):
                self._sources[key] = fingerprint_media(
                    path,
                    media_id=key,
                    storage_key=ref.storage_key,
                    retention_class=ref.retention_class,
                )
                self._stats[key] = path.stat()
            sources[key] = self._sources[key]
        timeline = TimelineCompilerV2(RenderProfile()).compile(
            session_id=session.editing_session_id,
            state_version=session.state_version,
            project=session.state,
            sources=sources,
        )
        return timeline, sources

    def commit(
        self, session: EditingSessionResponse, action: str, commands: list[DomainEditCommand]
    ) -> EditReceipt:
        if self.workspace is None:
            raise ResolveError("readonly", "未指定工作区。")
        try:
            commands = linked_source_audio_updates(session.state, commands)
            result = reduce_commands(session.state, commands)
            beds = linked_background_audio_commands(session.state, result.project)
            if beds:
                result = reduce_commands(session.state, [*commands, *beds])
            version = session.state_version + 1
            timeline, _ = self.compile(
                session.model_copy(update={"state": result.project, "state_version": version})
            )
        except TimelineValidationError as exc:
            raise ResolveError(
                "invalid_timeline", "检查素材范围、转场余量及字幕和音频结束时间。"
            ) from exc
        except (ValueError, OverflowError) as exc:
            raise ResolveError("invalid_edit", "检查剪辑区间、轨道重叠及素材。") from exc
        entry = Revision(
            session_id=session.editing_session_id,
            base_version=session.state_version,
            before=content_hash(session.state),
            after=content_hash(result.project),
            action=action,
            created_at=datetime.now(UTC),
            operations=result.operations,
        )
        if self.current(session.state_version) != session:
            raise ResolveError("stale_session", "草稿已变化。")
        try:
            publish(self.workspace / self._name(version), entry.model_dump_json(indent=2))
        except FileExistsError as exc:
            raise ResolveError("stale_session", "版本冲突，请重新读取时间线。") from exc
        return receipt(timeline)
