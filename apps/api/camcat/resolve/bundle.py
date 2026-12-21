"""Portable, session-bound timeline files. Only rendered derivatives leave the work area."""

from __future__ import annotations

from collections import defaultdict
from fractions import Fraction
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Literal
from uuid import UUID

from pydantic import Field, ValidationError, model_validator

from camcat.domain.localization import LocalizationCue, render_srt
from camcat.domain.project import AudioTrack, Canvas, StrictModel, VideoTrack
from camcat.rendering.build import RenderBuildService
from camcat.rendering.doctor import inspect_capabilities
from camcat.rendering.ffmpeg_renderer import FFmpegRenderer
from camcat.rendering.fingerprint import fingerprint_media, probe_json, sha256_file
from camcat.rendering.materialization import MaterializedSources
from camcat.rendering.verification import verify_output
from camcat.resolve.context import ResolveError
from camcat.resolve.stage import local_media
from camcat.schemas import EditingSessionResponse
from camcat.timeline.compiler import TimelineCompilerV2
from camcat.timeline.frames import frame_to_us, round_ratio
from camcat.timeline.schemas import CompiledTextTrack, CompiledTimelineV2, RenderProfile
from camcat.timeline.validator import content_hash


class Cue(StrictModel):
    start: int = Field(ge=0)
    end: int = Field(gt=0)
    text: str = Field(min_length=1)


class Shot(StrictModel):
    file: str = Field(pattern=r"^shot-[0-9]+\.mov$")
    start: int = Field(ge=0)
    frames: int = Field(gt=0)
    segment_id: str


class Stem(StrictModel):
    file: str = Field(pattern=r"^audio-[0-9]+\.wav$")
    role: Literal["original", "dialogue", "bgm", "ambient", "sfx"]
    name: str


class TimelineBundle(StrictModel):
    format: Literal["videostudio/v1", "camcat-resolve/v1"] = "videostudio/v1"
    session_id: UUID
    base_version: int = Field(ge=1)
    state_digest: str
    canvas: Canvas
    frames: int = Field(gt=0)
    shots: list[Shot] = Field(min_length=1)
    audio: list[Stem] = Field(min_length=1)
    cues: list[Cue]
    hashes: dict[str, str]

    @property
    def name(self) -> str:
        return f"videostudio-{self.session_id.hex[:12]}-v{self.base_version}"

    def require_session(self, session: EditingSessionResponse) -> None:
        if (
            self.session_id != session.editing_session_id
            or self.base_version != session.state_version
            or self.state_digest != _binding(session)
        ):
            raise ResolveError("stale_session", "交付包与当前会话版本或剪辑状态不符。")

    @model_validator(mode="after")
    def check_layout(self) -> TimelineBundle:
        position = 0
        for i, shot in enumerate(self.shots):
            if shot.file != f"shot-{i:04d}.mov":
                raise ValueError("invalid shot file order")
            if shot.start != position:
                raise ValueError("uncovered or overlapping frames")
            position += shot.frames
        if position != self.frames or self.audio[0].role != "original":
            raise ValueError("invalid assembly")
        if any(track.file != f"audio-{i:02d}.wav" for i, track in enumerate(self.audio)):
            raise ValueError("invalid audio file order")
        last = 0
        for cue in self.cues:
            if not last <= cue.start < cue.end <= self.frames:
                raise ValueError("invalid caption timing")
            last = cue.end
        expected = [s.file for s in self.shots] + [a.file for a in self.audio] + ["preview.mp4"]
        if self.cues:
            expected.append("captions.srt")
        if sorted(self.hashes) != sorted(expected):
            raise ValueError("unexpected bundle files")
        return self


def flatten_cues(tracks: list[CompiledTextTrack]) -> list[Cue]:
    """Sweep caption changes, keeping both languages visible where intervals overlap."""
    events: dict[int, list[tuple[int, str]]] = defaultdict(list)
    for i, track in enumerate(tracks):
        for segment in track.segments:
            events[segment.start_frame].append((i, segment.text.strip()))
            events[segment.start_frame + segment.duration_frames].append((i, ""))
    result: list[Cue] = []
    active: dict[int, str] = {}
    last = 0
    for frame in sorted(events):
        lines = dict.fromkeys(active[i] for i in sorted(active) if active[i])
        if lines and last < frame:
            result.append(Cue(start=last, end=frame, text="\n".join(lines)))
        for index, text in events[frame]:
            active[index] = text
        last = frame
    return result


def srt_text(cues: list[Cue], num: int, den: int) -> str:
    items = []
    for index, cue in enumerate(cues):
        start = frame_to_us(cue.start, num, den)
        items.append(
            LocalizationCue(
                cue_id=str(index),
                start_us=start,
                duration_us=frame_to_us(cue.end, num, den) - start,
                text=cue.text,
                source_text=cue.text,
            )
        )
    return render_srt(items)


def _binding(session: EditingSessionResponse) -> str:
    state = session.state
    # Signed preview URLs are refreshed on GET and must not invalidate a saved cut.
    return content_hash(
        {
            "project": state.project_id,
            "canvas": state.canvas,
            "timeline": state.timeline,
            "sources": {s.source_id: s.storage_key for s in state.sources},
        }
    )


def _materialize(session: EditingSessionResponse, root: Path) -> MaterializedSources:
    required = {
        clip.source_id
        for track in session.state.timeline.tracks
        if isinstance(track, (VideoTrack, AudioTrack))
        for clip in track.segments
    }
    result = {}
    for src in session.state.sources:
        if src.source_id not in required:
            continue
        if src.origin == "licensed_library" and not (
            src.metadata.get("license_name") and src.metadata.get("source_url")
        ):
            raise ResolveError("missing_license", "素材库片段缺少来源或授权。")
        result[src.source_id] = fingerprint_media(
            local_media(root, src.storage_key),
            media_id=src.source_id,
            storage_key=src.storage_key,
            retention_class=src.retention_class,
        )
    return result


def _index(
    folder: Path, session: EditingSessionResponse, timeline: CompiledTimelineV2
) -> TimelineBundle:
    canvas = timeline.canvas
    num, den = canvas.fps_num, canvas.fps_den
    cues = flatten_cues(timeline.text_tracks)
    if cues:
        (folder / "captions.srt").write_text(srt_text(cues, num, den), encoding="utf-8")
    shots = []
    for i, item in enumerate(timeline.video_tracks[0].segments):
        file = f"shot-{i:04d}.mov"
        streams = probe_json(folder / file, count_frames=True)["streams"]
        if (
            len(streams) != 1
            or streams[0].get("codec_name") != "prores"
            or int(streams[0]["nb_read_frames"]) != item.timeline_duration_frames
            or Fraction(streams[0]["avg_frame_rate"]) != Fraction(num, den)
        ):
            raise ResolveError("cut_failed", f"第 {i + 1} 个镜头的编码、帧数或帧率不符。")
        shots.append(
            Shot(
                file=file,
                start=item.timeline_start_frame,
                frames=item.timeline_duration_frames,
                segment_id=item.segment_id,
            )
        )
    audio = [Stem(file="audio-00.wav", role="original", name="原声")]
    for track in timeline.audio_tracks:
        if track.segments:
            audio.append(Stem(file=f"audio-{len(audio):02d}.wav", role=track.role, name=track.name))
    for stem in audio:
        stream = probe_json(folder / stem.file)["streams"][0]
        if (
            stream.get("codec_type") != "audio"
            or int(stream["sample_rate"]) != 48000
            or int(stream["duration_ts"]) != round_ratio(timeline.frame_count * den * 48000, num)
        ):
            raise ResolveError("stem_failed", "分轨音频的采样数与时间线不一致。")
    return TimelineBundle(
        session_id=session.editing_session_id,
        base_version=session.state_version,
        state_digest=_binding(session),
        canvas=canvas,
        frames=timeline.frame_count,
        shots=shots,
        audio=audio,
        cues=cues,
        hashes={p.name: sha256_file(p) for p in folder.iterdir()},
    )


def export_bundle(
    session: EditingSessionResponse, *, media_root: Path, output_dir: Path
) -> TimelineBundle:
    dest = output_dir.absolute()
    if dest.exists() or dest.is_symlink():
        raise ResolveError("output_exists", "交付目录已存在，请选择新目录。")
    try:
        dest.parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=dest.parent) as temp:
            work = Path(temp)
            files = work / "delivery"
            files.mkdir()
            sources = _materialize(session, media_root)
            profile = RenderProfile()
            timeline = TimelineCompilerV2(profile).compile(
                session_id=session.editing_session_id,
                state_version=session.state_version,
                project=session.state,
                sources=sources,
            )
            build = RenderBuildService().create(
                work / "build",
                timeline=timeline,
                profile=profile,
                capability=inspect_capabilities(
                    work, renderer_implementation_version=FFmpegRenderer.VERSION
                ),
            )
            preview = work / "preview.mp4"
            FFmpegRenderer().render(build, sources, preview, edit_dir=files)
            verify_output(build, preview)
            preview.rename(files / "preview.mp4")
            bundle = _index(files, session, timeline)
            (files / "timeline.json").write_text(bundle.model_dump_json(indent=2), encoding="utf-8")
            files.rename(dest)
            return bundle
    except (OSError, ValueError, RuntimeError, KeyError, ZeroDivisionError) as exc:
        raise ResolveError(
            "export_failed", f"导出失败（{type(exc).__name__}），请检查轨道、素材范围和 FFmpeg。"
        ) from exc


def load_bundle(root: Path, session: EditingSessionResponse) -> TimelineBundle:
    try:
        bundle = TimelineBundle.model_validate_json((root / "timeline.json").read_bytes())
        bundle.require_session(session)
        for file, digest in bundle.hashes.items():
            path = root / file
            if path.is_symlink() or not path.is_file() or sha256_file(path) != digest:
                raise ResolveError("bundle_changed", f"交付文件已被更改或缺失（{file}）。")
        return bundle
    except (OSError, ValidationError) as exc:
        raise ResolveError("invalid_bundle", "无法读取交付包的清单或文件。") from exc
