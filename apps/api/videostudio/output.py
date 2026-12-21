"""Render a single pinned local revision and publish a verified video with its optional SRT."""

from __future__ import annotations

from pathlib import Path
from tempfile import TemporaryDirectory

from camcat.rendering.build import RenderBuildService
from camcat.rendering.doctor import inspect_capabilities
from camcat.rendering.ffmpeg_renderer import FFmpegRenderer
from camcat.rendering.fingerprint import sha256_file
from camcat.rendering.verification import verify_output
from camcat.resolve.bundle import flatten_cues, srt_text
from camcat.resolve.context import ResolveError
from camcat.timeline.schemas import RenderProfile

from videostudio.draft import Draft, EditReceipt, receipt


class VideoReceipt(EditReceipt):
    video: str
    subtitles: str | None
    sha256: str


def render(draft: Draft, base_version: int, output_dir: Path) -> VideoReceipt:
    session = draft.current(base_version)
    dest = output_dir.absolute() / f"v{base_version}"
    if dest.is_symlink() or dest.exists():
        raise ResolveError("output_exists", "该版本已有输出，请检查成片。")
    dest.parent.mkdir(parents=True, exist_ok=True)
    try:
        with TemporaryDirectory(dir=dest.parent) as scratch:
            work = Path(scratch)
            files = work / "result"
            files.mkdir(mode=0o700)
            timeline, sources = draft.compile(session)
            build = RenderBuildService().create(
                work / "build",
                timeline=timeline,
                profile=RenderProfile(),
                capability=inspect_capabilities(
                    work, renderer_implementation_version=FFmpegRenderer.VERSION
                ),
            )
            video = work / "videostudio.mp4"
            FFmpegRenderer().render(build, sources, video)
            verify_output(build, video)
            video = video.rename(files / video.name)
            cues = flatten_cues(timeline.text_tracks)
            if cues:
                (files / "captions.srt").write_text(
                    srt_text(cues, timeline.canvas.fps_num, timeline.canvas.fps_den),
                    encoding="utf-8",
                )
            report = VideoReceipt(
                **receipt(timeline).model_dump(),
                video=f"{dest.name}/{video.name}",
                subtitles=f"{dest.name}/captions.srt" if cues else None,
                sha256=sha256_file(video),
            )
            (files / "receipt.json").write_text(report.model_dump_json(indent=2), encoding="utf-8")
            if draft.current(base_version) != session:
                raise ResolveError("stale_session", "渲染过程中草稿已更新。")
            files.rename(dest)
            return report
    except (ValueError, RuntimeError, OSError) as exc:
        raise ResolveError("render_failed", "请检查时间线、输入素材、输出目录和 FFmpeg。") from exc
