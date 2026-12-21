"""Materialize only the selected range, in the workstation's persistent media folder."""

from __future__ import annotations

import json
import os
import subprocess
from fractions import Fraction
from pathlib import Path
from tempfile import TemporaryDirectory

import httpx

from camcat.domain.project import MediaSourceRef
from camcat.resolve.context import ResolveError, ResolveTimeline
from camcat.resolve.overlay import OverlayPlan, OverlaySpec, media_digest, overlay_spec, source_for
from camcat.schemas import EditingSessionResponse
from camcat.services.remote_media import UnsafeRemoteMediaUrl, download_remote_media


def local_media(root: Path, storage_key: str) -> Path:
    root = root.resolve()
    path = (root / storage_key).resolve()
    if Path(storage_key).is_absolute() or not path.is_relative_to(root) or not path.is_file():
        raise ResolveError("invalid_media", "请检查素材目录中是否有对应 storage_key 的文件。")
    return path


def playback_url(source: MediaSourceRef) -> str:
    url = source.metadata.get("playback_url")
    if not isinstance(url, str) or not url:
        raise ResolveError("missing_url", "素材缺少播放地址，请刷新会话或使用本地素材目录。")
    return url


def _conform(spec: OverlaySpec, path: Path, output: Path) -> None:
    rate = f"{spec.fps_num}/{spec.fps_den}"
    filters = f"settb=AVTB,setpts=(PTS-STARTPTS)/{spec.speed},fps={rate}:round=near:eof_action=pass"
    # Use the same source window as the Agent. Never stretch a short result to hide gaps.
    subprocess.run(
        [
            "ffmpeg",
            "-nostdin",
            "-v",
            "error",
            "-protocol_whitelist",
            "file",
            "-ss",
            f"{spec.source_start_us / 1e6:.6f}",
            "-t",
            f"{spec.source_duration_us / 1e6:.6f}",
            "-i",
            str(path),
            "-map",
            "0:v:0",
            "-map_metadata",
            "-1",
            "-map_chapters",
            "-1",
            "-an",
            "-vf",
            filters,
            "-frames:v",
            str(spec.frame_count),
            "-c:v",
            "prores_ks",
            "-profile:v",
            "1",
            "-pix_fmt",
            "yuv422p10le",
            "-threads:v",
            "2",
            str(output),
        ],
        capture_output=True,
        check=True,
        timeout=180,
    )
    report = subprocess.run(
        [
            "ffprobe",
            "-v",
            "error",
            "-count_frames",
            "-show_entries",
            "stream=codec_type,avg_frame_rate,nb_read_frames",
            "-of",
            "json",
            str(output),
        ],
        capture_output=True,
        check=True,
        timeout=60,
    )
    streams = json.loads(report.stdout).get("streams", [])
    if (
        len(streams) != 1
        or streams[0].get("codec_type") != "video"
        or streams[0].get("nb_read_frames") != str(spec.frame_count)
        or Fraction(streams[0]["avg_frame_rate"]) != Fraction(spec.fps_num, spec.fps_den)
    ):
        raise ResolveError("conform_failed", "视频帧数或帧率不符，请检查源素材是否足够长。")


def stage_overlay(
    session: EditingSessionResponse,
    timeline: ResolveTimeline,
    *,
    output_dir: Path,
    media_root: Path | None,
) -> OverlayPlan:
    spec = overlay_spec(session, timeline)
    source = source_for(session, spec.source_id)
    output_dir = output_dir.resolve()
    final = output_dir / f"{spec.copy_name}.mov"
    try:
        output_dir.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=output_dir) as tmp:
            if media_root is None:
                path = Path(tmp) / "original"
                download_remote_media(playback_url(source), path, maximum_bytes=1024**3)
            else:
                path = local_media(media_root, source.storage_key)
            exported = Path(tmp) / "shot.mov"
            _conform(spec, path, exported)
            digest = media_digest(exported)
            # Publish a complete file without replacing media an existing timeline references.
            try:
                os.link(exported, final)
            except FileExistsError as exc:
                if final.is_symlink() or not final.is_file() or media_digest(final) != digest:
                    raise ResolveError(
                        "media_conflict", "目标文件已存在且内容不同，请另选输出目录。"
                    ) from exc
            return OverlayPlan(spec=spec, media_path=final, media_sha256=digest)
    except (UnsafeRemoteMediaUrl, httpx.HTTPError) as exc:
        raise ResolveError("download_failed", "下载失败，请刷新会话或使用本地素材目录。") from exc
    except subprocess.SubprocessError as exc:
        raise ResolveError("conform_failed", "视频转换失败，请检查 FFmpeg 和素材范围。") from exc
    except OSError as exc:
        raise ResolveError("stage_io", "请检查 FFmpeg、ffprobe 和素材目录读写权限。") from exc
