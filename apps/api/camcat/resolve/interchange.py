"""An editable, self-contained OTIOZ with separate preview and timed captions."""

from __future__ import annotations

import math
import shutil
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any
from zipfile import BadZipFile, ZipFile

from camcat.domain.project import StrictModel
from camcat.resolve.bundle import TimelineBundle, load_bundle
from camcat.resolve.context import ResolveError
from camcat.schemas import EditingSessionResponse


class PackageReceipt(StrictModel):
    archive: str
    preview: str
    subtitles: str | None
    frames: int
    video_clips: int
    audio_tracks: int
    base_version: int


def _timeline(otio: Any, bundle: TimelineBundle, root: Path) -> Any:
    canvas = bundle.canvas
    rate = canvas.fps_num / canvas.fps_den
    start = otio.opentime.RationalTime(0, rate)

    def clip(filename: str, frames: int) -> Any:
        # Conformed picture and audio files both start at zero, including silent lead-in.
        span = otio.opentime.TimeRange(start, otio.opentime.RationalTime(frames, rate))
        ref = otio.schema.ExternalReference(
            target_url=(root / filename).as_uri(), available_range=span
        )
        return otio.schema.Clip(name=filename, source_range=span, media_reference=ref)

    video = otio.schema.Track(name="V1", kind=otio.schema.TrackKind.Video)
    for shot in bundle.shots:
        video.append(clip(shot.file, shot.frames))
    tracks = [video]
    for stem in bundle.audio:
        audio = otio.schema.Track(name=stem.name, kind=otio.schema.TrackKind.Audio)
        audio.append(clip(stem.file, bundle.frames))
        tracks.append(audio)
    return otio.schema.Timeline(
        name=bundle.name,
        tracks=tracks,
        global_start_time=start,
        metadata={"videostudio": {"canvas": canvas.model_dump(mode="json")}},
    )


def _verify(otio: Any, bundle: TimelineBundle, archive: Path) -> None:
    loaded = otio.adapters.read_from_file(str(archive))
    rate = bundle.canvas.fps_num / bundle.canvas.fps_den
    tracks = [("Video", [(s.file, s.start, s.frames) for s in bundle.shots])]
    tracks.extend(("Audio", [(s.file, 0, bundle.frames)]) for s in bundle.audio)
    with ZipFile(archive) as files:
        for track, (kind, expected) in zip(loaded.tracks, tracks, strict=True):
            if track.kind != kind:
                raise ValueError("track kind mismatch")
            for item, (file, start, frames) in zip(track, expected, strict=True):
                bounds = item.range_in_parent()
                if (
                    item.media_reference.target_url != f"media/{file}"
                    or files.getinfo(f"media/{file}").file_size <= 0
                    or not math.isclose(bounds.duration.rate, rate)
                    or not math.isclose(bounds.start_time.value, start, abs_tol=1e-6)
                    or not math.isclose(bounds.duration.value, frames)
                ):
                    raise ValueError("media or frame mismatch")


def package_timeline(
    root: Path, session: EditingSessionResponse, output_dir: Path
) -> PackageReceipt:
    try:
        import opentimelineio as otio
    except ImportError as exc:
        raise ResolveError("otio_missing", "请安装 videostudio 的 resolve 可选依赖。") from exc

    dest = output_dir.absolute()
    if dest.exists() or dest.is_symlink():
        raise ResolveError("output_exists", "输出目录已存在，请选择新目录。")
    bundle = load_bundle(root, session)
    receipt = PackageReceipt(
        archive=f"{bundle.name}.otioz",
        preview="preview.mp4",
        subtitles="captions.srt" if bundle.cues else None,
        frames=bundle.frames,
        video_clips=len(bundle.shots),
        audio_tracks=len(bundle.audio),
        base_version=bundle.base_version,
    )
    try:
        dest.parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=dest.parent) as temp:
            package = Path(temp) / "package"
            package.mkdir()
            archive = package / receipt.archive
            otio.adapters.write_to_file(_timeline(otio, bundle, root.resolve()), str(archive))
            _verify(otio, bundle, archive)
            for filename in (receipt.preview, receipt.subtitles):
                if filename:
                    shutil.copyfile(root / filename, package / filename)
            package.rename(dest)
    except (
        OSError,
        ValueError,
        RuntimeError,
        KeyError,
        BadZipFile,
        otio.exceptions.OTIOError,
    ) as exc:
        raise ResolveError(
            "package_failed", "OTIOZ 打包或回读失败，请检查交付包和目标磁盘空间。"
        ) from exc
    return receipt
