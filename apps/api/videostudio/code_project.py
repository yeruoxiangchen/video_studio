"""Publish the reviewed program and optionally a real Remotion OpenTimeline project."""

from __future__ import annotations

import os
import shutil
import signal
import subprocess
import time
import zipfile
from collections.abc import Callable
from contextlib import suppress
from dataclasses import replace
from fractions import Fraction
from pathlib import Path

from camcat.domain.shotcut import CodeRevision
from camcat.rendering.fingerprint import probe_json

from videostudio.shotcut import Export

PROJECT_FILES = ("package.json", "package-lock.json", "tsconfig.json", "remotion.config.ts")


def _tool(name: str) -> Path:
    value = os.environ.get("VIDEOSTUDIO_REMOTION_" + name, "")
    if not value or not Path(value).is_absolute() or not Path(value).exists():
        raise ValueError(f"请配置 VIDEOSTUDIO_REMOTION_{name} 后再导出 Remotion 工程。")
    return Path(value).resolve()


def _timeline(cut: Export, path: Path, fps: float, audio: bool) -> None:
    import opentimelineio as otio

    def span(start: int, end: int) -> otio.opentime.TimeRange:
        return otio.opentime.TimeRange(
            otio.opentime.RationalTime(start, fps), otio.opentime.RationalTime(end - start, fps)
        )

    timeline = otio.schema.Timeline(name="VideoStudio")
    boundaries = sorted(
        {0, cut.frames, *(round(float(c["timeline_start_s"]) * fps) for c in cut.timeline["clips"])}
    )
    if boundaries[0] != 0 or boundaries[-1] != cut.frames:
        raise ValueError("成片中的镜头边界无效。")
    for name, kind, points in [
        ("master.mp4", otio.schema.TrackKind.Video, boundaries),
        ("mix.wav", otio.schema.TrackKind.Audio, [0, cut.frames] if audio else []),
    ]:
        if not points:
            continue
        track = otio.schema.Track(name=kind, kind=kind)
        for start, end in zip(points, points[1:], strict=False):
            ref = otio.schema.ExternalReference(
                target_url=name, available_range=span(0, cut.frames)
            )
            track.append(
                otio.schema.Clip(name=name, media_reference=ref, source_range=span(start, end))
            )
        timeline.tracks.append(track)
    otio.adapters.write_to_file(timeline, str(path))


def remotion_runtime(
    work: Path, heartbeat: Callable[[], None], timeout: float
) -> tuple[Path, list[str], Path, Callable[[list[str]], None]]:
    """Create a private build workspace for a trusted, bundled composition."""
    template = _tool("TEMPLATE")
    node = _tool("NODE")
    browser = _tool("BROWSER")
    project = work / "remotion"
    project.mkdir()
    (project / "public").mkdir()
    shutil.copytree(template / "src", project / "src")
    for name in PROJECT_FILES:
        shutil.copyfile(template / name, project / name)
    # Remotion writes to node_modules/.cache. Keep this job's cache off the read-only
    # tool mount and separate from parallel exports. Only dependency entries are shared.
    modules = project / "node_modules"
    modules.mkdir()
    for dependency in (template / "node_modules").iterdir():
        if not dependency.name.startswith("."):
            (modules / dependency.name).symlink_to(
                dependency, target_is_directory=dependency.is_dir()
            )
    cli = [str(node), str(project / "node_modules" / "@remotion" / "cli" / "remotion-cli.js")]
    env = {
        "PATH": f"{node.parent}:{os.environ['PATH']}",
        "HOME": str(work),
        "TMPDIR": str(work),
        "CI": "1",
        "LANG": "C.UTF-8",
        "REMOTION_DISABLE_TELEMETRY": "1",
    }
    libs = browser.parent.parent / "chromelibs"
    if libs.is_dir():
        env["LD_LIBRARY_PATH"] = str(libs)
    deadline = time.monotonic() + timeout

    def run(cmd: list[str]) -> None:
        heartbeat()
        with (
            (work / "export.log").open("wb") as log,
            subprocess.Popen(
                cmd,
                env=env,
                cwd=project,
                start_new_session=True,
                stdin=subprocess.DEVNULL,
                stdout=log,
                stderr=subprocess.STDOUT,
            ) as proc,
        ):
            try:
                while proc.poll() is None:
                    remaining = deadline - time.monotonic()
                    if remaining <= 0:
                        raise TimeoutError("Remotion 导出超时。")
                    try:
                        proc.wait(timeout=min(15, remaining))
                    except subprocess.TimeoutExpired:
                        heartbeat()
            finally:
                if proc.poll() != 0:
                    with suppress(ProcessLookupError):
                        os.killpg(proc.pid, signal.SIGKILL)
                    proc.wait()
            if proc.returncode:
                with (work / "export.log").open("rb") as output:
                    output.seek(max(0, log.tell() - 1200))
                    detail = output.read().decode(errors="replace").replace(str(work), ".")
                raise ValueError(f"Remotion 导出失败（{proc.returncode}）。{detail[-540:]}")

    return project, cli, browser, run


def _remotion(cut: Export, work: Path, heartbeat: Callable[[], None], timeout: float) -> Path:
    """Import a verified master, keeping shot boundaries and mix. Run only trusted CLI code."""
    project, cli, browser, run = remotion_runtime(work, heartbeat, timeout)
    streams = probe_json(cut.movie)["streams"]
    video = next(s for s in streams if s["codec_type"] == "video")
    fps = Fraction(video["avg_frame_rate"])
    audio = any(s["codec_type"] == "audio" for s in streams)
    inputs = work / "inputs"
    inputs.mkdir()
    os.link(cut.movie, inputs / "master.mp4")
    if audio:
        run(
            [
                "ffmpeg",
                "-nostdin",
                "-v",
                "error",
                "-i",
                str(cut.movie),
                "-map",
                "0:a:0",
                "-c:a",
                "pcm_s16le",
                str(inputs / "mix.wav"),
            ]
        )
    otio = inputs / "timeline.otio"
    _timeline(cut, otio, float(fps), audio)
    run(
        [
            *cli,
            "open-timeline",
            "import",
            str(otio),
            "--composition=VideoStudio",
            f"--media-dir={inputs}",
            f"--width={video['width']}",
            f"--height={video['height']}",
            f"--fps={float(fps)}",
        ]
    )
    output = work / "native.mp4"
    run(
        [
            *cli,
            "render",
            "VideoStudio",
            str(output),
            f"--browser-executable={browser}",
            "--concurrency=2",
            "--codec=h264",
        ]
    )
    final = probe_json(output, count_frames=True)["streams"]
    rendered = next(s for s in final if s["codec_type"] == "video")
    if (
        int(rendered["nb_read_frames"]) != cut.frames
        or any(rendered[k] != video[k] for k in ("width", "height"))
        or abs(float(Fraction(rendered["avg_frame_rate"]) - fps)) > 0.001
        or (audio and not any(s["codec_type"] == "audio" for s in final))
    ):
        raise ValueError("Remotion 输出的时长、尺寸、帧率或音轨与原工程不符。")
    run(
        [
            "ffmpeg",
            "-nostdin",
            "-v",
            "error",
            "-xerror",
            "-i",
            str(output),
            "-map",
            "0:v:0",
            "-map",
            "0:a?",
            "-f",
            "null",
            "-",
        ]
    )
    return output


def finish(
    cut: Export, revision: CodeRevision, work: Path, heartbeat: Callable[[], None], timeout: float
) -> Export:
    """Never re-execute a stored program. Export only an explicit list of project files."""
    work = work.resolve()
    native = revision.backend == "remotion"
    movie = _remotion(cut, work, heartbeat, timeout) if native else cut.movie
    notes = (
        "用 Shotcut 打开 edit.mlt。请保留相对路径和 media 目录。\n"
        "program.txt 是本次通过审片的 Python 源码，需要 VideoStudio 提供镜头和剪辑接口。\n"
        "revision.json 记录了审片反馈和效果参数。\n"
        "如有 frame-effects.json，逐帧效果已合成到 media/fx-*.mp4。"
        "调整这些效果时请在原素材项目中修改参数后重新导出。\n"
    )
    with zipfile.ZipFile(cut.archive, "a") as archive:
        archive.writestr("program.txt", revision.source + "\n")
        archive.writestr("revision.json", revision.model_dump_json(indent=2))
        if native:
            notes += (
                "在 remotion 目录执行 npm ci 和 npm run dev，打开 VideoStudio 合成。\n"
                "该合成按镜头拆分成片，保留独立混音轨。"
                "标题、转场与调色已合成，调整它们请回到 Shotcut 工程。\n"
            )
            project = work / "remotion"
            for name in PROJECT_FILES:
                archive.write(project / name, "remotion/" + name)
            for folder in ("src", "public"):
                for path in sorted((project / folder).rglob("*")):
                    if path.is_file() and path.resolve().is_relative_to(project):
                        archive.write(path, path.relative_to(work))
        archive.writestr("README.txt", notes)
    return replace(cut, movie=movie)
