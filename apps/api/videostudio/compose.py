"""Trusted Remotion composition and FFmpeg mix for a local code agent."""

from __future__ import annotations

import json
import shutil
from collections.abc import Callable
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

from camcat.domain.project import StrictModel
from camcat.rendering.fingerprint import probe_json

from videostudio.code_project import remotion_runtime
from videostudio.composition import Composition


class Delivery(StrictModel):
    movie: Path
    project: Path
    edl: Path
    frames: int


def mix_command(score: Composition, assets: dict[str, Path], output: Path) -> list[str]:
    args = ["ffmpeg", "-nostdin", "-v", "error", "-filter_complex_threads", "2"]
    graph = []
    for i, item in enumerate(score.audio):
        length = (item.end - item.start) / score.fps
        args.extend(
            [
                "-ss",
                str(item.offset),
                "-t",
                str(length * item.speed),
                "-i",
                str(assets[item.source]),
            ]
        )
        filters = [
            "aresample=48000",
            "aformat=sample_fmts=fltp:channel_layouts=stereo",
            "asetpts=PTS-STARTPTS",
        ]
        if item.speed != 1:
            filters.append(f"atempo={item.speed}")
        filters.extend([f"atrim=duration={length}", f"volume={item.gain_db}dB"])
        if item.fade_in:
            filters.append(f"afade=t=in:d={item.fade_in}")
        if item.fade_out:
            filters.append(f"afade=t=out:st={length - item.fade_out}:d={item.fade_out}")
        filters.append(f"adelay={round(item.start * 48000 / score.fps)}S:all=1")
        graph.append(f"[{i}:a:0]" + ",".join(filters) + f"[a{i}]")
    sources = "".join(f"[a{i}]" for i in range(len(score.audio)))
    duration = score.frames / score.fps
    # Dynamic loudnorm can emit a partial block rounded up to a tenth of a second.
    samples = round(score.frames * 48000 / score.fps)
    graph.append(
        sources + f"amix=inputs={len(score.audio)}:normalize=0:duration=longest,"
        f"apad,atrim=duration={duration},loudnorm=I=-17:TP=-2.5:LRA=9,"
        f"aresample=48000,asetpts=N/SR/TB,apad=whole_len={samples},atrim=end_sample={samples}[mix]"
    )
    return [
        *args,
        "-filter_complex",
        ";".join(graph),
        "-map",
        "[mix]",
        "-c:a",
        "aac",
        "-b:a",
        "192k",
        "-ac",
        "2",
        str(output),
    ]


def proxy_recipe(score: Composition) -> dict[str, Any]:
    """Keep the layout, animation and source time while drawing a smaller comparison copy."""
    data = score.model_dump(mode="json")
    scale = min(1.0, 576 / max(score.width, score.height))
    fps = min(10, score.fps)

    def tick(frame: int) -> int:
        return round(frame * fps / score.fps)

    n = tick(score.frames)
    data.update(
        width=max(2, 2 * round(score.width * scale / 2)),
        height=max(2, 2 * round(score.height * scale / 2)),
        fps=fps,
        frames=n,
        audio=[],
    )
    for item in data["layers"]:
        start = min(n - 1, tick(item["start"]))
        item.update(
            start=start,
            end=max(start + 1, tick(item["end"])),
            count_frames=tick(item["count_frames"]),
            size=max(1, round(item["size"] * scale)),
            blur=round(item["blur"] * scale),
        )
    return data


def render_proxy(
    score: Composition, media_root: Path, output: Path, mix: Path, heartbeat: Callable[[], None]
) -> None:
    recipe = proxy_recipe(score)
    assets = score.assets(media_root)
    output = output.resolve()
    if output.exists():
        raise FileExistsError(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent, prefix=".review-") as temp:
        work = Path(temp)
        clip = work / "proxy.mp4"
        _render(work, assets, json.dumps(recipe), clip, heartbeat, mix=mix.resolve())
        _validate(
            clip, recipe["frames"], recipe["width"], recipe["height"], score.frames / score.fps
        )
        clip.rename(output)


def _render(
    work: Path,
    assets: dict[str, Path],
    recipe: str,
    master: Path,
    heartbeat: Callable[[], None],
    *,
    score: Composition | None = None,
    project: Path | None = None,
    mix: Path | None = None,
) -> None:
    build, cli, browser, run = remotion_runtime(work, heartbeat, 2400)
    script = Path(__file__).with_name("composition.jsx")
    for name, source in assets.items():
        if source.suffix.lower() in {".wav", ".mp3", ".m4a", ".flac", ".glb"}:
            continue
        dest = build / "public" / name
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source, dest)
    for folder in [project, build] if project is not None else [build]:
        (folder / "timeline.json").write_text(recipe, encoding="utf-8")
        shutil.copyfile(script, folder / "composition.jsx")
    audio = mix or work / "mix.m4a"
    picture = work / "picture.mp4"
    if mix is None:
        if score is None:
            raise ValueError("合成需要时间线或混音。")
        run(mix_command(score, assets, audio))
    run(
        [
            *cli,
            "render",
            "composition.jsx",
            "VideoStudio",
            str(picture),
            f"--browser-executable={browser}",
            "--concurrency=4",
            # Cold browser startup can exceed 30 s on a busy worker. The job deadline still applies.
            "--timeout=90000",
            "--codec=h264",
            "--crf=16" if mix is None else "--crf=20",
            "--muted",
            "--jpeg-quality=96",
        ]
    )
    run(
        [
            "ffmpeg",
            "-v",
            "error",
            "-nostdin",
            "-i",
            str(picture),
            "-i",
            str(audio),
            "-map",
            "0:v:0",
            "-map",
            "1:a:0",
            "-c",
            "copy",
            "-movflags",
            "+faststart",
            str(master),
        ]
    )


def _validate(master: Path, frames: int, width: int, height: int, duration: float) -> None:
    video, sound = probe_json(master, count_frames=True)["streams"]
    if (
        video["codec_name"] != "h264"
        or int(video["nb_read_frames"]) != frames
        or video["width"] != width
        or video["height"] != height
        or sound["codec_name"] != "aac"
        or sound["channels"] != 2
        or abs(float(sound["duration"]) - duration) > 0.05
    ):
        raise ValueError("成片的画面或音轨与时间线不一致。")


def compose(
    timeline: Path, media_root: Path, output: Path, *, heartbeat: Callable[[], None] = lambda: None
) -> Delivery:
    """Publish only after a complete, decodable master exists. Never run project-supplied JS."""
    if output.exists():
        raise FileExistsError(output)
    score = Composition.model_validate_json(timeline.read_bytes())
    assets = score.assets(media_root)
    output = output.resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent, prefix=".compose-") as directory:
        work = Path(directory)
        package = work / "delivery"
        project = package / "project"
        project.mkdir(parents=True)
        master = package / "final.mp4"
        if score.renderer == "shots":
            from videostudio.long_render import render

            render(score, assets, work, master, heartbeat)
            (project / "timeline.json").write_text(score.model_dump_json(indent=2))
        else:
            _render(
                work,
                assets,
                score.model_dump_json(indent=2),
                master,
                heartbeat,
                score=score,
                project=project,
            )
        _validate(master, score.frames, score.width, score.height, score.frames / score.fps)
        edl = score.edl()
        (package / "edl.json").write_text(
            json.dumps(edl, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        package.rename(output)
    return Delivery(
        movie=output / "final.mp4",
        project=output / "project",
        edl=output / "edl.json",
        frames=score.frames,
    )
