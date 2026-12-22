"""Trusted Remotion composition and FFmpeg mix for a local code agent."""

from __future__ import annotations

import json
import shutil
from collections.abc import Callable
from pathlib import Path
from tempfile import TemporaryDirectory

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
        build, cli, browser, run = remotion_runtime(work, heartbeat, 2400)
        script = Path(__file__).with_name("composition.jsx")
        for name, source in assets.items():
            if source.suffix.lower() in {".wav", ".mp3", ".m4a", ".flac", ".glb"}:
                continue
            dest = build / "public" / name
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(source, dest)
        recipe = score.model_dump_json(indent=2)
        for folder in [project, build]:
            (folder / "timeline.json").write_text(recipe, encoding="utf-8")
            shutil.copyfile(script, folder / "composition.jsx")
        audio = work / "mix.m4a"
        picture = work / "picture.mp4"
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
                "--codec=h264",
                "--crf=16",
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
        video, sound = probe_json(master, count_frames=True)["streams"]
        if (
            video["codec_name"] != "h264"
            or int(video["nb_read_frames"]) != score.frames
            or video["width"] != score.width
            or video["height"] != score.height
            or sound["codec_name"] != "aac"
            or sound["channels"] != 2
            or abs(float(sound["duration"]) - score.frames / score.fps) > 0.05
        ):
            raise ValueError("成片的画面或音轨与时间线不一致。")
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
