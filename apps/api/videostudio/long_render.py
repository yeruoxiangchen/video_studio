"""Frame-exact FFmpeg cuts. Keep encoded parts and a single continuous audio mix for revisions."""

from __future__ import annotations

import subprocess
from collections.abc import Callable
from pathlib import Path

from camcat.rendering.captions import _font, _lines
from PIL import Image, ImageDraw, ImageFont

from videostudio.compose import mix_command
from videostudio.composition import Composition, Layer
from videostudio.narrated import IMAGE

Pair = tuple[Layer, Layer | None]


def groups(score: Composition) -> list[Pair]:
    """Only handle a full-frame cut with at most one static heading per shot."""
    result: list[Pair] = []
    cursor = 0
    for layer in score.layers:
        if (
            layer.to_rect
            or layer.angle
            or layer.to_angle is not None
            or layer.opacity != 1
            or layer.counter_from is not None
            or layer.blur
            or layer.invert
        ):
            raise ValueError("长片分段渲染不支持动画或滤镜图层。")
        if layer.kind == "text":
            if (
                not result
                or result[-1][1]
                or layer.start != result[-1][0].start
                or layer.end > cursor
            ):
                raise ValueError("标题须从所属镜头的第一帧开始且不能跨镜头。")
            result[-1] = (result[-1][0], layer)
        elif layer.source and layer.start == cursor and layer.rect == (0, 0, 1, 1):
            result.append((layer, None))
            cursor = layer.end
        else:
            raise ValueError("分段渲染需要连续的全画幅镜头。")
    if cursor != score.frames:
        raise ValueError("最后一个镜头未覆盖片尾。")
    return result


def heading(score: Composition, label: Layer, assets: dict[str, Path], output: Path) -> None:
    canvas = Image.new("RGBA", (score.width, score.height))
    draw = ImageDraw.Draw(canvas)
    x, y, w, h = label.rect
    left = round(x * score.width)
    center = round((y + h / 2) * score.height)
    size = min(label.size, score.height // 5)
    while True:
        font = (
            ImageFont.truetype(str(assets[label.font]), size)
            if label.font
            else _font("Noto Sans CJK SC:style=Bold", size)
        )
        pad = max(3, round(0.48 * size))
        lines = _lines(label.text, font, max(1, int(w * score.width) - pad * 2))
        body = "\n".join(lines)
        spacing = max(1, size // 7)
        a, b, c, d = draw.multiline_textbbox((0, 0), body, font=font, spacing=spacing)
        if c - a + 2 * pad <= w * score.width and d - b + pad <= h * score.height:
            break
        if size <= 6:
            raise ValueError("标题区域过小，请缩短文字或调整字号。")
        size = max(6, int(size * 0.91))
    top = center - (d - b + pad) // 2
    bottom = top + d - b + pad
    draw.rounded_rectangle(
        (left, top, left + c - a + 2 * pad, bottom), radius=pad // 3, fill=(9, 18, 29, 202)
    )
    draw.rectangle(
        (left, top + pad // 3, left + max(2, pad // 5), bottom - pad // 3), fill="#FFCE78"
    )
    draw.multiline_text(
        (left + pad - a, top + pad // 2 - b), body, font=font, fill=label.color, spacing=spacing
    )
    canvas.save(output)


def part(score: Composition, pair: Pair, assets: dict[str, Path], output: Path) -> None:
    layer, title = pair
    assert layer.source
    path = assets[layer.source]
    fps, w, h = score.fps, score.width, score.height
    frames = layer.end - layer.start
    args = ["ffmpeg", "-nostdin", "-v", "error", "-filter_complex_threads", "2", "-threads", "3"]
    if path.suffix.lower() in IMAGE:
        args += ["-loop", "1", "-framerate", str(fps)]
    else:
        args += ["-ss", str(layer.offset)]
    args += ["-i", str(path)]
    # Normalize time bases *before* stretching the source, including variable frame rate input.
    base = (
        f"[0:v:0]settb=AVTB,setpts=(PTS-STARTPTS)/{layer.playback_rate},fps={fps},"
        f"tpad=stop_mode=clone:stop_duration=0.25,trim=end_frame={frames},"
    )
    cover = f"scale={w}:{h}:force_original_aspect_ratio=increase,crop={w}:{h},setsar=1"
    contain = f"scale={w}:{h}:force_original_aspect_ratio=decrease,setsar=1"
    if layer.fit == "ambient":
        base += (
            f"split[bg][fg];[bg]{cover},boxblur=14:2[blur];[fg]{contain}[main];"
            "[blur][main]overlay=(W-w)/2:(H-h)/2"
        )
    elif layer.fit == "contain":
        base += f"{contain},pad={w}:{h}:(ow-iw)/2:(oh-ih)/2"
    else:
        base += cover
    if title:
        png = output.with_suffix(".png")
        heading(score, title, assets, png)
        args += ["-i", str(png)]
        base += (
            f"[cut];[cut][1:v]overlay=eof_action=repeat:enable='lt(n,{title.end - title.start})'"
        )
    subprocess.run(
        [
            *args,
            "-filter_complex",
            base + ",format=yuv420p[out]",
            "-map",
            "[out]",
            "-frames:v",
            str(frames),
            "-an",
            "-c:v",
            "libx264",
            "-crf",
            "18",
            "-preset",
            "veryfast",
            "-bf",
            "0",
            "-g",
            str(fps),
            "-sc_threshold",
            "0",
            "-threads",
            "4",
            "-video_track_timescale",
            "12000",
            "-movie_timescale",
            "12000",
            str(output),
        ],
        check=True,
        timeout=360,
    )


def join(score: Composition, parts: list[Path], audio: Path, output: Path) -> None:
    # Names come from our numeric render workspace, never the uploaded filenames.
    listing = audio.parent / "shots.txt"
    listing.write_text(
        "".join(
            f"file '{p.name}'\nduration {(clip.end - clip.start) / score.fps:.9f}\n"
            for p, (clip, _) in zip(parts, groups(score), strict=True)
        )
    )
    subprocess.run(
        [
            "ffmpeg",
            "-v",
            "error",
            "-nostdin",
            "-f",
            "concat",
            "-safe",
            "1",
            "-auto_convert",
            "0",
            "-i",
            str(listing),
            "-i",
            str(audio),
            "-map",
            "0:v",
            "-map",
            "1:a",
            "-c",
            "copy",
            "-movflags",
            "+faststart",
            "-video_track_timescale",
            "12000",
            "-movie_timescale",
            "12000",
            str(output),
        ],
        check=True,
        timeout=480,
    )


def render(
    score: Composition,
    assets: dict[str, Path],
    work: Path,
    master: Path,
    heartbeat: Callable[[], None],
) -> list[Path]:
    audio = work / "mix.m4a"
    subprocess.run(mix_command(score, assets, audio), check=True, timeout=600)
    paths = []
    for i, pair in enumerate(groups(score)):
        heartbeat()
        output = work / f"shot-{i}.mp4"
        part(score, pair, assets, output)
        paths.append(output)
    join(score, paths, audio, master)
    return paths
