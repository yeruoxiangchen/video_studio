"""Render bounded picture-only repairs on immutable generated media."""

import math
import random
from pathlib import Path
from tempfile import TemporaryDirectory

from PIL import Image, ImageDraw, ImageFilter

from camcat.agent.shot_repair import ShotEffect
from camcat.media.ffmpeg import _run, probe


def _lightning_layer(path: Path, width: int, height: int, effect: ShotEffect) -> None:
    # Midpoint displacement gives the bolt and its branches a repeatable silhouette.
    rng = random.Random(effect.start_us)
    cx, cy = width * effect.x_percent / 100, height * effect.y_percent / 100
    length = height * effect.size_percent / 100
    mask = Image.new("L", (width, height))
    draw = ImageDraw.Draw(mask)

    def discharge(x: float, y: float, dx: float, dy: float, thickness: int, depth: int) -> None:
        points = [(x, y), (x + dx, y + dy)]
        for _ in range(4):
            split: list[tuple[float, float]] = []
            for a, b in zip(points, points[1:], strict=False):
                jitter = math.dist(a, b) * rng.uniform(-0.26, 0.26)
                split.extend((a, ((a[0] + b[0]) / 2 + jitter, (a[1] + b[1]) / 2)))
            points = split + [points[-1]]
        draw.line(points, fill=255 if depth else 185, width=max(1, thickness))
        if depth:
            for k in (4, 8, 11):
                px, py = points[k]
                discharge(
                    px,
                    py,
                    dy * rng.uniform(-0.48, 0.48),
                    dy * rng.uniform(0.2, 0.52),
                    max(1, thickness // 2),
                    depth - 1,
                )

    discharge(
        cx - length * 0.06, cy - length / 2, length * 0.12, length, max(2, round(height / 140)), 2
    )
    glow = Image.new("RGBA", (width, height), (133, 174, 255))
    glow.putalpha(mask.filter(ImageFilter.GaussianBlur(max(1, height / 100))))
    core = Image.new("RGBA", (width, height), (244, 247, 255))
    core.putalpha(mask)
    Image.alpha_composite(glow, core).save(path)


def apply_shot_effect(source: Path, output: Path, effect: ShotEffect) -> None:
    info = probe(source)
    if effect.end_us > math.ceil(info.video_duration * 1e6) + 1000:
        raise ValueError("effect exceeds decoded video duration")
    start, end = effect.start_us / 1e6, effect.end_us / 1e6
    window = f"enable='gte(t,{start:.6f})*lt(t,{end:.6f})'"
    looks = {
        "brighten": "eq=gamma=1.35:brightness=0.055",
        "darken": "eq=gamma=0.8:brightness=-0.04",
        "monochrome": "hue=s=0",
        "increase_saturation": "eq=saturation=1.5",
        "reduce_saturation": "eq=saturation=0.5",
    }
    with TemporaryDirectory(dir=output.parent) as directory:
        inputs = ["-i", str(source)]
        if effect.tool in {"lightning", "flash"}:
            span = min(0.8, end - start)
            onset = start + (end - start - span) / 2
            trigger = (
                f"enable='between(t,{onset:.6f},{onset + span * 0.32:.6f})"
                f"+gte(t,{onset + span * 0.52:.6f})*lt(t,{onset + span:.6f})'"
            )
            grade = "[0:v]eq=brightness=0.12:contrast=1.06:" + trigger
            if effect.tool == "lightning":
                overlay = Path(directory) / "bolt.png"
                _lightning_layer(overlay, info.width, info.height, effect)
                inputs += ["-i", str(overlay)]
                filters = grade + "[lit];[lit][1:v]overlay=eof_action=repeat:" + trigger
            else:
                filters = grade
        else:
            filters = "[0:v]" + looks[effect.tool] + ":" + window
        _run(
            [
                "ffmpeg",
                "-nostdin",
                "-v",
                "error",
                "-y",
                *inputs,
                "-filter_complex_threads",
                "1",
                "-filter_complex",
                filters + "[picture]",
                "-map",
                "[picture]",
                "-map",
                "0:a?",
                "-c:a",
                "copy",
                "-c:v",
                "libx264",
                "-threads",
                "2",
                "-crf",
                "15",
                "-pix_fmt",
                "yuv420p",
                "-fps_mode",
                "passthrough",
                "-movflags",
                "+faststart",
                str(output),
            ]
        )
