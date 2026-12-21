"""A fixed-camera illustration of a planet travelling around a star."""

from __future__ import annotations

import math
import random
import subprocess
from pathlib import Path
from typing import Literal

from PIL import Image, ImageDraw
from pydantic import Field

from camcat.domain.project import StrictModel
from camcat.media.ffmpeg import MediaCommandError


class OrbitMotion(StrictModel):
    star: Literal["sun"]
    planet: Literal["mars"]
    direction: Literal["clockwise", "counterclockwise"]
    sweep_degrees: int = Field(ge=75, le=160)


def render_orbital_illustration(
    path: Path,
    motion: OrbitMotion,
    *,
    width: int,
    height: int,
    fps: int,
    frames: int,
    seed: int,
) -> None:
    """Animate a visible orbital arc; orbital distance and elapsed time are schematic."""
    cx, cy = width // 2, height // 2
    unit = min(width, height)
    rx = min(width * 0.33, unit * 0.55)
    ry = min(height * 0.32, rx * 0.59)
    sun_radius, planet_radius = round(unit * 0.097), round(unit * 0.038)
    backdrop = Image.new("RGB", (width, height), (6, 11, 26))
    stars = ImageDraw.Draw(backdrop)
    rng = random.Random(seed)
    for _ in range(180):
        x, y = rng.randrange(width), rng.randrange(height)
        level = rng.randint(51, 178)
        stars.point((x, y), fill=(level, level, min(255, level + 36)))
    stars.ellipse((cx - rx, cy - ry, cx + rx, cy + ry), outline=(93, 131, 169), width=2)
    for r in range(2 * sun_radius, sun_radius, -1):
        distance = (2 * sun_radius - r) / sun_radius
        light = round(distance**2 * 90)
        stars.ellipse((cx - r, cy - r, cx + r, cy + r), fill=(light + 6, light // 2 + 11, 26))
    for r in range(sun_radius, 0, -1):
        inner = (sun_radius - r) / sun_radius
        stars.ellipse(
            (cx - r, cy - r, cx + r, cy + r),
            fill=(255, 147 + round(97 * inner), 40 + round(145 * inner)),
        )

    planet = Image.new("RGBA", (2 * planet_radius + 1, 2 * planet_radius + 1))
    pixels = planet.load()
    assert pixels is not None
    for y in range(2 * planet_radius + 1):
        for x in range(2 * planet_radius + 1):
            u, v = (x - planet_radius) / planet_radius, (y - planet_radius) / planet_radius
            radius2 = u * u + v * v
            if radius2 <= 1:
                shade = 0.50 + 0.50 * math.sqrt(1 - radius2)
                mottling = 0.90 + 0.10 * math.cos(9 * u + 3 * v) * math.sin(13 * v)
                pixels[x, y] = tuple(
                    round(color * shade * mottling) for color in (239, 105, 57)
                ) + (255,)

    argv = [
        "ffmpeg",
        "-nostdin",
        "-loglevel",
        "error",
        "-y",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "-s",
        f"{width}x{height}",
        "-r",
        str(fps),
        "-i",
        "pipe:0",
        "-an",
        "-c:v",
        "libx264",
        "-threads",
        "2",
        "-preset",
        "fast",
        "-pix_fmt",
        "yuv420p",
        "-movflags",
        "+faststart",
        str(path),
    ]
    process = subprocess.Popen(argv, stdin=subprocess.PIPE)
    try:
        assert process.stdin is not None
        direction = 1 if motion.direction == "clockwise" else -1
        for number in range(frames):
            advance = motion.sweep_degrees * number / max(1, frames - 1)
            angle = math.radians(-48 + direction * advance)
            x, y = round(cx + rx * math.cos(angle)), round(cy + ry * math.sin(angle))
            frame = backdrop.copy()
            frame.paste(planet, (x - planet_radius, y - planet_radius), planet)
            process.stdin.write(frame.tobytes())
        process.stdin.close()
        if process.wait(timeout=30):
            raise MediaCommandError("Orbital illustration encoding failed")
    finally:
        if process.poll() is None:
            process.kill()
            process.wait()
