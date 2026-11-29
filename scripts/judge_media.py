"""FFmpeg evidence extraction with visible time IDs; bounded, cached, actual media only."""

from __future__ import annotations

import base64
import json
import subprocess
from pathlib import Path
from typing import Any

from scripts.public_benchmark_protocol import sha256, write_json


def ffprobe(path: Path) -> dict[str, Any]:
    if not path.is_file():
        raise FileNotFoundError(path)
    result = subprocess.run(
        ["ffprobe", "-v", "error", "-show_format", "-show_streams", "-of", "json", str(path)],
        capture_output=True,
        text=True,
        timeout=60,
        check=True,
    )
    return json.loads(result.stdout)


def frame_times(duration: float, count: int) -> list[float]:
    if duration <= 0 or count < 1:
        raise ValueError("Positive media duration and frame count required")
    return [round(duration * (i + 0.5) / count, 3) for i in range(count)]


def frame_sheet(path: Path, output: Path, label: str, count: int = 12) -> dict[str, Any]:
    from PIL import Image, ImageDraw

    output.mkdir(parents=True, exist_ok=True)
    digest = sha256(path)
    receipt = output / "receipt.json"
    if receipt.exists():
        data = json.loads(receipt.read_text())
        if (
            data.get("sha256") == digest
            and data.get("label") == label
            and data.get("count") == count
            and Path(data["sheet"]).is_file()
        ):
            return data
    meta = ffprobe(path)
    duration = float(meta["format"]["duration"])
    times = frame_times(duration, count)
    columns = 3
    sheet = Image.new("RGB", (columns * 320, ((count + 2) // columns) * 210), "#111111")
    draw = ImageDraw.Draw(sheet)
    evidence = []
    for index, second in enumerate(times):
        frame = output / f"frame-{index:03d}.jpg"
        subprocess.run(
            [
                "ffmpeg",
                "-nostdin",
                "-v",
                "error",
                "-y",
                "-ss",
                str(second),
                "-i",
                str(path),
                "-frames:v",
                "1",
                "-vf",
                "scale=640:-2",
                "-threads",
                "1",
                str(frame),
            ],
            check=True,
            capture_output=True,
            timeout=60,
        )
        with Image.open(frame) as image:
            image.thumbnail((320, 180))
            x, y = (index % columns) * 320, (index // columns) * 210
            sheet.paste(image, (x, y))
        identifier = f"{label}@{second:.3f}"
        draw.text((x + 3, y + 183), identifier, fill="white")
        evidence.append({"id": identifier, "time": second, "frame": str(frame)})
    target = output / "sheet.jpg"
    sheet.save(target, quality=92)
    data = {
        "path": str(path),
        "sha256": digest,
        "duration": duration,
        "label": label,
        "count": count,
        "frames": evidence,
        "sheet": str(target),
    }
    write_json(receipt, data)
    return data


def image_block(path: Path) -> dict[str, Any]:
    return {
        "type": "image_url",
        "image_url": {
            "url": "data:image/jpeg;base64," + base64.b64encode(path.read_bytes()).decode(),
        },
    }


def format_checks(path: Path, task: dict[str, Any]) -> dict[str, Any]:
    meta = ffprobe(path)
    video = next(s for s in meta["streams"] if s["codec_type"] == "video")
    audios = [s for s in meta["streams"] if s["codec_type"] == "audio"]
    duration = float(meta["format"]["duration"])
    duration_ok = (
        30 <= duration <= 35
        if task["id"].startswith("music-")
        else abs(duration - task["duration"]) <= 0.1
    )
    return {
        "duration": duration,
        "duration_pass": duration_ok,
        "resolution": [video["width"], video["height"]],
        "resolution_pass": (video["width"], video["height"]) == (task["width"], task["height"]),
        "codec_pass": video["codec_name"] == "h264" and "mp4" in meta["format"]["format_name"],
        "stereo_pass": bool(audios) and audios[0].get("channels") == 2,
        "scope": "Local delivery-format subset of upstream deterministic checks",
    }
