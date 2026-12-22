"""Prepare a licensed, versioned fixture set. Keep all derived media outside Git."""

import json
import subprocess
from pathlib import Path
from typing import Any

INTEL = "https://raw.githubusercontent.com/intel-iot-devkit/sample-videos/master/"
FLOWER = (
    "https://raw.githubusercontent.com/mdn/interactive-examples/"
    "13024db581b08fae11a0ca229497198b9b0534e7/live-examples/media/cc0-videos/flower.mp4"
)
# Short extracts with different motion, detail, camera distance, aspect ratios and rates.
# name, original file (stem), starting second, project fps
EXTRACTS = [
    ("portrait_a", "head-pose-face-detection-female", 6, 24),
    ("portrait_b", "head-pose-face-detection-male", 9, 12),
    ("street", "person-bicycle-car-detection", 8, 24),
    ("pedestrians", "one-by-one-person-detection", 25, 30),
    ("crowd", "people-detection", 31, 12),
    ("aisle", "store-aisle-detection", 5, 30),
    ("traffic", "car-detection", 11, 24),
    ("fruit", "fruit-and-vegetable-detection", 15, 30),
    ("driver", "driver-action-recognition", 23, 24),
    ("factory", "worker-zone-detection", 7, 24),
    ("flower", "mdn-cc0-flower", 0, 30),
]
GENERATED = ("tea", "rain", "boat", "greenhouse", "snow", "koi")
EXTRA = [
    ("passing_cars", "car-detection", 14, 30),
    ("bicycle", "person-bicycle-car-detection", 44, 24),
    ("pineapple", "fruit-and-vegetable-detection", 25, 30),
]


def run(out: Path, args: list[str]) -> None:
    subprocess.run(
        [
            "ffmpeg",
            "-nostdin",
            "-hide_banner",
            "-v",
            "error",
            "-n",
            "-filter_threads",
            "2",
            "-filter_complex_threads",
            "2",
            "-threads",
            "2",
            *args,
            "-t",
            "3",
            "-c:v",
            "libx264",
            "-crf",
            "13",
            "-pix_fmt",
            "yuv420p",
            "-preset",
            "fast",
            "-threads",
            "2",
            "-c:a",
            "aac",
            "-ar",
            "48000",
            "-b:a",
            "160k",
            str(out),
        ],
        check=True,
    )


def prepare(dest: Path, originals: Path, takes: Path | None) -> dict[str, Any]:
    dest.mkdir(parents=True, exist_ok=True)
    manifest: dict[str, Any] = {}
    for k, (name, stem, start, fps) in enumerate(
        EXTRACTS
        + ([(label, f"take-{n}", 0, 24) for n, label in enumerate(GENERATED, 1)] if takes else [])
        + EXTRA
    ):
        file = stem + ".mp4"
        archive = originals
        if name in GENERATED:
            assert takes
            archive = takes
            url, license_name = file, "Local VideoStudio generation, supplied by operator"
        elif name == "flower":
            url, license_name = FLOWER, "MDN CC0 1.0"
        else:
            url, license_name = INTEL + file, "Intel sample-videos, CC BY 4.0"
        vertical = name in {"aisle", "pedestrians", "snow"}
        size = "288:512" if vertical else "512:288"
        vf = f"fps={fps},scale={size}:force_original_aspect_ratio=increase,crop={size},setsar=1"
        audio = "original" if name == "flower" else "tone" if k % 3 != 1 else "silent"
        flags = ["-ss", str(start), "-i", str(archive / file)]
        if audio == "tone":
            flags += [
                "-f",
                "lavfi",
                "-i",
                f"sine=frequency={330 + 20 * k}:r=48000:d=3",
                "-map",
                "0:v:0",
                "-map",
                "1:a:0",
            ]
        if audio == "silent":
            flags += ["-an"]
        run(dest / (name + ".mp4"), [*flags, "-vf", vf])
        manifest[name] = dict(
            source=url,
            license=license_name,
            offset=start,
            seconds=3,
            fps=fps,
            audio=audio,
            canvas=size,
            transform="CFR, scale, center crop, H.264",
        )
    # A plain wall makes a blur almost impossible to measure. Keep those originals
    # and add a patterned strip outside the actual person's movement envelope.
    for label, x in [("portrait_a", 396), ("portrait_b", 0)]:
        textured = label + "_pattern"
        grid = f"crop=116:288:{x}:0,drawgrid=w=12:h=12:t=3:c=blue"
        run(
            dest / (textured + ".mp4"),
            [
                "-i",
                str(dest / (label + ".mp4")),
                "-filter_complex",
                f"[0:v]split[original][panel];[panel]{grid}[lines];"
                f"[original][lines]overlay=x={x}:y=0[v]",
                "-map",
                "[v]",
                "-map",
                "0:a?",
            ],
        )
        manifest[textured] = {**manifest[label], "transform": f"Blue grid in background at x={x}"}
    narration = originals / "narration.wav"
    if narration.is_file():
        run(
            dest / "speech.mp4",
            [
                "-i",
                str(dest / "flower.mp4"),
                "-stream_loop",
                "-1",
                "-i",
                str(narration),
                "-map",
                "0:v",
                "-map",
                "1:a",
            ],
        )
        manifest["speech"] = {**manifest["flower"], "audio": "Piper narration.wav looped"}
    # Synthetic material exercises known inserts, moving spatial detail and exact A/V changes.
    for name, source in {
        "chart": "testsrc2=s=512x288:r=24:d=3",
        "green": "color=c=0x00ff00:s=512x288:r=24:d=3,drawbox=x=128:y=72:w=256:h=144:c=red:t=fill",
        "noise": "smptebars=s=512x288:r=24:d=3,noise=alls=42:allf=t+u:all_seed=67",
        "clock": "testsrc2=s=512x288:r=24:d=3,drawbox=0:0:90:60:blue:t=fill:enable='lt(t,1)',"
        "drawbox=0:0:90:60:red:t=fill:enable='between(t,1,1.999)',"
        "drawbox=0:0:90:60:yellow:t=fill:enable='gte(t,2)'",
    }.items():
        args = ["-f", "lavfi", "-i", source]
        if name == "clock":
            args += [
                "-f",
                "lavfi",
                "-i",
                "aevalsrc='0.12*sin(2*PI*t*if(lt(t,1),440,if(lt(t,2),660,880)))':s=48000:d=3",
            ]
        run(dest / (name + ".mp4"), args)
        manifest[name] = dict(
            source=source,
            license="Generated test signal",
            seconds=3,
            fps=24,
            canvas="512:288",
            audio="440/660/880 Hz" if name == "clock" else "silent",
        )
    (dest / "sources.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n")
    return manifest


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("originals", type=Path)
    parser.add_argument("dest", type=Path)
    parser.add_argument("--takes", type=Path)
    flags = parser.parse_args()
    prepare(flags.dest, flags.originals, flags.takes)
