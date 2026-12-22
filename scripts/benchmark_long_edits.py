"""Fixed end-to-end real-video renders, preserving the first attempt for A/B playback."""

import argparse
import json
import os
import subprocess
import time
from pathlib import Path

from camcat.domain.shotcut import Plan
from videostudio.shotcut import Cut, render

CASES = {
    "drive": ("driver-action-recognition", 418, dict(tool="grade", gain=0.65, target_luma=0.48)),
    "work": (
        "worker-zone-detection",
        75,
        dict(tool="track_pop", target="worker in an orange vest"),
    ),
    "portrait": (
        "head-pose-face-detection-female",
        134,
        dict(tool="track_blur", target="human face", pad=5, strength=2, target_detail=0.35),
    ),
    "shop": (
        "store-aisle-detection",
        65,
        dict(
            tool="track_mosaic",
            target="woman in a green coat",
            pad=3,
            strength=4,
            target_detail=0.45,
        ),
    ),
    "table": ("one-by-one-person-detection", 139, dict(tool="track_matte", target="round table")),
}
FPS = 12


def run_case(root: Path, output: Path, key: str):
    src, length, values = CASES[key]
    source = root / f"{src}.mp4"
    folder = output / key
    folder.mkdir()
    clip = folder / "input.mp4"
    subprocess.run(
        [
            "ffmpeg",
            "-loglevel",
            "error",
            "-nostdin",
            "-threads",
            "4",
            "-i",
            str(source),
            "-t",
            str(length),
            "-filter_threads",
            "3",
            "-vf",
            f"fps={FPS},scale=768:432",
            "-pix_fmt",
            "yuv420p",
            "-c:v",
            "libx264",
            "-threads",
            "3",
            "-crf",
            "14",
            "-preset",
            "veryfast",
            "-c:a",
            "aac",
            str(clip),
        ],
        check=True,
    )
    plan = Plan.model_validate({"actions": [dict(shot=1, **values)]})
    start = time.monotonic()

    def save(movie: Path, index: int):
        # Hard links preserve previous attempts even if the best changes.
        os.link(movie, folder / f"trial-{index}.mp4")

    export = render(
        folder / "delivery",
        [Cut(clip, 0, length)],
        plan,
        width=768,
        height=432,
        fps=FPS,
        timeout=1500,
        on_trial=save,
    )
    if export.frames != length * FPS:
        raise ValueError("Output duration changed")
    receipt = json.loads((export.movie.parent / "frame-effects.json").read_text())
    row = dict(
        case=key,
        length=length,
        frames=export.frames,
        elapsed=round(time.monotonic() - start, 2),
        source="https://raw.githubusercontent.com/intel-iot-devkit/sample-videos/master/"
        + src
        + ".mp4",
        license="Intel IoT DevKit, CC BY 4.0",
        request=values,
        receipt=receipt,
        tools=export.tools,
    )
    print(json.dumps(row, ensure_ascii=False), flush=True)
    with (output / "scores.jsonl").open("a") as stream:
        print(json.dumps(row, ensure_ascii=False), file=stream)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--only", choices=list(CASES), nargs="+")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    for case in args.only or CASES:
        print("start", case, flush=True)
        run_case(args.source, args.out, case)
