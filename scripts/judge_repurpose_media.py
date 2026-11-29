"""CPU media stages using the existing Whisper, Piper and FFmpeg toolchain."""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

from scripts.judge_media import ffprobe
from scripts.public_benchmark_protocol import write_json


def transcribe(source: Path, target: Path) -> None:
    from faster_whisper import WhisperModel

    from services.local_models.asr_contract import transcript_packet

    data = Path(os.environ["CAMCAT_STUDIO_DATA"])
    model = WhisperModel(
        str(data / "models/faster-whisper-large-v3-turbo"),
        device="cpu",
        compute_type="int8",
        cpu_threads=4,
        num_workers=1,
    )
    segments, info = model.transcribe(str(source), word_timestamps=True, vad_filter=True)
    write_json(target, transcript_packet(segments, info))


def srt_time(second: float) -> str:
    millis = round(second * 1000)
    hours, remainder = divmod(millis, 3_600_000)
    minutes, remainder = divmod(remainder, 60_000)
    secs, ms = divmod(remainder, 1000)
    return f"{hours:02}:{minutes:02}:{secs:02},{ms:03}"


def render(folder: Path) -> None:
    from scripts.judge_protocol import validate_plan

    task = json.loads((folder / "task.json").read_text())
    plan = json.loads((folder / "plan.json").read_text())
    source = Path(task["source"])
    meta = ffprobe(source)
    validate_plan(plan, float(meta["format"]["duration"]), task["duration"])
    video = next(s for s in meta["streams"] if s["codec_type"] == "video")
    fps = video.get("avg_frame_rate", "30/1")
    transcript = json.loads((folder / "source-transcript.json").read_text())
    clips, srt, cursor = [], [], 0.0
    for index, clip in enumerate(plan["clips"]):
        output = folder / f"cut-{index:03}.mp4"
        duration = clip["end"] - clip["start"]
        subprocess.run(
            [
                "ffmpeg",
                "-v",
                "error",
                "-nostdin",
                "-y",
                "-ss",
                str(clip["start"]),
                "-i",
                str(source),
                "-t",
                str(duration),
                "-vf",
                f"scale={task['width']}:{task['height']}:force_original_aspect_ratio=decrease,"
                f"pad={task['width']}:{task['height']}:(ow-iw)/2:(oh-ih)/2,setsar=1",
                "-r",
                fps,
                "-c:v",
                "libx264",
                "-preset",
                "fast",
                "-crf",
                "20",
                "-threads",
                "2",
                "-c:a",
                "aac",
                "-ar",
                "48000",
                "-ac",
                "2",
                str(output),
            ],
            check=True,
            capture_output=True,
            timeout=600,
        )
        clips.append(output)
        for segment in transcript["segments"]:
            a, b = max(clip["start"], segment["start"]), min(clip["end"], segment["end"])
            if b <= a:
                continue
            # Word timing prevents a clipped segment from displaying its unspoken remainder.
            words = [
                w["word"] for w in segment.get("words", []) if a <= (w["start"] + w["end"]) / 2 < b
            ]
            text = "".join(words).strip() if words else ""
            if text:
                srt.append(
                    f"{len(srt) + 1}\n{srt_time(cursor + a - clip['start'])} --> "
                    f"{srt_time(cursor + b - clip['start'])}\n{text}\n"
                )
        cursor += duration
    # concat list only references our own safe fixed filenames.
    (folder / "concat.txt").write_text("".join(f"file '{p.name}'\n" for p in clips))
    (folder / "captions.srt").write_text("\n".join(srt))
    title = str(plan["end_title"]).replace("\n", " ")
    (folder / "title.txt").write_text(title)
    fonts = Path(os.environ["CAMCAT_STUDIO_DATA"]) / "tools/fonts"
    vf = []
    if task["id"] == "talk-greta-un-climate-2019":
        vf.append("subtitles=captions.srt:force_style='FontSize=22,Outline=2,MarginV=40'")
    if title:
        import pysubs2

        subtitles = pysubs2.SSAFile()
        subtitles.info.update(PlayResX=str(task["width"]), PlayResY=str(task["height"]))
        subtitles.styles["Default"] = pysubs2.SSAStyle(
            fontname="Noto Sans CJK SC",
            fontsize=max(12, round(task["width"] / 34)),
            alignment=5,
            outline=1,
            shadow=0,
        )
        escaped = title.replace("\\", r"\\").replace("{", r"\{").replace("}", r"\}")
        subtitles.append(
            pysubs2.SSAEvent(
                start=round((cursor - 2) * 1000), end=round(cursor * 1000), text=escaped
            )
        )
        subtitles.save(str(folder / "title.ass"))
        vf.append(f"drawbox=x=0:y=0:w=iw:h=ih:color=black:t=fill:enable='gte(t,{cursor - 2})'")
        vf.append(f"ass=title.ass:fontsdir={fonts}")
    command = [
        "ffmpeg",
        "-nostdin",
        "-v",
        "error",
        "-y",
        "-f",
        "concat",
        "-safe",
        "1",
        "-i",
        "concat.txt",
    ]
    if task["id"] == "silent-piper":
        voice = Path(os.environ["CAMCAT_STUDIO_DATA"]) / "models/piper/en_US-lessac-medium.onnx"
        python = Path(os.environ["CAMCAT_STUDIO_DATA"]) / "venv/bin/python"
        subprocess.run(
            [
                str(python),
                "-B",
                "-m",
                "piper",
                "--model",
                str(voice),
                "--output_file",
                str(folder / "narration.wav"),
            ],
            input=plan["narration"],
            text=True,
            capture_output=True,
            check=True,
            timeout=180,
        )
        if float(ffprobe(folder / "narration.wav")["format"]["duration"]) > cursor:
            raise ValueError("Narration exceeds output duration; no silent truncation permitted")
        command.extend(
            [
                "-i",
                "narration.wav",
                "-filter_complex",
                "[0:a]volume=0.18[bed];[bed][1:a]amix=inputs=2:duration=first[a]",
                "-map",
                "0:v",
                "-map",
                "[a]",
            ]
        )
    if vf:
        command.extend(["-vf", ",".join(vf)])
    command.extend(
        [
            "-c:v",
            "libx264",
            "-preset",
            "fast",
            "-crf",
            "20",
            "-threads",
            "2",
            "-c:a",
            "aac",
            "-ac",
            "2",
            "-ar",
            "48000",
            "-movflags",
            "+faststart",
            "-t",
            str(task["duration"]),
            "solution.mp4",
        ]
    )
    subprocess.run(command, cwd=folder, capture_output=True, check=True, timeout=1200)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=["transcribe", "render"])
    parser.add_argument("source", type=Path)
    parser.add_argument("target", type=Path, nargs="?")
    args = parser.parse_args()
    try:
        if args.action == "transcribe":
            if args.target is None:
                parser.error("transcribe needs target")
            transcribe(args.source, args.target)
        else:
            render(args.source)
    except subprocess.CalledProcessError as error:
        details = error.stderr or b""
        sys.stderr.write(
            details.decode(errors="replace") if isinstance(details, bytes) else details
        )
        raise


if __name__ == "__main__":
    main()
