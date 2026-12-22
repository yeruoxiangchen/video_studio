"""VideoStudio decoded-video benchmark. Use a fresh output directory for each release."""

import argparse
import json
import os
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any


@dataclass
class Case:
    group: str
    check: str
    clip: str
    actions: list[dict[str, Any]]
    insert: str | None = None

    @property
    def name(self) -> str:
        return self.clip + "-" + self.check


def op(tool: str, **kwargs: Any) -> dict[str, Any]:
    return dict(tool=tool, shot=1, **kwargs)


def cases(media: dict[str, Any]) -> list[Case]:
    tests: list[Case] = []
    for name, row in media.items():
        fps = row["fps"]
        motion = name in ("passing_cars", "pineapple", "bicycle")
        if motion or name in (
            "portrait_a",
            "street",
            "crowd",
            "flower",
            "snow",
            "fruit",
            "clock",
            "rain",
        ):
            tests.extend(
                [
                    Case("frame", "single", name, [op("grade", first_frame=fps + 1, gain=0.3)]),
                    Case("frame", "mono", name, [op("mono", start_s=1, end_s=2)]),
                    Case(
                        "frame",
                        "invert",
                        name,
                        [op("invert", first_frame=1), op("invert", first_frame=3 * fps)],
                    ),
                ]
            )
        if motion or name in (
            "traffic",
            "factory",
            "flower",
            "rain",
            "portrait_b",
            "aisle",
            "chart",
            "koi",
        ):
            area = dict(x=0.25, y=0.25, w=0.5, h=0.5, strength=18, start_s=0.5, end_s=2.5)
            tests.extend(
                [
                    Case("region", "blur", name, [op("blur", **area)]),
                    Case(
                        "region",
                        "moving_mosaic",
                        name,
                        [op("mosaic", x=0.0, y=0.25, w=0.375, h=0.5, to_x=0.625, strength=24)],
                    ),
                ]
            )
        if name in ("chart", "portrait_a", "aisle", "fruit", "greenhouse", "tea"):
            tests.extend(
                [
                    Case("geometry", "zoom", name, [op("zoom", start_zoom=1, end_zoom=1.6)]),
                    Case(
                        "geometry",
                        "mirror",
                        name,
                        [op("mirror", first_frame=fps + 1, last_frame=2 * fps)],
                    ),
                    Case("geometry", "rotate", name, [op("rotate", degrees=0, end_degrees=180)]),
                ]
            )
        if motion or name in (
            "clock",
            "street",
            "driver",
            "pedestrians",
            "boat",
            "fruit",
            "flower",
        ):
            tests.extend(
                [
                    Case("time", "reverse", name, [op("reverse")]),
                    Case("time", "freeze", name, [op("freeze", start_s=1, end_s=2)]),
                    Case("time", "speed", name, [op("speed", start_s=1, end_s=2, rate=2)]),
                    Case("time", "slow", name, [op("speed", rate=0.5)]),
                ]
            )
        if name in ("fruit", "portrait_b", "koi", "tea", "chart", "street"):
            tests.extend(
                [
                    Case("grade", "sepia", name, [op("sepia")]),
                    Case("grade", "desaturate", name, [op("grade", saturation=0.4)]),
                    Case("grade", "vignette", name, [op("vignette")]),
                    Case("grade", "sharpen", name, [op("sharpen")]),
                ]
            )
        if (
            name in ("clock", "portrait_a", "street", "flower", "traffic", "greenhouse", "speech")
            and row["audio"] != "silent"
        ):
            tests.append(
                Case("sound", "attenuate", name, [op("audio_gain", start_s=1, end_s=2, db=-12)])
            )
        if name in (
            "portrait_a",
            "portrait_b",
            "driver",
            "portrait_a_pattern",
            "portrait_b_pattern",
        ):
            tests.extend(
                [
                    Case("subject", "background_gray", name, [op("background_gray")]),
                    Case(
                        "subject",
                        "background_replace",
                        name,
                        [op("background_replace", source_shot=2)],
                        "fruit",
                    ),
                    Case("subject", "background_blur", name, [op("background_blur")]),
                ]
            )
        if name in ("street", "flower", "tea", "factory"):
            tests.extend(
                [
                    Case(
                        "composite",
                        "pip",
                        name,
                        [
                            op(
                                "pip",
                                source_shot=2,
                                x=0.125,
                                y=0.25,
                                w=0.5,
                                h=0.5,
                                to_x=0.5,
                                start_s=0.5,
                                end_s=2.5,
                            )
                        ],
                        "chart",
                    ),
                    Case("composite", "key", name, [op("chroma_key", source_shot=2)], "green"),
                    Case(
                        "combined",
                        "sequence",
                        name,
                        [
                            op("mono", first_frame=fps + 1, last_frame=2 * fps),
                            op(
                                "mosaic",
                                x=0.25,
                                y=0.25,
                                w=0.5,
                                h=0.5,
                                strength=20,
                                start_s=1,
                                end_s=2,
                            ),
                            op("fadeOutBrightness", duration_s=0.5),
                        ],
                    ),
                    Case(
                        "combined",
                        "transition",
                        name,
                        [op("mirror"), op("set_transition", duration_s=0.5)],
                        "chart",
                    ),
                ]
            )
    tests.extend(
        [
            Case("grade", "denoise", "noise", [op("denoise")]),
            Case("grade", "vintage", "fruit", [op("vintage")]),
            Case("geometry", "flip", "factory", [op("flip")]),
            Case(
                "combined",
                "title",
                "chart",
                [op("mono"), dict(tool="title", text="VideoStudio", start_s=1, end_s=2)],
            ),
            Case("time", "quarter", "clock", [op("speed", rate=0.25)]),
            Case("time", "fast", "clock", [op("speed", rate=4)]),
            Case(
                "time",
                "cut_reverse",
                "clock",
                [
                    op("trim_clip", start_s=0.5, end_s=2.5),
                    op("reverse", first_frame=13, last_frame=36),
                ],
            ),
        ]
    )
    return tests


def export(case: Case, root: Path, sources: Path, media: dict[str, Any]) -> dict[str, Any]:
    from videostudio.shotcut import Cut, Plan, render

    row = media[case.clip]
    w, h = map(int, row["canvas"].split(":"))
    start = time.monotonic()
    dest = root / case.name
    report = {"name": case.name, **asdict(case), "fps": row["fps"]}
    try:
        paths = [sources / (n + ".mp4") for n in (case.clip, case.insert) if n]
        output = render(
            dest,
            [Cut(p, 0, 3) for p in paths],
            Plan.model_validate({"actions": case.actions}),
            width=w,
            height=h,
            fps=row["fps"],
            timeout=150,
        )
        report.update(
            frames=output.frames, tools=output.tools, output=str(output.movie.relative_to(root))
        )
    except Exception as error:
        report["error"] = f"{type(error).__name__}: {error}"[:550]
    report["elapsed_s"] = round(time.monotonic() - start, 2)
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("sources", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--workers", type=int, choices=range(1, 7), default=3)
    parser.add_argument("--only", nargs="+", help="Limit scored cases to named groups")
    args = parser.parse_args()
    import cv2
    from videostudio import shotcut  # noqa: F401

    cv2.setNumThreads(1)
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    media = json.loads((args.sources / "sources.json").read_text())
    tests = [t for t in cases(media) if not args.only or t.group in args.only]
    if not tests:
        raise ValueError("no selected cases")
    names = sorted({name for t in tests for name in [t.clip, t.insert] if name})
    all_runs = [Case("control", "control", n, []) for n in names] + tests
    args.out.mkdir(parents=True, exist_ok=False)
    (args.out / "protocol.json").write_text(json.dumps([asdict(t) for t in all_runs], indent=2))
    with (args.out / "runs.jsonl").open("x") as log, ThreadPoolExecutor(args.workers) as pool:
        for row in pool.map(lambda test: export(test, args.out, args.sources, media), all_runs):
            print(json.dumps(row, ensure_ascii=False), file=log, flush=True)
            print(row["name"], row.get("error", "rendered"), flush=True)


if __name__ == "__main__":
    main()
