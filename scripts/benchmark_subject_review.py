"""Replay the Code Agent's subject selection on saved real tracking outputs.

The richer instructions are separate from the fixed-phrase tracking benchmark.
Use exactly the same decoded inputs and score the new masks only after review.
"""

import argparse
import asyncio
import json
from pathlib import Path

import cv2
from camcat.config import get_settings
from camcat.domain.frame_effect import Tracked
from camcat.services.object_store import ObjectStore
from camcat.services.visual_edit_review import VisualEditReviewer
from videostudio.program import execute
from videostudio.subject_review import audit_selection, corrected_program
from videostudio.tracking import request_mask

from scripts.benchmark_tracking import FPS, score
from scripts.score_tracking import score as presence

CASES = {
    "spectator": ("e070461751", "跟踪画面最右边穿黄色上衣、抬手遮阳的男观众。"),
    "cub": ("de36065b5f", "跟踪一开始在大老虎和另一只小老虎之间的那只小老虎。"),
    "sheep": ("39db436191", "追踪白羊。"),
    "ambiguous": ("e070461751", "跟踪黄衣观众。"),
}


async def run(corpus: Path, previous: Path, out: Path):
    cv2.setNumThreads(1)
    settings = get_settings()
    reviewer = VisualEditReviewer(settings, object_store=ObjectStore(settings))
    before = json.loads((previous / "tracking.json").read_text())["rows"]
    meta = json.loads((corpus / "meta_expressions.json").read_text())["videos"]
    out.mkdir(parents=True, exist_ok=False)
    for key, (seq, instruction) in CASES.items():
        row = next(v for v in before if v["mode"] == "text" and v["seq"] == seq)
        clip = previous / f"{seq}.mp4"
        tag = seq + "-text"
        target = row["phrase"]
        brief = instruction + "只输出黑白遮罩，目标为白色，背景纯黑。"
        receipt = row["tracking"]
        if receipt["first"] != 1 or len(receipt.get("candidates", [])) < 2:
            raise ValueError(f"{key} needs competing first-frame detections")
        review = audit_selection(
            reviewer, clip, previous / (tag + ".mkv"), brief, receipt["candidates"], 0
        )
        result = dict(
            key=key,
            seq=seq,
            brief=brief,
            target=target,
            reselected=bool(review),
            initial_iou=row["iou"],
            initial_video_iou=row["video_iou"],
            final_iou=row["iou"],
            final_video_iou=row["video_iou"],
        )
        if review:
            facts = [{"shot": 1}]
            original = execute(f"edit('track_matte',shot=1,target={target!r})", facts)
            source = corrected_program(original, review.box)
            op = execute(source, facts).effects.actions[0]
            if not isinstance(op, Tracked):
                raise TypeError("Unexpected correction")
            dest = out / key
            dest.mkdir()
            mask = dest / (tag + ".mkv")
            tracking = await request_mask(clip, mask, op, row["frames"], FPS)
            names = meta[seq]["frames"]
            names = names[names.index(row["first"]) :]
            scores, frames = score(corpus / "Annotations" / seq / "1", names, mask)
            (dest / (tag + ".json")).write_text(json.dumps(frames))
            measures = presence(dest, {**row, **scores, "tracking": tracking})
            result.update(
                program=source,
                observation=review.observation,
                tracking=tracking,
                final_iou=measures["iou"],
                final_video_iou=measures["video_iou"],
            )
        with (out / "review.jsonl").open("a") as stream:
            print(json.dumps(result, ensure_ascii=False), file=stream)
        print(key, bool(review), row["iou"], result["final_iou"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("corpus", type=Path)
    parser.add_argument("previous", type=Path)
    parser.add_argument("out", type=Path)
    flags = parser.parse_args()
    asyncio.run(run(flags.corpus, flags.previous, flags.out))
