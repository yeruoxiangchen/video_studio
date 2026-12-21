"""Measurements on decoded, composited preview frames and their rendered captions."""

from __future__ import annotations

from collections import Counter
from pathlib import Path
from typing import Literal

import cv2
import numpy as np
from camcat.domain.project import StrictModel
from camcat.timeline.schemas import CompiledTextSegment, CompiledTimelineV2
from numpy.typing import NDArray

Pixels = NDArray[np.uint8]
Box = tuple[float, float, float, float]


class Finding(StrictModel):
    kind: Literal[
        "duplicate_shot",
        "subtitle_bounds",
        "subtitle_overlap",
        "subtitle_face",
        "visual_mismatch",
        "visual_uncertain",
        "narrative",
        "pacing",
        "caption_content",
        "silent_audio",
        "audio_level",
    ]
    segment_id: str
    shot: int
    start_s: float
    end_s: float
    evidence: str

    @property
    def key(self) -> tuple[str, str]:
        return self.kind, self.segment_id


class Trial(StrictModel):
    tool: Literal[
        "update_subtitle",
        "replace_clip",
        "search_library",
        "generate_video",
        "swap_shots",
        "adjust_pacing",
        "mix_audio",
    ]
    target: str
    accepted: bool
    remaining: list[Finding]
    reason: str = ""


class CutReport(StrictModel):
    repair_requested: bool
    initial: list[Finding]
    remaining: list[Finding]
    rounds: list[Trial]
    previews: int
    checked_frames: int
    semantic_shot: int | None

    def summary(self) -> str:
        resolved = len(self.initial) - len(self.remaining)
        if not self.initial:
            return "成片复检完成，抽检范围内未发现问题。"
        text = f"成片复检发现 {len(self.initial)} 处问题，已修复 {resolved} 处。"
        if self.remaining:
            text += f"还有 {len(self.remaining)} 处待处理。"
        return text


def improves(before: list[Finding], after: list[Finding], *, target: str | None = None) -> bool:
    """Resolve the target and never trade a problem for a different one."""
    if target is not None and any(issue.segment_id == target for issue in after):
        return False
    return Counter(i.key for i in after) < Counter(i.key for i in before)


def overlap(a: Box, b: Box) -> bool:
    return min(a[2], b[2]) > max(a[0], b[0]) and min(a[3], b[3]) > max(a[1], b[1])


def caption_box(cue: CompiledTextSegment, width: int, height: int) -> Box:
    # ASS uses bottom-centre alignment. Account for CJK widths and outlines.
    import unicodedata

    style = cue.style
    lines = cue.text.splitlines() or [""]
    units = max(
        sum(1 if unicodedata.east_asian_width(c) in "WF" else 0.59 for c in line) for line in lines
    )
    half = (min(width * 0.48, style.size * units / 2) + style.border_width) / width
    top = style.y - (1.25 * style.size * len(lines) + style.border_width) / height
    return style.x - half, top, style.x + half, style.y + style.border_width / height


def face_boxes(frame: Pixels, detector: cv2.CascadeClassifier) -> list[Box]:
    h, w = frame.shape[:2]
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    found = detector.detectMultiScale(gray, 1.1, 5, minSize=(32, 32))
    return [
        (float(x / w), float(y / h), float((x + sw) / w), float((y + sh) / h))
        for x, y, sw, sh in found
    ]


def duplicate(first: list[Pixels], second: list[Pixels]) -> bool:
    if len(first) != len(second) or len(first) < 3:
        return False
    for a, b in zip(first, second, strict=True):
        # Require both layout and colour to agree, on every sampled frame.
        if min(float(a.std()), float(b.std())) < 10:
            return False
        if float(cv2.absdiff(a, b).mean()) > 7:
            return False
    return True


def obscured(box: Box, face: Box, difference: Pixels) -> bool:
    if not overlap(box, face):
        return False
    h, w = difference.shape[:2]
    left, top = int(w * max(box[0], face[0])), int(h * max(box[1], face[1]))
    right, bottom = int(w * min(box[2], face[2])), int(h * min(box[3], face[3]))
    region = difference[top:bottom, left:right]
    # Require visible changed pixels in the intersection, not just a wide text estimate.
    return bool(np.count_nonzero(region > 36) >= max(8, region.size * 0.01))


def inspect_preview(
    video: Path, timeline: CompiledTimelineV2, picture: Path | None
) -> tuple[list[Finding], int]:
    shots = timeline.video_tracks[0].segments
    canvas = timeline.canvas
    rate = canvas.fps_num / canvas.fps_den
    cues = [s for t in timeline.text_tracks for s in t.segments]
    boxes = [caption_box(c, canvas.width, canvas.height) for c in cues]
    findings: list[Finding] = []
    samples: list[list[int]] = []
    cue_samples: list[list[int]] = []
    for shot in shots:
        samples.append(
            sorted(
                {
                    shot.timeline_start_frame + int(shot.timeline_duration_frames * p)
                    for p in (0.18, 0.5, 0.82)
                }
            )
        )
    for cue in cues:
        cue_samples.append(
            sorted({cue.start_frame + int(cue.duration_frames * p) for p in (0.25, 0.5, 0.75)})
        )
    frames = {i for span in samples + cue_samples for i in span}
    occlusions = Counter[int]()
    thumbnails: dict[int, Pixels] = {}
    cascade = Path(cv2.__file__).parent / "data" / "haarcascade_frontalface_default.xml"
    detector = cv2.CascadeClassifier(str(cascade))
    if detector.empty():
        raise RuntimeError("OpenCV face detector unavailable")
    face_frames: dict[int, list[int]] = {}
    for i, span in enumerate(cue_samples):
        for index in span:
            face_frames.setdefault(index, []).append(i)
    capture = cv2.VideoCapture(str(video))
    clean = cv2.VideoCapture(str(picture)) if picture else None
    try:
        for index in range(max(frames) + 1):
            if not capture.grab() or (clean is not None and not clean.grab()):
                raise ValueError("未能解码完整预览。")
            if index not in frames:
                continue
            ok, frame = capture.retrieve()
            if not ok:
                raise ValueError("未能读取预览帧。")
            if clean is not None:
                composite = frame
                ok, frame = clean.retrieve()
                if not ok or frame.shape != composite.shape:
                    raise ValueError("字幕和画面对照帧不匹配。")
                if index in face_frames:
                    faces = face_boxes(frame, detector)
                    diff = cv2.cvtColor(cv2.absdiff(composite, frame), cv2.COLOR_BGR2GRAY)
                    for cue_index in face_frames[index]:
                        if any(obscured(boxes[cue_index], f, diff) for f in faces):
                            occlusions[cue_index] += 1
            # Compare the underlying picture, even when a caption crosses its centre.
            h, w = frame.shape[:2]
            thumbnails[index] = cv2.resize(
                frame[int(h * 0.2) : int(h * 0.8), int(w * 0.06) : int(w * 0.94)],
                (32, 20),
                interpolation=cv2.INTER_AREA,
            )
    finally:
        capture.release()
        if clean is not None:
            clean.release()

    for i, shot in enumerate(shots):
        for j, previous in enumerate(shots[:i]):
            exact = (
                previous.source_sha256 == shot.source_sha256
                and previous.visible_source_start_us == shot.visible_source_start_us
                and previous.visible_source_duration_us == shot.visible_source_duration_us
                and previous.transform == shot.transform
            )
            if not exact and not duplicate(
                [thumbnails[k] for k in samples[i]], [thumbnails[k] for k in samples[j]]
            ):
                continue
            findings.append(
                Finding(
                    kind="duplicate_shot",
                    segment_id=shot.segment_id,
                    shot=i + 1,
                    start_s=shot.timeline_start_frame / rate,
                    end_s=(shot.timeline_start_frame + shot.timeline_duration_frames) / rate,
                    evidence=f"与第{j + 1}个镜头使用同一素材区间。"
                    if exact
                    else f"与第{j + 1}个镜头的前、中、后段画面高度相似。",
                )
            )
            break
    for i, cue in enumerate(cues):
        box = boxes[i]
        end = cue.start_frame + cue.duration_frames
        shot_no = next(
            (
                n
                for n, s in enumerate(shots, 1)
                if s.timeline_start_frame
                <= cue.start_frame
                < s.timeline_start_frame + s.timeline_duration_frames
            ),
            1,
        )
        kind: str
        if min(box[:2]) < 0 or max(box[2:]) > 1:
            kind, evidence = "subtitle_bounds", "字幕预计超出画布边界。"
        elif any(
            other.start_frame < end
            and cue.start_frame < other.start_frame + other.duration_frames
            and overlap(box, boxes[j])
            for j, other in enumerate(cues[:i])
        ):
            kind, evidence = "subtitle_overlap", "同一时段两条字幕占用了重叠区域。"
        elif occlusions[i] >= 2:
            kind, evidence = "subtitle_face", "字幕位置在至少两帧与检测到的人脸重叠。"
        else:
            continue
        findings.append(
            Finding.model_validate(
                {
                    "kind": kind,
                    "segment_id": cue.segment_id,
                    "shot": shot_no,
                    "start_s": cue.start_frame / rate,
                    "end_s": end / rate,
                    "evidence": evidence,
                }
            )
        )
    return findings, len(frames)
