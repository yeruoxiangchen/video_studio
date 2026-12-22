"""Local Grounding DINO selection and bounded, streaming SAM 2.1 propagation.

These models live outside the API/MLT environment. Network access is not used
for inference. Every clip has a new inference session and its own object ID.
"""

from collections import deque
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import cv2
import numpy as np
import torch
from pydantic import BaseModel, ConfigDict, Field, model_validator
from transformers import (
    AutoModelForZeroShotObjectDetection,
    AutoProcessor,
    Sam2VideoModel,
    Sam2VideoProcessor,
    SiglipModel,
)

from .reidentify import IdentityReview, PatchEncoder
from .subject_choice import (
    choose,
    clothing_conflict,
    detection_label,
    entry_history,
    grounding_phrase,
    same_entry,
    subject_extent,
)


class Selection(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)
    target: str | None = Field(default=None, min_length=1, max_length=120)
    box: tuple[float, float, float, float] | None = None
    pick: Literal["best", "left", "right", "largest"] = "best"
    frames: int = Field(ge=1, le=9000)
    pad: int = Field(default=0, ge=0, le=48)
    fps: float = Field(gt=0, le=240)

    @model_validator(mode="after")
    def valid(self):
        if self.box is None:
            if not self.target or not self.target.strip():
                raise ValueError("Specify a target or a starting rectangle")
        else:
            x, y, r, b = self.box
            if self.target or not (0 <= x < r <= 1 and 0 <= y < b <= 1):
                raise ValueError("Invalid starting rectangle")
        return self


@dataclass
class Detector:
    processor: object
    model: object
    device: str
    matcher: object
    crops: object

    def locate(self, rgb, query: Selection, reference, alternatives=None):
        h, w = rgb.shape[:2]
        if query.box:
            return [c * s for c, s in zip(query.box, (w, h, w, h), strict=True)], None
        # The region proposal model can lose the right person on a long
        # action clause. SigLIP still scores each crop with the full request.
        target = query.target.strip().lower().rstrip(".")
        prompt = grounding_phrase(target)
        label = detection_label(prompt)
        inputs = self.processor(images=rgb, text=label + ".", return_tensors="pt").to(self.device)
        outputs = self.model(**inputs)
        hits = self.processor.post_process_grounded_object_detection(
            outputs, inputs.input_ids, threshold=0.14, text_threshold=0.22, target_sizes=[(h, w)]
        )[0]
        boxes = hits["boxes"].float().cpu().numpy()
        scores = hits["scores"].float().cpu().numpy()
        if not len(boxes):
            return None
        boxes[:, 0::2] = np.clip(boxes[:, 0::2], 0, w)
        boxes[:, 1::2] = np.clip(boxes[:, 1::2], 0, h)
        xywh = boxes.copy()
        xywh[:, 2:] -= xywh[:, :2]
        ids = cv2.dnn.NMSBoxes(xywh.tolist(), scores.tolist(), 0.14, 0.65)
        ids = [int(i) for i in ids if min(xywh[i, 2:]) >= 3][:8]
        if not ids or scores[ids[0]] < 0.23:
            return None
        boxes = boxes[ids]
        images = [rgb[y:b, x:r] for x, y, r, b in boxes.astype(int)]
        if reference is None and label != prompt:
            keep = [i for i, crop in enumerate(images) if not clothing_conflict(target, crop)]
            if not keep:
                return None
            images = [images[i] for i in keep]
            ids = [ids[i] for i in keep]
            boxes = boxes[keep]
        phrases = [f"a photo of a {query.target}.", query.target]
        if prompt != target:
            phrases.extend([f"a photo of a {prompt}.", prompt])
        packed = self.crops(
            images=images,
            text=phrases,
            padding="max_length",
            truncation=True,
            return_tensors="pt",
        ).to(self.device)
        result = self.matcher(**packed)
        # A close-up may not contain a fleeting action. Score both descriptions
        # in one batch and leave the exact instruction to the visual reviewer.
        evidence = result.logits_per_image.float().cpu().numpy()
        logits = evidence.reshape(len(images), -1, 2).mean(axis=2).max(axis=1)
        vectors = result.image_embeds.float().cpu().numpy()
        similarity = None if reference is None else vectors @ reference
        choice = choose(boxes, scores[ids], logits, query.pick, similarity)
        if choice is None:
            return None
        extent = subject_extent(query.target, boxes, scores[ids], choice)
        if alternatives is not None:
            # Normalized coordinates only. Keep plausible, separate instances
            # available to the Code Agent without exposing pixel data in logs.
            order = [extent] + [k for k in range(len(boxes)) if k != extent]
            for k in order:
                if k != extent and (scores[ids[k]] < 0.18 or logits[k] < -10):
                    continue
                x, y, r, b = boxes[k]
                rect = [float(x / w), float(y / h), float(r / w), float(b / h)]
                if any(
                    a[0] < (rect[0] + rect[2]) / 2 < a[2] and a[1] < (rect[1] + rect[3]) / 2 < a[3]
                    for a in alternatives
                ):
                    continue
                alternatives.append([round(v, 6) for v in rect])
                if len(alternatives) >= 4:
                    break
        return boxes[extent].tolist(), vectors[extent].copy()


class VideoMasks:
    def __init__(self, root: Path, device: str):
        self.device = device
        self.dtype = torch.bfloat16 if device == "cuda" and torch.cuda.is_bf16_supported() else None
        sam = root / "sam2.1-hiera-tiny"
        dino = root / "grounding-dino-tiny"
        siglip = root / "siglip-base-patch16-224"
        self.appearance = PatchEncoder(root / "dinov2-small", device)
        self.processor = Sam2VideoProcessor.from_pretrained(sam, local_files_only=True)
        self.model = Sam2VideoModel.from_pretrained(sam, local_files_only=True).to(device).eval()
        self.detector = Detector(
            AutoProcessor.from_pretrained(dino, local_files_only=True),
            AutoModelForZeroShotObjectDetection.from_pretrained(dino, local_files_only=True)
            .to(device)
            .eval(),
            device,
            SiglipModel.from_pretrained(siglip, local_files_only=True).to(device).eval(),
            AutoProcessor.from_pretrained(siglip, local_files_only=True),
        )

    def init(self, box, shape):
        session = self.processor.init_video_session(inference_device=self.device)
        self.processor.add_inputs_to_inference_session(
            inference_session=session,
            frame_idx=0,
            obj_ids=1,
            input_boxes=[[box]] if len(box) == 4 else None,
            input_points=[[[list(box)]]] if len(box) == 2 else None,
            input_labels=[[[1]]] if len(box) == 2 else None,
            original_size=shape,
        )
        return session

    def step(self, session, index, rgb):
        # Only the current image, recent memory and the initial conditioning frame
        # are read by the forward-only video path in transformers 5.4.
        with torch.autocast(self.device, enabled=self.dtype is not None, dtype=self.dtype):
            frame = self.processor(
                images=rgb, device=self.device, return_tensors="pt"
            ).pixel_values[0]
            prediction = self.model(inference_session=session, frame=frame, frame_idx=index)
        session.processed_frames.pop(index)
        stale = (
            index
            - max(self.model.config.max_object_pointers_in_encoder, self.model.num_maskmem)
            - 2
        )
        session.output_dict_per_obj[0]["non_cond_frame_outputs"].pop(stale, None)
        session.frames_tracked_per_obj[0].pop(stale, None)
        logits = prediction.pred_masks[0, 0].float().cpu().numpy()
        if logits.max() <= 0:
            return np.zeros(rgb.shape[:2], np.uint8)
        field = cv2.resize(logits, (rgb.shape[1], rgb.shape[0]), interpolation=cv2.INTER_LINEAR)
        # Keep the sub-pixel contour rather than interpolating a thresholded binary mask.
        return (255 * np.clip(0.5 + field * 0.38, 0, 1)).round().astype(np.uint8)

    def earlier_masks(self, history, box, rgb, target, stopped):
        """A separate SAM memory walks back to the entry; it cannot affect forward identity."""
        if not history:
            return []
        session = self.init(box, rgb.shape[:2])
        last = self.step(session, 0, rgb)
        found = []
        for index, earlier in enumerate(reversed(history), 1):
            if stopped():
                raise InterruptedError
            current = self.step(session, index, earlier)
            if not same_entry(last, current, earlier, target):
                break
            found.append(current)
            last = current
        return found[::-1]

    @torch.inference_mode()
    def run(self, source: Path, output: Path, spec: Selection, stopped):
        reader = cv2.VideoCapture(str(source))
        writer = None
        session = None
        start = 0
        first = None
        visible = lost = longest = 0
        gaps = []
        review = IdentityReview(self, spec)
        alternatives = []
        history = deque()
        lookback = 0
        backfilled = 0
        reference = None
        searches = 0
        k = spec.pad * 2 + 1
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
        try:
            for i in range(spec.frames):
                if stopped():
                    raise InterruptedError
                ok, bgr = reader.read()
                if not ok:
                    raise ValueError("Tracking input ended early")
                h, w = bgr.shape[:2]
                if not writer:
                    if max(h, w) > 1024 or min(h, w) < 2 or (w | h) & 1:
                        raise ValueError("Invalid tracking dimensions")
                    if spec.target and detection_label(grounding_phrase(spec.target)) == "person":
                        lookback = entry_history(spec.fps, h, w)
                    writer = cv2.VideoWriter(
                        str(output),
                        cv2.VideoWriter_fourcc(*"FFV1"),
                        spec.fps,
                        (w, h),
                        isColor=False,
                    )
                    if not writer.isOpened():
                        raise ValueError("FFV1 encoder unavailable")
                rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
                if session is None and i % max(1, round(spec.fps / 4)) == 0:
                    searches += 1
                    anchor = self.detector.locate(rgb, spec, None, alternatives)
                    if anchor is not None:
                        box, reference = anchor
                        earlier = self.earlier_masks(history, box, rgb, spec.target, stopped)
                        backfilled = len(earlier)
                        if history:
                            blank = np.zeros((h, w), np.uint8)
                            for _ in range(len(history) - backfilled):
                                writer.write(blank)
                            history.clear()
                        lost = longest = i - backfilled
                        if earlier:
                            first = lost
                            if lost:
                                gaps.append([1, lost])
                            lost = 0
                            for previous in earlier:
                                writer.write(cv2.dilate(previous, kernel) if spec.pad else previous)
                            visible += backfilled
                            earlier.clear()
                        session = self.init(box, (h, w))
                        start = i
                if session is None:
                    if len(history) >= lookback:
                        writer.write(np.zeros((h, w), np.uint8))
                        if history:
                            history.popleft()
                    if lookback:
                        history.append(rgb)
                    continue
                mask = self.step(session, i - start, rgb)
                mask = review.review(i, rgb, mask, reference, lost)
                if cv2.countNonZero((mask >= 128).astype(np.uint8)) >= 6:
                    if first is None:
                        first = i
                    if lost and len(gaps) < 8:
                        gaps.append([i - lost + 1, i])
                    if spec.pad:
                        mask = cv2.dilate(mask, kernel)
                    visible += 1
                    lost = 0
                else:
                    mask.fill(0)
                    lost += 1
                    longest = max(longest, lost)
                writer.write(mask)
            if reader.read()[0]:
                raise ValueError("Tracking input has additional frames")
            if not visible:
                raise ValueError("No matching object. Supply a clearer description or start box.")
            if lost and len(gaps) < 8:
                gaps.append([spec.frames - lost + 1, spec.frames])
            return dict(
                frames=spec.frames,
                visible=visible,
                first=first + 1,
                backfilled_frames=backfilled,
                longest_gap=longest,
                gaps=gaps,
                model="sam2.1-hiera-tiny",
                selection="box" if spec.box else "grounding-dino-tiny+siglip",
                searches=searches + review.searches,
                recoveries=len(review.recovered),
                reacquired=review.recovered[:12],
                recovered_frames=review.used_frames,
                identity=review.report(),
                candidates=alternatives if start == 0 and len(alternatives) > 1 else [],
            )
        finally:
            reader.release()
            if writer is not None:
                writer.release()
