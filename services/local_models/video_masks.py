"""Local Grounding DINO selection and bounded, streaming SAM 2.1 propagation.

These models live outside the API/MLT environment. Network access is not used
for inference. Every clip has a new inference session and its own object ID.
"""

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

from .subject_choice import choose, subject_extent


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

    def locate(self, rgb, query: Selection, reference):
        h, w = rgb.shape[:2]
        if query.box:
            return [c * s for c, s in zip(query.box, (w, h, w, h), strict=True)], None
        inputs = self.processor(
            images=rgb, text=query.target.strip().lower().rstrip(".") + ".", return_tensors="pt"
        ).to(self.device)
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
        packed = self.crops(
            images=images,
            text=[f"a photo of a {query.target}.", query.target],
            padding="max_length",
            truncation=True,
            return_tensors="pt",
        ).to(self.device)
        result = self.matcher(**packed)
        logits = result.logits_per_image.float().cpu().numpy().mean(axis=1)
        vectors = result.image_embeds.float().cpu().numpy()
        similarity = None if reference is None else vectors @ reference
        choice = choose(boxes, scores[ids], logits, query.pick, similarity)
        if choice is None:
            return None
        extent = subject_extent(query.target, boxes, scores[ids], choice)
        return boxes[extent].tolist(), vectors[extent].copy()


class VideoMasks:
    def __init__(self, root: Path, device: str):
        self.device = device
        self.dtype = torch.bfloat16 if device == "cuda" and torch.cuda.is_bf16_supported() else None
        sam = root / "sam2.1-hiera-tiny"
        dino = root / "grounding-dino-tiny"
        siglip = root / "siglip-base-patch16-224"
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
            input_boxes=[[box]],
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

    @torch.inference_mode()
    def run(self, source: Path, output: Path, spec: Selection, stopped):
        reader = cv2.VideoCapture(str(source))
        writer = None
        session = None
        start = 0
        first = None
        visible = lost = longest = 0
        gaps = []
        recovery = []
        reference = None
        alternate = None
        alternate_start = 0
        recovered_frames = 0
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
                    anchor = self.detector.locate(rgb, spec, None)
                    if anchor is not None:
                        box, reference = anchor
                        session = self.init(box, (h, w))
                        start = i
                mask = (
                    self.step(session, i - start, rgb)
                    if session is not None
                    else np.zeros((h, w), np.uint8)
                )
                # Never overwrite the first object's memory with a speculative
                # re-detection. Keep a separate bridge only while SAM reports
                # absence. The original identity takes priority when it returns.
                if alternate is not None:
                    if mask.max() >= 128:
                        alternate = None
                    else:
                        mask = self.step(alternate, i - alternate_start, rgb)
                        if mask.max() < 128:
                            alternate = None
                retry = max(2, round(spec.fps * 0.6))
                if reference is not None and (lost + 1) % retry == 0 and mask.max() < 128:
                    # Let SAM recover on its own first. After a longer absence,
                    # a new instance must also resemble the original crop.
                    searches += 1
                    match = self.detector.locate(rgb, spec, reference)
                    if match is not None:
                        fresh = self.init(match[0], (h, w))
                        candidate = self.step(fresh, 0, rgb)
                        if np.count_nonzero(candidate >= 128) >= 6:
                            alternate, alternate_start, mask = fresh, i, candidate
                            recovery.append(i + 1)
                if cv2.countNonZero((mask >= 128).astype(np.uint8)) >= 6:
                    if alternate is not None:
                        recovered_frames += 1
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
                longest_gap=longest,
                gaps=gaps,
                model="sam2.1-hiera-tiny",
                selection="box" if spec.box else "grounding-dino-tiny+siglip",
                searches=searches,
                recoveries=len(recovery),
                reacquired=recovery[:12],
                recovered_frames=recovered_frames,
            )
        finally:
            reader.release()
            if writer is not None:
                writer.release()
