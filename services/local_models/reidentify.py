"""Verify a streaming mask and try an isolated re-prompt before accepting a switch."""

from typing import TYPE_CHECKING

import cv2
import numpy as np
import torch
from transformers import AutoModel

from .identity import Incumbent, Signature, allow_switch, decide

if TYPE_CHECKING:
    from .video_masks import Selection, VideoMasks


class PatchEncoder:
    def __init__(self, folder, device):
        self.net = AutoModel.from_pretrained(folder, local_files_only=True).to(device).eval()
        self.mean = torch.tensor([0.485, 0.456, 0.406], device=device)
        self.std = torch.tensor([0.229, 0.224, 0.225], device=device)

    def __call__(self, rgb):
        # 36 x 26 tokens at stride 14. Keep the entire canvas including its edges.
        image = torch.as_tensor(cv2.resize(rgb, (504, 364)), device=self.mean.device)
        values = ((image.float() / 255 - self.mean) / self.std).permute(2, 0, 1).unsqueeze(0)
        patches = self.net(pixel_values=values).last_hidden_state[0, 1:]
        return torch.nn.functional.normalize(patches, dim=-1).reshape(26, 36, -1).cpu().numpy()

    def crops(self, rgb, *masks):
        crops = []
        for mask in masks:
            x, y, w, h = cv2.boundingRect((mask >= 128).astype(np.uint8))
            dx, dy = round(w * 0.10), round(h * 0.10)
            tile = rgb[max(0, y - dy) : y + h + dy, max(0, x - dx) : x + w + dx]
            crops.append(cv2.resize(tile, (224, 224)))
        images = torch.as_tensor(np.stack(crops), device=self.mean.device)
        values = ((images.float() / 255 - self.mean) / self.std).permute(0, 3, 1, 2)
        vectors = self.net(pixel_values=values).last_hidden_state[:, 0]
        return torch.nn.functional.normalize(vectors, dim=-1).cpu().numpy()


def visible(mask):
    return np.count_nonzero(mask >= 128) >= 6


class IdentityReview:
    def __init__(self, runner: "VideoMasks", spec: "Selection"):
        self.runner = runner
        self.spec = spec
        self.signature = None
        self.incumbent = Incumbent()
        self.suppressed = 0
        self.portrait = None
        self.secondary = None
        self.started = 0
        self.checks = 0
        self.flagged = 0
        self.rejected = 0
        self.replaced = 0
        self.recovered = []
        self.recoveries = 0
        self.events = []
        self.used_frames = 0
        self.searches = 0
        self.last_check = -1
        self.weak_streak = 0

    def report(self):
        return dict(
            model="dinov2-small",
            suppressed_frames=self.suppressed,
            checks=self.checks,
            suspect_checks=self.flagged,
            reacquisitions=self.recoveries,
            rejected=self.rejected,
            switches=self.replaced,
            events=self.events,
        )

    def record(self, i, action, before, after):
        if len(self.events) == 12 and action != "review":
            for j, event in enumerate(self.events):
                if event["action"] == "review":
                    self.events.pop(j)
                    break
        if len(self.events) < 12:
            self.events.append(
                dict(
                    frame=i + 1,
                    action=action,
                    before=round(before.support, 3) if before else None,
                    after=round(after.support, 3) if after else None,
                )
            )

    def confirms(self, current, rgb, mask, candidate):
        old, new = self.runner.appearance.crops(rgb, mask, candidate) @ self.portrait
        ratio = np.count_nonzero(candidate >= 128) / np.count_nonzero(mask >= 128)
        return allow_switch(current, old, new, ratio)

    def accept(self, mask):
        self.used_frames += 1
        return mask

    def review(self, i, rgb, mask, reference, lost):
        has = visible(mask)
        if self.signature is None:
            if has:
                self.signature = Signature.capture(self.runner.appearance(rgb), mask)
                self.portrait = self.runner.appearance.crops(rgb, mask)[0]
                self.last_check = i
            return mask

        # A reappearance and an active replacement always get checked, even
        # between regular samples. Keep both SAM memories private to this shot.
        if (
            self.secondary is None
            and not self.incumbent.rejected
            and not lost
            and has
            and i - self.last_check < max(1, round(self.spec.fps * 0.36))
        ):
            return mask
        if (
            not has
            and self.secondary is None
            and lost
            and lost % max(1, round(self.spec.fps * 0.30)) != 0
        ):
            return mask
        self.last_check = i
        self.checks += 1
        grid = self.runner.appearance(rgb)
        evidence = self.signature.compare(grid, mask)
        current = evidence if has else None
        usable = self.incumbent.usable(current)
        if usable and not current.weak:
            self.weak_streak = 0
            self.secondary = None
            return mask
        self.weak_streak = self.weak_streak + 1 if has else 0
        if has:
            self.flagged += 1

        if self.secondary is not None:
            backup = self.runner.step(self.secondary, i - self.started, rgb)
            if visible(backup):
                other = self.signature.compare(grid, backup)
                if not other.weak and (
                    not has
                    or (not usable and other.convincing)
                    or (
                        decide(current, other) == "replace"
                        and self.confirms(current, rgb, mask, backup)
                    )
                ):
                    return self.accept(backup)
            self.secondary = None

        # The feature peak is an automatically proposed point, not a mask.
        # Have SAM segment it, then score the *whole* result independently.
        if not has or self.weak_streak >= 2:
            seed = evidence.point
            if (
                seed is None
                and reference is not None
                and not has
                and lost >= max(1, round(self.spec.fps * 0.3))
            ):
                self.searches += 1
                match = self.runner.detector.locate(rgb, self.spec, reference)
                seed = match[0] if match is not None else None
            if seed is not None:
                fresh = self.runner.init(seed, rgb.shape[:2])
                candidate = self.runner.step(fresh, 0, rgb)
                after = self.signature.compare(grid, candidate) if visible(candidate) else None
                action = decide(current, after)
                if (
                    action == "recover"
                    and self.runner.appearance.crops(rgb, candidate)[0] @ self.portrait >= 0.40
                ) or (action == "replace" and self.confirms(current, rgb, mask, candidate)):
                    self.secondary, self.started = fresh, i
                    self.recovered.append(i + 1)
                    self.replaced += int(action == "replace")
                    if action == "replace":
                        self.incumbent.rejected = True
                    self.recoveries += int(action == "recover")
                    self.record(i, action, current, after)
                    return self.accept(candidate)
                self.rejected += 1
        if has and self.weak_streak == 2:
            self.record(i, "review", current, None)
        if has and not usable:
            self.suppressed += 1
            return np.zeros_like(mask)
        return mask
