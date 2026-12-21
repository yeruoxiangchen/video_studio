"""Explicit instructions for reviewing an existing cut without expanding edit scope."""

from __future__ import annotations

import re
from dataclasses import dataclass

from camcat.agent.scoped_edit import _explicit_positions
from camcat.agent.visual_edit import VisualRequirement, explicit_visual_requirement


@dataclass(frozen=True)
class ReviewRequest:
    repair: bool
    target: VisualRequirement | None = None


def review_request(instruction: str) -> ReviewRequest | None:
    """Only consume a complete review request. Leave mixed edits to the planner."""
    text = instruction.strip().rstrip("。.!！")
    text = re.sub(r"[，,]?\s*(?:然后|并且|再|并)?(?:不要|不用|不)?导出(?:视频|成片)?$", "", text)
    match = re.fullmatch(
        r"(?:请|帮我)?(只)?(?:检查|复检|审查|审看)(?:一下)?成片"
        r"(?:[，,]?\s*(?:然后|并且|再|并)?(不要|不用|不)?((?:自动)?修复))?"
        r"(?:[，,]\s*(.+))?",
        text,
    )
    if not match:
        return None
    only, negative, repair, requirement = match.groups()
    correct = bool(repair and not negative and not only)
    if not requirement:
        return ReviewRequest(correct)
    if re.search(r"[,，。；;！!？?]", requirement):
        return None
    target = explicit_visual_requirement(requirement)
    if not target:
        shot = re.fullmatch(
            r"(第\s*(?:[1-9]\d{0,3}|[一二两三四五六七八九十]+)\s*个?\s*(?:镜头|画面))"
            r"\s*(?:必须|务必|需要|要)\s*((?:能|清楚|清晰地|明显)*(?:看到|看见|拍到|出现|展示|呈现).{1,380})",
            requirement,
        )
        if not shot:
            return None
        positions = _explicit_positions(shot[1], last=0, picture=True)
        if len(positions) != 1:
            return None
        target = VisualRequirement(shot=positions.pop(), description=shot[2])
    return ReviewRequest(correct, target)
