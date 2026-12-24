"""Read-only MCP views. Bind one reviewed file at startup; model inputs are times, not paths."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import cv2
import numpy as np
from camcat.domain.project import StrictModel
from mcp.server.fastmcp import FastMCP, Image

from videostudio import critic
from videostudio.critic_scan import excerpt
from videostudio.mcp_utils import READ, tool_errors


class Receipt(StrictModel):
    memory: Path
    duration: float
    overview: str
    scenes: int
    replays: int
    pending: int
    stats: critic.Stats


def compact(card: critic.Card) -> dict[str, Any]:
    return dict(
        start=card.start,
        end=card.end,
        level=card.level,
        summary=card.note.summary,
        issue=card.note.issue,
        focus=round(card.center, 2),
        cuts=card.cuts[:12],
        captions=card.captions[:120],
        audio=card.audio,
    )


def sheet(frames: list[np.ndarray]) -> Image:
    """Twelve samples in reading order, three per row."""
    grid = np.vstack([np.hstack(frames[i : i + 3]) for i in range(0, len(frames), 3)])
    success, data = cv2.imencode(".jpg", grid, [cv2.IMWRITE_JPEG_QUALITY, 85])
    if not success:
        raise ValueError("无法生成回看图。")
    return Image(data=data.tobytes(), format="jpeg")


def server(video: Path, directory: Path) -> FastMCP:
    film = critic.Film.model_validate_json((directory / "memory.json").read_bytes())

    def current() -> None:
        if film.stamp != critic.stamp(video) or film.version != critic.VERSION:
            raise ValueError("审片记录与视频不匹配，请先更新审片。")

    current()
    tools = FastMCP("videostudio-review", log_level="WARNING")

    @tools.tool(annotations=READ)
    def get_review_timeline(level: int = 0, offset: int = 0, limit: int = 6) -> dict[str, Any]:
        """Page through 30s windows at level 0, 5min chapters at 1 or coarser levels."""
        with tool_errors():
            current()
            if offset < 0 or not 1 <= limit <= 8 or level < 0:
                raise ValueError("分页范围无效。")
            cards = film.scenes if not level else [c for c in film.parents if c.level == level]
            return dict(
                duration=film.duration,
                overview=film.overview,
                count=len(cards),
                cards=[compact(c) for c in cards[offset : offset + limit]],
                findings=[f.model_dump() for f in film.findings],
                pending=len(film.pending),
                leads=[
                    f.model_dump()
                    for f in film.pending
                    if any(
                        card.start <= sum(f.windows[-1]) / 2 < card.end
                        for card in cards[offset : offset + limit]
                    )
                ][:8],
            )

    @tools.tool(annotations=READ)
    def search_memory(query: str) -> list[dict[str, Any]]:
        """Look up a subject in scene descriptions and captions. Returns up to five intervals."""
        with tool_errors():
            current()
            return [compact(c) for c in critic.search_memory(film.scenes, query)]

    @tools.tool(annotations=READ, structured_output=False)
    def get_video_clip(center: float, seconds: float = 6) -> Image:
        """Inspect 12 ordered samples around an absolute second, left to right, top to bottom."""
        with tool_errors():
            current()
            return sheet(critic.get_video_clip(video, excerpt(center, seconds, film.duration)))

    @tools.tool(annotations=READ, structured_output=False)
    def compare_clips(first: float, second: float, seconds: float = 6) -> Image:
        """Compare 12 matched samples. At each time first is above second. Use absolute seconds."""
        with tool_errors():
            current()
            a, b = (excerpt(t, seconds, film.duration) for t in (first, second))
            return sheet(critic.compare_clips(video, a, b))

    return tools
