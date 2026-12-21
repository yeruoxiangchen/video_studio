"""Tools for one local branch. Filesystem roots and write capabilities come from the CLI."""

from __future__ import annotations

import asyncio
from pathlib import Path
from typing import Any, Protocol

from camcat.agent.visual_edit import primary_segments
from camcat.domain.commands import DomainEditCommand
from camcat.resolve.context import ResolveError
from camcat.resolve.stage import local_media
from camcat.schemas import EditingSessionResponse
from camcat.timeline.frames import us_to_frame
from mcp.server.fastmcp import FastMCP, Image

from videostudio import edit
from videostudio.draft import Draft, EditReceipt, shot_at
from videostudio.local_models import local_key
from videostudio.mcp_utils import READ, WRITE, jpeg, tool_errors
from videostudio.output import VideoReceipt, render


def describe(session: EditingSessionResponse, first_shot: int) -> dict[str, Any]:
    shot_at(session, first_shot)
    clips = primary_segments(session.state)
    canvas = session.state.canvas
    end = clips[-1].timeline_start_us + clips[-1].timeline_duration_us
    subs = [item for t in session.state.timeline.tracks if t.type == "text" for item in t.segments]
    return {
        "base_version": session.state_version,
        "shot_count": len(clips),
        "duration_s": end / 1e6,
        "frames": us_to_frame(end, canvas.fps_num, canvas.fps_den),
        "fps_num": canvas.fps_num,
        "fps_den": canvas.fps_den,
        "shots": [
            {
                "shot": i,
                "start_s": s.timeline_start_us / 1e6,
                "duration_s": s.timeline_duration_us / 1e6,
                "source_id": s.source_id,
                "source_start_s": s.source_start_us / 1e6,
                "speed": s.speed,
            }
            for i, s in enumerate(clips[first_shot - 1 : first_shot + 23], start=first_shot)
        ],
        "subtitle_count": len(subs),
        "subtitles": [
            {"start_s": s.start_us / 1e6, "end_s": (s.start_us + s.duration_us) / 1e6}
            for s in subs[:32]
        ],
        "transition_count": len(session.state.timeline.transitions),
    }


def search(session: EditingSessionResponse, query: str, limit: int) -> dict[str, Any]:
    if not 1 <= limit <= 24 or len(query) > 256:
        raise ResolveError("invalid_query", "查询过长或返回数量超出范围。")
    terms = query.casefold().split()
    shots = primary_segments(session.state)
    rows = []
    for source in session.state.sources:
        if source.origin == "generated_audio":
            continue
        matches = [
            (i, clip) for i, clip in enumerate(shots, 1) if clip.source_id == source.source_id
        ]
        if not matches and any(
            s.source_id == source.source_id
            for t in session.state.timeline.tracks
            if t.type == "audio"
            for s in t.segments
        ):
            continue
        words = [source.source_id, *(clip.reason for _, clip in matches)]
        for key in ("title", "caption", "description", "tags", "event_type"):
            value = source.metadata.get(key)
            if isinstance(value, str):
                words.append(value)
            elif isinstance(value, list):
                words.extend(v for v in value if isinstance(v, str))
        haystack = " ".join(words).casefold()
        if all(term in haystack for term in terms):
            rows.append({"source_id": source.source_id, "shots": [i for i, _ in matches][:24]})
            if len(rows) == limit:
                break
    return {"base_version": session.state_version, "clips": rows}


class TimelineEditor(Protocol):
    def current(self, version: int | None = None) -> EditingSessionResponse: ...

    def commit(
        self, session: EditingSessionResponse, action: str, commands: list[DomainEditCommand]
    ) -> EditReceipt: ...


def register_edit_tools(server: FastMCP, draft: TimelineEditor) -> None:
    """Use identical edit contracts for the CLI and the authenticated graph session."""

    @server.tool(annotations=WRITE)
    def cut_clip(base_version: int, shot: int, start_s: float, end_s: float) -> EditReceipt:
        """Keep [start_s,end_s) within this shot. Later shots move up; subtitle times stay."""
        with tool_errors():
            session = draft.current(base_version)
            return draft.commit(session, "cut_clip", [edit.trim(session, shot, start_s, end_s)])

    @server.tool(annotations=WRITE)
    def replace_clip(
        base_version: int, shot: int, source_id: str, source_start_s: float = 0
    ) -> EditReceipt:
        """Replace from a local source time, keeping duration and speed."""
        with tool_errors():
            session = draft.current(base_version)
            return draft.commit(
                session,
                "replace_clip",
                [edit.replace(session, shot, source_id, source_start_s)],
            )

    @server.tool(annotations=WRITE)
    def add_transition(base_version: int, after_shot: int, duration_s: float) -> EditReceipt:
        """Dissolve into the next shot. Both sources need spare frames around the cut."""
        with tool_errors():
            session = draft.current(base_version)
            return draft.commit(
                session, "add_transition", [edit.transition(session, after_shot, duration_s)]
            )

    @server.tool(annotations=WRITE)
    def add_subtitle(base_version: int, text: str, start_s: float, end_s: float) -> EditReceipt:
        """Insert a subtitle in a free timeline interval measured in absolute seconds."""
        with tool_errors():
            session = draft.current(base_version)
            return draft.commit(
                session, "add_subtitle", edit.subtitle(session, text, start_s, end_s)
            )


def build_server(
    session_file: Path,
    root: Path,
    workspace: Path | None,
    output_dir: Path | None,
    *,
    visual: bool = False,
) -> FastMCP:
    draft = Draft(session_file, root, workspace)
    draft.current()
    key = local_key("VIDEOSTUDIO_EMBEDDING_API_KEY") if visual else None
    server = FastMCP(
        "videostudio",
        instructions=(
            "Read get_timeline first. Shots start at 1. Times are seconds. "
            "Use each edit's returned base_version for the next action. Only render on request."
        ),
        log_level="WARNING",
    )

    @server.tool(annotations=READ)
    def get_timeline(first_shot: int = 1) -> dict[str, Any]:
        """Read the latest version, shot numbers, durations and caption intervals in seconds."""
        with tool_errors():
            return describe(draft.current(), first_shot)

    @server.tool(annotations=READ, structured_output=False)
    async def get_shot_frame(shot: int) -> Image:
        """View a JPEG from the middle of the current source cut, before effects and subtitles."""
        with tool_errors():
            session = draft.current()
            clip = shot_at(session, shot)
            source = next(s for s in session.state.sources if s.source_id == clip.source_id)
            file = local_media(draft.root, source.storage_key)
            time = clip.source_start_us + clip.source_duration_us // 2
            return Image(data=await asyncio.to_thread(jpeg, file, time), format="jpeg")

    @server.tool(annotations=READ)
    async def search_clips(
        query: str = "", limit: int = 12, reference_shot: int | None = None, first_shot: int = 1
    ) -> dict[str, Any]:
        """List sources or find matches via local metadata, or visual similarity when enabled."""
        with tool_errors():
            session = draft.current()
            if key and (query.strip() or reference_shot is not None):
                from videostudio.visual import visual_search

                return await asyncio.to_thread(
                    visual_search,
                    session,
                    draft.root,
                    key,
                    query,
                    reference_shot,
                    first_shot,
                    limit,
                )
            if reference_shot is not None:
                raise ResolveError(
                    "visual_search_disabled", "请用 --visual-search 启用参考画面搜索。"
                )
            return search(session, query, limit)

    if workspace is not None:
        register_edit_tools(server, draft)

    if output_dir is not None:

        @server.tool(annotations=WRITE)
        async def render_video(base_version: int) -> VideoReceipt:
            """Render the selected version to a new MP4 with burned captions and optional SRT."""
            with tool_errors():
                return await asyncio.to_thread(render, draft, base_version, output_dir)

    return server
