"""Real, configured VLM and FFmpeg. Give two films with one repeated section removed."""

import os
from pathlib import Path

import pytest
from videostudio.critic import review
from videostudio.critic_tools import server

pytestmark = [pytest.mark.integration, pytest.mark.external]


@pytest.mark.skipif(not os.getenv("VIDEOSTUDIO_REVIEW_PAIR"), reason="requires a real edit pair")
def test_correcting_one_late_repeat_keeps_the_rest_of_the_memory(tmp_path: Path):
    from camcat.config import get_settings
    from camcat.services.providers import QwenVisualAnalysisClient

    client = QwenVisualAnalysisClient(get_settings())
    folder = Path(os.environ["VIDEOSTUDIO_REVIEW_PAIR"])
    brief = "Documentary montage. Avoid duplicate footage across sections."
    before = review(client, folder / "mixed.mp4", tmp_path, brief)
    assert before.matches and before.stats.peak_frames <= 12
    repeated = next(f for f in before.findings if f.issue == "repeat" and f.observed)
    assert repeated.tool == "compare_clips" and repeated.verdict.status == "confirmed"
    assert repeated.target[0] == before.matches[0].second
    video = folder / "fixed.mp4"
    after = review(client, video, tmp_path, brief)
    assert len(after.matches) < len(before.matches)
    assert after.stats.scene_calls == 1
    assert after.stats.parent_calls == max(c.level for c in after.parents)
    assert len(after.scenes) == len(before.scenes)
    assert sum(a.key != b.key for a, b in zip(before.scenes, after.scenes, strict=True)) == 1
    assert after.stats.peak_chars <= 6000
    assert not any(m in after.matches for m in before.matches[:1])
    assert review(client, video, tmp_path, brief).stats.calls == 0
    with pytest.raises(ValueError):
        server(folder / "mixed.mp4", tmp_path)
    recap = review(
        client,
        folder / "mixed.mp4",
        tmp_path,
        "This editing exercise requires one exact replay of the same action as a deliberate "
        "recap. Keep the repeated footage.",
    )
    assert recap.stats.scene_calls == len(recap.scenes)
    assert recap.findings[0].verdict.status == "intentional"


@pytest.mark.skipif(not os.getenv("VIDEOSTUDIO_REVIEW_PAIR"), reason="requires a real edit pair")
def test_code_agent_reviews_the_render_and_exposes_a_bounded_mcp_view(tmp_path: Path):
    import asyncio
    import sys

    from camcat.config import get_settings
    from camcat.domain.shotcut import Plan
    from camcat.services.object_store import ObjectStore
    from camcat.services.visual_edit_review import VisualEditReviewer
    from mcp import ClientSession, StdioServerParameters
    from mcp.client.stdio import stdio_client
    from videostudio.code_edit import Candidate
    from videostudio.code_run import Critique, screen
    from videostudio.critic import Film
    from videostudio.draft import local_session
    from videostudio.preview import Previews

    folder = Path(os.environ["VIDEOSTUDIO_REVIEW_PAIR"])
    snapshot = local_session(folder, ["mixed.mp4"])
    preview = Previews(tmp_path, None, {"video-1": folder / "mixed.mp4"}, None, None)
    cut = Candidate(snapshot.state, [], Plan(actions=[]))
    report = screen(
        snapshot,
        cut,
        preview,
        VisualEditReviewer(get_settings(), object_store=ObjectStore(get_settings())),
        "食谱演示，检查是否意外重复使用同一段画面。",
        1,
    )
    assert isinstance(report, Critique)
    memory = tmp_path / "critic"
    film = Film.model_validate_json((memory / "memory.json").read_bytes())
    assert len(film.scenes) >= 2
    assert film.matches
    video = tmp_path / "pass-0" / "cut.mp4"
    pair = film.matches[0]

    async def inspect() -> None:
        params = StdioServerParameters(
            command=sys.executable,
            args=[
                "-B",
                "-m",
                "videostudio.cli",
                "review-serve",
                "--video",
                str(video),
                "--memory",
                str(memory),
            ],
            env={
                key: os.environ[key]
                for key in ("PATH", "PYTHONPATH", "TMPDIR")
                if key in os.environ
            },
        )
        async with stdio_client(params) as streams, ClientSession(*streams) as client:
            await client.initialize()
            tools = (await client.list_tools()).tools
            assert len(tools) == 4 and all(t.annotations.readOnlyHint for t in tools)
            page = await client.call_tool("get_review_timeline", {"limit": 1})
            assert len(page.structuredContent["cards"]) == 1
            result = await client.call_tool(
                "search_memory", {"query": film.scenes[0].note.summary[:5]}
            )
            assert result.content and not result.isError
            single = await client.call_tool("get_video_clip", {"center": pair.first})
            assert single.content[0].type == "image"
            both = await client.call_tool(
                "compare_clips", {"first": pair.first, "second": pair.second}
            )
            assert both.content[0].type == "image"
            invalid = await client.call_tool("get_video_clip", {"center": film.duration + 1})
            assert invalid.isError
            video.touch()
            stale = await client.call_tool("get_review_timeline", {})
            assert stale.isError

    asyncio.run(inspect())
