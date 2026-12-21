"""Exercise the real SDK over request-local streams, with no Resolve or JSON draft."""

import json
import os
from pathlib import Path

import pytest
from camcat.agent.errors import AgentInputError
from camcat.domain.reducer import reduce_commands
from test_resolve_export_real import example_session

pytestmark = [
    pytest.mark.integration,
    pytest.mark.skipif(not os.getenv("CAMCAT_RESOLVE_TEST_MEDIA"), reason="needs licensed media"),
]


def test_mcp_batch_replays_as_one_patch_without_leaking_source_urls():
    from camcat.agent.trace import capture_tools
    from videostudio.live import execute_edits

    session = example_session(Path(os.environ["CAMCAT_RESOLVE_TEST_MEDIA"]))
    original = session.model_dump_json()
    with capture_tools() as trace:
        commands = execute_edits(
            session,
            [
                {"tool": "cut_clip", "shot": 1, "start_s": 0.1, "end_s": 1.4},
                {"tool": "add_subtitle", "text": "花开", "start_s": 0, "end_s": 0.3},
            ],
        )
    edited = reduce_commands(session.state, commands).project
    assert edited.timeline.tracks[0].segments[0].source_start_us == 3_300_000
    assert edited.timeline.tracks[2].segments[0].text == "花开"
    assert [call["tool"] for call in trace] == ["get_timeline", "cut_clip", "add_subtitle"]
    assert all(call["status"] == "completed" for call in trace)
    assert session.model_dump_json() == original
    assert "private-url" not in json.dumps(trace)
    assert "花开" not in json.dumps(trace, ensure_ascii=False)


def test_mcp_second_step_failure_leaves_original_intact():
    from camcat.agent.trace import capture_tools
    from videostudio.live import execute_edits

    session = example_session(Path(os.environ["CAMCAT_RESOLVE_TEST_MEDIA"]))
    original = session.model_dump_json()
    with capture_tools() as trace, pytest.raises(AgentInputError):
        execute_edits(
            session,
            [
                {"tool": "cut_clip", "shot": 1, "start_s": 0.1, "end_s": 1.4},
                {"tool": "add_subtitle", "text": "冲突", "start_s": 0.5, "end_s": 1},
            ],
        )
    assert session.model_dump_json() == original
    assert trace[-1]["status"] == "failed"
    assert trace[-1]["tool"] == "add_subtitle"


@pytest.mark.parametrize(
    "action",
    [
        {"tool": "render_video"},
        {"tool": "cut_clip", "shot": 1, "start_s": 0, "end_s": 1, "base_version": 3},
        {"tool": "replace_clip", "shot": 1, "source_id": "/tmp/other-video.mp4"},
    ],
)
def test_mcp_rejects_unauthorized_arguments(action):
    from videostudio.live import execute_edits

    session = example_session(Path(os.environ["CAMCAT_RESOLVE_TEST_MEDIA"]))
    with pytest.raises(AgentInputError):
        execute_edits(session, [action])


@pytest.mark.external
@pytest.mark.skipif(not os.getenv("VIDEOSTUDIO_TEST_PLANNER"), reason="needs real Qwen")
def test_graph_plans_tools_from_live_catalog():
    from camcat.agent.graph import CamCatGraph, CamCatState
    from camcat.config import get_settings
    from camcat.services.providers import QwenChatClient

    session = example_session(Path(os.environ["CAMCAT_RESOLVE_TEST_MEDIA"]))
    settings = get_settings()
    graph = CamCatGraph(
        llm=QwenChatClient(settings),
        retrieval=None,
        videostudio_mcp_enabled=True,
    )
    state = CamCatState(
        mode="edit",
        session_id=str(session.editing_session_id),
        base_version=session.state_version,
        current_document=session.state.model_dump(mode="json", by_alias=True),
        query_text="把第1个镜头裁剪到0.1秒至1.4秒，再在0到0.3秒添加字幕「花开」。",
    )
    first = next(s for s in graph.stream(state) if s.get("node_trace"))
    assert first["node_trace"][0]["node_name"] == "videostudio"
    assert [c["tool"] for c in first["node_trace"][0]["mcp_calls"]] == [
        "get_timeline",
        "cut_clip",
        "add_subtitle",
    ]
    assert first["simulated_document"]["timeline"]["tracks"][2]["segments"][0]["text"] == "花开"
    assert "persisted_version" not in first


@pytest.mark.external
@pytest.mark.skipif(not os.getenv("VIDEOSTUDIO_TEST_STORE"), reason="needs isolated MinIO")
def test_generation_tool_creates_real_media_and_returns_only_the_session_source(tmp_path):
    from uuid import uuid4

    from camcat.agent.trace import capture_tools
    from camcat.config import get_settings
    from camcat.media.ffmpeg import probe
    from camcat.media.orbit import OrbitMotion
    from camcat.services.object_store import ObjectStore
    from camcat.services.video_generation import VideoGenerationService
    from videostudio.delivery import generate_source

    settings = get_settings()
    store = ObjectStore(settings)
    service = VideoGenerationService(settings, object_store=store)
    session_id = str(uuid4())
    with capture_tools() as trace:
        source = generate_source(
            service.orbit_illustration,
            base_version=1,
            session_id=session_id,
            scope="orbit",
            duration_us=1_000_000,
            portrait=False,
            attempt=1,
            motion=OrbitMotion(star="sun", planet="mars", direction="clockwise", sweep_degrees=100),
        )
    assert source.origin == "generated_video"
    assert session_id in source.storage_key
    try:
        store.download_file(source.storage_key, tmp_path / "generated.mp4")
        assert probe(tmp_path / "generated.mp4").video_duration >= 1.0
        assert [call["tool"] for call in trace] == ["render_orbit"]
        assert source.storage_key not in json.dumps(trace)
    finally:
        store.delete_key(source.storage_key)
