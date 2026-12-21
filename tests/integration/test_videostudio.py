"""Public videostudio CLI, a real stdio client, versioned edits and FFmpeg output."""

import asyncio
import json
import os
import sys
from contextlib import asynccontextmanager
from pathlib import Path

import pytest
from camcat.rendering.fingerprint import probe_json, sha256_file
from test_resolve_export_real import example_session

pytestmark = [
    pytest.mark.integration,
    pytest.mark.skipif(not os.getenv("CAMCAT_RESOLVE_TEST_MEDIA"), reason="needs local test media"),
]


@asynccontextmanager
async def connect(doc, media, *args):
    from mcp import ClientSession, StdioServerParameters
    from mcp.client.stdio import stdio_client

    params = StdioServerParameters(
        command=sys.executable,
        args=[
            "-B",
            "-m",
            "videostudio",
            "serve",
            "--session",
            str(doc),
            "--media-root",
            str(media),
            *map(str, args),
        ],
        env={
            "PYTHONPATH": str(Path("apps/api").resolve()),
            "TMPDIR": str(doc.parent),
            "FONTCONFIG_FILE": os.getenv("FONTCONFIG_FILE", "/etc/fonts/fonts.conf"),
            "CAMCAT_RESOLVE_MCP_PATH": "/not/installed/ResolveMCP",
        },
    )
    async with (
        asyncio.timeout(100),
        stdio_client(params, errlog=sys.__stderr__ or sys.stderr) as streams,
        ClientSession(*streams) as client,
    ):
        hello = await client.initialize()
        assert hello.serverInfo.name == "videostudio"
        yield client


async def invoke(client, name, **args):
    result = await client.call_tool(name, args)
    assert not result.isError, result.content
    assert "private-url" not in result.model_dump_json()
    return result.structuredContent


@pytest.fixture
def inputs(tmp_path):
    media = Path(os.environ["CAMCAT_RESOLVE_TEST_MEDIA"])
    doc = tmp_path / "input.json"
    doc.write_text(example_session(media).model_dump_json(), encoding="utf-8")
    return doc, media


@pytest.mark.asyncio
async def test_readonly_timeline_and_local_search_do_not_start_resolve(inputs):
    pytest.importorskip("mcp")
    async with connect(*inputs) as client:
        catalog = (await client.list_tools()).tools
        assert {item.name for item in catalog} == {
            "get_timeline",
            "get_shot_frame",
            "search_clips",
        }
        assert all(item.annotations.readOnlyHint for item in catalog)
        info = await invoke(client, "get_timeline")
        assert info["base_version"] == 4 and info["shot_count"] == 2
        assert info["shots"][1]["start_s"] == 1.4
        hits = await invoke(client, "search_clips", query="flower")
        assert [item["source_id"] for item in hits["clips"]] == ["flower"]
        assert "mdn-cc0" not in str(hits)
        assert not (await invoke(client, "search_clips", query="nonexistent"))["clips"]
        frame = await client.call_tool("get_shot_frame", {"shot": 1})
        assert not frame.isError and frame.content[0].type == "image"
        disabled = await client.call_tool("search_clips", {"reference_shot": 1})
        assert disabled.isError and "visual_search_disabled" in str(disabled.content)


@pytest.mark.external
@pytest.mark.asyncio
@pytest.mark.skipif(
    os.getenv("VIDEOSTUDIO_SEARCH_TEST") != "1", reason="needs Qwen embeddings on 18975"
)
async def test_visual_retrieval_from_real_local_cuts(inputs):
    async with connect(*inputs, "--visual-search") as client:
        text = await invoke(client, "search_clips", query="紫色花朵", limit=2)
        mixed = await invoke(client, "search_clips", query="花朵", reference_shot=1, limit=1)
        assert text["mode"] == mixed["mode"] == "visual"
        assert {r["shot"] for r in text["clips"]} == {1, 2}
        assert len(mixed["clips"]) == 1
        assert mixed["clips"][0]["source_id"] == "flower"
        assert all(-1.001 <= r["score"] <= 1.001 for r in text["clips"] + mixed["clips"])
        assert [r["score"] for r in text["clips"]] == sorted(
            (r["score"] for r in text["clips"]), reverse=True
        )
        assert "embedding" not in str(text) and "private-url" not in str(text)


@pytest.mark.asyncio
async def test_edit_reopen_and_render_without_studio(inputs, tmp_path):
    pytest.importorskip("mcp")
    doc, media = inputs
    before = doc.read_bytes()
    workspace, dest = tmp_path / "edits", tmp_path / "renders"
    args = [doc, media, "--workspace", workspace, "--output-dir", dest]
    async with connect(*args) as client:
        tools = {t.name: t for t in (await client.list_tools()).tools}
        writes = {n for n, t in tools.items() if not t.annotations.readOnlyHint}
        assert writes == {
            "cut_clip",
            "replace_clip",
            "add_transition",
            "add_subtitle",
            "render_video",
        }
        assert all("base_version" in tools[n].inputSchema["required"] for n in writes)
        assert set(tools["render_video"].inputSchema["properties"]) == {"base_version"}
        for name, params in [
            ("cut_clip", dict(shot=1, start_s=0, end_s=9)),
            ("replace_clip", dict(shot=1, source_id="../outside", source_start_s=0)),
            ("replace_clip", dict(shot=1, source_id="flower", source_start_s=20)),
            ("add_transition", dict(after_shot=2, duration_s=0.12)),
            ("add_transition", dict(after_shot=1, duration_s=0.64)),
            ("add_subtitle", dict(text="太晚", start_s=2, end_s=8)),
        ]:
            failed = await client.call_tool(name, {"base_version": 4, **params})
            assert failed.isError and str(tmp_path) not in str(failed.content)
        assert (await invoke(client, "get_timeline"))["base_version"] == 4
        cut = await invoke(client, "cut_clip", base_version=4, shot=1, start_s=0.2, end_s=1.4)
        assert cut["base_version"] == 5
        stale = await client.call_tool("render_video", {"base_version": 4})
        assert stale.isError and "stale_session" in str(stale.content)
        assert not dest.exists()
        await invoke(
            client, "replace_clip", base_version=5, shot=2, source_id="flower", source_start_s=0.6
        )
        await invoke(client, "add_transition", base_version=6, after_shot=1, duration_s=0.24)
        await invoke(client, "add_subtitle", base_version=7, text="花开", start_s=0, end_s=0.36)
    async with connect(*args) as client:
        state = await invoke(client, "get_timeline")
        assert state["base_version"] == 8
        assert state["shots"][0]["duration_s"] == 1.2
        assert state["shots"][1]["source_start_s"] == 0.6
        assert state["transition_count"] == 1 and state["subtitle_count"] == 3
        receipt = await invoke(client, "render_video", base_version=8)
        assert receipt["base_version"] == 8 and receipt["frames"] == 70
        mp4 = dest / receipt["video"]
        assert {p.name for p in mp4.parent.iterdir()} == {
            "videostudio.mp4",
            "receipt.json",
            "captions.srt",
        }
        assert sha256_file(mp4) == receipt["sha256"]
        assert "花开" in (dest / receipt["subtitles"]).read_text(encoding="utf-8")
        streams = probe_json(mp4, count_frames=True)["streams"]
        assert {s["codec_name"] for s in streams} == {"h264", "aac"}
        assert next(s for s in streams if s["codec_type"] == "video")["nb_read_frames"] == "70"
        duplicate = await client.call_tool("render_video", {"base_version": 8})
        assert duplicate.isError and "output_exists" in str(duplicate.content)
    assert doc.read_bytes() == before
    patches = sorted(workspace.glob("v*.json"))
    assert len(patches) == 4
    assert all(json.loads(p.read_text())["operations"] for p in patches)
    assert all("private-url" not in p.read_text() for p in patches)


def test_init_from_local_video_creates_an_editable_draft_once(tmp_path, capsys):
    from videostudio.__main__ import main

    media = Path(os.environ["CAMCAT_RESOLVE_TEST_MEDIA"])
    output = tmp_path / "first.json"
    args = [
        "init",
        "--session",
        str(output),
        "--media-root",
        str(media),
        "--video",
        "mdn-cc0-flower.mp4",
    ]
    assert main(args) == 0
    payload = json.loads(output.read_text())
    assert payload["state_version"] == 1
    assert len(payload["state"]["timeline"]["tracks"][0]["segments"]) == 1
    assert len(payload["state"]["sources"]) == 1
    assert payload["state"]["title"] == "videostudio"
    assert main(args) == 1
    assert "output_exists" in capsys.readouterr().err
    assert main([*args[:-1], "../outside.mp4", "--session", str(tmp_path / "other.json")]) == 1
    assert not (tmp_path / "other.json").exists()


def test_call_without_planner_and_two_writers(inputs, tmp_path, capsys):
    pytest.importorskip("mcp")
    from concurrent.futures import ThreadPoolExecutor

    from camcat.resolve.context import ResolveError
    from videostudio.cli import main
    from videostudio.draft import Draft
    from videostudio.edit import trim

    doc, media = inputs
    workspace = tmp_path / "branch"
    args = [
        "call",
        "--session",
        str(doc),
        "--media-root",
        str(media),
        "--workspace",
        str(workspace),
    ]
    assert main([*args, "get_timeline"]) == 0
    assert json.loads(capsys.readouterr().out)["base_version"] == 4

    def change(value):
        draft = Draft(doc, media, workspace)
        try:
            current = draft.current(4)
            return draft.commit(current, "cut_clip", [trim(current, 1, value, 1.4)]).base_version
        except ResolveError as exc:
            return exc.code

    with ThreadPoolExecutor(max_workers=2) as pool:
        assert set(pool.map(change, [0.04, 0.08])) == {5, "stale_session"}
    payload = json.dumps(
        {"base_version": 5, "text": "开场", "start_s": 0, "end_s": 0.28}, ensure_ascii=False
    )
    assert main([*args, "add_subtitle", "--args", payload]) == 0
    assert json.loads(capsys.readouterr().out)["base_version"] == 6
    assert main([*args, "add_subtitle", "--args", payload]) == 1
    assert "stale_session" in capsys.readouterr().err


@pytest.mark.external
@pytest.mark.skipif(os.getenv("VIDEOSTUDIO_MODEL_TEST") != "1", reason="needs local Qwen on 18974")
def test_offline_agent_views_trims_subtitles_and_renders(tmp_path, capsys):
    from videostudio.__main__ import main

    media = Path(os.environ["CAMCAT_RESOLVE_TEST_MEDIA"])
    args = ["--media-root", str(media), "--session", str(tmp_path / "draft.json")]
    assert main(["init", *args, "--video", "mdn-cc0-flower.mp4"]) == 0
    capsys.readouterr()
    instruction = (
        "先查看第一个镜头的画面并描述主体。只保留这个镜头的第 0.4 秒到第 3.4 秒，"
        "然后在新时间线第 0.4 秒到第 2.6 秒添加字幕「风吹花开」，最后导出 MP4。"
    )
    assert (
        main(
            [
                "ask",
                *args,
                "--workspace",
                str(tmp_path / "history"),
                "--output-dir",
                str(tmp_path / "renders"),
                "--instruction",
                instruction,
            ]
        )
        == 0
    )
    report = json.loads(capsys.readouterr().out)
    (tmp_path / "agent-report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2))
    assert report["viewed_shots"] == [1]
    assert [tool for tool in report["tools"] if tool != "get_timeline"] == [
        "get_shot_frame",
        "cut_clip",
        "add_subtitle",
        "render_video",
    ]
    assert [step["base_version"] for step in report["edits"]] == [2, 3]
    video = report["video"]
    assert video["base_version"] == 3 and video["duration_s"] == pytest.approx(3, abs=0.04)
    assert sha256_file(tmp_path / "renders" / video["video"]) == video["sha256"]
    assert "风吹花开" in (tmp_path / "renders" / video["subtitles"]).read_text(encoding="utf-8")
