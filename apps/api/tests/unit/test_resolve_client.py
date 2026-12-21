"""Unit checks on the two allowlisted operations and local decoding, without a server."""

import ast
import json
from pathlib import Path

import pytest
from camcat.resolve.client import (
    READ_TIMELINE,
    ResolveClient,
    ResolveSettings,
    decode_tool_result,
    parse_timeline,
    require_tools,
)
from camcat.resolve.context import ResolveError


def test_safe_reader_is_fixed_and_uses_only_resolve_getters():
    tree = ast.parse(READ_TIMELINE)
    assert not any(isinstance(node, (ast.Import, ast.ImportFrom)) for node in ast.walk(tree))
    methods = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Call):
            if isinstance(node.func, ast.Name):
                assert node.func.id == "str"
            else:
                assert node.func.attr.startswith("Get")
                methods.add(node.func.attr)
    assert {"GetCurrentVideoItem", "GetStartFrame", "GetCurrentTimecode"} <= methods
    assert "GetSettings" in methods and "GetSetting" not in methods


def test_native_timeline_accepts_whole_float_frames_without_rounding():
    from camcat.resolve.context import CurrentClip
    from pydantic import ValidationError

    clip = CurrentClip(track=1, start=2.0, end=4.0)
    assert type(clip.start) is int and type(clip.end) is int
    for value in (2.25, True, "2"):
        with pytest.raises(ValidationError):
            CurrentClip(track=1, start=value, end=4)


def test_discovery_never_substitutes_unsafe_execution():
    with pytest.raises(ResolveError, match="run_script"):
        require_tools({"get_resolve_status", "run_script_unsafe"})
    require_tools({"get_resolve_status", "run_script"})


def test_json_text_and_structured_content_preserve_only_the_timeline():
    fields = {
        "project": "示例",
        "timeline": "初剪",
        "fps": "25",
        "timecode": None,
        "start_frame": 0,
        "end_frame": 0,
        "clip": None,
        "video_tracks": 1,
        "audio_tracks": 1,
    }
    payload = {"result": fields, "output": "not part of the timeline"}
    for value in [decode_tool_result(payload, []), decode_tool_result(None, [json.dumps(payload)])]:
        assert parse_timeline(value).model_dump(exclude_unset=True) == fields


@pytest.mark.parametrize(
    ("payload", "code"),
    [
        ({"result": {"missing": "project"}}, "no_project"),
        ({"result": {"missing": "timeline"}}, "no_timeline"),
        ({"result": {"project": "only one field"}}, "bad_timeline"),
        ("unstructured output", "bad_timeline"),
    ],
)
def test_script_failure_and_incomplete_results_never_look_ready(payload, code):
    with pytest.raises(ResolveError) as error:
        parse_timeline(payload)
    assert error.value.code == code


def test_native_command_is_a_path_and_specific_to_the_workstation():
    binary = Path("/opt/Blackmagic Design/ResolveMCP")
    settings = ResolveSettings(mcp_path=binary)
    assert settings.mcp_path == binary
    assert settings.timeout_seconds > 0


def test_sdk_tool_errors_are_not_forwarded_as_status_or_private_output():
    types = pytest.importorskip("mcp.types")
    from camcat.resolve.client import read_reply

    error_text = {"type": "text", "text": "private traceback"}
    for code, reply in (
        ("tool_failed", types.CallToolResult(isError=True, content=[error_text])),
        (
            "script_error",
            types.CallToolResult(content=[], structuredContent={"error": "private traceback"}),
        ),
    ):
        with pytest.raises(ResolveError) as error:
            read_reply(reply)
        assert error.value.code == code
        assert "private" not in str(error.value)
    ready = types.CallToolResult(content=[{"type": "text", "text": "running"}])
    assert read_reply(ready) == "running"


@pytest.mark.asyncio
async def test_missing_install_is_an_explicit_local_failure():
    client = ResolveClient(ResolveSettings(mcp_path=Path("/no-such-application/ResolveMCP")))
    with pytest.raises(ResolveError, match="CAMCAT_RESOLVE_MCP_PATH") as failure:
        await client.inspect()
    assert failure.value.code == "resolve_mcp_missing"
