"""Local contracts for starting Resolve and reading app state without a timeline."""

import ast
from pathlib import Path

import pytest
from camcat.resolve.context import ResolveError


def test_linux_command_follows_custom_installation_without_shell():
    from camcat.resolve.headless import headless_command

    path = Path("/opt/Editors & tools/ResolveMCP")
    assert headless_command(path, "linux") == ("/opt/Editors & tools/resolve", "-nogui")
    for binary, platform in [(path, "darwin"), (Path("ResolveMCP"), "linux")]:
        with pytest.raises(ResolveError):
            headless_command(binary, platform)


def test_probe_uses_only_read_methods_even_without_active_project():
    from camcat.resolve.headless import READ_APPLICATION

    tree = ast.parse(READ_APPLICATION)
    methods = set()
    for node in ast.walk(tree):
        assert not isinstance(node, (ast.Import, ast.ImportFrom))
        if isinstance(node, ast.Call):
            assert isinstance(node.func, ast.Attribute) and node.func.attr.startswith("Get")
            methods.add(node.func.attr)
    assert {"GetVersionString", "GetProductName", "GetCurrentTimeline"} <= methods


def test_app_probe_distinguishes_empty_workspace_and_loaded_project():
    from camcat.resolve.headless import parse_application

    info = {"product": "DaVinci Resolve Studio", "version": "21.1.0.14"}
    empty = parse_application({"result": {**info, "project": None, "timeline": None}})
    assert empty.project is None and empty.timeline is None
    project = {"id": "project-id", "name": "初剪"}
    active = parse_application({**info, "project": project, "timeline": None})
    assert active.project.name == "初剪" and active.project.id == "project-id"
    assert active.timeline is None


@pytest.mark.parametrize(
    "payload",
    [
        "ready",
        {"running": True},
        {"result": {"product": "Resolve", "version": "21.1.1"}},
        {"product": "Resolve", "version": "?", "project": None, "timeline": None},
        {
            "product": "Resolve",
            "version": "21.1",
            "project": None,
            "timeline": {"name": "cut", "id": "tl"},
        },
    ],
)
def test_mcp_handshake_or_incomplete_reply_cannot_pass_as_running_app(payload):
    from camcat.resolve.headless import parse_application

    with pytest.raises(ResolveError) as exc:
        parse_application(payload)
    assert exc.value.code == "bad_application"


def test_readable_old_version_reports_actionable_failure():
    from camcat.resolve.headless import parse_application

    with pytest.raises(ResolveError) as exc:
        parse_application(
            {"product": "Resolve", "version": "21.0.4.2", "project": None, "timeline": None}
        )
    assert exc.value.code == "resolve_version"


@pytest.mark.asyncio
async def test_real_probe_fails_early_on_missing_binary_even_with_startup_wait():
    from camcat.resolve.client import ResolveClient, ResolveSettings

    client = ResolveClient(ResolveSettings(mcp_path=Path("/no-such-application/ResolveMCP")))
    with pytest.raises(ResolveError) as exc:
        await client.probe(wait=2)
    assert exc.value.code == "resolve_mcp_missing"


def test_open_project_uses_exact_identifiers_as_data_and_cannot_create_or_close():
    from camcat.resolve.headless import open_project_script

    name = "CamCat '剪辑'\n#"
    tree = ast.parse(open_project_script(name, "source'\n"))
    assert [ast.literal_eval(v) for v in tree.body[-1].value.args[-2:]] == [name, "source'\n"]
    calls = {
        node.func.attr
        for node in ast.walk(tree)
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)
    }
    assert {"GetCurrentProject", "LoadProject", "IsRenderingInProgress"} <= calls
    assert {method for method in calls if not method.startswith(("Get", "Is"))} == {"LoadProject"}
    for invalid in ("", "   ", "bad\x00name"):
        with pytest.raises(ResolveError):
            open_project_script(invalid, None)


def test_open_project_requires_name_and_live_project_id_to_match():
    from camcat.resolve.headless import read_open_project

    receipt = {"name": "新剪辑", "id": "p1", "active_id": "p1"}
    assert read_open_project({"result": receipt}, "新剪辑").id == "p1"
    for invalid in ({**receipt, "name": "other"}, {**receipt, "active_id": "p2"}, {}):
        with pytest.raises(ResolveError) as exc:
            read_open_project(invalid, "新剪辑")
        assert exc.value.code == "project_readback"
    for problem in ("project_in_use", "render_busy", "project_not_found"):
        with pytest.raises(ResolveError) as exc:
            read_open_project({"problem": problem}, "新剪辑")
        assert exc.value.code == problem
