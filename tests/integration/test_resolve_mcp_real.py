"""Run on the workstation with Resolve Studio open on a timeline."""

import os

import pytest

pytestmark = [
    pytest.mark.integration,
    pytest.mark.external,
    pytest.mark.skipif(
        os.getenv("CAMCAT_RESOLVE_EXTERNAL") != "1",
        reason="requires a running local Resolve Studio with its native MCP installed",
    ),
]


@pytest.mark.asyncio
async def test_native_probe_reads_resolve_without_requiring_a_timeline():
    from camcat.resolve.client import ResolveClient

    app = await ResolveClient().probe()
    assert app.product and app.version
    if app.timeline:
        assert app.project and app.project.id and app.timeline.id


@pytest.mark.asyncio
@pytest.mark.skipif(
    os.getenv("CAMCAT_RESOLVE_OPEN_EXTERNAL") != "1",
    reason="explicit opt-in to open an existing Resolve test project",
)
async def test_native_open_project_is_visible_to_an_independent_probe():
    from camcat.resolve.client import ResolveClient

    client = ResolveClient()
    project = await client.open_project(os.environ["CAMCAT_RESOLVE_PROJECT"])
    assert (await client.probe()).project == project


@pytest.mark.asyncio
async def test_native_resolve_exposes_tools_and_returns_active_timeline():
    from camcat.resolve.client import ResolveClient

    client = ResolveClient()
    status = await client.status()
    assert {"get_resolve_status", "run_script"} <= set(status.tools)
    timeline = await client.inspect()
    assert timeline.project and timeline.timeline and timeline.fps
    assert timeline.project_id and timeline.timeline_id
    assert timeline.end_frame >= timeline.start_frame


@pytest.mark.asyncio
@pytest.mark.skipif(
    os.getenv("CAMCAT_RESOLVE_WRITE_EXTERNAL") != "1",
    reason="explicit opt-in to create a real timeline copy and import the chosen video",
)
async def test_native_overlay_on_disposable_project():
    from pathlib import Path

    from camcat.resolve.client import ResolveClient
    from camcat.resolve.overlay import OverlayPlan
    from camcat.schemas import EditingSessionResponse

    plan = OverlayPlan.model_validate_json(Path(os.environ["CAMCAT_RESOLVE_PLAN"]).read_bytes())
    current = EditingSessionResponse.model_validate_json(
        Path(os.environ["CAMCAT_RESOLVE_SESSION"]).read_bytes()
    )
    client = ResolveClient()
    result = await client.apply(plan, current)
    restored = await client.inspect()
    assert restored.timeline_id == result.original_id == plan.spec.target.timeline_id
    assert result.audio_unchanged and result.v1_unchanged and result.same_media
    assert result.track == 2 and result.end - result.start == plan.spec.frame_count


@pytest.mark.asyncio
@pytest.mark.skipif(
    os.getenv("CAMCAT_RESOLVE_AGENT_EXTERNAL") != "1",
    reason="explicit opt-in to revise a real CamCat test session",
)
async def test_real_agent_revises_the_current_resolve_shot():
    from pathlib import Path

    from camcat.resolve.agent import revise
    from camcat.resolve.client import ResolveClient
    from camcat.resolve.overlay import overlay_spec
    from camcat.schemas import EditingSessionResponse

    before = EditingSessionResponse.model_validate_json(
        Path(os.environ["CAMCAT_RESOLVE_SESSION"]).read_bytes()
    )
    target = await ResolveClient().inspect()
    updated = revise(
        os.environ["CAMCAT_TEST_API_URL"], before, target, os.environ["CAMCAT_RESOLVE_INSTRUCTION"]
    )
    assert overlay_spec(updated, target).base_version == before.state_version + 1


@pytest.mark.asyncio
@pytest.mark.skipif(
    os.getenv("CAMCAT_RESOLVE_ASSEMBLY_EXTERNAL") != "1",
    reason="explicit opt-in to import a complete project into a new Resolve timeline",
)
async def test_native_timeline_assembly_and_optional_export():
    from pathlib import Path

    from camcat.resolve.assembly import AssemblyReceipt
    from camcat.resolve.client import ResolveClient
    from camcat.resolve.server import build_server
    from camcat.schemas import EditingSessionResponse

    doc = Path(os.environ["CAMCAT_RESOLVE_SESSION"])
    current = EditingSessionResponse.model_validate_json(doc.read_bytes())
    server = build_server(
        doc, Path(os.environ["CAMCAT_RESOLVE_BUNDLE"]), None, os.environ["CAMCAT_RESOLVE_PROJECT"]
    )
    _, result = await server.call_tool(
        "assemble_in_resolve", {"base_version": current.state_version}
    )
    receipt = AssemblyReceipt.model_validate(result)
    assert receipt.timeline_id and receipt.frames > 0
    if os.getenv("CAMCAT_RESOLVE_RENDER_EXTERNAL") == "1":
        client = ResolveClient()
        job = await client.render(
            receipt, Path(os.environ["CAMCAT_RESOLVE_OUTPUT"]), os.environ["CAMCAT_RESOLVE_PRESET"]
        )
        progress = await client.render_status(job)
        assert progress.job_id == job.job_id and progress.status
