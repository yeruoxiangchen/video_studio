"""Exercise CamCat's compiler and real FFmpeg locally, without a Resolve server."""

import asyncio
import base64
import io
import json
import os
import sys
import wave
import zipfile
from datetime import UTC, datetime
from pathlib import Path
from uuid import UUID

import pytest
from camcat.domain.project import (
    AudioSegment,
    AudioTrack,
    Canvas,
    EditingProjectV2,
    MediaSourceRef,
    TextSegment,
    TextTrack,
    TimelineV2,
    VideoSegment,
    VideoTrack,
)
from camcat.rendering.fingerprint import probe_json
from camcat.schemas import EditingSessionResponse

pytestmark = [
    pytest.mark.integration,
    pytest.mark.skipif(
        not os.getenv("CAMCAT_RESOLVE_TEST_MEDIA"), reason="needs MDN and Piper media"
    ),
]


def example_session(media: Path) -> EditingSessionResponse:
    provenance = json.loads((media / "provenance.json").read_text(encoding="utf-8"))
    clips = [
        VideoSegment(
            segment_id=f"cut-{i}",
            source_id="flower",
            timeline_start_us=start,
            timeline_duration_us=length,
            source_start_us=src,
            source_duration_us=length,
            audio_volume=0.2,
        )
        for i, (start, length, src) in enumerate(
            [
                (0, 1_400_000, 3_200_000),
                (1_400_000, 1_600_000, 100_000),
            ]
        )
    ]
    return EditingSessionResponse(
        editing_session_id=UUID(int=17),
        state_version=4,
        updated_at=datetime.now(UTC),
        state=EditingProjectV2(
            project_id="flowers",
            goal="保留两段画面与独立旁白",
            title="CamCat",
            canvas=Canvas(width=960, height=540, fps_num=25, fps_den=1),
            sources=[
                MediaSourceRef(
                    source_id="flower",
                    origin="licensed_library",
                    retention_class="library",
                    storage_key=provenance["filename"],
                    metadata={
                        "license_name": provenance["license_name"],
                        "source_url": provenance["source_url"],
                        "playback_url": "private-url",
                    },
                ),
                MediaSourceRef(
                    source_id="voice",
                    origin="generated_audio",
                    retention_class="generated",
                    storage_key="narration.wav",
                ),
            ],
            timeline=TimelineV2(
                tracks=[
                    VideoTrack(track_id="main", name="画面", segments=clips),
                    AudioTrack(
                        track_id="dub",
                        name="英文配音",
                        role="dialogue",
                        segments=[
                            AudioSegment(
                                segment_id="speech",
                                source_id="voice",
                                timeline_start_us=400_000,
                                timeline_duration_us=1_320_000,
                                source_start_us=0,
                                source_duration_us=1_320_000,
                            )
                        ],
                    ),
                    TextTrack(
                        track_id="sub",
                        name="字幕",
                        segments=[
                            TextSegment(
                                segment_id="en",
                                start_us=400_000,
                                duration_us=1_320_000,
                                text=provenance["narration"],
                            ),
                            TextSegment(
                                segment_id="end",
                                start_us=1_800_000,
                                duration_us=1_000_000,
                                text="春日一瞥",
                            ),
                        ],
                    ),
                ]
            ),
        ),
    )


def test_export_complete_timeline_and_verify_the_actual_streams(tmp_path, capsys):
    from camcat.resolve.__main__ import main
    from camcat.resolve.bundle import load_bundle
    from camcat.resolve.context import ResolveError

    media = Path(os.environ["CAMCAT_RESOLVE_TEST_MEDIA"])
    session = example_session(media)
    doc = tmp_path / "session.json"
    doc.write_text(session.model_dump_json(), encoding="utf-8")
    root = tmp_path / "delivery"
    command = [
        "export",
        "--session",
        str(doc),
        "--media-root",
        str(media),
        "--output-dir",
        str(root),
    ]
    assert main(command) == 0
    assert "private-url" not in capsys.readouterr().out
    bundle = load_bundle(root, session)
    assert [cut.frames for cut in bundle.shots] == [35, 40]
    assert [track.role for track in bundle.audio] == ["original", "dialogue"]
    for shot in bundle.shots:
        streams = probe_json(root / shot.file, count_frames=True)["streams"]
        assert len(streams) == 1 and streams[0]["codec_name"] == "prores"
        assert int(streams[0]["nb_read_frames"]) == shot.frames
    with wave.open(str(root / bundle.audio[1].file), "rb") as dub:
        assert dub.getnframes() == 3 * dub.getframerate()
        assert not any(dub.readframes(18_000))
        assert any(dub.readframes(62_000))
        dub.setpos(90_000)
        assert not any(dub.readframes(30_000))
    srt = (root / "captions.srt").read_text(encoding="utf-8")
    assert "00:00:00,400 --> 00:00:01,720" in srt and "春日一瞥" in srt
    streams = probe_json(root / "preview.mp4", count_frames=True)["streams"]
    assert {s["codec_type"] for s in streams} == {"audio", "video"}
    assert next(s["nb_read_frames"] for s in streams if s["codec_type"] == "video") == "75"
    assert "private-url" not in (root / "timeline.json").read_text(encoding="utf-8")
    assert main(command) == 1
    assert json.loads(capsys.readouterr().err)["code"] == "output_exists"
    with pytest.raises(ResolveError, match="版本"):
        load_bundle(root, session.model_copy(update={"state_version": 5}))
    doc.write_text(
        session.model_copy(update={"state_version": 5}).model_dump_json(), encoding="utf-8"
    )
    assert (
        main(["assemble", "--bundle", str(root), "--session", str(doc), "--project", "unavailable"])
        == 1
    )
    assert json.loads(capsys.readouterr().err)["code"] == "stale_session"
    (root / "captions.srt").write_text("changed", encoding="utf-8")
    with pytest.raises(ResolveError, match="文件"):
        load_bundle(root, session)


def test_single_fractional_rate_shot_and_two_separated_dubbing_cues(tmp_path):
    from camcat.resolve.bundle import export_bundle

    media = Path(os.environ["CAMCAT_RESOLVE_TEST_MEDIA"])
    state = example_session(media).model_dump()
    state["state"]["canvas"].update(fps_num=30_000, fps_den=1001)
    tracks = state["state"]["timeline"]["tracks"]
    tracks.pop()  # This revision intentionally has no captions.
    tracks[0]["segments"] = [
        dict(
            tracks[0]["segments"][0],
            source_start_us=500_000,
            source_duration_us=3_003_000,
            timeline_duration_us=3_003_000,
        )
    ]
    tracks[1]["segments"] = [
        dict(
            tracks[1]["segments"][0],
            segment_id=str(i),
            timeline_start_us=start,
            source_duration_us=1_000_000,
            timeline_duration_us=1_000_000,
        )
        for i, start in enumerate((100_000, 1_800_000))
    ]
    current = EditingSessionResponse.model_validate(state)
    folder = tmp_path / "single"
    bundle = export_bundle(current, media_root=media, output_dir=folder)
    assert len(bundle.shots) == 1 and bundle.shots[0].frames == 90
    assert not (folder / "captions.srt").exists()
    with wave.open(str(folder / bundle.audio[1].file), "rb") as dub:
        assert dub.getnframes() == 144144
        assert any(dub.readframes(48_000))
        dub.setpos(60_000)
        assert not any(dub.readframes(16_000))
        assert any(dub.readframes(48_000))


@pytest.mark.parametrize("fractional", [False, True])
def test_resolve_package_roundtrip_embeds_only_cut_media(tmp_path, capsys, fractional):
    otio = pytest.importorskip("opentimelineio")
    from camcat.resolve.__main__ import main
    from camcat.resolve.bundle import export_bundle

    media = Path(os.environ["CAMCAT_RESOLVE_TEST_MEDIA"])
    session = example_session(media)
    if fractional:
        data = session.model_dump()
        data["state"]["canvas"].update(fps_num=30_000, fps_den=1001)
        data["state"]["timeline"]["tracks"].pop()
        session = EditingSessionResponse.model_validate(data)
    root = tmp_path / "待交付 '剪辑'"
    folder = tmp_path / "portable"
    doc = tmp_path / "session.json"
    doc.write_text(session.model_dump_json(), encoding="utf-8")
    bundle = export_bundle(session, media_root=media, output_dir=root)
    command = ["package", "--bundle", str(root), "--session", str(doc), "--output-dir", str(folder)]
    assert main(command) == 0
    receipt = json.loads(capsys.readouterr().out)
    target = folder / receipt["archive"]
    assert target.suffix == ".otioz"
    assert receipt["frames"] == bundle.frames
    assert (folder / "preview.mp4").read_bytes() == (root / "preview.mp4").read_bytes()
    assert (folder / "captions.srt").exists() == bool(bundle.cues)
    if bundle.cues:
        assert (folder / "captions.srt").read_bytes() == (root / "captions.srt").read_bytes()
    with zipfile.ZipFile(target) as archive:
        manifest = archive.read("content.otio").decode()
        assert all(key not in manifest for key in ("private-url", "file://", str(tmp_path)))
        files = [item.file for item in [*bundle.shots, *bundle.audio]]
        assert set(archive.namelist()) == {
            "version.txt",
            "content.otio",
            *("media/" + f for f in files),
        }
        for name in files:
            assert archive.read("media/" + name) == (root / name).read_bytes()
    timeline = otio.adapters.read_from_file(str(target))
    rate = bundle.canvas.fps_num / bundle.canvas.fps_den
    assert timeline.global_start_time.value == 0
    assert timeline.duration().rate == pytest.approx(rate)
    assert timeline.duration().value == pytest.approx(bundle.frames)
    video, original, dub = timeline.tracks
    assert [track.kind for track in timeline.tracks] == ["Video", "Audio", "Audio"]
    assert [original.name, dub.name] == ["原声", "英文配音"]
    for clip, shot in zip(video, bundle.shots, strict=True):
        assert clip.range_in_parent().start_time.value == pytest.approx(shot.start)
        assert clip.duration().value == pytest.approx(shot.frames)
        assert clip.media_reference.target_url == "media/" + shot.file
    for track in (original, dub):
        assert len(track) == 1
        assert track.duration().value == pytest.approx(bundle.frames)
    assert main(command) == 1
    assert json.loads(capsys.readouterr().err)["code"] == "output_exists"


@pytest.mark.asyncio
async def test_real_mcp_client_reads_shot_and_requests_portable_edit(tmp_path):
    pytest.importorskip("mcp")
    otio = pytest.importorskip("opentimelineio")
    from camcat.resolve.bundle import export_bundle
    from camcat.resolve.server import build_server
    from mcp import ClientSession, StdioServerParameters
    from mcp.client.stdio import stdio_client
    from PIL import Image

    media = Path(os.environ["CAMCAT_RESOLVE_TEST_MEDIA"])
    session = example_session(media)
    doc = tmp_path / "current.json"
    doc.write_text(session.model_dump_json(), encoding="utf-8")
    root, dest = tmp_path / "bundle", tmp_path / "delivery"
    export_bundle(session, media_root=media, output_dir=root)
    readonly = build_server(doc, root, None, None)
    assert {t.name for t in await readonly.list_tools()} == {
        "get_timeline",
        "get_shot_frame",
        "resolve_probe",
    }
    approved = build_server(doc, root, None, "CamCat test")
    actions = {t.name: t for t in await approved.list_tools()}
    assert set(actions["assemble_in_resolve"].inputSchema["properties"]) == {"base_version"}
    assert "export_otioz" not in actions
    params = StdioServerParameters(
        command=sys.executable,
        args=[
            "-B",
            "-m",
            "camcat.resolve",
            "serve",
            "--session",
            str(doc),
            "--bundle",
            str(root),
            "--output-dir",
            str(dest),
        ],
        env={
            "PYTHONPATH": str(Path("apps/api").resolve()),
            "CAMCAT_RESOLVE_MCP_PATH": str(tmp_path / "missing" / "ResolveMCP"),
            "TMPDIR": str(tmp_path),
        },
    )
    async with (
        asyncio.timeout(45),
        stdio_client(params, errlog=sys.__stderr__ or sys.stderr) as streams,
        ClientSession(*streams) as client,
    ):
        hello = await client.initialize()
        assert hello.serverInfo.name == "videostudio"
        tools = {tool.name: tool for tool in (await client.list_tools()).tools}
        assert set(tools) == {"get_timeline", "get_shot_frame", "export_otioz", "resolve_probe"}
        assert tools["get_timeline"].annotations.readOnlyHint
        assert not tools["export_otioz"].annotations.readOnlyHint
        assert set(tools["export_otioz"].inputSchema["properties"]) == {"base_version"}
        result = await client.call_tool("get_timeline", {})
        assert not result.isError
        assert "private-url" not in result.model_dump_json()
        assert str(tmp_path) not in result.model_dump_json()
        info = result.structuredContent
        assert info["base_version"] == 4 and info["frames"] == 75
        assert [shot["frames"] for shot in info["shots"]] == [35, 40]
        assert (await client.call_tool("get_shot_frame", {"shot": 0})).isError
        frame = await client.call_tool("get_shot_frame", {"shot": 2})
        assert not frame.isError and frame.content[0].type == "image"
        with Image.open(io.BytesIO(base64.b64decode(frame.content[0].data))) as decoded:
            decoded.load()
            assert decoded.format == "JPEG" and max(decoded.size) <= 512
        missing = await client.call_tool("resolve_probe", {})
        assert missing.isError and "resolve_mcp_missing" in missing.content[0].text
        assert str(tmp_path) not in missing.content[0].text
        stale = await client.call_tool("export_otioz", {"base_version": 3})
        assert stale.isError and "stale_session" in stale.content[0].text
        assert not dest.exists()
        exported = await client.call_tool("export_otioz", {"base_version": 4})
        assert not exported.isError
        path = dest / exported.structuredContent["archive"]
        assert path.name.startswith("videostudio-")
        assert otio.adapters.read_from_file(str(path)).duration().value == 75
        again = await client.call_tool("export_otioz", {"base_version": 4})
        assert again.isError and "output_exists" in again.content[0].text
        doc.write_text(session.model_copy(update={"state_version": 5}).model_dump_json())
        assert (await client.call_tool("get_shot_frame", {"shot": 1})).isError
