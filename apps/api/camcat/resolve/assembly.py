"""Compile bounded native MCP operations for an edited timeline, then check live readback."""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING, Any

from pydantic import Field, ValidationError

from camcat.domain.project import StrictModel
from camcat.resolve.context import ResolveError

if TYPE_CHECKING:
    from camcat.resolve.bundle import TimelineBundle

# Runs in Resolve's embedded interpreter. Only the newly created timeline can receive clips.
_ASSEMBLE = """
def assemble(project, job):
    if not project or project.GetName() != job["project"]:
        return {"problem": "wrong_project"}
    previous = project.GetCurrentTimeline()
    for i in range(1, project.GetTimelineCount() + 1):
        if project.GetTimelineByIndex(i).GetName() == job["name"]:
            return {"problem": "duplicate_exists"}
    pool = project.GetMediaPool()
    timeline = pool.CreateEmptyTimeline(job["name"])
    if not timeline or (previous and timeline.GetUniqueId() == previous.GetUniqueId()):
        return {"problem": "creation_failed"}
    def active():
        current = project.GetCurrentTimeline()
        return current and current.GetUniqueId() == timeline.GetUniqueId()
    intended = {}
    measured = {}
    def place(path, fields):
        media = pool.ImportMedia([{"FilePath": path}])
        if not media or len(media) != 1 or not active():
            return False
        if "mediaType" in fields:
            kind = "video" if fields["mediaType"] == 1 else "audio"
            key = (kind, fields["trackIndex"])
            intended.setdefault(key, []).append(media[0].GetUniqueId())
        fields["mediaPoolItem"] = media[0]
        return pool.AppendToTimeline([fields])
    def read(kind, track):
        items = timeline.GetItemListInTrack(kind, track)
        measured[(kind, track)] = [item.GetMediaPoolItem().GetUniqueId() for item in items]
        return [[item.GetStart() - origin, item.GetEnd() - origin] for item in items]
    try:
        if not active():
            project.SetCurrentTimeline(timeline)
        if not active() or timeline.GetName() != job["name"]:
            return {"problem": "creation_failed"}
        timeline.SetSettings({"useCustomSettings": "1"})
        timeline.SetSettings(job["canvas"])
        settings = timeline.GetSettings()
        for key, value in job["canvas"].items():
            if key not in settings:
                return {"problem": "canvas_mismatch"}
            actual = str(settings[key]).split()[0]
            if abs(float(actual) - float(value)) > 0.001:
                return {"problem": "canvas_mismatch"}
        origin = timeline.GetStartFrame()
        if job["subtitle"]:
            if timeline.GetTrackCount("subtitle") < 1 and not timeline.AddTrack("subtitle"):
                return {"problem": "caption_import"}
            # On an empty subtitle track the SRT already carries the cue offsets.
            # startFrame/endFrame/recordFrame are intentionally absent.
            if not place(job["subtitle"], {}):
                return {"problem": "caption_import"}
        for path, offset, length in job["shots"]:
            if not place(path, {"mediaType": 1, "trackIndex": 1, "startFrame": 0,
                                "endFrame": length, "recordFrame": origin + offset}):
                return {"problem": "video_import"}
        for index, pair in enumerate(job["audio"], 1):
            path, label = pair
            if timeline.GetTrackCount("audio") < index and not timeline.AddTrack("audio", "stereo"):
                return {"problem": "audio_import"}
            timeline.SetTrackName("audio", index, label)
            if not place(path, {"mediaType": 2, "trackIndex": index, "recordFrame": origin}):
                return {"problem": "audio_import"}
        captions = []
        if job["subtitle"]:
            for item in timeline.GetItemListInTrack("subtitle", 1):
                text = item.GetName().replace(chr(8232), "\\n").replace("\\r\\n", "\\n")
                captions.append([item.GetStart() - origin, item.GetEnd() - origin, text.strip()])
        report = {
            "project_id": project.GetUniqueId(), "timeline_id": timeline.GetUniqueId(),
            "name": timeline.GetName(), "frames": timeline.GetEndFrame() - origin,
            "video": read("video", 1),
            "audio": [entry for i in range(1, len(job["audio"]) + 1) for entry in read("audio", i)],
            "captions": captions,
        }
    finally:
        if previous and active():
            project.SetCurrentTimeline(previous)
    report["same_media"] = measured == intended
    report["restored"] = (not previous or
                           project.GetCurrentTimeline().GetUniqueId() == previous.GetUniqueId())
    return report
"""


def assembly_script(bundle: TimelineBundle, root: Path, project: str) -> str:
    canvas = bundle.canvas
    fields = {
        "project": project,
        "name": bundle.name,
        "canvas": {
            "timelineFrameRate": f"{canvas.fps_num / canvas.fps_den:.3f}".rstrip("0").rstrip("."),
            "timelineResolutionWidth": str(canvas.width),
            "timelineResolutionHeight": str(canvas.height),
        },
        "shots": [[str(root / shot.file), shot.start, shot.frames] for shot in bundle.shots],
        "audio": [[str(root / audio.file), audio.name] for audio in bundle.audio],
        "subtitle": str(root / "captions.srt") if bundle.cues else None,
    }
    return _ASSEMBLE + "\nresult = assemble(project, " + ascii(fields) + ")\n"


class AssemblyReceipt(StrictModel):
    project_id: str = Field(min_length=1)
    timeline_id: str = Field(min_length=1)
    name: str = Field(pattern=r"^(?:videostudio|CamCat)-[0-9a-f]{12}-v[0-9]+$")
    frames: int = Field(gt=0, strict=True)


_ERRORS = {
    "wrong_project": "当前工程与目标工程不符。",
    "duplicate_exists": "已存在同名时间线，请先核对。",
    "creation_failed": "新时间线创建失败。",
    "canvas_mismatch": "目标帧率或分辨率不可用。",
    "caption_import": "字幕导入失败，交付包中保留了 SRT。",
    "video_import": "视频片段导入失败。",
    "audio_import": "音频分轨导入失败。",
    "render_busy": "当前工程正在渲染。",
    "render_target": "时间线与已核对的组装结果不符。",
    "render_settings": "渲染预设或输出设置不可用。",
    "render_job": "达芬奇没有创建渲染任务。",
    "unknown_job": "达芬奇没有返回该任务状态。",
}


def _data(value: Any) -> dict[str, Any]:
    data = value.get("result", value) if isinstance(value, dict) else value
    if not isinstance(data, dict):
        raise ResolveError("readback_failed", "达芬奇回读结果不完整。")
    problem = data.get("problem")
    if isinstance(problem, str) and problem in _ERRORS:
        raise ResolveError(problem, _ERRORS[problem])
    return data


def check_assembly(bundle: TimelineBundle, value: Any) -> AssemblyReceipt:
    data = _data(value)
    expected = {
        "video": [[s.start, s.start + s.frames] for s in bundle.shots],
        "audio": [[0, bundle.frames] for _ in bundle.audio],
        "captions": [[c.start, c.end, c.text] for c in bundle.cues],
    }
    if (
        data.get("restored") is not True
        or data.get("same_media") is not True
        or data.get("name") != bundle.name
        or data.get("frames") != bundle.frames
        or any(data.get(k) != v for k, v in expected.items())
    ):
        raise ResolveError(
            "readback_failed", f"回读不符，请检查 {bundle.name} 的切点、音轨及字幕。"
        )
    try:
        return AssemblyReceipt.model_validate(
            {k: data.get(k) for k in AssemblyReceipt.model_fields}
        )
    except ValidationError as exc:
        raise ResolveError("readback_failed", "回读缺少项目或时间线标识。") from exc


_RENDER = """
def render(project, data):
    if not project or project.GetUniqueId() != data["project_id"]:
        return {"problem": "wrong_project"}
    if project.IsRenderingInProgress():
        return {"problem": "render_busy"}
    selected = None
    for i in range(1, project.GetTimelineCount() + 1):
        item = project.GetTimelineByIndex(i)
        if item.GetUniqueId() == data["timeline_id"]:
            selected = item
            break
    if (not selected or selected.GetName() != data["name"] or
        selected.GetEndFrame() - selected.GetStartFrame() != data["frames"]):
        return {"problem": "render_target"}
    previous = project.GetCurrentTimeline()
    try:
        project.SetCurrentTimeline(selected)
        if project.GetCurrentTimeline().GetUniqueId() != selected.GetUniqueId():
            return {"problem": "render_target"}
        if not project.LoadRenderPreset(data["preset"]):
            return {"problem": "render_settings"}
        if project.GetCurrentRenderMode() != 1 and not project.SetCurrentRenderMode(1):
            return {"problem": "render_settings"}
        if not project.SetRenderSettings({
            "SelectAllFrames": True, "ExportAudio": True, "ExportVideo": True,
            "TargetDir": data["directory"], "CustomName": data["name"],
        }):
            return {"problem": "render_settings"}
        if project.GetCurrentTimeline().GetUniqueId() != selected.GetUniqueId():
            return {"problem": "render_target"}
        job_id = project.AddRenderJob()
        if not job_id:
            return {"problem": "render_job"}
    finally:
        if previous and project.GetCurrentTimeline().GetUniqueId() == selected.GetUniqueId():
            project.SetCurrentTimeline(previous)
    return {"job_id": job_id, "started": project.StartRendering([job_id], False)}
"""


class RenderJob(StrictModel):
    project_id: str = Field(min_length=1)
    job_id: str = Field(min_length=1)


class RenderStatus(RenderJob):
    status: str = Field(min_length=1)
    percent: float | None = Field(default=None, ge=0, le=100)


def render_script(receipt: AssemblyReceipt, directory: Path, preset: str) -> str:
    data = {**receipt.model_dump(), "directory": str(directory), "preset": preset}
    return _RENDER + "\nresult = render(project, " + ascii(data) + ")\n"


def read_job(receipt: AssemblyReceipt, value: Any) -> RenderJob:
    data = _data(value)
    job_id = data.get("job_id")
    if not isinstance(job_id, str) or not job_id:
        raise ResolveError("render_job", "回读缺少任务 ID，请检查达芬奇渲染队列。")
    if data.get("started") is not True:
        raise ResolveError("render_start", f"任务 {job_id} 已加入队列，尚未成功启动。")
    return RenderJob(project_id=receipt.project_id, job_id=job_id)


def status_script(job: RenderJob) -> str:
    return f"""
if not project or project.GetUniqueId() != {ascii(job.project_id)}:
    result = {{"problem": "wrong_project"}}
else:
    info = project.GetRenderJobStatus({ascii(job.job_id)})
    if info:
        result = {{"status": info.get("JobStatus"), "percent": info.get("CompletionPercentage")}}
    else:
        result = {{"problem": "unknown_job"}}
"""


def read_status(job: RenderJob, value: Any) -> RenderStatus:
    try:
        return RenderStatus.model_validate({**_data(value), **job.model_dump()})
    except ValidationError as exc:
        raise ResolveError("unknown_job", "无法识别任务进度。") from exc
