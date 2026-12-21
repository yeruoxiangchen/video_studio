"""One bounded Resolve operation. Only a duplicate is eligible for the V2 edit."""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from camcat.resolve.context import FramePosition, ResolveError
from camcat.resolve.overlay import OverlayPlan

# Sent to the native run_script sandbox. Every edit and its preconditions share one call.
# ImportMedia and AppendToTimeline act on the current project/timeline.
_WRITE = """
def overlay(project, job):
    def is_current(tl):
        active = project.GetCurrentTimeline()
        return active and active.GetUniqueId() == tl.GetUniqueId()

    def available(tl):
        for i in range(2, tl.GetTrackCount("video") + 1):
            if i == 2 and (tl.GetIsTrackLocked("video", i) or not tl.GetIsTrackEnabled("video", i)):
                return False
            for item in tl.GetItemListInTrack("video", i):
                if item.GetStart() < job["end"] and item.GetEnd() > job["start"]:
                    return False
        return True

    def layout(tl, kind, index):
        clips = []
        for piece in tl.GetItemListInTrack(kind, index):
            ref = piece.GetMediaPoolItem()
            clips.append((piece.GetStart(), piece.GetEnd(), piece.GetLeftOffset(),
                          ref.GetUniqueId() if ref else None))
        return (tl.GetIsTrackEnabled(kind, index), clips)

    def audio(tl):
        return [layout(tl, "audio", i) for i in range(1, tl.GetTrackCount("audio") + 1)]

    if not project or project.GetUniqueId() != job["project_id"]:
        return {"problem": "target_changed"}
    original = project.GetCurrentTimeline()
    if (not original or original.GetUniqueId() != job["timeline_id"]
        or original.GetStartFrame() != job["origin"] or original.GetEndFrame() != job["limit"]
        or str(original.GetSettings()["timelineFrameRate"]) != job["fps"]):
        return {"problem": "target_changed"}
    clip = original.GetCurrentVideoItem()
    if (not clip or clip.GetUniqueId() != job["clip_id"]
        or clip.GetTrackTypeAndIndex()[1] != 1
        or clip.GetStart() != job["start"] or clip.GetEnd() != job["end"]):
        return {"problem": "target_changed"}
    for i in range(1, project.GetTimelineCount() + 1):
        if project.GetTimelineByIndex(i).GetName() == job["name"]:
            return {"problem": "duplicate_exists"}
    if not available(original):
        return {"problem": "track_busy"}

    sounds = audio(original)
    primary = layout(original, "video", 1)
    branch = original.DuplicateTimeline(job["name"])
    if not branch or branch.GetUniqueId() == original.GetUniqueId():
        return {"problem": "duplicate_failed"}
    try:
        if branch.GetName() != job["name"]:
            return {"problem": "duplicate_failed"}
        if not is_current(branch):
            project.SetCurrentTimeline(branch)
        if (not is_current(branch) or layout(branch, "video", 1) != primary
            or audio(branch) != sounds):
            return {"problem": "duplicate_failed"}
        if branch.GetTrackCount("video") == 1 and not branch.AddTrack("video"):
            return {"problem": "track_busy"}
        if not available(branch):
            return {"problem": "track_busy"}
        pool = project.GetMediaPool()
        imported = pool.ImportMedia([{"FilePath": job["path"]}])
        if not imported or len(imported) != 1:
            return {"problem": "import_failed"}
        info = job["clip_info"]
        info["mediaPoolItem"] = imported[0]
        if not available(branch) or not is_current(branch):
            return {"problem": "target_changed"}
        added = pool.AppendToTimeline([info])
        if not added or len(added) != 1:
            return {"problem": "append_failed"}
        found = [piece for piece in branch.GetItemListInTrack("video", 2)
                 if piece.GetUniqueId() == added[0].GetUniqueId()]
        if len(found) != 1:
            return {"problem": "readback_failed"}
        item = found[0]
        report = {
            "copy_id": branch.GetUniqueId(), "copy_name": branch.GetName(),
            "original_id": original.GetUniqueId(), "track": item.GetTrackTypeAndIndex()[1],
            "start": item.GetStart(), "end": item.GetEnd(),
            "same_media": item.GetMediaPoolItem().GetUniqueId() == imported[0].GetUniqueId(),
            "audio_unchanged": audio(branch) == sounds and audio(original) == sounds,
            "v1_unchanged": (layout(branch, "video", 1) == primary
                             and layout(original, "video", 1) == primary),
        }
    finally:
        if is_current(branch):
            project.SetCurrentTimeline(original)
    report["restored"] = is_current(original)
    return report
"""


def apply_script(plan: OverlayPlan) -> str:
    spec = plan.spec
    target = spec.target
    if not target.clip or not target.clip.item_id:
        raise ResolveError("missing_ids", "请重新读取当前镜头。")
    fields = {
        "project_id": target.project_id,
        "timeline_id": target.timeline_id,
        "clip_id": target.clip.item_id,
        "origin": target.start_frame,
        "limit": target.end_frame,
        "fps": target.fps,
        "name": spec.copy_name,
        "path": str(plan.media_path),
        "start": spec.start_frame,
        "end": spec.start_frame + spec.frame_count,
        "clip_info": {
            "mediaType": 1,
            "trackIndex": 2,
            "startFrame": 0,
            "endFrame": spec.frame_count,
            "recordFrame": spec.start_frame,
        },
    }
    # ascii() emits a Python literal, including escaped quotes, control codes and Unicode.
    return _WRITE + "\nresult = overlay(project, " + ascii(fields) + ")\n"


class OverlayReceipt(BaseModel):
    model_config = ConfigDict(strict=True, frozen=True, extra="forbid")

    copy_id: str = Field(min_length=1)
    copy_name: str
    original_id: str
    track: int
    start: FramePosition
    end: FramePosition
    same_media: bool
    audio_unchanged: bool
    v1_unchanged: bool
    restored: bool


_PROBLEMS = {
    "target_changed": "当前工程、时间线或镜头已变化。",
    "track_busy": "V2 已锁定、已停用或上层轨道有重叠片段。",
    "duplicate_exists": "已存在同名副本，请先核对上次执行结果。",
    "duplicate_failed": "创建或切换副本失败。",
    "import_failed": "媒体池导入失败，请检查本地视频路径和编码。",
    "append_failed": "视频片段未成功追加到 V2。",
    "readback_failed": "回读与计划不符，请检查副本、原轨道和当前时间线。",
}


def verify_receipt(plan: OverlayPlan, value: Any) -> OverlayReceipt:
    spec = plan.spec
    data = value.get("result", value) if isinstance(value, dict) else value
    reason = data.get("problem") if isinstance(data, dict) else None
    if isinstance(reason, str) and reason in _PROBLEMS:
        raise ResolveError(reason, f"{_PROBLEMS[reason]} 计划副本为 {spec.copy_name}。")
    try:
        report = OverlayReceipt.model_validate(data)
    except ValidationError:
        report = None
    if (
        report
        and report.copy_id != report.original_id
        and report.original_id == spec.target.timeline_id
        and report.copy_name == spec.copy_name
        and report.track == 2
        and report.start == spec.start_frame
        and report.end == spec.start_frame + spec.frame_count
        and report.same_media
        and report.audio_unchanged
        and report.v1_unchanged
        and report.restored
    ):
        return report
    raise ResolveError("readback_failed", f"{_PROBLEMS['readback_failed']} {spec.copy_name}")
