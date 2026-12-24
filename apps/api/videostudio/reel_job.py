"""Web media stays in the same four-hour store as uploaded single-source edits."""

from __future__ import annotations

import json
import re
import zipfile
from pathlib import Path
from typing import Any

from camcat.config import Settings
from camcat.models import Job, utcnow
from camcat.repositories import JobRepository
from camcat.services.object_store import ObjectStore
from PIL import Image

from videostudio.critic import Film
from videostudio.narrated import AUDIO, IMAGE, VIDEO, Reel, length
from videostudio.reel import narrate
from videostudio.reel_judge import Comparison


def media_name(index: int, filename: str, kind: str) -> str:
    source = Path(filename)
    suffix = source.suffix.lower()
    if suffix not in {"audio": AUDIO, "image": IMAGE | VIDEO}[kind]:
        raise ValueError(
            "音频支持 WAV、MP3、M4A 和 FLAC，画面支持 JPG、PNG、WebP、MP4、MOV 和 WebM。"
        )
    base = re.sub(r"[^\w-]+", "_", source.stem)[:90] or "media"
    return f"{index:03}-{base}{suffix}"


def validate_upload(path: Path) -> None:
    suffix = path.suffix.lower()
    if suffix in IMAGE:
        try:
            with Image.open(path, formats=["PNG", "JPEG", "WEBP"]) as image:
                if image.width * image.height > 40_000_000:
                    raise ValueError("单张图片最多四千万像素。")
                image.verify()
        except (OSError, SyntaxError, Image.DecompressionBombError) as exc:
            raise ValueError("无法解码图片，请检查图片格式。") from exc
    else:
        with path.open("rb") as file:
            magic = file.read(16)
        if not (
            magic[4:8] == b"ftyp"
            or magic.startswith((b"\x1aE\xdf\xa3", b"RIFF", b"ID3", b"fLaC"))
            or (len(magic) > 1 and magic[0] == 255 and magic[1] & 224 == 224)
        ):
            raise ValueError("请上传标准音视频文件。")
        length(path, "audio" if suffix in AUDIO else "video")


def run_job(
    job: Job, jobs: JobRepository, store: ObjectStore, folder: Path, settings: Settings
) -> dict[str, Any]:
    root = folder / "inputs"
    root.mkdir(parents=True)
    reel = Reel.model_validate(job.payload["reel"])
    prefix = f"temporary/{job.owner_id}/{job.payload['batch_id']}/"

    def progress(p: float) -> None:
        jobs.update_progress(job, p, lease_seconds=max(settings.job_lease_seconds, 600))
        if not job.expires_at or utcnow() >= job.expires_at:
            raise ValueError("旁白项目已过期。")

    progress(0.02)
    for row in job.payload["source_media"]:
        name = row["filename"]
        if Path(name).name != name or row["storage_key"] != prefix + name:
            raise ValueError("创作素材与当前项目不匹配。")
        store.download_file(row["storage_key"], root / name)
    cut = narrate(reel, root, folder / "cut", settings, progress)
    archive = folder / "project.zip"
    with zipfile.ZipFile(archive, "w", compression=zipfile.ZIP_DEFLATED) as z:
        for file in [cut.edl, *cut.project.rglob("*")]:
            if file.is_file() and not file.is_symlink():
                z.write(file, file.relative_to(cut.movie.parent))
    progress(0.98)
    review = json.loads((cut.project / "review.json").read_text())
    film = Film.model_validate_json((cut.project / "critic.json").read_bytes())
    comparison = cut.project / "comparison.json"
    selected = "original"
    count = 1
    strengths: set[str] = set()
    story_anchors = rewatched_pairs = cut_checks = 0
    searches = review.get("recovery", {}).get("searches", [])
    passages = review.get("passages", [])
    plan_path = cut.project / "long-plan.json"
    if plan_path.is_file():
        plan = json.loads(plan_path.read_text())
        selected = plan["selected"]
        count = len(plan["versions"])
    elif comparison.exists():
        result = Comparison.model_validate_json(comparison.read_bytes())
        selected = result.selection.selected
        count = len(result.metrics)
        story_anchors = len(result.arc)
        cut_checks = sum(pair.cut_check is not None for pair in result.matches)
        rewatched_pairs = sum(pair.rewatch is not None for pair in result.matches)
        for pair in result.matches:
            if all(k not in result.selection.excluded for k in [pair.a, pair.b]):
                strengths.update(key for key, winner in pair.votes().items() if winner == selected)
    out = prefix + "result/"
    info = {"expires-at": str(job.payload["expires_at"])}
    try:
        store.upload_file(cut.movie, out + "final.mp4", "video/mp4", metadata=info)
        store.upload_file(archive, out + "project.zip", "application/zip", metadata=info)
        progress(0.99)
    except Exception:
        store.delete_prefix(out)
        raise
    return dict(
        output_key=out + "final.mp4",
        project_key=out + "project.zip",
        duration_seconds=cut.frames / reel.fps,
        width=reel.width,
        height=reel.height,
        frames=cut.frames,
        shot_count=review["shot_count"],
        selected_edit=selected,
        long_form=plan_path.is_file(),
        revision_attempts=len(review.get("trials", [])),
        revision_accepted=sum(t["accepted"] for t in review.get("trials", []))
        if plan_path.is_file()
        else 0,
        edit_count=count,
        requested_versions=reel.versions,
        story_anchors=story_anchors,
        rewatched_pairs=rewatched_pairs,
        cut_checks=cut_checks,
        source_searches=len(searches),
        confirmed_clips=sum(bool(q["confirmed"]) for q in searches),
        passage_attempts=len(passages),
        passage_repairs=sum(bool(p["accepted"]) for p in passages),
        preferred_in=sorted(strengths),
        review_scenes=len(film.scenes),
        review_replays=len(film.findings),
        review_flags=len(film.flags) + len(film.pending),
        reviewed=len(review["observations"]),
        revised=review["revised"],
        files=[{"storage_key": out + s} for s in ("final.mp4", "project.zip")],
    )
