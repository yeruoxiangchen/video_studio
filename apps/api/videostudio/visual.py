"""Bounded visual search over transient local cuts. No persistent embeddings."""

from __future__ import annotations

import math
import subprocess
from pathlib import Path
from typing import Any, Literal
from uuid import uuid4

import httpx
from camcat.agent.visual_edit import primary_segments
from camcat.domain.project import VideoSegment
from camcat.resolve.context import ResolveError
from camcat.resolve.stage import local_media
from camcat.schemas import EditingSessionResponse
from pydantic import BaseModel, Field, FiniteFloat, ValidationError

from videostudio.draft import shot_at
from videostudio.mcp_utils import jpeg


class Row(BaseModel):
    embedding: list[FiniteFloat] = Field(min_length=2048, max_length=2048)


class Embedding(BaseModel):
    model: Literal["Qwen/Qwen3-VL-Embedding-8B"]
    dimensions: Literal[2048]
    data: list[Row] = Field(min_length=1, max_length=1)


def vector(
    client: httpx.Client, *, query: str = "", image: bytes | None = None, video: bytes | None = None
) -> list[float]:
    fields = {"model": "Qwen/Qwen3-VL-Embedding-8B", "dimensions": "2048"}
    if query:
        fields["text"] = query
    media = {}
    if image:
        media["image"] = ("frame.jpg", image, "image/jpeg")
    if video:
        media["video"] = ("shot.mp4", video, "video/mp4")
    try:
        result = client.post(
            "/v1/embeddings", data=fields, files=media, headers={"X-Request-ID": str(uuid4())}
        )
        result.raise_for_status()
        values = Embedding.model_validate_json(result.content).data[0].embedding
    except (httpx.HTTPError, ValidationError) as exc:
        raise ResolveError("visual_search_failed", "请检查本机检索服务和访问配置。") from exc
    size = math.hypot(*values)
    if not size or not math.isfinite(size):
        raise ResolveError("invalid_embedding", "检索向量不可用。")
    return [x / size for x in values]


def sample(file: Path, clip: VideoSegment) -> bytes:
    # At most five seconds inside the selected take, without source sound or metadata.
    length = min(clip.source_duration_us, 5_000_000)
    offset = clip.source_start_us + (clip.source_duration_us - length) // 2
    result = subprocess.run(
        [
            "ffmpeg",
            "-nostdin",
            "-v",
            "error",
            "-protocol_whitelist",
            "file",
            "-ss",
            f"{offset / 1e6:.6f}",
            "-i",
            str(file),
            "-t",
            f"{length / 1e6:.6f}",
            "-map",
            "0:v:0",
            "-an",
            "-map_metadata",
            "-1",
            "-map_chapters",
            "-1",
            "-vf",
            "scale=448:448:force_original_aspect_ratio=decrease:force_divisible_by=2",
            "-r",
            "4",
            "-c:v",
            "libx264",
            "-threads",
            "2",
            "-pix_fmt",
            "yuv420p",
            "-preset",
            "veryfast",
            "-movflags",
            "frag_keyframe+empty_moov",
            "-f",
            "mp4",
            "pipe:1",
        ],
        capture_output=True,
        check=True,
        timeout=35,
    )
    return result.stdout


def visual_search(
    session: EditingSessionResponse,
    root: Path,
    key: str,
    query: str,
    reference_shot: int | None,
    first_shot: int,
    limit: int,
) -> dict[str, Any]:
    if not 1 <= limit <= 24 or len(query) > 256:
        raise ResolveError("invalid_query", "请检查查询和返回数量。")
    shot_at(session, first_shot)
    clips = primary_segments(session.state)
    sources = {s.source_id: s for s in session.state.sources}

    def media(clip: VideoSegment) -> Path:
        return local_media(root, sources[clip.source_id].storage_key)

    image = None
    if reference_shot is not None:
        reference = shot_at(session, reference_shot)
        image = jpeg(
            media(reference), reference.source_start_us + reference.source_duration_us // 2
        )
    rows: list[dict[str, Any]] = []
    with httpx.Client(
        base_url="http://127.0.0.1:18975",
        trust_env=False,
        timeout=60,
        headers={"Authorization": "Bearer " + key},
    ) as client:
        target = vector(client, query=query.strip(), image=image)
        page = clips[first_shot - 1 : first_shot + 23]
        for shot, clip in enumerate(page, first_shot):
            embedding = vector(client, video=sample(media(clip), clip))
            score = sum(a * b for a, b in zip(target, embedding, strict=True))
            rows.append(
                {
                    "shot": shot,
                    "source_id": clip.source_id,
                    "source_start_s": clip.source_start_us / 1e6,
                    "score": round(score, 6),
                }
            )
    rows.sort(key=lambda item: -float(item["score"]))
    return {
        "mode": "visual",
        "base_version": session.state_version,
        "clips": rows[:limit],
        "next_shot": first_shot + 24 if first_shot + 24 <= len(clips) else None,
    }
