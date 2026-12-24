from __future__ import annotations

import hashlib
from collections.abc import AsyncIterator, Sequence
from contextlib import asynccontextmanager
from copy import deepcopy
from datetime import UTC, datetime
from pathlib import Path
from typing import Annotated, Any, cast
from uuid import NAMESPACE_URL, UUID, uuid4, uuid5

import httpx
from fastapi import Depends, FastAPI, File, Form, Header, HTTPException, Query, Request, UploadFile
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, Response, StreamingResponse
from sqlalchemy import func, select, text
from sqlalchemy.orm import Session

from camcat.agent.errors import AgentInputError
from camcat.agent.graph import CamCatGraph, CamCatState
from camcat.agent.scope import editing_retrieval_filters
from camcat.agent.streaming import background_stream
from camcat.agent.trace import failure_node_trace
from camcat.config import Settings, get_settings
from camcat.database import SessionLocal, get_db
from camcat.domain.commands import EditCommandBatch
from camcat.domain.project import EditingProjectV2
from camcat.domain.reducer import CommandConflict
from camcat.domain.state_patch import PatchConflict
from camcat.editing.policies import MAX_SOURCE_UPLOADS, expiry_for_upload, explicit_source_range
from camcat.localization.agent import (
    AfterEditLocalization,
    AgentDispatchResponse,
    StreamEditRequest,
    dubbing_request,
    resolve_action,
)
from camcat.localization.api import create_localization_router
from camcat.localization.operations import current_localization, enqueue_localization
from camcat.localization.schemas import TranslateRequest
from camcat.localization.source_draft import prepare_edited_dialogue, source_draft_commands
from camcat.media.ffmpeg import MediaCommandError, probe
from camcat.models import (
    Asset,
    AssetStatus,
    AuditEvent,
    EditingSession,
    GraphRun,
    Job,
    JobKind,
    JobStatus,
    Project,
    Segment,
    StatePatch,
    StateVersion,
    utcnow,
)
from camcat.repositories import JobRepository, StateRepository, sanitize_job_error
from camcat.retrieval.milvus_store import MilvusSegmentStore
from camcat.retrieval.service import RetrievalService
from camcat.schemas import (
    AgentEditRequest,
    AgenticSearchResponse,
    CommandAuditResponse,
    CreateEditingSessionRequest,
    CreateProjectRequest,
    EditCommandBatchResponse,
    EditingSessionResponse,
    ErrorEnvelope,
    GraphRunResponse,
    ImportOpenMediaRequest,
    JobResponse,
    PageResponse,
    PatchResponse,
    ProjectResponse,
    RankedSegmentResponse,
    RenderRequest,
    RollbackRequest,
    SearchRequest,
    SourceMediaReference,
    SourceUploadResponse,
    VersionResponse,
    VideoResponse,
)
from camcat.security import AuthenticationError, authorize_library_import, resolve_owner
from camcat.services.narrative import NativeNarrativePlanner
from camcat.services.object_store import ObjectStore
from camcat.services.providers import (
    ProviderError,
    ProviderOutputError,
    QwenAsrClient,
    QwenChatClient,
    QwenEmbeddingClient,
    QwenRerankerClient,
)
from camcat.services.remote_media import (
    UnsafeRemoteMediaUrl,
    download_remote_media,
)
from camcat.services.render_delivery import delivery_key, enqueue_render
from camcat.services.telemetry import model_usage_summary
from camcat.services.video_generation import VideoGenerationService
from camcat.services.visual_edit_review import VisualEditReviewer


class Services:
    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self.object_store = ObjectStore(settings)
        self.milvus = MilvusSegmentStore(settings)
        self.embedding = QwenEmbeddingClient(settings)
        self.reranker = QwenRerankerClient(settings)
        self.llm = QwenChatClient(settings)
        self.asr = QwenAsrClient(settings)
        self.retrieval = RetrievalService(
            store=self.milvus,
            embedding=self.embedding,
            reranker=self.reranker,
            media_signer=self.object_store,
        )
        self.narrative = (
            NativeNarrativePlanner(settings, object_store=self.object_store)
            if settings.narrative_base_url
            else None
        )
        self.graph = CamCatGraph(
            llm=self.llm,
            retrieval=self.retrieval,
            narrative=self.narrative,
            visual_reviewer=(
                VisualEditReviewer(settings, object_store=self.object_store)
                if settings.visual_analysis_base_url
                else None
            ),
            video_generation=(
                VideoGenerationService(settings, object_store=self.object_store)
                if settings.video_generation_url
                else None
            ),
            library_retrieval_enabled=settings.library_retrieval_enabled,
            videostudio_mcp_enabled=settings.videostudio_mcp_enabled,
            review_store=self.object_store,
            preview_root=Path(settings.runtime_dir) / "cut-previews",
        )


settings = get_settings()
services = Services(settings)


@asynccontextmanager
async def lifespan(_app: FastAPI) -> AsyncIterator[None]:
    Path(settings.runtime_dir).mkdir(parents=True, exist_ok=True)
    services.object_store.ensure_bucket()
    if settings.library_retrieval_enabled:
        services.milvus.ensure_collection()
    yield


app = FastAPI(
    title="剪辑工作台 API",
    version="0.1.0",
    description="Multimodal intelligent video editing harness",
    lifespan=lifespan,
    responses={
        status: {"model": ErrorEnvelope, "description": "CamCat error envelope"}
        for status in (400, 401, 403, 404, 409, 410, 413, 415, 422, 500, 502, 503, 504)
    },
)
app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.cors_origins,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.middleware("http")
async def request_id_middleware(request: Request, call_next: Any) -> Any:
    request_id = request.headers.get("X-Request-Id") or str(uuid4())
    request.state.request_id = request_id
    response = await call_next(request)
    response.headers["X-Request-Id"] = request_id
    return response


@app.exception_handler(PatchConflict)
async def patch_conflict_handler(request: Request, exc: PatchConflict) -> JSONResponse:
    return _error(
        request,
        status=409,
        code="state_version_conflict",
        message="编辑状态已被其他操作更新，请刷新后重试或重新应用补丁。",
        details={
            "expected_version": exc.expected_version,
            "current_version": exc.current_version,
            "current_patch": exc.current_patch,
        },
    )


@app.exception_handler(RequestValidationError)
async def validation_error_handler(request: Request, exc: RequestValidationError) -> JSONResponse:
    return _error(
        request,
        status=422,
        code="validation_error",
        message="请求参数不符合 API 合同。",
        details={"errors": exc.errors()},
    )


@app.exception_handler(HTTPException)
async def http_error_handler(request: Request, exc: HTTPException) -> JSONResponse:
    return _error(
        request,
        status=exc.status_code,
        code="http_error",
        message=str(exc.detail),
        details={},
    )


@app.exception_handler(LookupError)
async def lookup_error_handler(request: Request, exc: LookupError) -> JSONResponse:
    return _error(
        request,
        status=404,
        code="not_found",
        message=str(exc),
        details={},
    )


@app.exception_handler(Exception)
async def internal_error_handler(request: Request, _exc: Exception) -> JSONResponse:
    return _error(
        request,
        status=500,
        code="internal_error",
        message="服务器无法完成请求。",
        details={},
    )


@app.exception_handler(ProviderError)
async def provider_error_handler(request: Request, exc: ProviderError) -> JSONResponse:
    if exc.error_code == "context_budget_exceeded":
        status, message = 422, "当前工程上下文超出模型输入上限，请减少一次提交的素材或编辑范围。"
    elif isinstance(exc, ProviderOutputError):
        status, message = 502, "模型输出未满足编辑协议，本次编辑未保存。"
    elif exc.status_code in {401, 403}:
        status, message = 502, "本地模型服务鉴权配置无效，请检查服务配置。"
    elif exc.status_code == 408:
        status, message = 504, "模型生成超时，本次编辑未保存。"
    else:
        status, message = 503, "模型服务暂时不可用，本次编辑未保存。"
    return _error(request, status=status, code=exc.error_code, message=message, details=exc.details)


@app.exception_handler(AgentInputError)
async def agent_input_error_handler(request: Request, exc: AgentInputError) -> JSONResponse:
    return _error(
        request, status=422, code=exc.error_code, message=exc.public_message, details=exc.details
    )


@app.get("/health/live")
def live() -> dict[str, str]:
    return {"status": "ok"}


@app.get("/health/ready")
def ready(db: Session = Depends(get_db)) -> dict[str, str]:
    db.execute(text("SELECT 1"))
    services.object_store.healthcheck()
    if settings.library_retrieval_enabled:
        services.milvus.healthcheck()
        services.embedding.healthcheck()
        services.reranker.healthcheck()
    services.llm.healthcheck()
    services.asr.healthcheck()
    if services.narrative is not None:
        services.narrative.healthcheck()
    return {
        "status": "ready",
        "library_retrieval": "enabled" if settings.library_retrieval_enabled else "disabled",
        "translation": "dedicated" if settings.translation_base_url else "shared_planner",
    }


Db = Annotated[Session, Depends(get_db)]


def authenticated_owner(
    x_user_id: Annotated[str | None, Header(alias="X-User-Id")] = None,
    x_authenticated_user: Annotated[str | None, Header(alias="X-Authenticated-User")] = None,
    x_proxy_secret: Annotated[str | None, Header(alias="X-CamCat-Proxy-Secret")] = None,
) -> str:
    try:
        return resolve_owner(
            security_mode=settings.security_mode,
            local_user_id=settings.local_user_id,
            claimed_user_id=x_user_id,
            authenticated_user=x_authenticated_user,
            proxy_secret=x_proxy_secret,
            expected_proxy_secret=settings.trusted_proxy_secret.get_secret_value(),
        )
    except AuthenticationError as exc:
        raise HTTPException(401, str(exc)) from exc


Owner = Annotated[str, Depends(authenticated_owner)]
DEFAULT_SESSION_PAGE_SIZE = 50


def _require_library_admin(supplied_key: str | None) -> None:
    if not authorize_library_import(
        settings.security_mode,
        supplied_key,
        settings.library_admin_key.get_secret_value(),
    ):
        raise HTTPException(403, "长期素材导入需要素材库管理员权限")


@app.post("/api/v1/projects", response_model=ProjectResponse, status_code=201)
def create_project(request: CreateProjectRequest, db: Db, owner_id: Owner) -> ProjectResponse:
    project = Project(owner_id=owner_id, name=request.name.strip())
    db.add(project)
    db.commit()
    return ProjectResponse(
        project_id=project.id,
        name=project.name,
        created_at=project.created_at,
        updated_at=project.updated_at,
    )


@app.get("/api/v1/projects", response_model=PageResponse)
def list_projects(
    db: Db,
    owner_id: Owner,
    limit: int = 50,
    cursor: UUID | None = None,
    include_sessions: Annotated[
        bool, Query(description="Include each project's first page of editing sessions")
    ] = False,
) -> PageResponse:
    query = select(Project).where(Project.owner_id == owner_id)
    if cursor:
        query = query.where(Project.id > cursor)
    projects = db.scalars(query.order_by(Project.id).limit(min(100, max(1, limit)) + 1)).all()
    page, next_cursor = _slice_page(projects, limit)
    sessions = (
        _project_sessions(db, owner_id, [project.id for project in page])
        if include_sessions and page
        else {}
    )
    return PageResponse(
        items=[
            ProjectResponse(
                project_id=item.id,
                name=item.name,
                created_at=item.created_at,
                updated_at=item.updated_at,
            ).model_dump(mode="json")
            | ({"sessions": sessions.get(item.id, [])} if include_sessions else {})
            for item in page
        ],
        next_cursor=next_cursor,
    )


@app.post("/api/v1/videos", response_model=VideoResponse, status_code=202)
def upload_video(
    db: Db,
    owner_id: Owner,
    file: UploadFile = File(...),
    license_name: str = Form(..., min_length=1, max_length=255),
    source_url: str = Form(..., min_length=1, max_length=2048),
    analysis_mode: str = Form("keyframes"),
    admin_key: Annotated[str | None, Header(alias="X-CamCat-Admin-Key")] = None,
) -> VideoResponse:
    _require_library_admin(admin_key)
    if not source_url.startswith(("http://", "https://")) or license_name == "user-provided":
        raise HTTPException(422, "长期素材必须提供可验证的 HTTP(S) 来源与非用户上传许可证")
    if not file.content_type or not file.content_type.startswith("video/"):
        raise HTTPException(415, "仅支持视频文件")
    if analysis_mode not in {"keyframes", "per-second"}:
        raise HTTPException(422, "analysis_mode 仅支持 keyframes 或 per-second")
    upload_dir = Path(settings.runtime_dir) / "uploads"
    upload_dir.mkdir(parents=True, exist_ok=True)
    temporary = upload_dir / f"{uuid4()}.upload"
    size = _copy_upload(file, temporary, settings.upload_max_bytes)
    try:
        _validate_video_file(temporary)
        _enforce_owner_quota(db, owner_id, size)
    except Exception:
        temporary.unlink(missing_ok=True)
        raise
    deterministic_asset_id = uuid5(NAMESPACE_URL, f"camcat-asset:{source_url}:{license_name}")
    existing = db.get(Asset, deterministic_asset_id)
    if existing is not None:
        temporary.unlink(missing_ok=True)
        return _video_response(existing, db)
    asset = Asset(
        id=deterministic_asset_id,
        owner_id=owner_id,
        filename=Path(file.filename or "video.mp4").name,
        content_type=file.content_type,
        size_bytes=size,
        storage_key="pending",
        status=AssetStatus.UPLOADED,
        license_name=license_name,
        source_url=source_url,
    )
    db.add(asset)
    db.flush()
    asset.storage_key = f"originals/{asset.id}/{asset.filename}"
    try:
        services.object_store.upload_file(temporary, asset.storage_key, asset.content_type)
    finally:
        temporary.unlink(missing_ok=True)
    job = JobRepository(db).enqueue(
        owner_id=owner_id,
        kind=JobKind.INGEST_MEDIA,
        payload={"asset_id": str(asset.id), "analysis_mode": analysis_mode},
    )
    return _video_response(asset, db, job=job)


@app.post("/api/v1/narrated-reels", response_model=JobResponse, status_code=202)
def create_narrated_reel(
    db: Db,
    owner_id: Owner,
    brief: str = Form(..., min_length=1, max_length=12000),
    voice: UploadFile = File(...),
    pictures: list[UploadFile] = File(...),
    music: UploadFile | None = File(None),
    sounds: list[UploadFile] | None = File(None),
    duration: float | None = Form(None, ge=1, le=3600),
    vertical: bool = Form(True),
    fps: int = Form(30),
    versions: int = Form(3, ge=1, le=3),
) -> JobResponse:
    from tempfile import TemporaryDirectory

    from videostudio.narrated import Reel
    from videostudio.reel_job import media_name, validate_upload

    from camcat.rendering.fingerprint import MediaFingerprintError

    if not (1 <= len(pictures) <= 32) or len(sounds or []) > 16:
        raise HTTPException(422, "请上传 1 至 32 份画面素材，音效最多 16 个。")
    batch = str(uuid4())
    expires = expiry_for_upload(datetime.now(UTC))
    base = f"temporary/{owner_id}/{batch}/"
    incoming = Path(settings.runtime_dir) / "uploads"
    incoming.mkdir(parents=True, exist_ok=True)
    uploading = False
    try:
        with TemporaryDirectory(dir=incoming) as directory:
            media: list[dict[str, Any]] = []
            size = 0

            def put(file: UploadFile, kind: str) -> str:
                nonlocal size
                name = media_name(len(media) + 1, file.filename or "", kind)
                path = Path(directory) / name
                n = _copy_upload(file, path, settings.upload_max_bytes - size)
                validate_upload(path)
                size += n
                media.append(dict(filename=name, storage_key=base + name, size_bytes=n))
                return name

            reel = Reel.model_validate(
                dict(
                    brief=brief,
                    voice=put(voice, "audio"),
                    pictures=[put(p, "image") for p in pictures],
                    music=put(music, "audio") if music else None,
                    sounds=[put(s, "audio") for s in sounds or []],
                    width=1080 if vertical else 1920,
                    height=1920 if vertical else 1080,
                    duration=duration,
                    fps=fps,
                    versions=versions,
                )
            )
            _enforce_owner_quota(db, owner_id, size)
            uploading = True
            for item in media:
                services.object_store.upload_file(
                    Path(directory) / item["filename"],
                    item["storage_key"],
                    "application/octet-stream",
                    metadata={"kind": "user-source", "expires-at": expires.isoformat()},
                )
            job = JobRepository(db).enqueue(
                owner_id=owner_id,
                kind=JobKind.RENDER,
                payload=dict(
                    operation="narrate",
                    batch_id=batch,
                    expires_at=expires.isoformat(),
                    source_media=media,
                    reel=reel.model_dump(),
                ),
                expires_at=expires,
                idempotency_key=f"narrate:{batch}",
                max_attempts=1,
            )
    except Exception as exc:
        if uploading:
            services.object_store.delete_prefix(base)
        elif isinstance(exc, (ValueError, MediaFingerprintError)):
            raise HTTPException(422, "请检查文件格式、旁白时长及画面帧率。") from exc
        raise
    return _job_response(job)


@app.post("/api/v1/source-media", response_model=SourceUploadResponse, status_code=202)
def upload_source_media(
    db: Db,
    owner_id: Owner,
    files: list[UploadFile] = File(...),
    analysis_mode: str = Form("keyframes"),
) -> SourceUploadResponse:
    """Store user originals transiently; never create Asset/Segment/Milvus records."""
    if not files:
        raise HTTPException(422, "至少需要一个原始视频")
    if len(files) > MAX_SOURCE_UPLOADS:
        raise HTTPException(422, f"单次最多上传 {MAX_SOURCE_UPLOADS} 个原始视频")
    if analysis_mode not in {"keyframes", "per-second"}:
        raise HTTPException(422, "analysis_mode 仅支持 keyframes 或 per-second")
    created_at = datetime.now(UTC)
    expires_at = expiry_for_upload(created_at)
    batch_id = str(uuid4())
    upload_dir = Path(settings.runtime_dir) / "uploads" / batch_id
    upload_dir.mkdir(parents=True, exist_ok=True)
    source_media: list[dict[str, Any]] = []
    total_size = 0
    for upload in files:
        if not upload.content_type or not upload.content_type.startswith("video/"):
            raise HTTPException(415, "仅支持视频文件")
        media_id = str(uuid4())
        filename = Path(upload.filename or "source.mp4").name
        temporary = upload_dir / f"{media_id}.upload"
        size = _copy_upload(upload, temporary, settings.upload_max_bytes)
        try:
            _validate_video_file(temporary)
        except Exception:
            temporary.unlink(missing_ok=True)
            raise
        total_size += size
        if total_size > settings.upload_max_bytes:
            temporary.unlink(missing_ok=True)
            raise HTTPException(413, "本次视频总大小超过上传限制")
        try:
            _enforce_owner_quota(db, owner_id, total_size)
        except Exception:
            temporary.unlink(missing_ok=True)
            raise
        storage_key = f"temporary/{owner_id}/{batch_id}/{media_id}/{filename}"
        try:
            services.object_store.upload_file(
                temporary,
                storage_key,
                upload.content_type,
                metadata={"expires-at": expires_at.isoformat(), "kind": "user-source"},
            )
        finally:
            temporary.unlink(missing_ok=True)
        source_media.append(
            {
                "media_id": media_id,
                "filename": filename,
                "content_type": upload.content_type,
                "storage_key": storage_key,
                "expires_at": expires_at.isoformat(),
                "size_bytes": size,
            }
        )
    job = JobRepository(db).enqueue(
        owner_id=owner_id,
        kind=JobKind.ANALYZE_SOURCE,
        payload={
            "batch_id": batch_id,
            "analysis_mode": analysis_mode,
            "expires_at": expires_at.isoformat(),
            "source_media": source_media,
        },
        idempotency_key=f"source-analysis:{batch_id}",
        expires_at=expires_at,
    )
    return SourceUploadResponse(
        batch_id=batch_id,
        status=job.status.value,
        job_id=job.id,
        expires_at=expires_at,
        media=[
            SourceMediaReference(
                **item,
                playback_url=services.object_store.signed_url(
                    str(item["storage_key"]), expires_seconds=4 * 60 * 60
                ),
            )
            for item in source_media
        ],
    )


@app.post("/api/v1/videos/import", response_model=VideoResponse, status_code=202)
def import_open_media(
    request: ImportOpenMediaRequest,
    db: Db,
    owner_id: Owner,
    admin_key: Annotated[str | None, Header(alias="X-CamCat-Admin-Key")] = None,
) -> VideoResponse:
    _require_library_admin(admin_key)
    existing = db.scalar(
        select(Asset).where(
            Asset.source_url == str(request.source_url),
            Asset.license_name == request.license_name,
        )
    )
    if existing is not None:
        return _video_response(existing, db)
    upload_dir = Path(settings.runtime_dir) / "imports"
    upload_dir.mkdir(parents=True, exist_ok=True)
    temporary = upload_dir / f"{uuid4()}.mp4"
    try:
        try:
            downloaded = download_remote_media(
                str(request.download_url),
                temporary,
                maximum_bytes=settings.upload_max_bytes,
                accepted_content_prefixes=("video/", "application/octet-stream"),
            )
        except UnsafeRemoteMediaUrl as exc:
            raise HTTPException(422, str(exc)) from exc
        except httpx.HTTPError as exc:
            raise HTTPException(502, "远程素材服务暂时不可用") from exc
        _validate_video_file(temporary)
        _enforce_owner_quota(db, owner_id, downloaded.size_bytes)
        asset = Asset(
            id=uuid5(
                NAMESPACE_URL,
                f"camcat-asset:{request.source_url}:{request.license_name}",
            ),
            owner_id=owner_id,
            filename=Path(request.filename).name,
            content_type=downloaded.content_type,
            size_bytes=downloaded.size_bytes,
            storage_key="pending",
            status=AssetStatus.UPLOADED,
            license_name=request.license_name,
            source_url=str(request.source_url),
        )
        db.add(asset)
        db.flush()
        asset.storage_key = f"originals/{asset.id}/{asset.filename}"
        services.object_store.upload_file(temporary, asset.storage_key, downloaded.content_type)
        job = JobRepository(db).enqueue(
            owner_id=owner_id,
            kind=JobKind.INGEST_MEDIA,
            payload={"asset_id": str(asset.id)},
            idempotency_key=f"ingest:{request.source_url}:{request.license_name}",
        )
        return _video_response(asset, db, job=job)
    finally:
        temporary.unlink(missing_ok=True)


@app.get("/api/v1/videos", response_model=PageResponse)
def list_videos(
    db: Db, owner_id: Owner, limit: int = 50, cursor: UUID | None = None
) -> PageResponse:
    query = select(Asset).where(Asset.owner_id == owner_id)
    if cursor:
        query = query.where(Asset.id > cursor)
    assets = db.scalars(query.order_by(Asset.id).limit(min(100, max(1, limit)) + 1)).all()
    page, next_cursor = _slice_page(assets, limit)
    return PageResponse(
        items=[_video_response(asset, db).model_dump(mode="json") for asset in page],
        next_cursor=next_cursor,
    )


@app.get("/api/v1/videos/{video_id}", response_model=VideoResponse)
def get_video(video_id: UUID, db: Db, owner_id: Owner) -> VideoResponse:
    asset = db.scalar(select(Asset).where(Asset.id == video_id, Asset.owner_id == owner_id))
    if asset is None:
        raise HTTPException(404, "素材不存在")
    return _video_response(asset, db)


@app.get("/api/v1/jobs/{job_id}", response_model=JobResponse)
def get_job(job_id: UUID, db: Db, owner_id: Owner) -> JobResponse:
    job = db.scalar(select(Job).where(Job.id == job_id, Job.owner_id == owner_id))
    if job is None:
        raise HTTPException(404, "任务不存在")
    return _job_response(job)


@app.get("/api/v1/jobs", response_model=PageResponse)
def list_jobs(db: Db, owner_id: Owner, limit: int = 50, cursor: UUID | None = None) -> PageResponse:
    query = select(Job).where(Job.owner_id == owner_id)
    if cursor:
        query = query.where(Job.id > cursor)
    jobs = db.scalars(query.order_by(Job.id).limit(min(100, max(1, limit)) + 1)).all()
    page, next_cursor = _slice_page(jobs, limit)
    return PageResponse(
        items=[_job_response(item).model_dump(mode="json") for item in page],
        next_cursor=next_cursor,
    )


@app.post("/api/v1/jobs/{job_id}/cancel", response_model=JobResponse)
def cancel_job(job_id: UUID, db: Db, owner_id: Owner) -> JobResponse:
    job = db.scalar(select(Job).where(Job.id == job_id, Job.owner_id == owner_id))
    if job is None:
        raise HTTPException(404, "任务不存在")
    return _job_response(JobRepository(db).cancel(job))


@app.post("/api/v1/jobs/{job_id}/retry", response_model=JobResponse)
def retry_job(job_id: UUID, db: Db, owner_id: Owner) -> JobResponse:
    job = db.scalar(select(Job).where(Job.id == job_id, Job.owner_id == owner_id))
    if job is None:
        raise HTTPException(404, "任务不存在")
    try:
        return _job_response(JobRepository(db).retry(job))
    except ValueError as exc:
        raise HTTPException(409, str(exc)) from exc


def _job_response(job: Job) -> JobResponse:
    result = dict(job.result) if job.result else None
    if result and job.payload.get("operation") == "narrate":
        remaining = (
            min(3600, int((job.expires_at - utcnow()).total_seconds())) if job.expires_at else 0
        )
        if remaining <= 0:
            result = None
        else:
            result["output_url"] = services.object_store.signed_url(
                result["output_key"], expires_seconds=remaining
            )
            result["download_url"] = services.object_store.signed_download_url(
                result["output_key"], f"film-{job.id}.mp4", expires_seconds=remaining
            )
            result["project_url"] = services.object_store.signed_download_url(
                result["project_key"], f"project-{job.id}.zip", expires_seconds=remaining
            )
    elif result and result.get("output_key"):
        result["output_url"] = services.object_store.signed_url(str(result["output_key"]))
        result["download_url"] = services.object_store.signed_download_url(
            str(result["output_key"]), f"video-{job.id}.mp4"
        )
    if result and result.get("shotcut_archive_key"):
        remaining = 3600
        if expires_at := result.get("shotcut_expires_at"):
            remaining = min(
                remaining,
                int((datetime.fromisoformat(expires_at) - datetime.now(UTC)).total_seconds()),
            )
        if remaining > 0:
            result["shotcut_download_url"] = services.object_store.signed_download_url(
                str(result["shotcut_archive_key"]),
                f"shotcut-{job.id}.zip",
                expires_seconds=remaining,
            )
    if result and result.get("subtitle_key"):
        result["subtitle_url"] = services.object_store.signed_url(str(result["subtitle_key"]))
        if job.kind in {JobKind.TRANSLATE_SUBTITLES, JobKind.DUB_SUBTITLES}:
            result["subtitle_download_url"] = services.object_store.signed_download_url(
                str(result["subtitle_key"]), f"subtitles-{job.id}.srt"
            )
    if result and isinstance(result.get("audio"), list):
        result["audio"] = [
            {**item, "audio_url": services.object_store.signed_url(str(item["storage_key"]))}
            for item in result["audio"]
        ]
    if result and result.get("source_media"):
        result["source_media"] = [
            {
                **item,
                "playback_url": services.object_store.signed_url(
                    str(item["storage_key"]), expires_seconds=4 * 60 * 60
                ),
            }
            for item in result["source_media"]
        ]
    return JobResponse(
        job_id=job.id,
        kind=job.kind.value,
        status=job.status.value,
        progress=job.progress,
        result=result,
        error=job.error,
        created_at=job.created_at,
        started_at=job.started_at,
        finished_at=job.finished_at,
        attempts=job.attempts,
        max_attempts=job.max_attempts,
        checkpoint=job.checkpoint or {},
    )


def _edited_library_sources(document: dict[str, Any]) -> list[dict[str, Any]]:
    video_ids = {
        clip["source_id"]
        for track in document.get("timeline", {}).get("tracks", [])
        if track["type"] == "video"
        for clip in track["segments"]
    }
    return [
        ref
        for ref in document.get("sources", [])
        if ref["origin"] == "licensed_library" and ref["source_id"] in video_ids
    ]


def _library_previews(
    db: Session, documents: Sequence[dict[str, Any]]
) -> dict[tuple[str, str], dict[str, str]]:
    ids: set[UUID] = set()
    for doc in documents:
        for ref in _edited_library_sources(doc):
            try:
                ids.add(UUID(ref["source_id"]))
            except ValueError:
                continue
    if not ids:
        return {}
    # Editing uses the shared licensed catalogue. Only sign keys registered to real segments.
    rows = db.execute(
        select(Segment.id, Segment.storage_key, Asset.filename)
        .join(Asset, Asset.id == Segment.asset_id)
        .where(Segment.id.in_(ids))
    )
    return {
        (str(segment_id), key): {
            "filename": name,
            "playback_url": services.object_store.signed_url(key),
        }
        for segment_id, key, name in rows
    }


def _editing_session_response(
    db: Session,
    session: EditingSession,
    *,
    version: int,
    document: dict[str, Any],
    previews: dict[tuple[str, str], dict[str, str]] | None = None,
) -> EditingSessionResponse:
    """Add short-lived playback URLs without persisting them in version history."""
    state = deepcopy(document)
    metadata = state.setdefault("metadata", {})
    if metadata.get("code_revision"):
        from videostudio.code_edit import previous

        if previous(EditingProjectV2.model_validate(state)) is None:
            metadata.pop("code_revision")
    if previews is None:
        previews = _library_previews(db, [document])
    for ref in _edited_library_sources(state):
        preview = previews.get((ref["source_id"], ref["storage_key"]))
        if preview:
            ref.setdefault("metadata", {}).update(preview)
    generated_prefixes = tuple(
        f"{prefix}/localization/{session.id}/generated-video/"
        for prefix in ("temporary", "generated")
    )
    for ref in state.get("sources", []):
        if ref["origin"] == "generated_video" and ref["storage_key"].startswith(generated_prefixes):
            ref.setdefault("metadata", {})["playback_url"] = services.object_store.signed_url(
                ref["storage_key"]
            )
    for media in metadata.get("source_media") or []:
        storage_key = media.get("storage_key")
        if storage_key:
            media["playback_url"] = services.object_store.signed_url(
                str(storage_key), expires_seconds=60 * 60
            )
    for segment in metadata.get("source_segments") or []:
        storage_key = segment.get("storage_key")
        thumbnail_key = segment.get("thumbnail_key")
        if storage_key:
            segment["source_video_url"] = services.object_store.signed_url(
                str(storage_key), expires_seconds=60 * 60
            )
        if thumbnail_key:
            segment["thumbnail_url"] = services.object_store.signed_url(
                str(thumbnail_key), expires_seconds=60 * 60
            )
    return EditingSessionResponse(
        editing_session_id=session.id,
        state_version=version,
        state=EditingProjectV2.model_validate(state),
        updated_at=session.updated_at,
    )


def _project_sessions(
    db: Session, owner_id: str, project_ids: list[UUID]
) -> dict[UUID, list[dict[str, Any]]]:
    ranked = (
        select(
            EditingSession.id,
            func.row_number()
            .over(partition_by=EditingSession.project_id, order_by=EditingSession.id)
            .label("position"),
        )
        .where(
            EditingSession.owner_id == owner_id,
            EditingSession.project_id.in_(project_ids),
            EditingSession.deleted_at.is_(None),
        )
        .subquery()
    )
    query = (
        select(EditingSession, StateVersion)
        .select_from(EditingSession)
        .join(ranked, ranked.c.id == EditingSession.id)
        .join(
            StateVersion,
            (StateVersion.session_id == EditingSession.id)
            & (StateVersion.version == EditingSession.current_version),
        )
        .where(ranked.c.position <= DEFAULT_SESSION_PAGE_SIZE)
        .order_by(EditingSession.id)
    )
    sessions: dict[UUID, list[dict[str, Any]]] = {}
    rows = db.execute(query).all()
    previews = _library_previews(db, [state.document for _, state in rows])
    for session, state in rows:
        assert session.project_id is not None
        sessions.setdefault(session.project_id, []).append(
            _editing_session_response(
                db, session, version=state.version, document=state.document, previews=previews
            ).model_dump(mode="json")
        )
    return sessions


@app.post("/api/v1/search/agentic", response_model=AgenticSearchResponse)
def agentic_search(request: SearchRequest, db: Db, owner_id: Owner) -> AgenticSearchResponse:
    run = GraphRun(
        owner_id=owner_id,
        thread_id=request.thread_id,
        state=_redact_graph_state(request.model_dump(exclude_none=True)),
        node_trace=[],
        status=JobStatus.RUNNING,
    )
    db.add(run)
    db.commit()
    try:
        result = services.graph.invoke(
            CamCatState(
                mode="search",
                query_text=request.query_text or "",
                query_image_base64=request.query_image_base64 or "",
                explicit_filters=request.filters,
                top_k=request.top_k,
            )
        )
        run.state = _redact_graph_state(dict(result))
        run.node_trace = result.get("node_trace", [])
        run.status = JobStatus.SUCCEEDED
        run.finished_at = utcnow()
        db.commit()
        return _search_response(run, result, db)
    except Exception as exc:
        run.node_trace = failure_node_trace(exc) or run.node_trace
        run.status = JobStatus.FAILED
        run.error = sanitize_job_error(exc)
        run.finished_at = utcnow()
        db.commit()
        raise


@app.get("/api/v1/graph-runs", response_model=PageResponse)
def list_graph_runs(
    db: Db, owner_id: Owner, limit: int = 50, cursor: UUID | None = None
) -> PageResponse:
    query = select(GraphRun).where(GraphRun.owner_id == owner_id)
    if cursor:
        query = query.where(GraphRun.id > cursor)
    runs = db.scalars(query.order_by(GraphRun.id).limit(min(100, max(1, limit)) + 1)).all()
    page, next_cursor = _slice_page(runs, limit)
    return PageResponse(
        items=[_graph_run_response(item).model_dump(mode="json") for item in page],
        next_cursor=next_cursor,
    )


@app.get("/api/v1/graph-runs/{run_id}", response_model=GraphRunResponse)
def get_graph_run(run_id: UUID, db: Db, owner_id: Owner) -> GraphRunResponse:
    run = db.scalar(select(GraphRun).where(GraphRun.id == run_id, GraphRun.owner_id == owner_id))
    if run is None:
        raise HTTPException(404, "Graph Run 不存在")
    return _graph_run_response(run)


@app.get("/api/v1/graph-runs/{run_id}/search-result", response_model=AgenticSearchResponse)
def get_graph_run_search_result(run_id: UUID, db: Db, owner_id: Owner) -> AgenticSearchResponse:
    run = db.scalar(select(GraphRun).where(GraphRun.id == run_id, GraphRun.owner_id == owner_id))
    if run is None:
        raise HTTPException(404, "Graph Run 不存在")
    if run.status != JobStatus.SUCCEEDED:
        raise HTTPException(409, "Graph Run 尚未完成")
    return _search_response(run, cast(CamCatState, run.state), db)


@app.get("/api/v1/graph-runs/{run_id}/events")
def replay_graph_run_events(
    run_id: UUID, db: Db, owner_id: Owner, after: int = -1
) -> StreamingResponse:
    run = db.scalar(select(GraphRun).where(GraphRun.id == run_id, GraphRun.owner_id == owner_id))
    if run is None:
        raise HTTPException(404, "Graph Run 不存在")

    def replay() -> Any:
        failure = _graph_failure_message(run) if run.status == JobStatus.FAILED else None
        for index, item in enumerate(run.node_trace, start=1):
            if index > after:
                node_failed = item.get("status") == "failed"
                yield _sse(
                    "node_failed" if node_failed else "node_completed",
                    {
                        "graph_run_id": str(run.id),
                        "node": item.get("node_name"),
                        "status": item.get("status"),
                        "duration_ms": item.get("duration_ms"),
                        "message": failure if node_failed else f"{item.get('node_name')} 已完成",
                    },
                    event_id=index,
                )
        yield _sse(
            "run_status",
            {
                "graph_run_id": str(run.id),
                "status": run.status.value,
                "message": failure or f"Graph Run {run.status.value}",
            },
            event_id=len(run.node_trace) + 1,
        )

    return StreamingResponse(
        replay(), media_type="text/event-stream", headers={"Cache-Control": "no-cache"}
    )


@app.post("/api/v1/editing/sessions", response_model=EditingSessionResponse, status_code=201)
def create_editing_session(
    request: CreateEditingSessionRequest, db: Db, owner_id: Owner
) -> EditingSessionResponse:
    if (
        request.project_id is not None
        and db.scalar(
            select(Project.id).where(Project.id == request.project_id, Project.owner_id == owner_id)
        )
        is None
    ):
        raise HTTPException(404, "项目不存在")
    if (
        request.video_id is not None
        and db.scalar(
            select(Asset.id).where(Asset.id == request.video_id, Asset.owner_id == owner_id)
        )
        is None
    ):
        raise HTTPException(404, "素材不存在")
    source_media: list[dict[str, Any]] = []
    source_segments: list[dict[str, Any]] = []
    transient_expires_at: datetime | None = None
    if request.source_job_id is not None:
        source_job = db.scalar(
            select(Job).where(Job.id == request.source_job_id, Job.owner_id == owner_id)
        )
        if source_job is None or source_job.kind != JobKind.ANALYZE_SOURCE:
            raise HTTPException(404, "临时原片分析任务不存在")
        if source_job.status != JobStatus.SUCCEEDED or not source_job.result:
            raise HTTPException(409, "临时原片仍在分析中")
        expires_at = datetime.fromisoformat(
            str(source_job.result["expires_at"]).replace("Z", "+00:00")
        )
        if expires_at <= datetime.now(UTC):
            raise HTTPException(410, "临时原片已超过 4 小时保留期")
        source_media = list(source_job.result.get("source_media", []))
        source_segments = list(source_job.result.get("source_segments", []))
        transient_expires_at = expires_at
    audio_catalog = services.object_store.read_json("library/audio/catalog.json", default=[])
    if not isinstance(audio_catalog, list):
        raise RuntimeError("audio library catalog is invalid")
    session, state = StateRepository(db).create(
        owner_id=owner_id,
        goal=request.current_goal,
        asset_id=request.video_id,
        source_media=source_media,
        source_segments=source_segments,
        audio_library=cast(list[dict[str, Any]], audio_catalog),
        transient_expires_at=transient_expires_at,
        project_id=request.project_id,
    )
    return _editing_session_response(db, session, version=state.version, document=state.document)


@app.get("/api/v1/editing/sessions", response_model=PageResponse)
def list_editing_sessions(
    db: Db,
    owner_id: Owner,
    limit: int = DEFAULT_SESSION_PAGE_SIZE,
    cursor: UUID | None = None,
    project_id: UUID | None = None,
) -> PageResponse:
    query = select(EditingSession).where(
        EditingSession.owner_id == owner_id, EditingSession.deleted_at.is_(None)
    )
    if project_id:
        query = query.where(EditingSession.project_id == project_id)
    if cursor:
        query = query.where(EditingSession.id > cursor)
    sessions = db.scalars(
        query.order_by(EditingSession.id).limit(min(100, max(1, limit)) + 1)
    ).all()
    page, next_cursor = _slice_page(sessions, limit)
    items: list[dict[str, Any]] = []
    repository = StateRepository(db)
    current = [repository.current(session.id, owner_id=owner_id) for session in page]
    previews = _library_previews(db, [state.document for _, state in current])
    for session, state in current:
        items.append(
            _editing_session_response(
                db, session, version=state.version, document=state.document, previews=previews
            ).model_dump(mode="json")
        )
    return PageResponse(items=items, next_cursor=next_cursor)


@app.get("/api/v1/editing/sessions/{session_id}", response_model=EditingSessionResponse)
def get_editing_session(session_id: UUID, db: Db, owner_id: Owner) -> EditingSessionResponse:
    session, state = StateRepository(db).current(session_id, owner_id=owner_id)
    base_key = delivery_key(session_id, state.version)
    job_id = db.scalar(
        select(Job.id)
        .where(
            Job.owner_id == owner_id,
            Job.kind == JobKind.RENDER,
            (Job.idempotency_key == base_key)
            | Job.idempotency_key.startswith(base_key + ":shotcut:"),
        )
        .order_by(Job.created_at.desc())
        .limit(1)
    )
    return _editing_session_response(
        db, session, version=state.version, document=state.document
    ).model_copy(update={"render_job_id": job_id})


@app.delete("/api/v1/editing/sessions/{session_id}", status_code=204)
def delete_editing_session(session_id: UUID, db: Db, owner_id: Owner) -> Response:
    session = db.scalar(
        select(EditingSession).where(
            EditingSession.id == session_id, EditingSession.owner_id == owner_id
        )
    )
    if session is None:
        raise HTTPException(404, "剪辑会话不存在")
    session.deleted_at = utcnow()
    db.add(
        AuditEvent(
            owner_id=owner_id,
            project_id=session.project_id,
            editing_session_id=session.id,
            event_type="editing_session_deleted",
            metadata_json={"soft_deleted": True},
        )
    )
    db.commit()
    services.object_store.delete_prefix(f"temporary/localization/{session_id}/")
    services.object_store.delete_prefix(f"generated/localization/{session_id}/")
    return Response(status_code=204)


@app.get("/api/v1/editing/sessions/{session_id}/versions", response_model=PageResponse)
def list_state_versions(
    session_id: UUID, db: Db, owner_id: Owner, limit: int = 50, cursor: int | None = None
) -> PageResponse:
    StateRepository(db).current(session_id, owner_id=owner_id)
    query = select(StateVersion).where(StateVersion.session_id == session_id)
    if cursor is not None:
        query = query.where(StateVersion.version > cursor)
    versions = db.scalars(
        query.order_by(StateVersion.version).limit(min(100, max(1, limit)) + 1)
    ).all()
    bounded = min(100, max(1, limit))
    page = versions[:bounded]
    return PageResponse(
        items=[
            VersionResponse(
                version=item.version,
                document=EditingProjectV2.model_validate(item.document),
                created_at=item.created_at,
            ).model_dump(mode="json")
            for item in page
        ],
        next_cursor=str(page[-1].version) if len(versions) > bounded and page else None,
    )


@app.get("/api/v1/editing/sessions/{session_id}/patches", response_model=PageResponse)
def list_state_patches(
    session_id: UUID, db: Db, owner_id: Owner, limit: int = 50, cursor: UUID | None = None
) -> PageResponse:
    StateRepository(db).current(session_id, owner_id=owner_id)
    query = select(StatePatch).where(StatePatch.session_id == session_id)
    if cursor:
        query = query.where(StatePatch.id > cursor)
    patches = db.scalars(query.order_by(StatePatch.id).limit(min(100, max(1, limit)) + 1)).all()
    page, next_cursor = _slice_page(patches, limit)
    return PageResponse(
        items=[
            PatchResponse(
                patch_id=item.id,
                base_version=item.base_version,
                result_version=item.result_version,
                operations=item.operations,
                actor=item.actor,
                reason=item.reason,
                created_at=item.created_at,
            ).model_dump(mode="json")
            for item in page
        ],
        next_cursor=next_cursor,
    )


@app.get("/api/v1/editing/sessions/{session_id}/audit", response_model=PageResponse)
def list_audit_events(
    session_id: UUID, db: Db, owner_id: Owner, limit: int = 50, cursor: UUID | None = None
) -> PageResponse:
    StateRepository(db).current(session_id, owner_id=owner_id)
    query = select(AuditEvent).where(AuditEvent.editing_session_id == session_id)
    if cursor:
        query = query.where(AuditEvent.id > cursor)
    events = db.scalars(query.order_by(AuditEvent.id).limit(min(100, max(1, limit)) + 1)).all()
    page, next_cursor = _slice_page(events, limit)
    return PageResponse(
        items=[
            {
                "audit_event_id": str(item.id),
                "event_type": item.event_type,
                "metadata": item.metadata_json,
                "created_at": item.created_at.isoformat(),
            }
            for item in page
        ],
        next_cursor=next_cursor,
    )


@app.post(
    "/api/v1/editing/sessions/{session_id}/commands",
    response_model=EditCommandBatchResponse,
)
def apply_edit_commands(
    session_id: UUID, request: EditCommandBatch, db: Db, owner_id: Owner
) -> EditCommandBatchResponse:
    try:
        state, audit = StateRepository(db).apply_commands(
            session_id=session_id,
            owner_id=owner_id,
            base_version=request.base_version,
            commands=list(request.commands),
            actor=owner_id,
            reason=request.reason,
        )
    except CommandConflict as error:
        db.rollback()
        raise HTTPException(422, str(error)) from error
    session = db.get(EditingSession, session_id)
    assert session is not None
    return EditCommandBatchResponse(
        editing_session_id=session.id,
        state_version=state.version,
        state=_editing_session_response(
            db, session, version=state.version, document=state.document
        ).state,
        audit=CommandAuditResponse(
            patch_id=audit.patch_id,
            base_version=audit.base_version,
            result_version=audit.result_version,
            actor=audit.actor,
            reason=audit.reason,
        ),
        updated_at=session.updated_at,
    )


@app.post("/api/v1/editing/sessions/{session_id}/rollback", response_model=EditingSessionResponse)
def rollback_editing_session(
    session_id: UUID, request: RollbackRequest, db: Db, owner_id: Owner
) -> EditingSessionResponse:
    state = StateRepository(db).rollback(
        session_id=session_id,
        owner_id=owner_id,
        base_version=request.base_version,
        target_version=request.target_version,
    )
    session = db.get(EditingSession, session_id)
    assert session is not None
    return _editing_session_response(db, session, version=state.version, document=state.document)


@app.post("/api/v1/editing/sessions/{session_id}/agent/dispatch")
def dispatch_editing_agent(
    session_id: UUID, request: AgentEditRequest, db: Db, owner_id: Owner
) -> AgentDispatchResponse:
    session, version, project = current_localization(session_id, db, owner_id)
    if request.base_version != version.version:
        raise PatchConflict(expected_version=request.base_version, current_version=version.version)
    if services.settings.videostudio_mcp_enabled:
        from videostudio.program import code_request
        from videostudio.shotcut import requested

        if code_request(request.instruction) or requested(request.instruction):
            return AgentDispatchResponse(
                action="edit",
                message="按当前草稿准备剪辑工程。",
                session=_editing_session_response(
                    db, session, version=version.version, document=version.document
                ),
            )
    action = resolve_action(request.instruction, project, services.llm)
    if action.action in {"edit", "clarify"}:
        return AgentDispatchResponse(
            action=action.action,
            message=action.message,
            session=_editing_session_response(
                db, session, version=version.version, document=version.document
            ),
        )
    followup = AfterEditLocalization.model_validate(action.model_dump(exclude={"edit_instruction"}))
    _check_dubbing_support(followup)
    if action.edit_instruction:
        return AgentDispatchResponse(
            action="edit",
            edit_instruction=action.edit_instruction,
            after_edit=followup,
            message="先剪辑原片，再按剪辑后的时间线译制。",
            session=_editing_session_response(
                db, session, version=version.version, document=version.document
            ),
        )
    return _start_agent_localization(session_id, version.version, followup, db, owner_id)


def _check_dubbing_support(action: AfterEditLocalization) -> None:
    if action.action in {"dub", "translate_and_dub"} and (
        not settings.tts_base_url
        or not settings.tts_api_key.get_secret_value()
        or not settings.tts_model
        or not settings.tts_voice
        or action.target_language not in settings.tts_languages
    ):
        raise HTTPException(
            422, "当前配音服务仅支持 " + "、".join(settings.tts_languages) + "，可先单独翻译字幕"
        )


def _start_agent_localization(
    session_id: UUID,
    base_version: int,
    action: AfterEditLocalization,
    db: Session,
    owner_id: str,
    *,
    require_edited_video: bool = False,
    planned_from_upload: bool = False,
    commit: bool = True,
) -> AgentDispatchResponse:
    session, version, project = current_localization(session_id, db, owner_id)
    if version.version != base_version:
        raise PatchConflict(expected_version=base_version, current_version=version.version)
    if require_edited_video and not any(
        t.type == "video" and t.segments for t in project.timeline.tracks
    ):
        raise ValueError("剪辑没有生成视频片段，无法按剪辑结果译制")
    # The model never emits domain commands or a human review approval.
    commands = source_draft_commands(project, fit_dubbing=action.action == "translate_and_dub")
    if not commands and action.action == "translate_and_dub":
        edit_reason = (
            db.scalar(
                select(StatePatch.reason).where(
                    StatePatch.session_id == session_id,
                    StatePatch.result_version == version.version,
                    StatePatch.actor == "camcat-agent",
                )
            )
            if planned_from_upload or version.version == 2
            else None
        )
        commands = prepare_edited_dialogue(
            project,
            action.source_track_id,
            fresh_agent_edit=bool(edit_reason),
            use_recorded_speech=bool(
                edit_reason
                and explicit_source_range(edit_reason)
                and "原文字幕" in edit_reason
                and not any(
                    term in edit_reason for term in ("片头", "标题", "改写字幕", "改成字幕")
                )
            ),
        )
    if commands:
        version, _ = StateRepository(db).apply_commands(
            session_id=session_id,
            owner_id=owner_id,
            base_version=base_version,
            commands=commands,
            actor=owner_id,
            reason="准备用于 Agent 译制的视频和原文字幕",
        )
        project = EditingProjectV2.model_validate(version.document)
    metadata = project.metadata.get("localization", {})
    glossary = {
        **(metadata.get("glossary", {}) if isinstance(metadata, dict) else {}),
        **action.glossary,
    }
    tool_request = (
        dubbing_request(action, version=version.version)
        if action.action == "dub"
        else TranslateRequest(
            base_version=version.version,
            target_language=action.target_language,
            source_track_id=action.source_track_id,
            glossary=glossary,
        )
    )
    job = enqueue_localization(
        session_id,
        tool_request,
        db,
        owner_id,
        settings,
        automation=action.model_dump(mode="json"),
        commit=commit,
    )
    return AgentDispatchResponse(
        action=action.action,
        message="已提交译制任务，将写入草稿版本；完成后请在译制面板试听、审校。",
        session=_editing_session_response(
            db, session, version=version.version, document=version.document
        ),
        job=_job_response(job),
    )


@app.post("/api/v1/editing/sessions/{session_id}/agent", response_model=EditingSessionResponse)
def run_editing_agent(
    session_id: UUID, request: AgentEditRequest, db: Db, owner_id: Owner
) -> EditingSessionResponse:
    repository = StateRepository(db)
    session, current = repository.current(session_id, owner_id=owner_id)
    if request.base_version != current.version:
        raise PatchConflict(expected_version=request.base_version, current_version=current.version)
    run = GraphRun(
        owner_id=owner_id,
        thread_id=f"edit-{session_id}",
        editing_session_id=session_id,
        state={"instruction": request.instruction, "base_version": request.base_version},
        node_trace=[],
        status=JobStatus.RUNNING,
    )
    db.add(run)
    db.commit()
    try:
        result = services.graph.invoke(
            CamCatState(
                mode="edit",
                query_text=request.instruction,
                query_image_base64=request.query_image_base64 or "",
                explicit_filters=editing_retrieval_filters(
                    base_asset_id=str(session.asset_id) if session.asset_id else None
                ),
                top_k=request.top_k,
                current_document=current.document,
                base_version=current.version,
                session_id=str(session_id),
                owner_id=owner_id,
                persistence_reason=request.instruction,
            )
        )
        run.state = _redact_graph_state(dict(result))
        run.node_trace = result.get("node_trace", [])
        run.status = JobStatus.SUCCEEDED
        run.finished_at = utcnow()
        db.commit()
        db.refresh(session)
        return _editing_session_response(
            db,
            session,
            version=result["persisted_version"],
            document=result["persisted_document"],
        ).model_copy(
            update={
                "render_job_id": UUID(result["render_job_id"])
                if result.get("render_job_id")
                else None
            }
        )
    except Exception as exc:
        db.rollback()
        failed_run = db.get(GraphRun, run.id)
        if failed_run is not None:
            failed_run.node_trace = failure_node_trace(exc) or failed_run.node_trace
            failed_run.status = JobStatus.FAILED
            failed_run.error = sanitize_job_error(exc)
            failed_run.finished_at = utcnow()
            db.commit()
        raise


@app.post("/api/v1/editing/sessions/{session_id}/agent/stream")
def stream_editing_agent(
    session_id: UUID, request: StreamEditRequest, db: Db, owner_id: Owner
) -> StreamingResponse:
    from videostudio.program import code_request

    code_brief = code_request(request.instruction) if not request.shotcut_plan else None
    code_mode = request.code_mode or bool(code_brief)
    if code_mode and (not services.settings.videostudio_mcp_enabled or request.after_edit):
        raise HTTPException(status_code=422, detail="请启用 MCP 并单独提交代码剪辑需求。")
    if request.shotcut_plan is not None:
        if not services.settings.videostudio_mcp_enabled:
            raise HTTPException(status_code=409, detail="当前服务尚未开启 Shotcut。")
        if request.after_edit or request.query_image_base64:
            raise HTTPException(status_code=422, detail="按参数剪辑时请单独提交参考图或译制需求。")
    if request.after_edit:
        _check_dubbing_support(request.after_edit)
    repository = StateRepository(db)
    session, current = repository.current(session_id, owner_id=owner_id)
    if request.base_version != current.version:
        raise PatchConflict(expected_version=request.base_version, current_version=current.version)
    planning_document = current.document
    plan_version = current.version
    if (
        request.after_edit
        and request.after_edit.action in {"translate", "translate_and_dub"}
        and explicit_source_range(request.instruction)
        and any(
            t["track_id"] == "localization-originals"
            for t in current.document["timeline"]["tracks"]
        )
    ):
        reasons = db.scalars(
            select(StatePatch.reason)
            .where(StatePatch.session_id == session_id)
            .order_by(StatePatch.result_version)
        ).all()
        # Only a machine-built whole-source draft can be replanned from the upload.
        # Keep hand edits, reviewed versions and other tracks on the normal revision path.
        if (
            reasons
            and reasons[0]
            in {
                "载入原片与识别字幕，用于 Agent 译制",
                "准备用于 Agent 译制的视频和原文字幕",
            }
            and all(reason.startswith("Apply localization job ") for reason in reasons[1:])
        ):
            upload = db.scalar(
                select(StateVersion).where(
                    StateVersion.session_id == session_id, StateVersion.version == 1
                )
            )
            if upload and not upload.document["timeline"]["tracks"]:
                planning_document, plan_version = upload.document, upload.version
    run = GraphRun(
        owner_id=owner_id,
        thread_id=f"edit-{session_id}",
        editing_session_id=session_id,
        state={"instruction": request.instruction, "base_version": request.base_version},
        node_trace=[],
        status=JobStatus.RUNNING,
    )
    db.add(run)
    db.commit()

    run_id = run.id

    def events(db: Session) -> Any:
        run = db.get(GraphRun, run_id)
        session = db.get(EditingSession, session_id)
        if run is None or session is None:
            raise RuntimeError("剪辑上下文已不存在")
        yield _sse(
            "run_started",
            {"graph_run_id": str(run.id), "message": "已建立剪辑上下文，开始理解需求"},
            event_id=0,
        )
        final_state: CamCatState | None = None
        emitted_nodes = 0
        try:
            for state in services.graph.stream(
                CamCatState(
                    mode="edit",
                    query_text=code_brief or request.instruction,
                    code_mode=code_mode,
                    query_image_base64=request.query_image_base64 or "",
                    explicit_filters=editing_retrieval_filters(
                        base_asset_id=str(session.asset_id) if session.asset_id else None
                    ),
                    top_k=request.top_k,
                    current_document=planning_document,
                    plan_version=plan_version,
                    base_version=current.version,
                    session_id=str(session_id),
                    owner_id=owner_id,
                    persistence_reason=request.instruction,
                    defer_render=bool(request.after_edit),
                    shotcut_plan=request.shotcut_plan.model_dump(mode="json")
                    if request.shotcut_plan is not None
                    else None,
                )
            ):
                final_state = cast(CamCatState, state)
                trace = list(state.get("node_trace", []))
                run.node_trace = trace
                if state.get("generation_attempts") or state.get("shot_repair_history"):
                    receipts = {
                        key: state[key]
                        for key in (
                            "generation_attempts",
                            "shot_repair_history",
                            "visual_review_history",
                        )
                        if key in state
                    }
                    if "shot_repair_history" in receipts:
                        receipts["shot_repair_history"] = [
                            {
                                **{
                                    k: step[k]
                                    for k in ("action", "source_id", "result_source_id", "job_id")
                                    if k in step
                                },
                                "tool": step.get("observation", {}).get("tool"),
                            }
                            for step in receipts["shot_repair_history"]
                        ]
                    run.state = {**(run.state or {}), **_redact_graph_state(receipts)}
                db.commit()
                for item in trace[emitted_nodes:]:
                    yield _sse(
                        "node_completed",
                        {
                            "graph_run_id": str(run.id),
                            "node": item.get("node_name"),
                            "status": item.get("status"),
                            "duration_ms": item.get("duration_ms"),
                            "mcp_calls": item.get("mcp_calls", []),
                            "message": _node_message(str(item.get("node_name", "")), state),
                        },
                        event_id=emitted_nodes + 1,
                    )
                emitted_nodes = len(trace)
            if final_state is None:
                raise RuntimeError("agent graph returned no state")
            run_state = _redact_graph_state(dict(final_state))
            if request.after_edit:
                # The graph persists its version in a separate SQLAlchemy session.
                db.refresh(session)
                yield _sse(
                    "editing_saved",
                    {"graph_run_id": str(run.id), "message": "剪辑已保存，正在按新时间线提交译制"},
                )
                localization = _start_agent_localization(
                    session_id,
                    final_state["persisted_version"],
                    request.after_edit,
                    db,
                    owner_id,
                    require_edited_video=True,
                    planned_from_upload=plan_version == 1,
                    commit=False,
                )
                assert localization.job is not None
                run_state["localization_job_id"] = str(localization.job.job_id)
            run.state = run_state
            run.node_trace = final_state.get("node_trace", [])
            run.status = JobStatus.SUCCEEDED
            run.finished_at = utcnow()
            db.commit()
            db.refresh(session)
            yield _sse(
                "completed",
                {
                    "graph_run_id": str(run.id),
                    "localization_job_id": run_state.get("localization_job_id"),
                    "render_job_id": run_state.get("render_job_id"),
                    "message": "剪辑命令已通过 Domain Command CAS 原子写入",
                    "session": _editing_session_response(
                        db,
                        session,
                        version=final_state["persisted_version"],
                        document=final_state["persisted_document"],
                    ).model_dump(mode="json"),
                    "agent_run": _search_response(run, final_state, db).model_dump(mode="json"),
                },
            )
        except Exception as exc:
            db.rollback()
            failed = db.get(GraphRun, run.id)
            trace = failure_node_trace(exc)
            public_error = getattr(exc, "public_message", None) or sanitize_job_error(exc)
            if failed is not None:
                failed.node_trace = trace or failed.node_trace
                failed.status = JobStatus.FAILED
                failed.error = public_error
                failed.finished_at = utcnow()
                db.commit()
                public_error = _graph_failure_message(failed)
            yield _sse(
                "failed",
                {
                    "graph_run_id": str(run.id),
                    "message": public_error,
                    "node": trace[-1].get("node_name") if trace else None,
                    "status": "failed",
                    "code": getattr(exc, "error_code", "agent_failed"),
                    "details": getattr(exc, "details", {}),
                },
            )

    def produce() -> Any:
        with SessionLocal() as worker_db:
            yield from events(worker_db)

    try:
        stream = background_stream(produce)
    except RuntimeError as exc:
        run.status = JobStatus.FAILED
        run.error = str(exc)
        run.finished_at = utcnow()
        db.commit()
        raise HTTPException(503, str(exc)) from exc

    return StreamingResponse(
        stream,
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


@app.post(
    "/api/v1/editing/sessions/{session_id}/render", response_model=JobResponse, status_code=202
)
def render_editing_session(
    session_id: UUID, request: RenderRequest, db: Db, owner_id: Owner
) -> JobResponse:
    _, current = StateRepository(db).current(session_id, owner_id=owner_id)
    if current.version != request.base_version:
        raise PatchConflict(expected_version=request.base_version, current_version=current.version)
    try:
        job = enqueue_render(db, session_id, owner_id, current.document, request)
    except ValueError as error:
        raise HTTPException(422, str(error)) from error
    return JobResponse(
        job_id=job.id,
        kind=job.kind.value,
        status=job.status.value,
        progress=job.progress,
        created_at=job.created_at,
    )


def _sse(event: str, payload: dict[str, Any], event_id: int | None = None) -> str:
    import json

    prefix = f"id: {event_id}\n" if event_id is not None else ""
    return f"{prefix}event: {event}\ndata: {json.dumps(payload, ensure_ascii=False)}\n\n"


def _node_message(node: str, state: dict[str, Any]) -> str:
    if node == "code_edit":
        return str(state["code_review"]["summary"])
    if node == "shotcut_edit":
        count = len(state["shotcut_plan"]["actions"])
        return f"已规划 {count} 项操作，正在为 Shotcut 准备工程和成片。"
    if node == "plan_film":
        return f"已规划 {len(state['film_plan']['scenes'])} 个镜头，正在准备素材。"
    if node == "assemble_film":
        return "初剪已完成，正在审看画面和检查音轨。"
    if node == "review_cut":
        return str(state["cut_review"]["summary"])
    if node == "videostudio":
        if state.get("domain_commands"):
            return "videostudio 已完成局部编辑，正在校验时间线"
        return "正在按完整需求规划剪辑"
    if state.get("spoken_edges") and node in {"plan_query", "retrieve_material"}:
        return {
            "plan_query": "按当前版本定位片头片尾台词",
            "retrieve_material": "沿用现有镜头与原声时码",
        }[node]
    if state.get("standalone_generation_us") and node in {"plan_query", "retrieve_material"}:
        return "正在根据场景描述规划生成镜头"
    if state.get("intent", {}).get("opening_cutaway_source") == "generate":
        if node == "plan_query":
            return "已定位片头边界，开始规划和生成替换画面"
        if node == "retrieve_material":
            return "沿用原片切回点和解说，准备生成新画面"
    if node == "generate_video":
        model = state.get("generated_video_source", {}).get("metadata", {}).get("generation_model")
        label = f"{model} " if model else ""
        return f"{label}已生成镜头，正在核对画面和时间线"
    if node == "review_visual_edit":
        feedback = state.get("visual_feedback", {})
        if feedback.get("verdict") == "matches":
            return "已核对目标镜头的实际画面，视觉要求通过"
        return "视觉质检需要修稿。" + str(feedback.get("evidence", ""))
    if node == "repair_generated_shot":
        item = (state.get("shot_repair_history") or [{}])[-1]
        return "已按画面复核选择修复动作。" + str(item.get("reason", ""))
    if node == "revise_visual_edit":
        if state.get("visual_action") == "search_material":
            return "已根据视觉质检结果补查素材"
        return "已试换目标镜头，正在复检"
    messages = {
        "understand_requirement": "已解析发布目标、节奏与画幅",
        "plan_query": "已规划素材库多路召回策略",
        "retrieve_material": f"已检索并重排 {len(state.get('ranked_materials', []))} 个补充素材",
        "select_cutaway_material": (
            "素材库未找到合适镜头，按要求生成补充画面"
            if state.get("cutaway_generate")
            else "已为片头选出资料镜头"
        ),
        "generate_edit_plan": f"已生成 {len(state.get('domain_commands', []))} 条领域命令",
        "generate_subtitles": "已把字幕写入文字轨命令",
        "validate_project": "已模拟命令并校验 V2 工程与乐观锁输入",
    }
    return messages.get(node, f"{node} 已完成")


def _copy_upload(upload: UploadFile, target: Path, maximum: int) -> int:
    size = 0
    try:
        with target.open("wb") as destination:
            while chunk := upload.file.read(1024 * 1024):
                size += len(chunk)
                if size > maximum:
                    raise HTTPException(413, "视频超过上传大小限制")
                destination.write(chunk)
    except Exception:
        target.unlink(missing_ok=True)
        raise
    if size == 0:
        target.unlink(missing_ok=True)
        raise HTTPException(422, "视频文件为空")
    return size


def _validate_video_file(path: Path) -> None:
    with path.open("rb") as stream:
        signature = stream.read(16)
    recognized = (
        (len(signature) >= 8 and signature[4:8] == b"ftyp")
        or signature.startswith(b"\x1aE\xdf\xa3")
        or signature.startswith(b"\x00\x00\x01\xba")
    )
    if not recognized:
        path.unlink(missing_ok=True)
        raise HTTPException(415, "文件内容不是受支持的视频容器")
    try:
        metadata = probe(path)
    except MediaCommandError as exc:
        path.unlink(missing_ok=True)
        raise HTTPException(422, "ffprobe 无法验证视频流") from exc
    if metadata.width <= 0 or metadata.height <= 0:
        path.unlink(missing_ok=True)
        raise HTTPException(422, "视频尺寸无效")


def _enforce_owner_quota(db: Session, owner_id: str, incoming_bytes: int) -> None:
    permanent = int(
        db.scalar(
            select(func.coalesce(func.sum(Asset.size_bytes), 0)).where(Asset.owner_id == owner_id)
        )
        or 0
    )
    active_jobs = db.scalars(
        select(Job).where(Job.owner_id == owner_id, Job.expires_at > datetime.now(UTC))
    ).all()
    transient = sum(
        int(item.get("size_bytes", 0))
        for job in active_jobs
        for item in job.payload.get("source_media", [])
    )
    if permanent + transient + incoming_bytes > settings.upload_owner_quota_bytes:
        raise HTTPException(413, "用户媒体配额不足")


def _video_response(asset: Asset, db: Session, job: Job | None = None) -> VideoResponse:
    segment_count = int(
        db.scalar(select(func.count(Segment.id)).where(Segment.asset_id == asset.id)) or 0
    )
    if job is None:
        job = db.scalar(
            select(Job)
            .where(Job.payload["asset_id"].as_string() == str(asset.id))
            .order_by(Job.created_at.desc())
            .limit(1)
        )
    return VideoResponse(
        video_id=asset.id,
        status=asset.status.value,
        filename=asset.filename,
        segment_count=segment_count,
        duration_seconds=asset.duration_seconds,
        job_id=job.id if job else None,
        playback_url=services.object_store.signed_url(asset.storage_key),
        error=asset.error,
    )


def _search_response(run: GraphRun, state: CamCatState, db: Session) -> AgenticSearchResponse:
    ranked: list[RankedSegmentResponse] = []
    for item in state.get("ranked_materials", []):
        segment = db.get(Segment, UUID(item["segment_id"]))
        if segment is None:
            continue
        asset = db.get(Asset, segment.asset_id)
        if asset is None:
            continue
        ranked.append(
            RankedSegmentResponse(
                segment_id=segment.id,
                video_id=segment.asset_id,
                start_time=segment.start_time,
                end_time=segment.end_time,
                score=item["score"],
                reranker_score=item["reranker_score"],
                caption=segment.description_text,
                tags=segment.tags,
                route_scores=item["route_scores"],
                route_ranks=item["route_ranks"],
                thumbnail_url=services.object_store.signed_url(segment.thumbnail_key)
                if segment.thumbnail_key
                else None,
                source_video_url=services.object_store.signed_url(segment.storage_key),
                event_type=segment.event_type,
                risk_score=segment.risk_score,
                semantic_metadata=segment.semantic_metadata,
                license_name=asset.license_name,
                source_url=asset.source_url,
            )
        )
    return AgenticSearchResponse(
        graph_run_id=run.id,
        thread_id=run.thread_id,
        final_answer=state.get("final_answer", "检索已完成。"),
        route_sequence=state.get("route_sequence", []),
        node_trace=state.get("node_trace", []),
        ranked_segments=ranked,
    )


def _error(
    request: Request,
    *,
    status: int,
    code: str,
    message: str,
    details: dict[str, Any],
) -> JSONResponse:
    return JSONResponse(
        status_code=status,
        content={
            "error": {
                "code": code,
                "message": message,
                "details": details,
                "request_id": getattr(request.state, "request_id", "unknown"),
            }
        },
    )


def _redact_graph_state(state: dict[str, Any]) -> dict[str, Any]:
    redacted = dict(state)
    redacted.pop("shot_observations", None)
    redacted.pop("candidate_observations", None)
    image = redacted.pop("query_image_base64", None)
    if isinstance(image, str) and image:
        redacted["query_image_sha256"] = hashlib.sha256(image.encode()).hexdigest()
    for key in (
        "current_document",
        "persisted_document",
        "source_materials",
        "domain_commands",
        "simulated_document",
        "film_plan",
        "shotcut_plan",
        "visual_feedback",
        "generated_video_source",
        "generated_followup_source",
    ):
        sensitive = redacted.pop(key, None)
        if sensitive is not None:
            encoded = repr(sensitive).encode()
            redacted[f"{key}_sha256"] = hashlib.sha256(encoded).hexdigest()
    if "visual_review_history" in redacted:
        redacted["visual_review_history"] = [
            {key: value for key, value in item.items() if key != "evidence"}
            for item in redacted["visual_review_history"]
        ]
    return redacted


def _slice_page(items: Sequence[Any], limit: int) -> tuple[list[Any], str | None]:
    bounded = min(100, max(1, limit))
    page = list(items[:bounded])
    next_cursor = str(page[-1].id) if len(items) > bounded and page else None
    return page, next_cursor


def _graph_failure_message(run: GraphRun) -> str:
    stages = {
        "understand_requirement": "理解剪辑需求",
        "plan_query": "规划素材检索",
        "retrieve_material": "检索素材",
        "generate_video": "生成视频镜头",
        "generate_edit_plan": "生成剪辑计划",
        "select_cutaway_material": "选资料镜头",
        "generate_subtitles": "生成字幕",
        "validate_project": "校验时间线",
        "review_visual_edit": "核对目标镜头画面",
        "revise_visual_edit": "根据画面反馈修稿",
        "persistence": "保存剪辑",
    }
    node = next(
        (n.get("node_name") for n in reversed(run.node_trace) if n.get("status") == "failed"), None
    )
    stage = stages.get(str(node), "执行任务")
    reason = run.error or ""
    validation_headers = (
        "validation error for EditingProjectV2",
        "validation errors for EditingProjectV2",
    )
    if reason.endswith(validation_headers):
        reason = "时间线未通过校验。"
    return f"{stage}失败。{reason}"


def _graph_run_response(run: GraphRun) -> GraphRunResponse:
    return GraphRunResponse(
        graph_run_id=run.id,
        thread_id=run.thread_id,
        editing_session_id=run.editing_session_id,
        status=run.status.value,
        state={**(run.state or {}), "model_usage": model_usage_summary(run.node_trace or [])},
        node_trace=run.node_trace,
        error=_graph_failure_message(run) if run.status == JobStatus.FAILED else run.error,
        created_at=run.created_at,
        finished_at=run.finished_at,
    )


app.include_router(
    create_localization_router(
        settings,
        authenticated_owner,
        _job_response,
        _editing_session_response,
        services.object_store,
    )
)
