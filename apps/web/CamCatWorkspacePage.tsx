import React, { useCallback, useEffect, useMemo, useRef, useState } from "react";
import {combineEvidence, workflowPresentation} from "./src/workflowPresentation";
import { ShotcutPanel } from "./src/ShotcutPanel";
import type { ShotcutPlan } from "./src/camcatApi";
import {
  Activity,
  ArrowUp,
  Boxes,
  BriefcaseBusiness,
  Check,
  CheckCircle2,
  ChevronDown,
  ChevronRight,
  CircleAlert,
  CircleDot,
  Clock3,
  Download,
  FileText,
  Filter,
  Folder,
  HelpCircle,
  Image as ImageIcon,
  Loader2,
  Maximize2,
  Mic,
  MoreHorizontal,
  PanelRight,
  Pause,
  Play,
  Plus,
  Scissors,
  Search,
  Settings,
  SkipBack,
  SkipForward,
  Sparkles,
  StepBack,
  StepForward,
  Upload,
} from "lucide-react";
import {
  createCamCatApiClient,
  mapAgenticRunToWorkspace,
  runSearchAndPlan,
  userFacingErrorMessage,
  waitForJob,
  type AgenticSearchResponse,
  type AuditEvent,
  type DomainEditCommand,
  type EditingSessionResponse,
  type JobResponse,
  type ProjectResponse,
  type RenderJobResponse,
  type SourceUploadResponse,
  type UploadedVideoResponse,
  type WorkspaceTraceRow,
  traceLabel,
} from "./src/camcatApi";
import type { AudioTrack, TextTrack, VideoTrack } from "./src/generated/api";
import LocalizationPanel from "./src/LocalizationPanel";
import {previewMedia, selectPrimaryVideoSegments, selectSourceMedia, sessionSourceUrl} from "./src/previewMedia";
import type {OriginalClip} from "./src/originalAudioReview";

type EvidenceKind = "video" | "doc" | "image";
type EvidenceSelection = {id: string; version?: number; click: number};

type EvidenceItem = {
  id: string;
  title: string;
  meta: string;
  kind: EvidenceKind;
  active?: boolean;
  thumbnail?: string;
  videoId?: string;
  segmentId?: string;
  sourceVideoUrl?: string;
  startTime?: number;
  endTime?: number;
  score?: number;
};

type TimelineClip = {
  id: string;
  label: string;
  start: number;
  end: number;
  tone?: "neutral" | "blue" | "green";
};

type TimelineTrack = VideoTrack | TextTrack | AudioTrack;

function selectTracks(session?: EditingSessionResponse): TimelineTrack[] {
  return session?.state.timeline?.tracks ?? [];
}

function selectVideoTracks(session?: EditingSessionResponse): VideoTrack[] {
  return selectTracks(session).filter((track): track is VideoTrack => track.type === "video");
}

function selectTextSegments(session?: EditingSessionResponse) {
  return selectTracks(session)
    .filter((track): track is TextTrack => track.type === "text")
    .flatMap((track) => track.segments ?? []);
}

function canvasRatio(session?: EditingSessionResponse) {
  const width = session?.state.canvas?.width;
  const height = session?.state.canvas?.height;
  if (!width || !height) return "Auto";
  const divisor = (a: number, b: number): number => (b ? divisor(b, a % b) : a);
  const common = divisor(width, height);
  return `${width / common}:${height / common}`;
}

function semanticDurationSeconds(session?: EditingSessionResponse): number {
  const endUs = selectPrimaryVideoSegments(session).reduce((maximum, segment) => {
    const startUs = Number(segment.timeline_start_us ?? 0);
    const durationUs = Number(segment.timeline_duration_us ?? 0);
    return Math.max(maximum, startUs + durationUs);
  }, 0);
  return endUs / 1_000_000;
}

type WorkspaceStatus = "idle" | "uploading" | "searching" | "rendering" | "ready" | "error";
export type ProductPage = "editing" | "processing" | "render";

type StudioPanel = "media" | "editor" | "assistant";
const panels = {media: "素材与记录", editor: "画面与时间线", assistant: "剪辑助手"} as const;
type WorkspaceController = {
  panel: StudioPanel;
  setPanel: (panel: StudioPanel) => void;
  focusAssistant: () => void;
  api: ReturnType<typeof createCamCatApiClient>;
  apiBase: string;
  query: string;
  setQuery: (value: string) => void;
  codeMode: boolean;
  setCodeMode: (enabled: boolean) => void;
  status: WorkspaceStatus;
  error?: string;
  progress?: number;
  progressLabel?: string;
  searchDepth: "instant" | "deep";
  setSearchDepth: (value: "instant" | "deep") => void;
  analysisMode: "keyframes" | "per-second";
  setAnalysisMode: (value: "keyframes" | "per-second") => void;
  uploadedVideo?: UploadedVideoResponse;
  sourceUpload?: SourceUploadResponse;
  agentRun?: AgenticSearchResponse;
  renderResult?: RenderJobResponse;
  activeJob?: JobResponse;
  editingSession?: EditingSessionResponse;
  project?: ProjectResponse;
  page: ProductPage;
  auditEvents: AuditEvent[];
  queryImageName?: string;
  evidence: EvidenceItem[];
  traceRows: WorkspaceTraceRow[];
  canRender: boolean;
  evidenceSelection?: EvidenceSelection;
  handleSelectEvidence: (item: EvidenceItem) => void;
  handleUpload: (files: File[]) => Promise<void>;
  handleSearch: (plan?: ShotcutPlan) => Promise<void>;
  handleRender: () => Promise<void>;
  handleQueryImage: (file: File) => Promise<void>;
  handleRollback: () => Promise<void>;
  handleRefreshSession: () => Promise<void>;
  handleLocalizedRenderReady: (job: JobResponse) => void;
  handleReorderClip: (sourceId: string, targetId: string) => Promise<void>;
  handleTrimClip: (clipId: string) => Promise<void>;
  handleSplitClip: (clipId: string) => Promise<void>;
  handleRemoveSegment: (segmentId: string) => Promise<void>;
  showEditingPage: () => void;
  showProcessingPage: () => void;
  showRenderPage: () => void;
  handleCancelJob: () => Promise<void>;
  handleRetryJob: () => Promise<void>;
  onBack?: () => void;
};

const workflowSteps = ["Ingest", "Understand", "Plan", "Edit", "Render", "Review", "Export"];


export type CamCatWorkspacePageProps = {
  project?: ProjectResponse;
  initialSession?: EditingSessionResponse;
  initialPage?: ProductPage;
  initialInstruction?: string;
  onBack?: () => void;
};

export default function CamCatWorkspacePage(props: CamCatWorkspacePageProps) {
  const workspace = useWorkspaceController(props);

  return <AppShell workspace={workspace} />;
}

function useWorkspaceController({
  project,
  initialSession,
  initialPage = "editing",
  initialInstruction,
  onBack,
}: CamCatWorkspacePageProps): WorkspaceController {
  const env = (import.meta as unknown as { env?: Record<string, string | undefined> }).env ?? {};
  const apiBase = env.VITE_CAMCAT_API_BASE || "";
  const userId = env.VITE_CAMCAT_USER_ID ?? "camcat-local-user";
  const api = useMemo(() => createCamCatApiClient({ baseUrl: apiBase, userId }), [apiBase, userId]);
  const draftKey = `camcat:draft:${userId}:${project?.project_id ?? "new"}:${initialSession?.editing_session_id ?? "new"}`;
  const [query, updateQuery] = useState(() => {
    if (initialInstruction) return initialInstruction;
    try { return sessionStorage.getItem(draftKey) ?? ""; } catch { return ""; }
  });
  function setQuery(value: string) {
    updateQuery(value);
    try { sessionStorage.setItem(draftKey, value); } catch { /* Editing still works without storage. */ }
  }
  const initialSubmission = useRef(Boolean(initialInstruction));
  const [codeMode, setCodeMode] = useState(false);
  const searchInFlight = useRef(false);
  const [status, setStatus] = useState<WorkspaceStatus>("idle");
  const [error, setError] = useState<string>();
  const [progress, setProgress] = useState<number>();
  const [progressLabel, setProgressLabel] = useState<string>();
  const [searchDepth, setSearchDepth] = useState<"instant" | "deep">("instant");
  const [analysisMode, setAnalysisMode] = useState<"keyframes" | "per-second">("keyframes");
  const initialSourceMedia = selectSourceMedia(initialSession);
  const initialSourceSegments = (initialSession?.state.metadata?.source_segments ?? []) as Array<Record<string, unknown>>;
  const [pickedEvidence, setPickedEvidence] = useState<EvidenceSelection>();
  const [uploadedVideo, setUploadedVideo] = useState<UploadedVideoResponse | undefined>(() => {
    const first = initialSourceMedia[0];
    if (!first) return undefined;
    return {
      video_id: first.media_id,
      filename: first.filename,
      status: "ready",
      segment_count: initialSourceSegments.length,
      duration_seconds: initialSourceMedia.reduce((sum, item) => sum + (item.duration_seconds ?? 0), 0),
      playback_url: first.playback_url,
    };
  });
  const [sourceUpload, setSourceUpload] = useState<SourceUploadResponse>();
  const [liveTraceRows, setLiveTraceRows] = useState<WorkspaceTraceRow[]>([]);
  const [agentRun, setAgentRun] = useState<AgenticSearchResponse>();
  const [renderResult, setRenderResult] = useState<RenderJobResponse>();
  const [activeJob, setActiveJob] = useState<JobResponse>();
  const [page, setPage] = useState<ProductPage>(initialPage);
  const [panel, setPanel] = useState<StudioPanel>("editor");
  function focusAssistant() {
    setPage("editing");
    setPanel("assistant");
    requestAnimationFrame(() => document.getElementById("agent-query")?.focus());
  }
  const [editingSession, setEditingSession] = useState<EditingSessionResponse | undefined>(initialSession);
  const [auditEvents, setAuditEvents] = useState<AuditEvent[]>([]);
  useEffect(() => {
    const id = initialSession?.editing_session_id;
    const version = initialSession?.state_version;
    if (!id || !version || editingSession?.state_version !== version) return;
    let closed = false;
    void (async () => {
      const current = await api.getEditingSession(id);
      if (closed || searchInFlight.current || current.state_version !== version || !current.render_job_id) return;
      const job = await waitForJob(api.getJob, current.render_job_id, {
        onProgress: progress => {
          if (!closed && !searchInFlight.current) setActiveJob(progress);
        },
      });
      if (!closed && !searchInFlight.current && job.result?.state_version === version) setRenderResult(job);
    })().catch(() => { /* Opening the timeline still works if a previous export failed. */ });
    return () => { closed = true; };
  }, [api, initialSession?.editing_session_id, initialSession?.state_version, editingSession?.state_version]);
  const [queryImageBase64, setQueryImageBase64] = useState<string>();
  const [queryImageName, setQueryImageName] = useState<string>();

  const runView = useMemo(() => (agentRun ? mapAgenticRunToWorkspace(agentRun) : undefined), [agentRun]);
  const evidenceSelection = pickedEvidence?.version === editingSession?.state_version ? pickedEvidence : undefined;
  const evidence = useMemo<EvidenceItem[]>(() => {
    const savedMedia = selectSourceMedia(editingSession);
    const sourceMedia = savedMedia.length ? savedMedia : sourceUpload?.media ?? [];
    const uploadedEvidence: EvidenceItem[] = sourceMedia.length
      ? sourceMedia.map((media, index) => ({
          id: media.media_id,
          title: media.filename,
          meta: `用户原片 ${index + 1}/${sourceMedia.length} · 临时保留 4 小时`,
          kind: "video" as const,
          sourceVideoUrl: media.playback_url,
        }))
      : [];

    const savedCutaways: EvidenceItem[] = [];
    for (const ref of editingSession?.state.sources ?? []) {
      if ((ref.origin === "licensed_library" || ref.origin === "generated_video") && typeof ref.metadata?.playback_url === "string") {
        savedCutaways.push({id: ref.source_id, title: String(ref.metadata.filename ?? "资料画面"),
          meta: ref.origin === "generated_video" ? "AI 生成 · 已用于当前剪辑" : "素材库 · 已用于当前剪辑",
          kind: "video", sourceVideoUrl: ref.metadata.playback_url});
      }
    }
    return combineEvidence(uploadedEvidence, [...(runView?.evidence ?? []) as EvidenceItem[], ...savedCutaways],
      evidenceSelection?.id ?? selectPrimaryVideoSegments(editingSession)[0]?.source_id);
  }, [editingSession, runView, evidenceSelection, sourceUpload]);

  const traceRows = useMemo<WorkspaceTraceRow[]>(() => {
    const rows = runView?.trace.length ? runView.trace : [];
    if (uploadedVideo) {
      return [
        {
          time: "now",
          name: `media_workflow:${uploadedVideo.status ?? "uploaded"}`,
          status: uploadedVideo.status === "processing" ? "running" : "done",
        },
        ...liveTraceRows,
        ...rows,
      ];
    }
    return [...liveTraceRows, ...rows];
  }, [liveTraceRows, runView, uploadedVideo]);

  const canRender = Boolean(runView?.selectedSegment?.video_id || selectPrimaryVideoSegments(editingSession).length);

  async function handleUpload(files: File[]) {
    if (!files.length) return;
    setStatus("uploading");
    setError(undefined);
    setProgress(0);
    setProgressLabel("正在上传素材");
    setRenderResult(undefined);
    setPage("processing");

    try {
      const result = await api.uploadSourceMedia(files, analysisMode);
      setSourceUpload(result);
      setActiveJob(await api.getJob(result.job_id));
      const analysis = await waitForJob(api.getJob, result.job_id, {
            onProgress: (job) => {
              setActiveJob(job);
              setProgress(job.progress);
              setProgressLabel(
                job.status === "queued"
                  ? "等待原片分析 Worker"
                  : `正在检测场景、质量、重复镜头和语音 ${Math.round(job.progress * 100)}%`,
              );
            },
          });
      const analyzedMedia = (analysis.result?.source_media as SourceUploadResponse["media"] | undefined) ?? result.media;
      const completedUpload = { ...result, status: "succeeded", media: analyzedMedia };
      setSourceUpload(completedUpload);
      const session = await api.createEditingSession(undefined, query.trim() || "原片剪辑与译制", result.job_id, project?.project_id);
      setEditingSession(session);
      setAgentRun(undefined);
      setAuditEvents([]);
      const first = analyzedMedia[0];
      const completed: UploadedVideoResponse = {
        video_id: first.media_id,
        filename: files.length === 1 ? first.filename : `${first.filename} 等 ${files.length} 个原片`,
        status: "ready",
        segment_count: Number(analysis.result?.segment_count ?? 0),
        duration_seconds: analyzedMedia.reduce((sum, item) => sum + (item.duration_seconds ?? 0), 0),
        playback_url: first.playback_url,
      };
      setUploadedVideo(completed);
      setPickedEvidence(undefined);
      setProgress(1);
      setProgressLabel(`已分析 ${completed.segment_count} 个原片镜头；未写入素材库或向量库`);
      setStatus("ready");
    } catch (caught) {
      setError(errorMessage(caught));
      setStatus("error");
    }
  }

  async function followLocalization(sessionId: string, firstJob: JobResponse) {
    let job = firstJob;
    while (true) {
      setActiveJob(job);
      const completed = await waitForJob(api.getJob, job.job_id, {onProgress: current => {
        setActiveJob(current); setProgress(current.progress);
        setProgressLabel(`${current.kind === "translate_subtitles" ? "正在翻译字幕" : "正在生成配音"} · ${Math.round(current.progress * 100)}%`);
      }});
      const next = completed.result?.next_job_id;
      if (typeof next !== "string") break;
      job = await api.getJob(next);
    }
    const updated = await api.getEditingSession(sessionId);
    setEditingSession(updated);
    setAuditEvents((await api.getEditingSessionAudit(updated.editing_session_id)).items);
    setProgressLabel("译制草稿已写入时间线。打开“译制”可试听、校订并确认交付审校。");
    setStatus("ready");
  }

  async function handleSearch(shotcutPlan?: ShotcutPlan) {
    if (searchInFlight.current || ["uploading", "rendering"].includes(status)) return;
    const trimmedQuery = shotcutPlan
      ? "Shotcut 直接处理 · " + (shotcutPlan.actions.map(item => item.tool).join(" → ") || "导出工程")
      : query.trim();
    if (!trimmedQuery) {
      setError("请输入需要检索或剪辑的需求。");
      setStatus("error");
      return;
    }

    searchInFlight.current = true;
    setStatus("searching");
    setError(undefined);
    setRenderResult(undefined);

    try {
      setProgress(undefined);
      setLiveTraceRows([]);
      setProgressLabel("正在理解发布目标与叙事意图");
      let session = editingSession;
      let editInstruction = trimmedQuery;
      let afterEdit: Awaited<ReturnType<typeof api.dispatchAgentAction>>["after_edit"];
      if (!session && sourceUpload) {
        session = await api.createEditingSession(undefined, trimmedQuery, sourceUpload.job_id, project?.project_id);
        setEditingSession(session);
      }
      if (session && !shotcutPlan && !codeMode) {
        const dispatched = await api.dispatchAgentAction(session.editing_session_id, session.state_version, trimmedQuery);
        setEditingSession(dispatched.session);
        if (dispatched.action === "clarify") {
          setProgressLabel(dispatched.message || "请说明目标语言，以及需要翻译还是翻译并配音。");
          setStatus("ready");
          return;
        }
        if (dispatched.job) {
          setAgentRun(undefined);
          setProgressLabel(dispatched.message);
          await followLocalization(session.editing_session_id, dispatched.job);
          return;
        }
        editInstruction = dispatched.edit_instruction || trimmedQuery;
        afterEdit = dispatched.after_edit;
        if (afterEdit) setProgressLabel(dispatched.message);
      }
      const result = await runSearchAndPlan(api, {
        query: editInstruction,
        afterEdit,
        shotcutPlan,
        codeMode: codeMode && !shotcutPlan,
        sourceJobId: sourceUpload?.job_id,
        projectId: project?.project_id,
        currentSession: session,
        onSessionCreated: setEditingSession,
        queryImageBase64,
        topK: searchDepth === "deep" ? 16 : 8,
        onAgentEvent: (event) => {
          setProgressLabel(event.message);
          if (event.node) {
            const name = traceLabel(event.node, event.mcp_calls);
            setLiveTraceRows((previous) => [
              ...previous.filter((item) => item.name !== event.node && item.name !== name),
              {
                time: "now",
                name,
                status: event.status === "failed" ? "failed" : event.status === "completed" ? "done" : "running",
                elapsed: event.duration_ms ? `${Math.round(event.duration_ms)}ms` : undefined,
              },
            ]);
          }
        },
      });
      setAgentRun(result.agentRun);
      setEditingSession(result.editingSession);
      if (result.localizationJobId) {
        await followLocalization(result.editingSession.editing_session_id, await api.getJob(result.localizationJobId));
        return;
      }
      const audit = await api.getEditingSessionAudit(result.editingSession.editing_session_id);
      setAuditEvents(audit.items);
      if (result.renderJobId) {
        await followRender(result.renderJobId);
        return;
      }
      setProgressLabel(result.agentRun?.node_trace?.some(item => item.cut_review)
        ? undefined : "剪辑领域命令已持久化为新版本");
      setStatus("ready");
    } catch (caught) {
      setError(errorMessage(caught));
      setStatus("error");
    } finally {
      searchInFlight.current = false;
    }
  }

  useEffect(() => {
    if (!initialSubmission.current) return;
    initialSubmission.current = false;
    void handleSearch();
  }, [handleSearch]);

  async function handleRender() {
    const selectedSegment = runView?.selectedSegment;
    const sourceVideoId = selectedSegment?.video_id;

    if (!editingSession && (!selectedSegment || !sourceVideoId)) {
      setError("请先完成素材检索，再生成剪辑计划与 FFmpeg 输出。");
      setStatus("error");
      return;
    }

    setStatus("rendering");
    setError(undefined);
    setPage("render");

    try {
      let session = editingSession;
      if (!session) {
        session = await api.createEditingSession(sourceVideoId, query, sourceUpload?.job_id, project?.project_id);
        const completed = await api.runEditingAgentStream(
          session.editing_session_id,
          session.state_version,
          query,
          (event) => setProgressLabel(event.message),
          queryImageBase64,
        );
        session = completed.session;
        setAgentRun(completed.agentRun);
        setEditingSession(session);
        if (completed.renderJobId) {
          await followRender(completed.renderJobId);
          return;
        }
      }
      const queued = await api.renderEditingSession(session.editing_session_id, session.state_version);
      setActiveJob(queued);
      await followRender(queued.job_id);
    } catch (caught) {
      setError(errorMessage(caught));
      setStatus("error");
    }
  }

  async function followRender(jobId: string) {
    setStatus("rendering");
    const result = await waitForJob(api.getJob, jobId, {
      onProgress: job => {
        setActiveJob(job);
        setProgress(job.progress);
        setProgressLabel(renderCheckpointLabel(job));
      },
    });
    setActiveJob(result);
    setRenderResult(result);
    setProgressLabel("成片已通过完整解码和时间线验证，可以预览或下载。");
    setStatus("ready");
  }

  async function handleCancelJob() {
    if (!activeJob || !["queued", "running"].includes(activeJob.status)) return;
    try {
      const cancelled = await api.cancelJob(activeJob.job_id);
      setActiveJob(cancelled);
      setError("任务已取消，可以返回编辑或重试。");
      setStatus("error");
    } catch (caught) {
      setError(errorMessage(caught));
      setStatus("error");
    }
  }

  async function handleRetryJob() {
    if (!activeJob || !["failed", "cancelled", "dead_letter"].includes(activeJob.status)) return;
    setError(undefined);
    setStatus(activeJob.kind === "render" ? "rendering" : "uploading");
    try {
      const queued = await api.retryJob(activeJob.job_id);
      setActiveJob(queued);
      const completed = await waitForJob(api.getJob, queued.job_id, {
        onProgress: (job) => {
          setActiveJob(job);
          setProgress(job.progress);
        },
      });
      setActiveJob(completed);
      if (completed.kind === "render") setRenderResult(completed);
      setStatus("ready");
    } catch (caught) {
      setError(errorMessage(caught));
      setStatus("error");
    }
  }

  async function handleQueryImage(file: File) {
    if (!file.type.startsWith("image/")) {
      setError("查询参考图必须是图片文件。");
      setStatus("error");
      return;
    }
    setQueryImageBase64(await fileToDataUrl(file));
    setQueryImageName(file.name);
    setError(undefined);
  }

  const handleRefreshSession = useCallback(async () => {
    if (!editingSession) return;
    const agentBusy = searchInFlight.current;
    if (!agentBusy) setStatus("searching");
    try {
      const current = await api.getEditingSession(editingSession.editing_session_id);
      if (current.state_version !== editingSession.state_version) {
        setRenderResult(undefined);
        setAgentRun(undefined);
      }
      setEditingSession(current);
      setAuditEvents((await api.getEditingSessionAudit(current.editing_session_id)).items);
      setError(undefined);
      if (!agentBusy) {
        setProgressLabel("已加载最新版本，草稿修改已保留。");
        setStatus("ready");
      }
    } catch (caught) {
      setError(errorMessage(caught));
      setStatus("error");
    }
  }, [api, editingSession]);

  async function handleRollback() {
    if (!editingSession || editingSession.state_version <= 1) return;
    setStatus("searching");
    try {
      const rolledBack = await api.rollbackEditingSession(
        editingSession.editing_session_id,
        editingSession.state_version,
        editingSession.state_version - 1,
      );
      setEditingSession(rolledBack);
      const audit = await api.getEditingSessionAudit(rolledBack.editing_session_id);
      setAuditEvents(audit.items);
      setStatus("ready");
    } catch (caught) {
      setError(errorMessage(caught));
      setStatus("error");
    }
  }

  async function persistCommands(commands: DomainEditCommand[], reason: string) {
    if (!editingSession) return;
    const updated = await api.applyEditCommands(
      editingSession.editing_session_id,
      editingSession.state_version,
      commands,
      reason,
    );
    setEditingSession(updated);
    const audit = await api.getEditingSessionAudit(updated.editing_session_id);
    setAuditEvents(audit.items);
  }

  async function handleReorderClip(sourceId: string, targetId: string) {
    const track = selectVideoTracks(editingSession)[0];
    const clips = track?.segments ?? [];
    const sourceIndex = clips.findIndex((clip) => String(clip.segment_id) === sourceId);
    const targetIndex = clips.findIndex((clip) => String(clip.segment_id) === targetId);
    if (sourceIndex < 0 || targetIndex < 0 || sourceIndex === targetIndex) return;
    await persistCommands(
      [{ type: "move_segment", track_id: String(track.track_id), segment_id: sourceId, before_segment_id: targetId }],
      "timeline drag reorder",
    );
  }

  async function handleTrimClip(clipId: string) {
    const clip = selectPrimaryVideoSegments(editingSession).find((item) => String(item.segment_id) === clipId);
    if (!clip) return;
    const duration = Number(clip.source_duration_us);
    await persistCommands(
      [{ type: "trim_segment", segment_id: clipId, source_start_us: Number(clip.source_start_us), source_duration_us: Math.max(200_000, duration - 500_000) }],
      "timeline trim segment tail",
    );
  }

  async function handleSplitClip(clipId: string) {
    const clip = selectPrimaryVideoSegments(editingSession).find((item) => String(item.segment_id) === clipId);
    if (!clip || Number(clip.source_duration_us) < 400_000) return;
    const middle = Number(clip.source_start_us) + Math.round(Number(clip.source_duration_us) / 2);
    await persistCommands(
      [{ type: "split_segment", segment_id: clipId, at_source_us: middle, right_segment_id: crypto.randomUUID() }],
      "timeline split segment",
    );
  }

  async function handleRemoveSegment(segmentId: string) {
    const track = selectVideoTracks(editingSession)[0];
    if (!track) return;
    await persistCommands(
      [{ type: "remove_segment", track_id: String(track.track_id), segment_id: segmentId }],
      "timeline remove segment",
    );
  }

  function handleSelectEvidence(item: EvidenceItem) {
    setPickedEvidence(previous => ({id: item.id, version: editingSession?.state_version, click: (previous?.click ?? 0) + 1}));
    setPanel("editor");
  }

  return {
    apiBase,
    api,
    panel, setPanel, focusAssistant,
    query,
    setQuery,
    codeMode, setCodeMode,
    status,
    error,
    progress,
    progressLabel,
    searchDepth,
    setSearchDepth,
    analysisMode,
    setAnalysisMode,
    uploadedVideo,
    sourceUpload,
    agentRun,
    renderResult,
    activeJob,
    editingSession,
    project,
    page,
    auditEvents,
    queryImageName,
    evidence,
    traceRows,
    canRender,
    evidenceSelection,
    handleSelectEvidence,
    handleUpload,
    handleSearch,
    handleRender,
    handleQueryImage,
    handleRollback,
    handleRefreshSession,
    handleLocalizedRenderReady: setRenderResult,
    handleReorderClip,
    handleTrimClip,
    handleSplitClip,
    handleRemoveSegment,
    showEditingPage: () => { setPanel("editor"); setPage("editing"); },
    showProcessingPage: () => setPage("processing"),
    showRenderPage: () => setPage("render"),
    handleCancelJob,
    handleRetryJob,
    onBack,
  };
}

function fileToDataUrl(file: File): Promise<string> {
  return new Promise((resolve, reject) => {
    const reader = new FileReader();
    reader.onload = () => resolve(String(reader.result));
    reader.onerror = () => reject(reader.error ?? new Error("读取参考图片失败"));
    reader.readAsDataURL(file);
  });
}

async function copyText(value: string) {
  try {
    await navigator.clipboard.writeText(value);
    return;
  } catch {
    const textarea = document.createElement("textarea");
    textarea.value = value;
    textarea.setAttribute("readonly", "");
    textarea.style.position = "fixed";
    textarea.style.opacity = "0";
    document.body.appendChild(textarea);
    textarea.select();
    const copied = document.execCommand("copy");
    textarea.remove();
    if (!copied) throw new Error("浏览器未授权剪贴板访问");
  }
}

function renderCheckpointLabel(job: JobResponse) {
  const stage = String(job.checkpoint?.stage ?? "queued");
  const labels: Record<string, string> = {
    queued: "等待渲染 Worker",
    state_loaded: "已固定 StateVersion",
    sources_fingerprinted: "素材指纹已核验",
    timeline_compiled: "确定性时间线已编译",
    compiled_verified: "时间线不变量已验证",
    build_created: "不可变 RenderBuild 已创建",
    build_verified: "RenderBuild 已验证",
    render_started: "FFmpeg 正在执行编译时间线",
    encoded: "编码完成，正在完整解码验证",
    decode_verified: "帧数、时长与完整解码已验证",
    artifact_uploaded: "成片与 provenance 已上传",
  };
  return `${labels[stage] ?? stage} ${Math.round(job.progress * 100)}%`;
}

function MediaProcessingPage({ workspace }: { workspace: WorkspaceController }) {
  const job = workspace.activeJob?.kind === "analyze_source" ? workspace.activeJob : undefined;
  const complete = job?.status === "succeeded" || workspace.uploadedVideo?.status === "ready";
  const progress = complete ? 1 : Math.max(0, Math.min(1, job?.progress ?? workspace.progress ?? 0));
  const failed = workspace.status === "error" || Boolean(job && ["failed", "cancelled", "dead_letter"].includes(job.status));
  const stages = [
    { label: "上传与 MIME / FFprobe 预检", detail: "用户原片仅作 4 小时临时输入", threshold: 0 },
    { label: "场景边界与片段提取", detail: "场景优先切分与事件上下文", threshold: 0.08 },
    { label: "ASR 语音识别", detail: "仅对包含音轨的片段执行", threshold: 0.22 },
    { label: "缩略图与镜头去重", detail: "生成临时证据和镜头签名", threshold: 0.42 },
    { label: "质量评分与结构化分析", detail: "画面质量、时长与来源边界", threshold: 0.65 },
    { label: "可编辑状态", detail: "不创建 Asset，不写入 Milvus", threshold: 1 },
  ];

  return (
    <ProductPageFrame title="媒体处理状态" subtitle={workspace.project?.name ?? "剪辑项目"}>
      <div className="grid min-h-0 flex-1 grid-cols-[minmax(380px,0.9fr)_minmax(460px,1.1fr)] gap-5 overflow-hidden px-8 pb-8">
        <section className="min-h-0 overflow-y-auto rounded-[20px] border border-[#272b2f] bg-[#090a0b] p-7">
          <div className="flex items-center justify-between border-b border-[#22262a] pb-5">
            <div>
              <div className="text-[11px] font-semibold tracking-[0.18em] text-[#737d87]">MEDIA PIPELINE</div>
              <h2 className="mt-2 text-xl font-semibold text-white">{workspace.sourceUpload?.media[0]?.filename ?? selectSourceMedia(workspace.editingSession)[0]?.filename ?? "准备接收原片"}</h2>
            </div>
            <JobStatusBadge status={job?.status ?? workspace.status} />
          </div>
          <div className="mt-5 space-y-1">
            {stages.map((stage, index) => {
              const done = complete || (progress > stage.threshold && index < stages.length - 1);
              const active = !complete && !failed && progress >= stage.threshold && (index === stages.length - 1 || progress < stages[index + 1].threshold);
              return (
                <div key={stage.label} className="relative flex gap-4 pb-6 last:pb-0">
                  {index < stages.length - 1 && <span className={`absolute left-[15px] top-8 h-[calc(100%-22px)] w-px ${done ? "bg-[#34d399]/50" : "bg-[#30363b]"}`} />}
                  <span className={`relative z-10 grid h-8 w-8 shrink-0 place-items-center rounded-full border ${done ? "border-[#2f765e] bg-[#123025] text-[#6ee7b7]" : active ? "border-[#60a5fa] bg-[#12243b] text-[#93c5fd]" : "border-[#343a40] bg-[#111315] text-[#69727c]"}`}>
                    {done ? <Check className="h-4 w-4 stroke-[3]" /> : active ? <Loader2 className="h-4 w-4 animate-spin" /> : <MoreHorizontal className="h-4 w-4" />}
                  </span>
                  <div className="min-w-0 pt-1">
                    <div className={`text-[14px] font-medium ${done ? "text-[#c7f9e5]" : active ? "text-white" : "text-[#7c858e]"}`}>{stage.label}</div>
                    <div className="mt-1 text-[11px] text-[#68717b]">{stage.detail}</div>
                  </div>
                </div>
              );
            })}
          </div>
        </section>

        <section className="min-h-0 overflow-y-auto rounded-[20px] border border-[#272b2f] bg-[#090a0b] p-8">
          <div className="flex items-start justify-between">
            <div>
              <div className="text-[11px] font-semibold tracking-[0.18em] text-[#737d87]">CURRENT TASK</div>
              <h2 className="mt-3 text-2xl font-semibold text-white">{complete ? "原片分析已完成" : failed ? "处理需要介入" : "正在分析用户原片"}</h2>
            </div>
            <span className="font-mono text-3xl font-semibold text-white">{Math.round(progress * 100)}%</span>
          </div>
          <div className="mt-8 h-2 overflow-hidden rounded-full bg-[#24282c]">
            <div className={`h-full rounded-full transition-all duration-500 ${failed ? "bg-[#ef4444]" : "bg-[#45d69a]"}`} style={{ width: `${progress * 100}%` }} />
          </div>
          <p className="mt-4 min-h-6 text-[13px] text-[#9aa3ac]">{workspace.error ?? workspace.progressLabel ?? "等待 Worker 返回真实进度"}</p>
          <dl className="mt-8 grid grid-cols-[150px_1fr] gap-y-5 border-t border-[#22262a] pt-7 text-[13px]">
            <dt className="text-[#707983]">任务 ID</dt><dd className="truncate font-mono text-[#d7dde2]">{job?.job_id ?? (complete ? "历史任务已完成" : "等待创建")}</dd>
            <dt className="text-[#707983]">任务类型</dt><dd className="text-[#d7dde2]">{job?.kind ?? "analyze_source"}</dd>
            <dt className="text-[#707983]">尝试次数</dt><dd className="text-[#d7dde2]">{job ? `${job.attempts}/${job.max_attempts}` : "0/3"}</dd>
            <dt className="text-[#707983]">媒体数量</dt><dd className="text-[#d7dde2]">{workspace.sourceUpload?.media.length ?? selectSourceMedia(workspace.editingSession).length}</dd>
            <dt className="text-[#707983]">分析镜头</dt><dd className="text-[#d7dde2]">{workspace.uploadedVideo?.segment_count ?? (job?.result?.segment_count === undefined ? "处理中" : String(job.result.segment_count))}</dd>
            <dt className="text-[#707983]">保留策略</dt><dd className="text-[#34d399]">transient-4h-no-asset-no-milvus</dd>
          </dl>
          <div className="mt-10 flex flex-wrap gap-3">
            {complete && <button type="button" onClick={workspace.showEditingPage} className="rounded-[12px] bg-[#f5f7f8] px-5 py-3 text-[13px] font-semibold text-black hover:bg-white">进入编辑计划</button>}
            {failed && <button type="button" onClick={() => void workspace.handleRetryJob()} className="rounded-[12px] bg-[#f5f7f8] px-5 py-3 text-[13px] font-semibold text-black hover:bg-white">重试任务</button>}
            {!complete && !failed && <button type="button" onClick={() => void workspace.handleCancelJob()} className="rounded-[12px] border border-[#33383d] bg-[#111315] px-5 py-3 text-[13px] text-[#cbd3da] hover:bg-[#17191b]">取消处理</button>}
            <button type="button" onClick={workspace.showEditingPage} className="rounded-[12px] border border-[#33383d] bg-[#111315] px-5 py-3 text-[13px] text-[#cbd3da] hover:bg-[#17191b]">返回工作区</button>
          </div>
        </section>
      </div>
    </ProductPageFrame>
  );
}

function RenderStatusPage({ workspace }: { workspace: WorkspaceController }) {
  const [copyLabel, setCopyLabel] = useState("复制链接");
  const job = workspace.activeJob?.kind === "render" ? workspace.activeJob : undefined;
  const output = workspace.renderResult?.result;
  const progress = Math.max(0, Math.min(1, job?.progress ?? workspace.progress ?? 0));
  const complete = workspace.renderResult?.status === "succeeded";
  const failed = workspace.status === "error" || Boolean(job && ["failed", "cancelled", "dead_letter"].includes(job.status));
  const outputUrl = output?.output_url;
  const resolution = output?.width && output?.height
    ? `${output.width} × ${output.height}`
    : canvasRatio(workspace.editingSession);
  return (
    <ProductPageFrame title="导出 / 渲染状态" subtitle={workspace.project?.name ?? "剪辑项目"}>
      <div className="min-h-0 flex-1 px-8 pb-8">
        <section className="mx-auto flex h-full max-w-[1320px] flex-col rounded-[22px] border border-[#292d31] bg-[#090a0b] p-8 shadow-[0_30px_100px_rgba(0,0,0,0.35)]">
          <div className="flex items-center justify-between border-b border-[#22262a] pb-6">
            <div>
              <div className="text-[11px] font-semibold tracking-[0.18em] text-[#737d87]">RENDER JOB</div>
              <h2 className="mt-2 text-xl font-semibold text-white">{job ? `render_${job.job_id.slice(0, 8)}` : "当前版本尚未渲染"}</h2>
            </div>
            <JobStatusBadge status={job?.status ?? workspace.status} />
          </div>
          <div className="grid min-h-0 flex-1 grid-cols-[0.85fr_1.15fr] gap-10 pt-8">
            <div className="flex min-h-0 flex-col">
              <div className="flex items-end justify-between">
                <div className="text-3xl font-semibold text-white">{complete ? "渲染完成" : failed ? "渲染失败" : job ? "渲染中" : "等待渲染"}</div>
                <div className="font-mono text-3xl font-semibold text-white">{Math.round(progress * 100)}%</div>
              </div>
              <div className="mt-7 h-3 overflow-hidden rounded-full bg-[#24282c]"><div className={`h-full rounded-full transition-all duration-500 ${failed ? "bg-[#ef4444]" : "bg-[#45d69a]"}`} style={{ width: `${progress * 100}%` }} /></div>
              <p role={failed ? "alert" : "status"} className="mt-4 text-[13px] text-[#929ca5]">{workspace.error ?? workspace.progressLabel ?? (job ? "正在等待 FFmpeg Worker" : "当前剪辑版本已就绪，确认后开始真实 FFmpeg 渲染")}</p>
              <dl className="mt-8 grid grid-cols-[110px_1fr] gap-y-5 border-t border-[#22262a] pt-7 text-[14px]">
                <dt className="text-[#707983]">状态版本</dt><dd className="text-white">v{workspace.editingSession?.state_version ?? 1}</dd>
                <dt className="text-[#707983]">输出画幅</dt><dd className="text-white">{resolution}</dd>
                <dt className="text-[#707983]">时长</dt><dd className="text-white">{output?.duration_seconds ? `${output.duration_seconds.toFixed(2)} 秒` : `${semanticDurationSeconds(workspace.editingSession).toFixed(1)} 秒`}</dd>
                <dt className="text-[#707983]">字幕</dt><dd className="text-white">{output?.subtitle_url ? "ASS 已生成并烧录" : "根据文字轨烧录"}</dd>
                <dt className="text-[#707983]">处理器</dt><dd className="font-mono text-white">FFmpeg / ffprobe</dd>
                <dt className="text-[#707983]">技术验证</dt><dd className="text-white">{String(output?.verification_status ?? "等待验证")}</dd>
                <dt className="text-[#707983]">帧差</dt><dd className="font-mono text-white">{String(output?.frame_delta ?? "—")}</dd>
              </dl>
              <div className="mt-auto flex flex-wrap gap-3 pt-8">
                {complete && <button type="button" onClick={workspace.showEditingPage} className="rounded-[12px] bg-[#f5f7f8] px-5 py-3 text-[13px] font-semibold text-black hover:bg-white">确认并返回编辑</button>}
                {!job && !failed && <button type="button" onClick={() => void workspace.handleRender()} disabled={!workspace.canRender} className="rounded-[12px] bg-[#f5f7f8] px-5 py-3 text-[13px] font-semibold text-black hover:bg-white disabled:cursor-not-allowed disabled:opacity-40">开始渲染</button>}
                {failed && <button type="button" onClick={() => void workspace.handleRetryJob()} className="rounded-[12px] bg-[#f5f7f8] px-5 py-3 text-[13px] font-semibold text-black hover:bg-white">重试渲染</button>}
                {job && !complete && !failed && <button type="button" onClick={() => void workspace.handleCancelJob()} className="rounded-[12px] border border-[#33383d] bg-[#111315] px-5 py-3 text-[13px] text-[#cbd3da] hover:bg-[#17191b]">取消渲染</button>}
                <button type="button" onClick={workspace.showEditingPage} className="rounded-[12px] border border-[#33383d] bg-[#111315] px-5 py-3 text-[13px] text-[#cbd3da] hover:bg-[#17191b]">返回编辑</button>
              </div>
            </div>
            <div className="flex min-h-0 flex-col">
              <div className="mb-3 text-[13px] text-[#8f99a3]">成片预览</div>
              <div className="grid min-h-[360px] flex-1 place-items-center overflow-hidden rounded-[18px] border border-[#282d31] bg-black">
                {outputUrl ? <video data-testid="render-output-video" src={previewMedia(outputUrl)} controls playsInline className="h-full max-h-[560px] w-full object-contain" /> : <div className="flex flex-col items-center gap-4 text-[#66707a]"><Loader2 className="h-10 w-10 animate-spin" /><span>{failed ? "未生成可播放产物" : "等待真实渲染产物"}</span></div>}
              </div>
              <div className="mt-4 flex items-center gap-3 rounded-[14px] border border-[#272b2f] bg-[#111315] p-3">
                <span className="min-w-0 flex-1 truncate font-mono text-[11px] text-[#8a949e]">{outputUrl ?? "成功后返回 MinIO 短时签名地址"}</span>
                <button type="button" disabled={!outputUrl} onClick={() => { if (!outputUrl) return; void copyText(outputUrl).then(() => { setCopyLabel("已复制"); window.setTimeout(() => setCopyLabel("复制链接"), 1600); }); }} className="rounded-[10px] border border-[#343a40] px-4 py-2 text-[12px] text-white disabled:opacity-40">{copyLabel}</button>
                <a href={output?.download_url ?? outputUrl} download aria-disabled={!outputUrl} className="rounded-[10px] bg-[#f5f7f8] px-4 py-2 text-[12px] font-semibold text-black aria-disabled:pointer-events-none aria-disabled:opacity-40">下载</a>
              </div>
            </div>
          </div>
        </section>
      </div>
    </ProductPageFrame>
  );
}

function ProductPageFrame({ title, subtitle, children }: { title: string; subtitle: string; children: React.ReactNode }) {
  return (
    <main data-testid="product-content" className="flex min-h-0 w-full max-w-[1444px] flex-col overflow-hidden border-r border-[#1b1d1f] bg-[radial-gradient(circle_at_50%_-20%,#111820_0%,#050607_42%,#030404_100%)] text-[#c9d0d6]">
      <div className="px-8 py-6"><div className="text-[11px] font-semibold tracking-[0.24em] text-[#65707a]">{subtitle}</div><div className="mt-2 text-[28px] font-semibold text-white">{title}</div></div>
      {children}
    </main>
  );
}

function JobStatusBadge({ status }: { status: string }) {
  const failed = ["failed", "cancelled", "dead_letter", "error"].includes(status);
  const done = status === "succeeded" || status === "ready";
  return <span className={`rounded-full border px-3 py-1.5 font-mono text-[11px] ${failed ? "border-[#7f1d1d] bg-[#2a1010] text-[#fca5a5]" : done ? "border-[#235d48] bg-[#0d241b] text-[#6ee7b7]" : "border-[#1d4d68] bg-[#0b1d27] text-[#7dd3fc]"}`}>{status}</span>;
}

function AppShell({ workspace }: { workspace: WorkspaceController }) {
  return (
    <div className="studio-shell flex h-dvh flex-col overflow-hidden bg-[#030404] font-sans text-[12px] text-[#c9d0d6] antialiased">
      <TopHeader workspace={workspace} />
      <div className="studio-layout grid min-h-0 flex-1" style={{ gridTemplateColumns: "96px minmax(0, 1fr)" }}>
        <ProductRail workspace={workspace} />
        {workspace.page === "processing" ? (
          <MediaProcessingPage workspace={workspace} />
        ) : workspace.page === "render" ? (
          <RenderStatusPage workspace={workspace} />
        ) : (
          <main className="studio-panels" data-panel={workspace.panel}>
            <div className="mobile-panels" role="group" aria-label="工作区">
              {(Object.keys(panels) as StudioPanel[]).map(panel =>
                <button key={panel} type="button" aria-pressed={workspace.panel === panel} onClick={() => workspace.setPanel(panel)}>
                  {panels[panel]}
                </button>)}
            </div>
            <EvidencePanel workspace={workspace} />
            <EditorWorkspace workspace={workspace} />
            <AgentChatPanel workspace={workspace} />
          </main>
        )}
      </div>
    </div>
  );
}

function TopHeader({ workspace }: { workspace: WorkspaceController }) {
  const busy = ["uploading", "searching", "rendering"].includes(workspace.status);
  const stateLabels = { idle: "等待输入", uploading: "处理原片", searching: "处理需求", rendering: "正在渲染", ready: "已就绪", error: "需要处理" };
  const savedLabel = busy || workspace.error ? stateLabels[workspace.status]
    : workspace.renderResult?.status === "succeeded" ? "已导出"
    : workspace.editingSession ? "已载入" : stateLabels[workspace.status];

  return (
    <header data-testid="app-header" className="studio-header">
      <div className="flex min-w-0 items-center gap-3">
        <button type="button" onClick={workspace.onBack} aria-label="返回项目列表" className="flex shrink-0 items-center gap-2 pr-2 text-white transition hover:opacity-80">
          <VideoStudioLogo className="h-8 w-8" />
          <span className="text-[26px] font-black leading-none tracking-normal">剪辑工作台</span>
        </button>
        <span className="h-5 w-px shrink-0 bg-[#25282b]" />
        <button
          type="button"
          onClick={workspace.focusAssistant}
          title="在 Agent 输入框中修改当前剪辑目标"
          className="flex min-w-0 max-w-[390px] items-center gap-1.5 text-left text-[12px] text-[#d7dde2] transition hover:text-white"
        >
          <span className="truncate">{workspace.project?.name ?? workspace.editingSession?.state.title ?? workspace.uploadedVideo?.filename ?? "未命名剪辑"}</span>
          <ChevronDown className="h-3.5 w-3.5 shrink-0 text-[#707983]" />
        </button>
        {workspace.editingSession && <span className="studio-version">v{workspace.editingSession.state_version}</span>}
      </div>
      <span className="studio-state" role="status">{savedLabel}</span>
      <button className="export-action" type="button" onClick={workspace.handleRender}
        disabled={!workspace.canRender || busy} aria-label="导出视频">
        {workspace.status === "rendering" ? <Loader2 className="h-4 w-4 animate-spin" /> : <Download className="h-4 w-4" />}
        {workspace.status === "rendering" ? "导出中" : "导出视频"}
      </button>
    </header>
  );
}

function ProductRail({ workspace }: { workspace: WorkspaceController }) {
  const navItems = [
    { label: "项目列表", icon: BriefcaseBusiness, page: "projects" as const, action: workspace.onBack },
    { label: "媒体处理", icon: Activity, page: "processing" as const, action: workspace.showProcessingPage },
    { label: "编辑计划", icon: Scissors, page: "editing" as const, action: workspace.showEditingPage },
    { label: "导出渲染", icon: Download, page: "render" as const, action: workspace.showRenderPage },
  ];

  return (
    <aside data-testid="product-navigation" className="flex min-h-0 flex-col justify-between border-r border-[#1b1d1f] bg-[#050606]">
      <div>
        <nav className="space-y-2 px-2.5 pt-4">
          {navItems.map(({ label, icon: Icon, page, action }) => {
            const active = page === workspace.page;
            return (
            <button
              key={label}
              type="button"
              onClick={action}
              aria-label={label}
              aria-current={active ? "page" : undefined}
              className={`flex h-[64px] w-full flex-col items-center justify-center gap-1.5 rounded-[10px] border transition ${
                active
                  ? "border-[#2a2d31] bg-[#121314] text-[#f5f7f8] shadow-[0_12px_30px_rgba(0,0,0,0.22)]"
                  : "border-transparent text-[#69717b] hover:bg-[#0d0e0f] hover:text-[#c3cbd2]"
              }`}
            >
              <Icon className="h-4.5 w-4.5" />
              <span className="text-[10px]">{label}</span>
            </button>
          );})}
        </nav>
      </div>
      <div className="flex flex-col items-center gap-2 px-2.5 pb-4 text-[#6b7280]">
        <RailIcon icon={HelpCircle} label="API 帮助" onClick={() => window.open("/docs", "_blank")} />
        <RailIcon icon={Settings} label="后端状态" onClick={() => window.open("/health/ready", "_blank")} />
      </div>
    </aside>
  );
}

function EvidencePanel({ workspace }: { workspace: WorkspaceController }) {
  const [videoOnly, setVideoOnly] = useState(false);
  const visibleEvidence = videoOnly
    ? workspace.evidence.filter((item) => item.kind === "video")
    : workspace.evidence;
  const artifactCount =
    Number(Boolean(selectTextSegments(workspace.editingSession).length)) +
    Number(Boolean(workspace.renderResult?.result?.output_url));
  return (
    <aside className="studio-media min-h-0 overflow-hidden border-r border-[#1b1d1f] bg-[#080909]">
      <div className="flex h-full flex-col overflow-y-auto px-4 py-4 [scrollbar-width:none] [&::-webkit-scrollbar]:hidden">
        <div id="evidence-section" />
        <PanelSectionHeader title="素材" count={visibleEvidence.length} right={<EvidenceActions videoOnly={videoOnly} onToggleVideoOnly={() => setVideoOnly((value) => !value)} />} />
        <div className="space-y-3">
          {visibleEvidence.map((item) => (
            <EvidenceCard key={item.id} item={item} onSelect={() => workspace.handleSelectEvidence(item)} />
          ))}
          {!visibleEvidence.length && <EmptyPanel text="等待真实素材与任务" />}
        </div>

        <details className="workflow-details" id="state-section">
          <summary>处理流程</summary><RouteStateCard workspace={workspace} />
        </details>

        {workspace.traceRows.length > 0 && <>
          <PanelSectionHeader title="执行记录" count={workspace.traceRows.length} />
          <TracePanel rows={workspace.traceRows} />
        </>}
        {artifactCount > 0 && <>
          <PanelSectionHeader title="输出文件" count={artifactCount} />
          <ArtifactsPanel workspace={workspace} />
        </>}
      </div>
    </aside>
  );
}

function EmptyPanel({ text }: { text: string }) {
  return (
    <div className="rounded-[12px] border border-dashed border-[#25282b] bg-[#090a0b] px-3 py-5 text-center text-[10px] text-[#69717b]">
      {text}
    </div>
  );
}

function PanelSectionHeader({
  title,
  count,
  right,
}: {
  title: string;
  count?: number;
  right?: React.ReactNode;
}) {
  return (
    <div className="mb-3 mt-5 first:mt-0 flex items-center justify-between">
      <div className="flex items-center gap-2">
        <h2 className="text-[13px] font-semibold text-[#d3dbe1]">{title}</h2>
        {count !== undefined && (
          <span className="rounded-md border border-[#24272a] bg-[#111213] px-1.5 py-0.5 text-[9px] text-[#8b949e]">
            {count}
          </span>
        )}
      </div>
      {right}
    </div>
  );
}

function EvidenceActions({ videoOnly, onToggleVideoOnly }: { videoOnly: boolean; onToggleVideoOnly: () => void }) {
  return (
    <div className="flex items-center gap-1.5 text-[#737b84]">
      <SmallIconButton icon={Plus} label="上传视频" onClick={() => document.getElementById("video-upload")?.click()} />
      <SmallIconButton icon={Filter} label={videoOnly ? "显示全部素材" : "只显示视频"} onClick={onToggleVideoOnly} active={videoOnly} />
    </div>
  );
}

function EvidenceCard({ item, onSelect }: { item: EvidenceItem; onSelect: () => void }) {
  const Icon = item.kind === "doc" ? FileText : item.kind === "image" ? ImageIcon : Play;

  return (
    <button
      type="button"
      onClick={onSelect}
      aria-pressed={item.active}
      className={`group w-full rounded-[12px] border bg-[#121314] p-2.5 text-left transition ${
        item.active
          ? "border-[#303438] shadow-[0_14px_40px_rgba(0,0,0,0.28)]"
          : "border-[#232628] hover:border-[#303438] hover:bg-[#141516]"
      }`}
    >
      <div className="flex gap-3">
        <div className="relative h-[58px] w-[36%] shrink-0 overflow-hidden rounded-[8px] border border-[#25282b] bg-[#080909]">
          {item.thumbnail ? (
            <img
              src={item.thumbnail}
              alt=""
              className="h-full w-full object-cover opacity-85 grayscale-[0.2] saturate-[0.85] transition group-hover:scale-105"
            />
          ) : (
            <div className="grid h-full w-full place-items-center bg-[linear-gradient(135deg,#181a1d,#090a0b)]">
              <Icon className="h-6 w-6 text-[#8b949e]" />
            </div>
          )}
          {item.kind === "video" && item.thumbnail && (
            <span className="absolute bottom-1.5 right-1.5 grid h-6 w-6 place-items-center rounded-full border border-white/10 bg-black/65 text-white backdrop-blur-sm">
              <Play className="ml-0.5 h-3 w-3 fill-current" />
            </span>
          )}
        </div>
        <div className="flex min-w-0 flex-1 flex-col justify-center py-0.5">
          <div>
            <div className="truncate text-[12px] font-medium text-[#f0f3f5]">{item.title}</div>
            <div className="mt-1 truncate text-[10px] text-[#78818b]">{item.meta}</div>
          </div>
        </div>
      </div>
    </button>
  );
}

function workflowStepCompleted(step: string, workspace: WorkspaceController): boolean {
  if (step === "Ingest") return workspace.uploadedVideo?.status === "ready";
  if (step === "Understand") return Boolean(workspace.agentRun);
  if (step === "Plan" || step === "Edit") {
    return Boolean(selectPrimaryVideoSegments(workspace.editingSession).length);
  }
  if (step === "Render" || step === "Review" || step === "Export") {
    return workspace.renderResult?.status === "succeeded";
  }
  return false;
}

function workflowStepCurrent(step: string, workspace: WorkspaceController): boolean {
  if (workspace.status === "uploading") return step === "Ingest";
  if (workspace.status === "searching") return step === (workspace.agentRun ? "Edit" : "Understand");
  if (workspace.status === "rendering") return step === "Render";
  if (workspace.uploadedVideo && !workspace.agentRun) return step === "Understand";
  if (workspace.agentRun && !workspace.editingSession) return step === "Plan";
  if (workspace.editingSession && !workspace.renderResult) return step === "Render";
  return false;
}

function RouteStateCard({ workspace }: { workspace: WorkspaceController }) {
  return (
    <div className="rounded-[14px] border border-[#1b1d1f] bg-[#070808] p-4">
      <div className="flex items-start">
        {workflowSteps.map((step, index) => (
          <React.Fragment key={step}>
            {index > 0 && <span aria-hidden="true" className="mt-4 min-w-2 flex-1 border-t border-dashed border-[#3a4249]" />}
            <RouteNode label={["导入", "分析", "规划", "剪辑", "渲染", "复核", "导出"][index]} complete={workflowStepCompleted(step, workspace)} active={workflowStepCurrent(step, workspace)} />
          </React.Fragment>
        ))}
      </div>
    </div>
  );
}

function RouteNode({ label, active, complete }: { label: string; active?: boolean; complete?: boolean }) {
  return (
    <div className="relative z-10 flex w-9 shrink-0 flex-col items-center gap-1.5">
      <div
        className={`grid h-8 w-8 place-items-center rounded-full border ${
          active
            ? "border-[#6cc7ff]/70 bg-[#12202a] text-[#dff5ff] shadow-[0_0_18px_rgba(108,199,255,0.14)]"
            : complete
              ? "border-[#2c5c4b] bg-[#0d1f19] text-[#8df0c7]"
              : "border-[#2b3035] bg-[#0d0e0f] text-[#59616a]"
        }`}
      >
        {complete ? <Check className="h-4 w-4 stroke-[3]" /> : <span className="h-1.5 w-1.5 rounded-full bg-current" />}
      </div>
      <span className={`text-[9px] ${active ? "text-[#dff5ff]" : "text-[#79828b]"}`}>{label}</span>
    </div>
  );
}

function TracePanel({ rows }: { rows: WorkspaceTraceRow[] }) {
  return (
    <div className="rounded-[12px] border border-[#1b1d1f] bg-[#070808] p-2 font-mono">
      {rows.map((row, index) => (
        <div
          key={`${row.name}-${index}`}
          className={`flex h-7 items-center gap-2 rounded-[8px] px-2 text-[11px] ${
            index === 0 || row.name === "export_video" ? "bg-[#111517] text-[#d8e1e7]" : "text-[#7d8791]"
          }`}
        >
          <span className="w-[58px] shrink-0 text-[#66707a]">{row.time}</span>
          <span className="min-w-0 flex-1 truncate">{row.name}</span>
          {row.elapsed && <span className="text-[10px] text-[#8b949e]">{row.elapsed}</span>}
          {row.status === "failed" ? (
            <CircleAlert aria-label="失败" className="h-3.5 w-3.5 text-[#ff9b9b]" />
          ) : row.status === "running" ? (
            <Clock3 className="h-3.5 w-3.5 animate-spin text-[#6cc7ff]" />
          ) : (
            <CheckCircle2 className="h-3.5 w-3.5 text-[#34d399]" />
          )}
        </div>
      ))}
    </div>
  );
}

function ArtifactsPanel({ workspace }: { workspace: WorkspaceController }) {
  const artifacts: Array<{
    title: string;
    meta: string;
    status: string;
    icon: React.ComponentType<{ className?: string }>;
    url?: string;
  }> = [];
  const textSegments = selectTextSegments(workspace.editingSession);
  if (textSegments.length) {
    artifacts.push({ title: "字幕", meta: `${textSegments.length} 条`, status: "已写入时间线", icon: FileText, url: workspace.renderResult?.result?.subtitle_url });
  }
  if (workspace.renderResult?.result?.output_url) {
    const renderedResolution = workspace.renderResult.result.width && workspace.renderResult.result.height
      ? `${workspace.renderResult.result.width}×${workspace.renderResult.result.height}`
      : canvasRatio(workspace.editingSession);
    artifacts.push({
      title: "导出成片",
      meta: workspace.renderResult.result.duration_seconds
        ? `${workspace.renderResult.result.duration_seconds.toFixed(1)}s · ${renderedResolution}`
        : renderedResolution,
      status: "已导出",
      icon: Download,
      url: workspace.renderResult.result.download_url ?? workspace.renderResult.result.output_url,
    });
  }

  return (
    <div className="space-y-2">
      {!artifacts.length && <EmptyPanel text="等待真实产物" />}
      {artifacts.map(({ title, meta, status, icon: Icon, url }) => (
        <div
          key={title}
          className="flex items-center gap-3 rounded-[12px] border border-[#1f2224] bg-[#101112] p-2.5"
        >
          <div className="grid h-9 w-9 shrink-0 place-items-center rounded-[9px] border border-[#25282b] bg-[#080909] text-[#a4adb6]">
            <Icon className="h-4 w-4" />
          </div>
          <div className="min-w-0 flex-1">
            <div className="truncate text-[12px] font-medium text-[#e8edf1]">{title}</div>
            <div className="mt-1 text-[11px] text-[#a5b0bc]" title={status}>
              {meta}
            </div>
          </div>
          <div className="flex items-center gap-1 text-[#6f7882]">
            <SmallIconButton icon={Download} label={`下载 ${title}`} onClick={() => url && window.open(url, "_blank")} disabled={!url} />
          </div>
        </div>
      ))}
    </div>
  );
}

function EditorWorkspace({ workspace }: { workspace: WorkspaceController }) {
  const [showDraftFor, setShowDraftFor] = useState<string>();
  const [workspaceMode, setWorkspaceMode] = useState<"edit" | "review">("edit");
  const [fitMode, setFitMode] = useState<"contain" | "cover">("contain");
  const [planTab, setPlanTab] = useState("Editing Plan");
  const editorRef = useRef<HTMLElement>(null);
  useEffect(() => {
    const editor = editorRef.current;
    if (!editor) return;
    function listenToOne(event: Event) {
      const activePlayer = event.target;
      if (!(activePlayer instanceof HTMLMediaElement) || activePlayer.paused) return;
      editor?.querySelectorAll<HTMLMediaElement>("audio,video").forEach(other => {
        if (other !== activePlayer && !other.paused) other.pause();
      });
    }
    editor.addEventListener("play", listenToOne, true);
    return () => editor.removeEventListener("play", listenToOne, true);
  }, []);
  const videoRef = useRef<HTMLVideoElement>(null);
  const [cursor, setCursor] = useState(0);
  const [playing, setPlaying] = useState(false);
  const [playError, setPlayError] = useState("");
  const version = workspace.editingSession?.state_version;
  const [selectedClip, setSelectedClip] = useState<{id: string; version?: number; evidence?: EvidenceSelection}>();
  const pending = useRef<{url: string; time: number; play: boolean; version?: number}>();
  const sourceOrigins = new Map(workspace.editingSession?.state.sources?.map(source => [source.source_id, source.origin] as const));
  const videoSegments = selectPrimaryVideoSegments(workspace.editingSession);
  const sessionClips = videoSegments.map((clip, index, segments) => {
    const start = Number(clip.timeline_start_us) / 1_000_000;
    let label = clip.reason?.trim();
    if (!label) {
      const origin = sourceOrigins.get(clip.source_id);
      if (origin === "user_upload") {
        const previous = segments[index - 1];
        const previousOrigin = previous && sourceOrigins.get(previous.source_id);
        label = previousOrigin === "licensed_library" || previousOrigin === "generated_video" ? "切回原片" : "原片画面";
      } else {
        label = origin === "licensed_library" ? "资料画面" : `素材片段 ${index + 1}`;
      }
    }
    return {
      id: String(clip.segment_id ?? `segment-${index + 1}`),
      sourceId: clip.source_id,
      label,
      start,
      end: (clip.timeline_start_us + clip.timeline_duration_us) / 1_000_000,
      sourceStart: clip.source_start_us / 1_000_000,
      speed: clip.speed ?? 1,
      url: previewMedia(sessionSourceUrl(workspace.editingSession, clip.source_id)
        ?? workspace.evidence.find(item => item.id === clip.source_id)?.sourceVideoUrl),
      hasAudio: selectSourceMedia(workspace.editingSession).find(source => source.media_id === clip.source_id)?.has_audio,
    };
  });
  const sessionSubtitles = selectTextSegments(workspace.editingSession).map((subtitle, index) => {
    const start = Number(subtitle.start_us) / 1_000_000;
    const end = start + Number(subtitle.duration_us) / 1_000_000;
    return {
      id: String(subtitle.segment_id ?? `text-${index + 1}`),
      label: String(subtitle.text ?? ""),
      start,
      end,
      tone: "green" as const,
    };
  });
  const sourceAudio = sessionClips.flatMap((item, index) => {
    const clip = videoSegments[index];
    if (!item.hasAudio || clip.audio_volume === 0) return [];
    return [{ ...item, label: "原声", tone: "green" as const }];
  });
  const audioRows = selectTracks(workspace.editingSession)
    .filter((track): track is AudioTrack => track.type === "audio")
    .map(track => ({
      id: track.track_id,
      title: {dialogue:"人声", bgm:"配乐", ambient:"环境音", sfx:"音效"}[track.role],
      clips: (track.segments ?? []).map(segment => ({
        id: segment.segment_id,
        start: segment.timeline_start_us / 1_000_000,
        end: (segment.timeline_start_us + segment.timeline_duration_us) / 1_000_000,
        label: segment.volume === 0 ? "静音" : track.name,
        tone: "green" as const,
      })),
    })).filter(row => row.clips.length);
  if (sourceAudio.length) audioRows.unshift({id:"source-audio", title:"原声", clips:sourceAudio});
  const visiblePlan = sessionClips;
  const visibleSubtitles = sessionSubtitles;
  const timelineDuration = Math.max(1, ...visiblePlan.map((clip) => clip.end));
  const aspectRatio = canvasRatio(workspace.editingSession);
  const [previewDuration, setPreviewDuration] = useState(0);
  const render = workspace.renderResult?.result;
  const current = render && (render.state_version == null || render.state_version === version);
  const shotcutJob = current && render.shotcut_plan ? workspace.renderResult?.job_id : undefined;
  const showCut = Boolean(shotcutJob && shotcutJob !== showDraftFor);
  const duration = showCut && render?.duration_seconds ? render.duration_seconds : visiblePlan.length ? timelineDuration : 0;
  const rendered = current && (!shotcutJob || showCut) ? previewMedia(render.output_url) : undefined;
  const evidenceUrl = previewMedia(workspace.evidence.find(item => item.active)?.sourceVideoUrl ?? workspace.uploadedVideo?.playback_url);
  const evidenceSelection = workspace.evidenceSelection;
  const activeClip = (selectedClip && selectedClip.version === version && selectedClip.evidence === evidenceSelection
    ? sessionClips.find(clip => clip.id === selectedClip.id) : undefined)
    ?? (evidenceSelection ? sessionClips.find(clip => clip.sourceId === evidenceSelection.id) : sessionClips[0]);
  const videoUrl = rendered ?? (activeClip ? activeClip.url : evidenceUrl);
  function play(video: HTMLVideoElement) {
    void video.play().catch((error: Error) => {
      if (error.name !== "AbortError") setPlayError("视频加载失败，请刷新项目后重试。");
    });
  }
  function seek(seconds: number, resume = Boolean(videoRef.current && !videoRef.current.paused)) {
    const t = Math.max(0, Math.min(duration, seconds));
    const clip = sessionClips.find(item => t >= item.start && t < item.end)
      ?? sessionClips.find(item => t === duration && t === item.end);
    setCursor(t);
    setPlayError("");
    const url = rendered ?? clip?.url;
    if (!url) {
      pending.current = undefined;
      videoRef.current?.pause();
      setPlayError("此位置没有可预览的视频素材。");
      return;
    }
    if (clip) setSelectedClip({id: clip.id, version, evidence: evidenceSelection});
    const mediaTime = rendered || !clip ? t : clip.sourceStart + (t - clip.start) * clip.speed;
    const video = videoRef.current;
    pending.current = {url, time: mediaTime, play: resume, version};
    if (video && video.readyState >= 1 && video.currentSrc === new URL(url, document.baseURI).href) {
      pending.current = undefined;
      video.currentTime = mediaTime;
      video.playbackRate = rendered ? 1 : clip?.speed ?? 1;
      if (resume && video.paused) play(video);
    }
  }
  function loaded(video: HTMLVideoElement) {
    setPreviewDuration(Number.isFinite(video.duration) ? video.duration : 0);
    const target = pending.current;
    pending.current = undefined;
    setPlayError("");
    video.playbackRate = rendered ? 1 : activeClip?.speed ?? 1;
    if (target && target.version === version && target.url === videoUrl) {
      video.currentTime = target.time;
      if (target.play) play(video);
    } else {
      video.currentTime = rendered ? 0 : activeClip?.sourceStart ?? 0;
      setCursor(rendered ? 0 : activeClip?.start ?? 0);
    }
  }
  function sync(video: HTMLVideoElement) {
    if (pending.current || video.seeking || !video.readyState) return;
    if (!rendered && activeClip) {
      const editedTime = activeClip.start + (video.currentTime - activeClip.sourceStart) / activeClip.speed;
      if (video.ended || (editedTime >= activeClip.end && !video.paused)) {
        const next = sessionClips[sessionClips.indexOf(activeClip) + 1];
        if (next && Math.abs(next.start - activeClip.end) < 0.000001) { seek(next.start, true); return; }
        video.pause();
      }
      setCursor(Math.min(activeClip.end, Math.max(activeClip.start, editedTime)));
    } else setCursor(duration ? Math.min(duration, video.currentTime) : video.currentTime);
  }
  return (
    <section ref={editorRef} id="editor-workspace" className="flex min-h-0 min-w-0 flex-col border-r border-[#1b1d1f] bg-[#050606]">
      <EditorToolbar mode={workspaceMode} onModeChange={setWorkspaceMode} fitMode={fitMode} onFitModeChange={setFitMode} aspectRatio={aspectRatio} />
      <div data-testid="editor-scroll-region" role="region" aria-label="可滚动视频编辑区域" tabIndex={0} className="flex min-h-0 flex-1 flex-col gap-3 overflow-x-hidden overflow-y-auto p-4 outline-none [scrollbar-color:#31363b_#080909] [scrollbar-width:thin] focus-visible:ring-1 focus-visible:ring-inset focus-visible:ring-[#5aa8d0]">
        <div className="flex min-h-[360px] shrink-0 items-center justify-center">
          <VideoPreview key={`${version ?? "upload"}:${evidenceSelection?.click ?? 0}`} videoUrl={videoUrl} videoRef={videoRef} onLoaded={loaded} onTime={sync}
            onPlaying={setPlaying} onError={() => setPlayError("视频加载失败，请刷新项目后重试。")}
            fitMode={fitMode} reviewMode={workspaceMode === "review"} />
        </div>
        <PlayerControls duration={duration || (videoUrl ? previewDuration : 0)} cursor={cursor} playing={playing}
          onSeek={t => duration ? seek(t) : videoRef.current && (videoRef.current.currentTime = Math.min(previewDuration, Math.max(0, t)))}
          onToggle={() => { const video = videoRef.current; if (!video) return;
            if (!video.paused) video.pause(); else if (duration && cursor >= duration) seek(0, true); else play(video);
          }} aspectRatio={aspectRatio} />
        {playError && <p role="alert" className="text-xs text-amber-200">{playError}</p>}
        {shotcutJob && <div className="flex items-center justify-between gap-3 rounded-lg border border-zinc-800 p-3 text-xs text-zinc-300">
          <span>{showCut ? (render?.code_backend === "remotion" ? "Remotion 成片预览" : "Shotcut 成片预览") : "网页草稿"}</span>
          <button type="button" className="text-sky-200" onClick={() => {
            videoRef.current?.pause();
            pending.current = undefined;
            setCursor(0);
            setShowDraftFor(showCut ? shotcutJob : undefined);
          }}>{showCut ? "查看网页草稿" : render?.code_backend === "remotion" ? "查看 Remotion 成片" : "查看 Shotcut 成片"}</button>
        </div>}
        {!showCut && <>
          <EditingPlan clips={visiblePlan} subtitles={visibleSubtitles} workspace={workspace} activeTab={planTab} onTabChange={setPlanTab} onSeek={seek} />
          <MultiTrackTimeline clips={visiblePlan} audioRows={audioRows} subtitles={visibleSubtitles} totalDuration={timelineDuration} cursor={cursor} onSeek={seek} />
        </>}
      </div>
    </section>
  );
}

function EditorToolbar({
  mode,
  onModeChange,
  fitMode,
  onFitModeChange,
  aspectRatio,
}: {
  mode: "edit" | "review";
  onModeChange: (mode: "edit" | "review") => void;
  fitMode: "contain" | "cover";
  onFitModeChange: (mode: "contain" | "cover") => void;
  aspectRatio: string;
}) {
  return (
    <div className="flex h-12 shrink-0 items-center justify-between border-b border-[#1b1d1f] bg-[#070808] px-4">
      <div className="flex h-full items-center gap-5">
        <button type="button" onClick={() => onModeChange("edit")} aria-pressed={mode === "edit"} className={`relative h-full px-1 text-[12px] font-semibold ${mode === "edit" ? "text-[#f5f7f8] after:absolute after:bottom-0 after:left-0 after:h-0.5 after:w-full after:rounded-full after:bg-[#f5f7f8]" : "text-[#6f7882]"}`}>
          编辑
        </button>
        <button type="button" onClick={() => onModeChange("review")} aria-pressed={mode === "review"} className={`relative h-full px-1 text-[12px] font-medium transition hover:text-[#cbd3da] ${mode === "review" ? "text-[#f5f7f8] after:absolute after:bottom-0 after:left-0 after:h-0.5 after:w-full after:rounded-full after:bg-[#f5f7f8]" : "text-[#6f7882]"}`}>
          预览
        </button>
      </div>
      <div className="flex items-center gap-2">
        <span className="inline-flex h-8 items-center rounded-[10px] border border-[#25282b] bg-[#0d0e0f] px-3 text-[11px] font-medium text-[#cbd3da]">{aspectRatio}</span>
        <button type="button" onClick={() => onFitModeChange(fitMode === "contain" ? "cover" : "contain")} className="inline-flex h-8 items-center gap-2 rounded-[10px] border border-[#25282b] bg-[#0d0e0f] px-3 text-[11px] font-medium text-[#cbd3da] transition hover:bg-[#141516]">
          {fitMode === "contain" ? "适应" : "填充"}
        </button>
        <button type="button" onClick={() => document.getElementById("editor-workspace")?.requestFullscreen()} aria-label="全屏编辑器" className="grid h-8 w-8 place-items-center rounded-[10px] border border-[#25282b] bg-[#0d0e0f] text-[#9ca3af] transition hover:bg-[#141516] hover:text-white">
          <Maximize2 className="h-4 w-4" />
        </button>
      </div>
    </div>
  );
}

function VideoPreview({ videoUrl, videoRef, onLoaded, onTime, onPlaying, onError, fitMode, reviewMode }: {
  videoUrl?: string; videoRef: React.RefObject<HTMLVideoElement>; fitMode: "contain" | "cover"; reviewMode: boolean;
  onLoaded: (video: HTMLVideoElement) => void; onTime: (video: HTMLVideoElement) => void;
  onPlaying: (value: boolean) => void; onError: () => void;
}) {
  return (
    <div className="relative w-full max-w-[980px] overflow-hidden rounded-[12px] border border-[#24272a] bg-black shadow-[0_24px_80px_rgba(0,0,0,0.45)]">
      <div className="aspect-video">
        <div className="relative h-full w-full overflow-hidden bg-[#0b0d0e]">
          {videoUrl ? (
            <video
              data-testid="camcat-video-preview"
              ref={videoRef}
              onLoadedMetadata={event => onLoaded(event.currentTarget)}
              onTimeUpdate={event => onTime(event.currentTarget)}
              onSeeked={event => onTime(event.currentTarget)}
              onEnded={event => onTime(event.currentTarget)}
              onPlay={() => onPlaying(true)} onPause={() => onPlaying(false)} onError={onError}
              className={`absolute inset-0 z-20 h-full w-full bg-black ${fitMode === "contain" ? "object-contain" : "object-cover"}`}
              src={videoUrl}
              controls
              playsInline
            />
          ) : (
            <div className="absolute inset-0 grid place-items-center bg-[radial-gradient(circle_at_center,rgba(56,189,248,0.08),transparent_34%),linear-gradient(145deg,#0b0d0e,#050606)]">
              <div className="flex flex-col items-center text-center">
                <span className="grid h-16 w-16 place-items-center rounded-[18px] border border-[#263039] bg-[#101417] text-[#dff5ff] shadow-[0_0_36px_rgba(56,189,248,0.08)]">
                  <VideoStudioLogo className="h-9 w-9" />
                </span>
                <div className="mt-4 text-[15px] font-semibold text-[#dce2e7]">上传视频或输入多模态检索需求</div>
                <div className="mt-1.5 text-[11px] text-[#69717b]">可在剪辑助手中添加原片或输入需求</div>
              </div>
            </div>
          )}
          {reviewMode && videoUrl && <div className="pointer-events-none absolute left-3 top-3 z-30 rounded-full border border-white/15 bg-black/70 px-3 py-1 text-[10px] text-white backdrop-blur">Review mode</div>}
        </div>
      </div>
    </div>
  );
}

function PlayerControls({ duration, aspectRatio, cursor, playing, onSeek, onToggle }: {
  duration: number; aspectRatio: string; cursor: number; playing: boolean;
  onSeek: (seconds: number) => void; onToggle: () => void;
}) {
  return (
    <div className="player-bar flex h-[52px] shrink-0 items-center justify-between rounded-[10px] border border-[#1f2224] bg-[#080909] px-4">
      <div className="flex items-center gap-3 text-[#77818b]">
        <PanelRight className="h-4 w-4" />
        <span className="font-mono text-[11px]">
          <span className="text-[#e8edf1]">{formatTime(cursor)}</span> / {formatTime(duration)}
        </span>
      </div>
      <div className="flex items-center gap-2 text-[#a3adb6]">
        <ControlButton icon={StepBack} label="跳到开头" onClick={() => onSeek(0)} />
        <ControlButton icon={SkipBack} label="后退 5 秒" onClick={() => onSeek(Math.max(0, cursor - 5))} />
        <button type="button" onClick={onToggle} aria-label="播放或暂停" className="grid h-9 w-9 place-items-center rounded-full bg-[#f5f7f8] text-[#050606] transition hover:bg-white">
          {playing ? <Pause className="h-4 w-4 fill-current" /> : <Play className="ml-0.5 h-4 w-4 fill-current" />}
        </button>
        <ControlButton icon={SkipForward} label="前进 5 秒" onClick={() => onSeek(Math.min(duration, cursor + 5))} />
        <ControlButton icon={StepForward} label="跳到结尾" onClick={() => onSeek(duration)} />
      </div>
      <div className="flex items-center gap-3 text-[#77818b]">
        <span className="rounded-[8px] border border-[#25282b] bg-[#0e0f10] px-2 py-1 font-mono text-[10px] text-[#cbd3da]">
          {aspectRatio}
        </span>

      </div>
    </div>
  );
}

function EditingPlan({ clips, subtitles, workspace, activeTab, onTabChange, onSeek }: { clips: (TimelineClip & OriginalClip)[]; subtitles: TimelineClip[]; workspace: WorkspaceController; activeTab: string; onTabChange: (tab: string) => void; onSeek: (seconds: number) => void }) {
  const [selectedClipId, setSelectedClipId] = useState<string>();
  const [draggedClipId, setDraggedClipId] = useState<string>();
  const displayedClips = activeTab === "Subtitles" ? subtitles : activeTab === "Audit Log" ? [] : clips;
  return (
    <div className="shrink-0 rounded-[12px] border border-[#1b1d1f] bg-[#080909]">
      <div className="plan-tabs flex h-10 items-center gap-6 border-b border-[#1b1d1f] px-4">
        {["Editing Plan", "Segments", "Subtitles", "译制", "Audit Log"].map((tab, index) => (
          <button
            key={tab}
            type="button"
            onClick={() => onTabChange(tab)}
            aria-pressed={activeTab === tab}
            className={`relative h-full text-[12px] font-medium ${
              activeTab === tab
                ? "text-[#f5f7f8] after:absolute after:bottom-0 after:left-0 after:h-0.5 after:w-full after:rounded-full after:bg-[#f5f7f8]"
                : "text-[#6f7882] hover:text-[#cbd3da]"
            }`}
          >
            {["剪辑方案", "片段", "字幕", "译制", "修改记录"][index]}
          </button>
        ))}
      </div>
      {activeTab === "译制" ? (workspace.editingSession ? <LocalizationPanel
        key={workspace.editingSession.editing_session_id} api={workspace.api} session={workspace.editingSession}
        originalClips={clips}
        onChanged={workspace.handleRefreshSession}
        onRenderReady={workspace.handleLocalizedRenderReady}
        disabled={["uploading", "searching", "rendering"].includes(workspace.status)}
      /> : <p className="px-4 py-3 text-xs text-[#8b949e]">请先通过上传原片建立剪辑会话。</p>) : <div className="flex gap-2 overflow-x-auto px-4 py-3 [scrollbar-width:none] [&::-webkit-scrollbar]:hidden">
        {activeTab === "Audit Log" && workspace.auditEvents.map((event) => (
          <div key={event.audit_event_id} className="h-[58px] min-w-[220px] rounded-[12px] border border-[#25282b] bg-[#111213] p-3 text-left">
            <div className="truncate text-[12px] font-medium text-[#e8edf1]">{event.event_type}</div>
            <div className="mt-1.5 font-mono text-[10px] text-[#737b84]">
              {new Date(event.created_at).toLocaleString()} · v{String(event.metadata.result_version ?? event.metadata.version ?? "1")}
            </div>
          </div>
        ))}
        {!displayedClips.length && (activeTab !== "Audit Log" || !workspace.auditEvents.length) && (
          <div className="flex h-[58px] min-w-[260px] items-center justify-center rounded-[12px] border border-dashed border-[#25282b] bg-[#0b0c0d] text-[10px] text-[#69717b]">
            {activeTab === "Audit Log" ? `当前状态版本 v${workspace.editingSession?.state_version ?? 1}` : activeTab === "Subtitles" ? "当前计划尚未生成字幕" : "生成方案后，可在这里调整片段"}
          </div>
        )}
        {displayedClips.map((segment, index) => (
          <button
            key={segment.id}
            type="button"
            data-testid={activeTab === "Subtitles" ? "subtitle-cue" : undefined}
            data-start={segment.start}
            onClick={() => { setSelectedClipId(segment.id); onSeek(segment.start); }}
            draggable={activeTab !== "Subtitles"}
            onDragStart={() => setDraggedClipId(segment.id)}
            onDragOver={(event) => event.preventDefault()}
            onDrop={() => {
              if (draggedClipId) void workspace.handleReorderClip(draggedClipId, segment.id);
              setDraggedClipId(undefined);
            }}
            aria-pressed={(selectedClipId ?? displayedClips[0]?.id) === segment.id}
            className={`h-[58px] min-w-[150px] rounded-[12px] border p-3 text-left transition ${
              (selectedClipId ?? displayedClips[0]?.id) === segment.id
                ? "border-[#38bdf8]/65 bg-[#0b1d27] shadow-[0_0_24px_rgba(56,189,248,0.14)]"
                : "border-[#25282b] bg-[#111213] hover:bg-[#141516]"
            }`}
          >
            <div className="flex items-center gap-2">
              <span className="rounded-[6px] border border-white/10 bg-white/[0.06] px-1.5 py-0.5 font-mono text-[10px] text-[#9ca3af]">
                {String(index + 1).padStart(2, "0")}
              </span>
              <span className="truncate text-[12px] font-medium text-[#e8edf1]">{segment.label}</span>
            </div>
            <div className="mt-1.5 font-mono text-[10px] text-[#737b84]">
              {formatTime(segment.start)}-{formatTime(segment.end)}
            </div>
          </button>
        ))}
        {activeTab !== "Subtitles" && activeTab !== "Audit Log" && selectedClipId && (
          <div className="flex h-[58px] shrink-0 items-center gap-2 rounded-[12px] border border-[#25282b] bg-[#0e0f10] px-2">
            <button type="button" onClick={() => void workspace.handleTrimClip(selectedClipId)} className="rounded-[8px] border border-[#303438] px-2 py-1 text-[10px] text-[#cbd3da]">裁短 0.5s</button>
            <button type="button" onClick={() => void workspace.handleSplitClip(selectedClipId)} className="rounded-[8px] border border-[#303438] px-2 py-1 text-[10px] text-[#cbd3da]">中点拆分</button>
            <button type="button" onClick={() => void workspace.handleRemoveSegment(selectedClipId)} className="rounded-[8px] border border-[#303438] px-2 py-1 text-[10px] text-[#ff9b9b]">删除片段</button>
          </div>
        )}
        <button type="button" onClick={() => { workspace.setQuery("请从素材库再召回一个匹配片段，并追加到当前剪辑计划"); workspace.focusAssistant(); }} aria-label="通过 Agent 追加片段" className="grid h-[58px] w-[58px] shrink-0 place-items-center rounded-[12px] border border-[#25282b] bg-[#0e0f10] text-[#8b949e] transition hover:bg-[#141516] hover:text-white">
          <Plus className="h-5 w-5" />
        </button>
      </div>}
    </div>
  );
}

function MultiTrackTimeline({
  audioRows,
  clips,
  subtitles,
  totalDuration,
  cursor,
  onSeek,
}: {
  audioRows: {id: string; title: string; clips: TimelineClip[]}[];
  clips: TimelineClip[];
  subtitles: TimelineClip[];
  totalDuration: number;
  cursor: number;
  onSeek: (time: number) => void;
}) {
  const hasContent = clips.length > 0;
  const playheadPercent = Math.min(100, Math.max(0, cursor / totalDuration * 100));
  const rail = useRef<HTMLDivElement>(null);
  function seekAt(x: number) {
    const rect = rail.current?.getBoundingClientRect();
    if (rect?.width) onSeek(Math.max(0, Math.min(1, (x - rect.left) / rect.width)) * totalDuration);
  }

  return (
    <div className="min-h-[256px] shrink-0 overflow-hidden rounded-[12px] border border-[#1b1d1f] bg-[#080909]">
      <div className="relative h-full px-4 py-3">
        <TimelineRuler totalDuration={totalDuration} />
        <div ref={rail} className="pointer-events-none absolute bottom-3 left-[92px] right-4 top-3 z-30">
          {hasContent && <input type="range" min="0" max={totalDuration} step="0.01" value={cursor}
            aria-label="时间线播放头" aria-valuemax={totalDuration} aria-valuenow={cursor} aria-valuetext={formatTime(cursor)}
            onChange={event => onSeek(Number(event.target.value))}
            className="peer pointer-events-auto absolute -top-2 h-7 w-full cursor-ew-resize touch-none opacity-0" />}
          <div
            className="absolute bottom-0 top-0 w-px bg-[#f5f7f8] shadow-[0_0_14px_rgba(245,247,248,0.42)] peer-focus-visible:bg-sky-400"
            style={{ left: `${playheadPercent}%` }}
          >
            <span className="absolute -top-1.5 left-1/2 h-2.5 w-2.5 -translate-x-1/2 rounded-full bg-[#f5f7f8]" />
          </div>
          {hasContent && <div aria-hidden="true" style={{left: `${playheadPercent}%`}}
            className="pointer-events-auto absolute bottom-0 top-5 w-3 -translate-x-1/2 cursor-ew-resize touch-none"
            onPointerDown={event => { event.currentTarget.setPointerCapture(event.pointerId); seekAt(event.clientX); }}
            onPointerMove={event => { if (event.currentTarget.hasPointerCapture(event.pointerId)) seekAt(event.clientX); }}
          />}
        </div>

        <TimelineTrack label="视频" height="h-[42px]">
          <VideoTrack clips={clips} totalDuration={totalDuration} />
        </TimelineTrack>
        <TimelineTrack label="叠加">
          <ClipLayer clips={clips} totalDuration={totalDuration} />
        </TimelineTrack>
        <TimelineTrack label="字幕">
          <ClipLayer clips={subtitles} subtitle totalDuration={totalDuration} onSeek={onSeek} />
        </TimelineTrack>
        {audioRows.length ? audioRows.map(row => (
          <TimelineTrack key={row.id} label={row.title}>
            <ClipLayer clips={row.clips} totalDuration={totalDuration} onSeek={onSeek} />
          </TimelineTrack>
        )) : <TimelineTrack label="音频"><EmptyTrackLabel text="暂无已识别的音轨" /></TimelineTrack>}
      </div>
    </div>
  );
}

function TimelineRuler({ totalDuration }: { totalDuration: number }) {
  const steps = Math.max(1, Math.min(5, Math.floor(totalDuration)));
  return (
    <div className="ml-[76px] flex h-5 justify-between border-b border-[#1b1d1f] font-mono text-[10px] text-[#68717b]">
      {Array.from({ length: steps + 1 }, (_, index) => formatTime((totalDuration * index) / steps)).map((time, index) => (
        <div key={index} className="relative">
          <span>{time}</span>
          <span className="absolute bottom-0 left-0 h-2 w-px bg-[#30363b]" />
        </div>
      ))}
    </div>
  );
}

function TimelineTrack({
  label,
  children,
  height = "h-[34px]",
}: {
  label: string;
  children: React.ReactNode;
  height?: string;
}) {
  return (
    <div className="flex items-center gap-3 border-b border-[#151719] py-1.5 last:border-b-0">
      <div className="w-16 shrink-0 text-right text-[10px] font-medium text-[#737b84]">{label}</div>
      <div className={`relative flex-1 overflow-hidden rounded-[8px] border border-[#1f2224] bg-[#0c0d0e] ${height}`}>
        {children}
      </div>
    </div>
  );
}

function VideoTrack({ clips, totalDuration }: { clips: TimelineClip[]; totalDuration: number }) {
  return (
    <div className="relative h-full w-full">
      {!clips.length && <EmptyTrackLabel text="暂无片段" />}
      {clips.map((clip, index) => (
        <div
          key={clip.id}
          className="absolute inset-y-0 flex items-center overflow-hidden border-r border-[#050606] bg-[linear-gradient(135deg,#1b242a,#0f1518)] px-2 text-[9px] text-[#9fb4c0]"
          style={{
            left: `${(clip.start / totalDuration) * 100}%`,
            width: `${((clip.end - clip.start) / totalDuration) * 100}%`,
          }}
        >
          <span className="truncate">片段 {index + 1}</span>
        </div>
      ))}
    </div>
  );
}

function ClipLayer({
  clips,
  subtitle,
  totalDuration,
  onSeek,
}: {
  clips: TimelineClip[];
  subtitle?: boolean;
  totalDuration: number;
  onSeek?: (seconds: number) => void;
}) {
  return (
    <div className="relative h-full w-full">
      {clips.map((clip) => {
        const tone =
          clip.tone === "blue"
            ? "border-[#38bdf8]/35 bg-[#0c2733] text-[#c8efff]"
            : clip.tone === "green"
              ? "border-[#34d399]/25 bg-[#0e221d] text-[#c8f8e4]"
              : subtitle
                ? "border-[#6cc7ff]/20 bg-[#111a1d] text-[#b9cbd2]"
                : "border-[#2b3035] bg-[#141516] text-[#c5cdd4]";
        return (
          <div
            key={clip.id}
            className={`absolute top-1 flex h-[calc(100%-8px)] items-center rounded-[7px] border px-2 text-[10px] ${tone}`}
            style={{
              left: `${(clip.start / totalDuration) * 100}%`,
              width: `${((clip.end - clip.start) / totalDuration) * 100}%`,
            }}
          >
            {onSeek ? <button type="button" className="h-full w-full truncate text-left" onClick={() => onSeek(clip.start)}>{clip.label}</button> :
              <span className="truncate">{clip.label}</span>}
          </div>
        );
      })}
    </div>
  );
}

function EmptyTrackLabel({ text }: { text: string }) {
  return (
    <div className="flex h-full w-full items-center justify-center font-mono text-[9px] text-[#4f5861]">
      {text}
    </div>
  );
}

function AgentChatPanel({ workspace }: { workspace: WorkspaceController }) {
  const runView = workspace.agentRun ? mapAgenticRunToWorkspace(workspace.agentRun) : undefined;
  const review = runView?.review;
  const {assistantStatus} = workflowPresentation(workspace);
  const toolRows = runView?.trace.length ? runView.trace.slice(0, 5) : [];

  return (
    <aside className="studio-assistant flex min-h-0 flex-col bg-[#080909]">
      <div className="flex h-12 shrink-0 items-center justify-between border-b border-[#1b1d1f] px-4">
        <h2 className="flex items-center gap-2 text-[13px] font-semibold text-white">
          <Sparkles className="h-4 w-4 text-sky-300" />剪辑助手
        </h2>
        <span className={workspace.error ? "text-[#fca5a5]" : "text-[#98abb8]"}>{assistantStatus}</span>
      </div>

      <div className="min-h-0 flex-1 overflow-y-auto px-4 py-4">
        <div className="space-y-3">
          {!workspace.editingSession && !workspace.agentRun && !workspace.progressLabel && (
            <div className="assistant-welcome">
              <h3>这次想怎么剪？</h3>
              <p>上传原片，或描述想看的画面。选择自动创作时，审片通过后会自动导出。</p>
              <button type="button" aria-label="分镜创作 Plus" onClick={() => {
                workspace.setCodeMode(false);
                workspace.setQuery("自动创作 Plus，" + workspace.query.replace(/^自动创作(?:\s*Plus)?[，,\s]*/i, ""));
                workspace.focusAssistant();
              }}>分镜创作 Plus · 先审首帧，再生成镜头<ChevronRight className="h-4 w-4" /></button>
              {["自动创作一条 6 秒短片，从雨滴特写切到雨后的街道，加上字幕和轻柔配乐。", "保留开头 20 秒，去掉片尾", "把旁白译成英文并配音"].map(example =>
                <button type="button" key={example} onClick={() => { workspace.setQuery(example); workspace.focusAssistant(); }}>
                  {example}<ChevronRight className="h-4 w-4" />
                </button>)}
            </div>
          )}
          {workspace.progressLabel && (
            <div className="rounded-[12px] border border-[#1b4356] bg-[#0b1d27] px-3 py-2 text-[11px] text-[#c7efff]">
              <div className="flex items-center justify-between gap-3"><span>{workspace.progressLabel}</span><span className="font-mono">{workspace.progress === undefined ? "Agent" : `${Math.round(workspace.progress * 100)}%`}</span></div>
              {workspace.progress !== undefined && <div className="mt-2 h-1 overflow-hidden rounded-full bg-black/30"><div className="h-full rounded-full bg-[#6cc7ff] transition-all" style={{ width: `${workspace.progress * 100}%` }} /></div>}
            </div>
          )}
          {review && <div className="space-y-2 rounded-[12px] border border-[#24272a] bg-[#0c0d0e] p-3 text-[12px] leading-relaxed text-[#a8b8c4]">
            <p role="status" className="text-[#e1e7ec]">{review.summary}</p>
            {review.scenes ? <>
              <p>全片审看 {review.previews} 次 · {review.scenes.length} 个镜头
                {review.audio && (review.audio.silent ? " · 静音" : ` · 峰值 ${review.audio.peak_db} dBFS`)}</p>
              <p>{review.story}</p>
              <details>
                <summary className="cursor-pointer text-sky-300">查看分镜和修改记录</summary>
                {review.scenes.map(scene => <div key={scene.shot} className="mt-2 border-t border-white/10 pt-2">
                  <p className="text-[#e1e7ec]">{scene.start_s.toFixed(2)}–{scene.end_s.toFixed(2)} 秒 · {
                    scene.origin === "user_upload" ? "上传原片" : scene.origin === "licensed_library" ? "授权素材" : "生成画面"}</p>
                  <p>分镜 · {scene.picture}</p>
                  {scene.creation && <div className="mt-1 space-y-1 text-[11px]">
                    <p className="text-sky-300">{
                      { keyframe: "生成首帧", upload: "上传首帧", identity: "沿用主体", continue: "尾帧续拍", motion: "运镜引导" }[scene.creation.route]
                    }{scene.creation.reference > 0 && ` · 参考第 ${scene.creation.reference} 镜`}</p>
                    {scene.creation.frames.map((frame, index) => <p key={index}>
                      首帧 {index + 1} · {frame.verdict === "matches" ? "通过" : "重试"} · {frame.evidence}</p>)}
                    {scene.creation.candidates.map((item, index) => <p key={index}>
                      候选 {index + 1} · {scene.creation!.selected === index + 1 ? "已选用" : "未选用"} · {item.evidence}</p>)}
                    {scene.creation.note && <p>{scene.creation.note}</p>}
                  </div>}
                  <p>成片画面 · {review.observations?.find(o => o.shot === scene.shot)?.evidence}</p>
                </div>)}
                {review.rounds.map((trial, i) => <p key={i} className="mt-2">
                  {trial.accepted ? "已采用" : "已撤回"} · {trial.reason}</p>)}
              </details>
            </> : <p>预览 {review.previews} 次 · 抽检 {review.checked_frames} 帧
              {review.semantic_shot ? ` · 第${review.semantic_shot} 个镜头已核对画面要求` : " · 重复画面和字幕位置"}</p>}
            {review.initial.map((issue, index) => {
              const open = review.remaining.some(item =>
                item.kind === issue.kind && item.segment_id === issue.segment_id);
              return <p key={index}>
                <span className={open ? "text-amber-300" : "text-sky-300"}>{open ? "待处理" : "已修复"}</span>
                {" "}第{issue.shot}个镜头 · {issue.start_s.toFixed(2)}–{issue.end_s.toFixed(2)} 秒
                {" "}{issue.evidence}
              </p>;
            })}
            {review.rounds.some(trial => !trial.accepted) && <p>复检未通过的改动已撤回。</p>}
            {!!review.remaining.length && !review.repair_requested &&
              <p>可输入“检查成片并自动修复”。有特定画面要求时，请一并写明镜头号和内容。</p>}
            {!!review.remaining.length && review.repair_requested &&
              <p>已保留通过复检的改动。仍需处理的镜头可补充素材或手动调整。</p>}
          </div>}
          {(workspace.editingSession || workspace.agentRun || workspace.progressLabel) && !workspace.renderResult?.result?.output_url &&
            <CreateTaskBoardCard workspace={workspace} />}
          {toolRows.map((row) => (
            <ToolCallRow key={`${row.name}-${row.time}`} name={row.name} time={row.time} status={row.status} />
          ))}
          {(workspace.renderResult || workspace.status === "rendering") && <FinalOutputCard workspace={workspace} />}
        </div>
      </div>

      <div className="shrink-0 space-y-3 border-t border-[#1b1d1f] p-4">
        <AnalysisModeCard workspace={workspace} />
        <AgentInputBar workspace={workspace} />
      </div>
    </aside>
  );
}

function CreateTaskBoardCard({workspace}: {workspace: WorkspaceController}) {
  const view = workflowPresentation(workspace);
  return (
    <div className="overflow-hidden rounded-[12px] border border-[#24272a] bg-[#0c0d0e]">
      <div className="flex h-9 items-center justify-between border-b border-[#202326] px-3">
        <span className="flex items-center gap-2 text-[12px] font-medium text-[#e1e7ec]"><Sparkles className="h-3.5 w-3.5 text-[#6cc7ff]" />任务进度</span>
        <span className="text-[10px] text-[#7d8791]">{view.workflow}</span>
      </div>
      <dl className="grid grid-cols-[54px_minmax(0,1fr)] gap-x-3 gap-y-3 p-3 text-[12px] leading-relaxed text-[#8f99a3]">
        <dt>需求</dt><dd className="break-words text-[#d4dce4]">{workspace.editingSession?.state.goal || workspace.query || "等待输入需求"}</dd>
        <dt>版本</dt><dd>{workspace.editingSession ? `v${workspace.editingSession.state_version}` : "等待建立"}</dd>
        <dt>下一步</dt><dd className="text-[#bce6f5]">{view.nextStep}</dd>
      </dl>
    </div>
  );
}

function ToolCallRow({ name, time, status = "done" }: { name: string; time: string; status?: WorkspaceTraceRow["status"] }) {
  const [expanded, setExpanded] = useState(false);
  const {label, color, icon: StatusIcon} = {
    done: {label: "已完成", color: "text-[#34d399]", icon: CheckCircle2},
    running: {label: "运行中", color: "text-[#6cc7ff]", icon: Loader2},
    failed: {label: "失败", color: "text-[#ff9b9b]", icon: CircleAlert},
  }[status];
  return (
    <button type="button" onClick={() => setExpanded((value) => !value)} aria-expanded={expanded} title={expanded ? `节点 ${name} ${label}，点击收起` : `展开节点 ${name}`} className={`${expanded ? "min-h-14" : "h-10"} flex w-full items-center justify-between rounded-[12px] border border-[#24272a] bg-[#0c0d0e] px-3 text-left transition hover:bg-[#111213]`}>
      <span className="flex min-w-0 items-center gap-2 text-[12px] text-[#c5cdd4]">
        <StatusIcon className={`h-3.5 w-3.5 shrink-0 ${color} ${status === "running" ? "animate-spin" : ""}`} />
        <span><span className="block truncate">{name}</span>{expanded && <span className="mt-0.5 block font-mono text-[9px] text-[#68717b]">LangGraph node execution recorded</span>}</span>
      </span>
      <span className="flex items-center gap-2 text-[10px] text-[#737b84]">
        <span className={color}>{label}</span>
        <span className="font-mono">{time}</span>
        <ChevronDown className="h-3.5 w-3.5" />
      </span>
    </button>
  );
}

function FinalOutputCard({ workspace }: { workspace: WorkspaceController }) {
  const view = workflowPresentation(workspace);
  const hasRender = Boolean(view.rendered);
  const statusLabel = workspace.error ? "导出遇到问题" : hasRender ? "导出完成" : "正在导出";

  return (
    <div className="overflow-hidden rounded-[12px] border border-[#24272a] bg-[#0c0d0e]">
      <div className="flex h-9 items-center justify-between border-b border-[#202326] px-3">
        <span className="flex items-center gap-2 text-[12px] font-medium text-[#e1e7ec]">
          {workspace.error ? (
            <HelpCircle className="h-3.5 w-3.5 text-[#fca5a5]" />
          ) : hasRender ? (
            <CheckCircle2 className="h-3.5 w-3.5 text-[#34d399]" />
          ) : (
            <Clock3 className="h-3.5 w-3.5 text-[#8b949e]" />
          )}
          {statusLabel}
        </span>
      </div>
      <div className="space-y-3 p-3 text-[12px] leading-relaxed text-[#9ca3af]">
        {workspace.error && <p className="text-red-300">{workspace.error}</p>}
        <div className="space-y-1.5">
          <OutputLine label="时长" value={workspace.renderResult?.result?.duration_seconds ? `${workspace.renderResult.result.duration_seconds.toFixed(1)}秒` : "由剪辑计划决定"} />
          <OutputLine label="分辨率" value={workspace.renderResult?.result?.width && workspace.renderResult?.result?.height ? `${workspace.renderResult.result.width}×${workspace.renderResult.result.height}` : canvasRatio(workspace.editingSession)} />
        </div>
        <div className="flex items-center gap-2 rounded-[10px] border border-[#202326] bg-[#050606] p-2">
          <span className="min-w-0 flex-1 truncate text-[12px] text-[#b9c5d3]">
            {hasRender ? "下载成片" : "成片尚未导出"}
          </span>
          <a
            href={workspace.renderResult?.result?.download_url ?? workspace.renderResult?.result?.output_url}
            download
            aria-label="下载成片"
            aria-disabled={!workspace.renderResult?.result?.output_url}
            className="grid h-8 w-8 shrink-0 place-items-center rounded-[9px] bg-[#f5f7f8] text-[#050606] transition hover:bg-white aria-disabled:pointer-events-none aria-disabled:opacity-40"
          >
            <Download className="h-4 w-4" />
          </a>
        </div>
        {workspace.renderResult?.result?.shotcut_tools && (
          <div className="space-y-1 rounded-[10px] border border-[#262c32] p-2">
            {workspace.renderResult.result.shotcut_download_url ? (
              <a className="inline-flex items-center gap-1.5 text-sky-300 hover:underline"
                 href={workspace.renderResult.result.shotcut_download_url} download>
                <Download className="h-3.5 w-3.5" />
                {workspace.renderResult.result.code_backend === "remotion" ? "下载 Remotion 与 Shotcut 工程" : "下载 Shotcut 工程"}
              </a>
            ) : <span>工程素材已过期</span>}
            <p>解压后用 Shotcut 打开 edit.mlt。{workspace.renderResult.result.shotcut_mixdown
              ? "原有字幕和音轨已合成到基础视频。" : "工程包包含所用原片，请谨慎分享。"}</p>
            {workspace.renderResult.result.code_backend === "remotion" && (
              <p>Remotion 工程按镜头拆分成片，效果已合成。进入 remotion 目录执行 npm ci 和 npm run dev。</p>
            )}
            {workspace.renderResult.result.tracking?.map(t => (
              <p key={t.shot} className="text-sky-200">镜头 {t.shot} · {t.visible} / {t.frames} 帧检测到目标。
                {t.identity && <>
                  身份复核 {t.identity.checks} 次，重新捕获 {t.identity.reacquisitions} 次，
                  切换候选 {t.identity.switches} 次。
                  {t.identity.events.length > 0 && "重点检查第 " + t.identity.events.map(e =>
                    (e.frame + t.start_frame - 1) + " 帧（" +
                    ({replace:"切换",recover:"重捕",review:"存疑"}[e.action]) + "）").join("、") + "。"}
                </>}
                {t.gaps.length > 0 && "请复核未检出帧 " + t.gaps.map(([a,b]) =>
                  [a + t.start_frame - 1,b + t.start_frame - 1].join("–")).join("、") + "。"}
                请检查遮挡和目标身份。</p>
            ))}
            {workspace.renderResult.result.feedback?.map(t => (
              <p key={t.shot}>镜头 {t.shot} · {t.metric === "luma" ? "平均亮度" : "细节保留比"}
                {t.trials.length > 0 && " " + t.trials.map(v => v.value == null ? "信号不足" :
                  Math.round(v.value * 100) + "%").join(" → ")}
                {t.status === "combined" ? " · 多效果叠加，保持原参数" :
                  " · 采用第 " + (t.selected+1) + " 版" + (t.status === "met" ? "，已达标" : "，需复核")}</p>
            ))}
            {workspace.renderResult.result.shotcut_expires_at && (
              <p>工程保留至 {new Date(workspace.renderResult.result.shotcut_expires_at).toLocaleString()}</p>
            )}
            <details>
              <summary className="cursor-pointer">查看实际调用的 MCP 工具</summary>
              <p className="mt-1 break-words font-mono text-[11px]">
                {workspace.renderResult.result.shotcut_tools.join(" → ")}
              </p>
            </details>
          </div>
        )}
      </div>
    </div>
  );
}

function OutputLine({ label, value }: { label: string; value: string }) {
  return (
    <div className="flex gap-2">
      <span className="w-12 shrink-0 text-[#6f7882]">{label}:</span>
      <span className="min-w-0 flex-1 text-[#d9e0e5]">{value}</span>
    </div>
  );
}

function AnalysisModeCard({ workspace }: { workspace: WorkspaceController }) {
  return (
    <div className="analysis-mode">
      <div className="flex items-center justify-between gap-2">
        <span title="逐秒分析读取更多帧，耗时更长">原片分析</span>
        <div className="flex shrink-0 rounded-[12px] border border-[#202326] bg-[#050606] p-1">
          <button type="button" onClick={() => workspace.setAnalysisMode("keyframes")} aria-pressed={workspace.analysisMode === "keyframes"} className={`rounded-[9px] px-3 py-1.5 text-[11px] font-medium ${workspace.analysisMode === "keyframes" ? "border border-[#1b4356] bg-[#0b1d27] text-[#c7efff]" : "text-[#737b84]"}`}>
            关键帧分析
          </button>
          <button type="button" onClick={() => workspace.setAnalysisMode("per-second")} aria-pressed={workspace.analysisMode === "per-second"} className={`rounded-[9px] px-3 py-1.5 text-[11px] font-medium transition hover:text-[#cbd3da] ${workspace.analysisMode === "per-second" ? "border border-[#1b4356] bg-[#0b1d27] text-[#c7efff]" : "text-[#737b84]"}`}>
            逐秒分析
          </button>
        </div>
      </div>
    </div>
  );
}

function AgentInputBar({ workspace }: { workspace: WorkspaceController }) {
  const fileInputRef = useRef<HTMLInputElement>(null);
  const imageInputRef = useRef<HTMLInputElement>(null);
  const busy = workspace.status === "uploading" || workspace.status === "searching" || workspace.status === "rendering";
  const [listening, setListening] = useState(false);
  const composing = useRef(false);
  const [voiceError, setVoiceError] = useState<string>();

  async function onFileChange(event: React.ChangeEvent<HTMLInputElement>) {
    const files = Array.from(event.target.files ?? []);
    if (!files.length) {
      return;
    }

    await workspace.handleUpload(files);
    event.target.value = "";
  }

  async function onImageChange(event: React.ChangeEvent<HTMLInputElement>) {
    const file = event.target.files?.[0];
    if (!file) return;
    await workspace.handleQueryImage(file);
    event.target.value = "";
  }

  function submit(event: React.FormEvent) {
    event.preventDefault();
    if (busy || composing.current || !workspace.query.trim()) return;
    void workspace.handleSearch();
  }

  function startVoiceInput() {
    type BrowserRecognition = {
      lang: string;
      start: () => void;
      onresult: (event: { results: ArrayLike<{ 0: { transcript: string } }> }) => void;
      onend: () => void;
      onerror: () => void;
    };
    const browserWindow = window as unknown as {
      SpeechRecognition?: new () => BrowserRecognition;
      webkitSpeechRecognition?: new () => BrowserRecognition;
    };
    const SpeechRecognition = browserWindow.SpeechRecognition ?? browserWindow.webkitSpeechRecognition;
    if (!SpeechRecognition) {
      setVoiceError("当前浏览器不支持语音输入，请直接输入剪辑需求。");
      return;
    }
    const recognition = new SpeechRecognition();
    recognition.lang = "zh-CN";
    recognition.onresult = (event) => workspace.setQuery(event.results[0][0].transcript);
    recognition.onend = () => setListening(false);
    recognition.onerror = () => { setListening(false); setVoiceError("语音输入未成功，请检查麦克风权限或直接输入。"); };
    setVoiceError(undefined);
    setListening(true);
    try { recognition.start(); } catch { setListening(false); setVoiceError("无法启动麦克风，请直接输入。"); }
  }

  const revision = workspace.editingSession?.state.metadata?.code_revision;
  return (
    <form onSubmit={submit} className="agent-input rounded-[18px] border border-[#202326] bg-[#111213] p-3">
      {revision && (
        <details className="mb-2 text-[11px] text-zinc-300">
          <summary className="cursor-pointer text-sky-200">剪辑程序与审片记录</summary>
          <div className="mt-2 max-h-48 space-y-1 overflow-auto">
            {!!revision.shotcut_calls?.length && (
              <p aria-label="Shotcut MCP 调用记录" className="break-words text-sky-200">
                Shotcut MCP　{revision.shotcut_calls.join(" → ")}
              </p>
            )}
            <pre aria-label="剪辑程序源码" className="whitespace-pre-wrap break-words rounded-md bg-black/40 p-2">{revision.source}</pre>
            {revision.feedback.map((text, i) => (
              <p className="break-words" key={i}>第 {i+1} 次 · {i + 1 === revision.attempts ? "通过" : "修订"}　{text}</p>
            ))}
          </div>
        </details>
      )}
      <div className="mb-2 flex flex-wrap gap-1.5">
        <InputToolButton type="button" disabled={busy} onClick={() => fileInputRef.current?.click()}>
          {workspace.status === "uploading" ? (
            <Loader2 className="h-3.5 w-3.5 animate-spin" />
          ) : (
            <Upload className="h-3.5 w-3.5" />
          )}
          上传原片
        </InputToolButton>
        <InputToolButton type="button" disabled={busy} onClick={() => imageInputRef.current?.click()}>
          <ImageIcon className="h-3.5 w-3.5" /> {workspace.queryImageName ?? "参考图"}
        </InputToolButton>
        <InputToolButton disabled={busy} pressed={workspace.codeMode}
          onClick={() => workspace.setCodeMode(!workspace.codeMode)}>
          编程剪辑
        </InputToolButton>
        {workspace.editingSession && (
          <ShotcutPanel
            key={workspace.editingSession.editing_session_id + "-" + workspace.editingSession.state_version}
            disabled={busy || Boolean(workspace.queryImageName)}
            previous={workspace.renderResult?.result?.shotcut_plan}
            submit={workspace.handleSearch}
          />
        )}
        <InputToolButton
          type="button"
          onClick={workspace.handleRollback}
          disabled={!workspace.editingSession || workspace.editingSession.state_version <= 1 || busy}
        >
          <Clock3 className="h-3.5 w-3.5" /> 回退
        </InputToolButton>
      </div>
      {workspace.codeMode && (
        <p className="mb-2 text-[11px] text-sky-200">VideoStudio 自动编写 Python、预览审片并导出工程。需要 React 工程时，在需求里写“用 Remotion”。</p>
      )}
      {!workspace.codeMode && /^用 Shotcut/i.test(workspace.query) && (
        <p className="mb-2 text-[11px] text-sky-200">可修改下方参数。单独导出成片和工程，网页草稿保留原剪辑。</p>
      )}
      <div className="relative">
        <button type="button" onClick={() => fileInputRef.current?.click()} aria-label="添加视频附件" className="absolute left-1.5 top-1/2 grid h-8 w-8 -translate-y-1/2 place-items-center rounded-full text-[#737b84] transition hover:bg-white/[0.06] hover:text-white">
          <Plus className="h-4.5 w-4.5" />
        </button>
        <input
          id="agent-query"
          aria-label="剪辑需求"
          onCompositionStart={() => { composing.current = true; }}
          onCompositionEnd={() => { composing.current = false; }}
          onKeyDown={(event) => {
            if (event.key === "Enter" && (event.nativeEvent.isComposing || composing.current || event.keyCode === 229)) event.preventDefault();
          }}
          value={workspace.query}
          onChange={(event) => workspace.setQuery(event.target.value)}
          className="h-11 w-full rounded-full border border-[#25282b] bg-[#080909] pl-11 pr-[130px] text-[12px] text-[#edf1f4] outline-none placeholder:text-[#69717b] focus:border-[#37404a]"
          placeholder="输入剪辑或译制需求"
        />
        <input id="video-upload" ref={fileInputRef} className="hidden" type="file" accept="video/*" multiple onChange={onFileChange} />
        <input ref={imageInputRef} className="hidden" type="file" accept="image/*" onChange={onImageChange} />
        <div className="absolute right-1.5 top-1/2 flex -translate-y-1/2 items-center gap-1">
          <button type="button" onClick={() => workspace.setSearchDepth(workspace.searchDepth === "instant" ? "deep" : "instant")} title="切换召回深度" className="inline-flex h-8 items-center gap-1 rounded-full px-2 text-[10px] text-[#858f99] transition hover:bg-white/[0.06] hover:text-white">
            {workspace.searchDepth === "instant" ? "快速" : "深入"} <ChevronDown className="h-3.5 w-3.5" />
          </button>
          <button type="button" onClick={startVoiceInput} aria-label="语音输入" aria-pressed={listening} className={`grid h-8 w-8 place-items-center rounded-full transition hover:bg-white/[0.06] hover:text-white ${listening ? "bg-[#0b1d27] text-[#6cc7ff]" : "text-[#858f99]"}`}>
            {listening ? <Loader2 className="h-4 w-4 animate-spin" /> : <Mic className="h-4 w-4" />}
          </button>
          <button
            type="submit"
            aria-label="发送剪辑需求"
            disabled={busy || !workspace.query.trim()}
            className="grid h-8 w-8 place-items-center rounded-full bg-[#f5f7f8] text-[#050606] transition hover:bg-white disabled:cursor-not-allowed disabled:bg-[#2a2d31] disabled:text-[#7b838c]"
          >
            {workspace.status === "searching" ? (
              <Loader2 className="h-4 w-4 animate-spin" />
            ) : (
              <ArrowUp className="h-4 w-4" />
            )}
          </button>
        </div>
      </div>
      <div role={workspace.error || voiceError ? "alert" : "status"} aria-live="polite" className="mt-2 text-[11px] text-[#9ca3af]">
        {workspace.error ?? voiceError ?? (busy ? workspace.progressLabel : "Enter 发送 · 草稿自动保存")}
      </div>
      {workspace.error && workspace.editingSession && <button type="button" disabled={busy} onClick={() => void workspace.handleRefreshSession()} className="mt-2 text-[12px] text-[#6cc7ff] underline">刷新剪辑版本</button>}
    </form>
  );
}

function RailIcon({ icon: Icon, label, onClick }: { icon: React.ComponentType<{ className?: string }>; label: string; onClick: () => void }) {
  return (
    <button type="button" onClick={onClick} aria-label={label} title={label} className="grid h-9 w-9 place-items-center rounded-[10px] transition hover:bg-[#111213] hover:text-[#cbd3da]">
      <Icon className="h-4.5 w-4.5" />
    </button>
  );
}

function SmallIconButton({ icon: Icon, label, onClick, active = false, disabled = false }: { icon: React.ComponentType<{ className?: string }>; label: string; onClick: () => void; active?: boolean; disabled?: boolean }) {
  return (
    <button type="button" onClick={onClick} disabled={disabled} aria-label={label} title={label} aria-pressed={active} className={`grid h-6 w-6 place-items-center rounded-[7px] transition hover:bg-white/[0.06] hover:text-[#dce2e7] disabled:cursor-not-allowed disabled:opacity-30 ${active ? "bg-[#0b1d27] text-[#6cc7ff]" : "text-[#737b84]"}`}>
      <Icon className="h-3.5 w-3.5" />
    </button>
  );
}

function ControlButton({ icon: Icon, label, onClick }: { icon: React.ComponentType<{ className?: string }>; label: string; onClick: () => void }) {
  return (
    <button type="button" onClick={onClick} aria-label={label} title={label} className="grid h-8 w-8 place-items-center rounded-[10px] transition hover:bg-white/[0.06] hover:text-white">
      <Icon className="h-4 w-4" />
    </button>
  );
}

function InputToolButton({
  children,
  type = "button",
  onClick,
  disabled,
  pressed,
}: {
  children: React.ReactNode;
  type?: "button" | "submit";
  onClick?: () => void | Promise<void>;
  disabled?: boolean;
  pressed?: boolean;
}) {
  return (
    <button
      type={type}
      onClick={onClick}
      aria-pressed={pressed}
      disabled={disabled}
      className="inline-flex items-center gap-1.5 rounded-full border border-[#25282b] bg-[#0a0b0c] px-2.5 py-1 text-[10px] font-medium text-[#9ca3af] transition hover:border-[#34383c] hover:text-white aria-pressed:border-sky-500/50 aria-pressed:text-sky-200 disabled:cursor-not-allowed disabled:opacity-45"
    >
      {children}
    </button>
  );
}

function VideoStudioLogo({ className = "h-7 w-7" }: { className?: string }) {
  return (<svg className={`${className ?? "h-8 w-8"} shrink-0 text-white`} viewBox="0 0 24 24" aria-label="VideoStudio 剪辑工作台标志" role="img" fill="none" stroke="currentColor" strokeWidth="1.7"><rect x="3" y="3" width="18" height="18" rx="4"/><path d="M3 9h18M9 3 6 9m10-6-3 6m-3 3 6 3-6 3v-6Z"/></svg>);
}

function formatTime(value: number) {
  const minutes = Math.floor(value / 60);
  const seconds = Math.floor(value % 60);
  return `${minutes}:${String(seconds).padStart(2, "0")}`;
}

function errorMessage(caught: unknown) {
  return userFacingErrorMessage(caught instanceof Error ? caught.message : "未知错误");
}
