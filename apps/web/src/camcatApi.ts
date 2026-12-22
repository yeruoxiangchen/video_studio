import type {
  AgenticSearchResponse as AgenticSearchDto,
  AgentDispatchResponse as AgentDispatchDto,
  AfterEditLocalization,
  EditingSessionResponse as EditingSessionDto,
  EditCommandBatch as EditCommandBatchDto,
  EditingProjectV2,
  JobResponse as JobDto,
  SourceMediaReference as SourceMediaDto,
  SourceUploadResponse as SourceUploadDto,
  LocalizationContext as LocalizationContextDto,
  TranslateRequest,
  DubRequest,
} from "./generated/api";

export type FetchLike = typeof fetch;
export type DomainEditCommand = EditCommandBatchDto["commands"][number];

export type ProjectResponse = {
  project_id: string;
  name: string;
  created_at: string;
  updated_at: string;
};

export type ProjectWithSessions = ProjectResponse & { sessions: EditingSessionResponse[] };

export type PageResponse<T> = {
  items: T[];
  next_cursor?: string;
};

export type UploadedVideoResponse = {
  video_id: string;
  status: string;
  filename: string;
  job_id?: string;
  segment_count: number;
  duration_seconds?: number;
  playback_url?: string;
  error?: string;
};

export type SourceMediaReference = SourceMediaDto & {
  media_id: string;
  filename: string;
  content_type: string;
  storage_key: string;
  expires_at: string;
  duration_seconds?: number;
  width?: number;
  height?: number;
  has_audio?: boolean;
  playback_url?: string;
};

export type SourceUploadResponse = Omit<SourceUploadDto, "media"> & {
  batch_id: string;
  status: string;
  job_id: string;
  expires_at: string;
  media: SourceMediaReference[];
};

export type AgentProgressEvent = {
  event: string;
  mcp_calls?: NodeTraceItem["mcp_calls"];
  graph_run_id?: string;
  node?: string;
  status?: string;
  duration_ms?: number;
  message: string;
  session?: EditingSessionResponse;
  agent_run?: AgenticSearchResponse;
  localization_job_id?: string;
  render_job_id?: string;
};

export type RankedSegment = {
  segment_id: string;
  video_id: string;
  start_time: number;
  end_time: number;
  score: number;
  reranker_score: number;
  caption: string;
  tags: string[];
  route_scores: Record<string, number>;
  route_ranks: Record<string, number>;
  thumbnail_url?: string;
  source_video_url?: string;
  event_type?: string;
  risk_score: number;
  semantic_metadata: Record<string, unknown>;
  license_name: string;
  source_url: string;
};

export type CutFinding = {
  kind: string;
  segment_id: string;
  shot: number;
  start_s: number;
  end_s: number;
  evidence: string;
};

export type CreationGrade = {
  verdict: "matches" | "mismatch" | "uncertain"; quality: number; evidence: string;
};
export type CreationRecord = {
  route: "keyframe" | "upload" | "identity" | "continue" | "motion";
  opening: string; style: string; reference: number; selected: number;
  candidates: CreationGrade[]; frames: CreationGrade[]; note: string;
};

export type CutReview = {
  summary: string;
  repair_requested: boolean;
  previews: number;
  checked_frames: number;
  semantic_shot: number | null;
  initial: CutFinding[];
  remaining: CutFinding[];
  rounds: { tool: string; target: string; accepted: boolean; remaining: CutFinding[]; reason?: string }[];
  scenes?: { shot: number; picture: string; start_s: number; end_s: number; origin: string; creation?: CreationRecord }[];
  story?: string;
  observations?: { shot: number; verdict: string; evidence: string }[];
  audio?: { silent: boolean; peak_db: number; rms_db: number; clipped: boolean };
};

export type NodeTraceItem = {
  cut_review?: CutReview;
  node_name?: string;
  mcp_calls?: { tool: string; status: string; duration_ms: number }[];
  name?: string;
  status?: string;
  duration_ms?: number;
  elapsed_ms?: number;
};

export type AgenticSearchResponse = Omit<AgenticSearchDto, "node_trace" | "ranked_segments"> & {
  graph_run_id: string;
  thread_id: string;
  final_answer: string;
  route_sequence: string[];
  node_trace: NodeTraceItem[];
  ranked_segments: RankedSegment[];
};

export type EditingState = EditingProjectV2 & {
  metadata?: Record<string, unknown> & {
    source_media?: SourceMediaReference[];
    source_segments?: Array<Record<string, unknown>>;
    code_revision?: {
      source: string;
      shotcut_calls?: string[];
      backend: "shotcut" | "remotion";
      attempts: number;
      feedback: string[];
      effects: ShotcutPlan;
    };
  };
};

export type EditingSessionResponse = Omit<EditingSessionDto, "state"> & {
  editing_session_id: string;
  state_version: number;
  state: EditingState;
  updated_at?: string;
};

export type JobResponse = Omit<JobDto, "status" | "result"> & {
  job_id: string;
  kind?: string;
  status: "queued" | "running" | "succeeded" | "failed" | "cancelled" | "dead_letter";
  progress: number;
  result?: {
    output_url?: string;
    download_url?: string;
    shotcut_download_url?: string;
    code_backend?: "shotcut" | "remotion";
    shotcut_tools?: string[];
    tracking?: Array<{
      shot: number; frames: number; visible: number; longest_gap: number; start_frame: number; gaps: number[][];
      identity?: {
        model: string; checks: number; switches: number; reacquisitions: number;
        events: {frame: number; action: "replace" | "recover" | "review"}[];
      };
    }>;
    feedback?: Array<{shot: number; selected: number; goal: number; metric: string; status: string;
      trials: Array<{parameter: number; value: number | null}>}>;
    shotcut_plan?: ShotcutPlan;
    shotcut_mixdown?: boolean;
    shotcut_expires_at?: string | null;
    subtitle_url?: string;
    duration_seconds?: number;
    file_size?: number;
    width?: number;
    height?: number;
    [key: string]: unknown;
  };
  error?: string;
};

export type RenderJobResponse = JobResponse;
export type LocalizationContext = Omit<LocalizationContextDto, "jobs"> & { jobs: JobResponse[] };

export type AuditEvent = {
  audit_event_id: string;
  event_type: string;
  metadata: Record<string, unknown>;
  created_at: string;
};

export type WorkspaceEvidenceItem = {
  id: string;
  title: string;
  meta: string;
  kind: "video" | "doc" | "image";
  active?: boolean;
  thumbnail?: string;
  videoId?: string;
  segmentId?: string;
  sourceVideoUrl?: string;
  startTime?: number;
  endTime?: number;
  score?: number;
};

export type WorkspaceTraceRow = {
  time: string;
  name: string;
  status: "done" | "running" | "failed";
  elapsed?: string;
};

export type WorkspaceRunView = {
  review?: CutReview;
  evidence: WorkspaceEvidenceItem[];
  trace: WorkspaceTraceRow[];
  selectedSegment?: RankedSegment;
  finalAnswer: string;
  routeLabel: string;
};

type ClientOptions = { baseUrl: string; userId: string; fetchImpl?: FetchLike };
type RequestOptions = {
  method: "GET" | "POST" | "DELETE";
  body?: BodyInit | string;
  headers?: Record<string, string>;
};

export function userFacingErrorMessage(message: string): string {
  if (/Bailian transport failure|transient provider response 502/i.test(message)) {
    return "无法连接阿里云百炼。请检查 CAMCAT_BAILIAN_API_HOST 是否为可访问的工作空间根地址，并确认已配置有效 API Key；修改 .env 后需重启 api、worker 和 provider-gateway。";
  }
  if (/Bailian rejected the request with HTTP (401|403)/i.test(message)) {
    return "阿里云百炼拒绝了凭据。请更新 CAMCAT_BAILIAN_API_KEY，并重启 api、worker 和 provider-gateway。";
  }
  return message;
}

export class CamCatApiError extends Error {
  readonly details: Record<string, unknown>;
  readonly requestId?: string;

  constructor(readonly status: number, payload: unknown) {
    super(status === 409 ? "状态已更新，请刷新最新版本后重新提交。" : extractErrorDetail(payload));
    const body = (payload ?? {}) as { error?: unknown; request_id?: string };
    const envelope = (body.error ?? body) as { details?: Record<string, unknown>; request_id?: string };
    this.details = envelope.details ?? {};
    this.requestId = envelope.request_id ?? body.request_id;
  }
}

export function createCamCatApiClient({ baseUrl, userId, fetchImpl = fetch }: ClientOptions) {
  const normalizedBaseUrl = baseUrl.replace(/\/+$/, "");

  async function requestJson<T>(path: string, options: RequestOptions): Promise<T> {
    const response = await fetchImpl(`${normalizedBaseUrl}${path}`, {
      method: options.method,
      body: options.body,
      headers: { "X-User-Id": userId, ...options.headers },
    });
    const payload = await readJson(response);
    if (!response.ok) {
      throw new CamCatApiError(response.status, payload);
    }
    return payload as T;
  }

  function json<T>(path: string, method: "POST", body: unknown) {
    return requestJson<T>(path, {
      method,
      headers: { "content-type": "application/json" },
      body: JSON.stringify(body),
    });
  }

  function listProjects(cursor?: string) {
    const params = new URLSearchParams({ include_sessions: "true" });
    if (cursor) params.set("cursor", cursor);
    return requestJson<PageResponse<ProjectWithSessions>>(`/api/v1/projects?${params}`, {method: "GET"});
  }

  async function listAllProjects(): Promise<ProjectWithSessions[]> {
    const projects = new Map<string, ProjectWithSessions>();
    const cursors = new Set<string>();
    let cursor: string | undefined;
    do {
      const page = await listProjects(cursor);
      for (const project of page.items) projects.set(project.project_id, project);
      cursor = page.next_cursor ?? undefined;
      if (cursor) {
        if (cursors.has(cursor)) throw new Error("项目分页游标重复，请刷新重试。");
        cursors.add(cursor);
      }
    } while (cursor);
    return [...projects.values()];
  }

  return {
    listProjects,
    listAllProjects,

    createProject(name: string) {
      return json<ProjectResponse>("/api/v1/projects", "POST", { name });
    },

    uploadSourceMedia(files: File[], analysisMode: "keyframes" | "per-second" = "keyframes") {
      const form = new FormData();
      files.forEach((file) => form.append("files", file));
      form.append("analysis_mode", analysisMode);
      return requestJson<SourceUploadResponse>("/api/v1/source-media", {
        method: "POST",
        body: form,
      });
    },

    async uploadVideo(
      file: File,
      provenance: { licenseName: string; sourceUrl: string },
      analysisMode: "keyframes" | "per-second" = "keyframes",
    ) {
      if (
        !provenance ||
        !provenance.licenseName.trim() ||
        provenance.licenseName.trim().toLowerCase() === "user-provided" ||
        !/^https?:\/\//i.test(provenance.sourceUrl)
      ) {
        throw new Error("Permanent library imports require a license and HTTP(S) source URL");
      }
      const form = new FormData();
      form.append("file", file);
      form.append("license_name", provenance.licenseName);
      form.append("source_url", provenance.sourceUrl);
      form.append("analysis_mode", analysisMode);
      return requestJson<UploadedVideoResponse>("/api/v1/videos", { method: "POST", body: form });
    },

    getVideo(videoId: string) {
      return requestJson<UploadedVideoResponse>(`/api/v1/videos/${encodeURIComponent(videoId)}`, {
        method: "GET",
      });
    },

    createNarratedReel(body: FormData) {
      return requestJson<JobResponse>("/api/v1/narrated-reels", { method: "POST", body });
    },

    getJob(jobId: string) {
      return requestJson<JobResponse>(`/api/v1/jobs/${encodeURIComponent(jobId)}`, { method: "GET" });
    },

    getLocalizationContext(sessionId: string, sourceTrackId?: string) {
      return requestJson<LocalizationContext>(
        `/api/v1/editing/sessions/${encodeURIComponent(sessionId)}/localization${sourceTrackId ? `?source_track_id=${encodeURIComponent(sourceTrackId)}` : ""}`, {method: "GET"},
      );
    },

    translateSubtitles(sessionId: string, payload: TranslateRequest) {
      return json<JobResponse>(
        `/api/v1/editing/sessions/${encodeURIComponent(sessionId)}/localization/translate`, "POST", payload,
      );
    },

    dubSubtitles(sessionId: string, payload: DubRequest) {
      return json<JobResponse>(
        `/api/v1/editing/sessions/${encodeURIComponent(sessionId)}/localization/dub`, "POST", payload,
      );
    },

    applyLocalizationResult(sessionId: string, jobId: string, baseVersion: number) {
      return json<EditingSessionResponse>(
        `/api/v1/editing/sessions/${encodeURIComponent(sessionId)}/localization/${encodeURIComponent(jobId)}/apply`,
        "POST", {base_version: baseVersion},
      );
    },

    confirmLocalizationReview(sessionId: string, baseVersion: number) {
      return json<EditingSessionResponse>(
        `/api/v1/editing/sessions/${encodeURIComponent(sessionId)}/localization/review`,
        "POST", {base_version: baseVersion, confirmed: true},
      );
    },

    async downloadLocalizationDelivery(sessionId: string, jobId: string, baseVersion: number) {
      const path = `/api/v1/editing/sessions/${encodeURIComponent(sessionId)}/localization/delivery/${encodeURIComponent(jobId)}?base_version=${baseVersion}`;
      const response = await fetchImpl(`${normalizedBaseUrl}${path}`, {method: "GET", headers: {"X-User-Id": userId}});
      if (!response.ok) throw new CamCatApiError(response.status, await readJson(response));
      return response.blob();
    },

    listJobs(cursor?: string) {
      const suffix = cursor ? `?cursor=${encodeURIComponent(cursor)}` : "";
      return requestJson<PageResponse<JobResponse>>(`/api/v1/jobs${suffix}`, { method: "GET" });
    },

    cancelJob(jobId: string) {
      return requestJson<JobResponse>(`/api/v1/jobs/${encodeURIComponent(jobId)}/cancel`, {
        method: "POST",
      });
    },

    retryJob(jobId: string) {
      return requestJson<JobResponse>(`/api/v1/jobs/${encodeURIComponent(jobId)}/retry`, {
        method: "POST",
      });
    },

    runAgenticSearch(queryText: string, topK = 8, queryImageBase64?: string) {
      return json<AgenticSearchResponse>("/api/v1/search/agentic", "POST", {
        query_text: queryText || undefined,
        query_image_base64: queryImageBase64,
        top_k: topK,
        retrieval_mode: "multimodal",
        thread_id: `web_${Date.now()}`,
      });
    },

    createEditingSession(
      videoId: string | undefined,
      currentGoal: string,
      sourceJobId?: string,
      projectId?: string,
    ) {
      return json<EditingSessionResponse>("/api/v1/editing/sessions", "POST", {
        project_id: projectId,
        video_id: videoId,
        source_job_id: sourceJobId,
        current_goal: currentGoal,
      });
    },

    listEditingSessions(projectId?: string, cursor?: string) {
      const params = new URLSearchParams();
      if (projectId) params.set("project_id", projectId);
      if (cursor) params.set("cursor", cursor);
      const suffix = params.size ? `?${params.toString()}` : "";
      return requestJson<PageResponse<EditingSessionResponse>>(`/api/v1/editing/sessions${suffix}`, {
        method: "GET",
      });
    },

    getEditingSession(editingSessionId: string) {
      return requestJson<EditingSessionResponse>(
        `/api/v1/editing/sessions/${encodeURIComponent(editingSessionId)}`,
        { method: "GET" },
      );
    },

    async deleteEditingSession(editingSessionId: string) {
      await requestJson<unknown>(`/api/v1/editing/sessions/${encodeURIComponent(editingSessionId)}`, {
        method: "DELETE",
      });
    },

    getEditingSessionAudit(editingSessionId: string) {
      return requestJson<{ items: AuditEvent[]; next_cursor?: string }>(
        `/api/v1/editing/sessions/${encodeURIComponent(editingSessionId)}/audit`,
        { method: "GET" },
      );
    },

    applyEditCommands(
      editingSessionId: string,
      baseVersion: number,
      commands: DomainEditCommand[],
      reason: string,
    ) {
      return json<EditingSessionResponse>(
        `/api/v1/editing/sessions/${encodeURIComponent(editingSessionId)}/commands`,
        "POST",
        { base_version: baseVersion, commands, reason },
      );
    },

    runEditingAgent(
      editingSessionId: string,
      baseVersion: number,
      instruction: string,
      queryImageBase64?: string,
    ) {
      return json<EditingSessionResponse>(
        `/api/v1/editing/sessions/${encodeURIComponent(editingSessionId)}/agent`,
        "POST",
        { base_version: baseVersion, instruction, query_image_base64: queryImageBase64 },
      );
    },

    dispatchAgentAction(editingSessionId: string, baseVersion: number, instruction: string) {
      return json<Omit<AgentDispatchDto, "session" | "job"> & {session: EditingSessionResponse; job?: JobResponse | null}>(
        `/api/v1/editing/sessions/${encodeURIComponent(editingSessionId)}/agent/dispatch`,
        "POST", {base_version: baseVersion, instruction},
      );
    },

    prepareLocalizationSource(editingSessionId: string, baseVersion: number) {
      return json<EditingSessionResponse>(
        `/api/v1/editing/sessions/${encodeURIComponent(editingSessionId)}/localization/prepare`,
        "POST", {base_version: baseVersion},
      );
    },

    async runEditingAgentStream(
      editingSessionId: string,
      baseVersion: number,
      instruction: string,
      onEvent: (event: AgentProgressEvent) => void,
      queryImageBase64?: string,
      topK = 12,
      afterEdit?: AfterEditLocalization | null,
      shotcutPlan?: ShotcutPlan,
      codeMode?: boolean,
    ) {
      const path = `/api/v1/editing/sessions/${encodeURIComponent(editingSessionId)}/agent/stream`;
      const response = await fetchImpl(`${normalizedBaseUrl}${path}`, {
        method: "POST",
        headers: { "X-User-Id": userId, "content-type": "application/json" },
        body: JSON.stringify({
          base_version: baseVersion,
          instruction,
          query_image_base64: queryImageBase64,
          top_k: topK,
          after_edit: afterEdit ?? undefined,
          shotcut_plan: shotcutPlan,
          code_mode: codeMode || undefined,
        }),
      });
      if (!response.ok) {
        const payload = await readJson(response);
        throw new CamCatApiError(response.status, payload);
      }
      if (!response.body) throw new Error("Agent 进度流不可用");
      let completed: EditingSessionResponse | undefined;
      let agentRun: AgenticSearchResponse | undefined;
      let graphRunId: string | undefined;
      let localizationJobId: string | undefined;
      let renderJobId: string | undefined;
      let failure: AgentProgressEvent | undefined;
      let lastEventId = -1;
      try {
        for await (const event of parseServerSentEvents(response.body)) {
          const parsedId = Number.parseInt(event.id ?? "", 10);
          if (Number.isFinite(parsedId)) lastEventId = Math.max(lastEventId, parsedId);
          const progress = { event: event.event, ...JSON.parse(event.data) } as AgentProgressEvent;
          graphRunId = progress.graph_run_id ?? graphRunId;
          onEvent(progress);
          if (progress.event === "failed") {
            failure = progress;
            break;
          }
          if (progress.event === "completed") {
            completed = progress.session;
            agentRun = progress.agent_run;
            localizationJobId = progress.localization_job_id;
            renderJobId = progress.render_job_id;
          }
        }
        if (!completed && !failure) throw new Error("Agent 进度流提前中断");
      } catch (error) {
        if (!graphRunId) throw error;
        try {
          const replayPath = `/api/v1/graph-runs/${encodeURIComponent(graphRunId)}/events?after=${lastEventId}`;
          const replayResponse = await fetchImpl(`${normalizedBaseUrl}${replayPath}`, {
            method: "GET",
            headers: { "X-User-Id": userId },
          });
          if (replayResponse.ok && replayResponse.body) {
            for await (const event of parseServerSentEvents(replayResponse.body)) {
              const progress = {
                event: event.event,
                ...JSON.parse(event.data),
              } as AgentProgressEvent;
              onEvent(progress);
            }
          }
        } catch {
          // Polling below remains the recovery source of truth when event replay also disconnects.
        }
        for (let attempt = 0; attempt < 120; attempt += 1) {
          const run = await requestJson<{ status: string; editing_session_id?: string; state?: {localization_job_id?: string; render_job_id?: string}; error?: string }>(
            `/api/v1/graph-runs/${encodeURIComponent(graphRunId)}`,
            { method: "GET" },
          );
          if (run.status === "failed") throw new Error(run.error || (error instanceof Error ? error.message : String(error)));
          if (run.status === "succeeded" && run.editing_session_id) {
            localizationJobId = run.state?.localization_job_id;
            renderJobId = run.state?.render_job_id;
            completed = await requestJson<EditingSessionResponse>(
              `/api/v1/editing/sessions/${encodeURIComponent(run.editing_session_id)}`,
              { method: "GET" },
            );
            agentRun = await requestJson<AgenticSearchResponse>(
              `/api/v1/graph-runs/${encodeURIComponent(graphRunId)}/search-result`,
              { method: "GET" },
            );
            break;
          }
          await new Promise((resolve) => setTimeout(resolve, 1000));
        }
      }
      if (failure) throw new Error(failure.message);
      if (!completed) throw new Error("Agent 进度流在返回剪辑状态前中断");
      if (!agentRun) throw new Error("Agent 进度流未返回本轮检索证据");
      if (afterEdit && !localizationJobId) throw new Error("剪辑已结束，但未取得后续译制任务，请刷新查看当前版本");
      return { session: completed, agentRun, localizationJobId, renderJobId };
    },

    rollbackEditingSession(editingSessionId: string, baseVersion: number, targetVersion: number) {
      return json<EditingSessionResponse>(
        `/api/v1/editing/sessions/${encodeURIComponent(editingSessionId)}/rollback`,
        "POST",
        { base_version: baseVersion, target_version: targetVersion },
      );
    },

    renderEditingSession(editingSessionId: string, baseVersion: number) {
      return json<JobResponse>(
        `/api/v1/editing/sessions/${encodeURIComponent(editingSessionId)}/render`,
        "POST",
        { base_version: baseVersion, renderer: "ffmpeg", quality_profile: "standard" },
      );
    },
  };
}

export async function waitForJob(
  getJob: (jobId: string) => Promise<JobResponse>,
  jobId: string,
  options: {
    intervalMs?: number;
    timeoutMs?: number;
    onProgress?: (job: JobResponse) => void;
  } = {},
) {
  const intervalMs = options.intervalMs ?? 1000;
  const deadline = Date.now() + (options.timeoutMs ?? 20 * 60 * 1000);
  let consecutiveErrors = 0;
  while (Date.now() < deadline) {
    let job: JobResponse;
    try {
      job = await getJob(jobId);
      consecutiveErrors = 0;
    } catch (error) {
      const transient = error instanceof TypeError ||
        (error instanceof CamCatApiError && [429, 502, 503, 504].includes(error.status));
      if (!transient || ++consecutiveErrors >= 3) throw error;
      await new Promise((resolve) => setTimeout(resolve, intervalMs * consecutiveErrors));
      continue;
    }
    options.onProgress?.(job);
    if (job.status === "succeeded") return job;
    if (job.status === "failed" || job.status === "cancelled" || job.status === "dead_letter") {
      throw new Error(userFacingErrorMessage(job.error || `job ${jobId} ${job.status}`));
    }
    await new Promise((resolve) => setTimeout(resolve, intervalMs));
  }
  throw new Error(`job ${jobId} timed out`);
}

type SearchAndPlanApi = Pick<
  ReturnType<typeof createCamCatApiClient>,
  "createEditingSession" | "runEditingAgentStream"
>;

export type ShotcutAction = { tool: string; [field: string]: number | string };
export type ShotcutPlan = { actions: ShotcutAction[] };

export async function runSearchAndPlan(
  api: SearchAndPlanApi,
  options: {
    query: string;
    afterEdit?: AfterEditLocalization | null;
    shotcutPlan?: ShotcutPlan;
    codeMode?: boolean;
    uploadedVideoId?: string;
    sourceJobId?: string;
    projectId?: string;
    currentSession?: EditingSessionResponse;
    queryImageBase64?: string;
    topK?: number;
    onAgentEvent?: (event: AgentProgressEvent) => void;
    onSessionCreated?: (session: EditingSessionResponse) => void;
  },
) {
  const sourceVideoId = options.uploadedVideoId;
  if (!sourceVideoId && !options.sourceJobId && !options.currentSession && !options.projectId) {
    throw new Error("请先上传一个或多个用户原片。");
  }

  const session =
    options.currentSession ??
    (await api.createEditingSession(sourceVideoId, options.query, options.sourceJobId, options.projectId));
  if (!options.currentSession) options.onSessionCreated?.(session);
  const completed = await api.runEditingAgentStream(
    session.editing_session_id,
    session.state_version,
    options.query,
    options.onAgentEvent ?? (() => undefined),
    options.queryImageBase64,
    options.topK ?? 8,
    options.afterEdit,
    options.shotcutPlan,
    options.codeMode,
  );
  return { agentRun: completed.agentRun, editingSession: completed.session, localizationJobId: completed.localizationJobId, renderJobId: completed.renderJobId };
}

export async function* parseServerSentEvents(
  stream: ReadableStream<Uint8Array>,
): AsyncGenerator<{ event: string; data: string; id?: string }> {
  const reader = stream.getReader();
  const decoder = new TextDecoder();
  let buffer = "";
  try {
    while (true) {
      const { done, value } = await reader.read();
      buffer += decoder.decode(value, { stream: !done }).replace(/\r\n/g, "\n");
      let boundary = buffer.indexOf("\n\n");
      while (boundary >= 0) {
        const block = buffer.slice(0, boundary);
        buffer = buffer.slice(boundary + 2);
        const event = block.match(/^event:\s*(.+)$/m)?.[1] ?? "message";
        const id = block.match(/^id:\s*(.+)$/m)?.[1];
        const data = block
          .split("\n")
          .filter((line) => line.startsWith("data:"))
          .map((line) => line.slice(5).trimStart())
          .join("\n");
        if (data) yield { event, data, id };
        boundary = buffer.indexOf("\n\n");
      }
      if (done) break;
    }
  } finally {
    reader.releaseLock();
  }
}

export function traceLabel(node: string, calls?: NodeTraceItem["mcp_calls"]) {
  return calls?.length ? `videostudio · ${calls.map(call => call.tool).join(" → ")}` : node;
}

export function mapAgenticRunToWorkspace(run: AgenticSearchResponse): WorkspaceRunView {
  const rankedSegments = run.ranked_segments ?? [];
  return {
    evidence: rankedSegments.map((segment, index) => ({
      id: segment.segment_id,
      title: segment.caption || segment.segment_id,
      meta: `${formatClock(segment.start_time)}-${formatClock(segment.end_time)} · score ${formatScore(segment.reranker_score)} · ${segment.license_name || "license unknown"}`,
      kind: "video",
      active: index === 0,
      thumbnail: segment.thumbnail_url,
      videoId: segment.video_id,
      segmentId: segment.segment_id,
      sourceVideoUrl: segment.source_video_url,
      startTime: segment.start_time,
      endTime: segment.end_time,
      score: segment.reranker_score,
    })),
    trace: (run.node_trace ?? []).map((item, index) => ({
      time: index === 0 ? "now" : `+${index}`,
      name: traceLabel(item.node_name ?? item.name ?? `node_${index + 1}`, item.mcp_calls),
      status: item.status === "failed" ? "failed" : item.status === "running" ? "running" : "done",
      elapsed:
        typeof item.duration_ms === "number"
          ? `${Math.round(item.duration_ms)}ms`
          : typeof item.elapsed_ms === "number"
            ? `${Math.round(item.elapsed_ms)}ms`
            : undefined,
    })),
    selectedSegment: rankedSegments[0],
    review: run.node_trace?.find(item => item.node_name === "review_cut")?.cut_review,
    finalAnswer: run.final_answer ?? "已完成本轮素材理解与检索。",
    routeLabel: run.route_sequence?.join(" → ") ?? "multimodal_retrieval",
  };
}

async function readJson(response: Response): Promise<unknown> {
  const text = await response.text();
  if (!text) return {};
  try {
    return JSON.parse(text);
  } catch {
    return { detail: text };
  }
}

function extractErrorDetail(payload: unknown) {
  if (payload && typeof payload === "object") {
    if ("error" in payload) {
      const error = (payload as { error?: { message?: unknown } }).error;
      if (typeof error?.message === "string") return userFacingErrorMessage(error.message);
    }
    if ("detail" in payload) {
      const detail = (payload as { detail?: unknown }).detail;
      return userFacingErrorMessage(typeof detail === "string" ? detail : JSON.stringify(detail));
    }
  }
  return "Unexpected backend error";
}

function formatClock(value: number) {
  const bounded = Math.max(0, Math.floor(value));
  return `${String(Math.floor(bounded / 60)).padStart(2, "0")}:${String(bounded % 60).padStart(2, "0")}`;
}

function formatScore(value?: number) {
  return typeof value === "number" ? value.toFixed(2) : "n/a";
}
