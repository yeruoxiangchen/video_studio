import React, { useCallback, useEffect, useMemo, useState } from "react";
import {
  Activity,
  BriefcaseBusiness,
  ChevronDown,
  ChevronRight,
  Clapperboard,
  Download,
  Loader2,
  Plus,
  RefreshCw,
  Scissors,
  Search,
  Trash2,
  X,
} from "lucide-react";
import CamCatWorkspacePage, { type ProductPage } from "./CamCatWorkspacePage";
import {previewMedia, selectPrimaryVideoSegments, selectSourceMedia, sessionSourceUrl} from "./src/previewMedia";
import {
  createCamCatApiClient,
  type EditingSessionResponse,
  type ProjectResponse,
  type ProjectWithSessions,
} from "./src/camcatApi";

import { NarratedDialog } from "./src/NarratedDialog";

type ProjectCreationMode = "edit" | "generate";
type OpenWorkspace = {
  project: ProjectResponse;
  session?: EditingSessionResponse;
  page?: ProductPage;
  initialInstruction?: string;
};

const videoGenerationPrefix = "生成一段视频。";

function videoSegmentCount(session?: EditingSessionResponse): number {
  const tracks = (session?.state.timeline?.tracks ?? []) as Array<{ type?: string; segments?: unknown[] }>;
  return tracks
    .filter((track) => track.type === "video")
    .reduce((count, track) => count + (track.segments?.length ?? 0), 0);
}

export default function CamCatApp() {
  const env = (import.meta as unknown as { env?: Record<string, string | undefined> }).env ?? {};
  const apiBase = env.VITE_CAMCAT_API_BASE || "";
  const userId = env.VITE_CAMCAT_USER_ID ?? "camcat-local-user";
  const api = useMemo(() => createCamCatApiClient({ baseUrl: apiBase, userId }), [apiBase, userId]);
  const [projects, setProjects] = useState<ProjectWithSessions[]>([]);
  const [openWorkspace, setOpenWorkspace] = useState<OpenWorkspace>();
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string>();
  const [filter, setFilter] = useState("");
  const [order, setOrder] = useState("recent");
  const [narrating, setNarrating] = useState(false);
  const [creationMode, setCreationMode] = useState<ProjectCreationMode>();

  const reload = useCallback(async () => {
    setLoading(true);
    setError(undefined);
    try {
      setProjects(await api.listAllProjects());
    } catch (caught) {
      setError(caught instanceof Error ? caught.message : "加载项目失败");
    } finally {
      setLoading(false);
    }
  }, [api]);

  useEffect(() => {
    void reload();
  }, [reload]);

  async function createProject(value: string) {
    const initialInstruction = creationMode === "generate" ? videoGenerationPrefix + value : undefined;
    const name = initialInstruction
      ? `生成视频 · ${Array.from(value.replace(/\s+/g, " ")).slice(0, 54).join("")}`
      : value;
    const project = await api.createProject(name);
    setCreationMode(undefined);
    setFilter("");
    setOpenWorkspace({ project, initialInstruction });
  }

  async function removeSession(projectId: string, sessionId: string) {
    if (!window.confirm("删除这个剪辑会话及其编辑记录？此操作无法撤销。")) return;
    try {
      await api.deleteEditingSession(sessionId);
    } catch (error) {
      setError(error instanceof Error ? error.message : "删除会话失败，请刷新重试");
      return;
    }
    setProjects((current) =>
      current.map((project) =>
        project.project_id === projectId
          ? { ...project, sessions: project.sessions.filter((session) => session.editing_session_id !== sessionId) }
          : project,
      ),
    );
  }

  function openProductPage(page: ProductPage) {
    const project = projects.find((candidate) => candidate.sessions.some((session) => selectSourceMedia(session).length > 0)) ?? projects[0];
    if (!project) return;
    const session = [...project.sessions].sort((a, b) => Date.parse(b.updated_at ?? "") - Date.parse(a.updated_at ?? ""))[0];
    setOpenWorkspace({ project, session, page });
  }

  if (openWorkspace) {
    return (
      <CamCatWorkspacePage
        key={`${openWorkspace.project.project_id}:${openWorkspace.session?.editing_session_id ?? "new"}`}
        project={openWorkspace.project}
        initialSession={openWorkspace.session}
        initialPage={openWorkspace.page}
        initialInstruction={openWorkspace.initialInstruction}
        onBack={() => {
          setOpenWorkspace(undefined);
          void reload();
        }}
      />
    );
  }

  return (
    <ProjectHomePage
      projects={projects}
      filter={filter} onFilter={setFilter} order={order} onOrder={setOrder}
      loading={loading}
      error={error}
      onRefresh={() => void reload()}
      onCreate={() => setCreationMode("edit")}
      onNarrate={() => setNarrating(true)}
      onGenerate={() => setCreationMode("generate")}
      onOpen={(project, session) => setOpenWorkspace({ project, session })}
      onNavigateProduct={openProductPage}
      onDeleteSession={(projectId, sessionId) => void removeSession(projectId, sessionId)}
    >
      {narrating && <NarratedDialog api={api} storageKey={`vid:reel:${userId}`} onClose={() => setNarrating(false)}/>}
      {creationMode && (
        <CreateProjectDialog
          mode={creationMode}
          onClose={() => setCreationMode(undefined)}
          onCreate={createProject}
        />
      )}
    </ProjectHomePage>
  );
}

function recentTime(project: ProjectWithSessions) {
  return project.sessions.reduce((latest, session) =>
    Math.max(latest, Date.parse(session.updated_at || "") || 0),
    Date.parse(project.updated_at || project.created_at) || 0);
}

function ProjectHomePage({
  filter, onFilter, order, onOrder,
  projects,
  loading,
  error,
  onRefresh,
  onCreate,
  onGenerate,
  onNarrate,
  onOpen,
  onNavigateProduct,
  onDeleteSession,
  children,
}: {
  projects: ProjectWithSessions[];
  filter: string;
  onFilter: (query: string) => void;
  order: string;
  onOrder: (order: string) => void;
  loading: boolean;
  error?: string;
  onRefresh: () => void;
  onCreate: () => void;
  onGenerate: () => void;
  onNarrate: () => void;
  onOpen: (project: ProjectResponse, session?: EditingSessionResponse) => void;
  onNavigateProduct: (page: ProductPage) => void;
  onDeleteSession: (projectId: string, sessionId: string) => void;
  children: React.ReactNode;
}) {
  const visible = useMemo(() => {
    const q = filter.trim().toLowerCase();
    const results = projects.filter(p => p.name.toLowerCase().includes(q)
      || p.sessions.some(s => [s.state.title, s.state.goal].some(value => value?.toLowerCase().includes(q))));
    if (order === "name") return results.sort((a,b) => a.name.localeCompare(b.name, "zh-CN"));
    if (order === "created") return results.sort((a,b) => Date.parse(b.created_at) - Date.parse(a.created_at));
    const times = new Map(results.map(p => [p, recentTime(p)]));
    return results.sort((a,b) => times.get(b)! - times.get(a)!);
  }, [filter, order, projects]);

  return (
    <div className="project-home h-dvh overflow-hidden bg-[#030404] text-[#cbd2d8]">
      <div className="flex h-full w-full flex-col">
        <header data-testid="app-header" className="home-header">
          <div className="studio-brand"><CamCatMark className="h-7 w-7" />剪辑工作台</div>
          <button type="button" className="home-button" onClick={onNarrate}>旁白成片</button>
          <button type="button" className="home-button" onClick={onGenerate}><Clapperboard />生成视频</button>
          <button type="button" className="home-button create" onClick={onCreate}><Plus />新建项目</button>
        </header>
        <div data-testid="project-layout" className="grid min-h-0 flex-1" style={{ gridTemplateColumns: "96px minmax(0, 1fr)" }}>
          <ProjectRail onNavigate={onNavigateProduct} disabled={!projects.length} />
          <main data-testid="project-content" className="project-content">
            <div className="project-controls">
              <div className="project-title"><h1>我的项目</h1>
                <span aria-live="polite">{loading ? "加载中" : filter.trim() ? `匹配 ${visible.length} / ${projects.length}` : `${projects.length} 个项目 · ${projects.reduce((n,p) => n + p.sessions.length, 0)} 个会话`}</span>
              </div>
              <label className="project-search">
                <Search aria-hidden="true" />
                <input type="search" aria-label="搜索项目" placeholder="搜索项目或会话" value={filter} onChange={e => onFilter(e.target.value)} />
              </label>
              <select aria-label="项目排序" value={order} onChange={e => onOrder(e.target.value)}>
                <option value="recent">最近更新</option>
                <option value="created">创建时间</option>
                <option value="name">项目名称</option>
              </select>
              <button type="button" className="home-button refresh" onClick={onRefresh} disabled={loading} aria-label="刷新项目" title="刷新项目">
                <RefreshCw className={loading ? "animate-spin" : ""} />
              </button>
            </div>
            {error && <div role="alert" className="mt-6 rounded-[14px] border border-[#7f1d1d] bg-[#2a1010] px-5 py-4 text-[13px] text-[#fca5a5]">{error}</div>}
            {loading && !projects.length && <div className="mt-12 grid flex-1 place-items-center"><div className="flex items-center gap-3 text-[#858f99]"><Loader2 className="h-5 w-5 animate-spin" />正在加载项目…</div></div>}
            {!loading && !error && !projects.length && (
              <div className="mt-10 grid min-h-[340px] place-items-center rounded-[20px] border border-dashed border-[#30353a] bg-[#0b0c0d] text-center">
                <div><BriefcaseBusiness className="mx-auto h-11 w-11 text-[#59636d]" /><h2 className="mt-5 text-xl font-semibold text-white">还没有项目</h2><p className="mt-2 text-[13px] text-[#747e87]">创建第一个项目，然后上传原片开始剪辑。</p><button type="button" onClick={onCreate} className="mt-6 rounded-[12px] bg-white px-5 py-3 text-[13px] font-semibold text-black">新建项目</button></div>
              </div>
            )}
            {!loading && !error && !!projects.length && !visible.length &&
              <div className="no-projects">没有匹配的项目或会话
                <button type="button" className="home-button" onClick={() => onFilter("")}>清空搜索</button>
              </div>}
            <div className="project-results">
              {visible.map((project, index) => <ProjectCard key={project.project_id} filter={filter} project={project} index={index} onOpen={onOpen} onDeleteSession={onDeleteSession} />)}
            </div>
          </main>
        </div>
      </div>
      {children}
    </div>
  );
}

function ProjectCard({ project, filter, index, onOpen, onDeleteSession }: { project: ProjectWithSessions; filter: string; index: number; onOpen: (project: ProjectResponse, session?: EditingSessionResponse) => void; onDeleteSession: (projectId: string, sessionId: string) => void }) {
  const [expanded, setExpanded] = useState(false);
  const tile = React.useRef<HTMLElement>(null);
  const [inView, setInView] = useState(false);
  const query = filter.trim().toLowerCase();
  const sessions = [...project.sessions].sort((a,b) => Date.parse(b.updated_at ?? "") - Date.parse(a.updated_at ?? ""));
  const match = query && !project.name.toLowerCase().includes(query)
    ? sessions.find(s => [s.state.title,s.state.goal].some(v => v?.toLowerCase().includes(query))) : undefined;
  const latest = match ?? sessions[0];
  const clipCount = videoSegmentCount(latest);
  const opening = selectPrimaryVideoSegments(latest)[0];
  const previewUrl = previewMedia(opening ? sessionSourceUrl(latest, opening.source_id) : selectSourceMedia(latest)[0]?.playback_url);
  // Only request signed video previews near the viewport, including after filtering.
  useEffect(() => {
    if (!previewUrl || !tile.current) return;
    const observer = new IntersectionObserver(entries => setInView(entries[0].isIntersecting), {rootMargin:"180px"});
    observer.observe(tile.current);
    return () => observer.disconnect();
  }, [previewUrl]);
  const gradient = ["from-[#1d2730] via-[#101d22] to-[#171416]", "from-[#1a2631] via-[#10151d] to-[#172018]", "from-[#241c2b] via-[#14151c] to-[#111e22]"][index % 3];
  return (
    <article ref={tile} className="project-card">
      <div className="project-row">
        <button type="button" onClick={() => onOpen(project, latest)} className={`project-poster bg-gradient-to-br ${gradient}`} aria-label={`打开项目 ${project.name}`}>
          {previewUrl && inView ? (
            <video src={previewUrl} muted playsInline preload="metadata" aria-hidden="true" onLoadedMetadata={event => {
              if (opening) event.currentTarget.currentTime = opening.source_start_us / 1_000_000;
            }} className="pointer-events-none absolute inset-0 h-full w-full object-cover" />
          ) : (
            <CamCatMark className="h-11 w-11 text-white/70" />
          )}
          <span className="pointer-events-none absolute inset-0 bg-gradient-to-t from-black/30 via-transparent to-white/[0.03]" />
        </button>
        <button data-testid="project-card-summary" type="button" onClick={() => onOpen(project, latest)} className="project-summary">
          <h2 title={project.name}>{project.name}</h2>
          {match && <div className="truncate text-xs text-sky-200">{[match.state.title, match.state.goal].find(v => v?.toLowerCase().includes(query))}</div>}
          <div className="project-subtitle">
            <time>{formatProjectDate(new Date(recentTime(project)).toISOString())} 更新</time>
            <span>{project.sessions.length} 个会话</span>
            {latest && <span>{clipCount} 个片段 · v{latest.state_version}</span>}
          </div>
        </button>
        <ProjectStatusBadge ready={Boolean(latest)} />
        <button type="button" onClick={() => setExpanded((value) => !value)} aria-expanded={expanded} aria-label={`展开 ${project.name} 会话`} className="grid h-10 w-9 place-items-center rounded-[10px] text-[#9aa3ac] hover:bg-white/[0.05] hover:text-white">{expanded ? <ChevronDown className="h-6 w-6" /> : <ChevronRight className="h-6 w-6" />}</button>
      </div>
      {expanded && <div className="border-t border-[#23272b] bg-[#0b0c0d] px-6 py-4"><div className="mb-3 flex items-center justify-between"><span className="text-[10px] font-semibold tracking-[0.18em] text-[#68727c]">剪辑会话</span><button type="button" onClick={() => onOpen(project)} className="inline-flex items-center gap-1.5 rounded-[9px] border border-[#30353a] px-3 py-2 text-[11px] text-white"><Plus className="h-3.5 w-3.5" />新建剪辑</button></div>{project.sessions.length ? <div className="space-y-2">{sessions.map((session) => <div key={session.editing_session_id} className="flex items-center gap-3 rounded-[11px] border border-[#22262a] bg-[#111315] px-4 py-3"><button type="button" onClick={() => onOpen(project, session)} className="min-w-0 flex-1 text-left"><div className="truncate text-[12px] font-medium text-white">{session.state.title ?? session.state.goal ?? `剪辑会话 ${session.editing_session_id.slice(0, 8)}`}</div><div className="mt-1 font-mono text-[10px] text-[#707983]">v{session.state_version} · {formatProjectDate(session.updated_at)}</div></button><button type="button" onClick={() => onDeleteSession(project.project_id, session.editing_session_id)} aria-label={`删除剪辑会话 ${session.editing_session_id}`} className="grid h-8 w-8 place-items-center rounded-[8px] text-[#7f8993] hover:bg-[#2a1010] hover:text-[#fca5a5]"><Trash2 className="h-4 w-4" /></button></div>)}</div> : <div className="py-5 text-center text-[12px] text-[#68727c]">该项目尚无剪辑会话</div>}</div>}
    </article>
  );
}

function ProjectStatusBadge({ ready }: { ready: boolean }) {
  return <span className={`w-fit items-center whitespace-nowrap rounded-[7px] border px-2.5 py-1 text-[10px] font-medium ${ready ? "border-[#246048] bg-[#0c241b] text-[#62dda9]" : "border-[#3c4650] bg-[#15191d] text-[#93a0ab]"} project-status inline-flex`}><span className={`mr-1.5 inline-block h-1.5 w-1.5 rounded-full ${ready ? "bg-[#34d399]" : "bg-[#77818b]"}`} />{ready ? "已有会话" : "待编辑"}</span>;
}

function ProjectRail({ onNavigate, disabled }: { onNavigate: (page: ProductPage) => void; disabled: boolean }) {
  const items = [
    { icon: BriefcaseBusiness, label: "项目列表", active: true },
    { icon: Activity, label: "媒体处理", page: "processing" as const },
    { icon: Scissors, label: "编辑计划", page: "editing" as const },
    { icon: Download, label: "导出渲染", page: "render" as const },
  ];
  return <aside data-testid="product-navigation" className="flex min-h-0 flex-col items-center justify-between border-r border-[#1b1d1f] bg-[#050606] py-4"><nav className="w-full space-y-2 px-2.5">{items.map(({ icon: Icon, label, active, page }) => <button type="button" key={label} onClick={() => page && onNavigate(page)} disabled={!active && disabled} aria-label={label} aria-current={active ? "page" : undefined} title={label} className={`flex h-16 w-full flex-col items-center justify-center gap-1 rounded-[10px] border text-[9px] ${active ? "border-[#2b3035] bg-[#17191c] text-white shadow-[0_10px_28px_rgba(0,0,0,0.3)]" : "border-transparent text-[#9099a2] hover:bg-[#121416] hover:text-white disabled:cursor-not-allowed disabled:opacity-35"}`}><Icon className="h-5 w-5" /><span>{label}</span></button>)}</nav><div className="grid h-12 w-12 place-items-center rounded-[12px] border border-[#2a2e32] bg-[#111315]"><CamCatMark className="h-7 w-7" /></div></aside>;
}

function CreateProjectDialog({
  mode,
  onClose,
  onCreate,
}: {
  mode: ProjectCreationMode;
  onClose: () => void;
  onCreate: (value: string) => Promise<void>;
}) {
  const [value, setValue] = useState("");
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string>();
  const generating = mode === "generate";
  useEffect(() => {
    function escape(event: KeyboardEvent) {
      if (!busy && event.key === "Escape" && !event.isComposing) onClose();
    }
    window.addEventListener("keydown", escape);
    return () => window.removeEventListener("keydown", escape);
  }, [busy, onClose]);
  const fieldClass = "mt-2 w-full rounded-[12px] border border-[#30353a] bg-[#060708] px-4 text-[14px] text-white outline-none placeholder:text-[#505860] focus:border-[#609cc0]";

  async function submit(event: React.FormEvent) {
    event.preventDefault();
    if (busy || !value.trim()) return;
    setBusy(true);
    setError(undefined);
    try {
      await onCreate(value.trim());
    } catch (caught) {
      setError(caught instanceof Error ? caught.message : "创建项目失败");
      setBusy(false);
    }
  }

  return (
    <div role="dialog" aria-modal="true" aria-labelledby="create-project-title" className="fixed inset-0 z-50 grid place-items-center bg-black/75 p-6 backdrop-blur-sm">
      <form onSubmit={(event) => void submit(event)} className="max-h-[90dvh] w-full max-w-[480px] overflow-y-auto rounded-[20px] border border-[#30353a] bg-[#0c0e0f] p-7 shadow-[0_30px_100px_rgba(0,0,0,0.7)]">
        <div className="flex items-center justify-between">
          <div>
            <h2 id="create-project-title" className="mt-2 text-2xl font-semibold text-white">{generating ? "生成视频" : "新建剪辑项目"}</h2>
          </div>
          <button type="button" onClick={onClose} disabled={busy} aria-label="关闭" className="grid h-10 w-10 place-items-center rounded-[10px] text-[#8b949e] hover:bg-white/[0.05] hover:text-white disabled:opacity-40">
            <X className="h-5 w-5" />
          </button>
        </div>
        <label className="mt-7 block text-[12px] text-[#9aa3ac]">
          {generating ? "视频描述" : "项目名称"}
          {generating ? (
            <textarea autoFocus value={value} onChange={(event) => setValue(event.target.value)}
              maxLength={4000 - videoGenerationPrefix.length} rows={4}
              placeholder="5 秒横屏，固定镜头，窗边的茶杯冒出热气。"
              className={`${fieldClass} resize-y py-3`} />
          ) : (
            <input autoFocus value={value} onChange={(event) => setValue(event.target.value)}
              maxLength={255} placeholder="例如：旅行短片 2026" className={`${fieldClass} h-12`} />
          )}
        </label>
        {error && <div role="alert" className="mt-3 text-[12px] text-[#fca5a5]">{error}</div>}
        <div className="mt-7 flex justify-end gap-3">
          <button type="button" onClick={onClose} disabled={busy} className="rounded-[11px] border border-[#30353a] px-5 py-2.5 text-[12px] text-[#cbd3da] disabled:opacity-40">取消</button>
          <button type="submit" disabled={busy || !value.trim()} className="inline-flex items-center gap-2 rounded-[11px] bg-white px-5 py-2.5 text-[12px] font-semibold text-black disabled:opacity-40">
            {busy && <Loader2 className="h-4 w-4 animate-spin" />}
            {generating ? "开始生成" : "创建并打开"}
          </button>
        </div>
      </form>
    </div>
  );
}

function CamCatMark({ className }: { className?: string }) {
  return <svg className={`${className ?? "h-8 w-8"} shrink-0 text-white`} viewBox="0 0 24 24" aria-label="剪辑工作台标志" role="img" fill="none" stroke="currentColor" strokeWidth="1.7"><rect x="3" y="3" width="18" height="18" rx="4"/><path d="M3 9h18M9 3 6 9m10-6-3 6m-3 3 6 3-6 3v-6Z"/></svg>;
}

function formatProjectDate(value?: string) {
  if (!value) return "尚未更新";
  const date = new Date(value);
  return Number.isNaN(date.valueOf()) ? value : date.toLocaleString("zh-CN", { month: "2-digit", day: "2-digit", hour: "2-digit", minute: "2-digit" });
}
