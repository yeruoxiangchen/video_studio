import React, { useEffect, useRef, useState } from "react";
import { Download, Loader2, X } from "lucide-react";
import { type createCamCatApiClient, type JobResponse, userFacingErrorMessage } from "./camcatApi";
import { decisionText, reelRequest, stageName } from "./narrated";

type Props = {
  api: ReturnType<typeof createCamCatApiClient>;
  storageKey: string;
  onClose: () => void;
};

const audio = ".wav,.mp3,.m4a,.flac";
const input = "mt-1 block w-full rounded-xl border border-[#31373e] bg-[#121619] p-3 text-[13px] text-white file:mr-3 file:rounded-lg file:border-0 file:bg-[#292e33] file:px-3 file:py-1 file:text-[#f0f4fb]";
const action = "inline-flex items-center justify-center gap-2 rounded-xl border border-[#333b41] px-4 py-2 text-sm text-white hover:bg-[#22282e]";

export function NarratedDialog({ api, storageKey, onClose }: Props) {
  const dialog = useRef<HTMLDialogElement>(null);
  const [jobId, setJobId] = useState(() => sessionStorage.getItem(storageKey) || "");
  const [job, setJob] = useState<JobResponse>();
  const [problem, setProblem] = useState("");
  const [posting, setPosting] = useState(false);
  const [retry, setRetry] = useState(0);
  const output = job?.result;
  const finished = job && !["queued", "running"].includes(job.status);
  useEffect(() => {
    const node = dialog.current!;
    node.showModal();
    return () => node.close();
  }, []);
  useEffect(() => {
    if (!jobId) return;
    let active = true;
    let timer = 0;
    async function poll() {
      try {
        const next = await api.getJob(jobId);
        if (!active) return;
        setJob(next);
        if (["queued", "running"].includes(next.status)) {
          timer = window.setTimeout(poll, 2000);
        } else if (!next.result?.output_url) {
          setProblem(userFacingErrorMessage(next.error || (next.status === "cancelled" ? "已取消创作" : "任务未交付或文件已过期，请重新创建。")));
        }
      } catch (e) {
        if (active) setProblem(e instanceof Error ? e.message : "读取任务失败");
      }
    }
    void poll();
    return () => { active = false; window.clearTimeout(timer); };
  }, [api, jobId, retry]);

  function reset() {
    sessionStorage.removeItem(storageKey);
    setProblem(""); setJob(undefined); setJobId("");
  }

  async function submit(e: React.FormEvent<HTMLFormElement>) {
    e.preventDefault();
    if (posting) return;
    setProblem(""); setPosting(true);
    try {
      const next = await api.createNarratedReel(reelRequest(new FormData(e.currentTarget)));
      sessionStorage.setItem(storageKey, next.job_id);
      setJob(next); setJobId(next.job_id);
    } catch (err) {
      setProblem(err instanceof Error ? err.message : "创建失败，请核对文件格式。");
    } finally { setPosting(false); }
  }
  return (
    <dialog ref={dialog} onCancel={onClose} aria-labelledby="narrated-title"
      className="m-auto max-h-[91dvh] w-[min(94vw,570px)] overflow-y-auto rounded-[20px] border border-[#2c3035] bg-[#0d1013] p-6 text-[13px] text-[#aeb9c4] backdrop:bg-black/70">
      <header className="mb-4 flex items-center justify-between">
        <h2 id="narrated-title" className="text-xl font-semibold text-white">旁白成片</h2>
        <button className={action} onClick={onClose} aria-label="关闭旁白成片"><X size={16}/></button>
      </header>
      {!jobId && <form className="grid gap-3" onSubmit={submit}>
        <p>上传一段 3 分钟以内的旁白和 1 至 32 份画面。系统会跟随旁白选择镜头、配字、混音并检查成片。</p>
        <label>创作要求<textarea className={input} required name="brief" rows={3} maxLength={12000}
          placeholder="例如，开头展示产品，价格单独出现，结尾保留品牌名。"/></label>
        <label>旁白录音<input name="voice" type="file" required accept={audio} className={input}/></label>
        <label>图片和视频<input name="pictures" type="file" required multiple accept=".jpg,.jpeg,.png,.webp,.mov,.mp4,.webm" className={input}/></label>
        <div className="grid grid-cols-2 gap-3">
          <label>背景音乐（可选）<input name="music" type="file" accept={audio} className={input}/></label>
          <label>音效（可选）<input name="sounds" type="file" multiple accept={audio} className={input}/></label>
          <label>画幅<select className={input} name="vertical"><option value="true">竖屏 9∶16</option><option value="false">横屏 16∶9</option></select></label>
          <label>时长（秒）<input type="number" className={input} name="duration" min="1" max="180" step="0.1" placeholder="跟随旁白"/></label>
        </div>
        <label>剪辑方案<select className={input} name="versions" defaultValue="3">
          <option value="3">最多 3 版 · 比较分镜、连贯性和声音重音</option>
          <option value="2">最多 2 版 · 比较不同剪法</option>
          <option value="1">1 版 · 直接审片</option>
        </select></label>
        <p>素材与交付文件临时保存 4 小时。请保留原始素材，下载工程以便重剪。</p>
        <button type="submit" disabled={posting} className="rounded-xl bg-white p-3 font-semibold text-black disabled:opacity-50">{posting ? "上传中…" : "开始编排"}</button>
      </form>}
      {jobId && !finished && !problem && <div role="status" className="grid gap-4">
        <div className="flex items-center gap-2"><Loader2 className="animate-spin" size={16}/>{stageName(job?.progress ?? 0)} · {Math.round((job?.progress ?? 0)*100)}%</div>
        <progress className="w-full" value={job?.progress ?? 0} max={1}/>
        <p>关闭窗口后任务继续。可在此标签页重新打开查看进度。</p>
        <button className={action} onClick={() => void api.cancelJob(jobId).catch(() => setProblem("取消请求失败，请重查任务。"))}>取消任务</button>
      </div>}
      {problem && <p role="alert" className="mt-3 text-red-300">{problem}</p>}
      {output?.output_url && <div className="grid gap-4">
        <video controls playsInline className="mx-auto max-h-[53dvh] w-full rounded-xl bg-black" src={output.output_url}/>
        <div>{String(output.shot_count)} 段旁白 · {Number(output.duration_seconds).toFixed(1)} 秒 · {output.revised ? "已局部返修" : "已审片"}</div>
        {decisionText(output) && <p>{decisionText(output)}</p>}
        <div className="flex flex-wrap gap-2">
          <a className={action} href={output.download_url}><Download size={15}/>下载成片</a>
          {typeof output.project_url === "string" && <a className={action} href={output.project_url}>下载工程</a>}
        </div>
      </div>}
      {jobId && (problem || finished) && <footer className="mt-4 flex gap-3">
        <button type="button" className={action} onClick={reset}>新建短片</button>
        <button type="button" className={action} onClick={() => {setProblem(""); setRetry(retry+1);}}>刷新结果</button>
      </footer>}
    </dialog>
  );
}
