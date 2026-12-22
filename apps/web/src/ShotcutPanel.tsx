import React, { useRef, useState } from "react";
import { createPortal } from "react-dom";
import { Film, Plus, X } from "lucide-react";
import type { ShotcutAction, ShotcutPlan } from "./camcatApi";
import { frameEffects, readScope, scopeFields, seconds, shot, type EffectMenu, type Field, type Scope } from "./frameEffects";

const duration: Field = ["duration_s", "持续秒数", 0.4, 0.001];
const effects: EffectMenu = {
  trim_clip: ["只保留镜头内的一段", [shot, ...seconds], "从指定镜头的开头计时，保留所选范围。"],
  remove_segment: ["删除时间线区间", seconds, "从整片开头计时，删除范围内的内容，后面自动接上。"],
  split_clip: ["分割镜头", [shot, ["at_s", "分割点（秒）", 1, 0.001]], "从镜头开头计时，分割后镜头编号会更新。"],
  move_clip: ["重排镜头", [shot, ["position", "移到第几位", 1, 1, 256, 1]]],
  remove_clip: ["删除整个镜头", [shot]],
  brightness: ["调整亮度", [shot, ["level", "亮度倍数", 1.1, 0, 2]], "1 为原亮度，1.1 表示提高 10%。"],
  crop: ["裁切画面", [shot, ["left", "左侧像素", 0, 0, 7680, 1], ["right", "右侧像素", 0, 0, 7680, 1],
    ["top", "顶部像素", 0, 0, 7680, 1], ["bottom", "底部像素", 0, 0, 7680, 1]]],
  volume: ["调整原声音量", [shot, ["level", "增益（dB）", -6, -60, 12]]],
  fadeInBrightness: ["画面淡入", [shot, duration]],
  fadeOutBrightness: ["画面淡出", [shot, duration]],
  fadeInAudio: ["声音淡入", [shot, duration]],
  fadeOutAudio: ["声音淡出", [shot, duration]],
  set_transition: ["相邻镜头叠化", [shot, duration], "在指定镜头和下一个镜头之间叠化，成片会缩短相应时长。"],
  title: ["叠加标题", [["text", "文字内容", ""], ...seconds], "按完成剪切和转场后的整片时间计时。"],
  ...frameEffects,
};

function describe(action: ShotcutAction) {
  const [label, fields] = effects[action.tool];
  const scope = action.tool in frameEffects ? scopeFields(readScope(action)) : [];
  return label + " · " + [...fields, ...scope].filter(([key]) => action[key] != null)
    .map(([key, name]) => name + " " + action[key]).join("，");
}

export function ShotcutPanel({ disabled, submit, previous }: {
  disabled: boolean;
  submit: (plan: ShotcutPlan) => Promise<void>;
  previous?: ShotcutPlan;
}) {
  const dialog = useRef<HTMLDialogElement>(null);
  const [tool, setTool] = useState("trim_clip");
  const [actions, setActions] = useState<ShotcutAction[]>([]);
  const [editing, setEditing] = useState<number>();
  const [error, setError] = useState("");
  const [scope, setScope] = useState<Scope>("all");
  const [, params, hint] = effects[tool];
  const scoped = tool in frameEffects;
  const fields = scoped ? [...params, ...scopeFields(scope)] : params;

  function add(event: React.FormEvent<HTMLFormElement>) {
    event.preventDefault();
    const data = new FormData(event.currentTarget);
    const action: ShotcutAction = { tool };
    for (const [key, , initial] of fields) {
      const raw = String(data.get(key) ?? "");
      if ((initial === null || key === "target") && !raw.trim()) continue;
      if (!raw.trim()) return setError("请填入文字或参数。");
      action[key] = typeof initial === "string" ? raw : Number(raw);
    }
    if (tool.startsWith("track_")) {
      const coords = ["x", "y", "w", "h"].filter(key => key in action).length;
      if (action.target ? coords > 0 : coords !== 4 || action.pick !== "best")
        return setError("请只填英文目标描述，或者只填完整起始框并使用默认选择。");
    }
    if (Number(action.last_frame) < Number(action.first_frame)) return setError("末帧不得早于首帧。");
    if (action.source_shot === action.shot && "source_shot" in action) return setError("请选用另一个镜头作为图层。");
    if ("w" in action && (Math.max(+action.x, +(action.to_x ?? 0)) + +action.w > 1 ||
        Math.max(+action.y, +(action.to_y ?? 0)) + +action.h > 1)) return setError("起止区域须在画面内。");
    if ("end_s" in action && Number(action.end_s) <= Number(action.start_s)) {
      return setError("结束秒数要大于开始秒数。");
    }
    const next = editing == null ? [...actions, action] : actions.map((a, i) => i === editing ? action : a);
    let anchored = false;
    let titled = false;
    for (const step of next) {
      if (anchored && ["split_clip", "trim_clip", "remove_clip", "remove_segment", "move_clip"].includes(step.tool))
        return setError("请先剪切或重排，再添加转场和标题。");
      if (titled && step.tool === "set_transition") return setError("请先添加转场，再按成片时间添加标题。");
      if (step.tool === "title") titled = true;
      if (titled || step.tool === "set_transition" || step.tool in frameEffects) anchored = true;
    }
    setError("");
    setEditing(undefined);
    setActions(next);
  }

  return <>
    <button type="button" disabled={disabled} onClick={() => dialog.current?.showModal()}
      className="inline-flex items-center gap-1 rounded-lg border border-[#2a3943] bg-[#13191e] px-2 py-1 text-xs text-sky-200 disabled:opacity-40">
      <Film className="h-3.5 w-3.5" /> Shotcut 直接处理
    </button>
    {createPortal(
      <dialog ref={dialog} aria-label="Shotcut 时间线" className="m-auto max-h-[90vh] w-[470px] max-w-[94vw] overflow-auto rounded-2xl border border-zinc-700 bg-[#121416] p-5 text-sm text-zinc-100 shadow-xl backdrop:bg-black/70">
        <div className="mb-2 flex items-center justify-between">
          <h2 className="font-semibold">Shotcut 时间线</h2>
          <button type="button" aria-label="关闭" onClick={() => dialog.current?.close()}><X size={17} /></button>
        </div>
        <p className="mb-4 text-xs leading-5 text-zinc-400">镜头从 1 开始编号。先剪切和重排，再处理画面、添加转场和标题。逐帧效果会合成到工程素材中。网页草稿保留原剪辑。</p>
        <div className="mb-3 flex gap-3 text-xs text-sky-200">
          {previous?.actions.length && !actions.length ? (
            <button type="button" onClick={() => { setError(""); setActions(previous.actions); }}>载入上次操作</button>
          ) : null}
          {actions.length > 0 && <button type="button" onClick={() => {
            setError(""); setActions([]); setEditing(undefined);
          }}>清空操作</button>}
        </div>
        <form onSubmit={add}>
          <label className="text-xs text-zinc-300">处理方式
            <select value={tool} onChange={e => { setTool(e.target.value); setScope("all"); setError(""); }}
              className="mt-1 block w-full rounded-lg border border-zinc-700 bg-black/40 p-2 text-sm text-white">
              {Object.entries(effects).map(([key, [label]]) => <option key={key} value={key} className="bg-zinc-900">{label}</option>)}
            </select>
          </label>
          {hint && <p className="mt-2 text-xs text-sky-200">{hint}</p>}
          {scoped && <label className="mt-3 block text-xs text-zinc-300">应用范围
            <select value={scope} onChange={e => setScope(e.target.value as Scope)}
              className="mt-1 block w-full rounded-lg border border-zinc-700 bg-zinc-900 p-2 text-sm text-white">
              <option value="all">整个镜头</option>
              <option value="single">单帧</option>
              <option value="frames">指定帧段（从第 1 帧计）</option>
              <option value="seconds">镜头内秒数（不含结束）</option>
            </select>
          </label>}
          <div className="my-3 grid grid-cols-2 gap-3" key={tool + String(editing)}>
            {fields.map(([key, label, initial, min, max, step]) => (
              <label key={key} className={key === "text" ? "col-span-2 text-xs" : "text-xs text-zinc-300"}>{label}
                {key === "pick" ? (
                  <select name={key} defaultValue={editing == null ? "best" : actions[editing]?.[key] ?? "best"}
                    className="mt-1 block w-full rounded-lg border border-zinc-700 bg-black/40 p-2 text-sm text-white">
                    <option value="best">最匹配</option><option value="left">最靠左</option>
                    <option value="right">最靠右</option><option value="largest">面积最大</option>
                  </select>
                ) : <input type={typeof initial === "string" ? "text" : "number"} name={key}
                  min={min} max={max ?? 86400} maxLength={key === "target" ? 120 : 256} step={step ?? 0.001}
                  defaultValue={(editing == null ? initial : actions[editing]?.[key] ?? initial) ?? ""}
                  required={initial !== null && key !== "target"}
                  className="mt-1 block w-full rounded-lg border border-zinc-700 bg-black/40 p-2 text-sm text-white" />}
              </label>
            ))}
          </div>
          {error && <p role="alert" className="mb-2 text-xs text-red-300">{error}</p>}
          <button type="submit" disabled={actions.length >= 32 && editing == null} className="inline-flex items-center gap-1 rounded-lg border border-zinc-600 px-3 py-2 text-xs hover:bg-zinc-800 disabled:opacity-40">
            <Plus size={14} /> {editing == null ? "添加操作" : "保存修改"}
          </button>
          {editing != null && <button type="button" className="ml-3 text-xs" onClick={() => {
            setError(""); setEditing(undefined);
          }}>取消修改</button>}
        </form>
        <ol className="my-4 max-h-44 space-y-2 overflow-auto text-xs">
          {actions.map((item, index) => <li key={index} className="flex items-center gap-2 rounded-lg bg-black/40 px-3 py-2">
            <button type="button" className="min-w-0 flex-1 break-words text-left leading-5 hover:text-sky-200"
              onClick={() => { setTool(item.tool); setScope(readScope(item)); setEditing(index); setError(""); }}>
              {index + 1}. {describe(item)}
            </button>
            <button type="button" aria-label={"移除操作 " + (index + 1)}
              onClick={() => { setEditing(undefined); setActions(actions.filter((_, n) => n !== index)); }}><X size={14} /></button>
          </li>)}
        </ol>
        <p className="mb-2 text-xs text-zinc-400">{actions.length ? "仅执行上面列出的 " + actions.length + " 项操作。" : "还未添加操作，将导出当前剪辑。"}含 MP4 和带素材的工程包。</p>
        <button type="button" disabled={disabled || editing != null} className="w-full rounded-lg bg-sky-200 px-3 py-2 font-medium text-black hover:bg-sky-100 disabled:opacity-40"
          onClick={() => { dialog.current?.close(); void submit({ actions }); }}>
          {actions.length ? "按参数导出" : "导出当前工程"}
        </button>
      </dialog>, document.body)}
  </>;
}
