import type { ShotcutAction } from "./camcatApi";

export type Field = [key: string, label: string, initial: number | string | null, min?: number, max?: number, step?: number];
export type EffectMenu = Record<string, [string, Field[], string?]>;
export const shot: Field = ["shot", "镜头编号", 1, 1, 256, 1];
export const seconds: Field[] = [["start_s", "开始秒数", 0, 0], ["end_s", "结束秒数", 2, 0.001]];
export type Scope = "all" | "single" | "frames" | "seconds";

export function scopeFields(scope: Scope): Field[] {
  const first: Field = ["first_frame", scope === "single" ? "指定帧号" : "首帧（含）", 1, 1, 20736000, 1];
  if (scope === "single") return [first];
  if (scope === "frames") return [first, ["last_frame", "末帧（含）", 24, 1, 20736000, 1]];
  return scope === "seconds" ? seconds : [];
}

export function readScope(action: ShotcutAction): Scope {
  if (action.first_frame != null) return action.last_frame == null ? "single" : "frames";
  return action.start_s == null ? "all" : "seconds";
}

const area: Field[] = [
  ["x", "左边距比例", 0.25, 0, 1], ["y", "上边距比例", 0.25, 0, 1],
  ["w", "宽度比例", 0.5, 0.001, 1], ["h", "高度比例", 0.5, 0.001, 1],
  ["to_x", "结束左边距（选填）", null, 0, 1], ["to_y", "结束上边距（选填）", null, 0, 1],
];
const detail: Field = ["target_detail", "细节保留上限（选填）", null, 0.05, 0.95, 0.01];
const region: Field[] = [shot, ["strength", "强度（像素）", 16, 2, 96, 1], ...area, detail];
const tracking: Field[] = [
  shot, ["target", "目标英文描述", ""], ["pick", "多个候选时选择", "best"],
  ["x", "起始框左边距", null, 0, 1], ["y", "起始框上边距", null, 0, 1],
  ["w", "起始框宽度", null, 0.001, 1], ["h", "起始框高度", null, 0.001, 1],
  ["pad", "边缘扩张（像素）", 0, 0, 48, 1],
];
const trackFX: Field[] = [...tracking, ["strength", "强度（留空自动调）", null, 2, 96, 1], detail];
const trackHint = "输入英文目标，如 person in a red shirt，或仅填范围第一帧的起始框比例。需要本地跟踪服务。遮挡、出画和切镜后请逐帧核对。";
const feedbackHint = "填写细节保留上限可按成片自动调整强度，0.45 表示保留至多 45% 的纹理。";
const layer: Field = ["source_shot", "图层镜头编号", 2, 1, 256, 1];
const opacity: Field = ["opacity", "不透明度", 1, 0.001, 1];
const regionHelp = "位置和宽高用画面比例表示。填写结束位置可让区域匀速移动。";
const layerHelp = "图层镜头仅作画面素材，保留主镜头声音。图层不足时定格末帧。";
const subject = "需要 PP-HumanSeg 人像模型。请先应用人像处理，导出前检查发丝与轮廓。";

export const frameEffects: EffectMenu = {
  grade: ["分段调色", [shot, ["gain", "亮度倍数", 1, 0, 3], ["contrast", "对比度", 1, 0, 3],
    ["saturation", "饱和度", 1, 0, 3], ["gamma", "伽马", 1, 0.1, 4],
    ["target_luma", "目标平均亮度（选填）", null, 0.05, 0.95, 0.01]],
    "填写目标平均亮度比例，系统会复检成片并调节亮度倍数。"],
  track_matte: ["精细分割遮罩", tracking, trackHint + "目标为白色，背景为黑色。"],
  track_mosaic: ["跟踪目标打码", trackFX, trackHint + feedbackHint],
  track_blur: ["跟踪目标模糊", trackFX, trackHint + feedbackHint],
  track_pop: ["跟踪主体保留原色", tracking, trackHint + "目标之外的画面变为黑白。"],
  track_focus: ["跟踪主体虚化背景", trackFX, trackHint + feedbackHint],
  mono: ["黑白", [shot]],
  invert: ["反色", [shot]],
  sepia: ["褐色", [shot]],
  vintage: ["复古色调", [shot]],
  sharpen: ["锐化", [shot]],
  denoise: ["降噪", [shot]],
  vignette: ["暗角", [shot]],
  blur: ["区域模糊", region, regionHelp + feedbackHint],
  mosaic: ["区域马赛克", region, regionHelp + feedbackHint],
  mirror: ["左右镜像", [shot]],
  flip: ["上下翻转", [shot]],
  zoom: ["动态推拉", [shot, ["start_zoom", "起始倍率", 1, 1, 8], ["end_zoom", "结束倍率", 1.5, 1, 8],
    ["x", "横向中心", 0.5, 0, 1], ["y", "纵向中心", 0.5, 0, 1]]],
  rotate: ["旋转", [shot, ["degrees", "顺时针角度", 0, -720, 720],
    ["end_degrees", "结束角度（选填）", null, -720, 720]]],
  pip: ["画中画", [shot, layer, opacity, ...area], layerHelp + regionHelp],
  chroma_key: ["绿幕抠像", [shot, layer, ["key", "背景色（十六进制）", "#00ff00"],
    ["similarity", "颜色容差", 0.16, 0.01, 0.8], opacity, ...area.map(
      ([key, label, initial, ...bounds]): Field =>
        [key, label, initial == null ? null : Number(key === "w" || key === "h"), ...bounds],
    )], layerHelp],
  background_gray: ["仅背景黑白", [shot], subject],
  background_blur: ["人像背景虚化", [shot], subject],
  background_replace: ["替换人像背景", [shot, layer], subject + layerHelp],
  freeze: ["画面定格", [shot], "在指定范围保持首帧，保留声音。"],
  reverse: ["音画倒放", [shot]],
  speed: ["音画变速", [shot, ["rate", "播放倍速", 2, 0.25, 4]], "逐帧处理完成后变速，导出时长随之改变。"],
  audio_gain: ["局部音量", [shot, ["db", "增益（dB）", -12, -96, 12]]],
};
