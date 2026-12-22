export function reelRequest(form: FormData) {
  for (const field of ["music", "duration", "sounds"]) {
    const value = form.get(field);
    if (value === "" || (value instanceof File && !value.name)) form.delete(field);
  }
  return form;
}

export function stageName(progress: number): string {
  if (progress < 0.05) return "任务排队中";
  if (progress < 0.1) return "转录旁白";
  if (progress < 0.38) return "观察画面素材";
  if (progress < 0.58) return "根据旁白编排镜头";
  if (progress < 0.68) return "合成初版";
  if (progress < 0.79) return "逐段审片";
  if (progress < 0.88) return "对照两个剪法";
  if (progress < 0.96) return "渲染返修版";
  return "打包成片和时间线";
}
