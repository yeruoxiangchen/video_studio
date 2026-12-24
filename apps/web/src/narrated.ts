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
  if (progress < 0.49) return "根据旁白编排镜头";
  if (progress < 0.52) return "生成剪辑方案";
  if (progress < 0.60) return "制作方案预览";
  if (progress < 0.66) return "比较节奏、构图和叙事";
  if (progress < 0.68) return "合成选定版本";
  if (progress < 0.771) return "逐段审片";
  if (progress < 0.79) return "核对旁白并补搜原片";
  if (progress < 0.88) return "对照两个剪法";
  if (progress < 0.96) return "渲染返修版";
  return "打包成片和时间线";
}

const editNames: Record<string, string> = {original: "原始分镜", flow: "连贯剪辑", accent: "重音剪辑"};
const aspects: Record<string, string> = {rhythm: "节奏", composition: "构图", narrative: "叙事"};

export function decisionText(output: Record<string, unknown>): string {
  const count = Number(output.edit_count);
  const cues = Number(output.story_anchors), pairs = Number(output.rewatched_pairs);
  const arc = cues > 0 ? `标出 ${cues} 个叙事节点${pairs > 0 ? `，针对叙事分歧复看了 ${pairs} 组画面` : ""}。` : "";
  const cuts = Number(output.cut_checks), searches = Number(output.source_searches);
  const groups = Number(output.passage_attempts);
  const scenes = Number(output.review_scenes), flags = Number(output.review_flags);
  const review = scenes > 0 ? `分段审片覆盖 ${scenes} 段，回看 ${Number(output.review_replays)} 处` +
    (flags > 0 ? `，${flags} 处待确认。详见工程包内的 critic.json。` : "。") : "";
  if (output.long_form) {
    const titles: Record<string, string> = {meaning: "语义匹配", continuity: "连贯剪辑", contrast: "备选视角"};
    const chosen = titles[String(output.selected_edit)] || "当前版本";
    return `评估了 ${count} 套分镜，选用「${chosen}」。${review}` +
      `局部试剪 ${Number(output.revision_attempts)} 处，复审后采纳 ${Number(output.revision_accepted)} 处。`;
  }
  const checks = review + (cuts > 0 ? `交换位置复看了 ${cuts} 处切点。` : "") +
    (searches > 0 ? `原片补搜 ${searches} 轮，核实 ${Number(output.confirmed_clips)} 段。` : "") +
    (groups > 0 ? `连续返修 ${groups} 组，采纳 ${Number(output.passage_repairs)} 组。` : "");
  if (count === 1 && Number(output.requested_versions) > 1) {
    return `方案去重后保留 1 版。${arc}${checks}工程包内含预览和时间线。`;
  }
  if (!(count > 1)) return review;
  const wins = Array.isArray(output.preferred_in)
    ? output.preferred_in.map(k => aspects[String(k)]).filter(Boolean).join("、") : "";
  const edit = editNames[String(output.selected_edit)] || "当前版本";
  const basis = wins ? "双向比较中获选的项目有" + wins : "结合素材重复、静止和黑帧情况择优";
  return `比较了 ${count} 版，选用「${edit}」。${basis}。${arc}${checks}工程包内含各版预览和时间线。`;
}
