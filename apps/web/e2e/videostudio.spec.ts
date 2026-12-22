import { expect, test, type Page, type APIRequestContext } from "@playwright/test";
import { execFileSync } from "node:child_process";
import { writeFileSync } from "node:fs";
import { basename } from "node:path";

const api = process.env.CAMCAT_E2E_API_BASE ?? "http://127.0.0.1:18960";
const media = process.env.VIDEOSTUDIO_E2E_MEDIA;
const generate = process.env.VIDEOSTUDIO_E2E_GENERATE === "1";
const direct = process.env.VIDEOSTUDIO_DIRECTOR_BRIEF;

async function openProject(page: Page) {
  const name = "videostudio " + Date.now();
  await page.goto("/");
  await page.getByRole("button", { name: "新建项目", exact: true }).first().click();
  await page.getByLabel("项目名称").fill(name);
  await page.getByRole("button", { name: "创建并打开" }).click();
  return name;
}

async function edit(page: Page, request: APIRequestContext, text: string, versionDelta = 1) {
  const stream = page.waitForResponse(r => r.url().endsWith("/agent/stream")
    && r.request().method() === "POST", {timeout: 100_000});
  const input = page.getByLabel("剪辑需求", { exact: true });
  await input.fill(text);
  await input.press("Enter");
  const res = await stream;
  const events = await res.text();
  const done = /event: completed\r?\ndata: (.+)/.exec(events);
  expect(done, events.slice(-650)).toBeTruthy();
  const data = JSON.parse(done![1]);
  expect(data.session.state_version).toBe(res.request().postDataJSON().base_version + versionDelta);
  const run = await (await request.get(api + "/api/v1/graph-runs/" + data.graph_run_id)).json();
  expect(run.status).toBe("succeeded");
  const tools = run.node_trace.flatMap((node: {mcp_calls?: {tool: string}[]}) =>
    node.mcp_calls?.map(c => c.tool) ?? []);
  return { ...data, tools, review: run.node_trace.find((node: {node_name: string}) =>
    node.node_name === "review_cut")?.cut_review };
}

async function checkRender(page: Page, request: APIRequestContext, jobId: string, path: string, timeout = 150_000) {
  expect(jobId).toBeTruthy();
  const read = async () => (await request.get(api + "/api/v1/jobs/" + jobId)).json();
  await expect.poll(async () => {
    const job = await read();
    if (["failed", "cancelled", "dead_letter"].includes(job.status)) {
      throw Error(JSON.stringify(job.error));
    }
    return job.status;
  }, {timeout}).toBe("succeeded");
  const { result } = await read();
  expect(result.full_decode_succeeds).toBe(true);
  expect(result.actual_frames).toBe(result.expected_frames);
  const download = page.waitForEvent("download");
  await page.locator("a[download][href]").first().click();
  await (await download).saveAs(path);
  return Number(execFileSync("ffprobe", ["-v", "error", "-show_entries", "format=duration",
    "-of", "csv=p=0", path], { encoding: "utf8" }).trim());
}

async function enterUploadedProject(page: Page, request: APIRequestContext) {
  await openProject(page);
  const uploaded = page.waitForResponse(r => r.request().method() === "POST" &&
    r.url().endsWith("/api/v1/source-media"));
  await page.locator('input[type="file"][accept="video/*"]').setInputFiles(media!);
  const response = await uploaded;
  expect(response.ok()).toBe(true);
  const {job_id} = await response.json();
  await expect.poll(async () => {
    const job = await (await request.get(api + "/api/v1/jobs/" + job_id)).json();
    if (["failed", "cancelled", "dead_letter"].includes(job.status)) {
      throw Error(JSON.stringify(job.error));
    }
    return job.status;
  }, {timeout: 320_000, intervals: [1000, 2000, 4000]}).toBe("succeeded");
  await expect(page.getByText(/未写入素材库或向量库/)).toBeVisible();
  await page.getByRole("button", { name: "进入编辑计划", exact: true }).click();
}

test("Code Agent reviews a program and publishes a Remotion project", async ({page, request}, info) => {
  test.skip(!media || process.env.VIDEOSTUDIO_CODE_TEST !== "1");
  await enterUploadedProject(page, request);
  const mode = page.getByRole("button", { name: "编程剪辑", exact: true });
  await expect(mode).toBeVisible({timeout: 10_000});
  await mode.click();
  await expect(mode).toHaveAttribute("aria-pressed", "true");
  const data = await edit(page, request, "用 Remotion 导出工程。遍历所有镜头，对每个镜头提亮 10%，保留原片完整时长。");
  const revision = data.session.state.metadata.code_revision;
  expect(revision.backend).toBe("remotion");
  expect(revision.source).toContain("brightness");
  expect(revision.feedback.at(-1).length).toBeGreaterThan(1);
  expect(revision.effects.actions).toContainEqual({tool: "brightness", shot: 1, level: 1.1});
  const detail = page.getByText("剪辑程序与审片记录");
  await detail.click();
  await expect(page.getByLabel("剪辑程序源码")).toContainText(revision.source);
  const duration = await checkRender(page, request, data.render_job_id, info.outputPath("program.mp4"));
  expect(duration).toBeGreaterThan(4);
  const downloaded = page.waitForEvent("download");
  await page.getByRole("link", {name: "下载 Remotion 与 Shotcut 工程"}).click();
  const path = info.outputPath("project.zip");
  await (await downloaded).saveAs(path);
  const files = execFileSync("unzip", ["-Z1", path], {encoding:"utf8"});
  expect(files).toContain("remotion/src/VideoStudioComposition.tsx");
  expect(files).toContain("program.txt");
  expect(files).toContain("edit.mlt");
});

test("Code Agent directly edits Shotcut and writes a moving pixel effect", async ({page, request}, info) => {
  test.skip(!media || process.env.VIDEOSTUDIO_CODE_TEST !== "1");
  await enterUploadedProject(page, request);
  await page.getByRole("button", { name: "编程剪辑", exact: true }).click();
  const data = await edit(page, request,
    "直接调用 Shotcut MCP，给第一个镜头整体提亮 10%。再自定义逐帧特效，在这个镜头顶部画一条纯红色进度条，高度是画面的 10%，宽度从左端起每秒增加画宽的 20%，其余画面保持原样。");
  const revision = data.session.state.metadata.code_revision;
  expect(revision.shotcut_calls).toEqual(expect.arrayContaining(["get_timeline","apply_filter"]));
  expect(data.tools).toEqual(expect.arrayContaining(["get_timeline","apply_filter"]));
  expect(revision.source).toContain("def effect");
  expect(revision.effects.actions.map((a: {tool:string}) => a.tool)).toContain("python_fx");
  await page.getByText("剪辑程序与审片记录").click();
  await expect(page.getByLabel("Shotcut MCP 调用记录")).toContainText("apply_filter");
  const output = info.outputPath("progress.mp4");
  await checkRender(page, request, data.render_job_id, output);
  for (const t of [1,3]) {
    const rgb = execFileSync("ffmpeg", ["-v","error","-ss",String(t),"-i",output,
      "-vf","scale=100:100","-frames:v","1","-pix_fmt","rgb24","-f","rawvideo","-"]);
    let red = 0;
    for (let x=0; x<100; x++) {
      const offset = (500+x)*3;
      if (rgb[offset]>190 && rgb[offset+1]<80 && rgb[offset+2]<80) red++;
    }
    expect(Math.abs(red-20*t)).toBeLessThan(5);
  }
});

test("Shotcut edits the upload through the external MCP and returns an editable project", async ({page, request}, info) => {
  test.skip(!media || process.env.VIDEOSTUDIO_SHOTCUT_TEST !== "1");
  await enterUploadedProject(page, request);
  const brief = "用 Shotcut 裁剪第一个镜头，只保留第 0.5 秒到第 3.5 秒，给这个镜头提亮 10%。";
  const data = await edit(page, request, brief);
  const duration = await checkRender(page, request, data.render_job_id, info.outputPath("edited.mp4"));
  expect(Math.abs(duration - 3)).toBeLessThan(0.1);
  const {result} = await (await request.get(api + "/api/v1/jobs/" + data.render_job_id)).json();
  expect(result.shotcut_tools).toEqual(expect.arrayContaining(["trim_clip", "apply_filter", "render"]));
  expect(result.shotcut_plan.actions).toContainEqual({tool: "brightness", shot: 1, level: 1.1});
  const downloaded = page.waitForEvent("download");
  await page.getByRole("link", {name: "下载 Shotcut 工程"}).click();
  const path = info.outputPath("shotcut.zip");
  await (await downloaded).saveAs(path);
  expect(execFileSync("unzip", ["-Z1", path], {encoding:"utf8"})).toContain("edit.mlt");
  await page.getByRole("button", {name:"Shotcut 直接处理"}).click();
  await page.getByRole("button", {name:"载入上次操作"}).click();
  await expect(page.getByText(/只保留镜头内的一段 ·/)).toBeVisible();
  await page.getByRole("button", {name:"清空操作"}).click();
  await page.getByLabel("处理方式").selectOption("remove_segment");
  await page.getByLabel("开始秒数").fill("0.5");
  await page.getByLabel("结束秒数").fill("3.5");
  await page.getByRole("button", { name:"添加操作" }).click();
  await page.getByLabel("处理方式").selectOption("title");
  await page.getByLabel("文字内容").fill("春天");
  await page.getByLabel("开始秒数").fill("0");
  await page.getByLabel("结束秒数").fill("1.5");
  await page.getByRole("button", { name:"添加操作" }).click();
  const stream = page.waitForResponse(r => r.url().endsWith("/agent/stream") && r.request().method() === "POST");
  await page.getByRole("button", { name:"按参数导出" }).click();
  const response = await stream;
  const events = await response.text();
  const next = JSON.parse(/event: completed\r?\ndata: (.+)/.exec(events)![1]);
  expect(next.session.state_version).toBe(data.session.state_version);
  expect(next.render_job_id).not.toBe(data.render_job_id);
  const removed = await checkRender(page, request, next.render_job_id, info.outputPath("cut.mp4"));
  expect(Math.abs(removed - 2.055)).toBeLessThan(.1);
  const job = await (await request.get(api + "/api/v1/jobs/" + next.render_job_id)).json();
  expect(job.result.shotcut_tools).toEqual(expect.arrayContaining(["remove_segment", "append_text_overlay"]));
  expect(job.result.shotcut_plan).toEqual(response.request().postDataJSON().shotcut_plan);
  const current = await (await request.get(api + "/api/v1/editing/sessions/" + data.session.editing_session_id)).json();
  expect(current.render_job_id).toBe(next.render_job_id);
  await expect(page.getByText("Shotcut 成片预览")).toBeVisible();
  await page.getByRole("button", { name: "查看网页草稿" }).click();
  await expect(page.getByRole("button", { name: "查看 Shotcut 成片" })).toBeVisible();
});

test("director saves a draft for an impossible subject without changing user sourcing constraints", async ({page, request}) => {
  test.skip(!media || process.env.VIDEOSTUDIO_DIRECTOR_TEST !== "1",
    "requires real MDN red flower footage and vision service");
  await enterUploadedProject(page, request);
  const draft = await edit(page, request,
    "自动创作一条4秒短片，一个镜头。只用我上传的素材。画面必须出现一辆蓝色公交车。不要配乐，不要字幕，导出视频。");
  expect(draft.session.state.timeline.tracks).toHaveLength(1);
  expect(draft.review.scenes[0].origin).toBe("user_upload");
  expect(draft.review.remaining).toContainEqual(expect.objectContaining({kind: "visual_mismatch", shot: 1}));
  expect(draft.tools).toContain("inspect_video");
  for (const tool of ["generate_video", "search_library", "render_video", "compose_music"]) {
    expect(draft.tools).not.toContain(tool);
  }
  expect(draft.render_job_id).toBeFalsy();
  await expect(page.getByText(/保留草稿，自动导出暂停/).first()).toBeVisible();
});

test("upload, edit with Qwen via MCP, reject stale update, export and download", async ({page, request}, info) => {
  test.skip(!media, "requires licensed footage of at least four seconds");
  await enterUploadedProject(page, request);
  const first = await edit(page, request, "把第1个镜头裁剪到0.4秒至3.4秒，再在0.4秒到2.6秒添加字幕「风吹花开」。");
  expect(first.tools).toEqual(["get_timeline", "cut_clip", "add_subtitle"]);
  const tracks = first.session.state.timeline.tracks;
  expect(tracks.find((t: {type: string}) => t.type === "video").segments[0].source_start_us).toBe(400000);
  expect(tracks.find((t: {type: string}) => t.type === "text").segments[0].text).toBe("风吹花开");
  await expect(page.getByText(/videostudio · get_timeline → cut_clip → add_subtitle/).first()).toBeVisible();
  const url = api + "/api/v1/editing/sessions/" + first.session.editing_session_id;
  const stale = await request.post(url + "/agent/stream", {data: {
    base_version: first.session.state_version - 1, instruction: "在0到0.3秒添加字幕「旧版本」"
  }});
  expect(stale.status()).toBe(409);
  const next = await edit(page, request, "在第0秒到0.3秒添加字幕「春天」，然后导出视频。");
  expect(next.tools).toEqual(["get_timeline", "add_subtitle", "get_timeline",
    "render_preview", "inspect_video", "render_video"]);
  expect(next.review.previews).toBe(1);
  expect(next.session.state_version).toBe(first.session.state_version + 1);
  const duration = await checkRender(page, request, next.render_job_id, info.outputPath("edit.mp4"));
  expect(Math.abs(duration - 3)).toBeLessThan(0.1);
});

test("review the rendered cut, repair in one version, export and restore", async ({page, request}, info) => {
  const alternate = process.env.VIDEOSTUDIO_ALTERNATE;
  test.skip(!media || !alternate, "requires two different videos of at least 1.2 seconds");
  const name = await openProject(page);
  const created = page.waitForResponse(r => r.request().method() === "POST" &&
    r.url().endsWith("/api/v1/editing/sessions"), {timeout: 320_000});
  await page.locator('input[type="file"][accept="video/*"]').setInputFiles([media!, alternate!]);
  const session = await (await created).json();
  const url = api + "/api/v1/editing/sessions/" + session.editing_session_id;
  const uploads = session.state.sources.filter((s: {origin:string}) => s.origin === "user_upload");
  expect(uploads).toHaveLength(2);
  const clip = { type: "video", source_id: uploads[0].source_id,
    timeline_duration_us: 1200000, source_start_us: 0, source_duration_us: 1200000 };
  const seeded = await request.post(url + "/commands", {data: {
    base_version: session.state_version, reason: "原片中同一镜头重复一次，字幕位置超出顶部",
    commands: [
      {type: "add_track", track: {type: "video", track_id: "v", name: "画面", segments: [
        {...clip, segment_id: "shot-1", timeline_start_us: 0},
        {...clip, segment_id: "shot-2", timeline_start_us: 1200000},
      ]}},
      {type: "add_track", track: {type: "text", track_id: "c", name: "字幕", segments: [
        {type: "text", segment_id: "caption", start_us: 150000, duration_us: 900000,
          text: "微风中的花", style: {y: 0.01}},
      ]}},
    ],
  }});
  expect(seeded.ok(), (await seeded.text()).slice(0, 200)).toBe(true);
  const draft = await seeded.json();
  await page.goto("/");
  await page.getByRole("button", {name: "打开项目 " + name, exact: true}).first().click();
  const checked = await edit(page, request, "只检查成片，不要自动修复", 0);
  expect(checked.session.state_version).toBe(draft.state_version);
  expect(checked.render_job_id).toBeFalsy();
  expect(checked.tools).toEqual(["get_timeline", "render_preview", "inspect_video"]);
  expect(checked.review.remaining.map((i: {kind:string}) => i.kind)).toEqual(["duplicate_shot", "subtitle_bounds"]);
  await expect(page.getByText(/还有 2 处待处理/).first()).toBeVisible();
  const verifySubject = process.env.VIDEOSTUDIO_REVIEW_VISUAL === "1";
  const instruction = verifySubject
    ? "检查成片并自动修复，第二个镜头必须出现一朵白色的花，然后导出视频。"
    : "检查成片并自动修复，然后导出视频。";
  const fixed = await edit(page, request, instruction);
  if (verifySubject) {
    expect(fixed.review.semantic_shot).toBe(2);
    expect(fixed.review.initial).toContainEqual(expect.objectContaining({kind: "visual_mismatch", shot: 2}));
  }
  expect(fixed.review.remaining).toEqual([]);
  // A different part of the original may clear duplication but fail the subject check.
  // The number of rejected trials depends on the real scene boundaries.
  const rounds = fixed.review.rounds;
  expect(rounds.filter((trial: {accepted:boolean}) => trial.accepted)).toHaveLength(2);
  expect(rounds.length).toBeLessThanOrEqual(3);
  expect(fixed.review.previews).toBe(1 + rounds.length);
  expect(fixed.tools.filter((name: string) => name === "compare_versions")).toHaveLength(rounds.length);
  expect(fixed.tools.filter((name: string) => name === "inspect_video")).toHaveLength(1 + rounds.length);
  expect(fixed.tools.at(-1)).toBe("render_video");
  const replacement = fixed.session.state.timeline.tracks[0].segments[1];
  expect([replacement.source_id, replacement.source_start_us]).not.toEqual([uploads[0].source_id, 0]);
  if (verifySubject) expect(replacement.source_id).toBe(uploads[1].source_id);
  expect(fixed.session.state.timeline.tracks[1].segments[0].style.y).toBeGreaterThan(0.1);
  const duration = await checkRender(page, request, fixed.render_job_id, info.outputPath("review.mp4"));
  expect(Math.abs(duration - 2.4)).toBeLessThan(0.1);
  await expect(page.getByText(verifySubject ? /已修复 3 处/ : /已修复 2 处/).first()).toBeVisible();
  const restored = await request.post(url + "/rollback", {data: {
    base_version: fixed.session.state_version, target_version: draft.state_version,
  }});
  expect(restored.ok()).toBe(true);
  const rollback = await restored.json();
  expect(rollback.state_version).toBe(fixed.session.state_version + 1);
  expect(rollback.state.timeline).toEqual(draft.state.timeline);
});

test("generate a new shot through MCP and export", async ({page, request}, info) => {
  test.skip(!generate, "requires a configured generation worker");
  await openProject(page);
  const result = await edit(page, request, "生成一段2秒横屏视频，固定机位，一朵白色小花在微风里轻轻摇动。不要字幕，导出视频。");
  expect(result.tools).toContain("generate_video");
  expect(result.tools).toContain("inspect_video");
  expect(result.tools.at(-1)).toBe("render_video");
  expect(result.session.state.sources.some((s: {origin:string}) => s.origin === "generated_video")).toBe(true);
  const duration = await checkRender(page, request, result.render_job_id, info.outputPath("generated.mp4"));
  expect(duration).toBeGreaterThan(1.8);
});

test("direct a complete film, inspect actual cuts and revise the exported version", async ({page, request}, info) => {
  test.skip(!direct, "requires a real director brief and model services");
  await openProject(page);
  const result = await edit(page, request, direct!);
  expect(result.review, JSON.stringify(result.tools)).toBeTruthy();
  expect(result.review.remaining, JSON.stringify(result.review)).toEqual([]);
  expect(result.review.scenes).toHaveLength(2);
  expect(result.review.observations).toHaveLength(2);
  expect(result.review.audio.silent).toBe(false);
  expect(result.tools).toContain("assemble_timeline");
  expect(result.tools).toContain("compose_music");
  expect(result.tools).toContain("generate_video");
  if (process.env.VIDEOSTUDIO_REQUIRE_LIBRARY === "1") {
    expect(result.tools).toContain("search_library");
    expect(result.review.scenes[0].origin).toBe("licensed_library");
  }
  expect(result.tools.at(-1)).toBe("render_video");
  expect(result.session.state.timeline.tracks.find((t: {type: string}) => t.type === "text").segments).toHaveLength(2);
  const duration = await checkRender(page, request, result.render_job_id, info.outputPath("film.mp4"));
  expect(Math.abs(duration - 4)).toBeLessThan(.06);
  await expect(page.getByText(/全片审看/).first()).toBeVisible();
  const later = await edit(page, request, "把第一条字幕改为「花语」，保留其他镜头和配乐。", 1);
  expect(later.session.state_version).toBe(result.session.state_version + 1);
  expect(later.tools).toContain("rewrite_caption");
  const expected = structuredClone(result.session.state.timeline);
  expected.tracks.find((t: {type: string}) => t.type === "text").segments[0].text = "花语";
  expect(later.session.state.timeline).toEqual(expected);
  if (process.env.VIDEOSTUDIO_REGENERATE === "1") {
    const repaired = await edit(page, request,
      "自动优化成片。第一个镜头保留红色花苞，只把第二个镜头的画面改为一朵黄色的向日葵。" +
      "请重新生成第二个镜头，禁止检索素材库，字幕与音乐保持原样。导出视频。");
    expect(repaired.review.remaining, JSON.stringify(repaired.review)).toEqual([]);
    expect(repaired.review.rounds).toContainEqual(expect.objectContaining({tool: "generate_video", accepted: true}));
    expect(repaired.tools).toContain("replace_clip");
    expect(repaired.tools).not.toContain("search_library");
    const original = expected.tracks.find((t: {type: string}) => t.type === "video").segments;
    const current = repaired.session.state.timeline.tracks.find((t: {type: string}) => t.type === "video").segments;
    expect(current[0]).toEqual(original[0]);
    expect(current[1].source_id).not.toEqual(original[1].source_id);
    const other = (t: {type: string}) => t.type !== "video";
    expect(repaired.session.state.timeline.tracks.filter(other)).toEqual(expected.tracks.filter(other));
    await checkRender(page, request, repaired.render_job_id, info.outputPath("revised.mp4"));
  }
});

test("single frame effects reach the MP4 through both the form and Code Agent", async ({page, request}, info) => {
  test.skip(!media || process.env.VIDEOSTUDIO_FRAME_TEST !== "1");
  await enterUploadedProject(page, request);
  await page.getByRole("button", {name:"Shotcut 直接处理"}).click();
  await page.getByLabel("处理方式").selectOption("mono");
  await page.getByLabel("应用范围").selectOption("single");
  await page.getByLabel("指定帧号").fill("20");
  await page.getByRole("button", { name:"添加操作" }).click();
  await expect(page.getByText(/黑白 · 镜头编号 1，指定帧号 20/)).toBeVisible();
  const stream = page.waitForResponse(r => r.url().endsWith("/agent/stream") && r.request().method() === "POST");
  await page.getByRole("button", { name:"按参数导出" }).click();
  const events = await (await stream).text();
  const direct = JSON.parse(/event: completed\r?\ndata: (.+)/.exec(events)![1]);
  const check = async (id: string, index: number) => {
    const output = info.outputPath("frame-" + index + ".mp4");
    await checkRender(page, request, id, output);
    const rgb = execFileSync("ffmpeg", ["-v","error","-i",output,"-vf",
      `select=between(n\\,${index-2}\\,${index}),scale=96:54`, "-vsync","0","-pix_fmt","rgb24","-f","rawvideo","-"]);
    const chroma = [0,1,2].map(frame => {
      let sum = 0;
      for (let pixel = 0; pixel < 96*54; pixel++) {
        const start = (frame*96*54 + pixel)*3;
        sum += Math.abs(rgb[start] - rgb[start + 1]) + Math.abs(rgb[start+1] - rgb[start+2]);
      }
      return sum / (96*54);
    });
    expect(chroma[1]).toBeLessThan(5);
    expect(Math.min(chroma[0],chroma[2])).toBeGreaterThan(15);
  };
  await check(direct.render_job_id,20);
  await page.getByRole("button", {name:"编程剪辑",exact:true}).click();
  const agent = await edit(page,request,"只把第一个镜头的第 36 帧变成黑白，保留其他帧和完整原声，导出视频。");
  expect(agent.session.state.metadata.code_revision.source).toContain("first_frame");
  await check(agent.render_job_id,36);
});

test("tracking and final export feedback on uploaded footage", async ({ page, request }, info) => {
  test.skip(!media || process.env.VIDEOSTUDIO_TRACK_TEST !== "1");
  test.setTimeout(720_000);
  await enterUploadedProject(page, request);
  await page.getByRole("button", {name:"Shotcut 直接处理"}).click();
  await page.getByLabel("处理方式").selectOption("track_blur");
  await page.getByLabel("目标英文描述").fill("human face");
  await page.getByLabel("强度（留空自动调）").fill("3");
  await page.getByLabel("细节保留上限").fill("0.45");
  await page.getByRole("button", {name:"添加操作"}).click();
  const stream = page.waitForResponse(r => r.url().endsWith("/agent/stream") && r.request().method()==="POST");
  await page.getByRole("button", {name:"按参数导出"}).click();
  const events = await (await stream).text();
  const first = JSON.parse(/event: completed\r?\ndata: (.+)/.exec(events)![1]);
  await checkRender(page, request, first.render_job_id, info.outputPath("tracked.mp4"), 420_000);
  const { result } = await (await request.get(api+"/api/v1/jobs/"+first.render_job_id)).json();
  expect(result.tracking[0].visible).toBeGreaterThan(0);
  expect(result.tracking[0].identity.model).toBe("dinov2-small");
  expect(result.tracking[0].identity.checks).toBeGreaterThan(0);
  expect(result.feedback[0].trials.length).toBeGreaterThan(1);
  expect(result.feedback[0].selected).toBeGreaterThan(0);
  await expect(page.getByText(/帧检测到目标/)).toBeVisible();
  await expect(page.getByText(/身份复核.*次/)).toBeVisible();
  await expect(page.getByText(/细节保留比/)).toBeVisible();
  await page.getByRole("button", {name:"编程剪辑",exact:true}).click();
  const agent = await edit(page, request,
    "在镜头1中跟踪画面中的人，保留这个人的原色，背景变成黑白。导出视频。");
  expect(agent.session.state.metadata.code_revision.source).toContain("track_pop");
  await checkRender(page, request, agent.render_job_id, info.outputPath("tracked-agent.mp4"), 420_000);
  const last=await (await request.get(api+"/api/v1/jobs/"+agent.render_job_id)).json();
  expect(last.result.tracking[0].visible).toBeGreaterThan(0);
});

test("Plus creates a reviewed keyframe and continues the selected shot", async ({page, request}, info) => {
  test.skip(process.env.VIDEOSTUDIO_PLUS_TEST !== "1", "requires SDXL, Qwen and LTX");
  await openProject(page);
  await page.getByRole("button", { name: "分镜创作 Plus", exact: true }).click();
  const input = page.getByLabel("剪辑需求", { exact: true });
  const prefix = await input.inputValue();
  expect(prefix).toContain("自动创作 Plus");
  const result = await edit(page, request, prefix +
    "生成一条4秒横屏短片，两个镜头各2秒，全部生成。第一个镜头是木桌上白色陶瓷杯的近景。第二个镜头从上一镜尾帧接着拍同一只白色陶瓷杯。保持自然光。不要字幕，不要配乐。导出视频。");
  writeFileSync(info.outputPath("review.json"), JSON.stringify({review: result.review, tools: result.tools}, null, 2));
  const shots = result.review.scenes;
  expect(shots.map((s: any) => s.creation.route)).toEqual(["keyframe", "continue"]);
  expect(shots[0].creation.frames.some((f: any) => f.verdict === "matches")).toBeTruthy();
  expect(shots[1].creation.reference).toBe(1);
  expect(shots[1].creation.candidates.length).toBeGreaterThan(0);
  await page.getByText("查看分镜和修改记录").click();
  await expect(page.getByText(/尾帧续拍/).first()).toBeVisible();
  expect(result.review.remaining).toHaveLength(0);
  expect(await checkRender(page, request, result.render_job_id, info.outputPath("plus.mp4"))).toBeCloseTo(4, 1);

  if (process.env.VIDEOSTUDIO_REGENERATE === "1") {
    const retake = await edit(page, request,
      "自动优化成片 Plus，只把第二个镜头改为青苹果。第一个镜头保留木桌上的白色陶瓷杯。第二个镜头重新生成木桌上一颗青苹果的近景。不要字幕，不要配乐。导出视频。");
    writeFileSync(info.outputPath("retake.json"), JSON.stringify({review: retake.review, tools: retake.tools}, null, 2));
    expect(retake.session.state_version).toBe(result.session.state_version + 1);
    expect(retake.review.remaining).toHaveLength(0);
    expect(retake.review.rounds).toContainEqual(expect.objectContaining({
      tool: "generate_video", accepted: true,
    }));
    const video = (t: {type: string}) => t.type === "video";
    const before = result.session.state.timeline.tracks.find(video).segments;
    const after = retake.session.state.timeline.tracks.find(video).segments;
    expect(after[0]).toEqual(before[0]);
    expect(after[1].source_id).not.toEqual(before[1].source_id);
    expect(retake.review.scenes[1].creation.route).toBe("keyframe");
    expect(retake.tools).toContain("compare_versions");
    expect(await checkRender(page, request, retake.render_job_id, info.outputPath("retake.mp4"))).toBeCloseTo(4, 1);
  }
});

test("Plus anchors a new shot on the user's product reference and keeps the earlier shot", async ({page, request}, info) => {
  const still = process.env.VIDEOSTUDIO_PLUS_TEAPOT;
  test.skip(!still || process.env.VIDEOSTUDIO_PLUS_TEST !== "1", "requires a red teapot reference and the local generation stack");
  await openProject(page);
  await page.locator('input[type="file"][accept="image/*"]').setInputFiles(still!);
  await expect(page.getByText(basename(still!), { exact: false }).first()).toBeVisible();
  const result = await edit(page, request,
    "自动创作 Plus，生成一条4秒横屏产品短片，两个镜头各2秒，全部生成。第一镜用上传的参考图开始，展示红色茶壶。第二镜切换角度，沿用第一镜的同一把红色茶壶，拍它的近景。不要字幕，不要配乐，导出。");
  writeFileSync(info.outputPath("review.json"), JSON.stringify({review: result.review, tools: result.tools}, null, 2));
  const shots = result.review.scenes;
  expect(shots[0].creation.route).toBe("upload");
  expect(shots[1].creation.route).toBe("identity");
  expect(shots[1].creation.reference).toBe(1);
  expect(result.tools).toContain("frame_closeup");
  expect(result.tools).toContain("create_keyframe");
  expect(result.tools).toContain("review_keyframe");
  expect(result.tools).toContain("review_candidate");
  expect(JSON.stringify(shots)).not.toContain("data:image/");
  expect(result.review.remaining).toHaveLength(0);
  expect(await checkRender(page, request, result.render_job_id, info.outputPath("product.mp4"))).toBeCloseTo(4, 1);
});
