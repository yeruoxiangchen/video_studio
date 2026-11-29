import {expect, test} from "@playwright/test";
import {writeFile} from "node:fs/promises";

const analysis = process.env.CAMCAT_REPORTER_ANALYSIS_JOB;
const expectedStock = process.env.CAMCAT_REPORTER_LIBRARY_ID;
const origin = process.env.CAMCAT_E2E_API_BASE ?? "http://127.0.0.1:18960";
const edit = (process.env.CAMCAT_REPORTER_CROP_VERB ?? "截取") + "原片第 3 秒到第 20 秒，剪成 17 秒横屏视频，片头记者出镜的部分，改成与其内容相关的资料画面再切回原片";
const instruction = edit + "，把记者解说翻译成英文字幕，并用英文配音替换中文原声。";

test("重新打开片头替换项目时两栏都显示切回原片的标题", async ({page}) => {
  const project = process.env.CAMCAT_E2E_CUTAWAY_PROJECT;
  test.skip(!project, "Requires a saved cutaway project with an empty return-clip reason");
  await page.goto("/");
  await page.getByRole("button", {name: "打开项目 " + project, exact: true}).click();
  for (const tab of ["Editing Plan", "Segments"]) {
    await page.getByRole("button", {name: tab, exact: true}).click();
    const cards = page.locator("button[data-start]");
    await expect(cards).toHaveCount(2);
    await expect(cards.first()).toContainText("资料画面");
    await expect(cards.nth(1)).toContainText("切回原片", {timeout: 4000});
  }
});

test("重开修订草稿从资料画面起播，自动切回原片，也能点回片头", async ({page, request}) => {
  const project = process.env.CAMCAT_E2E_CUTAWAY_PROJECT;
  const session = process.env.CAMCAT_E2E_CUTAWAY_SESSION;
  test.skip(!project || !session, "Requires a saved two-shot cutaway with a return to the upload");
  const response = await request.get(origin + "/api/v1/editing/sessions/" + session);
  expect(response.ok()).toBeTruthy();
  const {state: doc, state_version: version} = await response.json();
  const [stock, original] = doc.timeline.tracks.find((t: {type: string}) => t.type === "video").segments;
  expect(stock.source_id).not.toBe(original.source_id);
  const keyOf = (id: string) => doc.sources.find((s: {source_id: string}) => s.source_id === id).storage_key;
  await page.goto("/");
  const cover = page.getByRole("article").filter({hasText: "状态版本：v" + version})
    .getByRole("button", {name: "打开项目 " + project, exact: true});
  await cover.click();
  const video = page.getByTestId("camcat-video-preview");
  const sourcePath = () => video.evaluate((v: HTMLVideoElement) => v.currentSrc && decodeURIComponent(new URL(v.currentSrc).pathname));
  const mediaTime = () => video.evaluate((v: HTMLVideoElement) => v.currentTime);
  const slider = page.getByRole("slider", {name: "时间线播放头"});
  await expect.poll(sourcePath, {timeout: 6000}).toContain(keyOf(stock.source_id));
  await expect.poll(mediaTime).toBeCloseTo(stock.source_start_us / 1e6, 1);
  expect(Number(await slider.getAttribute("aria-valuenow"))).toBeCloseTo(0, 1);
  const cards = page.locator("button[data-start]");
  await cards.nth(1).click();
  await expect.poll(sourcePath).toContain(keyOf(original.source_id));
  await expect.poll(mediaTime).toBeCloseTo(original.source_start_us / 1e6, 1);
  await cards.first().click();
  await expect.poll(sourcePath).toContain(keyOf(stock.source_id));
  await expect.poll(mediaTime).toBeCloseTo(stock.source_start_us / 1e6, 1);
  await video.evaluate(async (v: HTMLVideoElement) => { await v.play(); });
  await expect.poll(sourcePath, {timeout: Math.ceil(stock.timeline_duration_us / 1000) + 6000}).toContain(keyOf(original.source_id));
  await expect.poll(() => video.evaluate((v: HTMLVideoElement) => !v.paused && v.currentTime)).toBeGreaterThan(original.source_start_us / 1e6);
  await video.evaluate((v: HTMLVideoElement) => v.pause());
  await page.goto("/");
  await expect.poll(() => cover.locator("video").evaluate((v: HTMLVideoElement) => decodeURIComponent(new URL(v.src).pathname))).toContain(keyOf(stock.source_id));
});

test("一句话从空时间线完成记者画面替换、切回和英文译制", async ({page, request}, info) => {
  test.skip(!analysis || !expectedStock, "Requires indexed reporter footage and a matching library clip");
  const name = "记者剪辑译制 · " + Date.now();
  const created = await request.post(origin + "/api/v1/projects", {data: {name}});
  expect(created.ok()).toBeTruthy();
  const session = await request.post(origin + "/api/v1/editing/sessions", {data: {
    project_id: (await created.json()).project_id, source_job_id: analysis, current_goal: name,
  }});
  expect(session.ok()).toBeTruthy();
  const sid = (await session.json()).editing_session_id;
  const base = origin + "/api/v1/editing/sessions/" + sid;
  await writeFile(info.outputPath("session.json"), JSON.stringify({sid,name}));
  const initial = (await (await request.get(base)).json()).state;
  expect(initial.timeline.tracks.flatMap((t: {segments: object[]}) => t.segments)).toHaveLength(0);
  await page.goto("/");
  await page.getByRole("button", {name:"打开项目 " + name,exact:true}).click();
  await page.getByLabel("剪辑需求",{exact:true}).fill(instruction);
  const dispatched = page.waitForResponse(r => r.url().endsWith("/agent/dispatch") && r.request().method() === "POST");
  await page.getByRole("button", {name:"发送剪辑需求",exact:true}).click();
  const route = await (await dispatched).json();
  expect(route.after_edit?.action).toBe("translate_and_dub");
  expect(route.edit_instruction).toBe(edit + "，添加原文字幕。");
  const ready = page.getByText("译制草稿已写入时间线。打开“译制”可试听、校订并确认交付审校。",{exact:true});
  await expect(ready.or(page.getByRole("alert")).first()).toBeVisible({timeout:600_000});
  const context = await (await request.get(base + "/localization")).json();
  await writeFile(info.outputPath("localization.json"), JSON.stringify(context,null,2));
  expect(await page.getByRole("alert").allTextContents()).toEqual([]);
  expect(context.language).toBe("en");
  const doc = (await (await request.get(base)).json()).state;
  await writeFile(info.outputPath("timeline.json"), JSON.stringify(doc,null,2));
  const tracks = doc.timeline.tracks;
  const [stock, resumed] = tracks.find((t: {type:string}) => t.type === "video").segments;
  expect(stock.source_id).toBe(expectedStock);
  expect(stock.timeline_duration_us).toBe(4_960_000);
  expect(resumed.timeline_start_us).toBe(4_960_000);
  expect(resumed.source_start_us).toBe(7_960_000);
  expect(resumed.timeline_duration_us).toBe(12_040_000);
  expect(doc.canvas.width/doc.canvas.height).toBeCloseTo(16/9,3);
  const [source] = tracks.find((t: {track_id:string}) => t.track_id === "cutaway-dialogue").segments;
  expect([source.source_start_us,source.timeline_duration_us,source.volume]).toEqual([3_000_000,17_000_000,0]);
  const translated = context.cues.map((s: {text:string}) => s.text).join(" ");
  expect(translated).toMatch(/orbit/i);
  expect(translated).toMatch(/land/i);
  expect(translated).toMatch(/rov|roam|explor|patrol|survey/i);
  expect(context.jobs.filter((j: {status:string}) => j.status === "succeeded").length).toBe(2);
  const current = await (await request.get(base)).json();
  const render = await request.post(base + "/render", {data:{base_version:current.state_version}});
  expect(render.ok(), await render.text()).toBeTruthy();
  const job = (await render.json()).job_id;
  const getJob = async () => (await (await request.get(origin + "/api/v1/jobs/" + job)).json());
  await expect.poll(async () => (await getJob()).status,{timeout:180_000}).toBe("succeeded");
  const output = (await getJob()).result;
  const video = await request.get(output.video_url || output.download_url);
  expect(video.ok()).toBeTruthy();
  await writeFile(info.outputPath("cutaway-en.mp4"),await video.body());
});
