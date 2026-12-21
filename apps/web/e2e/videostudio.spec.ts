import { expect, test, type Page, type APIRequestContext } from "@playwright/test";
import { execFileSync } from "node:child_process";

const api = process.env.CAMCAT_E2E_API_BASE ?? "http://127.0.0.1:18960";
const media = process.env.VIDEOSTUDIO_E2E_MEDIA;
const generate = process.env.VIDEOSTUDIO_E2E_GENERATE === "1";

async function openProject(page: Page) {
  await page.goto("/");
  await page.getByRole("button", { name: "新建项目", exact: true }).first().click();
  await page.getByLabel("项目名称").fill("videostudio " + Date.now());
  await page.getByRole("button", { name: "创建并打开" }).click();
}

async function edit(page: Page, request: APIRequestContext, text: string) {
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
  expect(data.session.state_version).toBe(res.request().postDataJSON().base_version + 1);
  const run = await (await request.get(api + "/api/v1/graph-runs/" + data.graph_run_id)).json();
  expect(run.status).toBe("succeeded");
  const tools = run.node_trace.flatMap((node: {mcp_calls?: {tool: string}[]}) =>
    node.mcp_calls?.map(c => c.tool) ?? []);
  return { ...data, tools };
}

async function checkRender(page: Page, request: APIRequestContext, jobId: string, path: string) {
  expect(jobId).toBeTruthy();
  const read = async () => (await request.get(api + "/api/v1/jobs/" + jobId)).json();
  await expect.poll(async () => {
    const job = await read();
    if (["failed", "cancelled", "dead_letter"].includes(job.status)) {
      throw Error(JSON.stringify(job.error));
    }
    return job.status;
  }, {timeout: 150_000}).toBe("succeeded");
  const { result } = await read();
  expect(result.full_decode_succeeds).toBe(true);
  expect(result.actual_frames).toBe(result.expected_frames);
  const download = page.waitForEvent("download");
  await page.locator("a[download][href]").first().click();
  await (await download).saveAs(path);
  return Number(execFileSync("ffprobe", ["-v", "error", "-show_entries", "format=duration",
    "-of", "csv=p=0", path], { encoding: "utf8" }).trim());
}

test("upload, edit with Qwen via MCP, reject stale update, export and download", async ({page, request}, info) => {
  test.skip(!media, "requires licensed footage of at least four seconds");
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
  expect(next.tools).toEqual(["get_timeline", "add_subtitle", "render_video"]);
  expect(next.session.state_version).toBe(first.session.state_version + 1);
  const duration = await checkRender(page, request, next.render_job_id, info.outputPath("edit.mp4"));
  expect(Math.abs(duration - 3)).toBeLessThan(0.1);
});

test("generate a new shot through MCP and export", async ({page, request}, info) => {
  test.skip(!generate, "requires a configured generation worker");
  await openProject(page);
  const result = await edit(page, request, "生成一段2秒横屏视频，固定机位，一朵白色小花在微风里轻轻摇动。不要字幕，导出视频。");
  expect(result.tools).toContain("generate_video");
  expect(result.tools.at(-1)).toBe("render_video");
  expect(result.session.state.sources.some((s: {origin:string}) => s.origin === "generated_video")).toBe(true);
  const duration = await checkRender(page, request, result.render_job_id, info.outputPath("generated.mp4"));
  expect(duration).toBeGreaterThan(1.8);
});
