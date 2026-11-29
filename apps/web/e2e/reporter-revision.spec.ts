import {expect, test} from "@playwright/test";
import {readFile, writeFile} from "node:fs/promises";

const origin = process.env.CAMCAT_E2E_API_BASE ?? "http://127.0.0.1:18960";
test.use({viewport: {width: 1280, height: 720}, video: {mode: "on", size: {width: 1280, height: 720}}});

test("按两端原话继续剪辑并在同一项目导出新版", async ({page, request}, info) => {
  const fixture = process.env.CAMCAT_REPORTER_REVISION_FIXTURE;
  test.skip(!fixture, "Requires session.json from the successful 17-second reporter E2E");
  const {sid, name} = JSON.parse(await readFile(fixture!, "utf8"));
  const base = origin + "/api/v1/editing/sessions/" + sid;
  const before = await (await request.get(base)).json();
  const byId = (doc: typeof before.state, id: string) =>
    doc.timeline.tracks.find((t: {track_id: string}) => t.track_id === id).segments;
  const originalSpeech = byId(before.state, "cutaway-source-captions");
  expect(originalSpeech[0].text).toMatch(/^看点/);
  expect(originalSpeech.at(-1).text).toMatch(/第二亮点的话/);
  expect(byId(before.state, "cutaway-dialogue")[0].timeline_duration_us).toBe(17_000_000);
  await page.goto("/");
  await page.getByRole("button", {name: "打开项目 " + name, exact: true}).click();
  await page.getByLabel("剪辑需求", {exact: true}).fill(
    "在当前版本上，剪掉开头的“看点。”和结尾的“第二亮点的话”，只保留中间完整的解说。"
  );
  const dispatched = page.waitForResponse(r => r.url().endsWith("/agent/dispatch") && r.request().method() === "POST");
  await page.getByRole("button", {name: "发送剪辑需求", exact: true}).click();
  expect((await (await dispatched).json()).after_edit?.action).toBe("translate_and_dub");
  const ready = page.getByText("译制草稿已写入时间线。打开“译制”可试听、校订并确认交付审校。", {exact: true});
  await expect(ready.or(page.getByRole("alert")).first()).toBeVisible({timeout: 180_000});
  expect(await page.getByRole("alert").allTextContents()).toEqual([]);
  const after = await (await request.get(base)).json();
  expect(after.editing_session_id).toBe(sid);
  expect(after.state_version).toBe(before.state_version + 3);
  const retained = byId(after.state, "cutaway-source-captions");
  expect(retained).toHaveLength(2);
  expect(retained[0].text).toMatch(/^首先/);
  expect(retained[1].text).toMatch(/创举/);
  const [stock, back] = byId(after.state, "cutaway-video");
  const [oldStock, oldBack] = byId(before.state, "cutaway-video");
  expect(stock.source_id).toBe(oldStock.source_id);
  expect(stock.source_start_us).toBeGreaterThan(oldStock.source_start_us);
  expect([back.source_id, back.source_start_us]).toEqual([oldBack.source_id, oldBack.source_start_us]);
  const stockKey = after.state.sources.find((s: {source_id: string}) => s.source_id === stock.source_id).storage_key;
  const preview = page.getByTestId("camcat-video-preview");
  await expect.poll(() => preview.evaluate((v: HTMLVideoElement) =>
    v.currentSrc && decodeURIComponent(new URL(v.currentSrc).pathname)), {timeout: 8000}).toContain(stockKey);
  await expect.poll(() => preview.evaluate((v: HTMLVideoElement) => v.currentTime)).toBeCloseTo(stock.source_start_us / 1e6, 1);
  const [speech] = byId(after.state, "cutaway-dialogue");
  expect(speech.source_start_us).toBeCloseTo(4_000_000, -5);
  expect(speech.timeline_duration_us).toBeGreaterThan(12_000_000);
  expect(speech.timeline_duration_us).toBeLessThan(14_000_000);
  expect(back.timeline_start_us + back.timeline_duration_us).toBe(speech.timeline_duration_us);
  const localization = await (await request.get(base + "/localization")).json();
  expect([localization.language, localization.audio_outdated, localization.translation_outdated]).toEqual(["en", false, false]);
  const en = byId(after.state, "localization-subtitles");
  expect(en).toHaveLength(2);
  expect(en.map((c: {text: string}) => c.text).join(" ")).not.toMatch(/second highlight|here.s the highlight/i);
  const dubbed = byId(after.state, "localization-dialogue");
  expect(dubbed.map((s: {timeline_start_us: number}) => s.timeline_start_us)).toEqual(retained.map((c: {start_us: number}) => c.start_us));
  expect(dubbed[0].source_id).not.toBe(byId(before.state, "localization-dialogue")[0].source_id);
  const history = (await (await request.get(base + "/versions")).json()).items;
  expect(history.find((v: {version:number}) => v.version === before.state_version).document.timeline).toEqual(before.state.timeline);
  const rendered = page.waitForResponse(r => r.url().endsWith("/render") && r.request().method() === "POST");
  await page.getByRole("button", {name: "Render", exact: true}).click();
  const job = (await (await rendered).json()).job_id;
  const getJob = async () => (await (await request.get(origin + "/api/v1/jobs/" + job)).json());
  await expect.poll(async () => (await getJob()).status, {timeout: 180_000}).toBe("succeeded");
  const output = (await getJob()).result;
  const video = await request.get(output.video_url || output.download_url);
  expect(video.ok()).toBeTruthy();
  await writeFile(info.outputPath("revised-en.mp4"), await video.body());
  await writeFile(info.outputPath("revision.json"), JSON.stringify({
    sid, name, before: before.state_version, after: after.state_version, duration_us: speech.timeline_duration_us,
    original: retained.map((c: {text:string}) => c.text), english: en.map((c: {text:string}) => c.text),
  }, null, 2));
});
