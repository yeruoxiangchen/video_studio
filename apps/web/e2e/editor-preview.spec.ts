import { expect, test } from "@playwright/test";

// Reopen a real retained project with a trimmed source and at least two dubbed cues.
const project = process.env.CAMCAT_E2E_DUBBED_PROJECT;
test.skip(!project, "Requires a retained project with a completed dubbing job");
test.beforeEach(async ({page}) => {
  await page.goto("/");
  await page.getByRole("button", {name: "打开项目 " + project, exact: true}).first().click();
});

test("每句配音只通过工作台端口加载时长、播放和定位", async ({page}) => {
  await page.getByRole("button", {name:"译制", exact:true}).click();
  const panel = page.getByRole("region", {name:"译制工作区"});
  const jobs = panel.getByLabel("译制任务记录");
  const dub = jobs.locator("option").filter({hasText: "配音 · 已生成"}).first();
  await jobs.selectOption((await dub.getAttribute("value"))!);
  const players = panel.locator("audio[controls]");
  await expect(players.first()).toBeVisible();
  expect(await players.count()).toBeGreaterThanOrEqual(2);
  for (const player of await players.all()) {
    expect(await player.evaluate((el: HTMLAudioElement) => new URL(el.src).origin)).toBe(new URL(page.url()).origin);
    await expect.poll(() => player.evaluate((el: HTMLAudioElement) => el.duration), {timeout:10_000}).toBeGreaterThan(0);
    await player.evaluate(async (el: HTMLAudioElement) => { el.currentTime = el.duration / 2; await el.play(); });
    await expect.poll(() => player.evaluate((el: HTMLAudioElement) => el.currentTime - el.duration / 2)).toBeGreaterThan(0.1);
    await player.evaluate((el: HTMLAudioElement) => el.pause());
  }
});

test("逐句审校能切换原声和配音，原声在本句结尾停止", async ({page}) => {
  await page.getByRole("button", {name:"译制", exact:true}).click();
  const panel = page.getByRole("region", {name:"译制工作区"});
  const jobs = panel.getByLabel("译制任务记录");
  const dubJob = jobs.locator("option").filter({hasText: "配音 · 已生成"}).first();
  await jobs.selectOption((await dubJob.getAttribute("value"))!);
  const original = panel.getByRole("button", {name: "对照第 2 句原声", exact:true});
  await expect(original).toBeEnabled({timeout:4000});
  const dubbed = panel.getByLabel("配音 2 试听", {exact:true});
  await dubbed.evaluate((el: HTMLAudioElement) => el.play());
  await original.click();
  const player = panel.getByTestId("source-cue-player");
  const start = Number(await panel.getByLabel("字幕 2 起点秒").inputValue());
  const end = Number(await panel.getByLabel("字幕 2 终点秒").inputValue());
  const offset = Number(process.env.CAMCAT_E2E_SOURCE_OFFSET ?? 0);
  await expect.poll(() => player.evaluate((el: HTMLMediaElement) => el.currentTime)).toBeGreaterThan(start + offset);
  expect(await player.evaluate((el: HTMLMediaElement) => el.currentTime)).toBeLessThan(start + offset + 2);
  expect(await dubbed.evaluate((el: HTMLMediaElement) => el.paused)).toBe(true);
  await dubbed.evaluate((el: HTMLAudioElement) => el.play());
  await expect(original).toHaveAttribute("aria-pressed", "false");
  await original.click();
  await player.evaluate((el: HTMLMediaElement, t) => { el.currentTime = t - .3; }, end + offset);
  await expect(original).toHaveAttribute("aria-pressed", "false", {timeout:3000});
  expect(await dubbed.evaluate((el: HTMLMediaElement) => el.paused)).toBe(true);
});

test("点字幕和拖动播放头能定位到裁剪后的对应原片画面", async ({page}) => {
  await page.getByRole("button", {name:"Subtitles", exact:true}).click();
  const video = page.getByTestId("camcat-video-preview");
  const slider = page.getByRole("slider", {name:"时间线播放头"});
  await expect(slider).toBeVisible({timeout:5000});
  const cues = page.getByTestId("subtitle-cue");
  const later = cues.nth(1);
  const start = Number(await later.getAttribute("data-start"));
  expect(start).toBeGreaterThan(0);
  await later.click();
  const offset = Number(process.env.CAMCAT_E2E_SOURCE_OFFSET ?? 0);
  await expect.poll(() => video.evaluate((el: HTMLVideoElement) => el.currentTime)).toBeCloseTo(start + offset, 1);
  expect(Number(await slider.getAttribute("aria-valuenow"))).toBeCloseTo(start, 1);
  await slider.scrollIntoViewIfNeeded();
  const rect = (await slider.boundingBox())!;
  const max = Number(await slider.getAttribute("aria-valuemax"));
  await page.mouse.move(rect.x + rect.width * start / max, rect.y + rect.height / 2);
  await page.mouse.down();
  await page.mouse.move(rect.x + rect.width * .25, rect.y + rect.height / 2, {steps:8});
  await page.mouse.up();
  await expect.poll(() => video.evaluate((el: HTMLVideoElement) => el.currentTime)).toBeCloseTo(offset + max / 4, 0);
});
