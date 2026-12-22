import { test, expect } from "@playwright/test";
import { execFileSync } from "node:child_process";
import { join } from "node:path";

const folder = process.env.VIDEOSTUDIO_REEL_E2E;

test("narrated reel survives reload, plays and exports its edit decisions", async ({page}, info) => {
  test.skip(!folder, "Set VIDEOSTUDIO_REEL_E2E to the narrated reel fixture folder.");
  const from = (name: string) => join(folder!, name);
  await page.goto("/");
  const open = page.getByRole("button", { name: "旁白成片", exact: true });
  await open.click();
  const dialog = page.getByRole("dialog", { name: "旁白成片" });
  await dialog.locator("textarea").fill(
    "A short English teaser. Follow the read with a phone, the price $4,000 and the calendar. Keep the music low."
  );
  for (const input of ["voice", "music", "sounds"]) {
    await dialog.locator("input[name=" + input + "]").setInputFiles(
      from((input === "sounds" ? "click" : input) + ".wav")
    );
  }
  await dialog.locator("input[name=pictures]").setInputFiles(
    ["phone_slide.mp4", "bills.png", "calendar_2026.jpg", "photo_wall_scroll.jpg"].map(from)
  );
  await expect(dialog.locator("select[name=versions]")).toHaveValue("3");
  const post = page.waitForResponse(r => r.url().endsWith("/narrated-reels") && r.request().method() === "POST");
  await dialog.getByRole("button", { name: "开始编排" }).click();
  const response = await post;
  expect(response.status()).toBe(202);
  await expect(dialog.getByRole("progressbar")).toBeVisible();
  await page.reload();
  await open.click();
  const archive = dialog.getByRole("link", { name: "下载工程" });
  const failure = dialog.getByRole("alert");
  await expect(archive.or(failure)).toBeVisible({ timeout: 900_000 });
  if (await failure.isVisible()) throw new Error(await failure.innerText());
  const video = dialog.locator("video");
  await video.evaluate(async (node: HTMLVideoElement) => {
    node.muted = true;
    await node.play();
  });
  await expect.poll(() => video.evaluate((v: HTMLVideoElement) => v.currentTime)).toBeGreaterThan(0);
  for (const [label, file] of [["下载工程", "project.zip"], ["下载成片", "final.mp4"]]) {
    const download = page.waitForEvent("download");
    await dialog.getByRole("link", { name: label }).click();
    await (await download).saveAs(info.outputPath(file));
  }
  const entry = (file: string) => JSON.parse(execFileSync("unzip", [
    "-p", info.outputPath("project.zip"), file,
  ], { encoding: "utf8" }));
  const review = entry("project/review.json");
  const comparison = entry("project/comparison.json");
  const names = Object.keys(comparison.metrics);
  expect(names.length).toBeGreaterThanOrEqual(2);
  expect(comparison.matches.length).toBe(names.length * (names.length - 1) / 2);
  const files = execFileSync("unzip", ["-Z1", info.outputPath("project.zip")], {encoding: "utf8"}).split("\n");
  for (const name of names) {
    expect(files).toContain(`project/variants/${name}.mp4`);
    expect(entry(`project/variants/${name}-timeline.json`).audio).toEqual(entry("project/timeline.json").audio);
  }
  expect(entry("project/initial.json")).toEqual(entry(`project/variants/${comparison.selection.selected}-story.json`));
  await expect(dialog.getByText(/比较了 .* 版/)).toBeVisible();
  const story = entry("project/story.json");
  expect(story.beats.length).toBe(review.shot_count);
  const cuts: number[] = review.boundaries;
  expect(cuts.at(-1)! - cuts.at(-2)!).toBeGreaterThanOrEqual(24);
  const captions = execFileSync("unzip", ["-p", info.outputPath("project.zip"),
    "project/titles.srt"], {encoding: "utf8"});
  expect(captions.match(/ --> /g)?.length).toBe(story.beats.length);
  expect(review.observations.length).toBeGreaterThan(0);
  expect(entry("edl.json").video_items.length).toBeGreaterThan(0);
  const probe = JSON.parse(execFileSync("ffprobe", ["-v", "error", "-of", "json",
    "-show_entries", "stream=codec_name,nb_frames", info.outputPath("final.mp4")], {encoding: "utf8"}));
  expect(probe.streams.map((s: {codec_name: string}) => s.codec_name)).toEqual(["h264", "aac"]);
  expect(Number(probe.streams[0].nb_frames)).toBe(review.boundaries.at(-1));
});
