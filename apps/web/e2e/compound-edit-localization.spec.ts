import {expect, test} from "@playwright/test";
import {writeFile} from "node:fs/promises";

const input = process.env.CAMCAT_AGENT_DEMO_VIDEO;
const compound = "仅使用我上传的地球科普原片，截取第 3 秒到第 20 秒，剪成 17 秒的 16:9 横屏短片把原文字幕翻译成英文并配音替换原声";
const edit = "仅使用我上传的地球科普原片，截取第 3 秒到第 20 秒，剪成 17 秒的 16:9 横屏短片，保留原声并添加原文字幕。";
const localization = "把当前原文字幕翻译成英文并配音，替换原声。";
const origin = process.env.CAMCAT_E2E_API_BASE ?? "http://127.0.0.1:18960";
test.skip(!input, "Requires the real 30-second narrated Earth clip");
test.use({video: "on"});

for (const mode of ["一句话", "分两次", "在整片译制草稿上重剪"] as const) {
  test(mode + "裁剪指定区间后按新时间线翻译配音", async ({page, request}, info) => {
    const name = "复合指令验收 · " + mode + " · " + Date.now();
    let session: string;
    const analyzedEarth = process.env.CAMCAT_EARTH_ANALYSIS_JOB;
    if (analyzedEarth && mode !== "一句话") {
      const project = await request.post(origin + "/api/v1/projects", {data: {name}});
      expect(project.ok()).toBeTruthy();
      const response = await request.post(origin + "/api/v1/editing/sessions", {data: {
        project_id: (await project.json()).project_id, source_job_id: analyzedEarth, current_goal: name,
      }});
      expect(response.ok()).toBeTruthy();
      session = (await response.json()).editing_session_id;
      await page.goto("/");
      await page.getByRole("button", {name: "打开项目 " + name, exact: true}).click();
    } else {
      await page.goto("/");
      await page.getByRole("button", {name: "新建项目", exact: true}).first().click();
      await page.getByLabel("项目名称").fill(name);
      await page.getByRole("button", {name: "创建并打开", exact: true}).click();
      const created = page.waitForResponse(r => r.url().endsWith("/editing/sessions") && r.request().method() === "POST" && r.ok());
      await page.locator('input[type="file"][accept="video/*"]').setInputFiles(input!);
      session = (await (await created).json()).editing_session_id;
      await page.getByRole("button", {name: "进入编辑计划", exact: true}).click();
    }
    const base = origin + "/api/v1/editing/sessions/" + session;
    const send = async (instruction: string) => {
      await page.getByLabel("剪辑需求", {exact: true}).fill(instruction);
      const routing = page.waitForResponse(r => r.url().endsWith("/agent/dispatch") && r.request().method() === "POST");
      await page.getByRole("button", {name: "发送剪辑需求", exact: true}).click();
      const response = await routing;
      expect(response.ok()).toBeTruthy();
      return response.json();
    };
    const localized = page.getByText("译制草稿已写入时间线。打开“译制”可试听、校订并确认交付审校。", {exact:true});
    if (mode === "在整片译制草稿上重剪") {
      expect((await send(localization)).action).toBe("translate_and_dub");
      await expect(localized).toBeVisible({timeout: 360_000});
    }
    const route = await send(mode === "分两次" ? edit : compound);
    expect(route.action).toBe("edit");
    if (mode !== "分两次") {
      expect(route.after_edit?.action).toBe("translate_and_dub");
      expect(route.after_edit.target_language).toBe("en");
      expect(route.after_edit.original_audio_volume).toBe(0);
      expect(route.after_edit.allow_duration_rewrite).toBe(false);
    } else {
      expect(route.after_edit).toBeFalsy();
      await expect(page.getByText("剪辑领域命令已持久化为新版本", {exact:true})).toBeVisible({timeout: 600_000});
      expect((await send(localization)).action).toBe("translate_and_dub");
    }
    await expect(localized.or(page.getByRole("alert")).first()).toBeVisible({timeout: 600_000});
    expect(await page.getByRole("alert").allTextContents()).toEqual([]);
    const state = (await (await request.get(base)).json()).state;
    expect(state.canvas.width / state.canvas.height).toBeCloseTo(16 / 9, 2);
    const originals = new Set(state.metadata.source_media.map((s: {media_id:string}) => s.media_id));
    const tracks = state.timeline.tracks;
    const video = tracks.filter((t: {type:string}) => t.type === "video").flatMap((t: {segments: object[]}) => t.segments);
    expect(video.length).toBeGreaterThan(0);
    expect(video.every((s: {source_id:string}) => originals.has(s.source_id))).toBeTruthy();
    expect(Math.min(...video.map((s: Record<string,number>) => s.source_start_us))).toBe(3_000_000);
    expect(Math.max(...video.map((s: Record<string,number>) => s.source_start_us + s.source_duration_us))).toBe(20_000_000);
    expect(Math.max(...video.map((s: Record<string,number>) => s.timeline_start_us + s.timeline_duration_us))).toBe(17_000_000);
    expect(video.every((s: Record<string,number>) => s.audio_volume === 0)).toBeTruthy();
    const originalAudio = tracks.filter((t: {type:string}) => t.type === "audio")
      .flatMap((t: {segments: object[]}) => t.segments)
      .filter((s: {source_id:string}) => originals.has(s.source_id));
    expect(originalAudio.every((s: {volume:number}) => s.volume === 0)).toBeTruthy();
    const ctx = await (await request.get(base + "/localization")).json();
    expect(ctx.delivery.state).toBe("needs_review");
    expect(ctx.language).toBe("en");
    expect(ctx.jobs.filter((j: {status:string}) => j.status === "succeeded").length).toBe(mode === "在整片译制草稿上重剪" ? 4 : 2);
    const english = tracks.find((t: {track_id:string}) => t.track_id === ctx.target_track_id).segments;
    expect(english.length).toBeGreaterThan(0);
    for (const cue of english) {
      expect(cue.text).toMatch(/[a-z]/i);
      expect(cue.start_us + cue.duration_us).toBeLessThanOrEqual(17_000_000);
    }
    await page.getByRole("button", {name:"译制",exact:true}).click();
    const panel = page.getByRole("region", {name:"译制工作区"});
    const dub = ctx.jobs.find((j: {kind:string}) => j.kind === "dub_subtitles");
    await panel.getByLabel("译制任务记录").selectOption(dub.job_id);
    const audio = panel.getByLabel("配音 1 试听", {exact:true});
    await audio.evaluate((el: HTMLAudioElement) => el.play());
    await expect.poll(() => audio.evaluate((el: HTMLAudioElement) => el.currentTime)).toBeGreaterThan(0);
    await audio.evaluate((el: HTMLAudioElement) => el.pause());
    await panel.getByRole("button", {name:"已校对字幕并试听，确认交付审校"}).click();
    await panel.getByRole("button", {name:"生成交付视频"}).click();
    const downloadButton = panel.getByRole("button", {name:"下载交付包", exact:true});
    await expect(downloadButton).toBeEnabled({timeout:180_000});
    const download = page.waitForEvent("download");
    await downloadButton.click();
    await (await download).saveAs(info.outputPath("delivery.zip"));
    await writeFile(info.outputPath("verification.json"), JSON.stringify({session, mode, sourceStart:3, sourceEnd:20, duration:17,
      route:route.action, afterEdit:route.after_edit?.action, editInstruction:route.edit_instruction,
      language:ctx.language, english:english.map((s: {text:string})=>s.text), dubbingJob:dub.job_id},null,2));
  });
}
