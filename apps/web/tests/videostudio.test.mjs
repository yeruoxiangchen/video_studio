import assert from "node:assert/strict";
import { readFile } from "node:fs/promises";
import test from "node:test";
import ts from "typescript";

test("the trace shows actual videostudio calls in execution order", async () => {
  const source = await readFile(new URL("../src/camcatApi.ts", import.meta.url), "utf8");
  const { outputText } = ts.transpileModule(source, {
    compilerOptions: { module: ts.ModuleKind.ESNext, target: ts.ScriptTarget.ES2020 },
  });
  const { mapAgenticRunToWorkspace } = await import(
    `data:text/javascript;base64,${Buffer.from(outputText).toString("base64")}`
  );
  const { trace, review } = mapAgenticRunToWorkspace({
    node_trace: [
      { node_name: "videostudio", mcp_calls: [{ tool: "get_timeline" }, { tool: "cut_clip" }] },
      { node_name: "validate_project" },
      { node_name: "review_cut", cut_review: { summary: "第2个镜头重复" },
        mcp_calls: [{tool: "render_preview"}, {tool: "inspect_video"}] },
      { node_name: "persistence", status: "failed", mcp_calls: [{ tool: "render_video" }] },
    ],
  });
  assert.deepEqual(trace.map(t => t.name), [
    "videostudio · get_timeline → cut_clip", "validate_project",
    "videostudio · render_preview → inspect_video", "videostudio · render_video"
  ]);
  assert.equal(trace[3].status, "failed");
  assert.equal(review.summary, "第2个镜头重复");
});

test("frame controls preserve inclusive single frames and optional motion endpoints", async () => {
  const source = await readFile(new URL("../src/frameEffects.ts", import.meta.url), "utf8");
  const { outputText } = ts.transpileModule(source, {
    compilerOptions: { module: ts.ModuleKind.ESNext, target: ts.ScriptTarget.ES2020 },
  });
  const { scopeFields, readScope, frameEffects } = await import(
    `data:text/javascript;base64,${Buffer.from(outputText).toString("base64")}`
  );
  assert.equal(readScope({tool: "grade", first_frame: 8, last_frame: null}), "single");
  assert.deepEqual(scopeFields("single").map(f => f[0]), ["first_frame"]);
  assert.equal(readScope({tool: "invert", first_frame: 1, last_frame: 9}), "frames");
  assert.equal(readScope({tool: "mirror", start_s: 0, end_s: 2}), "seconds");
  assert.equal(readScope({tool: "mono", start_s: null}), "all");
  assert.deepEqual(scopeFields("all"), []);
  assert.equal(frameEffects.mosaic[1].find(f => f[0] === "to_x")[2], null);
  for (const tool of ["track_matte", "track_pop", "track_focus", "track_blur", "track_mosaic"]) {
    const fields = frameEffects[tool][1].map(f => f[0]);
    for (const key of ["target", "x", "y", "w", "h"]) assert.ok(fields.includes(key));
    assert.ok(!fields.includes("to_x"));
  }
  assert.ok(frameEffects.blur[1].some(f => f[0] === "target_detail"));
  assert.ok(frameEffects.grade[1].some(f => f[0] === "target_luma"));
  for (const tool of ["pip", "chroma_key", "background_replace", "speed", "audio_gain"]) {
    assert.equal(frameEffects[tool][1][0][0], "shot");
  }
});
