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
