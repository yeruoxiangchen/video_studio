import assert from "node:assert/strict";
import { readFile } from "node:fs/promises";
import test from "node:test";
import ts from "typescript";

test("voice-led edits send media in reference order without an empty music file", async () => {
  const src = await readFile(new URL("../src/narrated.ts", import.meta.url), "utf8");
  const result = ts.transpileModule(src, { compilerOptions: {module: ts.ModuleKind.ESNext} });
  const { decisionText, reelRequest, stageName } = await import("data:text/javascript;base64," + Buffer.from(result.outputText).toString("base64"));
  const form = new FormData();
  form.set("versions", "2");
  form.set("brief", "Tea");
  form.set("voice", new Blob(["speech"]), "read.wav");
  form.append("pictures", new Blob(["first"]), "cup.jpg");
  form.append("pictures", new Blob(["second"]), "steam.mp4");
  form.set("music", new Blob([]), "");
  form.set("duration", "");
  const req = reelRequest(form);
  assert.deepEqual(req.getAll("pictures").map(item => item.name), ["cup.jpg", "steam.mp4"]);
  assert.equal(req.has("music"), false);
  assert.equal(req.has("duration"), false);
  assert.equal(req.get("versions"), "2");
  assert.equal(decisionText({edit_count: 1}), "");
  assert.match(decisionText({edit_count: 2, selected_edit: "flow", preferred_in: ["rhythm"]}), /2 版.*连贯剪辑.*节奏/);
  assert.match(stageName(.50), /方案/);
  assert.match(stageName(.55), /预览/);
  assert.match(stageName(.62), /比较/);
  assert.match(stageName(.75), /审片/);
});
