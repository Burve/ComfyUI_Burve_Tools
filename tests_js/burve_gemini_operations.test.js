const test = require("node:test");
const assert = require("node:assert/strict");
const path = require("node:path");
const fs = require("node:fs/promises");

const model = "gemini-nano-banana-3";
async function visibility(selection) {
  const file = path.join(__dirname, "../web/js/burve_gemini_operation_inputs.js");
  const code = await fs.readFile(file);
  const { inactiveInputs } = await import("data:text/javascript;base64," + code.toString("base64"));
  return inactiveInputs({ model, operation: "generate", provider: "aistudio", apiMode: "auto", ...selection });
}

test("upscale omits the prompt, mask, aspect ratio and sampling, and offers its target size", async () => {
  const hidden = await visibility({ operation: "upscale" });
  for (const name of ["mask", "prompt", "model.aspect_ratio", "aspect_ratio_override", "model.resolution", "seed", "temperature", "top_p"]) {
    assert.ok(hidden.has(name), name);
  }
  for (const name of ["source_image", "model.upscale_resolution"]) assert.ok(!hidden.has(name), name);
});

test("custom dimensions replace aspect ratio and follow the SVG size selector", async () => {
  const custom = await visibility({ operation: "svg", resolution: "1K", svgResolution: "custom" });
  assert.ok(custom.has("model.aspect_ratio"));
  assert.ok(!custom.has("model.custom_width"));
  assert.ok(custom.has("model.search_mode"));
  assert.ok(custom.has("previous_interaction"));
  const fixed = await visibility({ operation: "svg", resolution: "custom", svgResolution: "2K" });
  assert.ok(fixed.has("model.custom_width"));
  assert.ok(!fixed.has("model.aspect_ratio"));
});

test("mask and previous result depend on the operation, route and conversation", async () => {
  const edit = await visibility({ operation: "masked_edit", conversationMode: "stateful" });
  assert.ok(!edit.has("mask"));
  assert.ok(!edit.has("previous_interaction"));
  assert.ok(edit.has("system_instructions"));
  const gc = await visibility({ operation: "masked_edit", conversationMode: "stateful", provider: "vertex", apiMode: "generate_content" });
  assert.ok(gc.has("previous_interaction"));
  const auto = await visibility({ operation: "masked_edit", conversationMode: "stateful", provider: "vertex" });
  assert.ok(!auto.has("previous_interaction"));
  assert.ok(!auto.has("conversation_mode"));
  assert.ok(!auto.has("vertex_location_mode"));
  assert.ok(auto.has("output_compression_quality"));
  const jpeg = await visibility({ operation: "generate", provider: "vertex", vertexMime: "image/jpeg" });
  assert.ok(!jpeg.has("output_compression_quality"));
});

test("older models hide unsupported inputs while retaining the legacy seed control", async () => {
  const old = await visibility({ model: "gemini-2.5-flash-image" });
  for (const name of ["mask", "source_image", "input_files", "video", "video_url", "conversation_mode", "previous_interaction"]) {
    assert.ok(old.has(name), name);
  }
  const vertex = await visibility({ model: "gemini-nano-banana-2.1", provider: "vertex" });
  assert.ok(vertex.has("temperature"));
  assert.ok(!vertex.has("seed"));
});
