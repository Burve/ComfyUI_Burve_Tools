// Opt in with an isolated ComfyUI server URL and a disposable Chromium CDP URL.
// The test opens its own tab and never queues a prompt.
const test = require("node:test");
const assert = require("node:assert/strict");
const { mkdtemp, readFile, rm, writeFile } = require("node:fs/promises");
const { tmpdir } = require("node:os");
const { join } = require("node:path");
const { randomUUID } = require("node:crypto");

// Model the old positional widget and socket layouts without loading a user's workflow.
function makeLegacyWorkflow() {
  function node(id, type, fields) {
    return { id, type, pos: [id * 200, 30], size: [400, 400], flags: {}, order: id, mode: 0,
      properties: { "Node name for S&R": type }, ...fields };
  }
  function generator(id, type, modelWidgets, seed) {
    const values = {
      prompt: "", ...modelWidgets, seed, control_after_generate: "randomize",
      system_instructions: "", aspect_ratio_override: "", request_timeout_seconds: 120, retry_attempts: 5,
    };
    return node(id, type, {
      widgets_values: Object.values(values), widgets_values_named: values,
      inputs: [
        { name: "reference_images", type: "IMAGE_LIST", shape: 7, link: null },
        { name: "character_pipe", type: "CHARACTER_GEN_PIPE", shape: 7, link: null },
        { name: "prompt", type: "STRING", widget: { name: "prompt" }, link: id },
      ],
      outputs: [
        { name: "image", type: "IMAGE", links: id === 1 ? [3] : null },
        { name: "thinking_image", type: "IMAGE", links: null },
        { name: "thinking_process", type: "STRING", links: null },
        { name: "system_messages", type: "STRING", links: null },
        { name: "generated_image_pipe", type: "GENERATED_IMAGE_PIPE", links: null },
      ],
    });
  }
  return {
    id: randomUUID(), version: 0.4, revision: 0, last_node_id: 4, last_link_id: 3,
    groups: [], config: {}, extra: {},
    nodes: [
      generator(1, "BurveGoogleImageGen", {
        model: "gemini-3.1-flash-image-preview", "model.aspect_ratio": "4:3", "model.resolution": "4K",
        "model.search_mode": "off", "model.thinking_level": "HIGH", "model.include_thoughts": false,
        "model.output_mime_type": "image/png", "model.prominent_people": "allow",
      }, 1234),
      generator(2, "BurveVertexImageGen", {
        model: "gemini-3-pro-image-preview", "model.aspect_ratio": "16:9", "model.resolution": "2K",
        "model.search_mode": "off",
      }, 5678),
      node(3, "PrimitiveStringMultiline", {
        widgets_values: ["Compatibility test"], outputs: [{ name: "STRING", type: "STRING", links: [1, 2] }],
      }),
      node(4, "PreviewImage", {
        inputs: [{ name: "images", type: "IMAGE", link: 3 }], outputs: [{ name: "images", type: "IMAGE", links: null }],
      }),
    ],
    links: [[1, 3, 0, 1, 2, "STRING"], [2, 3, 0, 2, 2, "STRING"], [3, 1, 0, 4, 0, "IMAGE"]],
  };
}

async function exerciseWorkflow(priorWorkflow, reopenSaved) {
  const waitUntil = async (check) => {
    for (let attempt = 0; attempt < 300; ++attempt) {
      if (check()) return;
      await new Promise((resolve) => setTimeout(resolve, 100));
    }
    throw Error("ComfyUI did not register the test node types");
  };
  await waitUntil(() => globalThis.app?.graph && globalThis.LiteGraph?.registered_node_types.BurveGeminiAsset);
  const { app } = await import("/scripts/app.js");
  const checks = [];
  function verify(label, valid) {
    if (!valid) throw Error(label + " (passed: " + checks.join(", ") + ")");
    checks.push(label);
  }
  const widget = (node, name) => node.widgets.find((item) => item.name === name);
  const set = (node, name, value) => {
    const item = widget(node, name);
    if (!item) throw Error("Missing widget " + name);
    item.value = value;
    item.callback?.call(item, value);
  };
  const add = (name) => {
    const node = LiteGraph.createNode(name);
    app.graph.add(node);
    return node;
  };
  const reopen = async (data) => {
    await app.loadGraphData(JSON.parse(JSON.stringify(data)));
    await Promise.resolve();
  };
  const get = (id) => app.graph.getNodeById(id);
  const wire = (node, name) => {
    const slot = node.findInputSlot(name);
    return slot < 0 ? null : node.getInputLink(slot);
  };
  const from = (link, source, slot) => link && String(link.origin_id) === String(source.id) && link.origin_slot === slot;
  const link = (source, slot, node, input) => {
    source.connect(slot, node, node.findInputSlot(input));
    verify("connected " + input + " on " + node.id, from(wire(node, input), source, slot));
  };

  await reopen(priorWorkflow);
  const model = "gemini-nano-banana-3";
  if (!reopenSaved) {
    // Older ComfyUI versions persisted only the positional widget array.
    const positional = structuredClone(priorWorkflow);
    for (const n of positional.nodes) delete n.widgets_values_named;
    await reopen(positional);
    const [google, vertex, textSource, preview] = priorWorkflow.nodes.map((n) => get(n.id));
    verify("preview selection", widget(google, "model").value === "gemini-3.1-flash-image-preview");
    verify("old Google resolution", widget(google, "model.resolution").value === "4K");
    verify("old Google aspect ratio", widget(google, "model.aspect_ratio").value === "4:3");
    verify("retired IDs hidden from menu", !widget(google, "model").options.values.includes("gemini-3.1-flash-image-preview"));
    verify("old resolution", widget(vertex, "model.resolution").value === "2K");
    verify("old aspect ratio", widget(vertex, "model.aspect_ratio").value === "16:9");
    verify("old Google seed", widget(google, "seed").value === 1234);
    verify("old Vertex seed", widget(vertex, "seed").value === 5678);
    verify("old Google prompt wire", from(wire(google, "prompt"), textSource, 0));
    verify("old Vertex prompt wire", from(wire(vertex, "prompt"), textSource, 0));
    verify("old image output", from(wire(preview, "images"), google, 0));

    set(vertex, "vertex_output_mime_type", "image/webp");
    set(vertex, "model", model);
    verify("Vertex excludes unsupported legacy MIME", widget(vertex, "vertex_output_mime_type").value === "default");
    set(vertex, "model.operation", "upscale");
    verify("Vertex auto offers stateful conversation", !widget(vertex, "conversation_mode").hidden);
    set(vertex, "conversation_mode", "stateful");
    verify("Vertex auto offers prior result", vertex.findInputSlot("previous_interaction") >= 0);
    set(vertex, "api_mode", "generate_content");
    verify("explicit GenerateContent hides prior result", vertex.findInputSlot("previous_interaction") < 0);
    set(vertex, "model", "gemini-3-pro-image");
    verify("restored legacy MIME", widget(vertex, "vertex_output_mime_type").value === "image/webp");
    const generatorId = google.id;
    const generator = google;
    const image = add("EmptyImage"), mask = add("SolidMask");
    const first = add("BurveGeminiAsset"), second = add("BurveGeminiAsset");
    const oldSeed = add("PrimitiveInt");
    link(oldSeed, 0, generator, "seed");
    set(second, "layer_index", 1);
    await Promise.resolve();
    set(generator, "control_after_generate", "increment");
    set(generator, "model", model);
    set(generator, "api_mode", "generate_content");
    verify("AI Studio GenerateContent menu excludes lossless map operations", !widget(generator, "model.operation").options.values.includes("depth"));
    set(generator, "api_mode", "auto");
    verify("AI Studio auto offers map operations", widget(generator, "model.operation").options.values.includes("depth"));
    set(generator, "model.operation", "masked_edit");
    set(generator, "prompt", "Keep this edit prompt in the workflow");
    link(image, 0, generator, "source_image");
    link(mask, 0, generator, "mask");
    link(generator, 4, first, "generated_image_pipe");
    link(generator, 4, second, "generated_image_pipe");
    set(generator, "model.operation", "upscale");
    verify("upscale hides mask socket", generator.findInputSlot("mask") < 0);
    verify("upscale hides prompt widget", widget(generator, "prompt").hidden);
    const snapshot = await app.graphToPrompt();
    const inputs = snapshot.output[generatorId].inputs;
    verify("inactive mask omitted from executable graph", !("mask" in inputs));
    verify("inactive prompt wire omitted", !Array.isArray(inputs.prompt));
    verify("upscale sends a valid empty prompt and a seed", inputs.prompt === "" && Number.isFinite(inputs.seed));
    verify("active source retained", String(inputs.source_image[0]) === String(image.id));
    const control = widget(generator, "control_after_generate");
    verify("generation ID visible", !widget(generator, "seed").hidden && widget(generator, "seed").label === "generation ID (local)");
    verify("native queue callback exists", typeof control.afterQueued === "function");
    for (const w of generator.widgets) w.afterQueued?.({ isPartialExecution: false });
    set(second, "layer_index", 2);
    for (const w of generator.widgets) w.beforeQueued?.({ isPartialExecution: false });
    const secondRun = await app.graphToPrompt();
    verify("helper selection leaves generation cache inputs unchanged",
      JSON.stringify(secondRun.output[generatorId].inputs) === JSON.stringify(inputs));
    set(generator, "seed", inputs.seed + 1);
    verify("manual generation ID changes cache key", (await app.graphToPrompt()).output[generatorId].inputs.seed === inputs.seed + 1);
    return snapshot.workflow;
  }

  const findNodes = (type) => priorWorkflow.nodes.filter((n) => n.type === type).map((n) => get(n.id));
  const [image] = findNodes("EmptyImage"), [mask] = findNodes("SolidMask"), [textSource] = findNodes("PrimitiveStringMultiline");
  const [first, second] = findNodes("BurveGeminiAsset");
  let [generator] = findNodes("BurveGoogleImageGen");
  const generatorId = generator.id;
  verify("reopened operation", widget(generator, "model.operation").value === "upscale");
  verify("reopened source", from(wire(generator, "source_image"), image, 0));
  verify("both helper branches reopened", [first, second].every((n) => from(wire(get(n.id), "generated_image_pipe"), generator, 4)));
  verify("distinct layer selections", widget(get(second.id), "layer_index").value === 1);
  set(generator, "model.operation", "masked_edit");
  verify("mask restored after reopening", from(wire(generator, "mask"), mask, 0));
  verify("prompt restored after reopening", from(wire(generator, "prompt"), textSource, 0));
  set(generator, "model.operation", "generate");
  set(generator, "model.resolution", "custom");
  const width = add("PrimitiveInt");
  link(width, 0, generator, "model.custom_width");
  set(generator, "model", "gemini-3-pro-image");
  verify("old seed policy restored", widget(generator, "control_after_generate").value === "increment");
  verify("old seed wire restored", from(wire(generator, "seed"), findNodes("PrimitiveInt")[0], 0));
  verify("legacy selection hides mask and source", ["mask", "source_image"].every((n) => generator.findInputSlot(n) < 0));
  await reopen((await app.graphToPrompt()).workflow);
  generator = get(generatorId);
  set(generator, "model", model);
  set(generator, "model.resolution", "custom");
  verify("nested model input restored", from(wire(generator, "model.custom_width"), width, 0));
  set(generator, "model.operation", "masked_edit");
  verify("source restored after model switch and reopen", from(wire(generator, "source_image"), image, 0));
  verify("mask restored after model switch and reopen", from(wire(generator, "mask"), mask, 0));
  set(generator, "model.operation", "upscale");
  app.graph.remove(get(mask.id));
  await reopen((await app.graphToPrompt()).workflow);
  generator = get(generatorId);
  set(generator, "model.operation", "masked_edit");
  verify("deleted source stays disconnected", !wire(generator, "mask"));
  verify("unrelated source remains connected", from(wire(generator, "source_image"), image, 0));
  return checks;
}

const { COMFY_TEST_URL: origin, COMFY_TEST_CDP: debuggerUrl } = process.env;
async function useFreshTab(workflow, reopenSaved) {
  const tab = await (await fetch(debuggerUrl + "/json/new?" + encodeURIComponent(origin), { method: "PUT" })).json();
  const socket = new WebSocket(tab.webSocketDebuggerUrl);
  try {
    await new Promise((resolve, reject) => {
      socket.onopen = resolve;
      socket.onerror = reject;
    });
    const evaluate = (expression) => new Promise((resolve, reject) => {
      socket.onmessage = ({ data }) => {
        const reply = JSON.parse(data);
        if (reply.id !== 1) return;
        if (reply.error || reply.result.exceptionDetails) {
          reject(Error(reply.error?.message ?? reply.result.exceptionDetails.exception?.description));
        } else resolve(reply.result.result.value);
      };
      socket.send(JSON.stringify({ id: 1, method: "Runtime.evaluate", params: {
        expression, awaitPromise: true, returnByValue: true,
      } }));
    });
    // Wait for the new tab to commit its navigation before importing from it.
    for (let i = 0; i < 100 && !(await evaluate("location.origin === " + JSON.stringify(new URL(origin).origin))); ++i) {
      await new Promise((resolve) => setTimeout(resolve, 100));
    }
    return await evaluate("(" + exerciseWorkflow.toString() + ")(" + JSON.stringify(workflow) + "," + reopenSaved + ")");
  } finally {
    socket.close();
    await fetch(debuggerUrl + "/json/close/" + tab.id);
  }
}

test("ComfyUI workflow serialization and inactive links", { skip: !origin || !debuggerUrl, timeout: 90000 }, async (t) => {
  const dir = await mkdtemp(join(tmpdir(), "burve-workflow-"));
  t.after(() => rm(dir, { recursive: true, force: true }));
  const file = join(dir, "upscale.json");
  const saved = await useFreshTab(makeLegacyWorkflow(), false);
  await writeFile(file, JSON.stringify(saved));
  const checks = await useFreshTab(JSON.parse(await readFile(file, "utf8")), true);
  assert.ok(checks.includes("deleted source stays disconnected"));
});
