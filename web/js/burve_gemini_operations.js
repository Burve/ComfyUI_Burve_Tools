import { app } from "../../../scripts/app.js";
import { inactiveInputs, NANO_BANANA_3, supportsOperation } from "./burve_gemini_operation_inputs.js";

const NODES = new Set(["BurveGoogleImageGen", "BurveVertexImageGen"]);
const SELECTORS = new Set(["model", "model.operation", "model.resolution", "model.svg_resolution", "api_mode", "conversation_mode", "vertex_output_mime_type"]);
const WIRE_PROPERTY = "burve_inactive_inputs";
const LEGACY_VERTEX_MIME = "burve_legacy_vertex_mime";
const LEGACY_SEED_POLICY = "burve_legacy_seed_policy";
const RETIRED_MODELS = new Set(["gemini-3.1-flash-image-preview", "gemini-3-pro-image-preview"]);

function install(node) {
  const provider = node.comfyClass === "BurveVertexImageGen" ? "vertex" : "aistudio";
  const sockets = new Map(node.inputs.filter((input) => !input.widget).map((input) => [
    input.name, { name: input.name, type: input.type, shape: input.shape, label: input.label },
  ]));
  const wrapped = new WeakSet();
  const hiddenWidgets = new WeakMap();
  const menus = new WeakMap();
  const seed = node.widgets.find((item) => item.name === "seed");
  const seedLabel = seed?.label;
  const seedTooltip = seed?.tooltip;
  let hidden = new Set();
  let configured = false;
  const prompt = node.widgets.find((item) => item.name === "prompt");
  if (prompt) {
    const serialize = prompt.serializeValue;
    prompt.serializeValue = function (...args) {
      if (hidden.has("prompt")) return "";
      return serialize ? serialize.apply(this, args) : this.value;
    };
  }
  function filterMenu(widget, predicate) {
    if (!Array.isArray(widget?.options?.values)) return;
    if (!menus.has(widget)) menus.set(widget, [...widget.options.values]);
    const values = menus.get(widget).filter(predicate);
    if (values.join() !== widget.options.values.join()) widget.options.values = values;
  }
  function remember(name, link) {
    const source = node.graph?.getNodeById(link.origin_id);
    const subgraphInput = node.graph?.inputNode?.id === link.origin_id
      ? node.graph.inputs[link.origin_slot] : null;
    const output = subgraphInput ?? source?.outputs[link.origin_slot];
    if (!output) return;
    node.properties[WIRE_PROPERTY] = {
      ...node.properties[WIRE_PROPERTY],
      [name]: { node: link.origin_id, slot: link.origin_slot, name: output.name, type: output.type },
    };
  }
  function restore(hidden) {
    const saved = node.properties[WIRE_PROPERTY];
    if (!saved || !node.graph) return;
    const remaining = { ...saved };
    for (const [name, endpoint] of Object.entries(saved)) {
      const slot = node.findInputSlot(name);
      if (hidden.has(name) || slot < 0) continue;
      const source = node.graph.getNodeById(endpoint?.node);
      const subgraphInput = node.graph.inputNode && node.graph.inputNode.id === endpoint?.node
        ? node.graph.inputs[endpoint.slot] : null;
      const output = subgraphInput ?? source?.outputs[endpoint?.slot];
      if (!node.getInputLink(slot) && output && output.name === endpoint.name && output.type === endpoint.type) {
        if (subgraphInput) subgraphInput.connect(node.inputs[slot], node);
        else source.connect(endpoint.slot, node, slot);
      }
      delete remaining[name];
    }
    if (Object.keys(remaining).length < Object.keys(saved).length) {
      if (Object.keys(remaining).length) node.properties[WIRE_PROPERTY] = remaining;
      else delete node.properties[WIRE_PROPERTY];
    }
  }
  function refresh(refit = false) {
    const widgets = new Map(node.widgets.map((w) => [w.name, w]));
    const model = widgets.get("model")?.value;
    const operation = widgets.get("model.operation")?.value ?? "generate";
    const apiMode = widgets.get("api_mode")?.value ?? "auto";
    const localId = model === NANO_BANANA_3;
    const control = widgets.get("control_after_generate");
    if (seed && control) {
      if (localId) {
        node.properties[LEGACY_SEED_POLICY] ??= control.value;
        control.value = "fixed";
        seed.label = "generation ID (local)";
        seed.tooltip = "Change this number to request a new generation in ComfyUI.";
      } else if (Object.hasOwn(node.properties, LEGACY_SEED_POLICY)) {
        control.value = node.properties[LEGACY_SEED_POLICY];
        delete node.properties[LEGACY_SEED_POLICY];
        seed.label = seedLabel;
        seed.tooltip = seedTooltip;
      }
      filterMenu(control, (policy) => !localId || policy === "fixed");
    }
    hidden = inactiveInputs({
      model, operation, provider, apiMode, conversationMode: widgets.get("conversation_mode")?.value,
      resolution: widgets.get("model.resolution")?.value, svgResolution: widgets.get("model.svg_resolution")?.value,
      vertexMime: widgets.get("vertex_output_mime_type")?.value,
    });
    for (const widget of widgets.values()) {
      if (SELECTORS.has(widget.name) && !wrapped.has(widget)) {
        const callback = widget.callback;
        widget.callback = function (...args) {
          const result = callback?.apply(this, args);
          refresh(true);
          return result;
        };
        wrapped.add(widget);
      }
      // The seed socket is inactive on NB3. Its numeric widget supplies an
      // editable local cache key, independently of any older model's seed wire.
      const hideWidget = hidden.has(widget.name) && !(localId && widget === seed);
      if (hideWidget && !hiddenWidgets.has(widget)) {
        hiddenWidgets.set(widget, widget.options.serialize);
        widget.hidden = true;
        // Comfy validates the required model fields, prompt and seed even for
        // operations that omit their values when building the provider request.
        if (!widget.name.startsWith("model.") && !["seed", "prompt"].includes(widget.name)) {
          widget.options.serialize = false;
        }
      } else if (!hideWidget && hiddenWidgets.has(widget)) {
        widget.hidden = false;
        widget.options.serialize = hiddenWidgets.get(widget);
        hiddenWidgets.delete(widget);
      }
    }
    // Keep retired IDs in the DynamicCombo schema so Comfy restores their
    // widgets and validates their links, while offering stable IDs for new use.
    filterMenu(widgets.get("model"), (id) => !RETIRED_MODELS.has(id));
    filterMenu(widgets.get("model.operation"), (op) => supportsOperation(provider, apiMode, op));
    filterMenu(widgets.get("api_mode"), (mode) => model !== NANO_BANANA_3 || supportsOperation(provider, mode, operation));
    const vertexMime = widgets.get("vertex_output_mime_type");
    if (vertexMime) {
      filterMenu(vertexMime, (mime) => model !== NANO_BANANA_3 || ["default", "image/png", "image/jpeg"].includes(mime));
      if (!vertexMime.options.values.includes(vertexMime.value)) {
        node.properties[LEGACY_VERTEX_MIME] = vertexMime.value;
        vertexMime.value = "default";
      } else if (model !== NANO_BANANA_3 && node.properties[LEGACY_VERTEX_MIME]) {
        vertexMime.value = node.properties[LEGACY_VERTEX_MIME];
        delete node.properties[LEGACY_VERTEX_MIME];
      }
    }

    // Widget-backed inputs keep their positions and values for ComfyUI's workflow
    // serializer. Pure sockets need removal to hide them in both canvas renderers.
    for (let slot = node.inputs.length - 1; slot >= 0; --slot) {
      const input = node.inputs[slot];
      if (!hidden.has(input.name)) continue;
      const link = node.graph && node.getInputLink(slot);
      if (link) {
        remember(input.name, link);
        node.disconnectInput(slot);
      }
      if (sockets.has(input.name)) node.removeInput(slot);
    }
    for (const [name, socket] of sockets) {
      if (!hidden.has(name) && node.findInputSlot(name) < 0) node.addInput(name, socket.type, socket);
    }
    restore(hidden);
    if (refit) node.setSize([node.size[0], node.computeSize()[1]]);
    node.setDirtyCanvas(true, true);
  }

  const configure = node.configure;
  node.configure = function (data, ...args) {
    configured = true;
    // The preview-era Pro schema placed seed immediately after search_mode.
    // Insert the later MIME default before Comfy restores positional values.
    const values = data.widgets_values;
    if (!data.widgets_values_named && Array.isArray(values) &&
        values[1] === "gemini-3-pro-image-preview" && typeof values[5] === "number") {
      data.widgets_values = [...values.slice(0, 5), "default", ...values.slice(5)];
    }
    // Comfy merges slots by name, but graph links refer to their saved indexes.
    // Start its merge in workflow order, including a different model's sockets.
    if (Array.isArray(data.inputs)) {
      const current = new Map(this.inputs.map((i) => [i.name, i]));
      const saved = data.inputs.map((i) => {
        const slot = current.get(i.name) ?? i;
        current.delete(i.name);
        return slot;
      });
      this.inputs = [...saved, ...[...current.values()].filter((i) => !i.name.startsWith("model."))];
    }
    const result = configure.call(this, data, ...args);
    // Links may still be under construction while Comfy configures other nodes.
    queueMicrotask(refresh);
    return result;
  };
  const changed = node.onConnectionsChange;
  const connectInput = node.onConnectInput;
  node.onConnectInput = function (index, ...args) {
    if (hidden.has(this.inputs[index]?.name)) return false;
    return connectInput?.call(this, index, ...args) ?? true;
  };
  node.onConnectionsChange = function (side, index, connected, link, input) {
    const result = changed?.apply(this, arguments);
    // Native DynamicCombo already removed this slot. A manual disconnect leaves
    // it present and must stay disconnected when the user changes models.
    if (side === 1 && !connected && link && input?.name?.startsWith("model.") &&
        this.findInputSlot(input.name) < 0 && !app.configuringGraph) {
      remember(input.name, link);
    }
    return result;
  };
  queueMicrotask(() => refresh(!configured));
}

app.registerExtension({
  name: "burve.gemini.operations",
  nodeCreated(node) {
    if (NODES.has(node.comfyClass)) install(node);
  },
});
