export const NANO_BANANA_3 = "gemini-nano-banana-3";
const PNG_OPERATIONS = new Set(["layers", "segmentation", "depth", "normals"]);

export function supportsOperation(provider, apiMode, operation) {
  return provider !== "aistudio" || apiMode !== "generate_content" || !PNG_OPERATIONS.has(operation);
}

export function inactiveInputs({ model, operation, provider, apiMode, conversationMode, resolution, svgResolution, vertexMime }) {
  const hidden = new Set();
  const hideUnless = (condition, ...names) => {
    if (!condition) for (const name of names) hidden.add(name);
  };
  if (model !== NANO_BANANA_3) {
    hidden.add("source_image");
    hidden.add("mask");
    const stable = model?.replace(/-preview$/, "");
    const lite = stable === "gemini-3.1-flash-lite-image";
    const legacy = stable === "gemini-2.5-flash-image";
    const vertex21 = provider === "vertex" && stable === "gemini-nano-banana-2.1";
    const interactions = !(legacy || lite || vertex21);
    const canContinue = interactions && (apiMode === "interactions" || (apiMode === "auto" && provider === "aistudio"));
    hideUnless(!legacy, "input_files");
    hideUnless(!legacy && !lite && stable !== "gemini-3-pro-image", "video", "video_url");
    hideUnless(interactions, "api_mode");
    hideUnless(canContinue, "conversation_mode");
    hideUnless(canContinue && conversationMode === "stateful", "previous_interaction");
    // Older workflows use the seed control to rerun a node even on Vertex 2.1.
    hideUnless(!vertex21, "temperature", "top_p");
    return hidden;
  }

  const generate = operation === "generate";
  const edit = operation === "masked_edit";
  const upscale = operation === "upscale";
  const svg = operation === "svg";
  const custom = !edit && !upscale && (svg ? svgResolution : resolution) === "custom";
  const interactions = apiMode === "interactions" ||
    (apiMode === "auto" && (provider === "aistudio" || conversationMode === "stateful"));
  const conversation = apiMode !== "generate_content" && (generate || edit || upscale);
  for (const name of ["seed", "control_after_generate", "temperature", "top_p"]) hidden.add(name);
  hideUnless(edit, "mask");
  hideUnless(!upscale, "prompt", "response_mode", "model.thinking_level", "model.include_thoughts");
  hideUnless(generate || edit || svg, "reference_images", "reference_pack");
  hideUnless(generate, "system_instructions", "character_pipe", "input_files", "video", "video_url",
    "model.background", "model.search_mode", "person_generation", "prominent_people",
    "vertex_output_mime_type");
  hideUnless(generate && provider === "vertex" && !interactions && vertexMime === "image/jpeg", "output_compression_quality");
  hideUnless(generate && provider === "aistudio" && interactions, "model.output_mime_type");
  hideUnless((generate || svg) && !custom, "model.aspect_ratio", "aspect_ratio_override");
  hideUnless(custom, "model.custom_width", "model.custom_height");
  hideUnless(!svg && !upscale && !edit, "model.resolution");
  hideUnless(svg, "model.svg_resolution");
  hideUnless(upscale, "model.upscale_resolution");
  hideUnless(conversation, "conversation_mode");
  hideUnless(conversation && conversationMode === "stateful", "previous_interaction");
  return hidden;
}
