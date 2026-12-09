"""Operation-specific image constraints for Gemini Nano Banana 3."""
from __future__ import annotations

import io

import numpy as np
import torch
from PIL import Image


MODEL_ID = "gemini-nano-banana-3"
OPERATIONS = ("generate", "masked_edit", "upscale", "cutout", "layers", "svg",
              "segmentation", "depth", "normals")
NEEDS_PNG_FORMAT = {"layers", "segmentation", "depth", "normals"}
HAS_REFERENCES = {"generate", "masked_edit", "svg"}
HAS_HISTORY = {"generate", "masked_edit", "upscale"}

_INSTRUCTIONS = {
    "cutout": "Extract the requested subjects as an isolated transparent RGBA cutout. "
              "Keep original colors and soft edge alpha. If unspecified, extract the main subject.",
    "layers": "Decompose the source into separate full-canvas aligned PNGs in stacking order. "
              "Return the opaque inpainted background plate first, then each requested foreground "
              "object as a separate transparent RGBA layer, back to front.",
    "svg": "Create a self-contained editable layered SVG with named groups, movable objects, "
           "an inpainted background and live editable text.",
    "segmentation": "Make a pixel-aligned instance segmentation map. Assign each requested object "
                    "instance a distinct flat RGB color. Keep the background black and omit "
                    "labels, outlines, shading, legends and textures.",
    "depth": "Estimate a pixel-aligned metric depth map. Interpolate these RGB color anchors by "
             "scene depth in meters: 0 black, 0.38 dark red, 0.80 red, 1.28 orange, 1.83 yellow, "
             "2.47 yellow-green, 3.23 green, 4.14 aquamarine, 5.28 cyan, 6.73 sky blue, "
             "8.71 blue, 11.6 violet, 16.5 magenta, 27.4 pink, 50 pale pink, infinity white. "
             "Remove all text, lighting and original colors.",
    "normals": "Produce a pixel-aligned camera-space surface normal map. Axes point right (+x), "
               "up (+y), and toward the viewer (+z). Encode RGB = 255 * "
               "((1 - nx)/2, (1 + ny)/2, (1 + nz)/2). Exclude lighting, albedo and text.",
}


def operation_prompt(operation, prompt):
    if operation == "upscale":
        return ""
    prompt = str(prompt or "").strip()
    if operation in {"generate", "masked_edit", "svg"} and not prompt:
        raise ValueError(f"{operation} requires a prompt.")
    return "\n".join(filter(None, (_INSTRUCTIONS.get(operation), prompt)))


def selected_size(values):
    operation = values["operation"]
    if operation == "masked_edit":
        return None
    if operation == "upscale":
        return values["upscale_resolution"]
    if operation == "svg":
        return values["svg_resolution"]
    return values["resolution"]


def uses_aspect_ratio(values):
    return values["operation"] in {"generate", "svg"} and selected_size(values) != "custom"


def _validate_canvas(width, height):
    if not (width > 0 and height > 0 and 512**2 <= width * height <= 2048**2
            and max(width, height) <= 8 * min(width, height)):
        raise ValueError("Image dimensions must have 512² to 2048² pixels in total "
                         "and an aspect ratio between 1:8 and 8:1.")


def image_options(values, provider, route, vertex_mime, quality, person, prominent):
    """Return GenerateContent image config or Interactions image response format fields."""
    operation = values["operation"]
    size = selected_size(values)
    if size == "custom":
        width, height = values["custom_width"], values["custom_height"]
        _validate_canvas(width, height)
        size = f"{width}x{height}"
    options = {}
    if size is not None:
        options["image_size"] = size
    if uses_aspect_ratio(values) and values["aspect_ratio"] != "auto":
        options["aspect_ratio"] = values["aspect_ratio"]
    mime = "default"
    if operation == "generate":
        if provider == "vertex":
            mime = vertex_mime
        elif route == "interactions":
            mime = values["output_mime_type"]
    if mime not in {"default", "image/png", "image/jpeg"}:
        raise ValueError(f"{MODEL_ID} supports PNG and JPEG, not {mime}.")
    background = values["background"] if operation == "generate" else "auto"
    if operation == "cutout":
        background = "transparent"
    if background == "transparent" and mime == "image/jpeg":
        raise ValueError("A transparent background requires PNG. Select default or image/png.")
    if background != "auto":
        options["background"] = background.upper() if route == "generate_content" else background
    if operation in NEEDS_PNG_FORMAT or operation == "cutout":
        mime = "image/png"
    if route == "generate_content" and provider == "aistudio":
        # This SDK converter explicitly rejects both output_mime_type and image_output_options.
        if operation in NEEDS_PNG_FORMAT:
            raise ValueError(f"Select the Interactions API for {operation} on AI Studio "
                             "to request lossless PNG output.")
    elif mime != "default":
        options["output_mime_type" if route == "generate_content" else "mime_type"] = mime
        if operation == "generate" and mime == "image/jpeg" and provider == "vertex" and route == "generate_content":
            options["output_compression_quality"] = quality
    if route == "generate_content" and operation in {"upscale", "svg"}:
        options["task"] = "UPSCALE" if operation == "upscale" else "SVG_LAYERING"
    if route == "generate_content" and provider == "vertex" and operation == "generate":
        if person != "default":
            options["person_generation"] = person
        if prominent != "default":
            options["prominent_people"] = f"{prominent.upper()}_PROMINENT_PEOPLE"
    return options


def _mask_png(mask, width, height):
    if not isinstance(mask, torch.Tensor):
        raise ValueError("Masked edit requires a MASK input.")
    if mask.ndim == 3 and mask.shape[0] == 1:
        mask = mask[0]
    if mask.ndim != 2 or tuple(mask.shape) != (height, width):
        raise ValueError("Masked edit needs one mask matching the source image dimensions.")
    pixels = mask.detach().cpu().numpy()
    if not np.isfinite(pixels).all():
        raise ValueError("The mask contains invalid values.")
    binary = pixels >= 0.5
    if not binary.any():
        raise ValueError("The mask must contain at least one white editable pixel.")
    stream = io.BytesIO()
    Image.fromarray(binary.astype(np.uint8) * 255).save(stream, format="PNG")
    return stream.getvalue()


def source_parts(values, source, mask, references, previous_id):
    op = values["operation"]
    if source is None:
        if op in {"generate", "svg"} or (op == "upscale" and previous_id):
            return references
        raise ValueError(f"{op} requires a source_image.")
    if (not isinstance(source, torch.Tensor) or source.ndim != 4
            or source.shape[-1] not in {3, 4} or source.shape[0] < 1):
        raise ValueError("source_image must be a nonempty RGB or RGBA IMAGE batch.")
    count, height, width, channels = source.shape
    if op != "upscale" and count != 1:
        raise ValueError(f"{op} expects one source image.")
    if count + len(references) + int(op == "masked_edit") > 14:
        raise ValueError("At most 14 input images are supported per turn, including the mask.")
    if op == "upscale":
        if (min(width, height) < 16 or max(width, height) > 16384 or width * height > 8192**2
                or max(width, height) > 8 * min(width, height)):
            raise ValueError("Upscale inputs require a short side of at least 16, a long side "
                             "up to 16384, at most 67.1 MP, and an aspect ratio within 1:8 to 8:1.")
        patches = ((width + 31) // 32) * ((height + 31) // 32)
        if values["upscale_resolution"] == "8K" and patches <= 2048 and max(width, height) < 4096:
            raise ValueError("8K upscale requires a 2K-class source. Upscale to 2K first.")
    items = [{"image": frame.unsqueeze(0)} for frame in source]
    if op == "masked_edit":
        _validate_canvas(width, height)
        if channels == 4 and not torch.all(source[..., 3] == 1).item():
            raise ValueError("Masked edit requires a fully opaque source image.")
        items[0]["reference_type"] = "base_image"
        items.append({"png": _mask_png(mask, width, height), "reference_type": "mask"})
    return tuple(items) + references
