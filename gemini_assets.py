"""Local access to the original files returned by Gemini image generation."""

import io
import re
from urllib.parse import quote, urlsplit
from xml.dom import XMLNS_NAMESPACE, minidom
from xml.parsers.expat import ExpatError

import numpy as np
import torch
from PIL import Image


ASSET_MODES = ("layer", "segmentation", "depth", "normals")
SVG_MIME_TYPE = "image/svg+xml"
ASSET_EXTENSIONS = {
    SVG_MIME_TYPE: "svg",
    "image/png": "png",
    "image/jpeg": "jpg",
    "image/webp": "webp",
    "image/heic": "heic",
    "image/heif": "heif",
}


def save_illustrator_svg_copy(svg_bytes, path):
    """Write an SVG copy using XLink for references that Illustrator imports."""
    svg_ns = "http://www.w3.org/2000/svg"
    xlink_ns = "http://www.w3.org/1999/xlink"
    try:
        document = minidom.parseString(svg_bytes)
    except (ExpatError, LookupError) as error:
        raise ValueError(f"Could not read the SVG XML: {error}") from error

    with document:
        root = document.documentElement
        if root.localName != "svg" or root.namespaceURI not in (svg_ns, None):
            raise ValueError("The file does not have an SVG root element.")
        elements = document.getElementsByTagName("*")
        links = [el for el in elements if el.namespaceURI == root.namespaceURI and el.hasAttribute("href")]
        if links:
            # Preserve any foreign namespace that already uses the preferred prefix.
            prefix = "xlink"
            while any(el.hasAttribute("xmlns:" + prefix) and el.getAttribute("xmlns:" + prefix) != xlink_ns
                      for el in elements):
                prefix += "_"
            root.setAttributeNS(XMLNS_NAMESPACE, "xmlns:" + prefix, xlink_ns)
            for el in links:
                # SVG 2 gives the unqualified href priority when both are present.
                value = el.getAttribute("href")
                el.removeAttribute("href")
                if el.hasAttributeNS(xlink_ns, "href"):
                    el.removeAttributeNS(xlink_ns, "href")
                el.setAttributeNS(xlink_ns, prefix + ":href", value)
            svg_bytes = document.toxml(encoding="UTF-8")

    handle = path.open("xb")
    try:
        with handle:
            handle.write(svg_bytes)
    except OSError:
        path.unlink(missing_ok=True)
        raise


def download_gemini_asset(uri, *, provider_id, client):
    """Resolve provider file references using the same account as the generation node."""
    if provider_id == "aistudio":
        match = re.fullmatch(
            r"(?:https://generativelanguage\.googleapis\.com/(?:download/)?v1(?:beta)?/)?"
            r"files/([a-zA-Z0-9_-]+)(?::download)?(?:\?alt=media)?",
            uri,
        )
        if match:
            return client.files.download(file=f"files/{match[1]}")
        raise ValueError("Expected a Gemini Files API resource.")

    reference = urlsplit(uri)
    if (
        provider_id != "vertex" or reference.scheme != "gs"
        or not re.fullmatch(r"[a-z0-9][a-z0-9._-]*", reference.netloc)
        or not reference.path[1:] or reference.query or reference.fragment
    ):
        raise ValueError("Expected a Cloud Storage object URI (gs://bucket/object).")

    import google.auth
    from google.auth.transport.requests import AuthorizedSession

    credentials, _ = google.auth.default(scopes=["https://www.googleapis.com/auth/devstorage.read_only"])
    object_name = quote(reference.path[1:], safe="")
    url = f"https://storage.googleapis.com/storage/v1/b/{reference.netloc}/o/{object_name}"
    with AuthorizedSession(credentials) as session:
        response = session.get(url, params={"alt": "media"}, timeout=120, allow_redirects=False)
        if response.status_code != 200:
            raise OSError(f"Cloud Storage returned HTTP {response.status_code}.")
        return response.content


def _grayscale_depth(rgb):
    """Decode Google's metric rainbow path, displaying 0–50 meters as black–white."""
    # Google Gemini Cookbook, quickstarts/Promptable_visual_perception.ipynb.
    # Each edge varies one channel. Project onto the nearest edge in RGB space.
    corners = np.array([
        [0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0],
        [0, 1, 1], [0, 0, 1], [1, 0, 1], [1, 1, 1],
    ], dtype=np.float32)
    flat = rgb.reshape(-1, 3)
    gray = np.empty(len(flat), dtype=np.float32)
    # Limit temporary buffers for 4K/8K maps.
    for offset in range(0, len(flat), 65536):
        pixels = flat[offset:offset + 65536].astype(np.float32) / 255.0
        closest = np.full(len(pixels), np.inf, dtype=np.float32)
        position = np.zeros(len(pixels), dtype=np.float32)
        for edge, (start, end) in enumerate(zip(corners, corners[1:])):
            direction = end - start
            delta = pixels - start
            t = np.sum(delta * direction, axis=1).clip(0, 1)
            distance = np.sum((delta - t[:, None] * direction) ** 2, axis=1)
            nearer = distance < closest
            closest[nearer] = distance[nearer]
            position[nearer] = (edge + t[nearer]) / 7.0
        # 10 * ((1-w)^(-1/2) - 1) meters. 50 m corresponds to w=35/36.
        meters = 10.0 * (1.0 / np.sqrt(1 - position.clip(0, 35 / 36)) - 1)
        gray[offset:offset + len(pixels)] = (meters / 50.0).clip(0, 1)
    return torch.from_numpy(gray.reshape(rgb.shape[:2])).unsqueeze(0)


def select_gemini_asset(generated_image_pipe, mode="layer", layer_index=0, object_color="#ff0000"):
    """Return one final raster as RGB and its opacity, or the selected instance mask."""
    if not isinstance(generated_image_pipe, dict) or generated_image_pipe.get("kind") != "burve.generated_image_pipe":
        raise ValueError("Connect the generator's generated_image_pipe to select an asset.")
    if mode not in ASSET_MODES:
        raise ValueError(f"Unknown Gemini asset mode {mode!r}.")
    rasters = [
        item for item in generated_image_pipe.get("items", [])
        if not item.get("is_thought") and item.get("mime_type") != SVG_MIME_TYPE
    ]
    if not 0 <= layer_index < len(rasters):
        raise ValueError(f"Raster index {layer_index} is unavailable. The response has {len(rasters)} final raster(s).")
    item = rasters[layer_index]
    if not item.get("raw_bytes"):
        raise ValueError(f"Raster {layer_index} has no local bytes. {item.get('uri') or ''}".strip())
    with Image.open(io.BytesIO(item["raw_bytes"])) as source:
        if mode != "layer" and source.format != "PNG":
            raise ValueError(f"The {mode} operation requires an original lossless PNG.")
        rgba = np.array(source.convert("RGBA"))
    rgb = rgba[:, :, :3]
    opacity = torch.from_numpy(rgba[:, :, 3].astype(np.float32) / 255.0).unsqueeze(0)
    if mode == "depth":
        depth = _grayscale_depth(rgb)
        return depth.unsqueeze(-1).expand(-1, -1, -1, 3), opacity
    image = torch.from_numpy(rgb.astype(np.float32) / 255.0).unsqueeze(0)
    if mode == "segmentation":
        if not re.fullmatch(r"#[a-fA-F0-9]{6}", object_color):
            raise ValueError("Enter the selected object's color in #RRGGBB format.")
        color = np.frombuffer(bytes.fromhex(object_color[1:]), dtype=np.uint8)
        selected = np.all(rgb == color, axis=2) & (rgba[:, :, 3] != 0)
        return image, torch.from_numpy(selected.astype(np.float32)).unsqueeze(0)
    return image, opacity
