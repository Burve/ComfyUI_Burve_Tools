"""Offline wire contracts. Run separately from test_node's SDK stubs."""
import base64
import io
import json
import os
import unittest
from contextlib import ExitStack
from unittest import mock

import httpx2
import torch
from PIL import Image
from google import genai
from google.oauth2.credentials import Credentials

import gemini_image_service as service
import nodes


MODEL = "gemini-nano-banana-3"


class NanoBananaRequests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        sessions = ExitStack()
        cls.addClassCleanup(sessions.close)
        cls.received = []
        cls.response_override = {}
        cls.status_codes = []
        cls.request_headers = []

        def capture_request(request):
            path = request.url.path
            cls.received.append((path, json.loads(request.content)))
            cls.request_headers.append(request.headers)
            if cls.status_codes and (status := cls.status_codes.pop(0)) != 200:
                return httpx2.Response(status, json={"error": {"code": status, "message": "offline busy"}})
            response = {"id": "test", "status": "completed", "steps": []} if path.endswith(
                "/interactions") else {"candidates": []}
            response.update(cls.response_override)
            return httpx2.Response(200, json=response)

        cls.clients = {}
        real_client = genai.Client

        def offline_client(**kwargs):
            options = kwargs.pop("http_options", None) or {}
            if hasattr(options, "model_dump"):
                options = options.model_dump(exclude_none=True)
            if kwargs.get("vertexai") or kwargs.get("enterprise"):
                kwargs["credentials"] = Credentials("offline-test")
            return real_client(**kwargs, http_options={
                **options, "client_args": {"transport": httpx2.MockTransport(capture_request)}})

        with mock.patch.dict(os.environ, {"GEMINI_API_KEY": "test", "GOOGLE_CLOUD_PROJECT": "test",
                                          "GOOGLE_CLOUD_LOCATION": "global"}), \
                mock.patch.object(nodes.genai, "Client", side_effect=offline_client):
            for node in (nodes.BurveGoogleImageGen(), nodes.BurveVertexImageGen()):
                for route in ("generate_content", "interactions"):
                    for model in (MODEL, service.DEFAULT_GEMINI_IMAGE_MODEL):
                        client = node._build_client(effective_location="global", model_id=model, api_mode=route)
                        cls.clients[node.PROVIDER_ID, route, model == MODEL] = sessions.enter_context(client)

    def prepare(self, provider="aistudio", route="interactions", operation="generate",
                fields=None, **inputs):
        return service.prepare_gemini_request(
            provider_id=provider, api_mode=route, seed=7,
            model={"model": MODEL, "operation": operation, **(fields or {})},
            prompt=inputs.pop("prompt", "test scene"), **inputs,
        )

    def capture(self, prepared):
        self.received.clear()
        client = self.clients[prepared.provider_id, prepared.api_mode, prepared.model_id == MODEL]
        if prepared.api_mode == "interactions":
            client.interactions.create(**prepared.interaction_kwargs)
        else:
            client.models.generate_content(model=prepared.model_id, contents=prepared.contents,
                                           config=prepared.config)
        self.assertEqual(len(self.received), 1)
        return self.received[0]

    def test_inactive_history_and_mime_survive_switch_to_generate_content(self):
        for provider in ("vertex", "aistudio"):
            req = self.prepare(provider, "generate_content", conversation_mode="stateful",
                previous_interaction="hidden", fields={"background": "transparent", "output_mime_type": "image/jpeg"})
            _, body = self.capture(req)
            cfg = body["generationConfig"]["imageConfig"]
            self.assertEqual(cfg["background"], "TRANSPARENT")
            self.assertNotIn("imageOutputOptions", cfg)
            self.assertNotIn("previous_interaction_id", body)

    def test_search_thinking_and_jpeg_controls_reach_supported_routes(self):
        for provider in ("vertex", "aistudio"):
            for route in ("generate_content", "interactions"):
                with self.subTest(provider=provider, route=route):
                    req = self.prepare(provider, route, fields={"search_mode": "web+image",
                        "thinking_level": "HIGH", "include_thoughts": True, "output_mime_type": "image/jpeg"},
                        vertex_output_mime_type="image/jpeg", output_compression_quality=71,
                        person_generation="ALLOW_ADULT", prominent_people="block",
                        grounding_renderer=service.GROUNDING_RENDERER_VERSION)
                    _, body = self.capture(req)
                    if route == "generate_content":
                        cfg = body["generationConfig"]
                        thinking = cfg["thinkingConfig"]
                        self.assertEqual(thinking.get("thinkingLevel") or thinking["thinking_level"], "HIGH")
                        self.assertTrue(thinking.get("includeThoughts") or thinking["include_thoughts"])
                        tool = body["tools"][0]["googleSearch"]
                        searches = tool.get("searchTypes") or tool["search_types"]
                        self.assertIn("websearch", {k.lower().replace("_", "") for k in searches})
                        self.assertIn("imagesearch", {k.lower().replace("_", "") for k in searches})
                        if provider == "vertex":
                            self.assertEqual(cfg["imageConfig"]["imageOutputOptions"],
                                             {"mimeType": "image/jpeg", "compressionQuality": 71})
                            self.assertEqual(cfg["imageConfig"]["personGeneration"], "ALLOW_ADULT")
                        else:
                            self.assertNotIn("imageOutputOptions", cfg["imageConfig"])
                    else:
                        cfg = body["generation_config"]
                        self.assertEqual(cfg["thinking_level"], "high")
                        self.assertEqual(cfg["thinking_summaries"], "auto")
                        self.assertEqual(body["response_format"][-1]["mime_type"], "image/jpeg")
                        self.assertEqual(body["tools"][0]["search_types"], ["web_search", "image_search"])
                        if provider == "vertex":
                            self.assertEqual(cfg["image_config"]["prominent_people"], "block")
                            self.assertEqual(cfg["image_config"]["person_generation"], "allow_adult")

    def test_all_four_sdk_routes_serialize_custom_size_and_omit_sampling(self):
        for provider in ("aistudio", "vertex"):
            for route in ("generate_content", "interactions"):
                with self.subTest(provider=provider, route=route):
                    request = self.prepare(provider, route, fields={"resolution": "custom",
                        "custom_width": 1920, "custom_height": 1080, "background": "transparent"})
                    path, body = self.capture(request)
                    if provider == "vertex":
                        self.assertIn("locations/global", path)
                        version = "v1" if route == "generate_content" else "v1beta1"
                        self.assertTrue(path.startswith(f"/{version}/"), path)
                    else:
                        self.assertTrue(path.startswith("/v1beta/"), path)
                    if route == "interactions" and provider == "aistudio":
                        self.assertEqual(self.request_headers[-1]["Api-Revision"], "2026-05-20")
                    if route == "generate_content":
                        cfg = body["generationConfig"]
                        self.assertEqual(cfg["imageConfig"]["imageSize"], "1920x1080")
                        self.assertNotIn("aspectRatio", cfg["imageConfig"])
                        self.assertEqual(cfg["imageConfig"]["background"], "TRANSPARENT")
                    else:
                        cfg = body["generation_config"]
                        fmt = body["response_format"][-1]
                        self.assertEqual(fmt["image_size"], "1920x1080")
                        self.assertNotIn("aspect_ratio", fmt)
                        self.assertEqual(fmt["background"], "transparent")
                    self.assertFalse({"seed", "temperature", "top_p", "topP"} & cfg.keys())

    def test_mask_tags_and_binary_polarity_on_all_routes(self):
        source = torch.ones((1, 512, 512, 4))
        mask = torch.zeros((1, 512, 512))
        mask[0, 0, 0] = 0.6
        for provider in ("vertex", "aistudio"):
            for route in ("generate_content", "interactions"):
                with self.subTest(provider=provider, route=route):
                    _, body = self.capture(self.prepare(provider, route, "masked_edit",
                        source_image=source, mask=mask, fields={"resolution": "8K"}))
                    if route == "generate_content":
                        parts = [p for p in body["contents"][0]["parts"] if "inlineData" in p]
                        metadata = [p["imageMetadata"] for p in parts]
                        # ProtoJSON accepts both the proto field name and the JSON name.
                        tags = [(m.get("referenceType") or m["reference_type"]).lower() for m in metadata]
                        mask_data = parts[1]["inlineData"]["data"]
                    else:
                        parts = [p for p in body["input"][0]["content"] if p["type"] == "image"]
                        tags = [p["annotations"][0]["reference_type"] for p in parts]
                        mask_data = parts[1]["data"]
                    self.assertEqual(tags, ["base_image", "mask"])
                    with Image.open(io.BytesIO(base64.urlsafe_b64decode(mask_data))) as png:
                        self.assertEqual(png.format, "PNG")
                        self.assertEqual(png.getpixel((0, 0)), 255)
                        self.assertEqual(png.getpixel((1, 0)), 0)

    def test_upscale_ignores_dormant_fields_and_requires_large_enough_8k_source(self):
        source = torch.ones((2, 32, 32, 3))
        for provider in ("vertex", "aistudio"):
            for route in ("generate_content", "interactions"):
                with self.subTest(provider=provider, route=route):
                    req = self.prepare(provider, route, "upscale", source_image=source,
                        fields={"upscale_resolution": "4K", "search_mode": "image"}, mask="hidden",
                        aspect_ratio_override="hidden", input_files="hidden", system_instructions="hidden")
                    _, body = self.capture(req)
                    if route == "generate_content":
                        self.assertEqual(len(body["contents"][0]["parts"]), 2)
                        self.assertTrue(all("inlineData" in p for p in body["contents"][0]["parts"]))
                        self.assertEqual(body["generationConfig"]["imageConfig"], {"task": "UPSCALE", "imageSize": "4K"})
                    else:
                        self.assertEqual([p["type"] for p in body["input"][0]["content"]], ["image", "image"])
                        self.assertEqual(body["generation_config"]["image_config"]["task"], "upscale")
                    self.assertFalse({"tools", "systemInstruction", "system_instruction"} & body.keys())
        with self.assertRaisesRegex(ValueError, "8K"):
            self.prepare(operation="upscale", fields={"upscale_resolution": "8K"}, source_image=source)

    def test_upscale_accepts_large_enough_patch_count_on_partial_image_tiles(self):
        source = torch.zeros((1, 1090, 1900, 3))
        req = self.prepare("vertex", "generate_content", "upscale", source_image=source,
                           fields={"upscale_resolution": "8K"})
        self.assertEqual(req.config.image_config.image_size, "8K")

    def test_mask_rejects_empty_alpha_and_dimension_mismatch(self):
        source = torch.ones((1, 512, 512, 4))
        mask = torch.ones((1, 512, 512))
        for field in ({"mask": mask[:, :, :1]}, {"mask": mask * 0}, {"source_image": source * 0}):
            with self.assertRaises(ValueError):
                self.prepare(operation="masked_edit", **({"source_image": source, "mask": mask} | field))

    def test_custom_dimension_limits(self):
        for w, h in ((10, 10), (8192, 8192), (4096, 480), (0, 512)):
            with self.assertRaisesRegex(ValueError, "dimensions"):
                self.prepare(fields={"resolution": "custom", "custom_width": w, "custom_height": h})

    def test_lossless_operations_and_svg_across_routes(self):
        source = torch.rand((1, 16, 16, 4))
        source[0, 0, 0, 3] = 0.5
        for operation, keyword in (("cutout", "cutout"), ("layers", "background plate"),
                                   ("segmentation", "segmentation"), ("depth", "meters"),
                                   ("normals", "surface normal"), ("svg", "editable")):
            for provider in ("vertex", "aistudio"):
                for route in ("generate_content", "interactions"):
                    with self.subTest(operation=operation, provider=provider, route=route):
                        inputs = {"source_image": source, "prompt": "Make a poster" if operation == "svg" else "",
                                  "conversation_mode": "stateful", "previous_interaction": "inactive",
                                  "fields": {"search_mode": "image"}}
                        if provider == "aistudio" and route == "generate_content" and operation in {
                            "layers", "segmentation", "depth", "normals"
                        }:
                            with self.assertRaisesRegex(ValueError, "Interactions"):
                                self.prepare(provider, route, operation, **inputs)
                            continue
                        req = self.prepare(provider, route, operation, **inputs)
                        _, body = self.capture(req)
                        self.assertEqual(req.operation, operation)
                        self.assertNotIn("tools", body)
                        if route == "interactions":
                            self.assertFalse(body["store"])
                            parts = body["input"][0]["content"]
                            prompt = next(p["text"] for p in parts if p["type"] == "text")
                            data = next(p["data"] for p in parts if p["type"] == "image")
                            fmt = body["response_format"][-1]
                            if operation == "svg":
                                self.assertEqual(body["generation_config"]["image_config"]["task"], "svg_layering")
                            else:
                                self.assertEqual(fmt["mime_type"], "image/png")
                        else:
                            parts = body["contents"][0]["parts"]
                            prompt = next(p["text"] for p in parts if "text" in p)
                            data = next(p["inlineData"]["data"] for p in parts if "inlineData" in p)
                            cfg = body["generationConfig"]["imageConfig"]
                            if operation == "svg":
                                self.assertEqual(cfg["task"], "SVG_LAYERING")
                            elif operation == "cutout":
                                self.assertEqual(cfg["background"], "TRANSPARENT")
                            else:
                                self.assertEqual(cfg["imageOutputOptions"]["mimeType"], "image/png")
                        self.assertIn(keyword, prompt)
                        with Image.open(io.BytesIO(base64.urlsafe_b64decode(data))) as img:
                            self.assertEqual(img.mode, "RGBA")
                            self.assertEqual(img.getpixel((0, 0))[3], 128)

    def test_vertex_svg_conversion_wire_order_and_server_deadline(self):
        source = torch.zeros((1, 16, 16, 3))
        node = nodes.BurveVertexImageGen()
        settings = {"operation": "svg", "svg_resolution": "2K", "resolution": "4K",
                    "thinking_level": "HIGH", "search_mode": "web"}
        request = self.prepare("vertex", "auto", "svg", fields=settings, reference_images=[source])
        budget = node._normalize_request_timeout_seconds(0, settings)
        node._request_generate_content(
            client=self.clients["vertex", "generate_content", True], request=request,
            request_timeout_seconds=budget, retry_attempts=1,
        )
        path, body = self.received[-1]
        self.assertIn("/locations/global/", path)
        parts = body["contents"][0]["parts"]
        self.assertEqual([list(part) for part in parts], [["inlineData"], ["text"]])
        blob = parts[0]["inlineData"]
        self.assertEqual(blob.get("mimeType", blob.get("mime_type")), "image/png")
        self.assertTrue(base64.urlsafe_b64decode(blob["data"]).startswith(b"\x89PNG\r\n\x1a\n"))
        self.assertIn("test scene", parts[1]["text"])
        self.assertNotIn("tools", body)
        self.assertEqual(body["generationConfig"]["imageConfig"], {"task": "SVG_LAYERING", "imageSize": "2K"})
        self.assertEqual(self.request_headers[-1]["x-server-timeout"], "600")

    def test_previous_result_upscale_without_source(self):
        for provider in ("aistudio", "vertex"):
            previous = service.build_interaction_pipe(provider_id=provider, model_id=MODEL, api_mode="interactions",
                                                       interaction_id="old", stored=True)
            req = self.prepare(provider, "auto", "upscale", previous_interaction=previous,
                               conversation_mode="stateful")
            _, body = self.capture(req)
            self.assertEqual(body["previous_interaction_id"], "old")
            self.assertTrue(body["store"])
            self.assertNotIn("input", body)

    def test_discovered_legacy_models_still_serialize_with_sdk_3(self):
        for model in service.GEMINI_IMAGE_MODEL_SPECS:
            if model == MODEL:
                continue
            for provider in ("aistudio", "vertex"):
                for route in service.get_supported_api_modes(model, provider):
                    with self.subTest(model=model, provider=provider, route=route):
                        req = service.prepare_gemini_request(model=model, seed=3, prompt="test",
                            provider_id=provider, api_mode=route, source_image="hidden", mask="hidden")
                        self.capture(req)

    def test_legacy_references_keep_rgb_and_truncation_on_both_routes(self):
        source = torch.tensor([[[[0.5, 0.75, 0.25, 0.3]]]])
        for route in ("generate_content", "interactions"):
            req = service.prepare_gemini_request(model="gemini-nano-banana-2.1", seed=3, prompt="test",
                provider_id="aistudio", api_mode=route, reference_images=[source])
            _, body = self.capture(req)
            if route == "generate_content":
                data = body["contents"][0]["parts"][1]["inlineData"]["data"]
            else:
                data = body["input"][0]["content"][0]["data"]
            with Image.open(io.BytesIO(base64.urlsafe_b64decode(data))) as image:
                self.assertEqual(image.mode, "RGB")
                self.assertEqual(image.getpixel((0, 0)), (127, 191, 63))

    def test_stored_interactions_are_never_retried_after_503(self):
        for provider in ("aistudio", "vertex"):
            with self.subTest(provider=provider):
                req = self.prepare(provider, "interactions", conversation_mode="stateful")
                self.status_codes[:] = [503, 200]
                self.received.clear()
                try:
                    with self.assertRaises(Exception) as failed:
                        self.clients[provider, "interactions", True].interactions.create(**req.interaction_kwargs)
                    self.assertIn("503", str(failed.exception))
                    self.assertEqual(len(self.received), 1)
                finally:
                    self.status_codes.clear()

    def test_vertex_429_preserves_provider_reason_and_retry_delay(self):
        req = self.prepare("vertex", "generate_content", "svg")
        node = nodes.BurveVertexImageGen()
        response = httpx2.Response(429, headers={"Retry-After": "45"})
        cause = genai.errors.ClientError(429, {"error": {
            "code": 429, "status": "RESOURCE_EXHAUSTED", "message": "Too many requests for this quota.",
            "details": [
                {"@type": "type.googleapis.com/google.rpc.QuotaFailure",
                 "violations": [{"quotaMetric": "example.googleapis.com/requests",
                                 "quotaId": "RequestsPerMinute"}]},
                {"@type": "type.googleapis.com/google.rpc.RetryInfo", "retryDelay": "45s"},
            ],
        }}, response)
        for error in (cause, nodes.GeminiRequestRetryExhaustedError(1, cause),
                      nodes.GeminiRequestTimeoutError(600, 2, cause)):
            with self.subTest(error=type(error).__name__):
                message = node._format_generation_error(error, req, 600)
                self.assertIn("Too many requests for this quota.", message)
                self.assertIn("RequestsPerMinute", message)
                self.assertIn("45", message)
                self.assertIn("global", message)
                self.assertNotIn("1 attempts", message)
                self.assertNotIn("Try global", message)
                self.assertNotIn("SVG generation on global returned no file before the deadline", message)
        header_only = genai.errors.ClientError(429, {"error": {"status": "RESOURCE_EXHAUSTED"}}, response)
        self.assertIn("Retry-After: 45", node._format_generation_error(header_only, req, 600))

    def test_vertex_429_from_wire_with_one_attempt_keeps_capacity_error(self):
        req = self.prepare("vertex", "generate_content", "svg")
        node = nodes.BurveVertexImageGen()
        self.received.clear()
        self.status_codes.append(429)
        with self.assertRaises(nodes.GeminiRequestRetryExhaustedError) as raised:
            node._request_generate_content(client=self.clients["vertex", "generate_content", True],
                                           request=req, request_timeout_seconds=600, retry_attempts=1)
        self.assertEqual(len(self.received), 1)
        message = node._format_generation_error(raised.exception, req, 600)
        self.assertIn("1 attempt.", message)
        self.assertIn("offline busy", message)
        self.assertIn("capacity", message)
        self.assertIn("generation ID (local)", message)
        self.assertNotIn("Try global", message)

    def test_vertex_cloud_storage_delivery_is_opt_in(self):
        prefix = "gs://offline-test-bucket/renders/"
        for route in ("generate_content", "interactions"):
            with self.subTest(route=route):
                req = self.prepare("vertex", route, fields={"resolution": "8K",
                                                           "vertex_output_uri_prefix": prefix})
                path, body = self.capture(req)
                self.assertIn("locations/global", path)
                if route == "generate_content":
                    cfg = body["outputConfig"]
                    self.assertEqual(cfg.get("outputUriPrefix") or cfg["output_uri_prefix"], prefix)
                else:
                    fmt = body["response_format"][-1]
                    self.assertEqual((fmt["delivery"], fmt["gcs_uri"]), ("uri", prefix))
        with self.assertRaisesRegex(ValueError, "gs://"):
            self.prepare("vertex", fields={"vertex_output_uri_prefix": "https://example.com/object"})

    def test_sdk_decodes_svg_and_png_preview_before_plugin_parsing(self):
        svg = b'<svg xmlns="http://www.w3.org/2000/svg"><text>Editable</text></svg>'
        stream = io.BytesIO()
        Image.new("RGBA", (2, 1), color=(39, 84, 125, 128)).save(stream, format="PNG")
        png = stream.getvalue()
        blobs = [("image/svg+xml", base64.b64encode(svg).decode()),
                 ("image/png", base64.b64encode(png).decode())]
        self.addCleanup(self.response_override.clear)
        for provider in ("vertex", "aistudio"):
            for route in ("generate_content", "interactions"):
                with self.subTest(provider=provider, route=route):
                    self.response_override.clear()
                    request = self.prepare(provider, route, "svg")
                    client = self.clients[provider, route, True]
                    if route == "generate_content":
                        parts = [{"inlineData": {"mimeType": mime, "data": data}} for mime, data in blobs]
                        self.response_override["candidates"] = [
                            {"content": {"role": "model", "parts": parts}, "finishReason": "STOP"}]
                        response = client.models.generate_content(model=MODEL, contents=request.contents,
                                                                  config=request.config)
                        parsed = service.parse_generate_content_response(response, operation=request.operation)
                    else:
                        parts = [{"type": "image", "mime_type": mime, "data": data} for mime, data in blobs]
                        self.response_override["steps"] = [{"type": "model_output", "content": parts}]
                        response = client.interactions.create(**request.interaction_kwargs)
                        parsed = service.parse_interaction_response(response, operation=request.operation)
                    self.assertEqual([(a.role, a.raw_bytes) for a in parsed.image_artifacts],
                                     [("svg", svg), ("preview", png)])
                    self.assertEqual(tuple(parsed.image_batch.shape), (1, 1, 2, 4))
                    self.assertAlmostEqual(parsed.image_batch[0, 0, 0, 3].item(), 128 / 255)
