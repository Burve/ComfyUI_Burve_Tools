import base64
import io
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest import mock
from xml.etree import ElementTree as ET

import numpy as np
from PIL import Image

from test_node import gemini_service_module as service, nodes_module as nodes
from gemini_assets import download_gemini_asset, select_gemini_asset


def png(*pixels):
    with io.BytesIO() as data:
        Image.fromarray(np.array([pixels], dtype=np.uint8)).save(data, format="PNG")
        return data.getvalue()


def inline(data, mime_type="image/png"):
    return SimpleNamespace(inline_data=SimpleNamespace(data=data, mime_type=mime_type))


def file_ref(uri, mime_type="image/png"):
    return SimpleNamespace(file_data=SimpleNamespace(file_uri=uri, mime_type=mime_type))


def as_pipe(parsed):
    request = SimpleNamespace(provider_id="vertex", model_id="gemini-nano-banana-3",
                              requested_model_id="gemini-nano-banana-3",
                              api_mode="generate_content", effective_location="global")
    return nodes.BurveVertexImageGen()._build_generated_image_pipe(parsed, request)


class GeminiAssetTests(unittest.TestCase):
    def test_layered_psd_round_trips_order_pixels_and_transparency(self):
        from psd_tools import PSDImage

        background = png((7, 17, 27, 255), (31, 41, 51, 255))
        overlay = png((30, 60, 90, 128), (3, 5, 7, 0))
        parsed = service.parse_generate_content_response(
            SimpleNamespace(parts=[inline(background), inline(overlay)]), operation="layers"
        )
        saver = nodes.BurveSaveGeneratedImage()
        self.assertIn("save_layered_psd", saver.INPUT_TYPES()["optional"])
        self.assertFalse(saver.INPUT_TYPES()["optional"]["save_layered_psd"][1]["default"])
        with tempfile.TemporaryDirectory() as output_dir:
            with mock.patch.object(saver, "_get_output_directory", return_value=output_dir):
                result = saver.save(parsed.image_batch, generated_image_pipe=as_pipe(parsed), save_layered_psd=True)
            paths = [Path(p) for p in result["result"][0].splitlines()]
            self.assertEqual([p.suffix for p in paths], [".png", ".png", ".psd"])
            self.assertEqual([p.read_bytes() for p in paths[:2]], [background, overlay])
            self.assertEqual([i["filename"] for i in result["ui"]["images"]], [p.name for p in paths[:2]])
            psd = PSDImage.open(paths[2])
            self.assertEqual(psd.size, (2, 1))
            self.assertEqual([layer.name for layer in psd], ["Layer 1", "Layer 2"])
            with Image.open(paths[0]) as bottom, Image.open(paths[1]) as top:
                np.testing.assert_array_equal(psd[0].topil(), bottom)
                np.testing.assert_array_equal(psd[1].topil(), top)
                np.testing.assert_array_equal(psd.topil(), Image.alpha_composite(bottom, top))

    def test_psd_threshold_and_image_only_batch(self):
        parsed = service.parse_generate_content_response(
            SimpleNamespace(parts=[inline(png((1, 2, 3))), inline(png((4, 5, 6)))]), operation="layers"
        )
        saver = nodes.BurveSaveGeneratedImage()
        for batch, enabled, expected in ((parsed.image_batch, False, 0),
                                         (parsed.image_batch[:1], True, 0), (parsed.image_batch, True, 1)):
            with self.subTest(enabled=enabled, count=len(batch)), tempfile.TemporaryDirectory() as output_dir:
                with mock.patch.object(saver, "_get_output_directory", return_value=output_dir):
                    saver.save(batch, save_layered_psd=enabled)
                self.assertEqual(len(list(Path(output_dir).glob("*.psd"))), expected)

    def test_psd_preserves_unequal_bounds_and_an_existing_companion(self):
        from layered_psd import save_layered_psd
        from psd_tools import PSDImage

        with tempfile.TemporaryDirectory() as output_dir:
            root = Path(output_dir)
            first, second = root / "bottom.png", root / "top.png"
            Image.new("RGBA", (2, 1), (255, 0, 0, 128)).save(first)
            Image.new("RGBA", (1, 2), (0, 255, 0, 128)).save(second)
            target = root / "Layers.psd"
            save_layered_psd([first, second], target)
            psd = PSDImage.open(target)
            self.assertEqual(psd.size, (2, 2))
            self.assertEqual([layer.bbox for layer in psd], [(0, 0, 2, 1), (0, 0, 1, 2)])
            self.assertEqual(psd.topil().getchannel("A").tobytes(), bytes([192, 128, 128, 0]))
            original = target.read_bytes()
            with self.assertRaises(FileExistsError):
                save_layered_psd([second, first], target)
            self.assertEqual(target.read_bytes(), original)

    def test_select_two_layers_from_one_response_preserves_rgba_and_order(self):
        plate = png((64, 32, 16), (3, 5, 7), (0, 0, 0))
        layer = png((255, 0, 0, 255), (0, 0, 255, 0), (0, 255, 0, 128))
        response = SimpleNamespace(parts=[inline(plate), inline(layer), inline(layer)])
        parsed = service.parse_generate_content_response(response, operation="layers")
        pipe = as_pipe(parsed)
        self.assertEqual([item["raw_bytes"] for item in pipe["items"]], [plate, layer, layer])
        self.assertEqual(tuple(parsed.image_batch.shape), (3, 1, 3, 4))
        np.testing.assert_array_equal(parsed.image_batch[0, 0, :, 3].numpy(), [1, 1, 1])
        rgb, alpha = select_gemini_asset(pipe, layer_index=1)
        np.testing.assert_allclose(alpha.numpy(), [[[1, 0, 128 / 255]]])
        np.testing.assert_array_equal(rgb[0, 0, 1].numpy(), [0, 0, 1])
        np.testing.assert_allclose(parsed.image_batch[1, :, :, 3].numpy(), alpha[0].numpy())
        np.testing.assert_array_equal(select_gemini_asset(pipe, layer_index=0)[1].numpy(), [[[1, 1, 1]]])

    def test_interactions_preserves_repeated_final_blocks_and_skips_convenience_mirror(self):
        raw = png((9, 8, 7))
        item = SimpleNamespace(type="image", mime_type="image/png", data=base64.b64encode(raw).decode())
        result = SimpleNamespace(
            steps=[SimpleNamespace(type="thought", summary=[item]),
                   SimpleNamespace(type="model_output", content=[item, item])],
            output_image=item,
        )
        parsed = service.parse_interaction_response(result, operation="layers")
        self.assertEqual([a.is_thought for a in parsed.image_artifacts], [True, False, False])
        self.assertEqual([a.sequence_index for a in parsed.image_artifacts], [0, 1, 2])
        self.assertEqual(parsed.image_batch.shape[0], 2)

    def test_svg_and_preview_save_as_original_files(self):
        svg = b'<svg xmlns="http://www.w3.org/2000/svg"><g id="title"><text>Editable</text></g></svg>'
        preview = png((100, 40, 20))
        response = SimpleNamespace(parts=[inline(svg, "image/svg+xml"), inline(preview)])
        parsed = service.parse_generate_content_response(response, operation="svg")
        pipe = as_pipe(parsed)
        self.assertEqual([a["role"] for a in pipe["items"]], ["svg", "preview"])
        self.assertEqual(parsed.image_batch.shape[0], 1)
        saver = nodes.BurveSaveGeneratedImage()
        with tempfile.TemporaryDirectory() as output_dir:
            with mock.patch.object(saver, "_get_output_directory", return_value=output_dir):
                result = saver.save(parsed.image_batch, generated_image_pipe=pipe)
            saved = sorted(Path(output_dir).iterdir())
            self.assertEqual([f.suffix for f in saved], [".svg", ".png"])
            self.assertEqual([f.read_bytes() for f in saved], [svg, preview])
            self.assertEqual([im["filename"] for im in result["ui"]["images"]], [saved[1].name])

    def test_illustrator_copy_preserves_originals_and_updates_svg_references(self):
        preview = png((100, 40, 20))
        uri = "data:image/png;base64," + base64.b64encode(preview).decode()
        svg = f'''<svg xmlns="http://www.w3.org/2000/svg" xmlns:xlink="http://www.w3.org/1999/xlink">
          <defs><image id="photo" href="{uri}"/></defs>
          <use href="#photo" xlink:href="#obsolete"/><text>Editable title</text>
          <foreignObject><a xmlns="http://www.w3.org/1999/xhtml" href="page">Link</a></foreignObject>
        </svg>'''.encode()
        parsed = service.parse_generate_content_response(
            SimpleNamespace(parts=[inline(svg, "image/svg+xml"), inline(preview)]), operation="svg"
        )
        saver = nodes.BurveSaveGeneratedImage()
        with tempfile.TemporaryDirectory() as output_dir:
            with mock.patch.object(saver, "_get_output_directory", return_value=output_dir):
                result = saver.save(parsed.image_batch, generated_image_pipe=as_pipe(parsed), save_illustrator_svg=True)
            files = {path.name: path for path in Path(output_dir).iterdir()}
            self.assertEqual(set(files), {"Burve_00001_.svg", "Burve_00001_Illustrator.svg", "Burve_00002_.png"})
            self.assertEqual(files["Burve_00001_.svg"].read_bytes(), svg)
            self.assertEqual(files["Burve_00002_.png"].read_bytes(), preview)
            companion = files["Burve_00001_Illustrator.svg"]
            self.assertIn(str(companion), result["result"][0].splitlines())
            self.assertEqual([item["filename"] for item in result["ui"]["images"]], ["Burve_00002_.png"])
            root = ET.parse(companion).getroot()
            xlink = "{http://www.w3.org/1999/xlink}href"
            self.assertEqual(root.find(".//{*}image").attrib, {"id": "photo", xlink: uri})
            self.assertEqual(root.find("{*}use").attrib, {xlink: "#photo"})
            self.assertEqual(root.find("{*}text").text, "Editable title")
            self.assertEqual(root.find(".//{*}a").get("href"), "page")

    def test_illustrator_copy_failure_preserves_raw_svg_and_other_files(self):
        svg = b"<svg><g>"
        preview = png((2, 4, 6))
        parsed = service.parse_generate_content_response(
            SimpleNamespace(parts=[inline(svg, "image/svg+xml"), inline(preview)]), operation="svg"
        )
        saver = nodes.BurveSaveGeneratedImage()
        with tempfile.TemporaryDirectory() as output_dir:
            with mock.patch.object(saver, "_get_output_directory", return_value=output_dir):
                result = saver.save(parsed.image_batch, generated_image_pipe=as_pipe(parsed), save_illustrator_svg=True)
            files = sorted(Path(output_dir).iterdir())
            self.assertEqual([p.read_bytes() for p in files], [svg, preview])
            self.assertIn("Illustrator copy", result["result"][0])

    def test_preview_only_is_reported_by_both_parsers(self):
        image = png((5, 4, 3))
        item = SimpleNamespace(type="image", data=base64.b64encode(image).decode(), mime_type="image/png")
        for parsed in (
            service.parse_generate_content_response(
                SimpleNamespace(parts=[file_ref("gs://assets/preview.png")]), operation="svg",
                file_loader=mock.Mock(side_effect=PermissionError("read denied")),
            ),
            service.parse_generate_content_response(SimpleNamespace(parts=[inline(image)]), operation="svg"),
            service.parse_interaction_response(SimpleNamespace(output_image=item), operation="svg"),
        ):
            self.assertIn("Preview-only", parsed.system_messages)
            self.assertIn("Preview-only", as_pipe(parsed)["notes"])

    def test_uri_success_failure_and_raster_selection_preserve_positions(self):
        missing, present = "gs://bucket/layers/0.png", "gs://bucket/layers/1.png"
        image = png((3, 6, 9))
        loader = mock.Mock(side_effect=[PermissionError("read denied"), image])
        parsed = service.parse_generate_content_response(
            SimpleNamespace(parts=[file_ref(missing), file_ref(present)]),
            operation="layers", file_loader=loader,
        )
        pipe = as_pipe(parsed)
        self.assertEqual([a["uri"] for a in pipe["items"]], [missing, present])
        self.assertEqual([a["raw_bytes"] for a in pipe["items"]], [None, image])
        self.assertIn("read denied", parsed.system_messages)
        self.assertIn(missing, parsed.system_messages)
        with self.assertRaisesRegex(ValueError, "no local bytes"):
            select_gemini_asset(pipe, layer_index=0)
        np.testing.assert_allclose(select_gemini_asset(pipe, layer_index=1)[0].numpy(),
                                   np.array([[[[3, 6, 9]]]]) / 255)
        saver = nodes.BurveSaveGeneratedImage()
        with tempfile.TemporaryDirectory() as output_dir:
            with mock.patch.object(saver, "_get_output_directory", return_value=output_dir):
                result = saver.save(parsed.image_batch, generated_image_pipe=pipe)
            self.assertIn(missing, result["result"][0])
            self.assertEqual([path.read_bytes() for path in Path(output_dir).iterdir()], [image])
        item = SimpleNamespace(type="image", uri=present, mime_type="image/png")
        loader = mock.Mock(return_value=image)
        parsed = service.parse_interaction_response(
            SimpleNamespace(steps=[SimpleNamespace(type="model_output", content=[item])], output_image=item),
            operation="generate", file_loader=loader,
        )
        loader.assert_called_once_with(present)
        self.assertEqual(parsed.image_artifacts[0].raw_bytes, image)

    def test_provider_downloads_use_authenticated_sdk_or_storage_endpoint(self):
        client = mock.Mock()
        client.files.download.return_value = b"response"
        data = download_gemini_asset("https://generativelanguage.googleapis.com/v1beta/files/generated-1",
                                     provider_id="aistudio", client=client)
        self.assertEqual(data, b"response")
        client.files.download.assert_called_once_with(file="files/generated-1")
        for provider in ("vertex", "aistudio"):
            with self.assertRaises(ValueError):
                download_gemini_asset("https://example.org/arbitrary-file", provider_id=provider, client=client)
        auth = mock.Mock()
        auth.default.return_value = (object(), "project")
        session = mock.MagicMock()
        session.get.return_value = SimpleNamespace(status_code=200, content=b"original")
        transport = mock.Mock()
        transport.AuthorizedSession.return_value.__enter__ = mock.Mock(return_value=session)
        transport.AuthorizedSession.return_value.__exit__ = mock.Mock(return_value=False)
        with mock.patch.dict(sys.modules, {"google": SimpleNamespace(auth=auth), "google.auth": auth,
                                           "google.auth.transport.requests": transport}):
            data = download_gemini_asset("gs://output-bucket/layers/plate one.png",
                                         provider_id="vertex", client=client)
        self.assertEqual(data, b"original")
        transport.AuthorizedSession.assert_called_once_with(auth.default.return_value[0])
        session.get.assert_called_once_with(
            "https://storage.googleapis.com/storage/v1/b/output-bucket/o/layers%2Fplate%20one.png",
            params={"alt": "media"}, timeout=120, allow_redirects=False,
        )

    def test_two_instances_depth_scale_and_raw_normals(self):
        def pipe_for(*pixels):
            response = SimpleNamespace(parts=[inline(png(*pixels))])
            return as_pipe(service.parse_generate_content_response(response, operation="generate"))

        pipe = pipe_for((0, 0, 0), (255, 0, 0), (0, 255, 0))
        for color, expected in (("#ff0000", [0, 1, 0]), ("#00FF00", [0, 0, 1])):
            _, mask = select_gemini_asset(pipe, mode="segmentation", object_color=color)
            np.testing.assert_array_equal(mask[0, 0].numpy(), expected)

        colors = [(0, 0, 0), (128, 0, 0), (255, 0, 0), (255, 255, 0), (0, 255, 0),
                  (0, 255, 255), (0, 0, 255), (255, 0, 255), (255, 255, 255)]
        depth, _ = select_gemini_asset(pipe_for(*colors), mode="depth")
        expected = np.array([0, 0.38, 0.80, 1.83, 3.23, 5.28, 8.71, 16.5, 50])
        np.testing.assert_allclose(depth[0, 0, :, 0].numpy() * 50, expected, atol=0.07)
        np.testing.assert_array_equal(depth[..., 0].numpy(), depth[..., 2].numpy())
        normals, _ = select_gemini_asset(pipe_for((32, 64, 224)), mode="normals")
        np.testing.assert_allclose(normals[0, 0, 0].numpy(), np.array([32, 64, 224]) / 255)
