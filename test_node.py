import asyncio
import base64
import io
import json
import unittest
import os
import sys
import importlib
import tempfile
import types as pytypes
from unittest import mock

REPO_DIR = os.path.dirname(os.path.abspath(__file__))
PARENT_DIR = os.path.dirname(REPO_DIR)
PACKAGE_NAME = os.path.basename(REPO_DIR)

sys.path.append(REPO_DIR)
sys.path.append(PARENT_DIR)


def install_test_stubs():
    try:
        import torch as _torch  # noqa: F401
    except ModuleNotFoundError:
        torch_stub = pytypes.ModuleType("torch")

        class Tensor:
            def __init__(self, shape):
                self.shape = tuple(shape)
                self.ndim = len(self.shape)

            def clone(self):
                return Tensor(self.shape)

        def zeros(shape):
            return Tensor(shape)

        def ones(shape):
            return Tensor(shape)

        def is_tensor(value):
            return isinstance(value, Tensor)

        def cat(tensors, dim=0):
            if not tensors:
                raise ValueError("cat expects at least one tensor")
            first_shape = list(tensors[0].shape)
            first_shape[dim] = sum(t.shape[dim] for t in tensors)
            return Tensor(first_shape)

        def from_numpy(array):
            return Tensor(getattr(array, "shape", ()))

        torch_stub.Tensor = Tensor
        torch_stub.zeros = zeros
        torch_stub.ones = ones
        torch_stub.cat = cat
        torch_stub.from_numpy = from_numpy
        torch_stub.is_tensor = is_tensor
        sys.modules["torch"] = torch_stub
        torch_nn_stub = pytypes.ModuleType("torch.nn")
        torch_nn_functional_stub = pytypes.ModuleType("torch.nn.functional")

        def interpolate(tensor, size=None, mode=None, align_corners=None):
            shape = list(tensor.shape)
            if size is not None and len(shape) >= 4:
                shape[-2] = size[0]
                shape[-1] = size[1]
            return Tensor(shape)

        torch_nn_functional_stub.interpolate = interpolate
        torch_nn_stub.functional = torch_nn_functional_stub
        torch_stub.nn = torch_nn_stub
        sys.modules["torch.nn"] = torch_nn_stub
        sys.modules["torch.nn.functional"] = torch_nn_functional_stub

    try:
        import numpy as _numpy  # noqa: F401
    except ModuleNotFoundError:
        numpy_stub = pytypes.ModuleType("numpy")
        sys.modules["numpy"] = numpy_stub

    try:
        from PIL import Image as _Image  # noqa: F401
    except ModuleNotFoundError:
        pil_stub = pytypes.ModuleType("PIL")

        class ImageStub:
            @staticmethod
            def fromarray(value):
                return value

            @staticmethod
            def open(value):
                return value

        pil_stub.Image = ImageStub
        sys.modules["PIL"] = pil_stub

    google_stub = sys.modules.get("google")
    if google_stub is None:
        google_stub = pytypes.ModuleType("google")
        sys.modules["google"] = google_stub

    genai_stub = pytypes.ModuleType("google.genai")

    class DummyConfig:
        def __init__(self, **kwargs):
            self.__dict__.update(kwargs)

    class DummyClient:
        def __init__(self, api_key=None, **kwargs):
            self.api_key = api_key
            self.kwargs = kwargs
            self.models = self

        @property
        def interactions(self):
            return self

        def generate_content(self, *args, **kwargs):
            raise NotImplementedError("Dummy client should be mocked in tests.")

        def create(self, *args, **kwargs):
            raise NotImplementedError("Dummy interactions client should be mocked in tests.")

        def get(self, *args, **kwargs):
            return DummyConfig(name=kwargs.get("model", ""))

        def list(self, *args, **kwargs):
            return []

    class DummyPart:
        @staticmethod
        def from_bytes(**kwargs):
            return DummyConfig(**kwargs)

        @staticmethod
        def from_uri(**kwargs):
            return DummyConfig(**kwargs)

    class DummyThinkingLevel:
        LOW = "LOW"
        MEDIUM = "MEDIUM"
        HIGH = "HIGH"
        MINIMAL = "MINIMAL"

    class DummyProminentPeople:
        ALLOW_PROMINENT_PEOPLE = "ALLOW_PROMINENT_PEOPLE"
        BLOCK_PROMINENT_PEOPLE = "BLOCK_PROMINENT_PEOPLE"

    class DummyAPIError(Exception):
        def __init__(self, code, response_json, response=None):
            self.code = code
            self.details = response_json
            self.response = response
            self.status = ""
            super().__init__(str(response_json))

    genai_stub.__version__ = "3.8.0"
    genai_stub.Client = DummyClient
    genai_stub.types = pytypes.SimpleNamespace(
        ImageConfig=DummyConfig,
        ImageMetadata=DummyConfig,
        GenerateContentConfig=DummyConfig,
        HttpOptions=DummyConfig,
        ThinkingConfig=DummyConfig,
        Tool=DummyConfig,
        GoogleSearch=DummyConfig,
        SearchTypes=DummyConfig,
        WebSearch=DummyConfig,
        ImageSearch=DummyConfig,
        ThinkingLevel=DummyThinkingLevel,
        ProminentPeople=DummyProminentPeople,
        Part=DummyPart,
    )
    genai_errors_stub = pytypes.ModuleType("google.genai.errors")
    genai_errors_stub.APIError = DummyAPIError
    genai_errors_stub.ClientError = DummyAPIError
    genai_errors_stub.ServerError = DummyAPIError
    genai_stub.errors = genai_errors_stub
    google_stub.genai = genai_stub
    sys.modules["google.genai"] = genai_stub
    sys.modules["google.genai.errors"] = genai_errors_stub

    if "comfy_api.latest" not in sys.modules:
        comfy_api_stub = pytypes.ModuleType("comfy_api")
        latest_stub = pytypes.ModuleType("comfy_api.latest")

        class ControlAfterGenerate:
            fixed = "fixed"
            increment = "increment"
            decrement = "decrement"
            randomize = "randomize"

        class Hidden:
            unique_id = "UNIQUE_ID"
            prompt = "PROMPT"
            extra_pnginfo = "EXTRA_PNGINFO"
            dynprompt = "DYNPROMPT"

        class UploadType:
            image = "image_upload"
            audio = "audio_upload"
            video = "video_upload"
            model = "file_upload"

        class FolderType:
            input = "input"
            output = "output"
            temp = "temp"

        class RemoteOptions:
            def __init__(self, route, refresh_button, control_after_refresh="first", timeout=None, max_retries=None, refresh=None):
                self.route = route
                self.refresh_button = refresh_button
                self.control_after_refresh = control_after_refresh
                self.timeout = timeout
                self.max_retries = max_retries
                self.refresh = refresh

        class StubInput:
            def __init__(self, id, **kwargs):
                self.id = id
                self.display_name = kwargs.get("display_name")
                self.optional = kwargs.get("optional", False)
                self.tooltip = kwargs.get("tooltip")
                self.extra_dict = kwargs.get("extra_dict")
                self.kwargs = kwargs

        class StubOutput:
            def __init__(self, id=None, display_name=None, tooltip=None, is_output_list=False, **kwargs):
                self.id = id
                self.display_name = display_name
                self.tooltip = tooltip
                self.is_output_list = is_output_list
                self.kwargs = kwargs

        def make_type(io_type):
            class _Type:
                class Input(StubInput):
                    def __init__(self, id, **kwargs):
                        super().__init__(id, **kwargs)
                        self.io_type = io_type

                class Output(StubOutput):
                    def __init__(self, id=None, display_name=None, tooltip=None, is_output_list=False, **kwargs):
                        super().__init__(id=id, display_name=display_name, tooltip=tooltip, is_output_list=is_output_list, **kwargs)
                        self.io_type = io_type

            _Type.io_type = io_type
            return _Type

        class ComboType(make_type("COMBO")):
            class Input(StubInput):
                def __init__(self, id, options=None, **kwargs):
                    super().__init__(id, **kwargs)
                    self.io_type = "COMBO"
                    self.options = list(options or [])

        class StringType(make_type("STRING")):
            class Input(StubInput):
                def __init__(
                    self,
                    id,
                    display_name=None,
                    optional=False,
                    tooltip=None,
                    lazy=None,
                    multiline=False,
                    placeholder=None,
                    default=None,
                    dynamic_prompts=None,
                    socketless=None,
                    force_input=None,
                    extra_dict=None,
                    raw_link=None,
                    advanced=None,
                ):
                    kwargs = {
                        "display_name": display_name,
                        "optional": optional,
                        "tooltip": tooltip,
                        "lazy": lazy,
                        "multiline": multiline,
                        "placeholder": placeholder,
                        "default": default,
                        "dynamic_prompts": dynamic_prompts,
                        "socketless": socketless,
                        "force_input": force_input,
                        "extra_dict": extra_dict,
                        "raw_link": raw_link,
                        "advanced": advanced,
                    }
                    super().__init__(
                        id,
                        **{key: value for key, value in kwargs.items() if value is not None},
                    )
                    self.io_type = "STRING"

        class DynamicComboType:
            class Option:
                def __init__(self, key, inputs):
                    self.key = key
                    self.inputs = inputs

            class Input(StubInput):
                def __init__(self, id, options=None, **kwargs):
                    super().__init__(id, **kwargs)
                    self.io_type = "COMFY_DYNAMICCOMBO_V3"
                    self.options = list(options or [])

        def Custom(io_type):
            return make_type(io_type)

        class Schema:
            def __init__(self, node_id, display_name=None, category="sd", inputs=None, outputs=None, hidden=None, is_output_node=False, is_input_list=False, not_idempotent=False, **kwargs):
                self.node_id = node_id
                self.display_name = display_name
                self.category = category
                self.inputs = list(inputs or [])
                self.outputs = list(outputs or [])
                self.hidden = list(hidden or [])
                self.is_output_node = is_output_node
                self.is_input_list = is_input_list
                self.not_idempotent = not_idempotent
                self.kwargs = kwargs

            def get_v1_info(self, include_hidden=False):
                required = {}
                optional = {}

                for item in self.inputs:
                    meta = {key: value for key, value in item.kwargs.items() if key != "optional"}
                    extra_dict = meta.pop("extra_dict", None)
                    if isinstance(extra_dict, dict):
                        meta.update(extra_dict)
                    if getattr(item, "io_type", None) == "COMBO":
                        io_definition = list(getattr(item, "options", []))
                    else:
                        io_definition = getattr(item, "io_type", None)
                        if hasattr(item, "options"):
                            meta["options"] = list(item.options)

                    target = optional if getattr(item, "optional", False) else required
                    target[item.id] = [io_definition, meta]

                return {
                    "input": {
                        "required": required,
                        "optional": optional,
                    },
                    "input_order": {
                        "required": list(required.keys()),
                        "optional": list(optional.keys()),
                    },
                }

        class NodeOutput:
            def __init__(self, *args, **kwargs):
                self.args = args
                self.result = args if args else None
                self.ui = kwargs.get("ui")
                self.expand = kwargs.get("expand")
                self.block_execution = kwargs.get("block_execution")

        class ComfyNode:
            pass

        class ComfyExtension:
            async def on_load(self):
                return None

            async def get_node_list(self):
                raise NotImplementedError

        io_namespace = pytypes.SimpleNamespace(
            Boolean=make_type("BOOLEAN"),
            Combo=ComboType,
            ComfyNode=ComfyNode,
            ControlAfterGenerate=ControlAfterGenerate,
            Custom=Custom,
            DynamicCombo=DynamicComboType,
            FolderType=FolderType,
            Float=make_type("FLOAT"),
            Hidden=Hidden,
            Image=make_type("IMAGE"),
            Int=make_type("INT"),
            Mask=make_type("MASK"),
            NodeOutput=NodeOutput,
            RemoteOptions=RemoteOptions,
            Schema=Schema,
            String=StringType,
            UploadType=UploadType,
        )

        latest_stub.ComfyExtension = ComfyExtension
        latest_stub.IO = io_namespace
        latest_stub.io = io_namespace
        comfy_api_stub.latest = latest_stub
        sys.modules["comfy_api"] = comfy_api_stub
        sys.modules["comfy_api.latest"] = latest_stub


install_test_stubs()

import torch

with mock.patch(
    "urllib.request.urlopen",
    side_effect=AssertionError("package import must not access the network"),
) as import_urlopen:
    nodes_module = importlib.import_module("nodes")
    gemini_service_module = importlib.import_module("gemini_image_service")
    package_module = importlib.import_module(PACKAGE_NAME)
import_urlopen.assert_not_called()

BurveCharacterPlanner = nodes_module.BurveCharacterPlanner
BurveCharacterRaceDetails = nodes_module.BurveCharacterRaceDetails
BurveGoogleImageGen = nodes_module.BurveGoogleImageGen
BurveVertexImageGen = nodes_module.BurveVertexImageGen
BurveDebugGeminiKey = nodes_module.BurveDebugGeminiKey
BurveDebugVertexAuth = nodes_module.BurveDebugVertexAuth
BurveCropMaskLoad = nodes_module.BurveCropMaskLoad
BurveCropMaskApply = nodes_module.BurveCropMaskApply
BurveImageInfo = nodes_module.BurveImageInfo
BurveSaveGeneratedImage = nodes_module.BurveSaveGeneratedImage
BurvePromptSelector14 = nodes_module.BurvePromptSelector14
CHARACTER_GEN_PIPE_KIND = nodes_module.CHARACTER_GEN_PIPE_KIND
CHARACTER_GEN_PIPE_VERSION = nodes_module.CHARACTER_GEN_PIPE_VERSION
GENERATED_IMAGE_PIPE_KIND = nodes_module.GENERATED_IMAGE_PIPE_KIND
GENERATED_IMAGE_PIPE_VERSION = nodes_module.GENERATED_IMAGE_PIPE_VERSION
CROP_REGION_PIPE_KIND = nodes_module.CROP_REGION_PIPE_KIND
CROP_REGION_PIPE_VERSION = nodes_module.CROP_REGION_PIPE_VERSION
CHARACTER_RACE_PIPE_KIND = nodes_module.CHARACTER_RACE_PIPE_KIND
CHARACTER_RACE_PIPE_VERSION = nodes_module.CHARACTER_RACE_PIPE_VERSION
from character_planner import build_character_plan, resolve_reference_manifest


def make_ui_values(**overrides):
    values = {
        "gender": "female",
        "age_years": 25,
        "race": "human",
        "custom_race": "",
        "height_cm": 170,
        "weight_kg": 58,
        "bust_cm": 90,
        "underbust_cm": 74,
        "waist_cm": 64,
        "full_hip_cm": 95,
        "male_chest_cm": 102,
        "body_frame_preset": "balanced",
        "male_body_frame_preset": "balanced",
        "skin_tone": "light_medium",
        "custom_skin_tone": "",
        "undertone": "neutral",
        "hair_color": "dark_blonde",
        "custom_hair_color": "",
        "hair_length": "long",
        "musculature_tone": 0.35,
        "body_fat": 0.28,
        "pose": "neutral_a_pose",
        "outfit_variant": "classic_triangle",
        "male_outfit_variant": "classic_brief",
        "outfit_color": "neutral_gray",
        "use_face_reference": False,
        "face_reference_strength": 0.9,
    }
    values.update(overrides)
    return values


def make_race_pipe(**overrides):
    traits = {
        "ears": "",
        "horns": "",
        "wings": "",
        "tail": "",
        "legs_feet": "",
        "skin_surface": "",
        "head_features": "",
        "hands_arms": "",
        "extra_notes": "",
    }
    traits.update(overrides.pop("traits", {}))
    payload = {
        "kind": CHARACTER_RACE_PIPE_KIND,
        "version": CHARACTER_RACE_PIPE_VERSION,
        "race_name": "",
        "traits": traits,
        "summary": "Race name: none",
    }
    payload.update(overrides)
    return payload


class BundledLocalDataTests(unittest.TestCase):
    def _assert_valid_data_is_read_without_writing(self, constant_name, loader, payload):
        with tempfile.TemporaryDirectory() as temp_dir:
            path = os.path.join(temp_dir, "data.json")
            encoded = json.dumps(payload, indent=2).encode("utf-8")
            with open(path, "wb") as handle:
                handle.write(encoded)

            before_stat = os.stat(path)
            with mock.patch.object(nodes_module, constant_name, path):
                self.assertEqual(loader(), payload)

            with open(path, "rb") as handle:
                self.assertEqual(handle.read(), encoded)
            self.assertEqual(os.stat(path).st_mtime_ns, before_stat.st_mtime_ns)

    def test_bundled_instruction_and_prompt_data_are_read_only(self):
        cases = (
            (
                "INSTRUCTIONS_FILE",
                nodes_module.load_instructions,
                {"version": 7, "presets": [{"title": "Safe", "system": "Use bundled data."}]},
            ),
            (
                "PROMPTS_FILE",
                nodes_module.load_prompts,
                {"version": 9, "prompts": [{"title": "Safe", "category": "Test", "system": "Hello"}]},
            ),
        )
        for constant_name, loader, payload in cases:
            with self.subTest(loader=loader.__name__):
                self._assert_valid_data_is_read_without_writing(constant_name, loader, payload)

    def test_missing_bundled_data_returns_defaults_without_creating_files(self):
        cases = (
            ("INSTRUCTIONS_FILE", nodes_module.load_instructions, {"version": 0, "presets": []}),
            ("PROMPTS_FILE", nodes_module.load_prompts, {"version": 0, "prompts": []}),
        )
        with tempfile.TemporaryDirectory() as temp_dir:
            for index, (constant_name, loader, expected) in enumerate(cases):
                path = os.path.join(temp_dir, f"missing-{index}.json")
                with self.subTest(loader=loader.__name__):
                    with mock.patch.object(nodes_module, constant_name, path):
                        self.assertEqual(loader(), expected)
                    self.assertFalse(os.path.exists(path))

    def test_malformed_bundled_data_returns_defaults_without_rewriting_files(self):
        cases = (
            ("INSTRUCTIONS_FILE", nodes_module.load_instructions, {"version": 0, "presets": []}),
            ("PROMPTS_FILE", nodes_module.load_prompts, {"version": 0, "prompts": []}),
        )
        with tempfile.TemporaryDirectory() as temp_dir:
            for index, (constant_name, loader, expected) in enumerate(cases):
                path = os.path.join(temp_dir, f"malformed-{index}.json")
                malformed = b"{not valid json"
                with open(path, "wb") as handle:
                    handle.write(malformed)

                with self.subTest(loader=loader.__name__):
                    with mock.patch.object(nodes_module, constant_name, path):
                        self.assertEqual(loader(), expected)
                    with open(path, "rb") as handle:
                        self.assertEqual(handle.read(), malformed)


class BurvePromptSelector14Tests(unittest.TestCase):
    def setUp(self):
        self.node = BurvePromptSelector14()
        self.prompts = {f"prompt_{index}": f"Prompt {index}" for index in range(1, 15)}

    def _assert_queue_apis_untouched(self, action):
        interrupt = mock.Mock(name="interrupt_current_processing")
        wipe = mock.Mock(name="prompt_queue.wipe")
        fake_management = pytypes.ModuleType("comfy.model_management")
        fake_management.interrupt_current_processing = interrupt
        fake_server = pytypes.ModuleType("server")
        fake_server.PromptServer = pytypes.SimpleNamespace(
            instance=pytypes.SimpleNamespace(prompt_queue=pytypes.SimpleNamespace(wipe=wipe))
        )

        with mock.patch.dict(
            sys.modules,
            {"comfy.model_management": fake_management, "server": fake_server},
        ):
            action()

        interrupt.assert_not_called()
        wipe.assert_not_called()

    def test_select_returns_requested_prompt_and_index(self):
        self.assertEqual(
            self.node.select(index=6, error_on_empty=True, **self.prompts),
            ("Prompt 6", 6),
        )

    def test_invalid_index_raises_without_interrupting_or_wiping_queue(self):
        def action():
            with self.assertRaisesRegex(ValueError, "Index 15 is out of bounds"):
                self.node.select(index=15, error_on_empty=True, **self.prompts)

        self._assert_queue_apis_untouched(action)

    def test_required_empty_prompt_raises_without_interrupting_or_wiping_queue(self):
        prompts = dict(self.prompts, prompt_4="   ")

        def action():
            with self.assertRaisesRegex(ValueError, "Prompt 4 is empty"):
                self.node.select(index=4, error_on_empty=True, **prompts)

        self._assert_queue_apis_untouched(action)

    def test_empty_prompt_is_returned_when_error_is_disabled(self):
        prompts = dict(self.prompts, prompt_4="")
        self.assertEqual(
            self.node.select(index=4, error_on_empty=False, **prompts),
            ("", 4),
        )


class CharacterPlannerHelperTests(unittest.TestCase):
    def test_default_female_plan_compilation(self):
        result = build_character_plan(make_ui_values())

        self.assertIn("Identity:", result["prompt"])
        self.assertIn('"gender": "female"', result["prompt"])
        self.assertEqual(result["system_instructions"], "")
        self.assertEqual(result["plan"]["identity"]["gender"], "female")
        self.assertEqual(result["plan"]["identity"]["age_years"], 25)
        self.assertEqual(result["plan"]["identity"]["race"]["base"], "human")
        self.assertIn("Gender: female", result["summary"])
        self.assertIn("Age: 25 (adult)", result["summary"])
        self.assertIn("Race: human", result["summary"])
        self.assertIn("Fantasy traits: none", result["summary"])
        self.assertIn("Custom text overrides: none", result["summary"])

    def test_age_group_derivation(self):
        result = build_character_plan(make_ui_values(age_years=42))

        self.assertEqual(result["plan"]["identity"]["age_group"], "mature_adult")
        self.assertIn("Age: 42 (mature_adult)", result["summary"])

    def test_underage_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "identity.age_years must be an integer between 18 and 80."):
            build_character_plan(make_ui_values(age_years=17))

    def test_deep_merge_nested_override(self):
        result = build_character_plan(
            make_ui_values(),
            plan_overrides_json=json.dumps(
                {
                    "body": {
                        "frame": {
                            "pelvis_width": 0.61,
                        }
                    }
                }
            ),
        )

        self.assertEqual(result["plan"]["body"]["frame"]["pelvis_width"], 0.61)
        self.assertEqual(result["plan"]["body"]["frame"]["shoulder_breadth"], 0.52)

    def test_json_wrapper_is_stripped(self):
        wrapped = "<JSON>{\"rendering\": {\"lighting\": {\"shadow_strength\": 0.18}}}</JSON>"
        result = build_character_plan(make_ui_values(), plan_overrides_json=wrapped)

        self.assertEqual(result["plan"]["rendering"]["lighting"]["shadow_strength"], 0.18)
        self.assertIn("Overrides applied: yes", result["summary"])

    def test_invalid_json_is_rejected(self):
        with self.assertRaises(ValueError):
            build_character_plan(make_ui_values(), plan_overrides_json="{not valid json}")

    def test_unsupported_key_warning_reporting(self):
        result = build_character_plan(
            make_ui_values(),
            plan_overrides_json=json.dumps(
                {
                    "custom_section": {"foo": 1},
                    "body": {"custom_ratio": 0.5},
                }
            ),
        )

        self.assertIn("custom_section", result["unknown_paths"])
        self.assertIn("body.custom_ratio", result["unknown_paths"])
        self.assertIn("Unsupported override keys not mapped by the prompt compiler", result["summary"])

    def test_face_first_reference_ordering(self):
        manifest = resolve_reference_manifest(
            use_face_reference=True,
            face_reference_present=True,
            extra_reference_batch_sizes=[2, 1],
        )

        self.assertEqual(manifest["reference_labels"][0], "face_reference")
        self.assertEqual(manifest["count"], 4)

    def test_reference_manifest_truncates_to_fourteen(self):
        manifest = resolve_reference_manifest(
            use_face_reference=True,
            face_reference_present=True,
            extra_reference_batch_sizes=[10, 10],
        )

        self.assertEqual(manifest["count"], 14)
        self.assertTrue(manifest["truncated"])
        self.assertIn("Reference images truncated from 21 to 14", manifest["warnings"][0])

    def test_outfit_variant_change_does_not_mutate_body_metrics(self):
        base_result = build_character_plan(make_ui_values(outfit_variant="classic_triangle"))
        variant_result = build_character_plan(make_ui_values(outfit_variant="halter_contour"))

        self.assertEqual(base_result["plan"]["body"]["measurements"], variant_result["plan"]["body"]["measurements"])
        self.assertNotEqual(base_result["plan"]["base_outfit"]["variant"], variant_result["plan"]["base_outfit"]["variant"])

    def test_face_lock_activates_with_connected_face(self):
        result = build_character_plan(
            make_ui_values(use_face_reference=True),
            face_reference_present=True,
            extra_reference_batch_sizes=[1],
        )

        self.assertTrue(result["face_lock_active"])
        self.assertIn("exact facial features and identity", result["system_instructions"])
        self.assertIn("Face lock: active", result["summary"])

    def test_custom_hair_color_overrides_dropdown_value(self):
        result = build_character_plan(make_ui_values(custom_hair_color="pink"))

        self.assertEqual(result["plan"]["hair"]["scalp_hair"]["color"], "pink")
        self.assertEqual(result["custom_text_overrides_applied"], ["hair_color"])
        self.assertIn("Custom text overrides: hair_color", result["summary"])

    def test_custom_skin_tone_overrides_dropdown_value(self):
        result = build_character_plan(make_ui_values(custom_skin_tone="green"))

        self.assertEqual(result["plan"]["identity"]["skin_tone"]["base"], "green")
        self.assertEqual(result["custom_text_overrides_applied"], ["skin_tone"])
        self.assertIn("Custom text overrides: skin_tone", result["summary"])

    def test_custom_race_overrides_dropdown_value(self):
        result = build_character_plan(make_ui_values(race="elf", custom_race="moon_elf"))

        self.assertEqual(result["plan"]["identity"]["race"]["base"], "moon_elf")
        self.assertEqual(result["custom_text_overrides_applied"], ["race"])
        self.assertIn("Custom text overrides: race", result["summary"])

    def test_blank_custom_text_overrides_are_ignored(self):
        result = build_character_plan(
            make_ui_values(custom_hair_color="   ", custom_skin_tone="\n\t", custom_race=" ")
        )

        self.assertEqual(result["plan"]["hair"]["scalp_hair"]["color"], "dark_blonde")
        self.assertEqual(result["plan"]["identity"]["skin_tone"]["base"], "light_medium")
        self.assertEqual(result["plan"]["identity"]["race"]["base"], "human")
        self.assertEqual(result["custom_text_overrides_applied"], [])
        self.assertIn("Custom text overrides: none", result["summary"])

    def test_plan_overrides_json_still_wins_over_custom_text_and_race_pipe(self):
        result = build_character_plan(
            make_ui_values(custom_hair_color="pink", custom_skin_tone="green", custom_race="fae"),
            plan_overrides_json=json.dumps(
                {
                    "hair": {
                        "scalp_hair": {
                            "color": "silver",
                        }
                    },
                    "identity": {
                        "skin_tone": {
                            "base": "blue",
                        },
                        "race": {
                            "base": "vampire",
                        },
                    },
                    "fantasy_traits": {
                        "wings": "spectral",
                    },
                }
            ),
            race_override_pipe=make_race_pipe(race_name="dragonkin", traits={"wings": "dragon_membrane"}),
        )

        self.assertEqual(result["plan"]["hair"]["scalp_hair"]["color"], "silver")
        self.assertEqual(result["plan"]["identity"]["skin_tone"]["base"], "blue")
        self.assertEqual(result["plan"]["identity"]["race"]["base"], "vampire")
        self.assertEqual(result["plan"]["fantasy_traits"]["wings"], "spectral")
        self.assertEqual(result["custom_text_overrides_applied"], ["hair_color", "skin_tone", "race"])

    def test_gender_female_keeps_female_chest_and_outfit(self):
        result = build_character_plan(make_ui_values(gender="female"))

        self.assertEqual(result["plan"]["avatar_type"], "adult_female_photorealistic")
        self.assertIn("chest", result["plan"])
        self.assertNotIn("male_torso", result["plan"])
        self.assertNotEqual(result["plan"]["base_outfit"]["top"]["type"], "none")
        self.assertEqual(
            result["ignored_gender_specific_controls"],
            ["male_chest_cm", "male_body_frame_preset", "male_outfit_variant"],
        )

    def test_gender_male_uses_male_torso_and_no_top(self):
        result = build_character_plan(
            make_ui_values(
                gender="male",
                male_body_frame_preset="v_taper",
                male_outfit_variant="square_cut",
                male_chest_cm=108,
            )
        )

        self.assertEqual(result["plan"]["avatar_type"], "adult_male_photorealistic")
        self.assertIn("male_torso", result["plan"])
        self.assertNotIn("chest", result["plan"])
        self.assertEqual(result["plan"]["male_torso"]["measurements"]["chest_cm"], 108)
        self.assertEqual(result["plan"]["base_outfit"]["variant"], "square_cut")
        self.assertEqual(result["plan"]["base_outfit"]["top"]["type"], "none")
        self.assertIn("Gender: male", result["summary"])
        self.assertIn(
            "Ignored gender-specific controls: bust_cm, underbust_cm, body_frame_preset, outfit_variant",
            result["summary"],
        )

    def test_male_plan_with_bra_override_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "male plans must keep base_outfit.top.type set to 'none'."):
            build_character_plan(
                make_ui_values(gender="male"),
                plan_overrides_json=json.dumps(
                    {
                        "base_outfit": {
                            "top": {
                                "type": "triangle_bikini",
                            }
                        }
                    }
                ),
            )

    def test_race_pipe_traits_are_merged(self):
        result = build_character_plan(
            make_ui_values(),
            race_override_pipe=make_race_pipe(
                race_name="tiefling",
                traits={
                    "horns": "ram",
                    "wings": "bat_leather",
                },
            ),
        )

        self.assertEqual(result["plan"]["identity"]["race"]["base"], "tiefling")
        self.assertEqual(result["plan"]["fantasy_traits"]["horns"], "ram")
        self.assertEqual(result["plan"]["fantasy_traits"]["wings"], "bat_leather")
        self.assertIn("Race: tiefling", result["summary"])
        self.assertIn("Fantasy traits: horns=ram, wings=bat_leather", result["summary"])

    def test_malformed_race_pipe_is_rejected(self):
        malformed = make_race_pipe(kind="wrong.kind")

        with self.assertRaisesRegex(ValueError, "Invalid race_override_pipe: unexpected kind."):
            build_character_plan(make_ui_values(), race_override_pipe=malformed)


class CharacterPlannerNodeTests(unittest.TestCase):
    def test_planner_emits_character_pipe(self):
        planner = BurveCharacterPlanner()

        outputs = planner.build(**make_ui_values())
        prompt, system_instructions, reference_images, character_plan_json, summary, character_pipe = outputs

        self.assertEqual(len(outputs), 6)
        self.assertEqual(character_pipe["kind"], CHARACTER_GEN_PIPE_KIND)
        self.assertEqual(character_pipe["version"], CHARACTER_GEN_PIPE_VERSION)
        self.assertEqual(character_pipe["prompt"], prompt)
        self.assertEqual(character_pipe["system_instructions"], system_instructions)
        self.assertIs(character_pipe["reference_images"], reference_images)
        self.assertEqual(character_pipe["character_plan_json"], character_plan_json)
        self.assertEqual(character_pipe["summary"], summary)

    def test_planner_preserves_first_five_outputs(self):
        planner = BurveCharacterPlanner()
        expected = build_character_plan(make_ui_values())

        outputs = planner.build(**make_ui_values())

        self.assertEqual(outputs[0], expected["prompt"])
        self.assertEqual(outputs[1], expected["system_instructions"])
        self.assertEqual(outputs[2], [])
        self.assertEqual(outputs[3], expected["character_plan_json"])
        self.assertEqual(outputs[4], expected["summary"])

    def test_input_types_place_custom_overrides_next_to_controls(self):
        required_keys = list(BurveCharacterPlanner.INPUT_TYPES()["required"].keys())

        self.assertEqual(required_keys[required_keys.index("race") + 1], "custom_race")
        self.assertEqual(required_keys[required_keys.index("skin_tone") + 1], "custom_skin_tone")
        self.assertEqual(required_keys[required_keys.index("hair_color") + 1], "custom_hair_color")


class CharacterRaceDetailsNodeTests(unittest.TestCase):
    def test_race_details_node_emits_valid_pipe(self):
        node = BurveCharacterRaceDetails()

        race_override_pipe, race_override_json, summary = node.build(
            race_name="demon",
            custom_race_name="",
            ears="none",
            custom_ears="",
            horns="ram",
            custom_horns="",
            wings="bat_leather",
            custom_wings="",
            tail="none",
            custom_tail="",
            legs_feet="none",
            custom_legs_feet="",
            skin_surface="none",
            custom_skin_surface="",
            head_features="fangs",
            custom_head_features="",
            hands_arms="claws",
            custom_hands_arms="",
            extra_notes="",
        )

        self.assertEqual(race_override_pipe["kind"], CHARACTER_RACE_PIPE_KIND)
        self.assertEqual(race_override_pipe["version"], CHARACTER_RACE_PIPE_VERSION)
        self.assertEqual(race_override_pipe["race_name"], "demon")
        self.assertEqual(race_override_pipe["traits"]["horns"], "ram")
        self.assertEqual(race_override_pipe["traits"]["wings"], "bat_leather")
        self.assertEqual(json.loads(race_override_json)["race_name"], "demon")
        self.assertIn("Active traits: horns=ram, wings=bat_leather", summary)

    def test_race_details_custom_fields_override_dropdowns(self):
        node = BurveCharacterRaceDetails()

        race_override_pipe, _, summary = node.build(
            race_name="angel",
            custom_race_name="custom_seraph",
            ears="pointed_elf",
            custom_ears="custom ears",
            horns="none",
            custom_horns="crown horns of light",
            wings="large_feathered",
            custom_wings="",
            tail="none",
            custom_tail="",
            legs_feet="none",
            custom_legs_feet="",
            skin_surface="none",
            custom_skin_surface="",
            head_features="none",
            custom_head_features="",
            hands_arms="none",
            custom_hands_arms="",
            extra_notes="floating halo",
        )

        self.assertEqual(race_override_pipe["race_name"], "custom_seraph")
        self.assertEqual(race_override_pipe["traits"]["ears"], "custom ears")
        self.assertEqual(race_override_pipe["traits"]["horns"], "crown horns of light")
        self.assertEqual(race_override_pipe["traits"]["wings"], "large_feathered")
        self.assertEqual(race_override_pipe["traits"]["extra_notes"], "floating halo")
        self.assertIn("Custom text overrides: race_name, ears, horns, extra_notes", summary)

    def test_race_details_none_and_blank_custom_leaves_traits_unset(self):
        node = BurveCharacterRaceDetails()

        race_override_pipe, _, summary = node.build(
            race_name="none",
            custom_race_name="",
            ears="none",
            custom_ears="",
            horns="none",
            custom_horns="",
            wings="none",
            custom_wings="",
            tail="none",
            custom_tail="",
            legs_feet="none",
            custom_legs_feet="",
            skin_surface="none",
            custom_skin_surface="",
            head_features="none",
            custom_head_features="",
            hands_arms="none",
            custom_hands_arms="",
            extra_notes="",
        )

        self.assertEqual(race_override_pipe["race_name"], "")
        self.assertTrue(all(value == "" for value in race_override_pipe["traits"].values()))
        self.assertIn("Active traits: none", summary)


class SharedImageGenResolverTestMixin:
    NodeClass = None

    def setUp(self):
        self.node = self.NodeClass()
        self.pipe_reference = torch.ones((1, 2, 2, 3))
        self.direct_reference = torch.zeros((1, 2, 2, 3))
        self.character_pipe = {
            "kind": CHARACTER_GEN_PIPE_KIND,
            "version": CHARACTER_GEN_PIPE_VERSION,
            "prompt": "pipe prompt",
            "system_instructions": "pipe system",
            "reference_images": [self.pipe_reference],
            "character_plan_json": "{\"avatar_type\": \"adult_female_photorealistic\"}",
            "summary": "Gender: female\nFace lock: inactive",
        }

    class _FakeClient:
        def __init__(self, response):
            self.response = response
            self.models = self
            self.last_call = None

        def generate_content(self, model, contents, config):
            self.last_call = {
                "model": model,
                "contents": contents,
                "config": config,
            }
            return self.response

    @staticmethod
    def _make_candidate(parts, finish_reason=None, safety_ratings=None):
        return pytypes.SimpleNamespace(
            content=pytypes.SimpleNamespace(parts=parts),
            finish_reason=finish_reason,
            safety_ratings=safety_ratings,
        )

    def test_resolver_uses_pipe_values_when_direct_inputs_are_blank(self):
        resolved = self.node._resolve_generation_inputs(
            prompt="",
            system_instructions="",
            reference_images=None,
            character_pipe=self.character_pipe,
        )

        self.assertEqual(resolved["prompt"], "pipe prompt")
        self.assertEqual(resolved["system_instructions"], "pipe system")
        self.assertIs(resolved["reference_images"], self.character_pipe["reference_images"])
        self.assertEqual(resolved["character_plan_json"], self.character_pipe["character_plan_json"])
        self.assertEqual(resolved["planner_summary"], self.character_pipe["summary"])
        self.assertFalse(resolved["ignored_direct_inputs"])

    def test_resolver_pipe_overrides_direct_prompt(self):
        resolved = self.node._resolve_generation_inputs(
            prompt="direct prompt",
            system_instructions="",
            reference_images=None,
            character_pipe=self.character_pipe,
        )

        self.assertEqual(resolved["prompt"], "pipe prompt")
        self.assertTrue(resolved["ignored_direct_inputs"])

    def test_resolver_pipe_overrides_direct_system_instructions(self):
        resolved = self.node._resolve_generation_inputs(
            prompt="direct prompt",
            system_instructions="direct system",
            reference_images=None,
            character_pipe=self.character_pipe,
        )

        self.assertEqual(resolved["system_instructions"], "pipe system")
        self.assertTrue(resolved["ignored_direct_inputs"])

    def test_resolver_pipe_overrides_direct_reference_images(self):
        direct_reference_images = [self.direct_reference]

        resolved = self.node._resolve_generation_inputs(
            prompt="direct prompt",
            system_instructions="",
            reference_images=direct_reference_images,
            character_pipe=self.character_pipe,
        )

        self.assertIs(resolved["reference_images"], self.character_pipe["reference_images"])
        self.assertTrue(resolved["ignored_direct_inputs"])

    def test_resolver_without_pipe_preserves_direct_input_behavior(self):
        direct_reference_images = [self.direct_reference]

        resolved = self.node._resolve_generation_inputs(
            prompt="direct prompt",
            system_instructions="direct system",
            reference_images=direct_reference_images,
            character_pipe=None,
        )

        self.assertEqual(resolved["prompt"], "direct prompt")
        self.assertEqual(resolved["system_instructions"], "direct system")
        self.assertIs(resolved["reference_images"], direct_reference_images)
        self.assertFalse(resolved["ignored_direct_inputs"])

    def test_resolver_rejects_empty_prompt_without_pipe_prompt(self):
        empty_prompt_pipe = dict(self.character_pipe, prompt="   ")

        with self.assertRaisesRegex(ValueError, "Prompt is empty. Provide a prompt or connect character_pipe."):
            self.node._resolve_generation_inputs(
                prompt="",
                system_instructions="",
                reference_images=None,
                character_pipe=empty_prompt_pipe,
            )

    def test_resolver_rejects_unexpected_pipe_kind(self):
        malformed_pipe = dict(self.character_pipe, kind="wrong.kind")

        with self.assertRaisesRegex(ValueError, "Invalid character_pipe: unexpected kind."):
            self.node._resolve_generation_inputs(
                prompt="",
                system_instructions="",
                reference_images=None,
                character_pipe=malformed_pipe,
            )

    def test_resolver_rejects_unsupported_pipe_version(self):
        malformed_pipe = dict(self.character_pipe, version=999)

        with self.assertRaisesRegex(ValueError, "Invalid character_pipe: unsupported version."):
            self.node._resolve_generation_inputs(
                prompt="",
                system_instructions="",
                reference_images=None,
                character_pipe=malformed_pipe,
            )

    def test_generate_image_appends_override_note_and_planner_summary(self):
        class FakeResponse:
            candidates = None
            parts = []

        class FakeClient:
            last_call = None

            def __init__(self, api_key):
                self.api_key = api_key
                self.models = self

            def generate_content(self, model, contents, config):
                FakeClient.last_call = {
                    "model": model,
                    "contents": contents,
                    "config": config,
                }
                return FakeResponse()

        pipe_without_refs = dict(self.character_pipe, reference_images=None)
        with mock.patch.object(self.node, "_get_provider_auth_error", return_value=None):
            with mock.patch.object(self.node, "_build_client", return_value=FakeClient("test-key")):
                image, thinking_image, thinking_process, system_messages, generated_image_pipe, *_ = self.node.generate_image(
                    prompt="direct prompt",
                    model="gemini-2.5-flash-image",
                    seed=123,
                    system_instructions="direct system",
                    reference_images=None,
                    character_pipe=pipe_without_refs,
                )

        self.assertEqual(FakeClient.last_call["contents"][0], "pipe prompt")
        self.assertIn(
            "character_pipe is connected; ignoring direct prompt, system_instructions, and reference image inputs.",
            system_messages,
        )
        self.assertIn("Planner summary:\nGender: female", system_messages)
        self.assertTrue(torch.is_tensor(image))
        self.assertTrue(torch.is_tensor(thinking_image))
        self.assertEqual(
            thinking_process,
            gemini_service_module.THINKING_PROCESS_DEFAULT,
        )
        self.assertEqual(generated_image_pipe["kind"], nodes_module.GENERATED_IMAGE_PIPE_KIND)

    def test_generate_image_skips_override_note_when_no_direct_inputs_were_ignored(self):
        class FakeResponse:
            candidates = None
            parts = []

        class FakeClient:
            last_call = None

            def __init__(self, api_key):
                self.api_key = api_key
                self.models = self

            def generate_content(self, model, contents, config):
                FakeClient.last_call = {
                    "model": model,
                    "contents": contents,
                    "config": config,
                }
                return FakeResponse()

        pipe_without_refs = dict(self.character_pipe, reference_images=None)
        with mock.patch.object(self.node, "_get_provider_auth_error", return_value=None):
            with mock.patch.object(self.node, "_build_client", return_value=FakeClient("test-key")):
                _, _, _, system_messages, _, *_ = self.node.generate_image(
                    prompt="",
                    model="gemini-2.5-flash-image",
                    seed=123,
                    system_instructions="",
                    reference_images=None,
                    character_pipe=pipe_without_refs,
                )

        self.assertNotIn("ignoring direct prompt", system_messages)
        self.assertIn("Planner summary:\nGender: female", system_messages)

    def test_gemini_25_requests_text_and_image_modalities(self):
        response = pytypes.SimpleNamespace(candidates=None, parts=[])
        fake_client = self._FakeClient(response)

        with mock.patch.object(self.node, "_get_provider_auth_error", return_value=None):
            with mock.patch.object(self.node, "_build_client", return_value=fake_client):
                self.node.generate_image(
                    prompt="prompt",
                    model="gemini-2.5-flash-image",
                    seed=123,
                    system_instructions="",
                    reference_images=None,
                    character_pipe=None,
                )

        self.assertEqual(fake_client.last_call["config"].response_modalities, ["TEXT", "IMAGE"])

    def test_generate_image_applies_supported_aspect_ratio_override(self):
        response = pytypes.SimpleNamespace(candidates=None, parts=[])
        fake_client = self._FakeClient(response)

        with mock.patch.object(self.node, "_get_provider_auth_error", return_value=None):
            with mock.patch.object(self.node, "_build_client", return_value=fake_client):
                self.node.generate_image(
                    prompt="prompt",
                    model={
                        "model": "gemini-3.1-flash-image-preview",
                        "aspect_ratio": "1:1",
                        "resolution": "1K",
                        "search_mode": "off",
                        "thinking_level": "MINIMAL",
                        "include_thoughts": False,
                        "output_mime_type": "image/png",
                        "prominent_people": "allow",
                    },
                    aspect_ratio_override="16:9",
                    seed=123,
                    system_instructions="",
                    reference_images=None,
                    character_pipe=None,
                )

        self.assertEqual(fake_client.last_call["config"].image_config.aspect_ratio, "16:9")

    def test_generate_image_rejects_unsupported_aspect_ratio_override_before_client_build(self):
        with mock.patch.object(self.node, "_get_provider_auth_error", return_value=None):
            with mock.patch.object(self.node, "_build_client") as mock_build_client:
                with self.assertRaisesRegex(
                    gemini_service_module.GeminiAspectRatioCompatibilityError,
                    "Selected model gemini-3-pro-image does not support aspect_ratio '4:1'",
                ):
                    self.node.generate_image(
                        prompt="prompt",
                        model={
                            "model": "gemini-3-pro-image-preview",
                            "aspect_ratio": "1:1",
                            "resolution": "1K",
                            "search_mode": "off",
                        },
                        aspect_ratio_override="4:1",
                        seed=123,
                        system_instructions="",
                        reference_images=None,
                        character_pipe=None,
                    )

        mock_build_client.assert_not_called()

    def test_generate_image_surfaces_text_only_no_image_diagnostics(self):
        response = pytypes.SimpleNamespace(
            candidates=[
                self._make_candidate(
                    parts=[pytypes.SimpleNamespace(text="Model returned text only.", thought=False)],
                    finish_reason="STOP",
                    safety_ratings="safe",
                )
            ],
            prompt_feedback="No blocking feedback.",
        )
        fake_client = self._FakeClient(response)

        with mock.patch.object(self.node, "_get_provider_auth_error", return_value=None):
            with mock.patch.object(self.node, "_build_client", return_value=fake_client):
                image, thinking_image, thinking_process, system_messages, generated_image_pipe, *_ = self.node.generate_image(
                    prompt="prompt",
                    model="gemini-2.5-flash-image",
                    seed=123,
                    system_instructions="",
                    reference_images=None,
                    character_pipe=None,
                )

        self.assertTrue(torch.is_tensor(image))
        self.assertTrue(torch.is_tensor(thinking_image))
        self.assertEqual(
            thinking_process,
            gemini_service_module.THINKING_PROCESS_DEFAULT,
        )
        self.assertIn("Model returned text only.", system_messages)
        self.assertIn("No non-thinking image generated.", system_messages)
        self.assertIn("The request completed, but no usable image part was found in the response.", system_messages)
        self.assertIn("Text response was returned without an image.", system_messages)
        self.assertIn("Finish reason: STOP", system_messages)
        self.assertIn("Candidate feedback: safe", system_messages)
        self.assertIn("Prompt feedback: No blocking feedback.", system_messages)
        self.assertEqual(generated_image_pipe["items"], [])

    def test_generate_image_surfaces_3_pro_thought_text_without_request_thinking_config(self):
        response = pytypes.SimpleNamespace(
            candidates=[
                self._make_candidate(
                    parts=[
                        pytypes.SimpleNamespace(text="scratchpad", thought=True, inline_data=None),
                        pytypes.SimpleNamespace(text="Visible answer.", thought=False, inline_data=None),
                    ],
                    finish_reason="STOP",
                )
            ],
            prompt_feedback=None,
        )
        fake_client = self._FakeClient(response)

        with mock.patch.object(self.node, "_get_provider_auth_error", return_value=None):
            with mock.patch.object(self.node, "_build_client", return_value=fake_client):
                _, _, thinking_process, system_messages, _, *_ = self.node.generate_image(
                    prompt="prompt",
                    model={
                        "model": "gemini-3-pro-image-preview",
                        "aspect_ratio": "1:1",
                        "resolution": "1K",
                        "search_mode": "off",
                    },
                    seed=123,
                    system_instructions="",
                    reference_images=None,
                    character_pipe=None,
                )

        self.assertEqual(thinking_process, "scratchpad")
        self.assertIsNone(getattr(fake_client.last_call["config"], "thinking_config", None))
        self.assertIn("Visible answer.", system_messages)

    def test_generate_image_promotes_3_pro_thinking_image_when_no_normal_image_exists(self):
        thought_image_bytes = b"thought-image"
        response = pytypes.SimpleNamespace(
            candidates=[
                self._make_candidate(
                    parts=[
                        pytypes.SimpleNamespace(
                            inline_data=pytypes.SimpleNamespace(data=thought_image_bytes),
                            thought=True,
                            text=None,
                        )
                    ],
                    finish_reason="STOP",
                )
            ],
            prompt_feedback=None,
        )
        fake_client = self._FakeClient(response)
        fake_image = mock.Mock()
        fake_image.convert.return_value = fake_image
        fake_array = mock.Mock()
        fake_array.astype.return_value = fake_array
        fake_array.__truediv__ = mock.Mock(return_value=fake_array)
        fake_array.ndim = 3
        tensor = torch.ones((2, 2, 3))

        with mock.patch.object(self.node, "_get_provider_auth_error", return_value=None):
            with mock.patch.object(self.node, "_build_client", return_value=fake_client):
                with mock.patch.object(gemini_service_module.Image, "open", return_value=fake_image):
                    with mock.patch.object(gemini_service_module.np, "array", return_value=fake_array, create=True):
                        with mock.patch.object(gemini_service_module.torch, "from_numpy", return_value=tensor):
                            image, thinking_image, _, system_messages, generated_image_pipe, *_ = self.node.generate_image(
                                prompt="prompt",
                                model={
                                    "model": "gemini-3-pro-image-preview",
                                    "aspect_ratio": "1:1",
                                    "resolution": "1K",
                                    "search_mode": "off",
                                },
                                seed=123,
                                system_instructions="",
                                reference_images=None,
                                character_pipe=None,
                            )

        self.assertTrue(torch.is_tensor(image))
        self.assertTrue(torch.is_tensor(thinking_image))
        self.assertIsNone(getattr(fake_client.last_call["config"], "thinking_config", None))
        self.assertNotIn("No non-thinking image generated.", system_messages)
        self.assertEqual(len(generated_image_pipe["items"]), 1)
        self.assertTrue(generated_image_pipe["items"][0]["is_thought"])

    def test_generate_image_returns_timeout_error_for_stalled_request(self):
        class FakeClient:
            def __init__(self):
                self.models = self
                self.call_count = 0

            def generate_content(self, model, contents, config):
                self.call_count += 1
                raise TimeoutError("timed out while waiting")

        fake_client = FakeClient()
        monotonic_values = iter([0.0, 0.0, 121.0])

        with mock.patch.object(self.node, "_get_provider_auth_error", return_value=None):
            with mock.patch.object(self.node, "_build_client", return_value=fake_client):
                with mock.patch.object(nodes_module.time, "monotonic", side_effect=lambda: next(monotonic_values)):
                    with mock.patch.object(nodes_module.time, "sleep", return_value=None):
                        image, thinking_image, _, system_messages, _, *_ = self.node.generate_image(
                            prompt="prompt",
                            model="gemini-2.5-flash-image",
                            seed=123,
                            request_timeout_seconds=120,
                            retry_attempts=5,
                        )

        self.assertEqual(fake_client.call_count, 1)
        self.assertTrue(torch.is_tensor(image))
        self.assertTrue(torch.is_tensor(thinking_image))
        self.assertIn("Error: Request timed out after 120s waiting for Gemini image generation.", system_messages)
        self.assertIn("Attempts completed: 1.", system_messages)

    def test_generate_image_retries_transient_errors_with_shrinking_timeout_budget(self):
        response = pytypes.SimpleNamespace(candidates=None, parts=[])

        class FakeClient:
            def __init__(self):
                self.models = self
                self.call_count = 0
                self.config_timeouts = []

            def generate_content(self, model, contents, config):
                self.call_count += 1
                self.config_timeouts.append(getattr(config.http_options, "timeout", None))
                if self.call_count == 1:
                    raise nodes_module.genai_errors.APIError(429, "busy")
                return response

        fake_client = FakeClient()
        monotonic_values = iter([0.0, 0.0, 1.0, 2.0])

        with mock.patch.object(self.node, "_get_provider_auth_error", return_value=None):
            with mock.patch.object(self.node, "_build_client", return_value=fake_client):
                with mock.patch.object(nodes_module.time, "monotonic", side_effect=lambda: next(monotonic_values)):
                    with mock.patch.object(nodes_module.time, "sleep", return_value=None):
                        with mock.patch.object(nodes_module.random, "uniform", return_value=1.0):
                            _, _, thinking_process, system_messages, _, *_ = self.node.generate_image(
                                prompt="prompt",
                                model="gemini-2.5-flash-image",
                                seed=123,
                                request_timeout_seconds=120,
                                retry_attempts=5,
                            )

        self.assertEqual(fake_client.call_count, 2)
        self.assertEqual(thinking_process, gemini_service_module.THINKING_PROCESS_DEFAULT)
        self.assertIn("No non-thinking image generated.", system_messages)
        self.assertEqual(fake_client.config_timeouts[0], 120000)
        self.assertEqual(fake_client.config_timeouts[1], 118000)

    def test_generate_image_does_not_retry_non_retryable_api_errors(self):
        class FakeClient:
            def __init__(self):
                self.models = self
                self.call_count = 0

            def generate_content(self, model, contents, config):
                self.call_count += 1
                raise nodes_module.genai_errors.APIError(400, "bad request")

        fake_client = FakeClient()
        monotonic_values = iter([0.0, 0.0])

        with mock.patch.object(self.node, "_get_provider_auth_error", return_value=None):
            with mock.patch.object(self.node, "_build_client", return_value=fake_client):
                with mock.patch.object(nodes_module.time, "monotonic", side_effect=lambda: next(monotonic_values)):
                    image, thinking_image, _, system_messages, _, *_ = self.node.generate_image(
                        prompt="prompt",
                        model="gemini-2.5-flash-image",
                        seed=123,
                        request_timeout_seconds=120,
                        retry_attempts=5,
                    )

        self.assertEqual(fake_client.call_count, 1)
        self.assertTrue(torch.is_tensor(image))
        self.assertTrue(torch.is_tensor(thinking_image))
        self.assertIn("Error: bad request", system_messages)
        self.assertNotIn("Request failed after", system_messages)

    def test_generate_image_reports_retry_exhaustion_for_transient_errors(self):
        class FakeClient:
            def __init__(self):
                self.models = self
                self.call_count = 0

            def generate_content(self, model, contents, config):
                self.call_count += 1
                raise nodes_module.genai_errors.APIError(429, "busy")

        fake_client = FakeClient()
        monotonic_values = iter([0.0, 0.0, 1.0, 2.0, 3.0, 4.0])

        with mock.patch.object(self.node, "_get_provider_auth_error", return_value=None):
            with mock.patch.object(self.node, "_build_client", return_value=fake_client):
                with mock.patch.object(nodes_module.time, "monotonic", side_effect=lambda: next(monotonic_values)):
                    with mock.patch.object(nodes_module.time, "sleep", return_value=None):
                        with mock.patch.object(nodes_module.random, "uniform", return_value=1.0):
                            _, _, _, system_messages, _, *_ = self.node.generate_image(
                                prompt="prompt",
                                model="gemini-2.5-flash-image",
                                seed=123,
                                request_timeout_seconds=120,
                                retry_attempts=3,
                            )

        self.assertEqual(fake_client.call_count, 3)
        self.assertIn("Error: Request failed after 3 attempts.", system_messages)
        self.assertIn("Last error: status 429", system_messages)

    def test_timeout_error_preserves_planner_summary_and_override_note(self):
        class FakeClient:
            def __init__(self):
                self.models = self

            def generate_content(self, model, contents, config):
                raise TimeoutError("timed out while waiting")

        fake_client = FakeClient()
        monotonic_values = iter([0.0, 0.0, 121.0])
        pipe_without_refs = dict(self.character_pipe, reference_images=None)

        with mock.patch.object(self.node, "_get_provider_auth_error", return_value=None):
            with mock.patch.object(self.node, "_build_client", return_value=fake_client):
                with mock.patch.object(nodes_module.time, "monotonic", side_effect=lambda: next(monotonic_values)):
                    with mock.patch.object(nodes_module.time, "sleep", return_value=None):
                        _, _, _, system_messages, _, *_ = self.node.generate_image(
                            prompt="direct prompt",
                            model="gemini-2.5-flash-image",
                            seed=123,
                            system_instructions="direct system",
                            reference_images=None,
                            character_pipe=pipe_without_refs,
                            request_timeout_seconds=120,
                            retry_attempts=5,
                        )

        self.assertIn(
            "character_pipe is connected; ignoring direct prompt, system_instructions, and reference image inputs.",
            system_messages,
        )
        self.assertIn("Planner summary:\nGender: female", system_messages)
        self.assertIn("Error: Request timed out after 120s waiting for Gemini image generation.", system_messages)


class BurveGoogleImageGenResolverTests(SharedImageGenResolverTestMixin, unittest.TestCase):
    NodeClass = BurveGoogleImageGen


class BurveVertexImageGenResolverTests(SharedImageGenResolverTestMixin, unittest.TestCase):
    NodeClass = BurveVertexImageGen


class GeminiImageServiceRequestBuilderTests(unittest.TestCase):
    def test_gemini_25_request_builder_emits_no_resolution_search_or_thinking_config(self):
        request = gemini_service_module.prepare_generate_content_request(
            provider_id="aistudio",
            prompt="prompt",
            model={
                "model": "gemini-2.5-flash-image",
                "aspect_ratio": "16:9",
            },
            seed=123,
            grounding_renderer=gemini_service_module.GROUNDING_RENDERER_VERSION,
        )

        self.assertEqual(request.model_id, "gemini-2.5-flash-image")
        self.assertEqual(request.config.response_modalities, ["TEXT", "IMAGE"])
        self.assertEqual(request.config.image_config.aspect_ratio, "16:9")
        self.assertIsNone(getattr(request.config.image_config, "image_size", None))
        self.assertIsNone(getattr(request.config, "tools", None))
        self.assertIsNone(getattr(request.config, "thinking_config", None))

    def test_gemini_3_pro_request_builder_emits_web_search_without_thinking_config(self):
        request = gemini_service_module.prepare_generate_content_request(
            provider_id="vertex",
            prompt="prompt",
            model={
                "model": "gemini-3-pro-image-preview",
                "aspect_ratio": "1:1",
                "resolution": "2K",
                "search_mode": "web",
            },
            seed=123,
        )

        self.assertEqual(request.config.image_config.image_size, "2K")
        self.assertEqual(request.config.tools[0].google_search.__class__.__name__, "DummyConfig")
        self.assertIsNone(getattr(request.config, "thinking_config", None))

    def test_gemini_3_1_request_builder_emits_search_types_and_output_controls(self):
        request = gemini_service_module.prepare_generate_content_request(
            provider_id="vertex",
            prompt="prompt",
            model={
                "model": "gemini-3.1-flash-image-preview",
                "aspect_ratio": "4:1",
                "resolution": "512",
                "search_mode": "web+image",
                "thinking_level": "MINIMAL",
                "include_thoughts": True,
                "output_mime_type": "image/webp",
                "prominent_people": "block",
            },
            seed=123,
            grounding_renderer=gemini_service_module.GROUNDING_RENDERER_VERSION,
        )

        self.assertEqual(request.config.image_config.aspect_ratio, "4:1")
        self.assertEqual(request.config.image_config.image_size, "512")
        self.assertEqual(request.config.image_config.output_mime_type, "image/webp")
        self.assertEqual(
            request.config.image_config.prominent_people,
            "BLOCK_PROMINENT_PEOPLE",
        )
        self.assertEqual(request.config.thinking_config.thinking_level, "MINIMAL")
        self.assertTrue(request.config.thinking_config.include_thoughts)
        self.assertIsNotNone(request.config.tools[0].google_search.search_types.web_search)
        self.assertIsNotNone(request.config.tools[0].google_search.search_types.image_search)

    def test_aspect_ratio_override_replaces_model_payload_value(self):
        request = gemini_service_module.prepare_generate_content_request(
            provider_id="vertex",
            prompt="prompt",
            model={
                "model": "gemini-3-pro-image-preview",
                "aspect_ratio": "1:1",
                "resolution": "2K",
                "search_mode": "web",
            },
            aspect_ratio_override="16:9",
            seed=123,
        )

        self.assertEqual(request.config.image_config.aspect_ratio, "16:9")

    def test_aspect_ratio_override_rejects_unsupported_ratio_for_selected_model(self):
        with self.assertRaisesRegex(
            gemini_service_module.GeminiAspectRatioCompatibilityError,
            "Selected model gemini-3-pro-image does not support aspect_ratio '4:1'",
        ):
            gemini_service_module.prepare_generate_content_request(
                provider_id="vertex",
                prompt="prompt",
                model={
                    "model": "gemini-3-pro-image-preview",
                    "aspect_ratio": "1:1",
                    "resolution": "2K",
                    "search_mode": "web",
                },
                aspect_ratio_override="4:1",
                seed=123,
            )

    def test_reference_image_packing_rejects_more_than_fourteen_images(self):
        class FakeImageArray:
            def __mul__(self, value):
                return self

            def astype(self, dtype):
                return self

        class FakeFrame:
            def cpu(self):
                return self

            def numpy(self):
                return FakeImageArray()

        class FakeTensor:
            def __init__(self, batch_size):
                self.shape = (batch_size, 2, 2, 3)

            def __getitem__(self, index):
                return FakeFrame()

        with mock.patch.object(gemini_service_module.torch, "Tensor", FakeTensor):
            with mock.patch.object(gemini_service_module.Image, "fromarray", side_effect=lambda value: value):
                with self.assertRaisesRegex(ValueError, "at most 14 reference image"):
                    gemini_service_module.build_contents(
                        prompt="prompt",
                        reference_images=[FakeTensor(20)],
                    )


class GeminiImageResponseArtifactTests(unittest.TestCase):
    def test_parse_response_preserves_normal_image_mime_and_bytes(self):
        fake_image = mock.Mock()
        fake_image.convert.return_value = fake_image

        class FakeParsedArray:
            ndim = 3

            def astype(self, dtype):
                return self

            def __truediv__(self, value):
                return self

        tensor = torch.ones((2, 2, 3))
        response = pytypes.SimpleNamespace(
            candidates=[
                pytypes.SimpleNamespace(
                    content=pytypes.SimpleNamespace(
                        parts=[
                            pytypes.SimpleNamespace(
                                inline_data=pytypes.SimpleNamespace(
                                    data=b"jpeg-bytes",
                                    mime_type="image/jpeg",
                                ),
                                thought=False,
                                text=None,
                            )
                        ]
                    )
                )
            ]
        )

        with mock.patch.object(gemini_service_module.Image, "open", return_value=fake_image):
            with mock.patch.object(gemini_service_module.np, "array", return_value=FakeParsedArray(), create=True):
                with mock.patch.object(gemini_service_module.torch, "from_numpy", return_value=tensor):
                    parsed = gemini_service_module.parse_generate_content_response(response)

        self.assertEqual(len(parsed.image_artifacts), 1)
        self.assertEqual(parsed.image_artifacts[0].mime_type, "image/jpeg")
        self.assertEqual(parsed.image_artifacts[0].raw_bytes, b"jpeg-bytes")
        self.assertEqual(parsed.image_artifacts[0].source, "response_bytes")

    def test_parse_response_preserves_thinking_images_as_tagged_artifacts(self):
        fake_image = mock.Mock()
        fake_image.convert.return_value = fake_image

        class FakeParsedArray:
            ndim = 3

            def astype(self, dtype):
                return self

            def __truediv__(self, value):
                return self

        tensor = torch.ones((2, 2, 3))
        response = pytypes.SimpleNamespace(
            candidates=[
                pytypes.SimpleNamespace(
                    content=pytypes.SimpleNamespace(
                        parts=[
                            pytypes.SimpleNamespace(
                                inline_data=pytypes.SimpleNamespace(data=b"thought-image", mime_type="image/png"),
                                thought=True,
                                text=None,
                            )
                        ]
                    )
                )
            ]
        )

        with mock.patch.object(gemini_service_module.Image, "open", return_value=fake_image):
            with mock.patch.object(gemini_service_module.np, "array", return_value=FakeParsedArray(), create=True):
                with mock.patch.object(gemini_service_module.torch, "from_numpy", return_value=tensor):
                    parsed = gemini_service_module.parse_generate_content_response(response)

        self.assertEqual(len(parsed.image_artifacts), 1)
        self.assertTrue(parsed.image_artifacts[0].is_thought)

    def test_parse_response_deduplicates_image_artifacts(self):
        fake_image = mock.Mock()
        fake_image.convert.return_value = fake_image

        class FakeParsedArray:
            ndim = 3

            def astype(self, dtype):
                return self

            def __truediv__(self, value):
                return self

        tensor = torch.ones((2, 2, 3))
        response = pytypes.SimpleNamespace(
            candidates=[
                pytypes.SimpleNamespace(
                    content=pytypes.SimpleNamespace(
                        parts=[
                            pytypes.SimpleNamespace(
                                inline_data=pytypes.SimpleNamespace(data=b"same-bytes", mime_type="image/webp"),
                                thought=False,
                                text=None,
                            ),
                            pytypes.SimpleNamespace(
                                inline_data=pytypes.SimpleNamespace(data=b"same-bytes", mime_type="image/webp"),
                                thought=False,
                                text=None,
                            ),
                        ]
                    )
                )
            ]
        )

        with mock.patch.object(gemini_service_module.Image, "open", return_value=fake_image):
            with mock.patch.object(gemini_service_module.np, "array", return_value=FakeParsedArray(), create=True):
                with mock.patch.object(gemini_service_module.torch, "from_numpy", return_value=tensor):
                    parsed = gemini_service_module.parse_generate_content_response(response)

        self.assertEqual(len(parsed.image_artifacts), 1)
        self.assertEqual(parsed.image_batch.shape[0], 1)


class GeminiImageOutputDefaultTests(unittest.TestCase):
    class _FakeClient:
        def __init__(self, response):
            self.response = response
            self.models = self

        def generate_content(self, model, contents, config):
            return self.response

    def test_generate_image_sets_default_text_outputs_when_only_image_is_returned(self):
        node = BurveGoogleImageGen()
        response = pytypes.SimpleNamespace(
            candidates=[
                pytypes.SimpleNamespace(
                    content=pytypes.SimpleNamespace(
                        parts=[
                            pytypes.SimpleNamespace(
                                inline_data=pytypes.SimpleNamespace(data=b"image-bytes"),
                                thought=False,
                                text=None,
                            )
                        ]
                    ),
                    finish_reason="STOP",
                    safety_ratings=None,
                )
            ],
            prompt_feedback=None,
        )
        fake_image = mock.Mock()
        fake_image.convert.return_value = fake_image
        class FakeParsedArray:
            ndim = 3

            def astype(self, dtype):
                return self

            def __truediv__(self, value):
                return self

        fake_array = FakeParsedArray()
        tensor = torch.ones((2, 2, 3))

        with mock.patch.object(node, "_get_provider_auth_error", return_value=None):
            with mock.patch.object(node, "_build_client", return_value=self._FakeClient(response)):
                with mock.patch.object(gemini_service_module.Image, "open", return_value=fake_image):
                    with mock.patch.object(gemini_service_module.np, "array", return_value=fake_array, create=True):
                        with mock.patch.object(gemini_service_module.torch, "from_numpy", return_value=tensor):
                            _, _, thinking_process, system_messages, generated_image_pipe, *_ = node.generate_image(
                                prompt="prompt",
                                model={
                                    "model": "gemini-2.5-flash-image",
                                    "aspect_ratio": "1:1",
                                },
                                seed=123,
                            )

        self.assertEqual(thinking_process, gemini_service_module.THINKING_PROCESS_DEFAULT)
        self.assertIn("Lifecycle warning: gemini-2.5-flash-image is legacy", system_messages)
        self.assertIn("Request routing: provider=aistudio, api_mode=generate_content.", system_messages)
        self.assertEqual(generated_image_pipe["kind"], nodes_module.GENERATED_IMAGE_PIPE_KIND)


class GeneratedImagePipeTests(unittest.TestCase):
    class _FakeClient:
        def __init__(self, response):
            self.response = response
            self.models = self

        def generate_content(self, model, contents, config):
            return self.response

    def _make_image_response(self, image_bytes, mime_type):
        return pytypes.SimpleNamespace(
            candidates=[
                pytypes.SimpleNamespace(
                    content=pytypes.SimpleNamespace(
                        parts=[
                            pytypes.SimpleNamespace(
                                inline_data=pytypes.SimpleNamespace(data=image_bytes, mime_type=mime_type),
                                thought=False,
                                text=None,
                            )
                        ]
                    ),
                    finish_reason="STOP",
                    safety_ratings=None,
                )
            ],
            prompt_feedback=None,
        )

    def _mock_parse_image(self):
        fake_image = mock.Mock()
        fake_image.convert.return_value = fake_image

        class FakeParsedArray:
            ndim = 3

            def astype(self, dtype):
                return self

            def __truediv__(self, value):
                return self

        tensor = torch.ones((2, 2, 3))
        return fake_image, FakeParsedArray(), tensor

    def test_vertex_generate_image_emits_exact_raw_bytes_in_pipe(self):
        node = BurveVertexImageGen()
        response = self._make_image_response(b"vertex-jpeg", "image/jpeg")
        fake_image, fake_array, tensor = self._mock_parse_image()

        with mock.patch.object(node, "_get_provider_auth_error", return_value=None):
            with mock.patch.object(node, "_build_client", return_value=self._FakeClient(response)):
                with mock.patch.object(gemini_service_module.Image, "open", return_value=fake_image):
                    with mock.patch.object(gemini_service_module.np, "array", return_value=fake_array, create=True):
                        with mock.patch.object(gemini_service_module.torch, "from_numpy", return_value=tensor):
                            _, _, _, _, generated_image_pipe, *_ = node.generate_image(
                                prompt="prompt",
                                model={
                                    "model": "gemini-3.1-flash-image-preview",
                                    "aspect_ratio": "1:1",
                                    "resolution": "1K",
                                    "search_mode": "off",
                                    "thinking_level": "MINIMAL",
                                    "include_thoughts": False,
                                    "output_mime_type": "image/jpeg",
                                    "prominent_people": "allow",
                                },
                                seed=123,
                            )

        self.assertEqual(generated_image_pipe["kind"], GENERATED_IMAGE_PIPE_KIND)
        self.assertEqual(generated_image_pipe["provider_id"], "vertex")
        self.assertEqual(generated_image_pipe["items"][0]["mime_type"], "image/jpeg")
        self.assertEqual(generated_image_pipe["items"][0]["extension"], "jpg")
        self.assertEqual(generated_image_pipe["items"][0]["raw_bytes"], b"vertex-jpeg")

    def test_aistudio_generate_image_preserves_exact_raw_bytes(self):
        node = BurveGoogleImageGen()
        response = self._make_image_response(b"aistudio-image", "image/webp")
        fake_image, fake_array, tensor = self._mock_parse_image()

        with mock.patch.object(node, "_get_provider_auth_error", return_value=None):
            with mock.patch.object(node, "_build_client", return_value=self._FakeClient(response)):
                with mock.patch.object(gemini_service_module.Image, "open", return_value=fake_image):
                    with mock.patch.object(gemini_service_module.np, "array", return_value=fake_array, create=True):
                        with mock.patch.object(gemini_service_module.torch, "from_numpy", return_value=tensor):
                            _, _, _, system_messages, generated_image_pipe, *_ = node.generate_image(
                                prompt="prompt",
                                model={
                                    "model": "gemini-3.1-flash-image-preview",
                                    "aspect_ratio": "1:1",
                                    "resolution": "1K",
                                    "search_mode": "off",
                                    "thinking_level": "MINIMAL",
                                    "include_thoughts": False,
                                    "output_mime_type": "image/webp",
                                    "prominent_people": "allow",
                                },
                                seed=123,
                            )

        self.assertIn("output_mime_type is ignored", system_messages)
        self.assertEqual(generated_image_pipe["provider_id"], "aistudio")
        self.assertEqual(
            generated_image_pipe["items"][0]["raw_bytes"],
            b"aistudio-image",
        )


class BurveSaveGeneratedImageTests(unittest.TestCase):
    def test_failed_generation_does_not_save_a_placeholder(self):
        blank, _, _, _, pipe, *_ = BurveVertexImageGen()._blank_result("504 DEADLINE_EXCEEDED")
        saver = BurveSaveGeneratedImage()
        with tempfile.TemporaryDirectory() as output_dir, \
                mock.patch.object(saver, "_get_output_directory", return_value=output_dir):
            output = saver.save(blank, "failed_svg", pipe)
            self.assertEqual(os.listdir(output_dir), [])
            self.assertEqual(output["ui"]["images"], [])
            self.assertIn("No file saved", output["result"][0])

    def _make_pipe(self, items, notes=""):
        return {
            "kind": GENERATED_IMAGE_PIPE_KIND,
            "version": GENERATED_IMAGE_PIPE_VERSION,
            "provider_id": "vertex",
            "model_id": "gemini-3.1-flash-image-preview",
            "items": items,
            "notes": notes,
        }

    def test_save_generated_image_writes_exact_jpeg_bytes(self):
        node = BurveSaveGeneratedImage()
        image = torch.ones((1, 2, 2, 3))
        pipe = self._make_pipe(
            [
                {
                    "mime_type": "image/jpeg",
                    "extension": "jpg",
                    "raw_bytes": b"jpeg-file",
                    "sha256": "hash",
                    "source": "response_bytes",
                }
            ]
        )

        with tempfile.TemporaryDirectory() as temp_dir:
            with mock.patch.object(node, "_get_output_directory", return_value=temp_dir):
                output = node.save(image=image, filename_prefix="vertex", generated_image_pipe=pipe)
                saved_files = output["result"][0]
                saved_path = saved_files.splitlines()[0]
                self.assertTrue(saved_path.endswith(".jpg"))
                with open(saved_path, "rb") as handle:
                    self.assertEqual(handle.read(), b"jpeg-file")
                self.assertEqual(
                    output["ui"]["images"],
                    [{"filename": os.path.basename(saved_path), "subfolder": "", "type": "output"}],
                )

    def test_save_generated_image_falls_back_to_png_without_pipe(self):
        node = BurveSaveGeneratedImage()
        image = torch.ones((1, 2, 2, 3))

        with tempfile.TemporaryDirectory() as temp_dir:
            with mock.patch.object(node, "_get_output_directory", return_value=temp_dir):
                output = node.save(image=image, filename_prefix="fallback")
                saved_files = output["result"][0]
                saved_path = saved_files.splitlines()[0]
                self.assertTrue(saved_path.endswith(".png"))
                self.assertTrue(os.path.exists(saved_path))
                self.assertEqual(output["ui"]["images"][0]["filename"], os.path.basename(saved_path))
                self.assertEqual(output["ui"]["images"][0]["type"], "output")

    def test_save_generated_image_writes_exact_webp_bytes(self):
        node = BurveSaveGeneratedImage()
        image = torch.ones((1, 2, 2, 3))
        pipe = self._make_pipe(
            [
                {
                    "mime_type": "image/webp",
                    "extension": "webp",
                    "raw_bytes": b"webp-file",
                    "sha256": "hash",
                    "source": "response_bytes",
                }
            ]
        )

        with tempfile.TemporaryDirectory() as temp_dir:
            with mock.patch.object(node, "_get_output_directory", return_value=temp_dir):
                output = node.save(image=image, filename_prefix="vertex", generated_image_pipe=pipe)
                saved_files = output["result"][0]
                saved_path = saved_files.splitlines()[0]
                self.assertTrue(saved_path.endswith(".webp"))
                with open(saved_path, "rb") as handle:
                    self.assertEqual(handle.read(), b"webp-file")
                self.assertEqual(output["ui"]["images"][0]["filename"], os.path.basename(saved_path))

    def test_save_generated_image_preserves_all_supported_mime_extensions(self):
        node = BurveSaveGeneratedImage()
        image = torch.ones((1, 2, 2, 3))
        cases = {
            "image/png": "png",
            "image/jpeg": "jpg",
            "image/webp": "webp",
            "image/heic": "heic",
            "image/heif": "heif",
        }
        for mime_type, extension in cases.items():
            with self.subTest(mime_type=mime_type):
                raw_bytes = f"{mime_type}-bytes".encode("ascii")
                pipe = self._make_pipe(
                    [
                        {
                            "mime_type": mime_type,
                            "extension": extension,
                            "raw_bytes": raw_bytes,
                            "sha256": "hash",
                            "source": "response_bytes",
                        }
                    ]
                )
                with tempfile.TemporaryDirectory() as temp_dir:
                    with mock.patch.object(
                        node,
                        "_get_output_directory",
                        return_value=temp_dir,
                    ):
                        output = node.save(
                            image=image,
                            filename_prefix="mime",
                            generated_image_pipe=pipe,
                        )
                        saved_path = output["result"][0].splitlines()[0]
                        self.assertTrue(saved_path.endswith(f".{extension}"))
                        with open(saved_path, "rb") as handle:
                            self.assertEqual(handle.read(), raw_bytes)

    def test_save_generated_image_falls_back_when_raw_bytes_are_missing(self):
        node = BurveSaveGeneratedImage()
        image = torch.ones((1, 2, 2, 3))
        pipe = self._make_pipe(
            [
                {
                    "mime_type": "image/webp",
                    "extension": "webp",
                    "raw_bytes": None,
                    "sha256": "hash",
                    "source": "unavailable",
                }
            ]
        )

        with tempfile.TemporaryDirectory() as temp_dir:
            with mock.patch.object(node, "_get_output_directory", return_value=temp_dir):
                output = node.save(image=image, filename_prefix="fallback", generated_image_pipe=pipe)
                saved_files = output["result"][0]

        self.assertIn("raw bytes unavailable, saved PNG fallback", saved_files)
        self.assertTrue(saved_files.splitlines()[0].endswith(".png"))
        self.assertEqual(output["ui"]["images"][0]["type"], "output")

    def test_save_generated_image_preserves_raw_items_for_batch_mismatch(self):
        node = BurveSaveGeneratedImage()
        image = torch.ones((2, 2, 2, 3))
        pipe = self._make_pipe(
            [
                {
                    "mime_type": "image/jpeg",
                    "extension": "jpg",
                    "raw_bytes": b"jpeg-file",
                    "sha256": "hash",
                    "source": "response_bytes",
                }
            ]
        )

        with tempfile.TemporaryDirectory() as temp_dir:
            with mock.patch.object(node, "_get_output_directory", return_value=temp_dir):
                output = node.save(image=image, filename_prefix="mismatch", generated_image_pipe=pipe)
                saved_files = output["result"][0]

        self.assertIn("non-batched image artifacts", saved_files)
        self.assertEqual(len([line for line in saved_files.splitlines() if line.endswith(".jpg")]), 1)
        self.assertEqual(len([line for line in saved_files.splitlines() if line.endswith(".png")]), 1)
        self.assertEqual(len(output["ui"]["images"]), 2)

    def test_save_generated_image_writes_all_mixed_dimension_raw_artifacts(self):
        node = BurveSaveGeneratedImage()
        image = torch.ones((1, 2, 2, 3))
        pipe = self._make_pipe(
            [
                {
                    "mime_type": "image/png",
                    "extension": "png",
                    "raw_bytes": b"small-png",
                    "sha256": "hash1",
                    "source": "response_bytes",
                    "width": 2,
                    "height": 2,
                },
                {
                    "mime_type": "image/jpeg",
                    "extension": "jpg",
                    "raw_bytes": b"large-jpeg",
                    "sha256": "hash2",
                    "source": "response_bytes",
                    "width": 4,
                    "height": 3,
                },
            ]
        )

        with tempfile.TemporaryDirectory() as temp_dir:
            with mock.patch.object(node, "_get_output_directory", return_value=temp_dir):
                output = node.save(
                    image=image,
                    filename_prefix="mixed-size",
                    generated_image_pipe=pipe,
                )
                saved_files = output["result"][0]
                saved_paths = [
                    line
                    for line in saved_files.splitlines()
                    if line.endswith((".png", ".jpg"))
                ]
                self.assertEqual(len(saved_paths), 2)
                with open(saved_paths[0], "rb") as handle:
                    self.assertEqual(handle.read(), b"small-png")
                with open(saved_paths[1], "rb") as handle:
                    self.assertEqual(handle.read(), b"large-jpeg")
        self.assertEqual(len(output["ui"]["images"]), 2)

    def test_save_generated_image_rejects_invalid_pipe_kind(self):
        node = BurveSaveGeneratedImage()
        image = torch.ones((1, 2, 2, 3))
        pipe = self._make_pipe([])
        pipe["kind"] = "wrong.kind"

        with self.assertRaisesRegex(ValueError, "unexpected kind"):
            node.save(image=image, filename_prefix="invalid", generated_image_pipe=pipe)

    def test_save_generated_image_supports_mixed_batch_outputs(self):
        node = BurveSaveGeneratedImage()
        image = torch.ones((2, 2, 2, 3))
        pipe = self._make_pipe(
            [
                {
                    "mime_type": "image/jpeg",
                    "extension": "jpg",
                    "raw_bytes": b"jpeg-file",
                    "sha256": "hash1",
                    "source": "response_bytes",
                },
                {
                    "mime_type": "image/webp",
                    "extension": "webp",
                    "raw_bytes": None,
                    "sha256": "hash2",
                    "source": "unavailable",
                },
            ]
        )

        with tempfile.TemporaryDirectory() as temp_dir:
            with mock.patch.object(node, "_get_output_directory", return_value=temp_dir):
                output = node.save(image=image, filename_prefix="mixed", generated_image_pipe=pipe)
                saved_files = output["result"][0]

        saved_lines = saved_files.splitlines()
        self.assertTrue(saved_lines[0].endswith(".jpg"))
        self.assertIn("raw bytes unavailable, saved PNG fallback", saved_files)
        self.assertTrue(any(line.endswith(".png") for line in saved_lines))
        self.assertEqual(len(output["ui"]["images"]), 2)

    def test_save_generated_image_accepts_hidden_prompt_and_extra_pnginfo(self):
        node = BurveSaveGeneratedImage()
        input_types = node.INPUT_TYPES()

        self.assertEqual(
            input_types["hidden"],
            {"prompt": "PROMPT", "extra_pnginfo": "EXTRA_PNGINFO"},
        )

    def test_save_generated_image_accepts_version_one_pipe(self):
        node = BurveSaveGeneratedImage()
        image = torch.ones((1, 2, 2, 3))
        pipe = self._make_pipe(
            [
                {
                    "mime_type": "image/png",
                    "raw_bytes": None,
                    "source": "unavailable",
                }
            ]
        )
        pipe["version"] = 1

        with tempfile.TemporaryDirectory() as temp_dir:
            with mock.patch.object(node, "_get_output_directory", return_value=temp_dir):
                output = node.save(
                    image=image,
                    filename_prefix="version-one",
                    generated_image_pipe=pipe,
                )
        self.assertIn("saved PNG fallback", output["result"][0])


class BurveV3ExtensionTests(unittest.TestCase):
    def _get_node_map(self):
        extension = asyncio.run(package_module.comfy_entrypoint())
        node_list = asyncio.run(extension.get_node_list())
        return {node_cls.define_schema().node_id: node_cls for node_cls in node_list}

    def test_package_entrypoint_returns_extension_with_stable_node_ids(self):
        node_map = self._get_node_map()

        self.assertEqual(len(node_map), 20)
        self.assertIn("BurveGeminiAsset", node_map)
        self.assertIn("BurveGoogleImageGen", node_map)
        self.assertIn("BurveVertexImageGen", node_map)
        self.assertIn("BurveSaveGeneratedImage", node_map)
        self.assertIn("BurveDebugVertexAuth", node_map)
        self.assertIn("BurveCharacterPlanner", node_map)
        self.assertIn("BurveCropMaskLoad", node_map)
        self.assertIn("BurveCropMaskApply", node_map)
        self.assertIn("BurveGeminiReferencePack", node_map)
        self.assertIn("BurveGeminiInputFiles", node_map)
        self.assertIn("BurveListGoogleImageModels", node_map)

    def test_gemini_input_files_schema_preserves_string_upload_metadata(self):
        node_map = self._get_node_map()
        schema = node_map["BurveGeminiInputFiles"].define_schema()

        self.assertEqual(
            [item.id for item in schema.inputs],
            [f"file{index}" for index in range(1, 9)],
        )
        for item in schema.inputs:
            self.assertEqual(item.io_type, "STRING")
            self.assertTrue(item.optional)
            self.assertNotIn("upload", item.kwargs)
            self.assertEqual(item.extra_dict, {"file_upload": True})

        v1_info = schema.get_v1_info(include_hidden=False)
        self.assertEqual(v1_info["input_order"]["required"], [])
        self.assertEqual(
            v1_info["input_order"]["optional"],
            [f"file{index}" for index in range(1, 9)],
        )
        for spec in v1_info["input"]["optional"].values():
            self.assertEqual(spec[0], "STRING")
            self.assertTrue(spec[1]["file_upload"])
            self.assertNotIn("extra_dict", spec[1])

    def test_save_generated_image_schema_includes_hidden_prompt_metadata(self):
        node_map = self._get_node_map()
        schema = node_map["BurveSaveGeneratedImage"].define_schema()

        self.assertEqual(schema.hidden, ["PROMPT", "EXTRA_PNGINFO"])

    def test_gemini_schema_uses_dynamic_combo_and_removes_legacy_fields(self):
        node_map = self._get_node_map()
        schema = node_map["BurveGoogleImageGen"].define_schema()

        input_ids = [item.id for item in schema.inputs]
        self.assertIn("model", input_ids)
        for legacy_input in (
            "resolution",
            "aspect_ratio",
            "search_mode",
            "thinking_mode",
            "enable_google_search",
            "enable_image_search",
            "enable_thinking_mode",
            "pro_thinking_level",
            "pro_include_thoughts",
        ):
            self.assertNotIn(legacy_input, input_ids)

        model_input = next(item for item in schema.inputs if item.id == "model")
        self.assertEqual(model_input.io_type, "COMFY_DYNAMICCOMBO_V3")

    def test_gemini_schema_keeps_seed_order_and_bool_control_after_generate(self):
        node_map = self._get_node_map()

        for node_id in ("BurveGoogleImageGen", "BurveVertexImageGen"):
            schema = node_map[node_id].define_schema()
            input_ids = [item.id for item in schema.inputs]
            self.assertEqual(
                input_ids[:9],
                [
                    "prompt",
                    "model",
                    "seed",
                    "system_instructions",
                    "reference_images",
                    "character_pipe",
                    "aspect_ratio_override",
                    "request_timeout_seconds",
                    "retry_attempts",
                ],
            )
            for appended_input in (
                "api_mode",
                "response_mode",
                "conversation_mode",
                "previous_interaction",
                "reference_pack",
                "input_files",
                "video",
                "video_url",
                "temperature",
                "top_p",
                "grounding_renderer",
            ):
                self.assertIn(appended_input, input_ids)
            if node_id == "BurveVertexImageGen":
                self.assertEqual(
                    input_ids[-7:-2],
                    [
                        "vertex_location_mode",
                        "vertex_output_mime_type",
                        "output_compression_quality",
                        "person_generation",
                        "prominent_people",
                    ],
                )
            self.assertEqual(input_ids[-2:], ["source_image", "mask"])

            v1_info = schema.get_v1_info(include_hidden=False)
            self.assertEqual(v1_info["input_order"]["required"], ["prompt", "model", "seed"])
            self.assertEqual(
                v1_info["input_order"]["optional"][:6],
                [
                    "system_instructions",
                    "reference_images",
                    "character_pipe",
                    "aspect_ratio_override",
                    "request_timeout_seconds",
                    "retry_attempts",
                ],
            )
            self.assertIn("seed", v1_info["input"]["required"])
            self.assertIs(v1_info["input"]["required"]["seed"][1]["control_after_generate"], True)
            self.assertNotEqual(v1_info["input"]["required"]["seed"][1]["control_after_generate"], "randomize")
            self.assertEqual(v1_info["input"]["optional"]["aspect_ratio_override"][0], "STRING")
            self.assertTrue(v1_info["input"]["optional"]["request_timeout_seconds"][1]["advanced"])
            self.assertTrue(v1_info["input"]["optional"]["retry_attempts"][1]["advanced"])

    def test_gemini_schema_exposes_generated_image_pipe_output(self):
        node_map = self._get_node_map()

        for node_id in ("BurveGoogleImageGen", "BurveVertexImageGen"):
            schema = node_map[node_id].define_schema()
            self.assertEqual(
                [item.id for item in schema.outputs],
                [
                    "image",
                    "thinking_image",
                    "thinking_process",
                    "system_messages",
                    "generated_image_pipe",
                    "response_text",
                    "grounding_metadata_json",
                    "interleaved_content",
                    "interaction_pipe",
                ],
            )
            self.assertEqual(schema.outputs[4].io_type, "GENERATED_IMAGE_PIPE")
            self.assertEqual(schema.outputs[-1].io_type, "GEMINI_INTERACTION_PIPE")

    def test_dynamic_combo_model_specific_fields_match_specs(self):
        node_map = self._get_node_map()
        schema = node_map["BurveVertexImageGen"].define_schema()
        model_input = next(item for item in schema.inputs if item.id == "model")
        option_map = {option.key: option for option in model_input.options}

        self.assertEqual(
            [item.id for item in option_map["gemini-2.5-flash-image"].inputs],
            ["aspect_ratio"],
        )
        self.assertEqual(
            [item.id for item in option_map["gemini-3-pro-image"].inputs],
            ["aspect_ratio", "resolution", "search_mode", "output_mime_type"],
        )
        self.assertEqual(
            [item.id for item in option_map["gemini-3.1-flash-image"].inputs],
            [
                "aspect_ratio",
                "resolution",
                "search_mode",
                "thinking_level",
                "include_thoughts",
                "output_mime_type",
                "prominent_people",
            ],
        )

        self.assertEqual(
            [item.id for item in option_map["gemini-3.1-flash-lite-image"].inputs],
            ["aspect_ratio", "resolution", "thinking_level", "include_thoughts"],
        )
        flash31_fields = {item.id: item for item in option_map["gemini-3.1-flash-image"].inputs}
        self.assertIn("512", flash31_fields["resolution"].options)
        self.assertIn("web+image", flash31_fields["search_mode"].options)
        self.assertIn("1:4", flash31_fields["aspect_ratio"].options)
        self.assertIn("1:8", flash31_fields["aspect_ratio"].options)
        self.assertIn("image/webp", flash31_fields["output_mime_type"].options)
        self.assertIn("block", flash31_fields["prominent_people"].options)

    def test_nano_banana_schema_defaults_and_ratios_are_provider_specific(self):
        node_map = self._get_node_map()
        for node_id, vertex in (("BurveGoogleImageGen", False), ("BurveVertexImageGen", True)):
            with self.subTest(node=node_id):
                schema = node_map[node_id].define_schema()
                model_input = next(item for item in schema.inputs if item.id == "model")
                self.assertEqual(model_input.options[0].key, "gemini-nano-banana-2.1")
                fields = {item.id: item for item in model_input.options[0].inputs}
                self.assertEqual(list(fields), [
                    "aspect_ratio", "resolution", "search_mode", "thinking_level",
                    "include_thoughts", "output_mime_type",
                ])
                self.assertEqual(list(fields["resolution"].options), ["1K", "2K", "4K"])
                self.assertEqual(fields["resolution"].kwargs["default"], "1K")
                self.assertEqual(list(fields["thinking_level"].options), ["MINIMAL", "MEDIUM", "HIGH"])
                self.assertEqual(fields["thinking_level"].kwargs["default"], "MEDIUM")
                self.assertEqual(fields["search_mode"].kwargs["default"], "off")
                self.assertFalse(fields["include_thoughts"].kwargs["default"])
                self.assertEqual(list(fields["output_mime_type"].options), ["default", "image/jpeg"])
                self.assertEqual(fields["output_mime_type"].kwargs["default"], "default")
                self.assertEqual("9:21" in fields["aspect_ratio"].options, vertex)
                legacy_inputs = nodes_module.BurveVertexImageGen.INPUT_TYPES() if vertex else nodes_module.BurveGoogleImageGen.INPUT_TYPES()
                self.assertEqual(legacy_inputs["required"]["model"][0][0], "gemini-nano-banana-2.1")

    def test_non_gemini_wrappers_preserve_node_ids(self):
        node_map = self._get_node_map()

        for node_id in (
            "BurveImageRefPack",
            "BurveCropMaskLoad",
            "BurveCropMaskApply",
            "BurveImageInfo",
            "BurveSaveGeneratedImage",
            "BurveCharacterPlanner",
            "BurveCharacterRaceDetails",
            "BurveDebugGeminiKey",
            "BurveDebugVertexAuth",
            "BurveSystemInstructions",
            "BurveVariableInjector",
            "BurvePromptDatabase",
            "BurveBlindGridSplitter",
            "BurvePromptSelector14",
        ):
            schema = node_map[node_id].define_schema()
            self.assertEqual(schema.node_id, node_id)

    def test_wrapped_save_node_preserves_ui_payload(self):
        node_map = self._get_node_map()
        save_node = node_map["BurveSaveGeneratedImage"]

        with tempfile.TemporaryDirectory() as temp_dir:
            with mock.patch.object(nodes_module.BurveSaveGeneratedImage, "_get_output_directory", return_value=temp_dir):
                output = save_node.execute(image=torch.ones((1, 2, 2, 3)), filename_prefix="wrapped")

        self.assertIsNotNone(output.ui)
        self.assertIn("images", output.ui)
        self.assertEqual(len(output.ui["images"]), 1)
        self.assertTrue(output.result[0].endswith(".png"))

    def test_wrapped_tuple_result_still_behaves_normally(self):
        node_map = self._get_node_map()
        info_node = node_map["BurveImageInfo"]

        output = info_node.execute(image=torch.ones((1, 2, 2, 3)))

        self.assertIsNone(output.ui)
        self.assertEqual(output.result[1], 2)
        self.assertEqual(output.result[2], 2)

    def test_crop_mask_load_schema_exposes_internal_state_and_pipe_output(self):
        node_map = self._get_node_map()
        schema = node_map["BurveCropMaskLoad"].define_schema()

        self.assertEqual(
            [item.id for item in schema.inputs],
            ["image", "aspect_ratio", "editor_state_json"],
        )
        self.assertEqual(
            [item.id for item in schema.outputs],
            ["image", "cut_image", "image_mask", "aspect_ratio", "crop_region_pipe"],
        )
        self.assertEqual(schema.outputs[-1].io_type, "CROP_REGION_PIPE")
        image_input = schema.inputs[0]
        self.assertEqual(image_input.kwargs["upload"], "image_upload")
        self.assertEqual(image_input.kwargs["image_folder"], "input")
        self.assertNotIn("remote", image_input.kwargs)

        v1_info = schema.get_v1_info(include_hidden=False)
        self.assertEqual(v1_info["input_order"]["required"], ["image", "aspect_ratio"])
        self.assertEqual(v1_info["input_order"]["optional"], ["editor_state_json"])

    def test_crop_mask_apply_schema_exposes_expected_inputs_and_outputs(self):
        node_map = self._get_node_map()
        schema = node_map["BurveCropMaskApply"].define_schema()

        self.assertEqual(
            [item.id for item in schema.inputs],
            ["base_image", "new_image", "crop_region_pipe", "mask", "strict_aspect_ratio"],
        )
        self.assertEqual(
            [item.id for item in schema.outputs],
            ["edited_image", "placed_image_white_bg", "masked_placed_image_white_bg", "status"],
        )
        self.assertTrue(schema.inputs[-1].kwargs["advanced"])
        self.assertEqual(schema.inputs[-1].kwargs["default"], False)

        v1_info = schema.get_v1_info(include_hidden=False)
        self.assertEqual(
            v1_info["input_order"]["required"],
            ["base_image", "new_image", "crop_region_pipe", "mask", "strict_aspect_ratio"],
        )
        self.assertEqual(v1_info["input_order"]["optional"], [])

    def test_dependency_gate_fails_when_dynamic_combo_support_is_missing(self):
        v3_extension_module = importlib.import_module("v3_extension")

        with mock.patch.object(sys.modules["comfy_api.latest"].IO, "DynamicCombo", new=pytypes.SimpleNamespace()):
            with self.assertRaisesRegex(RuntimeError, "DynamicCombo support"):
                asyncio.run(v3_extension_module.comfy_entrypoint())

    def test_dependency_gate_fails_when_google_genai_version_is_too_old(self):
        with mock.patch.object(gemini_service_module.genai, "__version__", "1.52.0"):
            with self.assertRaisesRegex(RuntimeError, r"google-genai>=3\.8\.0,<4"):
                gemini_service_module.ensure_google_genai_compatibility()


class BurveImageInfoTests(unittest.TestCase):
    def test_image_info_reports_dimensions_and_aspect_ratio(self):
        node = BurveImageInfo()

        info, width, height, aspect_ratio = node.inspect(torch.ones((1, 768, 1024, 3)))

        self.assertEqual(width, 1024)
        self.assertEqual(height, 768)
        self.assertEqual(aspect_ratio, "4:3")
        self.assertIn("Size: 1024x768 px", info)
        self.assertIn("Aspect ratio: 4:3", info)

    def test_image_info_reports_square_aspect_ratio(self):
        node = BurveImageInfo()

        _, _, _, aspect_ratio = node.inspect(torch.ones((1, 512, 512, 3)))

        self.assertEqual(aspect_ratio, "1:1")

    def test_image_info_uses_shared_dimensions_for_batched_input(self):
        node = BurveImageInfo()

        _, width, height, aspect_ratio = node.inspect(torch.ones((4, 1080, 1920, 3)))

        self.assertEqual(width, 1920)
        self.assertEqual(height, 1080)
        self.assertEqual(aspect_ratio, "16:9")

    def test_image_info_node_is_registered_in_v3_extension(self):
        extension = asyncio.run(package_module.comfy_entrypoint())
        node_list = asyncio.run(extension.get_node_list())
        node_map = {node_cls.define_schema().node_id: node_cls for node_cls in node_list}

        self.assertIn("BurveImageInfo", node_map)
        self.assertEqual(node_map["BurveImageInfo"].define_schema().node_id, "BurveImageInfo")


class BurveCropMaskLoadTests(unittest.TestCase):
    def _make_gradient_image(self, path, size=(8, 6)):
        image = nodes_module.Image.new("RGB", size)
        for y in range(size[1]):
            for x in range(size[0]):
                image.putpixel((x, y), (x * 20, y * 30, (x + y) * 10))
        image.save(path)

    def _write_test_image(self, temp_dir, name="sample.png", size=(8, 6)):
        path = os.path.join(temp_dir, name)
        os.makedirs(os.path.dirname(path), exist_ok=True)
        self._make_gradient_image(path, size=size)
        return path

    def _patch_input_dir(self, temp_dir):
        return mock.patch.object(BurveCropMaskLoad, "_get_input_directory", return_value=temp_dir)

    def test_blank_state_returns_default_crop_and_empty_mask(self):
        node = BurveCropMaskLoad()

        with tempfile.TemporaryDirectory() as temp_dir:
            self._write_test_image(temp_dir)
            with self._patch_input_dir(temp_dir):
                image, cut_image, image_mask, aspect_ratio, crop_region_pipe = node.load(
                    image="sample.png",
                    aspect_ratio="1:1",
                    editor_state_json="",
                )

        self.assertEqual(tuple(image.shape), (1, 6, 8, 3))
        self.assertEqual(tuple(cut_image.shape), (1, 6, 6, 3))
        self.assertEqual(tuple(image_mask.shape), (1, 6, 8))
        self.assertEqual(float(image_mask.sum().item()), 0.0)
        self.assertEqual(aspect_ratio, "1:1")
        self.assertEqual(crop_region_pipe["crop"], {"x": 1, "y": 0, "width": 6, "height": 6})

    def test_fixed_editor_state_produces_expected_crop_pixels(self):
        node = BurveCropMaskLoad()
        state = json.dumps(
            {
                "version": 1,
                "image_name": "sample.png",
                "source_size": {"width": 8, "height": 6},
                "aspect_ratio": "3:2",
                "crop": {"x": 2, "y": 2, "width": 3, "height": 2},
                "viewport": {"zoom": 1.0, "pan_x": 0.0, "pan_y": 0.0},
                "brush": {"radius_px": 48, "softness": 0.35, "opacity": 1.0, "mode": "paint"},
                "strokes": [],
            }
        )

        with tempfile.TemporaryDirectory() as temp_dir:
            self._write_test_image(temp_dir)
            with self._patch_input_dir(temp_dir):
                _, cut_image, _, _, crop_region_pipe = node.load(
                    image="sample.png",
                    aspect_ratio="3:2",
                    editor_state_json=state,
                )

        self.assertEqual(tuple(cut_image.shape), (1, 2, 3, 3))
        self.assertAlmostEqual(float(cut_image[0, 0, 0, 0].item()), 40.0 / 255.0, places=5)
        self.assertAlmostEqual(float(cut_image[0, 0, 0, 1].item()), 60.0 / 255.0, places=5)
        self.assertEqual(crop_region_pipe["crop"], {"x": 2, "y": 2, "width": 3, "height": 2})

    def test_validate_inputs_rejects_malformed_state_json(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            self._write_test_image(temp_dir)
            with self._patch_input_dir(temp_dir):
                result = BurveCropMaskLoad.VALIDATE_INPUTS(
                    image="sample.png",
                    aspect_ratio="1:1",
                    editor_state_json="{bad json",
                )

        self.assertIn("valid JSON", result)

    def test_validate_inputs_rejects_out_of_bounds_crop(self):
        state = json.dumps(
            {
                "version": 1,
                "image_name": "sample.png",
                "source_size": {"width": 8, "height": 6},
                "crop": {"x": 6, "y": 0, "width": 6, "height": 6},
                "strokes": [],
            }
        )

        with tempfile.TemporaryDirectory() as temp_dir:
            self._write_test_image(temp_dir)
            with self._patch_input_dir(temp_dir):
                result = BurveCropMaskLoad.VALIDATE_INPUTS(
                    image="sample.png",
                    aspect_ratio="1:1",
                    editor_state_json=state,
                )

        self.assertIn("inside the source image", result)

    def test_crop_region_pipe_normalization_rejects_wrong_kind(self):
        with self.assertRaisesRegex(ValueError, "unexpected kind"):
            BurveCropMaskLoad._normalize_crop_region_pipe(
                {
                    "kind": "wrong.kind",
                    "version": CROP_REGION_PIPE_VERSION,
                    "crop": {"x": 0, "y": 0, "width": 1, "height": 1},
                }
            )

    def test_mask_replay_is_soft_and_clipped_to_crop(self):
        node = BurveCropMaskLoad()
        state = json.dumps(
            {
                "version": 1,
                "image_name": "sample.png",
                "source_size": {"width": 8, "height": 6},
                "aspect_ratio": "1:1",
                "crop": {"x": 1, "y": 0, "width": 6, "height": 6},
                "viewport": {"zoom": 1.0, "pan_x": 0.0, "pan_y": 0.0},
                "brush": {"radius_px": 2, "softness": 0.5, "opacity": 1.0, "mode": "paint"},
                "strokes": [
                    {
                        "mode": "paint",
                        "radius_px": 2,
                        "softness": 0.5,
                        "opacity": 1.0,
                        "points": [[0.5, 0.5], [3.0, 3.0]],
                    }
                ],
            }
        )

        with tempfile.TemporaryDirectory() as temp_dir:
            self._write_test_image(temp_dir)
            with self._patch_input_dir(temp_dir):
                _, _, image_mask, _, _ = node.load(
                    image="sample.png",
                    aspect_ratio="1:1",
                    editor_state_json=state,
                )

        self.assertEqual(tuple(image_mask.shape), (1, 6, 8))
        self.assertGreater(float(image_mask.max().item()), 0.0)
        self.assertLessEqual(float(image_mask.max().item()), 1.0)
        self.assertEqual(float(image_mask[0, 0, 0].item()), 0.0)
        self.assertGreater(float(image_mask[0, 2, 2].item()), 0.0)

    def test_fill_mask_covers_crop_and_allows_later_erase(self):
        node = BurveCropMaskLoad()
        state = json.dumps(
            {
                "version": 1,
                "image_name": "sample.png",
                "source_size": {"width": 8, "height": 6},
                "aspect_ratio": "1:1",
                "crop": {"x": 1, "y": 0, "width": 6, "height": 6},
                "viewport": {"zoom": 1.0, "pan_x": 0.0, "pan_y": 0.0},
                "brush": {"radius_px": 2, "softness": 0, "opacity": 1.0, "mode": "erase"},
                "strokes": [
                    {
                        "mode": "fill",
                        "radius_px": 1,
                        "softness": 0,
                        "opacity": 1.0,
                        "points": [[1, 0]],
                    },
                    {
                        "mode": "erase",
                        "radius_px": 1,
                        "softness": 0,
                        "opacity": 1.0,
                        "points": [[3, 3]],
                    },
                ],
            }
        )

        with tempfile.TemporaryDirectory() as temp_dir:
            self._write_test_image(temp_dir)
            with self._patch_input_dir(temp_dir):
                _, _, image_mask, _, _ = node.load(
                    image="sample.png",
                    aspect_ratio="1:1",
                    editor_state_json=state,
                )

        self.assertEqual(float(image_mask[0, 0, 0].item()), 0.0)
        self.assertEqual(float(image_mask[0, 0, 1].item()), 1.0)
        self.assertEqual(float(image_mask[0, 3, 3].item()), 0.0)
        self.assertEqual(float(image_mask[0, 5, 6].item()), 1.0)
        self.assertEqual(float(image_mask[0, 5, 7].item()), 0.0)

    def test_bucket_runs_survive_normalization_and_replay_with_later_erase(self):
        node = BurveCropMaskLoad()
        bucket = {
            "mode": "bucket",
            "radius_px": 1,
            "softness": 0,
            "opacity": 1,
            "points": [[3, 2]],
            "seed": [3, 2],
            "runs": [[y, 0, 8] for y in range(6)],
        }
        normalized, = BurveCropMaskLoad._normalize_strokes([bucket])
        self.assertEqual(normalized["seed"], [3.0, 2.0])
        self.assertEqual(normalized["runs"], bucket["runs"])

        state = json.dumps(
            {
                "version": 1,
                "image_name": "sample.png",
                "source_size": {"width": 8, "height": 6},
                "aspect_ratio": "1:1",
                "crop": {"x": 1, "y": 0, "width": 6, "height": 6},
                "viewport": {"zoom": 1.0, "pan_x": 0.0, "pan_y": 0.0},
                "brush": {"radius_px": 1, "softness": 0, "opacity": 1.0, "mode": "erase"},
                "strokes": [
                    bucket,
                    {
                        "mode": "erase",
                        "radius_px": 1,
                        "softness": 0,
                        "opacity": 1.0,
                        "points": [[3, 2]],
                    },
                ],
            }
        )

        with tempfile.TemporaryDirectory() as temp_dir:
            self._write_test_image(temp_dir)
            with self._patch_input_dir(temp_dir):
                _, _, image_mask, _, _ = node.load(
                    image="sample.png",
                    aspect_ratio="1:1",
                    editor_state_json=state,
                )

        self.assertEqual(float(image_mask[0, 0, 0].item()), 0.0)
        self.assertEqual(float(image_mask[0, 0, 1].item()), 1.0)
        self.assertEqual(float(image_mask[0, 2, 2].item()), 0.0)
        self.assertEqual(float(image_mask[0, 2, 3].item()), 0.0)
        self.assertEqual(float(image_mask[0, 2, 4].item()), 0.0)
        self.assertEqual(float(image_mask[0, 5, 6].item()), 1.0)
        self.assertEqual(float(image_mask[0, 5, 7].item()), 0.0)

    def test_bucket_runs_are_clipped_when_crop_changes(self):
        strokes = BurveCropMaskLoad._normalize_strokes(
            [
                {
                    "mode": "bucket",
                    "radius_px": 1,
                    "softness": 0,
                    "opacity": 1,
                    "points": [[0, 0]],
                    "seed": [0, 0],
                    "runs": [[0, 0, 8], [1, 0, 8], [2, 0, 8], [3, 0, 8]],
                }
            ]
        )
        mask = BurveCropMaskLoad._render_mask_strokes(
            image_width=8,
            image_height=6,
            crop={"x": 2, "y": 1, "width": 3, "height": 3},
            strokes=strokes,
        )

        self.assertEqual(float(mask.sum()), 9.0)
        self.assertEqual(float(mask[0, 2]), 0.0)
        self.assertEqual(float(mask[1, 1]), 0.0)
        self.assertEqual(float(mask[1, 2]), 1.0)
        self.assertEqual(float(mask[3, 4]), 1.0)
        self.assertEqual(float(mask[3, 5]), 0.0)

    def test_is_changed_tracks_image_bytes_and_state(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            image_path = self._write_test_image(temp_dir)
            with self._patch_input_dir(temp_dir):
                first = BurveCropMaskLoad.IS_CHANGED("sample.png", "1:1", "")
                second = BurveCropMaskLoad.IS_CHANGED("sample.png", "1:1", '{"version":1}')

                image = nodes_module.Image.open(image_path).convert("RGB")
                image.putpixel((0, 0), (255, 0, 0))
                image.save(image_path)
                third = BurveCropMaskLoad.IS_CHANGED("sample.png", "1:1", '{"version":1}')

        self.assertNotEqual(first, second)
        self.assertNotEqual(second, third)

    def test_fallback_input_dir_helpers_work_without_folder_paths(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            self._write_test_image(temp_dir, name="nested/example.png")
            with self._patch_input_dir(temp_dir):
                files = BurveCropMaskLoad._list_input_images()
                exists = BurveCropMaskLoad._exists_annotated_filepath("nested/example.png")
                resolved = BurveCropMaskLoad._get_annotated_filepath("nested/example.png")

        self.assertEqual(files, ["nested/example.png"])
        self.assertTrue(exists)
        self.assertTrue(resolved.endswith(os.path.join("nested", "example.png")))

    def test_input_types_leave_image_refresh_to_the_custom_editor(self):
        input_types = BurveCropMaskLoad.INPUT_TYPES()
        image_spec = input_types["required"]["image"]
        image_meta = image_spec[1]

        self.assertTrue(image_meta["image_upload"])
        self.assertEqual(image_meta["image_folder"], "input")
        self.assertNotIn("remote", image_meta)


class BurveCropMaskApplyTests(unittest.TestCase):
    def _make_pipe(self, width=4, height=4, aspect_ratio="1:1", crop=None):
        crop = crop or {"x": 1, "y": 1, "width": 2, "height": 2}
        return {
            "kind": CROP_REGION_PIPE_KIND,
            "version": CROP_REGION_PIPE_VERSION,
            "source_width": width,
            "source_height": height,
            "aspect_ratio": aspect_ratio,
            "crop": crop,
        }

    def test_apply_composites_outputs_and_ignores_mask_outside_crop(self):
        node = BurveCropMaskApply()
        base_image = torch.zeros((1, 4, 4, 3), dtype=torch.float32)
        new_image = torch.full((1, 2, 2, 3), 0.25, dtype=torch.float32)
        mask = torch.zeros((1, 4, 4), dtype=torch.float32)
        mask[0, 0, 0] = 1.0
        mask[0, 1, 1] = 1.0
        mask[0, 1, 2] = 0.5
        crop_region_pipe = self._make_pipe()

        edited_image, placed_image_white_bg, masked_placed_image_white_bg, status = node.apply(
            base_image=base_image,
            new_image=new_image,
            crop_region_pipe=crop_region_pipe,
            mask=mask,
        )

        self.assertEqual(tuple(edited_image.shape), (1, 4, 4, 3))
        self.assertEqual(tuple(placed_image_white_bg.shape), (1, 4, 4, 3))
        self.assertEqual(tuple(masked_placed_image_white_bg.shape), (1, 4, 4, 3))
        self.assertEqual(status, "")

        self.assertAlmostEqual(float(edited_image[0, 0, 0, 0].item()), 0.0, places=6)
        self.assertAlmostEqual(float(edited_image[0, 1, 1, 0].item()), 0.25, places=6)
        self.assertAlmostEqual(float(edited_image[0, 1, 2, 0].item()), 0.125, places=6)
        self.assertAlmostEqual(float(edited_image[0, 0, 1, 0].item()), 0.0, places=6)

        self.assertAlmostEqual(float(placed_image_white_bg[0, 0, 0, 0].item()), 1.0, places=6)
        self.assertAlmostEqual(float(placed_image_white_bg[0, 1, 1, 0].item()), 0.25, places=6)
        self.assertAlmostEqual(float(placed_image_white_bg[0, 2, 2, 0].item()), 0.25, places=6)

        self.assertAlmostEqual(float(masked_placed_image_white_bg[0, 0, 0, 0].item()), 1.0, places=6)
        self.assertAlmostEqual(float(masked_placed_image_white_bg[0, 1, 1, 0].item()), 0.25, places=6)
        self.assertAlmostEqual(float(masked_placed_image_white_bg[0, 1, 2, 0].item()), 0.625, places=6)
        self.assertAlmostEqual(float(masked_placed_image_white_bg[0, 2, 1, 0].item()), 1.0, places=6)

    def test_apply_upscales_smaller_new_image_to_crop(self):
        node = BurveCropMaskApply()
        base_image = torch.zeros((1, 4, 4, 3), dtype=torch.float32)
        new_image = torch.full((1, 1, 1, 3), 0.4, dtype=torch.float32)
        mask = torch.ones((1, 4, 4), dtype=torch.float32)
        crop_region_pipe = self._make_pipe()

        _, placed_image_white_bg, _, status = node.apply(
            base_image=base_image,
            new_image=new_image,
            crop_region_pipe=crop_region_pipe,
            mask=mask,
        )

        self.assertAlmostEqual(float(placed_image_white_bg[0, 1, 1, 0].item()), 0.4, places=6)
        self.assertAlmostEqual(float(placed_image_white_bg[0, 2, 2, 0].item()), 0.4, places=6)
        self.assertEqual(status, "")

    def test_apply_auto_fits_near_match_and_returns_warning(self):
        node = BurveCropMaskApply()
        crop_region_pipe = self._make_pipe(width=6, height=9, aspect_ratio="2:3", crop={"x": 1, "y": 1, "width": 4, "height": 6})
        edited_image, placed_image_white_bg, masked_placed_image_white_bg, status = node.apply(
            base_image=torch.zeros((1, 9, 6, 3), dtype=torch.float32),
            new_image=torch.linspace(0.0, 1.0, steps=212 * 316 * 3, dtype=torch.float32).reshape(1, 316, 212, 3),
            crop_region_pipe=crop_region_pipe,
            mask=torch.ones((1, 9, 6), dtype=torch.float32),
        )

        self.assertEqual(tuple(edited_image.shape), (1, 9, 6, 3))
        self.assertEqual(tuple(placed_image_white_bg.shape), (1, 9, 6, 3))
        self.assertEqual(tuple(masked_placed_image_white_bg.shape), (1, 9, 6, 3))
        self.assertIn("normalized to 2:3 by centered crop", status)
        self.assertIn("53:79", status)
        self.assertIn("0.63%", status)

    def test_apply_rejects_near_match_when_strict_mode_is_enabled(self):
        node = BurveCropMaskApply()
        with self.assertRaisesRegex(ValueError, "strict_aspect_ratio is enabled"):
            node.apply(
                base_image=torch.zeros((1, 9, 6, 3), dtype=torch.float32),
                new_image=torch.zeros((1, 316, 212, 3), dtype=torch.float32),
                crop_region_pipe=self._make_pipe(
                    width=6,
                    height=9,
                    aspect_ratio="2:3",
                    crop={"x": 1, "y": 1, "width": 4, "height": 6},
                ),
                mask=torch.zeros((1, 9, 6), dtype=torch.float32),
                strict_aspect_ratio=True,
            )

    def test_apply_rejects_large_aspect_ratio_mismatch_in_forgiving_mode(self):
        node = BurveCropMaskApply()
        with self.assertRaisesRegex(ValueError, "safe auto-fit"):
            node.apply(
                base_image=torch.zeros((1, 9, 6, 3), dtype=torch.float32),
                new_image=torch.zeros((1, 8, 8, 3), dtype=torch.float32),
                crop_region_pipe=self._make_pipe(
                    width=6,
                    height=9,
                    aspect_ratio="2:3",
                    crop={"x": 1, "y": 1, "width": 4, "height": 6},
                ),
                mask=torch.zeros((1, 9, 6), dtype=torch.float32),
            )

    def test_apply_helper_reports_expected_trim_for_documented_case(self):
        trim_fraction = BurveCropMaskApply._aspect_crop_loss_fraction(3392, 5056, "2:3")
        message = BurveCropMaskApply._format_aspect_ratio_message(3392, 5056, "2:3", trim_fraction, "warning")

        self.assertAlmostEqual(trim_fraction, 0.0062893081761006275, places=9)
        self.assertIn("3392x5056 (53:79)", message)
        self.assertIn("0.63%", message)

    def test_apply_rejects_batch_sizes_other_than_one(self):
        node = BurveCropMaskApply()
        with self.assertRaisesRegex(ValueError, "base_image must have batch size 1"):
            node.apply(
                base_image=torch.zeros((2, 4, 4, 3), dtype=torch.float32),
                new_image=torch.zeros((1, 2, 2, 3), dtype=torch.float32),
                crop_region_pipe=self._make_pipe(),
                mask=torch.zeros((1, 4, 4), dtype=torch.float32),
            )

    def test_apply_rejects_source_size_mismatch(self):
        node = BurveCropMaskApply()
        with self.assertRaisesRegex(ValueError, "source size must match"):
            node.apply(
                base_image=torch.zeros((1, 4, 4, 3), dtype=torch.float32),
                new_image=torch.zeros((1, 2, 2, 3), dtype=torch.float32),
                crop_region_pipe=self._make_pipe(width=8, height=4),
                mask=torch.zeros((1, 4, 4), dtype=torch.float32),
            )

    def test_apply_rejects_mask_dimension_mismatch(self):
        node = BurveCropMaskApply()
        with self.assertRaisesRegex(ValueError, "mask dimensions must match"):
            node.apply(
                base_image=torch.zeros((1, 4, 4, 3), dtype=torch.float32),
                new_image=torch.zeros((1, 2, 2, 3), dtype=torch.float32),
                crop_region_pipe=self._make_pipe(),
                mask=torch.zeros((1, 3, 4), dtype=torch.float32),
            )

    def test_apply_rejects_invalid_crop_region_pipe(self):
        node = BurveCropMaskApply()
        with self.assertRaisesRegex(ValueError, "unexpected kind"):
            node.apply(
                base_image=torch.zeros((1, 4, 4, 3), dtype=torch.float32),
                new_image=torch.zeros((1, 2, 2, 3), dtype=torch.float32),
                crop_region_pipe={
                    "kind": "wrong.kind",
                    "version": CROP_REGION_PIPE_VERSION,
                    "source_width": 4,
                    "source_height": 4,
                    "aspect_ratio": "1:1",
                    "crop": {"x": 1, "y": 1, "width": 2, "height": 2},
                },
                mask=torch.zeros((1, 4, 4), dtype=torch.float32),
            )


class BurveImageGenAuthTests(unittest.TestCase):
    def test_google_node_builds_aistudio_client_with_api_key(self):
        node = BurveGoogleImageGen()

        with mock.patch.dict(os.environ, {"GEMINI_API_KEY": "test-key"}, clear=False):
            with mock.patch.object(nodes_module.genai, "Client") as mock_client:
                node._build_client()

        mock_client.assert_called_once_with(
            api_key="test-key",
            http_options={"api_version": "v1beta", "retry_options": {"attempts": 1}},
        )

    def test_vertex_node_builds_vertex_client_with_project_and_location(self):
        node = BurveVertexImageGen()

        with mock.patch.dict(
            os.environ,
            {
                "GOOGLE_CLOUD_PROJECT": "demo-project",
                "GOOGLE_CLOUD_LOCATION": "us-central1",
            },
            clear=False,
        ):
            with mock.patch.object(nodes_module.genai, "Client") as mock_client:
                node._build_client()

        mock_client.assert_called_once_with(
            vertexai=True,
            project="demo-project",
            location="us-central1",
            http_options={"retry_options": {"attempts": 1}},
        )

    def test_google_node_missing_auth_mentions_gemini_key_only(self):
        node = BurveGoogleImageGen()

        with mock.patch.dict(os.environ, {"GEMINI_API_KEY": ""}, clear=False):
            error = node._get_provider_auth_error()

        self.assertIn("GEMINI_API_KEY", error)
        self.assertNotIn("GOOGLE_CLOUD_PROJECT", error)
        self.assertNotIn("GOOGLE_CLOUD_LOCATION", error)

    def test_vertex_node_missing_auth_mentions_vertex_setup_not_gemini_key_setup(self):
        node = BurveVertexImageGen()

        with mock.patch.dict(
            os.environ,
            {
                "GOOGLE_CLOUD_PROJECT": "",
                "GOOGLE_CLOUD_LOCATION": "",
                "GEMINI_API_KEY": "should-not-matter",
            },
            clear=False,
        ):
            error = node._get_provider_auth_error()

        self.assertIn("ignores GEMINI_API_KEY", error)
        self.assertIn("GOOGLE_CLOUD_PROJECT", error)
        self.assertIn("GOOGLE_CLOUD_LOCATION", error)
        self.assertIn("gcloud auth application-default login", error)
        self.assertNotIn("setx GEMINI_API_KEY", error)

    def test_vertex_node_explains_that_credentials_do_not_replace_project_and_location(self):
        node = BurveVertexImageGen()

        with mock.patch.dict(
            os.environ,
            {
                "GOOGLE_APPLICATION_CREDENTIALS": "/tmp/vertex.json",
                "GOOGLE_CLOUD_PROJECT": "",
                "GOOGLE_CLOUD_LOCATION": "",
                "GEMINI_API_KEY": "should-be-ignored",
            },
            clear=False,
        ):
            error = node._get_provider_auth_error()

        self.assertIn("ignores GEMINI_API_KEY", error)
        self.assertIn("GOOGLE_APPLICATION_CREDENTIALS or ADC authenticates you", error)
        self.assertIn("does not replace GOOGLE_CLOUD_PROJECT and GOOGLE_CLOUD_LOCATION", error)
        self.assertIn("Credentials alone do not supply the required project and region", error)
        self.assertIn("Missing required environment variables: GOOGLE_CLOUD_PROJECT, GOOGLE_CLOUD_LOCATION", error)


class BurveDebugNodeTests(unittest.TestCase):
    def test_debug_gemini_key_reports_presence(self):
        node = BurveDebugGeminiKey()

        with mock.patch.dict(os.environ, {"GEMINI_API_KEY": "abcd1234efgh"}, clear=False):
            info, = node.run()

        self.assertIn("GEMINI_API_KEY detected inside ComfyUI", info)
        self.assertIn("length = 12", info)
        self.assertIn("start  = abcd", info)
        self.assertIn("end    = efgh", info)

    def test_debug_vertex_auth_reports_env_state(self):
        node = BurveDebugVertexAuth()

        with mock.patch.dict(
            os.environ,
            {
                "GOOGLE_CLOUD_PROJECT": "demo-project",
                "GOOGLE_CLOUD_LOCATION": "europe-west4",
                "GOOGLE_APPLICATION_CREDENTIALS": "/tmp/vertex.json",
            },
            clear=False,
        ):
            info, = node.run()

        self.assertIn("GOOGLE_CLOUD_PROJECT present: yes", info)
        self.assertIn("GOOGLE_CLOUD_LOCATION present: yes", info)
        self.assertIn("GOOGLE_APPLICATION_CREDENTIALS present: yes", info)
        self.assertIn("project = demo-project", info)
        self.assertIn("location = europe-west4", info)
        self.assertIn("credentials_path = /tmp/vertex.json", info)
        self.assertIn("gcloud auth application-default login", info)

    def test_debug_vertex_auth_explains_credentials_do_not_complete_config(self):
        node = BurveDebugVertexAuth()

        with mock.patch.dict(
            os.environ,
            {
                "GOOGLE_CLOUD_PROJECT": "",
                "GOOGLE_CLOUD_LOCATION": "",
                "GOOGLE_APPLICATION_CREDENTIALS": "/tmp/vertex.json",
            },
            clear=False,
        ):
            info, = node.run()

        self.assertIn("GOOGLE_APPLICATION_CREDENTIALS present: yes", info)
        self.assertIn("Authentication configured: yes", info)
        self.assertIn("Credentials authenticate the request.", info)
        self.assertIn("GOOGLE_CLOUD_PROJECT and GOOGLE_CLOUD_LOCATION are still required by this node.", info)
        self.assertIn("does not mean the node is fully configured", info)
        self.assertIn("Missing required config: GOOGLE_CLOUD_PROJECT, GOOGLE_CLOUD_LOCATION", info)


class GeminiImageModernizationTests(unittest.TestCase):
    @staticmethod
    def _png_bytes(width=2, height=2, color=(64, 128, 192)):
        image = gemini_service_module.Image.new("RGB", (width, height), color)
        output = io.BytesIO()
        image.save(output, format="PNG")
        return output.getvalue()

    @staticmethod
    def _reference_pack(count, role="object"):
        return {
            "kind": gemini_service_module.GEMINI_REFERENCE_PIPE_KIND,
            "version": gemini_service_module.GEMINI_REFERENCE_PIPE_VERSION,
            "items": [
                {
                    "image": torch.ones((1, 2, 2, 3)),
                    "role": role,
                    "label": f"reference-{index}",
                }
                for index in range(count)
            ],
        }

    def test_current_catalog_default_and_retired_aliases(self):
        self.assertEqual(
            gemini_service_module.DEFAULT_GEMINI_IMAGE_MODEL,
            "gemini-nano-banana-2.1",
        )
        self.assertEqual(
            list(gemini_service_module.GEMINI_IMAGE_MODEL_SPECS),
            [
                "gemini-nano-banana-2.1",
                "gemini-nano-banana-3",
                "gemini-3.1-flash-image",
                "gemini-3-pro-image",
                "gemini-3.1-flash-lite-image",
                "gemini-2.5-flash-image",
            ],
        )
        flash = gemini_service_module.normalize_model_selection(
            "gemini-3.1-flash-image-preview"
        )
        pro = gemini_service_module.normalize_model_selection(
            "gemini-3-pro-image-preview"
        )
        self.assertEqual(flash.model_id, "gemini-3.1-flash-image")
        self.assertEqual(pro.model_id, "gemini-3-pro-image")
        self.assertIn("Model migration", flash.messages[0])

        flash_spec = gemini_service_module.get_model_spec("gemini-3.1-flash-image")
        self.assertEqual(flash_spec.lifecycle_status, "deprecated")
        self.assertIsNone(flash_spec.retirement_date)
        flash_messages = " ".join(flash.messages).lower()
        self.assertIn("deprecated", flash_messages)
        self.assertIn("no shutdown date", flash_messages)
        self.assertIn("gemini-nano-banana-2.1", flash_messages)
        legacy_spec = gemini_service_module.get_model_spec("gemini-2.5-flash-image")
        self.assertEqual(legacy_spec.lifecycle_status, "legacy")
        self.assertEqual(legacy_spec.retirement_date, "2027-03-15")
        legacy = gemini_service_module.normalize_model_selection("gemini-2.5-flash-image")
        self.assertEqual(legacy.model_id, "gemini-2.5-flash-image")
        self.assertIn("2027-03-15", " ".join(legacy.messages))

    def test_auto_api_routing_and_default_storage(self):
        flash = gemini_service_module.prepare_gemini_request(
            provider_id="aistudio",
            prompt="prompt",
            model="gemini-3.1-flash-image",
            seed=1,
        )
        pro = gemini_service_module.prepare_gemini_request(
            provider_id="aistudio",
            prompt="prompt",
            model="gemini-3-pro-image",
            seed=1,
        )
        lite = gemini_service_module.prepare_gemini_request(
            provider_id="aistudio",
            prompt="prompt",
            model="gemini-3.1-flash-lite-image",
            seed=1,
        )
        legacy = gemini_service_module.prepare_gemini_request(
            provider_id="aistudio",
            prompt="prompt",
            model="gemini-2.5-flash-image",
            seed=1,
        )

        self.assertEqual(flash.api_mode, "interactions")
        self.assertEqual(pro.api_mode, "interactions")
        self.assertFalse(flash.interaction_kwargs["store"])
        self.assertEqual(lite.api_mode, "generate_content")
        self.assertEqual(legacy.api_mode, "generate_content")

    def test_vertex_location_routing_and_strict_mode(self):
        flash = gemini_service_module.prepare_gemini_request(
            provider_id="vertex",
            prompt="prompt",
            model="gemini-3.1-flash-image",
            seed=1,
            configured_location="europe-west4",
        )
        legacy = gemini_service_module.prepare_gemini_request(
            provider_id="vertex",
            prompt="prompt",
            model="gemini-2.5-flash-image",
            seed=1,
            configured_location="europe-west4",
        )
        self.assertEqual(flash.effective_location, "global")
        self.assertEqual(flash.api_mode, "generate_content")
        self.assertEqual(legacy.effective_location, "europe-west4")

        with self.assertRaisesRegex(ValueError, "global-only"):
            gemini_service_module.prepare_gemini_request(
                provider_id="vertex",
                prompt="prompt",
                model="gemini-3-pro-image",
                seed=1,
                configured_location="europe-west4",
                vertex_location_mode="configured",
            )

    def test_output_format_controls_are_only_sent_on_supported_contracts(self):
        flash_default = gemini_service_module.prepare_gemini_request(
            provider_id="aistudio",
            prompt="prompt",
            model="gemini-3.1-flash-image",
            seed=1,
        )
        image_format = flash_default.interaction_kwargs["response_format"][1]
        self.assertNotIn("mime_type", image_format)

        flash_jpeg = gemini_service_module.prepare_gemini_request(
            provider_id="aistudio",
            prompt="prompt",
            model={
                "model": "gemini-3.1-flash-image",
                "aspect_ratio": "1:1",
                "resolution": "1K",
                "search_mode": "off",
                "thinking_level": "MINIMAL",
                "include_thoughts": False,
                "output_mime_type": "image/jpeg",
                "prominent_people": "allow",
            },
            seed=1,
        )
        self.assertEqual(
            flash_jpeg.interaction_kwargs["response_format"][1]["mime_type"],
            "image/jpeg",
        )

        vertex = gemini_service_module.prepare_gemini_request(
            provider_id="vertex",
            prompt="prompt",
            model="gemini-3.1-flash-image",
            seed=1,
            configured_location="us-central1",
            vertex_output_mime_type="image/heif",
        )
        self.assertEqual(vertex.config.image_config.output_mime_type, "image/heif")
        with self.assertRaisesRegex(ValueError, "does not support Vertex output type"):
            gemini_service_module.prepare_gemini_request(
                provider_id="vertex",
                prompt="prompt",
                model="gemini-2.5-flash-image",
                seed=1,
                configured_location="us-central1",
                vertex_output_mime_type="image/heif",
            )

    def test_stateful_interactions_require_resumable_matching_pipe(self):
        prior = gemini_service_module.build_interaction_pipe(
            provider_id="aistudio",
            model_id="gemini-3.1-flash-image",
            api_mode="interactions",
            interaction_id="interaction-1",
            stored=True,
        )
        request = gemini_service_module.prepare_gemini_request(
            provider_id="aistudio",
            prompt="edit it",
            model="gemini-3.1-flash-image",
            seed=1,
            conversation_mode="stateful",
            previous_interaction=prior,
        )
        self.assertTrue(request.interaction_kwargs["store"])
        self.assertEqual(
            request.interaction_kwargs["previous_interaction_id"],
            "interaction-1",
        )

        nonstored = dict(prior, stored=False)
        with self.assertRaisesRegex(ValueError, "store=false"):
            gemini_service_module.prepare_gemini_request(
                provider_id="aistudio",
                prompt="edit it",
                model="gemini-3.1-flash-image",
                seed=1,
                conversation_mode="stateful",
                previous_interaction=nonstored,
            )
        with self.assertRaisesRegex(ValueError, "model_id mismatch"):
            gemini_service_module.prepare_gemini_request(
                provider_id="aistudio",
                prompt="edit it",
                model="gemini-3-pro-image",
                seed=1,
                conversation_mode="stateful",
                previous_interaction=prior,
            )

    def test_model_specific_ratios_reference_limits_and_video(self):
        flash = gemini_service_module.prepare_gemini_request(
            provider_id="aistudio",
            prompt="prompt",
            model={
                "model": "gemini-3.1-flash-image",
                "aspect_ratio": "1:8",
                "resolution": "512",
                "search_mode": "off",
                "thinking_level": "MINIMAL",
                "include_thoughts": False,
                "output_mime_type": "image/png",
                "prominent_people": "allow",
            },
            seed=1,
            video=b"video-bytes",
        )
        self.assertEqual(flash.api_mode, "interactions")
        self.assertTrue(
            any(block.get("type") == "video" for block in flash.interaction_kwargs["input"])
        )

        with self.assertRaisesRegex(ValueError, "Invalid value for aspect_ratio"):
            gemini_service_module.prepare_gemini_request(
                provider_id="aistudio",
                prompt="prompt",
                model={
                    "model": "gemini-3.1-flash-lite-image",
                    "aspect_ratio": "1:8",
                },
                seed=1,
            )
        with self.assertRaisesRegex(ValueError, "at most 3"):
            gemini_service_module.prepare_gemini_request(
                provider_id="aistudio",
                prompt="prompt",
                model="gemini-2.5-flash-image",
                seed=1,
                reference_pack=self._reference_pack(4),
            )
        with self.assertRaisesRegex(ValueError, "does not support video"):
            gemini_service_module.prepare_gemini_request(
                provider_id="aistudio",
                prompt="prompt",
                model="gemini-3.1-flash-lite-image",
                seed=1,
                video=b"video-bytes",
            )

    def test_role_aware_reference_and_file_blocks_are_built(self):
        request = gemini_service_module.prepare_gemini_request(
            provider_id="aistudio",
            prompt="prompt",
            model="gemini-3.1-flash-image",
            seed=1,
            reference_pack=self._reference_pack(1, role="character"),
            input_files={
                "kind": gemini_service_module.GEMINI_INPUT_FILES_PIPE_KIND,
                "version": gemini_service_module.GEMINI_INPUT_FILES_PIPE_VERSION,
                "items": [
                    {
                        "data": b"context",
                        "mime_type": "text/plain",
                        "name": "context.txt",
                    }
                ],
            },
        )
        blocks = request.interaction_kwargs["input"]
        self.assertTrue(
            any(
                block.get("type") == "text"
                and "character reference" in block.get("text", "")
                for block in blocks
            )
        )
        self.assertTrue(any(block.get("type") == "document" for block in blocks))

    def test_image_search_requires_attribution_renderer(self):
        model = {
            "model": "gemini-3.1-flash-image",
            "aspect_ratio": "1:1",
            "resolution": "1K",
            "search_mode": "image",
            "thinking_level": "MINIMAL",
            "include_thoughts": False,
            "output_mime_type": "image/png",
            "prominent_people": "allow",
        }
        with self.assertRaisesRegex(ValueError, "attribution renderer"):
            gemini_service_module.prepare_gemini_request(
                provider_id="aistudio",
                prompt="prompt",
                model=model,
                seed=1,
            )
        request = gemini_service_module.prepare_gemini_request(
            provider_id="aistudio",
            prompt="prompt",
            model=model,
            seed=1,
            grounding_renderer=gemini_service_module.GROUNDING_RENDERER_VERSION,
        )
        self.assertEqual(
            request.interaction_kwargs["tools"][0]["search_types"],
            ["image_search"],
        )

    def test_interactions_parser_preserves_order_and_thought_final_duplicates(self):
        image_bytes = self._png_bytes()
        encoded = base64.b64encode(image_bytes).decode("ascii")
        interaction = pytypes.SimpleNamespace(
            id="interaction-2",
            usage={"total_tokens": 12},
            output_text="",
            output_image=None,
            steps=[
                pytypes.SimpleNamespace(
                    type="thought",
                    summary=[
                        pytypes.SimpleNamespace(
                            type="image",
                            data=encoded,
                            mime_type="image/png",
                        )
                    ],
                ),
                pytypes.SimpleNamespace(
                    type="model_output",
                    error=None,
                    content=[
                        pytypes.SimpleNamespace(
                            type="text",
                            text="Final answer",
                            annotations=[
                                {
                                    "title": "Source",
                                    "url": "https://example.com",
                                }
                            ],
                        ),
                        pytypes.SimpleNamespace(
                            type="image",
                            data=encoded,
                            mime_type="image/png",
                        ),
                    ],
                ),
                pytypes.SimpleNamespace(
                    type="google_search_call",
                    id="call-1",
                    search_type="image_search",
                    arguments={"queries": ["example"]},
                ),
                pytypes.SimpleNamespace(
                    type="google_search_result",
                    result=[
                        pytypes.SimpleNamespace(
                            search_suggestions="<div>Suggestions</div>"
                        )
                    ],
                ),
            ],
        )
        parsed = gemini_service_module.parse_interaction_response(interaction)
        self.assertEqual(parsed.response_text, "Final answer")
        self.assertEqual(parsed.interaction_id, "interaction-2")
        self.assertEqual(len(parsed.image_artifacts), 2)
        self.assertTrue(parsed.image_artifacts[0].is_thought)
        self.assertFalse(parsed.image_artifacts[1].is_thought)
        self.assertEqual(
            [block["type"] for block in parsed.content_pipe["blocks"][:3]],
            ["image", "text", "image"],
        )
        metadata = json.loads(parsed.grounding_metadata_json)
        self.assertEqual(metadata["search_calls"][0]["search_type"], "image_search")
        self.assertEqual(
            metadata["search_suggestions_html"],
            ["<div>Suggestions</div>"],
        )

    def test_generate_content_parser_keeps_mixed_sizes_and_skips_malformed_parts(self):
        response = pytypes.SimpleNamespace(
            candidates=[
                pytypes.SimpleNamespace(
                    content=pytypes.SimpleNamespace(
                        parts=[
                            pytypes.SimpleNamespace(
                                inline_data=pytypes.SimpleNamespace(
                                    data=self._png_bytes(2, 2),
                                    mime_type="image/png",
                                ),
                                thought=False,
                                text=None,
                            ),
                            pytypes.SimpleNamespace(
                                inline_data=pytypes.SimpleNamespace(
                                    data=self._png_bytes(3, 2),
                                    mime_type="image/png",
                                ),
                                thought=False,
                                text=None,
                            ),
                            pytypes.SimpleNamespace(
                                inline_data=pytypes.SimpleNamespace(
                                    data=b"not-an-image",
                                    mime_type="image/png",
                                ),
                                thought=False,
                                text="Visible text",
                            ),
                        ]
                    ),
                    grounding_metadata=None,
                    finish_reason="STOP",
                    safety_ratings=None,
                )
            ],
            prompt_feedback=None,
            usage_metadata={"total_token_count": 5},
        )
        parsed = gemini_service_module.parse_generate_content_response(response)
        self.assertEqual(len(parsed.image_artifacts), 2)
        self.assertEqual(tuple(parsed.image_batch.shape), (1, 2, 2, 3))
        self.assertIn("differently sized final image", parsed.system_messages)
        self.assertIn("Malformed GenerateContent image part", parsed.system_messages)
        self.assertEqual(parsed.response_text, "Visible text")

    def test_generate_content_grounding_has_normalized_sources_and_citations(self):
        grounding_metadata = pytypes.SimpleNamespace(
            web_search_queries=["query"],
            image_search_steps=[{"query": "image query"}],
            search_entry_point=pytypes.SimpleNamespace(
                rendered_content="<div>Search suggestions</div>"
            ),
            grounding_chunks=[
                pytypes.SimpleNamespace(
                    web=pytypes.SimpleNamespace(
                        title="Example",
                        uri="https://example.com",
                    )
                )
            ],
            grounding_supports=[
                pytypes.SimpleNamespace(
                    segment=pytypes.SimpleNamespace(
                        text="Supported statement",
                        start_index=0,
                        end_index=19,
                    ),
                    grounding_chunk_indices=[0],
                    confidence_scores=[0.9],
                )
            ],
        )
        response = pytypes.SimpleNamespace(
            candidates=[
                pytypes.SimpleNamespace(
                    content=pytypes.SimpleNamespace(parts=[]),
                    grounding_metadata=grounding_metadata,
                    finish_reason="STOP",
                    safety_ratings=None,
                )
            ],
            prompt_feedback=None,
            usage_metadata={"total_token_count": 1},
        )
        parsed = gemini_service_module.parse_generate_content_response(response)
        metadata = json.loads(parsed.grounding_metadata_json)
        self.assertEqual(metadata["queries"], ["query"])
        self.assertEqual(metadata["sources"][0]["url"], "https://example.com")
        self.assertEqual(
            metadata["citations"][0]["sources"][0]["title"],
            "Example",
        )
        self.assertEqual(
            metadata["search_suggestions_html"],
            ["<div>Search suggestions</div>"],
        )

    def test_helper_nodes_are_registered_and_model_report_does_not_expose_key(self):
        self.assertTrue(hasattr(nodes_module, "BurveGeminiReferencePack"))
        self.assertTrue(hasattr(nodes_module, "BurveGeminiInputFiles"))
        self.assertTrue(hasattr(nodes_module, "BurveListGoogleImageModels"))

        fake_models = pytypes.SimpleNamespace(
            list=lambda: [
                pytypes.SimpleNamespace(
                    name="models/gemini-3.1-flash-image",
                    base_model_id="gemini-3.1-flash-image",
                ),
                pytypes.SimpleNamespace(name="models/gemini-nano-banana-2.1"),
            ]
        )
        fake_client = pytypes.SimpleNamespace(models=fake_models)
        with mock.patch.dict(
            os.environ,
            {"GEMINI_API_KEY": "super-secret-key"},
            clear=False,
        ):
            with mock.patch.object(
                nodes_module.genai,
                "Client",
                return_value=fake_client,
            ):
                report, = nodes_module.BurveListGoogleImageModels().list_models()
        self.assertNotIn("super-secret-key", report)
        self.assertTrue(
            json.loads(report)["plugin_catalog"][0].get("model_id")
        )
        parsed_report = json.loads(report)
        self.assertIn("gemini-nano-banana-2.1", parsed_report["discovered_image_models"])
        catalog = {entry["model_id"]: entry for entry in parsed_report["plugin_catalog"]}
        self.assertEqual(set(catalog), set(gemini_service_module.GEMINI_IMAGE_MODEL_SPECS))
        self.assertTrue(catalog["gemini-nano-banana-2.1"]["available_in_discovery"])
        self.assertEqual(catalog["gemini-2.5-flash-image"]["retirement_date"], "2027-03-15")

    def test_saved_preview_selections_normalize_without_socket_reordering(self):
        legacy_outputs = ("image", "thinking_image", "thinking_process", "system_messages", "generated_image_pipe")
        for node, model, aspect, resolution in (
            (BurveGoogleImageGen, "gemini-3.1-flash-image", "1:1", "1K"),
            (BurveVertexImageGen, "gemini-3-pro-image", "16:9", "2K"),
        ):
            with self.subTest(model=model):
                saved = {"model": model + "-preview", "aspect_ratio": aspect, "resolution": resolution}
                normalized = gemini_service_module.normalize_model_selection(saved, node.PROVIDER_ID)
                self.assertEqual(normalized.model_id, model)
                self.assertEqual(normalized.values["aspect_ratio"], aspect)
                self.assertEqual(normalized.values["resolution"], resolution)
                self.assertEqual(node.RETURN_NAMES[:len(legacy_outputs)], legacy_outputs)


class NanoBanana3NodeTests(unittest.TestCase):
    def test_vertex_svg_deadline_diagnostic_reports_route_and_active_settings(self):
        node = BurveVertexImageGen()
        request = pytypes.SimpleNamespace(model_id="gemini-nano-banana-3", operation="svg",
                                          api_mode="generate_content", provider_id="vertex", effective_location="global")
        deadline = nodes_module.GeminiRequestTimeoutError(300, 1, TimeoutError("504 DEADLINE_EXCEEDED"))
        message = node._format_generation_error(deadline, request, 300)
        self.assertIn("global", message)
        self.assertIn("svg_resolution", message)
        self.assertIn("request_timeout_seconds", message)
        self.assertNotIn("Try global", message)
        self.assertEqual(node._normalize_request_timeout_seconds(75, {"operation": "svg"}), 75)

    def test_automatic_timeout_uses_the_active_operation_and_size(self):
        node = BurveGoogleImageGen()
        for operation, size, thinking, expected in (
            ("layers", "1K", "MEDIUM", 300), ("generate", "8K", "MEDIUM", 300),
            ("generate", "4K", "HIGH", 300), ("generate", "4K", "MEDIUM", 120),
            ("masked_edit", "8K", "HIGH", 120),
        ):
            settings = {"operation": operation, "resolution": size, "thinking_level": thinking}
            with self.subTest(settings=settings):
                self.assertEqual(node._normalize_request_timeout_seconds(0, settings), expected)

    def test_svg_uses_longer_automatic_timeout_and_honors_explicit_override(self):
        response = pytypes.SimpleNamespace(id="single-turn", steps=[])
        node = BurveGoogleImageGen()
        with mock.patch.object(node, "_get_provider_auth_error", return_value=None), \
                mock.patch.object(node, "_build_client", return_value=object()), \
                mock.patch.object(node, "_request_gemini", return_value=(response, ())) as send:
            for timeout, expected in ((0, 300), (75, 75)):
                with self.subTest(timeout=timeout):
                    result = node.generate_image(
                        prompt="Editable sign", model={"model": "gemini-nano-banana-3", "operation": "svg"},
                        seed=1, request_timeout_seconds=timeout,
                    )
                    self.assertEqual(result[8]["interaction_id"], "single-turn", result[3])
                    self.assertEqual(send.call_args.kwargs["request_timeout_seconds"], expected)

    def test_single_turn_svg_does_not_issue_a_stored_interaction_pipe(self):
        response = pytypes.SimpleNamespace(id="single-turn", steps=[])
        node = BurveGoogleImageGen()
        with mock.patch.object(node, "_get_provider_auth_error", return_value=None), \
                mock.patch.object(node, "_build_client", return_value=object()), \
                mock.patch.object(node, "_request_gemini", return_value=(response, ())):
            result = node.generate_image(
                prompt="Editable sign", model={"model": "gemini-nano-banana-3", "operation": "svg"},
                seed=1, api_mode="interactions", conversation_mode="stateful",
            )
        self.assertEqual(result[8]["interaction_id"], "single-turn", result[3])
        self.assertFalse(result[8]["stored"])

    def test_upscale_accepts_empty_prompt_and_discards_inactive_connections(self):
        source = torch.zeros((1, 16, 16, 3))
        for node_cls in (BurveGoogleImageGen, BurveVertexImageGen):
            with self.subTest(node=node_cls.__name__), mock.patch.object(
                nodes_module, "prepare_gemini_request", side_effect=ValueError("captured")
            ) as prepare:
                node_cls().generate_image(
                    prompt="", model={"model": "gemini-nano-banana-3", "operation": "upscale"},
                    seed=0, source_image=source, mask=object(), character_pipe={"inactive": True},
                )
                prepare.assert_called_once()
                self.assertIs(prepare.call_args.kwargs["source_image"], source)
                self.assertIsNone(prepare.call_args.kwargs["mask"])
                self.assertEqual(prepare.call_args.kwargs["prompt"], "")


class NanoBanana21Tests(unittest.TestCase):
    MODEL = "gemini-nano-banana-2.1"

    def _request(self, **overrides):
        kwargs = {
            "provider_id": "aistudio", "prompt": "Generate an image.",
            "model": self.MODEL, "seed": 123,
        }
        kwargs.update(overrides)
        return gemini_service_module.prepare_gemini_request(**kwargs)

    def test_defaults_route_to_interactions_and_vertex_generate_content(self):
        request = self._request()
        self.assertEqual(request.api_mode, "interactions")
        self.assertEqual(request.model_id, self.MODEL)
        self.assertFalse(request.interaction_kwargs["store"])
        output = request.interaction_kwargs["response_format"][1]
        self.assertEqual(output, {"type": "image", "aspect_ratio": "1:1", "image_size": "1K"})
        generation = request.interaction_kwargs["generation_config"]
        self.assertEqual(generation["thinking_level"], "medium")
        self.assertEqual(generation["thinking_summaries"], "none")
        self.assertNotIn("tools", request.interaction_kwargs)

        vertex = self._request(provider_id="vertex", configured_location="europe-west4")
        self.assertEqual(vertex.api_mode, "generate_content")
        self.assertEqual(vertex.effective_location, "global")
        self.assertEqual(vertex.config.image_config.aspect_ratio, "1:1")
        self.assertEqual(vertex.config.image_config.image_size, "1K")
        self.assertEqual(vertex.config.thinking_config.thinking_level, "MEDIUM")
        self.assertFalse(vertex.config.thinking_config.include_thoughts)
        self.assertNotIn("output_mime_type", vars(vertex.config.image_config))

    def test_provider_api_modes_and_configured_vertex_location(self):
        self.assertEqual(
            set(gemini_service_module.get_supported_api_modes(self.MODEL, "aistudio")),
            {"generate_content", "interactions"},
        )
        self.assertEqual(
            tuple(gemini_service_module.get_supported_api_modes(self.MODEL, "vertex")),
            ("generate_content",),
        )
        self.assertEqual(self._request(api_mode="generate_content").api_mode, "generate_content")
        with self.assertRaisesRegex(ValueError, "unconfirmed"):
            self._request(provider_id="vertex", api_mode="interactions")
        with self.assertRaisesRegex(ValueError, "Stateful|stateful"):
            self._request(provider_id="vertex", conversation_mode="stateful")
        with self.assertRaisesRegex(ValueError, "global-only"):
            self._request(provider_id="vertex", configured_location="europe-west4", vertex_location_mode="configured")
        configured = self._request(provider_id="vertex", configured_location="global", vertex_location_mode="configured")
        self.assertEqual(configured.effective_location, "global")

    def test_vertex_discovery_reports_provider_specific_api_modes(self):
        fake_client = pytypes.SimpleNamespace(models=pytypes.SimpleNamespace(
            list=lambda: [pytypes.SimpleNamespace(name=f"publishers/google/models/{self.MODEL}")],
        ))
        with mock.patch.dict(os.environ, {"GOOGLE_CLOUD_PROJECT": "test-project", "GOOGLE_CLOUD_LOCATION": "us-central1"}):
            with mock.patch.object(nodes_module.genai, "Client", return_value=fake_client) as client:
                report, = nodes_module.BurveListGoogleImageModels().list_models(provider="vertex")
        self.assertEqual(client.call_args.kwargs["location"], "global")
        report = json.loads(report)
        self.assertEqual(report["discovered_image_models"], [self.MODEL])
        entry = next(item for item in report["plugin_catalog"] if item["model_id"] == self.MODEL)
        self.assertTrue(entry["available_in_discovery"])
        self.assertEqual(entry["api_modes"], ["generate_content"])

    def test_sampling_is_omitted_on_vertex_without_changing_other_contracts(self):
        for seed, temperature, top_p in ((0, 0.0, 0.0), (2**64 - 1, 2.0, 1.0)):
            with self.subTest(seed=seed):
                vertex = self._request(provider_id="vertex", seed=seed, temperature=temperature, top_p=top_p)
                for field in ("seed", "temperature", "top_p"):
                    self.assertNotIn(field, vars(vertex.config))
                    self.assertIn(field, " ".join(vertex.preflight_messages))
                for model in (self.MODEL, "gemini-3.1-flash-image"):
                    for api_mode in ("generate_content", "interactions"):
                        request = self._request(model=model, api_mode=api_mode, seed=seed, temperature=temperature, top_p=top_p)
                        generation = vars(request.config) if request.config is not None else request.interaction_kwargs["generation_config"]
                        self.assertEqual(generation["seed"], seed % 2147483647)
                        self.assertEqual(generation["temperature"], temperature)
                        self.assertEqual(generation["top_p"], top_p)
                old_vertex = self._request(provider_id="vertex", model="gemini-3.1-flash-image", seed=seed)
                self.assertEqual(old_vertex.config.seed, seed % 2147483647)

    def test_sampling_bounds_are_still_validated(self):
        for name, value in (("temperature", -0.01), ("temperature", 2.01), ("top_p", -0.01), ("top_p", 1.01)):
            with self.subTest(field=name, value=value):
                with self.assertRaisesRegex(ValueError, name):
                    self._request(**{name: value})

    def test_medium_and_other_thinking_levels_reach_both_apis(self):
        for level in ("MINIMAL", "MEDIUM", "HIGH"):
            for provider, api_mode in (("aistudio", "interactions"), ("aistudio", "generate_content"), ("vertex", "generate_content")):
                with self.subTest(level=level, provider=provider, api=api_mode):
                    request = self._request(provider_id=provider, api_mode=api_mode, model={
                        "model": self.MODEL, "thinking_level": level, "include_thoughts": True,
                    })
                    if request.config is None:
                        generation = request.interaction_kwargs["generation_config"]
                        self.assertEqual(generation["thinking_level"], level.lower())
                        self.assertEqual(generation["thinking_summaries"], "auto")
                    else:
                        self.assertEqual(request.config.thinking_config.thinking_level, level)
                        self.assertTrue(request.config.thinking_config.include_thoughts)
        with self.assertRaisesRegex(ValueError, "thinking_level"):
            self._request(model={"model": self.MODEL, "thinking_level": "LOW"})

    def test_resolutions_and_provider_specific_aspect_ratio_validation(self):
        for resolution in ("1K", "2K", "4K"):
            request = self._request(provider_id="vertex", model={
                "model": self.MODEL, "resolution": resolution, "aspect_ratio": "9:21",
            })
            self.assertEqual(request.config.image_config.image_size, resolution)
            self.assertEqual(request.config.image_config.aspect_ratio, "9:21")
        for provider in ("aistudio", "vertex"):
            with self.assertRaisesRegex(ValueError, "resolution"):
                self._request(provider_id=provider, model={"model": self.MODEL, "resolution": "512"})
        with self.assertRaisesRegex(ValueError, "aspect_ratio"):
            self._request(model={"model": self.MODEL, "aspect_ratio": "9:21"})
        with self.assertRaises(gemini_service_module.GeminiAspectRatioCompatibilityError):
            self._request(aspect_ratio_override="9:21")
        vertex = self._request(provider_id="vertex", aspect_ratio_override="9:21")
        self.assertEqual(vertex.config.image_config.aspect_ratio, "9:21")
        common_ratio = self._request(aspect_ratio_override="1:8")
        self.assertEqual(common_ratio.interaction_kwargs["response_format"][1]["aspect_ratio"], "1:8")

    def test_vertex_output_formats_and_precedence(self):
        for mime in ("image/png", "image/jpeg"):
            for quality in (0, 100):
                with self.subTest(mime=mime, quality=quality):
                    request = self._request(provider_id="vertex", vertex_output_mime_type=mime,
                        output_compression_quality=quality,
                        model={"model": self.MODEL, "output_mime_type": "image/jpeg"})
                    self.assertEqual(request.config.image_config.output_mime_type, mime)
                    if mime == "image/jpeg":
                        self.assertEqual(request.config.image_config.output_compression_quality, quality)
                    else:
                        self.assertNotIn("output_compression_quality", vars(request.config.image_config))
        fallback = self._request(provider_id="vertex", model={"model": self.MODEL, "output_mime_type": "image/jpeg"})
        self.assertEqual(fallback.config.image_config.output_mime_type, "image/jpeg")
        for mime in ("image/webp", "image/heic", "image/heif"):
            with self.subTest(rejected=mime):
                with self.assertRaisesRegex(ValueError, "output type"):
                    self._request(provider_id="vertex", vertex_output_mime_type=mime)
        for quality in (-1, 101):
            with self.assertRaisesRegex(ValueError, "compression_quality"):
                self._request(provider_id="vertex", output_compression_quality=quality)

    def test_aistudio_jpeg_is_only_sent_for_interactions(self):
        model = {"model": self.MODEL, "output_mime_type": "image/jpeg"}
        interaction = self._request(model=model, response_mode="image_only")
        self.assertEqual(interaction.interaction_kwargs["response_format"]["mime_type"], "image/jpeg")
        generated = self._request(model=model, api_mode="generate_content", response_mode="image_only")
        self.assertEqual(generated.config.response_modalities, ["IMAGE"])
        self.assertNotIn("output_mime_type", vars(generated.config.image_config))
        self.assertIn("output_mime_type", " ".join(generated.preflight_messages))
        with self.assertRaisesRegex(ValueError, "output_mime_type"):
            self._request(model={"model": self.MODEL, "output_mime_type": "image/webp"})

    def test_search_tools_reach_each_supported_api(self):
        expected_types = {"web": ["web_search"], "image": ["image_search"], "web+image": ["web_search", "image_search"]}
        for mode, expected in expected_types.items():
            for provider, api_mode in (("aistudio", "interactions"), ("aistudio", "generate_content"), ("vertex", "generate_content")):
                with self.subTest(mode=mode, provider=provider, api=api_mode):
                    request = self._request(provider_id=provider, api_mode=api_mode,
                        model={"model": self.MODEL, "search_mode": mode},
                        grounding_renderer=gemini_service_module.GROUNDING_RENDERER_VERSION)
                    if request.config is None:
                        self.assertEqual(request.interaction_kwargs["tools"][0]["search_types"], expected)
                    else:
                        actual = vars(request.config.tools[0].google_search.search_types)
                        self.assertEqual(set(actual), set(expected))
        for mode in ("image", "web+image"):
            with self.assertRaisesRegex(ValueError, "attribution renderer"):
                self._request(model={"model": self.MODEL, "search_mode": mode})

    def test_documents_and_video_reach_both_apis(self):
        documents = {
            "kind": gemini_service_module.GEMINI_INPUT_FILES_PIPE_KIND,
            "version": gemini_service_module.GEMINI_INPUT_FILES_PIPE_VERSION,
            "items": [{"data": b"context", "mime_type": "text/plain", "name": "context.txt"}],
        }
        for provider, api_mode in (("aistudio", "interactions"), ("aistudio", "generate_content"), ("vertex", "generate_content")):
            with self.subTest(provider=provider, api=api_mode):
                request = self._request(provider_id=provider, api_mode=api_mode, input_files=documents, video=b"video-bytes")
                if request.config is None:
                    blocks = request.interaction_kwargs["input"]
                    self.assertTrue(any(item.get("type") == "document" and item["mime_type"] == "text/plain" for item in blocks))
                    self.assertTrue(any(item.get("type") == "video" and item["mime_type"] == "video/mp4" for item in blocks))
                else:
                    mimes = [getattr(part, "mime_type", None) for part in request.contents]
                    self.assertIn("text/plain", mimes)
                    self.assertIn("video/mp4", mimes)

    def test_reference_role_limits_accept_boundaries_and_reject_excess(self):
        with mock.patch.object(gemini_service_module, "_tensor_to_png_bytes", return_value=(b"image", "image/png")):
            for role, limit in (("generic", 14), ("object", 10), ("character", 4), ("style", 0)):
                with self.subTest(role=role):
                    if limit:
                        request = self._request(reference_pack=GeminiImageModernizationTests._reference_pack(limit, role))
                        image_count = sum(item.get("type") == "image" for item in request.interaction_kwargs["input"])
                        self.assertEqual(image_count, limit)
                    with self.assertRaises(ValueError):
                        self._request(reference_pack=GeminiImageModernizationTests._reference_pack(limit + 1, role))

    def test_stateful_edits_keep_model_and_provider_identity(self):
        previous = gemini_service_module.build_interaction_pipe(
            provider_id="aistudio", model_id=self.MODEL, api_mode="interactions",
            interaction_id="nano-edit-1", stored=True,
        )
        request = self._request(conversation_mode="stateful", previous_interaction=previous)
        self.assertTrue(request.interaction_kwargs["store"])
        self.assertEqual(request.interaction_kwargs["previous_interaction_id"], "nano-edit-1")
        with self.assertRaisesRegex(ValueError, "model_id mismatch"):
            self._request(conversation_mode="stateful", previous_interaction=dict(previous, model_id="gemini-3.1-flash-image"))
        with self.assertRaisesRegex(ValueError, "provider_id mismatch"):
            self._request(conversation_mode="stateful", previous_interaction=dict(previous, provider_id="vertex"))
        with self.assertRaisesRegex(ValueError, "store=false"):
            self._request(conversation_mode="stateful", previous_interaction=dict(previous, stored=False))
        with self.assertRaisesRegex(ValueError, "stateless"):
            self._request(previous_interaction=previous)


class NodeRegistrationTests(unittest.TestCase):
    def test_package_exports_v3_entrypoint(self):
        self.assertTrue(callable(package_module.comfy_entrypoint))

    def test_package_exports_frontend_web_directory(self):
        self.assertTrue(hasattr(package_module, "WEB_DIRECTORY"))
        self.assertEqual(package_module.WEB_DIRECTORY, "./web/js")
        self.assertEqual(package_module.__all__, ["WEB_DIRECTORY", "comfy_entrypoint"])

    def test_frontend_seed_fix_script_is_removed(self):
        self.assertFalse(os.path.exists(os.path.join(REPO_DIR, "js", "gemini_seed_control_fix.js")))

    def test_crop_mask_frontend_extension_exists(self):
        self.assertTrue(os.path.exists(os.path.join(REPO_DIR, "web", "js", "burve_crop_mask_load.js")))

    def test_crop_mask_frontend_mask_inspection_is_visual_only(self):
        frontend_path = os.path.join(REPO_DIR, "web", "js", "burve_crop_mask_load.js")
        with open(frontend_path, "r", encoding="utf-8") as handle:
            source = handle.read()

        self.assertIn('data-role="mask-inspection"', source)
        handler_start = source.index("  toggleMaskInspection() {")
        handler_end = source.index("\n  setImagePickerMode", handler_start)
        handler = source[handler_start:handler_end]
        self.assertIn("this.maskInspectionEnabled", handler)
        self.assertNotIn("this.state", handler)
        self.assertNotIn("scheduleSave", handler)
        self.assertIn("maskAlphaToGrayscale(alpha)", source)
        self.assertIn("Show mask strength as grayscale", source)

    def test_crop_mask_frontend_exposes_fill_mask_action(self):
        frontend_path = os.path.join(REPO_DIR, "web", "js", "burve_crop_mask_load.js")
        with open(frontend_path, "r", encoding="utf-8") as handle:
            source = handle.read()

        self.assertIn('data-action="fill-mask"', source)
        self.assertIn('mode: "fill"', source)

    def test_crop_mask_frontend_exposes_bucket_and_undo_controls(self):
        frontend_path = os.path.join(REPO_DIR, "web", "js", "burve_crop_mask_load.js")
        with open(frontend_path, "r", encoding="utf-8") as handle:
            source = handle.read()

        self.assertIn('data-tool="bucket"', source)
        self.assertIn('data-action="undo-mask"', source)
        self.assertIn('mode: "bucket"', source)
        self.assertIn("this.state.strokes.pop()", source)
        self.assertIn("this.undoMaskButton.disabled = !this.state?.strokes?.length", source)


if __name__ == "__main__":
    unittest.main(verbosity=2)
