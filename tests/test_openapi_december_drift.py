"""Regressions for the December 2026 reviewed OpenAPI contract."""
import argparse
import contextlib
import io
import json
import unittest
from unittest.mock import patch

from tests.test_openapi_contract import LOCK_PATH, MANIFEST_PATH
from venice import userconfig
from venice.commands import _agent, image_edit, video


class DecemberContractTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.ops = json.loads(LOCK_PATH.read_text())["implemented_operations"]
        cls.manifest = json.loads(MANIFEST_PATH.read_text())["operations"]

    def test_image_edit_ratios_follow_pattern_not_stale_enum(self):
        parser = argparse.ArgumentParser()
        image_edit.register(parser.add_subparsers(dest="command"))
        for ratio in ("auto", "16:9", "2:1", "1.5:2.25", "123456789012345:1234567890123456"):
            with self.subTest(ratio=ratio):
                args = parser.parse_args(["image-edit", "--image-url", "https://example.test/image.png",
                                          "-p", "edit", "--aspect-ratio", ratio])
                self.assertEqual(image_edit._validate(args), None)
                for layers in ([], ["layer"]):
                    _, body = image_edit._build_body(args, args.image_url, layers)
                    self.assertEqual(body["aspect_ratio"], ratio)
                configured = parser.parse_args(["image-edit"])
                userconfig.apply_defaults(configured, "image_edit", {
                    "defaults": {"image_edit": {"aspect_ratio": ratio}}
                })
                self.assertEqual(configured.aspect_ratio, ratio)
        for ratio in ("AUTO", "1:", "1e2:2", "1:2\n", "1" * 31 + ":2"):
            with self.subTest(ratio=ratio), contextlib.redirect_stderr(io.StringIO()):
                with self.assertRaises(SystemExit):
                    parser.parse_args(["image-edit", "--aspect-ratio", ratio])
                args = parser.parse_args(["image-edit", "--image-url", "https://example.test/image.png",
                                          "-p", "edit"])
                userconfig.apply_defaults(args, "image_edit", {
                    "defaults": {"image_edit": {"aspect_ratio": ratio}}
                })
                self.assertIsNone(args.aspect_ratio)
                args.aspect_ratio = ratio  # direct tool callers bypass argparse
                self.assertEqual(image_edit._validate(args), 2)
        for op in ("POST /image/edit", "POST /image/multi-edit"):
            for body in self.ops[op]["request_bodies"].values():
                ratio = body["properties"]["aspect_ratio"]
                self.assertNotIn("enum", ratio)
                self.assertEqual(ratio["maxLength"], 32)
                self.assertEqual(_agent._IMAGE_EDIT_SCHEMA["properties"]["aspect_ratio"]["pattern"], ratio["pattern"])
                self.assertEqual(_agent._IMAGE_EDIT_SCHEMA["properties"]["aspect_ratio"]["maxLength"], ratio["maxLength"])

    def test_video_reference_image_cap_matches_lock_and_request_builder(self):
        limit = self.ops["POST /video/queue"]["request_bodies"]["application/json"]["properties"]["reference_image_urls"]["maxItems"]
        self.assertEqual(limit, 50)
        self.assertEqual(video.REF_IMAGE_MAX, limit)
        self.assertEqual(_agent._VIDEO_SCHEMA["properties"]["reference_image_urls"]["maxItems"], limit)
        urls = [f"https://example.test/{i}.png" for i in range(limit)]
        result, rc = video._resolve_media_list(urls, kind="image", cap=video.REF_IMAGE_MAX, flag="--reference-image")
        self.assertIsNone(rc)
        self.assertEqual(result, urls)
        with contextlib.redirect_stderr(io.StringIO()):
            self.assertEqual(video._resolve_media_list(urls + [urls[0]], kind="image", cap=video.REF_IMAGE_MAX, flag="--reference-image"), (None, 2))

    def test_changed_contract_limits_and_deprecated_job_model(self):
        generate = self.ops["POST /image/generate"]["request_bodies"]["application/json"]["properties"]
        self.assertEqual(generate["height"]["maximum"], 4096)
        self.assertEqual(generate["width"]["maximum"], 4096)
        for op in ("POST /video/retrieve", "POST /video/complete"):
            body = self.ops[op]["request_bodies"]["application/json"]
            self.assertNotIn("model", body["required"])
            self.assertTrue(body["properties"]["model"]["deprecated"])
            self.assertEqual(video.job_body("model", "queue"), {"model": "model", "queue_id": "queue"})

    def test_optional_new_media_controls_are_deliberately_unexposed(self):
        for op, fields in (
            ("POST /audio/queue", {"reference_audio_urls"}),
            ("POST /video/queue", {"draft", "draft_task_id", "hdr", "image_references", "video_references"}),
            ("POST /video/quote", {"draft", "draft_task_id", "hdr", "image_url"}),
        ):
            with self.subTest(op=op):
                schema = self.ops[op]["request_bodies"]["application/json"]
                declared = self.manifest[op]["request_bodies"]["application/json"]
                self.assertTrue(fields <= set(schema["properties"]))
                self.assertFalse(fields & set(schema.get("required", [])))
                self.assertTrue(fields <= set(declared["intentional_omissions"]))
                self.assertFalse(fields & set(declared["implemented"]))

    def test_video_60_second_duration_and_optional_quote_input_duration(self):
        for route in ("queue", "quote"):
            with self.subTest(route=route):
                body = self.ops[f"POST /video/{route}"]["request_bodies"]["application/json"]
                self.assertIn("60s", body["properties"]["duration"]["enum"])

        quote = self.ops["POST /video/quote"]["request_bodies"]["application/json"]
        self.assertEqual(quote["properties"]["input_duration"], {
            "maximum": 30, "minimum": 0, "type": "number",
        })
        self.assertNotIn("input_duration", quote["required"])
        declared = self.manifest["POST /video/quote"]["request_bodies"]["application/json"]
        self.assertIn("input_duration", declared["intentional_omissions"])

    def test_image_edit_model_removal_respects_each_request_route(self):
        retired_model = "gpt-image-1-5-edit"
        available_model = "nano-banana-3-edit"
        for op in ("POST /image/edit", "POST /image/multi-edit"):
            for media_type, body in self.ops[op]["request_bodies"].items():
                with self.subTest(operation=op, media_type=media_type):
                    model_ids = body["properties"]["modelId"]["enum"]
                    self.assertNotIn(retired_model, model_ids)
                    self.assertIn(available_model, model_ids)

        parser = argparse.ArgumentParser()
        image_edit.register(parser.add_subparsers(dest="command"))
        args = parser.parse_args(["image-edit", "--prompt", "edit", "--model", "catalog-model"])
        endpoint, body = image_edit._build_body(args, "source", [])
        self.assertEqual(endpoint, "/image/edit")
        self.assertEqual(body["model"], "catalog-model")
        self.assertNotIn("modelId", body)

        catalog = [{
            "id": available_model,
            "model_spec": {"constraints": {"combineImages": True, "maxInputImages": 2}},
        }]
        with patch.object(image_edit._models, "catalog", return_value=catalog):
            with self.assertRaisesRegex(ValueError, "unknown inpaint model"):
                image_edit.resolve_multi_edit_model(object(), retired_model, 2)
            args.model = image_edit.resolve_multi_edit_model(object(), available_model, 2)
        endpoint, body = image_edit._build_body(args, "source", ["layer"])
        self.assertEqual(endpoint, "/image/multi-edit")
        self.assertEqual(body["modelId"], available_model)

    def test_video_named_reference_constraints_leave_flat_media_available(self):
        schema = self.ops["POST /video/queue"]["request_bodies"]["application/json"]
        args = argparse.Namespace(
            reference_image=["https://example.test/image.png"],
            reference_video=["https://example.test/video.mp4"],
        )
        _, media, rc = video._collect_media(args)
        self.assertIsNone(rc)
        body = video.queue_body("video-model", "prompt", {}, media)
        for kind in ("image", "video"):
            with self.subTest(kind=kind):
                named = f"{kind}_references"
                item = schema["properties"][named]["items"]
                self.assertNotIn("ref_name", item["required"])
                self.assertEqual(item["properties"]["ref_name"], {
                    "anyOf": [
                        {"enum": [""], "type": "string"},
                        {"maxLength": 64, "pattern": "^[A-Za-z0-9_-]{1,64}$", "type": "string"},
                    ],
                })
                self.assertNotIn(named, body)
                flat = f"reference_{kind}_urls"
                self.assertEqual(body[flat], getattr(args, f"reference_{kind}"))
