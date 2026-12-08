"""Responses API wire and metering regressions."""
import base64
import json
import os
from pathlib import Path
import subprocess
import select
import threading
import sys
import tempfile
import unittest

from tests._venice_fake_server import FakeVenice, PNG_BYTES
from tests.test_fake_server import _NoProxyCase
from venice.commands import _agent

MODEL = "llama-3.3-70b"
PRICING = {"input": {"usd": 2}, "output": {"usd": 4}, "cache_input": {"usd": 1}}


class TestResponses(_NoProxyCase):
    def setUp(self):
        super().setUp()
        self.api = FakeVenice().start()
        self.addCleanup(self.api.stop)
        self.api.response_headers = {"X-Venice-Responses-Lane": "native"}
        self.api.set_models("text", [{"id": MODEL, "type": "text", "model_spec": {
            "traits": ["default"], "capabilities": {"supportsVision": True},
            "pricing": PRICING,
        }}])
        home = tempfile.TemporaryDirectory()
        self.addCleanup(home.cleanup)
        self.home = Path(home.name)

    def run_cli(self, *args):
        env = dict(os.environ, HOME=str(self.home), VENICE_API_KEY="test-fake-key",
                   VENICE_BASE_URL=self.api.base_url, VENICE_USAGE_RAW="1")
        return subprocess.run([sys.executable, "-m", "venice", "responses", "hello", *args],
                              env=env, capture_output=True, text=True, timeout=20,
                              check=False)

    def test_full_json_and_typed_text_output(self):
        result = self.run_cli("--json", "--model", MODEL, "--reasoning-effort", "high",
                              "--max-output-tokens", "25")
        self.assertEqual(result.returncode, 0, result.stderr)
        doc = json.loads(result.stdout)
        self.assertEqual(doc["output"], self.api.responses_payload["output"])
        self.assertEqual(doc["usage"], self.api.responses_payload["usage"])
        self.assertEqual(doc["venice_meta"]["x-venice-responses-lane"], "native")
        self.assertEqual(self.api.bodies("/responses"), [{
            "model": MODEL, "input": "hello", "reasoning": {"effort": "high"},
            "max_output_tokens": 25,
        }])
        self.assertIn("tokens prompt=100 completion=20", result.stderr)
        self.assertEqual(self.run_cli().stdout.strip(), "answer")

    def test_failed_status_even_with_http_200(self):
        self.api.responses_payload["status"] = "failed"
        result = self.run_cli("--json")
        self.assertNotEqual(result.returncode, 0)
        self.assertEqual(json.loads(result.stdout)["status"], "failed")

    def test_repeatable_local_image_inputs(self):
        images = [self.home / filename for filename in ("first.png", "second.png")]
        for path in images:
            path.write_bytes(PNG_BYTES)
        result = self.run_cli("--image", str(images[0]), "--image", str(images[1]))
        self.assertEqual(result.returncode, 0, result.stderr)
        parts = self.api.bodies("/responses")[0]["input"][0]["content"]
        self.assertEqual(parts[0], {"type": "input_text", "text": "hello"})
        self.assertEqual(parts[1:], [{"type": "input_image", "image_url":
            "data:image/png;base64," + base64.b64encode(PNG_BYTES).decode()}] * 2)

    def test_bad_image_fails_before_paid_request(self):
        path = self.home / "not-an-image.png"
        path.write_text("not an image")
        result = self.run_cli("--image", str(path))
        self.assertEqual(result.returncode, 2)
        self.assertNotIn("/responses", self.api.paths)

    def test_streamed_text_and_full_terminal_json(self):
        result = self.run_cli("--stream")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(result.stdout.strip(), "answer")
        self.assertTrue(self.api.bodies("/responses")[0]["stream"])
        result = self.run_cli("--stream", "--json")
        self.assertEqual(result.returncode, 0, result.stderr)
        doc = json.loads(result.stdout)
        self.assertEqual(doc["output"], self.api.responses_payload["output"])
        self.assertEqual(doc["venice_meta"]["x-venice-responses-lane"], "native")

    def test_stream_failed_and_truncated_do_not_succeed(self):
        payload = dict(self.api.responses_payload, status="failed")
        for events in ([{"type": "response.failed", "response": payload}],
                       [{"type": "response.output_text.delta", "delta": "partial"}]):
            with self.subTest(events=events):
                self.api.responses_events = events
                result = self.run_cli("--stream")
                self.assertNotEqual(result.returncode, 0)
                self.assertTrue(self.api.bodies("/responses")[-1]["stream"])

    def test_stream_deltas_arrive_before_terminal_event(self):
        self.api.responses_pause = threading.Event()
        env = dict(os.environ, HOME=str(self.home), VENICE_API_KEY="test-fake-key",
                   VENICE_BASE_URL=self.api.base_url)
        proc = subprocess.Popen(
            [sys.executable, "-m", "venice", "responses", "hello", "--stream"],
            env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        try:
            ready, _, _ = select.select([proc.stdout], [], [], 5)
            self.assertTrue(ready, "first delta was buffered until stream completion")
            self.assertEqual(os.read(proc.stdout.fileno(), 3), b"ans")
            self.api.responses_pause.set()
            rest, err = proc.communicate(timeout=15)
            self.assertEqual(proc.returncode, 0, err.decode())
            self.assertEqual(rest.strip(), b"wer")
        finally:
            self.api.responses_pause.set()
            if proc.poll() is None:
                proc.kill()
                proc.communicate()

    def test_usage_shape_cost_and_cache_subsets(self):
        ledger = _agent.CostLedger()
        ledger.bind_pricing(PRICING)
        raw = self.api.responses_payload["usage"]
        cost = ledger.record(raw)
        self.assertAlmostEqual(cost, (60 * 2 + 40 * 1 + 20 * 4) / 1_000_000)
        self.assertEqual(ledger.prompt_tokens, 100)
        self.assertEqual(ledger.completion_tokens, 20)
        self.assertEqual(ledger.cache_read_tokens, 40)
        self.assertEqual(ledger.reasoning_tokens, 5)
        self.assertFalse(ledger.cache_read_unreported)
        self.assertTrue(ledger.cache_write_unreported)
