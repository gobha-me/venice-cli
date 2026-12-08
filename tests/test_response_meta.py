"""Response metadata is measured on the wire, not inferred from usage."""
import contextlib
import io
import json
import os
import subprocess
import sys
import tempfile
import unittest

from tests.test_fake_server import _NoProxyCase, _HAS_OPENAI
from tests._venice_fake_server import FakeVenice
from venice.client import VeniceAPIError, VeniceClient


class TestResponseMeta(_NoProxyCase):
    def setUp(self):
        super().setUp()
        self.api = FakeVenice().start()
        self.addCleanup(self.api.stop)
        self.client = VeniceClient("test-fake-key", base_url=self.api.base_url)

    def test_allowlist_case_insensitivity_and_warning(self):
        self.api.response_headers = {
            "X-Request-ID": "req-1",
            "X-RateLimit-Remaining-Requests": "0",
            "X-Venice-Balance-USD": "1.25",
            "X-Venice-Deprecated": "true",
            "X-Venice-Deprecated-Replacement": "new-model",
            "Authorization": "Bearer dummy-secret",
            "Set-Cookie": "dummy-cookie",
        }
        err = io.StringIO()
        with contextlib.redirect_stderr(err):
            self.client.get_json("/models")
        meta = self.client.last_meta
        self.assertEqual(meta["x-request-id"], "req-1")
        self.assertEqual(meta["x-ratelimit-remaining-requests"], 0)
        self.assertEqual(meta["x-venice-balance-usd"], 1.25)
        self.assertIs(meta["x-venice-deprecated"], True)
        self.assertNotIn("authorization", meta)
        self.assertNotIn("set-cookie", meta)
        self.assertEqual(len(err.getvalue().splitlines()), 1)
        self.assertIn("new-model", err.getvalue())

    def test_missing_and_malformed_are_unknown_and_not_stale(self):
        self.api.response_headers = {"X-Request-Id": "first"}
        self.client.get_json("/models")
        self.api.response_headers = {
            "X-RateLimit-Remaining-Requests": "-1",
            "X-Venice-Balance-USD": "NaN",
            "X-Venice-Deprecated": "maybe",
        }
        self.client.get_json("/models")
        meta = self.client.last_meta
        for name in ("x-request-id", "x-ratelimit-remaining-requests",
                     "x-venice-balance-usd", "x-venice-deprecated"):
            self.assertIsNone(meta[name])
        json.dumps(meta, allow_nan=False)

    def test_http_error_metadata(self):
        self.api.response_headers = {"X-Request-Id": "error-req"}
        with self.assertRaises(VeniceAPIError):
            self.client.get_json("/not-found")
        self.assertEqual(self.client.last_meta["x-request-id"], "error-req")

    @unittest.skipUnless(_HAS_OPENAI, "openai SDK not installed")
    def test_chat_json_through_real_sdk(self):
        self.api.response_headers = {"X-Request-Id": "chat-req",
                                     "X-Inference-Request-Id": "infer-req"}
        self.api.reply("hello")
        with tempfile.TemporaryDirectory() as home:
            env = dict(os.environ, HOME=home, VENICE_API_KEY="test-fake-key",
                       VENICE_BASE_URL=self.api.base_url)
            proc = subprocess.run(
                [sys.executable, "-m", "venice", "chat", "hi", "--json",
                 "--model", "llama-3.3-70b"],
                env=env, capture_output=True, text=True, timeout=20,
            )
        self.assertEqual(proc.returncode, 0, proc.stderr)
        meta = json.loads(proc.stdout)["venice_meta"]
        self.assertEqual(meta["x-request-id"], "chat-req")
        self.assertEqual(meta["x-inference-request-id"], "infer-req")
        self.assertIsNone(meta["x-venice-balance-usd"])

    @unittest.skipUnless(_HAS_OPENAI, "openai SDK not installed")
    def test_ledger_trace_and_raw_keep_usage_and_metadata(self):
        import openai
        from unittest import mock
        from venice.commands import _agent, _openai

        self.api.response_headers = {"X-Request-Id": "call-1"}
        self.api.reply("hello")
        oai = _openai.build_openai(openai, self.client)
        self.addCleanup(oai.close)
        response = oai.chat.completions.create(
            model="llama-3.3-70b", messages=[{"role": "user", "content": "hi"}])
        ledger = _agent.CostLedger()
        err = io.StringIO()
        with mock.patch.dict(os.environ, VENICE_USAGE_RAW="1"):
            with contextlib.redirect_stderr(err):
                ledger.record(response.usage)
        row = ledger.api_calls()[0]
        self.assertEqual(row["venice_meta"]["x-request-id"], "call-1")
        raw = json.loads(err.getvalue().split("usage-raw: ", 1)[1])
        self.assertEqual(raw["usage"]["prompt_tokens"], 11)
        self.assertEqual(raw["venice_meta"], row["venice_meta"])

    def test_balance_json_includes_metadata(self):
        self.api.response_headers = {"X-Request-Id": "balance-1"}
        with tempfile.TemporaryDirectory() as home:
            env = dict(os.environ, HOME=home, VENICE_API_KEY="test-fake-key",
                       VENICE_BASE_URL=self.api.base_url)
            proc = subprocess.run([sys.executable, "-m", "venice", "--show-headers",
                                   "balance", "--json"],
                                  env=env, capture_output=True, text=True, timeout=20)
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertEqual(json.loads(proc.stdout)["venice_meta"]["x-request-id"],
                         "balance-1")
        self.assertIn('venice-meta: {', proc.stderr)
