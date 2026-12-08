"""Private trace writer: synthetic secrets only."""
import concurrent.futures
import json
import os
from pathlib import Path
import stat
import tempfile
import unittest
from unittest import mock


class TestTraceWriter(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.path = self.root / "trace.jsonl"

    def test_secrets_signed_urls_and_binary_are_redacted(self):
        from venice import _trace_api
        row = {
            "method": "POST", "endpoint": "/chat/completions",
            "request": {
                "Authorization": "Bearer fixture-auth",
                "nested": {"api_key": "fixture-other-key", "clientSecret": "fixture-client",
                           "secret_value": "fixture-secret-value"},
                "messages": [{"content": "hello test-fake-key password=fixture-password "
                              "https://example.test/file?sig=fixture-signature"}],
                "image_url": {"url": "data:image/png;base64,ZmFrZQ=="},
                "download_url": "https://example.test/fixture-presigned",
                "tool": {"access_token": "fixture-token",
                         "arguments": json.dumps({"password": "fixture-json-secret", "safe": 42})},
                "notes": 'inline "api_key": "fixture-inline-secret"',
                "pem": "-----BEGIN PRIVATE KEY-----\nfixture-incomplete-pem",
            },
            "response": {"images": ["ZmFrZQ=="], "text": "ok"},
            "error_body": {"detail": "Authorization: Bearer fixture-error; env fixture-env"},
            "usage": {"prompt_tokens": 12},
        }
        with mock.patch.dict(os.environ, TEST_SERVICE_SECRET="fixture-env"):
            _trace_api.append(self.path, row, "test-fake-key")
        text = self.path.read_text()
        for secret in ("fixture-auth", "fixture-other-key", "fixture-client", "test-fake-key",
                       "fixture-password", "fixture-signature", "fixture-presigned", "fixture-secret-value",
                       "fixture-token", "fixture-json-secret", "fixture-inline-secret", "fixture-incomplete-pem",
                       "ZmFrZQ==", "fixture-error", "fixture-env"):
            self.assertNotIn(secret, text)
        doc = json.loads(text)
        self.assertEqual(doc["request"]["messages"][0]["content"].split()[0], "hello")
        self.assertEqual(json.loads(doc["request"]["tool"]["arguments"])["safe"], 42)
        self.assertEqual(doc["usage"]["prompt_tokens"], 12)
        self.assertEqual(doc["response"]["text"], "ok")
        self.assertEqual(stat.S_IMODE(self.path.stat().st_mode), 0o600)

    def test_existing_file_is_private_and_parallel_records_are_complete(self):
        from venice import _trace_api
        self.path.touch(mode=0o644)
        with concurrent.futures.ThreadPoolExecutor(max_workers=8) as workers:
            list(workers.map(lambda i: _trace_api.append(self.path, {"n": i}, "test-fake-key"),
                             range(80)))
        docs = [json.loads(line) for line in self.path.read_text().splitlines()]
        self.assertEqual(sorted(doc["n"] for doc in docs), list(range(80)))
        self.assertEqual(stat.S_IMODE(self.path.stat().st_mode), 0o600)

    def test_symlink_and_credential_destination_are_refused(self):
        from venice import _trace_api
        target = self.root / "target.jsonl"
        target.write_text("existing")
        self.path.symlink_to(target)
        with self.assertRaises(OSError):
            _trace_api.append(self.path, {"n": 1}, "test-fake-key")
        self.assertEqual(target.read_text(), "existing")
        credential = self.root / "venice" / "credentials"
        credential.parent.mkdir()
        # This is an obviously synthetic filename; no real credential is read.
        with self.assertRaises(OSError):
            _trace_api.append(credential, {"n": 1}, "test-fake-key")
        self.assertFalse(credential.exists())


class TestStdlibTrace(unittest.TestCase):
    def setUp(self):
        from tests._venice_fake_server import FakeVenice
        from tests.test_fake_server import _PROXY_VARS
        patch = mock.patch.dict(os.environ, dict(_PROXY_VARS, VENICE_TRACE_API=""))
        patch.start()
        self.addCleanup(patch.stop)
        self.api = FakeVenice().start()
        self.addCleanup(self.api.stop)
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.path = self.root / "trace.jsonl"
        self.api.response_headers = {"X-Request-Id": "fixture-req",
                                     "Authorization": "Bearer fixture-header"}

    def rows(self):
        return [json.loads(line) for line in self.path.read_text().splitlines()]

    def test_stdlib_success_asset_and_error_records(self):
        from venice.client import VeniceClient, VeniceAPIError
        with mock.patch.dict(os.environ, VENICE_TRACE_API=str(self.path)):
            client = VeniceClient("test-fake-key", base_url=self.api.base_url)
            client.post_json("/image/generate", {"prompt": "hello", "api_key": "fixture-extra"})
            with self.assertRaises(VeniceAPIError):
                client.get_json("/not-found")
        success, error = self.rows()
        self.assertEqual((success["endpoint"], success["method"], success["status"]),
                         ("/image/generate", "POST", 200))
        self.assertEqual(success["request"]["body"]["prompt"], "hello")
        self.assertEqual(success["headers"]["x-request-id"], "fixture-req")
        self.assertIsNone(success["usage"])
        self.assertGreaterEqual(success["latency_ms"], 0)
        self.assertIn("timestamp", success)
        self.assertEqual(error["status"], 404)
        self.assertEqual(error["error_body"]["error"]["code"], "NOT_FOUND")
        raw = self.path.read_text()
        for secret in ("test-fake-key", "fixture-extra", "fixture-header"):
            self.assertNotIn(secret, raw)
        self.assertNotIn("authorization", success["headers"])

    def test_stream_fragments_cannot_leak_split_secret(self):
        from venice.client import VeniceClient
        self.api.responses_events = [
            {"type": "response.output_text.delta", "delta": "answer test-"},
            {"type": "response.output_text.delta", "delta": "fake-key password=fixture-"},
            {"type": "response.output_text.delta", "delta": "split-secret"},
            {"type": "response.completed", "response": self.api.responses_payload},
        ]
        with mock.patch.dict(os.environ, VENICE_TRACE_API=str(self.path)):
            VeniceClient("test-fake-key", base_url=self.api.base_url).request(
                "POST", "/responses", json_body={"stream": True, "input": "hello"})
        raw = self.path.read_text()
        for fragment in ("test-", "fake-key", "split-secret"):
            self.assertNotIn(fragment, raw)
        row = self.rows()[0]
        self.assertIn("answer", row["stream_text"])
        self.assertNotIn("fixture-", row["stream_text"])
        self.assertEqual(row["usage"]["input_tokens"], 100)
        self.assertEqual(row["finish_reason"], "completed")

    def test_cli_flag_and_env_are_opt_in(self):
        import subprocess
        import sys
        env = dict(os.environ, HOME=str(self.root), VENICE_API_KEY="test-fake-key",
                   VENICE_BASE_URL=self.api.base_url)
        command = [sys.executable, "-m", "venice", "balance", "--json"]
        result = subprocess.run(command, env=env, capture_output=True, text=True, timeout=20)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertFalse(self.path.exists())
        result = subprocess.run(command + ["--trace-api", str(self.path)],
                                env=env, capture_output=True, text=True, timeout=20)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(self.rows()[0]["endpoint"], "/api_keys/rate_limits")
        env["VENICE_TRACE_API"] = str(self.path)
        result = subprocess.run(command, env=env, capture_output=True, text=True, timeout=20)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(len(self.rows()), 2)

    def test_ephemeral_disables_even_env_and_explicit_trace(self):
        import importlib.util
        import subprocess
        import sys
        if importlib.util.find_spec("openai") is None:
            self.skipTest("SDK not installed")
        self.api.reply("hello")
        env = dict(os.environ, HOME=str(self.root), VENICE_API_KEY="test-fake-key",
                   VENICE_BASE_URL=self.api.base_url, VENICE_TRACE_API=str(self.path))
        result = subprocess.run(
            [sys.executable, "-m", "venice", "chat", "hello", "--ephemeral",
             "--trace-api", str(self.path), "--no-stream"],
            env=env, capture_output=True, text=True, timeout=20)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("/models", self.api.paths)
        self.assertFalse(self.path.exists())


class TestSDKTrace(unittest.TestCase):
    rows = TestStdlibTrace.rows
    def setUp(self):
        TestStdlibTrace.setUp(self)
        import importlib.util
        if importlib.util.find_spec("openai") is None:
            self.skipTest("SDK not installed")
        import openai
        from venice.client import VeniceClient
        from venice.commands import _openai
        with mock.patch.dict(os.environ, VENICE_TRACE_API=str(self.path)):
            self.client = VeniceClient("test-fake-key", base_url=self.api.base_url)
            self.oai = _openai.build_openai(openai, self.client)
        self.addCleanup(self.oai.close)

    def test_sdk_nonstream_and_stream_usage_and_finish(self):
        self.api.reply("hello")
        self.api.reply_chunks("st", "ream")
        messages = [{"role": "user", "content": "password=fixture-sdk-secret test-fake-key"}]
        self.oai.chat.completions.create(model="llama-3.3-70b", messages=messages)
        stream = self.oai.chat.completions.create(
            model="llama-3.3-70b", messages=messages, stream=True,
            stream_options={"include_usage": True})
        try:
            chunks = list(stream)
        finally:
            stream.close()
        self.assertTrue(chunks)
        rows = self.rows()
        self.assertEqual(len(rows), 2)
        for row in rows:
            self.assertEqual(row["endpoint"], "/chat/completions")
            self.assertEqual(row["status"], 200)
            self.assertEqual(row["usage"]["prompt_tokens"], 11)
            self.assertEqual(row["finish_reason"], "stop")
            self.assertEqual(row["headers"]["x-request-id"], "fixture-req")
        self.assertEqual(rows[1]["stream_text"], "stream")
        text = self.path.read_text()
        self.assertNotIn("fixture-sdk-secret", text)
        self.assertNotIn("test-fake-key", text)
        self.assertNotIn("fixture-header", text)

    def test_sdk_stream_split_credentials_are_not_written(self):
        self.api.reply_chunks("answer test-", "fake-key https://example.test/file?",
                              "sig=fixture-signed-url")
        stream = self.oai.chat.completions.create(
            model="llama-3.3-70b", messages=[{"role": "user", "content": "hi"}],
            stream=True, stream_options={"include_usage": True})
        try:
            list(stream)
        finally:
            stream.close()
        raw = self.path.read_text()
        for fragment in ("test-", "fake-key", "fixture-signed-url"):
            self.assertNotIn(fragment, raw)
        self.assertIn("answer", self.rows()[0]["stream_text"])

    def test_sdk_embedding_and_http_error(self):
        import openai
        self.oai.embeddings.create(model="fixture-embedding", input="test")
        with self.assertRaises(openai.NotFoundError):
            self.oai.get("/missing", cast_to=object)
        rows = self.rows()
        self.assertEqual([r["endpoint"] for r in rows], ["/embeddings", "/missing"])
        self.assertEqual(rows[0]["usage"]["prompt_tokens"], 4)
        self.assertEqual(rows[1]["status"], 404)
        self.assertEqual(rows[1]["error_body"]["error"]["code"], "NOT_FOUND")

    def test_connection_failure_is_one_status_zero_record(self):
        import openai
        import socket
        from venice.client import VeniceClient
        from venice.commands import _openai

        with socket.socket() as sock:
            sock.bind(("127.0.0.1", 0))  # bound but not listening: deterministic refusal
            with mock.patch.dict(os.environ, VENICE_TRACE_API=str(self.path)):
                client = VeniceClient("test-fake-key",
                                      base_url=f"http://127.0.0.1:{sock.getsockname()[1]}/api/v1")
                oai = _openai.build_openai(openai, client)
            try:
                with self.assertRaises(openai.APIConnectionError):
                    oai.with_options(max_retries=0, timeout=1).embeddings.create(
                        model="fixture-embedding", input="test")
            finally:
                oai.close()
        rows = self.rows()
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]["status"], 0)
        self.assertEqual(rows[0]["endpoint"], "/embeddings")
        self.assertIsNone(rows[0]["usage"])

    def test_parallel_sdk_calls_keep_records_separate(self):
        with concurrent.futures.ThreadPoolExecutor(max_workers=4) as executor:
            list(executor.map(lambda i: self.oai.embeddings.create(
                model="fixture-embedding", input=str(i)), range(16)))
        rows = self.rows()
        self.assertEqual(len(rows), 16)
        self.assertEqual(sorted(int(r["request"]["body"]["input"]) for r in rows),
                         list(range(16)))
