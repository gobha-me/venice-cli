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
