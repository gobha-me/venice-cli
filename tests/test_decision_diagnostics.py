"""Black-box regression tests for the Decision diagnostic boundary."""
import copy
import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from tests._venice_fake_server import FakeVenice
from tests.test_decision import REQUEST

_SOURCE = Path(__file__).resolve().parents[1] / "src"
_TOKEN = "test-fake-key"
_IMAGE_DATA = "SW1hZ2VTZW50aW5lbA=="
_IMAGE = f"data:image/png;base64,{_IMAGE_DATA}"
_ASSET = "QXNzZXRTZW50aW5lbA=="
_ESCAPED_IMAGE = r"data:image/png;base64,\u0053" + _IMAGE_DATA[1:]
_ESCAPED_ASSET = r"\u0051" + _ASSET[1:]
_REMOTE_HEADER = "REMOTE-HEADER"
_REMOTE_BODY = "REMOTE-BODY"
_REMOTE_MIME = "REMOTE-MIME"
_MEDIA_MARKER = "[REDACTED_MEDIA]"


class TestDecisionDiagnostics(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.home = Path(tmp.name)
        self.api = FakeVenice().start()
        self.addCleanup(self.api.stop)
        self.body = copy.deepcopy(REQUEST)
        self.trace = self.home / "trace.jsonl"

    def add_image(self):
        self.body["images"] = [_IMAGE]

    def add_asset(self):
        self.body["assets"] = {"reference": {"format": "png", "data_base64": _ASSET}}

    def set_untrusted_headers(self, encoded_media):
        self.api.response_headers = {
            "X-Request-Id": f"{_REMOTE_HEADER} {encoded_media}",
            "X-Venice-Deprecated": "true",
            "X-Venice-Deprecated-Replacement": f"{_REMOTE_HEADER} replacement",
            "X-RateLimit-Remaining-Requests": "123",
        }
        self.api.decision_content_type = f"application/json; hint={_REMOTE_MIME} {encoded_media}"

    def run_cli(self, *args, body=None):
        # Construct the child's environment so proxy and Venice config overrides
        # from the outer environment cannot affect the loopback-only test.
        env = {
            "HOME": str(self.home),
            "XDG_CONFIG_HOME": str(self.home / "config"),
            "XDG_DATA_HOME": str(self.home / "data"),
            "XDG_CACHE_HOME": str(self.home / "cache"),
            "XDG_STATE_HOME": str(self.home / "state"),
            "NO_PROXY": "127.0.0.1",
            "PYTHONPATH": str(_SOURCE),
            "VENICE_API_KEY": _TOKEN,
            "VENICE_BASE_URL": self.api.base_url,
        }
        return subprocess.run(
            [sys.executable, "-B", "-m", "venice", "--show-headers",
             "--trace-api", str(self.trace), *args],
            input=json.dumps(body) if body is not None else "",
            capture_output=True, text=True, env=env, cwd=self.home, timeout=20, check=False,
        )

    def run_decision(self, *flags):
        return self.run_cli("decision", "-", "--yes", *flags, body=self.body)

    def read_trace(self):
        raw = self.trace.read_text(encoding="utf-8")
        return raw, [json.loads(line) for line in raw.splitlines()]

    def assert_decision_wire(self, endpoint, calls=1):
        self.assertEqual(self.api.paths, [endpoint] * calls)
        self.assertEqual(self.api.bodies(endpoint), [self.body] * calls)
        for request in self.api.requests:
            self.assertEqual(request["method"], "POST")
            self.assertTrue(request["has_auth"])

    def assert_private_trace(self, endpoint, status, calls=1, extra_markers=()):
        raw, rows = self.read_trace()
        self.assertNoRemoteText(raw, *extra_markers)
        self.assertEqual(len(rows), calls)
        for row in rows:
            self.assertEqual((row["method"], row["endpoint"], row["status"]),
                             ("POST", endpoint, status))
            self.assertIs(row["response_omitted"], True)
            for field in ("headers", "response", "error_body", "usage", "finish_reason", "stream_text"):
                self.assertIsNone(row[field], field)
        return rows[-1]["request"]["body"]

    def assertNoRemoteText(self, text, *extra_markers):
        for marker in (_TOKEN, _IMAGE_DATA, _ASSET, _ESCAPED_IMAGE, _ESCAPED_ASSET,
                       _REMOTE_HEADER, _REMOTE_BODY, _REMOTE_MIME, *extra_markers):
            self.assertNotIn(marker, text)

    def assert_private_error(self, result, exit_code, diagnostic, *extra_markers):
        self.assertEqual(result.returncode, exit_code, result.stderr)
        self.assertEqual(result.stdout, "")
        self.assertIn(diagnostic, result.stderr)
        self.assertLess(len(result.stderr), 512)
        self.assertNotIn("Traceback", result.stderr)
        self.assertNoRemoteText(result.stderr, *extra_markers)
        self.assertNotIn("venice-meta:", result.stderr)

    def test_single_image_422_omits_untrusted_headers_body_and_content_type(self):
        self.add_image()
        self.set_untrusted_headers(_ESCAPED_IMAGE)
        self.api.decision_status = 422
        self.api.decision_response_raw = (
            f'{{"error":{{"code":"REMOTE-CODE","message":"{_REMOTE_BODY} {_ESCAPED_IMAGE}"}},'
            '"malformed":NaN}'
        ).encode("ascii")

        result = self.run_decision("--json")

        self.assert_decision_wire("/decisions")
        self.assert_private_error(result, 3, "HTTP 422", "REMOTE-CODE")
        traced = self.assert_private_trace("/decisions", 422, extra_markers=("REMOTE-CODE",))
        self.assertEqual(traced["images"], _MEDIA_MARKER)

    def test_system_one_malformed_status_line_has_bounded_transport_diagnostic(self):
        self.add_asset()
        self.api.decision_http_raw = (
            f"INVALID REMOTE-STATUS {_ESCAPED_ASSET} {'x' * 3000}\r\n\r\n"
        ).encode("ascii")

        result = self.run_decision("--system-one", "--json")

        self.assert_decision_wire("/systemone")
        self.assert_private_error(result, 8, "HTTP 0", "REMOTE-STATUS")
        traced = self.assert_private_trace("/systemone", 0, extra_markers=("REMOTE-STATUS",))
        self.assertEqual(traced["assets"]["reference"]["data_base64"], _MEDIA_MARKER)

    def test_truncated_2xx_preserves_status_and_hides_transport_detail(self):
        self.add_asset()
        self.api.decision_http_raw = (
            "HTTP/1.0 202 REMOTE-REASON\r\n"
            "Content-Length: 1000\r\n"
            f"Content-Type: application/json; hint={_REMOTE_MIME}\r\n"
            f"X-Request-Id: {_REMOTE_HEADER} {_ESCAPED_ASSET}\r\n\r\n"
            f'{{"partial":"{_REMOTE_BODY} {_ASSET}'
        ).encode("ascii")

        result = self.run_decision("--json")

        self.assert_decision_wire("/decisions")
        self.assert_private_error(result, 5, "HTTP 202", "REMOTE-REASON", "IncompleteRead")
        self.assert_private_trace("/decisions", 202, extra_markers=("REMOTE-REASON", "IncompleteRead"))

    def test_malformed_2xx_json_omits_body_and_headers(self):
        self.add_asset()
        self.set_untrusted_headers(_ESCAPED_ASSET)
        nested = json.dumps(f'{{"echo":"{_REMOTE_BODY} {_ESCAPED_ASSET}"}}')
        for raw in (
            f'{{"detail":{nested}',
            f'{{"detail":{nested},"malformed":NaN}}',
        ):
            with self.subTest(raw=raw):
                self.api.reset()
                self.trace.unlink(missing_ok=True)
                self.api.decision_response_raw = raw.encode("ascii")
                result = self.run_decision("--json")

                self.assert_decision_wire("/decisions")
                self.assert_private_error(result, 5, "invalid response")
                self.assert_private_trace("/decisions", 200)

    def test_successful_media_echo_is_visible_only_in_explicit_json_archive(self):
        self.add_image()
        self.add_asset()
        self.set_untrusted_headers(_ESCAPED_ASSET)
        payload = self.api.decision_payload
        payload["echo"] = {"images_seen": [_IMAGE], "asset_seen": _ASSET,
                           "nested": json.dumps(f'{{"echo":"{_ESCAPED_ASSET}"}}')}
        payload["status"] = _REMOTE_BODY
        payload["answers"]["closed"]["extra"] = _REMOTE_BODY

        human = self.run_decision("--system-one")
        archive = self.run_decision("--system-one", "--json")

        self.assert_decision_wire("/systemone", calls=2)
        self.assertEqual(human.returncode, 0, human.stderr)
        self.assertEqual(human.stdout.splitlines(), [
            "closed: 0.91", 'platform: "4" (confidence 0.8)', "evidence: 0.8 (confidence 0.6)",
        ])
        self.assertEqual(archive.returncode, 0, archive.stderr)
        self.assertEqual(json.loads(archive.stdout), payload)
        for output in (human.stderr, archive.stderr):
            self.assertNotIn("venice-meta:", output)
            self.assertNoRemoteText(output)
        self.assert_private_trace("/systemone", 200, calls=2)

    def test_unknown_answer_type_with_conflicting_fields_has_no_typed_judgment(self):
        self.add_asset()
        fallback = {"type": f"REMOTE-TYPE {_ASSET}", "noul": 0.75, "choice": "contradictory"}
        self.api.decision_payload["answers"]["closed"] = fallback

        human = self.run_decision()
        archive = self.run_decision("--json")

        self.assert_decision_wire("/decisions", calls=2)
        self.assertEqual(human.returncode, 0, human.stderr)
        self.assertEqual(human.stdout.splitlines()[0], "closed: no typed judgment")
        self.assertNoRemoteText(human.stdout + human.stderr + archive.stderr, "REMOTE-TYPE")
        self.assertEqual(archive.returncode, 0, archive.stderr)
        self.assertEqual(json.loads(archive.stdout)["answers"]["closed"], fallback)
        self.assert_private_trace("/decisions", 200, calls=2, extra_markers=("REMOTE-TYPE",))

    def test_decision_trace_preserves_ordinary_state_and_instruction_data_base64(self):
        self.add_image()
        self.add_asset()
        self.body["state"]["data_base64"] = "ordinary state text"
        self.body["state"]["nested"] = {"assets": {"ref": {"data_base64": "ordinary nested text"}}}
        self.body["state"]["password"] = "synthetic request password"
        self.body["state"]["preview"] = "data:image/png;base64,UHJldmlldw=="
        self.body["questions"]["platform"]["instructions"]["detail"] = {"data_base64": "ordinary instructions"}

        result = self.run_decision()

        self.assert_decision_wire("/decisions")
        self.assertEqual(result.returncode, 0, result.stderr)
        _, rows = self.read_trace()
        traced = rows[0]["request"]["body"]
        expected = copy.deepcopy(self.body)
        expected["images"] = _MEDIA_MARKER
        expected["assets"]["reference"]["data_base64"] = _MEDIA_MARKER
        expected["state"]["password"] = "[REDACTED]"
        expected["state"]["preview"] = _MEDIA_MARKER
        self.assertEqual(traced, expected)
        self.assert_private_trace("/decisions", 200)

    def test_unrelated_responses_trace_preserves_data_base64_and_metadata(self):
        self.api.response_headers = {"X-Request-Id": "ordinary-responses-id"}
        ordinary = {"data_base64": "ordinary response", "assets": {"ref": {"data_base64": "ordinary extra"}}}
        self.api.responses_payload["extension"] = ordinary

        result = self.run_cli("responses", "ordinary prompt", "--model", "llama-3.3-70b", "--json")

        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(self.api.bodies("/responses"),
                         [{"model": "llama-3.3-70b", "input": "ordinary prompt"}])
        self.assertIn("ordinary-responses-id", result.stderr)
        self.assertEqual(json.loads(result.stdout)["extension"], ordinary)
        raw, rows = self.read_trace()
        self.assertNotIn(_TOKEN, raw)
        self.assertEqual([row["endpoint"] for row in rows], ["/models", "/responses"])
        row = rows[-1]
        self.assertEqual(row["status"], 200)
        self.assertIs(row["response_omitted"], False)
        self.assertEqual(row["response"]["extension"], ordinary)
        self.assertEqual(row["headers"]["x-request-id"], "ordinary-responses-id")

    def test_non_media_decision_keeps_http_diagnostics_and_generic_trace(self):
        self.body["assets"] = {}
        self.api.decision_status = 400
        self.api.response_headers = {"X-Request-Id": "ordinary-decision-id"}
        error = {"error": {"code": "ORDINARY-CODE", "message": "ordinary upstream error"}}
        self.api.decision_error_payload = error

        result = self.run_decision("--json")

        self.assert_decision_wire("/decisions")
        self.assertEqual(result.returncode, 2, result.stderr)
        self.assertEqual(result.stdout, "")
        for detail in ("HTTP 400", "ORDINARY-CODE", "ordinary upstream error", "ordinary-decision-id"):
            self.assertIn(detail, result.stderr)
        raw, rows = self.read_trace()
        self.assertNotIn(_TOKEN, raw)
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]["status"], 400)
        self.assertIs(rows[0]["response_omitted"], False)
        self.assertEqual(rows[0]["error_body"], error)
        self.assertEqual(rows[0]["headers"]["x-request-id"], "ordinary-decision-id")
