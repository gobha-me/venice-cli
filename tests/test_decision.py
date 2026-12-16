"""Hermetic decision command tests through the real CLI and fake Venice API."""
import copy
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

from tests._venice_fake_server import FakeVenice
from tests.test_fake_server import _NoProxyCase

REQUEST = {
    "model": "jev-latest",
    "state": {"records": ["Platform 3 is closed", "Platform 4 is open"]},
    "questions": {
        "closed": {"type": "noul", "instructions": "Is platform 3 closed?"},
        "platform": {"type": "choice", "instructions": {"task": "Select open platform"},
                     "criteria": {"3": None, "4": "Platform 4"}},
        "evidence": {"type": "score", "instructions": ["Evidential quality"],
                     "criteria": ["not enough", "directly supported"]},
    },
}


class TestDecision(_NoProxyCase):
    def setUp(self):
        super().setUp()
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.home = Path(temp.name)
        self.api = FakeVenice().start()
        self.addCleanup(self.api.stop)

    def run_cli(self, *flags, raw=None, path=None, show_headers=False):
        global_flags = ["--show-headers"] if show_headers else []
        argv = [sys.executable, "-B", "-m", "venice", *global_flags, "decision",
                str(path) if path else "-", *flags]
        env = dict(os.environ, HOME=str(self.home), XDG_CONFIG_HOME=str(self.home / "config"),
                   VENICE_API_KEY="test-fake-key", VENICE_BASE_URL=self.api.base_url)
        return subprocess.run(argv, input=json.dumps(REQUEST) if raw is None else raw,
                              env=env, capture_output=True, text=True, timeout=20,
                              check=False)

    def test_stdin_json_posts_one_request_and_preserves_typed_answers(self):
        self.api.response_headers = {"X-Request-Id": "req-decision-fixture"}
        result = self.run_cli("--yes", "--json")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(self.api.paths, ["/decisions"])
        self.assertEqual(self.api.bodies("/decisions"), [REQUEST])
        self.assertTrue(self.api.requests[0]["has_auth"])
        output = json.loads(result.stdout)
        self.assertEqual(output["answers"]["closed"]["noul"], 0.91)
        self.assertEqual(output["answers"]["platform"]["probabilities"], {"3": 0.1, "4": 0.9})
        self.assertEqual(output["answers"]["evidence"]["legend"]["1"], "directly supported")
        self.assertEqual(output["usage"], {"input_tokens": 18, "output_tokens": 7})
        self.assertEqual(output["venice_meta"]["x-request-id"], "req-decision-fixture")

    def test_system_one_file_preserves_media_and_uses_only_alias_path(self):
        body = copy.deepcopy(REQUEST)
        body.update(
            images=["data:image/png;base64,YQ==", {"content_type": "image/jpeg", "base64": "Yg=="}],
            assets={"reference": {"format": "jpg", "type": "image", "data_base64": "Yw=="}},
        )
        path = self.home / "decision.json"
        path.write_text(json.dumps(body), encoding="utf-8")
        result = self.run_cli("--yes", "--system-one", "--json", path=path)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(self.api.paths, ["/systemone"])
        self.assertEqual(self.api.bodies("/systemone"), [body])

    def test_assets_are_rejected_for_non_jev_models_before_the_wire(self):
        assets = {"reference": {"format": "png", "data_base64": "YQ=="}}
        for model in ("clef", "clef-api", "unknown-model"):
            with self.subTest(model=model):
                body = dict(REQUEST, model=model, assets=assets)
                for flags in (("--dry-run",), ("--yes", "--system-one")):
                    result = self.run_cli(*flags, raw=json.dumps(body))
                    self.assertEqual(result.returncode, 2, result.stderr)
                    self.assertIn("assets require", result.stderr)
                    self.assertEqual(self.api.paths, [])

    def test_text_is_a_short_safe_summary_with_usage_separated(self):
        result = self.run_cli("--yes")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("closed: 0.91", result.stdout)
        self.assertIn('platform: "4"', result.stdout)
        self.assertIn("evidence: 0.8", result.stdout)
        self.assertIn("input=18 output=7", result.stderr)

    def test_trace_redacts_inline_asset_data_even_when_short(self):
        trace = self.home / "decision-trace.jsonl"
        body = dict(REQUEST, assets={"reference": {"format": "png", "data_base64": "YQ=="}})
        result = self.run_cli("--yes", "--json", "--trace-api", str(trace), raw=json.dumps(body))
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(self.api.bodies("/decisions"), [body])
        rows = trace.read_text(encoding="utf-8").splitlines()
        self.assertEqual(len(rows), 1)
        self.assertNotIn("YQ==", rows[0])
        sent = json.loads(rows[0])["request"]["body"]["assets"]["reference"]
        self.assertEqual(sent["data_base64"], "[REDACTED_MEDIA]")
        self.assertEqual(sent["format"], "png")

    def test_dry_run_never_contacts_server_or_echoes_inputs(self):
        body = dict(REQUEST, state="don't echo test sentinel")
        result = self.run_cli("--system-one", "--dry-run", "--json", "--max-spend", "0",
                              raw=json.dumps(body))
        self.assertEqual(result.returncode, 0, result.stderr)
        summary = json.loads(result.stdout)
        self.assertEqual(summary["endpoint"], "/systemone")
        self.assertEqual(summary["questions"], {"closed": "noul", "platform": "choice",
                                                "evidence": "score"})
        self.assertNotIn("don't echo test sentinel", result.stdout + result.stderr)
        self.assertEqual(self.api.paths, [])

    def test_explicit_confirmation_and_unknown_caps_fail_before_auth_and_wire(self):
        result = self.run_cli()
        self.assertEqual(result.returncode, 1, result.stderr)
        self.assertIn("--yes", result.stderr)
        result = self.run_cli("--yes", "--max-spend", "100")
        self.assertEqual(result.returncode, 1, result.stderr)
        self.assertIn("cannot honor --max-spend", result.stderr)
        self.assertEqual(self.api.paths, [])

    def test_bad_requests_are_rejected_without_echo_or_network(self):
        invalid_bodies = [
            ("null", "object"),
            ('{"model":"a","model":"b","state":"x","questions":{}}', "duplicate"),
            ('{"state":{"n":1e400},"model":"x","questions":{}}', "finite"),
            (json.dumps(dict(REQUEST, state=[])), "state"),
            (json.dumps(dict(REQUEST, questions={})), "questions"),
            (json.dumps(dict(REQUEST, model=" ")), "model"),
            (json.dumps(dict(REQUEST, expansion="test-secret-sentinel")), "fields"),
            (json.dumps(dict(REQUEST, images=["https://example.test/photo.png"])), "images"),
            (json.dumps(dict(REQUEST, assets={"photo": {"data_base64": "invalid!",
                                                       "format": "gif"}})), "assets"),
            (json.dumps(dict(REQUEST, questions={"q": {"type": "score", "instructions": "why",
                                                      "criteria": ["one"]}})), "criteria"),
            (json.dumps(dict(REQUEST, questions={"q": {"type": "choice", "instructions": "what",
                                                      "criteria": {"x": 7}}})), "criteria"),
        ]
        for raw, diagnostic in invalid_bodies:
            with self.subTest(diagnostic=diagnostic):
                result = self.run_cli("--dry-run", raw=raw)
                self.assertEqual(result.returncode, 2, result.stderr)
                self.assertIn(diagnostic, result.stderr)
                self.assertNotIn("test-secret-sentinel", result.stdout + result.stderr)
        self.assertEqual(self.api.paths, [])

    def test_provider_errors_are_not_retried_or_switched_to_alias(self):
        for status, exit_code in [(400, 2), (402, 1), (429, 4), (503, 5)]:
            with self.subTest(status=status):
                self.api.decision_status = status
                result = self.run_cli("--yes", "--json")
                self.assertEqual(result.returncode, exit_code, result.stderr)
                self.assertEqual(result.stdout, "")
        self.assertEqual(self.api.paths, ["/decisions"] * 4)

    def test_wrong_answer_is_not_returned_as_successful_judgment(self):
        self.api.decision_payload = {"model": "jev-latest", "answers": {
            "closed": {"type": "noul", "noul": 0.5}},
            "usage": {"input_tokens": 3, "output_tokens": 7},
        }
        result = self.run_cli("--yes", "--json")
        self.assertEqual(result.returncode, 5, result.stderr)
        self.assertIn("answer IDs", result.stderr)
        self.assertEqual(result.stdout, "")
        self.api.decision_payload = {
            "model": "jev-latest",
            "answers": {"closed": {"type": "noul", "noul": True},
                        "platform": {"type": "unavailable"}, "evidence": {"type": "unavailable"}},
            "usage": {"input_tokens": 3, "output_tokens": 7},
        }
        result = self.run_cli("--yes", "--json")
        self.assertEqual(result.returncode, 5, result.stderr)
        self.assertIn("probability", result.stderr)
        self.assertEqual(result.stdout, "")
        self.assertEqual(self.api.paths, ["/decisions"] * 2)

    def test_choice_distribution_must_match_options_and_select_a_maximum(self):
        original = copy.deepcopy(self.api.decision_payload)
        invalid = (
            ("4", {"4": 1.0}),  # missing a requested option
            ("4", {"3": 0.1, "4": 0.8, "spare": 0.1}),  # unrequested option
            ("3", {"3": 0.1, "4": 0.9}),  # selected a non-maximum
            ("4", {"3": 0.2, "4": 0.5}),  # probabilities do not sum to one
        )
        for choice, probabilities in invalid:
            with self.subTest(choice=choice, probabilities=probabilities):
                self.api.decision_payload = copy.deepcopy(original)
                self.api.decision_payload["answers"]["platform"].update(
                    choice=choice, probabilities=probabilities
                )
                result = self.run_cli("--yes", "--json")
                self.assertEqual(result.returncode, 5, result.stderr)
                self.assertEqual(result.stdout, "")
        for choice, probabilities in (("4", {"3": 0.5, "4": 0.5}),
                                      ("3", {"3": 0.5002, "4": 0.4997})):
            with self.subTest(choice=choice, probabilities=probabilities):
                self.api.decision_payload = copy.deepcopy(original)
                self.api.decision_payload["answers"]["platform"].update(
                    choice=choice, probabilities=probabilities
                )
                result = self.run_cli("--yes", "--json")
                self.assertEqual(result.returncode, 0, result.stderr)
                self.assertEqual(json.loads(result.stdout)["answers"]["platform"]["choice"], choice)

    def test_score_distribution_must_sum_to_one(self):
        self.api.decision_payload["answers"]["evidence"]["probabilities"] = {"0": 0.1, "1": 0.6}
        result = self.run_cli("--yes", "--json")
        self.assertEqual(result.returncode, 5, result.stderr)
        self.assertIn("sum", result.stderr)
        self.assertEqual(result.stdout, "")

    def test_reflected_error_omits_provider_details_and_keeps_request_context(self):
        trace = self.home / "decision-reflection.jsonl"
        uri = "data:image/png;base64,YQ=="
        asset = "/+M="
        body = dict(REQUEST, images=[uri],
                    assets={"reference": {"format": "png", "data_base64": asset}})
        self.api.decision_status = 400
        self.api.decision_error_payload = {"error": {
            "code": "BAD_ASSET", "message": f"Choose a valid PNG: {asset}, {uri}",
            "detail": {"echo": asset},
        }}
        result = self.run_cli("--yes", "--json", "--trace-api", str(trace), raw=json.dumps(body))
        self.assertEqual(result.returncode, 2, result.stderr)
        self.assertEqual(result.stdout, "")
        self.assertEqual(self.api.bodies("/decisions"), [body])
        self.assertIn("HTTP 400", result.stderr)
        self.assertNotIn("Choose a valid PNG", result.stderr)
        self.assertNotIn("BAD_ASSET", result.stderr)
        self.assertNotIn(uri, result.stderr)
        self.assertNotIn("YQ==", result.stderr)
        self.assertNotIn(asset, result.stderr)
        raw = trace.read_text(encoding="utf-8")
        self.assertNotIn(uri, raw)
        self.assertNotIn("YQ==", raw)
        self.assertNotIn(asset, raw)
        row = json.loads(raw)
        self.assertEqual(row["request"]["body"]["state"], REQUEST["state"])
        self.assertEqual(row["request"]["body"]["questions"], REQUEST["questions"])
        self.assertEqual(row["status"], 400)
        self.assertTrue(row["response_omitted"])
        self.assertIsNone(row["error_body"])

    def test_empty_choice_is_rejected_offline_and_before_the_wire(self):
        body = copy.deepcopy(REQUEST)
        body["questions"]["platform"]["criteria"] = {}
        for flags in (("--dry-run",), ("--yes",)):
            with self.subTest(flags=flags):
                result = self.run_cli(*flags, raw=json.dumps(body))
                self.assertEqual(result.returncode, 2, result.stderr)
                self.assertIn("choice criteria", result.stderr)
                self.assertEqual(result.stdout, "")
                self.assertEqual(self.api.paths, [])

    def test_score_must_use_submitted_levels_labels_and_weighted_position(self):
        original = copy.deepcopy(self.api.decision_payload)
        invalid = (
            ({"score": 999}, "outside"),
            ({"legend": {"1": "not enough", "2": "directly supported"},
              "probabilities": {"1": 0.2, "2": 0.8}, "score": 1.8}, "levels"),
            ({"legend": {"0": "directly supported", "1": "not enough"}}, "legend"),
            ({"legend": {"0": "not enough"}, "probabilities": {"0": 1.0}, "score": 0}, "levels"),
            ({"score": 0.65}, "weighted"),
        )
        for changes, diagnostic in invalid:
            with self.subTest(diagnostic=diagnostic):
                self.api.decision_payload = copy.deepcopy(original)
                self.api.decision_payload["answers"]["evidence"].update(changes)
                result = self.run_cli("--yes", "--json")
                self.assertEqual(result.returncode, 5, result.stderr)
                self.assertIn(diagnostic, result.stderr)
                self.assertEqual(result.stdout, "")

        payload = copy.deepcopy(original)
        payload["answers"]["evidence"] = {
            "type": "score", "score": 1.27, "confidence": 0.6,
            "legend": {"0": "insufficient", "1": "reasonable", "2": "strong"},
            "probabilities": {"0": 0.0, "1": 0.73, "2": 0.27},
        }
        body = copy.deepcopy(REQUEST)
        body["questions"]["evidence"]["criteria"] = ["insufficient", "reasonable", "strong"]
        self.api.decision_payload = payload
        result = self.run_cli("--yes", "--json", raw=json.dumps(body))
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(json.loads(result.stdout)["answers"]["evidence"]["score"], 1.27)
        payload["answers"]["evidence"]["score"] = 1.2705  # small precision variation
        result = self.run_cli("--yes", "--json", raw=json.dumps(body))
        self.assertEqual(result.returncode, 0, result.stderr)

    def test_duplicate_probability_members_fail_even_if_last_value_is_valid(self):
        payload = json.dumps(self.api.decision_payload)
        needle = '"probabilities": {"3": 0.1, "4": 0.9}'
        self.assertEqual(payload.count(needle), 1)
        raw = payload.replace(needle, '"probabilities": {"3": 0.6, "3": 0.1, "4": 0.9}')
        self.api.decision_response_raw = raw.encode("utf-8")
        result = self.run_cli("--yes", "--json")
        self.assertEqual(result.returncode, 5, result.stderr)
        self.assertIn("duplicate JSON object key", result.stderr)
        self.assertEqual(result.stdout, "")
        self.assertEqual(self.api.paths, ["/decisions"])

    def test_reflected_media_headers_and_bad_success_traces_are_omitted(self):
        asset = "/+M="
        body = dict(REQUEST, assets={"reference": {"format": "png", "data_base64": asset}})
        self.api.response_headers = {
            "X-Request-Id": "fixture-keep",
            "X-Venice-Deprecated": "true",
            "X-Venice-Deprecated-Replacement": f"replacement-model {asset}",
        }
        self.api.decision_content_type = f"application/json; hint={asset}"
        self.api.decision_error_payload = {"error": {
            "code": f"BAD_ASSET {asset}", "message": "ordinary diagnostic"
        }}
        for status, exit_code in ((400, 2), (200, 5)):
            with self.subTest(status=status):
                trace = self.home / f"header-reflection-{status}.jsonl"
                self.api.decision_status = status
                if status == 200:
                    self.api.decision_payload = {"debug": f"ordinary diagnostic {asset}"}
                result = self.run_cli("--yes", "--json", "--trace-api", str(trace),
                                      show_headers=True, raw=json.dumps(body))
                self.assertEqual(result.returncode, exit_code, result.stderr)
                self.assertEqual(result.stdout, "")
                self.assertNotIn("fixture-keep", result.stderr)
                self.assertNotIn("replacement-model", result.stderr)
                self.assertNotIn("venice-meta:", result.stderr)
                self.assertNotIn(asset, result.stderr)
                raw = trace.read_text(encoding="utf-8")
                self.assertNotIn(asset, raw)
                row = json.loads(raw)
                self.assertEqual(row["status"], status)
                self.assertTrue(row["response_omitted"])
                self.assertIsNone(row["headers"])
                self.assertIsNone(row["error_body"])
                self.assertIsNone(row["response"])
                self.assertEqual(row["request"]["body"]["state"], REQUEST["state"])
                self.assertNotIn("ordinary diagnostic", result.stderr)

    def test_documented_type_only_answer_fallback_is_not_invented(self):
        self.api.decision_payload = {
            "model": "jev-latest",
            "answers": {name: {"type": "unavailable"} for name in REQUEST["questions"]},
            "usage": {"input_tokens": 3, "output_tokens": 0},
        }
        result = self.run_cli("--yes", "--json")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(json.loads(result.stdout)["answers"], self.api.decision_payload["answers"])
