"""Exercise the tool-fit spend gate through the CLI with a fake transport."""

import contextlib
import io
import json
import tempfile
import unittest
from decimal import Decimal
from pathlib import Path
from unittest import mock

from venice import config, userconfig
from venice.cli import main
from venice.client import VeniceAPIError, VeniceClient
from venice.commands import chat
from venice.userconfig import load_config


class TestToolFitBudget(unittest.TestCase):
    def setUp(self):
        self.spec = {
            "traits": ["default"],
            "availableContextTokens": 32_768,
            "capabilities": {"supportsFunctionCalling": True},
            "pricing": {"input": {"usd": 4}, "output": {"usd": 20}},
        }
        self.client = mock.Mock(spec=VeniceClient)
        self.client.api_key = "test-fake-key"
        self.client.get_json.return_value = {
            "data": [{"id": "test-model", "model_spec": self.spec}],
        }
        self.client.post_json.return_value = {
            "choices": [{"message": {"content": "assessment"}, "finish_reason": "stop"}],
        }
        self.config = {}
        self._patch(chat._openai, "import_openai", object())
        self.build_client = self._patch(chat, "build_client_from_auth", self.client)
        self._patch(chat.userconfig, "load_config", self.config)
        self._patch(chat._index, "discover_store", None)

    def _patch(self, target, name, result):
        patch = mock.patch.object(target, name, return_value=result)
        self.addCleanup(patch.stop)
        return patch.start()

    def invoke(self, *options):
        stdout, stderr = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(stdout), contextlib.redirect_stderr(stderr):
            try:
                status = main(["chat", "--tool-fit", "--no-mcp", "--json", *options,
                               "Assess tools for a task"])
            except SystemExit as exc:
                status = exc.code
        return status, stdout.getvalue(), stderr.getvalue()

    def test_bound_below_cap_permits_completion_and_is_reported(self):
        status, output, error = self.invoke("--max-spend", "0.22", "--max-tokens", "4096")

        self.assertEqual(status, 0, error)
        self.client.get_json.assert_called_once_with("/models", params={"type": "text"})
        self.client.post_json.assert_called_once()
        self.assertEqual(self.client.post_json.call_args.args[1]["max_tokens"], 4096)
        self.assertAlmostEqual(json.loads(output)["cost_upper_bound_usd"], 0.212992)

    def test_exact_cap_permits_completion(self):
        # (32,768 x $4 + 4,096 x $20) / 1,000,000 is exactly $0.212992.
        status, output, error = self.invoke("--max-spend", "0.212992", "--max-tokens", "4096")

        self.assertEqual(status, 0, error)
        self.client.post_json.assert_called_once()
        self.assertLessEqual(json.loads(output)["cost_upper_bound_usd"], 0.212992)

    def test_normal_chat_keeps_per_tool_and_session_spend_caps_separate(self):
        # Tool-fit gives --max-spend a new total-run meaning. Ordinary chat
        # must retain the existing per-tool cap and independent loop ledger.
        stdout, stderr = io.StringIO(), io.StringIO()
        with mock.patch.object(chat._openai, "build_openai", return_value=object()), \
                mock.patch.object(chat._agent, "builtin_tools",
                                  wraps=chat._agent.builtin_tools) as build_tools, \
                mock.patch.object(chat._agent, "run_loop", return_value=0) as loop, \
                contextlib.redirect_stdout(stdout), contextlib.redirect_stderr(stderr):
            status = main([
                "chat", "--tools", "--no-mcp", "--no-stream", "--max-spend", "0.09",
                "--session-max-spend", "0.25", "Use the available tools for a task.",
            ])

        self.assertEqual(status, 0, stderr.getvalue())
        build_tools.assert_called_once()
        self.assertEqual(build_tools.call_args.kwargs["max_spend"], 0.09)
        loop.assert_called_once()
        self.assertEqual(loop.call_args.kwargs["ledger"].max_spend, 0.25)
        self.client.post_json.assert_not_called()  # no separate tool-fit completion

    def test_one_more_output_token_exceeds_an_exact_cap(self):
        status, output, error = self.invoke("--max-spend", "0.212992", "--max-tokens", "4097")

        self.assertEqual(status, 1, error)
        self.assertEqual(output, "")
        self.assertIn("cost bound $0.213012 exceeds --max-spend", error)
        self.client.post_json.assert_not_called()

    def test_configured_output_limit_is_reserved_and_explicit_limit_wins(self):
        # At this cap, the configured 4097-token output would cost one token
        # too much. Overriding it to 4096 must affect both the quote and the
        # actual completion request, not just the value displayed in JSON.
        self.config["defaults"] = {"chat": {"max_tokens": 4097}}

        status, output, error = self.invoke("--max-spend", "0.212992")

        self.assertEqual(status, 1, error)
        self.assertEqual(output, "")
        self.assertIn("exceeds --max-spend", error)
        self.client.post_json.assert_not_called()

        status, output, error = self.invoke(
            "--max-spend", "0.212992", "--max-tokens", "4096",
        )

        self.assertEqual(status, 0, error)
        self.client.post_json.assert_called_once()
        self.assertEqual(self.client.post_json.call_args.args[1]["max_tokens"], 4096)
        self.assertEqual(json.loads(output)["cost_upper_bound_usd"], 0.212992)

    def test_uncapped_session_still_enforces_the_run_cap(self):
        options = ("--session-max-spend", "-1", "--max-tokens", "4096")

        status, output, error = self.invoke("--max-spend", "0.212991", *options)

        self.assertEqual(status, 1, error)
        self.assertEqual(output, "")
        self.assertIn("exceeds --max-spend", error)
        self.client.post_json.assert_not_called()

        status, output, error = self.invoke("--max-spend", "0.212992", *options)

        self.assertEqual(status, 0, error)
        self.assertEqual(json.loads(output)["effective_max_spend_usd"], 0.212992)
        self.client.post_json.assert_called_once()

    def test_reported_completion_spend_must_fit_the_cap(self):
        # The same request fits the preflight quote in both cases. In the second
        # case the provider reports one more output token than requested.
        for output_tokens in (4096, 4097):
            with self.subTest(output_tokens=output_tokens):
                self.client.post_json.reset_mock()
                self.client.post_json.return_value["usage"] = {
                    "prompt_tokens": 32_768,
                    "completion_tokens": output_tokens,
                }

                status, output, error = self.invoke(
                    "--max-spend", "0.212992", "--max-tokens", "4096",
                )

                self.client.post_json.assert_called_once()
                self.assertEqual(self.client.post_json.call_args.args[1]["max_tokens"], 4096)
                if output_tokens == 4096:
                    self.assertEqual(status, 0, error)
                    self.assertAlmostEqual(json.loads(output)["usage"]["billed_total"], 0.212992)
                else:
                    self.assertNotEqual(status, 0, "reported spend of $0.213012 exceeds the cap")
                    self.assertEqual(output, "")
                    self.assertIn("spend", error.lower())

    def test_conflicting_provider_usage_cannot_certify_run_cap(self):
        client = VeniceClient("test-fake-key", base_url="https://venice.example.test")
        self.build_client.return_value = client
        catalog = json.dumps(self.client.get_json.return_value).encode("utf-8")
        completion = {**self.client.post_json.return_value,
                      "usage": {"prompt_tokens": 32_768, "completion_tokens": 4096}}
        valid = json.dumps(completion)

        # A turn with 4,096 output tokens costs exactly the preflight cap;
        # 4,097 costs more. A malformed provider response containing both
        # counts must not certify the cheaper count based on JSON key order.
        for counts in ((4096,), (4097, 4096), (4096, 4097)):
            with self.subTest(counts=counts):
                fields = ", ".join(f'"completion_tokens": {count}' for count in counts)
                wire_completion = valid.replace(
                    '"completion_tokens": 4096', fields,
                ).encode("utf-8")

                def request(method, path, **kwargs):
                    if (method, path) == ("GET", "/models"):
                        return 200, "application/json", catalog
                    self.assertEqual((method, path), ("POST", "/chat/completions"))
                    return 200, "application/json", wire_completion

                with mock.patch.object(client, "request", side_effect=request) as transport:
                    status, output, error = self.invoke(
                        "--max-spend", "0.212992", "--max-tokens", "4096",
                    )

                self.assertEqual([call.args for call in transport.call_args_list],
                                 [("GET", "/models"), ("POST", "/chat/completions")])
                if counts == (4096,):
                    self.assertEqual(status, 0, error)
                    self.assertAlmostEqual(json.loads(output)["usage"]["billed_total"], 0.212992)
                else:
                    self.assertNotEqual(status, 0, "contradictory usage cannot certify spend")
                    self.assertEqual(output, "")
                    self.assertTrue(error)

    def test_usage_total_tokens_must_reconcile_at_exact_spend_cap(self):
        # The reported prompt and completion counts exactly consume the
        # reservation. An extra token in the provider's total cannot be
        # accounted for within that reservation, regardless of which of
        # these two positive-rate buckets it belongs to.
        for total_tokens in (36_864, 36_865):
            with self.subTest(total_tokens=total_tokens):
                self.client.post_json.reset_mock()
                self.client.post_json.return_value["usage"] = {
                    "prompt_tokens": 32_768,
                    "completion_tokens": 4096,
                    "total_tokens": total_tokens,
                }

                status, output, error = self.invoke(
                    "--max-spend", "0.212992", "--max-tokens", "4096",
                )

                self.client.post_json.assert_called_once()
                self.assertEqual(self.client.post_json.call_args.args[1]["max_tokens"], 4096)
                if total_tokens == 36_864:
                    self.assertEqual(status, 0, error)
                    reply = json.loads(output)
                    self.assertAlmostEqual(reply["usage"]["billed_total"], 0.212992)
                else:
                    self.assertNotEqual(status, 0, "an inconsistent total cannot certify spend")
                    self.assertEqual(output, "")
                    self.assertRegex(error.lower(), r"usage|token|spend")

    def test_plain_text_probe_cannot_report_success_above_the_cap(self):
        # The output format must not change the spend contract. The catalog
        # advertises a 32,768-token window, but the completion reports an input
        # one token beyond that window. At the exact quoted cap, the reported
        # spend exceeds the reservation by $0.000004.
        for prompt_tokens in (32_768, 32_769):
            with self.subTest(prompt_tokens=prompt_tokens):
                self.client.post_json.reset_mock()
                self.client.post_json.return_value["usage"] = {
                    "prompt_tokens": prompt_tokens,
                    "completion_tokens": 4096,
                }
                stdout, stderr = io.StringIO(), io.StringIO()
                with contextlib.redirect_stdout(stdout), contextlib.redirect_stderr(stderr):
                    status = main([
                        "chat", "--tool-fit", "--no-mcp", "--max-spend", "0.212992",
                        "--max-tokens", "4096", "Assess tools for a task",
                    ])

                self.client.post_json.assert_called_once()
                if prompt_tokens == 32_768:
                    self.assertEqual(status, 0, stderr.getvalue())
                    self.assertEqual(stdout.getvalue().strip(), "assessment")
                else:
                    self.assertNotEqual(status, 0, "reported spend exceeds the run cap")
                    self.assertEqual(stdout.getvalue(), "")
                    self.assertIn("spend", stderr.getvalue().lower())

    def test_bound_above_cap_blocks_even_with_yes(self):
        status, output, error = self.invoke(
            "--max-spend", "0.212991", "--max-tokens", "4096", "--yes",
        )

        self.assertNotEqual(status, 0)
        self.assertEqual(output, "")
        self.assertIn("--max-spend", error)
        self.client.post_json.assert_not_called()

    def test_explicit_model_uses_its_own_context_and_prices_for_the_cap(self):
        self.client.get_json.return_value["data"].append({
            "id": "selected-model",
            "model_spec": {
                "availableContextTokens": 40_000,
                "capabilities": {"supportsFunctionCalling": True},
                "pricing": {"input": {"usd": 5}, "output": {"usd": 25}},
            },
        })

        # $0.25 covers the default model ($0.212992), but the selected model costs $0.3024.
        status, output, error = self.invoke(
            "--model", "selected-model", "--max-spend", "0.25", "--max-tokens", "4096",
        )

        self.assertNotEqual(status, 0)
        self.assertEqual(output, "")
        self.assertIn("--max-spend", error)
        self.client.post_json.assert_not_called()

        status, output, error = self.invoke(
            "--model", "selected-model", "--max-spend", "0.3024", "--max-tokens", "4096",
        )

        self.assertEqual(status, 0, error)
        self.client.post_json.assert_called_once()
        self.assertEqual(self.client.post_json.call_args.args[1]["model"], "selected-model")
        self.assertEqual(json.loads(output)["cost_upper_bound_usd"], 0.3024)

    def test_configured_chat_model_sets_quote_until_explicit_model_overrides_it(self):
        self.client.get_json.return_value["data"].append({
            "id": "configured-model",
            "model_spec": {
                "availableContextTokens": 40_000,
                "capabilities": {"supportsFunctionCalling": True},
                "pricing": {"input": {"usd": 5}, "output": {"usd": 25}},
            },
        })
        self.config["defaults"] = {
            "chat": {"model": "configured-model"},
            "code": {"model": "test-model"},
        }

        # The coding model is assessed, not called. Its cheaper catalog rates
        # cannot authorize a probe on the more expensive configured chat model.
        status, output, error = self.invoke(
            "--max-spend", "0.212992", "--max-tokens", "4096",
        )
        self.assertNotEqual(status, 0)
        self.assertEqual(output, "")
        self.assertIn("exceeds --max-spend", error)
        self.client.post_json.assert_not_called()

        for options, expected_model, bound in (
            (("--max-spend", "0.3024"), "configured-model", 0.3024),
            (("--model", "test-model", "--max-spend", "0.212992"), "test-model", 0.212992),
        ):
            with self.subTest(model=expected_model):
                self.client.get_json.reset_mock()
                self.client.post_json.reset_mock()

                status, output, error = self.invoke(*options, "--max-tokens", "4096")

                self.assertEqual(status, 0, error)
                self.client.get_json.assert_called_once_with("/models", params={"type": "text"})
                self.client.post_json.assert_called_once()
                route, payload = self.client.post_json.call_args.args
                self.assertEqual(route, "/chat/completions")
                self.assertEqual(payload["model"], expected_model)
                self.assertEqual(payload["tool_choice"], "none")
                report = json.loads(output)
                self.assertEqual(report["model"], expected_model)
                self.assertEqual(report["cost_upper_bound_usd"], bound)

    def test_provider_reporting_a_different_priced_model_cannot_certify_run_cap(self):
        self.client.get_json.return_value["data"].append({
            "id": "higher-cost-model",
            "model_spec": {
                "availableContextTokens": 32_768,
                "capabilities": {"supportsFunctionCalling": True},
                "pricing": {"input": {"usd": 8}, "output": {"usd": 40}},
            },
        })
        response = self.client.post_json.return_value
        response["usage"] = {"prompt_tokens": 32_768, "completion_tokens": 4096}

        # The requested model is exactly within the cap, but if the provider
        # identifies the answer as coming from the higher-cost model, the same
        # usage costs $0.425984. A successful result must not attribute it to
        # the cheaper model and certify the run as being within budget.
        for returned_model in ("test-model", "higher-cost-model"):
            with self.subTest(returned_model=returned_model):
                self.client.post_json.reset_mock()
                response["model"] = returned_model
                status, output, error = self.invoke(
                    "--model", "test-model", "--max-spend", "0.212992",
                    "--max-tokens", "4096",
                )

                self.client.post_json.assert_called_once()
                self.assertEqual(self.client.post_json.call_args.args[1]["model"], "test-model")
                if returned_model == "test-model":
                    self.assertEqual(status, 0, error)
                    report = json.loads(output)
                    self.assertEqual(report["model"], returned_model)
                    self.assertAlmostEqual(report["usage"]["billed_total"], 0.212992)
                else:
                    self.assertNotEqual(status, 0, "the reported model exceeds the reserved spend")
                    self.assertEqual(output, "")
                    self.assertRegex(error.lower(), r"model|spend")

    def test_decimal_cap_below_bound_is_not_rounded_up(self):
        # This cap and the $0.212992 quote collapse to the same float.
        cap = "0.212991999999999999999"
        for flag, options in (
            ("--max-spend", ("--max-spend", cap)),
            ("--session-max-spend", ("--max-spend", "1", "--session-max-spend", cap)),
        ):
            with self.subTest(flag=flag):
                self.client.post_json.reset_mock()
                status, output, error = self.invoke("--max-tokens", "4096", *options)

                self.assertEqual(self.client.post_json.call_count, 0,
                                 "a below-bound cap must block the completion")
                self.assertNotEqual(status, 0)
                self.assertEqual(output, "")
                self.assertIn(flag, error)

    def test_decimal_catalog_rate_is_not_rounded_down_to_fit_cap(self):
        # The exact bound is $0.2129920000000000032768 at this catalog rate.
        self.spec["pricing"]["input"]["usd"] = "4.0000000000000001"

        status, output, error = self.invoke("--max-spend", "0.212992", "--max-tokens", "4096")

        self.assertEqual(self.client.post_json.call_count, 0,
                         "the exact catalog quote exceeds the cap")
        self.assertEqual(status, 1)
        self.assertEqual(output, "")
        self.assertIn("--max-spend", error)

    def test_catalog_bound_stays_conservative_beyond_decimal_precision(self):
        self.spec["pricing"]["input"]["usd"] = "4.0000000000000000000000000001"

        # The $0.212992 base cost has a positive $3.2768e-30 surcharge.
        status, output, error = self.invoke("--max-spend", "0.212992", "--max-tokens", "4096")

        self.assertEqual(status, 1, error)
        self.assertEqual(output, "")
        self.assertIn("exceeds --max-spend", error)
        self.client.post_json.assert_not_called()

        status, output, error = self.invoke(
            "--max-spend", "0.2129920000000000000000000001", "--max-tokens", "4096",
        )

        self.assertEqual(status, 0, error)
        self.assertEqual(json.loads(output)["final"], "assessment")
        self.client.post_json.assert_called_once()

    def test_json_catalog_rate_preserves_the_exact_spend_boundary(self):
        client = VeniceClient("test-fake-key", base_url="https://venice.example.test")
        # Supply an unquoted number so the test includes decoding the catalog JSON.
        self.spec["pricing"]["input"]["usd"] = "4.0000000000000001"
        catalog = json.dumps(self.client.get_json.return_value).replace(
            '"4.0000000000000001"', "4.0000000000000001",
        ).encode("utf-8")
        completion = json.dumps(self.client.post_json.return_value).encode("utf-8")
        replies = {("GET", "/models"): catalog, ("POST", "/chat/completions"): completion}

        def request(method, path, **kwargs):
            return 200, "application/json", replies[method, path]

        self.build_client.return_value = client
        with mock.patch.object(client, "request", side_effect=request) as transport:
            for cap, allowed in (("0.2129920000000000032767", False),
                                 ("0.2129920000000000032768", True)):
                with self.subTest(cap=cap):
                    transport.reset_mock()
                    status, output, error = self.invoke("--max-spend", cap, "--max-tokens", "4096")

                    expected = [("GET", "/models")]
                    if allowed:
                        expected.append(("POST", "/chat/completions"))
                    self.assertEqual([call.args for call in transport.call_args_list], expected)
                    if allowed:
                        self.assertEqual(status, 0, error)
                        reply = json.loads(output, parse_float=Decimal)
                        self.assertEqual(reply["final"], "assessment")
                        # At the exact cap, a conservative reported bound and
                        # the enforced cap must both preserve the exact amount.
                        # Float rounding must not change either amount in the
                        # machine-readable spend certification.
                        self.assertEqual(reply["cost_upper_bound_usd"], Decimal(cap))
                        self.assertEqual(reply["effective_max_spend_usd"], Decimal(cap))
                    else:
                        self.assertEqual(status, 1, error)
                        self.assertEqual(output, "")
                        self.assertIn("exceeds --max-spend", error)

    def test_conflicting_catalog_rates_block_completion(self):
        client = VeniceClient("test-fake-key", base_url="https://venice.example.test")
        # The two input prices imply bounds on opposite sides of the cap.
        # The probe cannot verify the cap by picking one of the duplicate rates.
        catalog = json.dumps(self.client.get_json.return_value).replace(
            '"input": {"usd": 4}', '"input": {"usd": 8, "usd": 4}',
        ).encode("utf-8")
        completion = json.dumps(self.client.post_json.return_value).encode("utf-8")
        replies = {("GET", "/models"): catalog, ("POST", "/chat/completions"): completion}

        def request(method, path, **kwargs):
            return 200, "application/json", replies[method, path]

        self.build_client.return_value = client
        with mock.patch.object(client, "request", side_effect=request) as transport:
            status, output, error = self.invoke("--max-spend", "0.22", "--max-tokens", "4096")

        self.assertEqual([call.args for call in transport.call_args_list], [("GET", "/models")])
        self.assertNotEqual(status, 0, error)
        self.assertEqual(output, "")
        self.assertTrue(error)

    def test_conflicting_context_limits_cannot_certify_the_run_cap(self):
        client = VeniceClient("test-fake-key", base_url="https://venice.example.test")
        self.build_client.return_value = client
        original = json.dumps(self.client.get_json.return_value)
        completion = json.dumps(self.client.post_json.return_value).encode("utf-8")

        # The ordinary 32,768-token context fits a $0.22 cap; the larger
        # 65,536-token context would cost up to $0.344064 for the same request.
        # Conflicting context lengths must not be resolved by JSON key order.
        for first, second in ((65536, 32768), (32768, 65536)):
            with self.subTest(first=first, second=second):
                catalog = original.replace(
                    '"availableContextTokens": 32768',
                    f'"availableContextTokens": {first}, "availableContextTokens": {second}',
                ).encode("utf-8")

                def request(method, path, **kwargs):
                    if (method, path) == ("GET", "/models"):
                        return 200, "application/json", catalog
                    return 200, "application/json", completion

                with mock.patch.object(client, "request", side_effect=request) as transport:
                    status, output, error = self.invoke(
                        "--max-spend", "0.22", "--max-tokens", "4096",
                    )

                self.assertEqual([call.args for call in transport.call_args_list],
                                 [("GET", "/models")])
                self.assertNotEqual(status, 0)
                self.assertEqual(output, "")
                self.assertTrue(error)

    def test_conflicting_entries_for_model_cannot_bypass_cap(self):
        catalog = self.client.get_json.return_value["data"]
        standard = catalog[0]
        higher = {
            "id": standard["id"],
            "model_spec": {
                **self.spec,
                "pricing": {"input": {"usd": 8}, "output": {"usd": 20}},
            },
        }
        # $0.212992 covers the cheaper entry exactly. The second entry would
        # require $0.344064 for the same request and advertises the same model id.
        for first, second in ((standard, higher), (higher, standard)):
            with self.subTest(first_input_rate=first["model_spec"]["pricing"]["input"]["usd"]):
                catalog[:] = [first, second]
                self.client.post_json.reset_mock()

                status, output, error = self.invoke(
                    "--model", standard["id"], "--max-spend", "0.212992", "--max-tokens", "4096",
                )

                self.client.post_json.assert_not_called()
                self.assertNotEqual(status, 0)
                self.assertEqual(output, "")
                self.assertTrue(error)

    def test_lower_session_cap_blocks_before_completion_even_with_yes(self):
        for config, options in (
            ({}, ("--session-max-spend", "0.212991")),
            ({"defaults": {"chat": {"session_max_spend": 0.212991}}}, ()),
        ):
            with self.subTest(source="flag" if options else "config"), \
                    mock.patch.dict(self.config, config):
                status, output, error = self.invoke(
                    "--max-spend", "0.22", "--max-tokens", "4096", "--yes", *options,
                )

                self.client.post_json.assert_not_called()
                self.assertNotEqual(status, 0)
                self.assertEqual(output, "")
                self.assertIn("--session-max-spend", error)

    def test_session_cap_from_config_file_preserves_decimal_boundary(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "config.json"
            with mock.patch.object(config, "CONFIG_FILE", path), \
                    mock.patch.object(userconfig, "load_config", load_config):
                path.write_text(
                    '{"defaults":{"chat":{"session_max_spend":0.212991999999999999999}}}',
                    encoding="utf-8",
                )
                status, output, error = self.invoke("--max-spend", "1", "--max-tokens", "4096")

                self.client.post_json.assert_not_called()
                self.assertEqual(status, 1)
                self.assertEqual(output, "")
                self.assertIn("--session-max-spend", error)

                path.write_text('{"defaults":{"chat":{"session_max_spend":0.212992}}}',
                                encoding="utf-8")
                status, output, error = self.invoke("--max-spend", "1", "--max-tokens", "4096")

        self.assertEqual(status, 0, error)
        self.client.post_json.assert_called_once()
        self.assertEqual(json.loads(output)["effective_max_spend_usd"], 0.212992)

    def test_configured_run_cap_precision_and_precedence(self):
        # Exercise the actual JSON config loader: neither a global default nor
        # its command override may round a cap up to the catalog quote.
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "config.json"
            cases = (
                ('{"defaults":{"max_spend":0.212991999999999999999}}', (), False),
                ('{"defaults":{"max_spend":0.212992}}', (), True),
                ('{"defaults":{"max_spend":1,"chat":{"max_spend":0.212991999999999999999}}}',
                 (), False),
                ('{"defaults":{"max_spend":0.001,"chat":{"max_spend":0.212992}}}',
                 (), True),
                ('{"defaults":{"max_spend":0.001,"chat":{"max_spend":0.001}}}',
                 ("--max-spend", "0.212992"), True),
                ('{"defaults":{"max_spend":1,"chat":{"max_spend":1}}}',
                 ("--max-spend", "0.212991999999999999999"), False),
            )
            with mock.patch.object(config, "CONFIG_FILE", path), \
                    mock.patch.object(userconfig, "load_config", load_config):
                for doc, flags, allowed in cases:
                    with self.subTest(config=doc, flags=flags):
                        path.write_text(doc, encoding="utf-8")
                        self.client.post_json.reset_mock()
                        status, output, error = self.invoke("--max-tokens", "4096", *flags)

                        if allowed:
                            self.assertEqual(status, 0, error)
                            self.client.post_json.assert_called_once()
                            reply = json.loads(output)
                            self.assertEqual(reply["effective_max_spend_usd"], 0.212992)
                            self.assertEqual(reply["cost_upper_bound_usd"], 0.212992)
                        else:
                            self.assertNotEqual(status, 0, error)
                            self.client.post_json.assert_not_called()
                            self.assertEqual(output, "")
                            self.assertIn("--max-spend", error)

    def test_exact_session_cap_overrides_lower_config_default_and_permits_completion(self):
        self.config["defaults"] = {"chat": {"session_max_spend": 0.001}}

        status, output, error = self.invoke(
            "--max-spend", "0.22", "--max-tokens", "4096",
            "--session-max-spend", "0.212992",
        )

        self.assertEqual(status, 0, error)
        self.client.post_json.assert_called_once()
        self.assertEqual(json.loads(output)["cost_upper_bound_usd"], 0.212992)

    def test_higher_session_cap_does_not_override_run_cap(self):
        status, output, error = self.invoke(
            "--max-spend", "0.212991", "--max-tokens", "4096",
            "--session-max-spend", "0.22",
        )

        self.client.post_json.assert_not_called()
        self.assertNotEqual(status, 0)
        self.assertEqual(output, "")
        self.assertIn("--max-spend", error)

    def test_zero_cap_blocks_priced_completion(self):
        for options, flag in (
            (("--max-spend", "0"), "--max-spend"),
            (("--max-spend", "1", "--session-max-spend", "0"), "--session-max-spend"),
        ):
            with self.subTest(flag=flag):
                status, output, error = self.invoke("--max-tokens", "4096", *options)

                self.assertEqual(status, 1)
                self.assertEqual(output, "")
                self.assertIn(f"exceeds {flag}", error)
                self.client.post_json.assert_not_called()

    def test_explicitly_free_catalog_rates_fit_a_zero_session_cap(self):
        self.spec["pricing"] = {"input": {"usd": 0}, "output": {"usd": 0}}
        self.client.post_json.return_value["usage"] = {
            "prompt_tokens": 100,
            "completion_tokens": 25,
        }

        status, output, error = self.invoke(
            "--max-spend", "0.22", "--session-max-spend", "0", "--max-tokens", "4096",
        )

        self.assertEqual(status, 0, error)
        self.client.post_json.assert_called_once()
        report = json.loads(output)
        self.assertEqual(report["effective_max_spend_usd"], 0)
        self.assertEqual(report["cost_upper_bound_usd"], 0)
        self.assertEqual(report["usage"]["billed_total"], 0)
        self.assertFalse(report["usage"]["unpriced"])

    def test_higher_cache_rates_are_included_in_bound(self):
        for rate in ("cache_input", "cache_write", "cache_write_1h"):
            with self.subTest(rate=rate), mock.patch.dict(self.spec["pricing"], {rate: {"usd": 8}}):
                status, output, error = self.invoke("--max-spend", "0.30", "--max-tokens", "4096")

                self.assertNotEqual(status, 0)
                self.assertEqual(output, "")
                self.assertIn("--max-spend", error)
                self.client.post_json.assert_not_called()

    def test_reachable_extended_tier_blocks_cap_that_covers_base_rates(self):
        self.spec["pricing"]["extended"] = {
            "context_token_threshold": 20_000,
            "input": {"usd": 8},
            "output": {"usd": 30},
        }

        # The base rates fit under $0.30 even for the full context ($0.212992).
        # At the extended rates the full request can cost $0.385024.
        status, output, error = self.invoke("--max-spend", "0.30", "--max-tokens", "4096")

        self.assertEqual(status, 1)
        self.assertEqual(output, "")
        self.assertIn("cost bound $0.385024 exceeds --max-spend", error)
        self.client.post_json.assert_not_called()

    def test_extended_tier_does_not_apply_at_maximum_context_equal_to_threshold(self):
        self.spec["pricing"]["extended"] = {
            "context_token_threshold": 32_768,
            "input": {"usd": 8},
            "output": {"usd": 30},
        }

        status, output, error = self.invoke("--max-spend", "0.22", "--max-tokens", "4096")

        self.assertEqual(status, 0, error)
        self.assertEqual(json.loads(output)["cost_upper_bound_usd"], 0.212992)
        self.client.post_json.assert_called_once()

    def test_fractional_catalog_limits_use_whole_token_tier_boundary(self):
        # Exercise the real JSON decoder, where fractional catalog numbers are
        # Decimal instances. The largest possible whole input count is 32,768.
        self.spec["availableContextTokens"] = 32768.9
        self.spec["pricing"]["extended"] = {
            "context_token_threshold": 32768.1,
            "input": {"usd": 8},
            "output": {"usd": 30},
        }
        client = VeniceClient("test-fake-key", base_url="https://venice.example.test")
        self.build_client.return_value = client
        completion = json.dumps(self.client.post_json.return_value).encode("utf-8")

        def request(method, path, **kwargs):
            if (method, path) == ("GET", "/models"):
                return 200, "application/json", json.dumps(
                    self.client.get_json.return_value,
                ).encode("utf-8")
            self.assertEqual((method, path), ("POST", "/chat/completions"))
            return 200, "application/json", completion

        with mock.patch.object(client, "request", side_effect=request) as transport:
            # At threshold 32,768.1, every possible prompt is base-priced.
            status, output, error = self.invoke(
                "--max-spend", "0.212992", "--max-tokens", "4096",
            )
            self.assertEqual(status, 0, error)
            self.assertEqual(json.loads(output)["cost_upper_bound_usd"], 0.212992)
            self.assertEqual([call.args for call in transport.call_args_list],
                             [("GET", "/models"), ("POST", "/chat/completions")])
            transport.reset_mock()

            # Lower the threshold so exactly one additional whole input token
            # makes the extended tier reachable. The old cap no longer fits.
            self.spec["pricing"]["extended"]["context_token_threshold"] = 32767.9
            status, output, error = self.invoke(
                "--max-spend", "0.212992", "--max-tokens", "4096",
            )
            self.assertNotEqual(status, 0)
            self.assertEqual(output, "")
            self.assertIn("--max-spend", error)
            self.assertEqual([call.args for call in transport.call_args_list],
                             [("GET", "/models")])
            transport.reset_mock()

            status, output, error = self.invoke(
                "--max-spend", "0.385024", "--max-tokens", "4096",
            )
            self.assertEqual(status, 0, error)
            self.assertEqual(json.loads(output)["cost_upper_bound_usd"], 0.385024)
            self.assertEqual([call.args for call in transport.call_args_list],
                             [("GET", "/models"), ("POST", "/chat/completions")])

    def test_invalid_extended_threshold_blocks_before_completion(self):
        pricing = self.spec["pricing"]
        for threshold in (None, True, -1, "20000", float("nan"), float("inf")):
            with self.subTest(threshold=threshold):
                pricing["extended"] = {
                    "context_token_threshold": threshold,
                    "input": {"usd": 8},
                    "output": {"usd": 30},
                }
                status, output, error = self.invoke("--max-spend", "1", "--max-tokens", "4096")

                self.client.post_json.assert_not_called()
                self.assertNotEqual(status, 0)
                self.assertEqual(output, "")
                self.assertIn("catalog pricing", error)

    def test_cheaper_extended_tier_does_not_hide_expensive_base_tier(self):
        self.spec["pricing"]["extended"] = {
            "context_token_threshold": 20_000,
            "input": {"usd": 2},
            "output": {"usd": 10},
        }

        # Full-window extended cost is $0.106496, but base cost reaches $0.16192.
        status, output, error = self.invoke("--max-spend", "0.12", "--max-tokens", "4096")

        self.assertEqual(status, 1)
        self.assertEqual(output, "")
        self.assertIn("cost bound $0.16192 exceeds --max-spend", error)
        self.client.post_json.assert_not_called()

    def test_reachable_extended_tier_with_missing_price_blocks_completion(self):
        self.spec["pricing"]["extended"] = {
            "context_token_threshold": 20_000,
            "input": {"usd": 8},
        }

        status, output, error = self.invoke("--max-spend", "1", "--max-tokens", "4096")

        self.assertEqual(status, 1)
        self.assertEqual(output, "")
        self.assertIn("catalog pricing", error)
        self.client.post_json.assert_not_called()

    def test_invalid_advertised_cache_rate_blocks_before_completion(self):
        pricing = self.spec["pricing"]
        for field, invalid_rate in (
            ("cache_input", None),
            ("cache_write", {"usd": "unknown"}),
            ("cache_write_1h", {"usd": -2}),
        ):
            with self.subTest(field=field), mock.patch.dict(pricing, {field: invalid_rate}):
                status, output, error = self.invoke("--max-spend", "1", "--max-tokens", "4096")

                self.client.post_json.assert_not_called()
                self.assertNotEqual(status, 0)
                self.assertEqual(output, "")
                self.assertIn(field, error)

    def test_reported_prompt_size_selects_rates_for_the_entire_completion(self):
        self.spec["pricing"]["extended"] = {
            "context_token_threshold": 20_000,
            "input": {"usd": 8},
            "output": {"usd": 30},
        }
        for prompt_tokens, rates in ((20_000, (4, 20)), (20_001, (8, 30))):
            with self.subTest(prompt_tokens=prompt_tokens):
                self.client.post_json.reset_mock()
                self.client.post_json.return_value["usage"] = {
                    "prompt_tokens": prompt_tokens,
                    "completion_tokens": 200,
                }

                status, output, error = self.invoke("--max-spend", "0.40", "--max-tokens", "4096")

                self.assertEqual(status, 0, error)
                self.client.post_json.assert_called_once()
                reply = json.loads(output)
                self.assertEqual(reply["cost_upper_bound_usd"], 0.385024)
                input_rate, output_rate = rates
                expected = (prompt_tokens * input_rate + 200 * output_rate) / 1_000_000
                self.assertAlmostEqual(reply["usage"]["billed_total"], expected, places=9)

    def test_extended_tier_inherits_one_hour_cache_write_price(self):
        self.spec["pricing"]["cache_write_1h"] = {"usd": 11}
        self.spec["pricing"]["extended"] = {
            "context_token_threshold": 20_000,
            "input": {"usd": 8},
            "output": {"usd": 30},
        }
        self.client.post_json.return_value["usage"] = {
            "prompt_tokens": 20_001,
            "completion_tokens": 200,
            "prompt_tokens_details": {"cache_creation_1h_input_tokens": 300},
        }

        # $0.40 covers the extended input rate, but omits the cache-write premium.
        status, output, error = self.invoke("--max-spend", "0.40", "--max-tokens", "4096")

        self.assertEqual(status, 1)
        self.assertEqual(output, "")
        self.assertIn("cost bound $0.483328 exceeds --max-spend", error)
        self.client.post_json.assert_not_called()

        status, output, error = self.invoke("--max-spend", "0.483328", "--max-tokens", "4096")

        self.assertEqual(status, 0, error)
        self.client.post_json.assert_called_once()
        reply = json.loads(output)
        self.assertEqual(reply["cost_upper_bound_usd"], 0.483328)
        self.assertAlmostEqual(reply["usage"]["billed_total"], 0.166908, places=9)

    def test_mixed_cache_usage_is_priced_without_counting_write_tokens_twice(self):
        self.spec["pricing"].update({
            "cache_input": {"usd": 1},
            "cache_write": {"usd": 6},
            "cache_write_1h": {"usd": 10},
        })
        # The 1h rate is the highest possible input rate, so the conservative
        # bound is (32,768 * 10 + 4,096 * 20) / 1,000,000 = $0.4096.
        # Actual spend for the mixed cache usage is:
        # (400 * 4 + 200 * 1 + 100 * 6 + 300 * 10 + 50 * 20) / 1M.
        for aggregate in ({}, {"cache_creation_input_tokens": 400}):
            with self.subTest(aggregate=aggregate):
                self.client.post_json.reset_mock()
                self.client.post_json.return_value["usage"] = {
                    "prompt_tokens": 1000,
                    "completion_tokens": 50,
                    "prompt_tokens_details": {
                        "cached_tokens": 200,
                        "cache_creation_5m_input_tokens": 100,
                        "cache_creation_1h_input_tokens": 300,
                        **aggregate,
                    },
                }

                status, output, error = self.invoke(
                    "--max-spend", "0.409599999", "--max-tokens", "4096",
                )
                self.assertNotEqual(status, 0, error)
                self.assertEqual(output, "")
                self.client.post_json.assert_not_called()

                status, output, error = self.invoke(
                    "--max-spend", "0.4096", "--max-tokens", "4096",
                )
                self.assertEqual(status, 0, error)
                self.client.post_json.assert_called_once()
                reply = json.loads(output)
                self.assertEqual(reply["cost_upper_bound_usd"], 0.4096)
                usage = reply["usage"]
                self.assertEqual(usage["cache_read_tokens"], 200)
                self.assertEqual(usage["cache_write_tokens"], 400)
                self.assertAlmostEqual(usage["billed_total"], 0.0064, places=9)

    def test_conflicting_cache_write_counts_do_not_report_a_priced_estimate(self):
        self.spec["pricing"].update({
            "cache_input": {"usd": 1},
            "cache_write": {"usd": 6},
            "cache_write_1h": {"usd": 10},
        })
        # Valid breakdown: 200 reads, 100 five-minute writes, 300 one-hour
        # writes and 400 uncached tokens. A conflicting aggregate write count
        # cannot be silently substituted for the two itemized counts.
        for write_count in (400, 300, 500):
            with self.subTest(write_count=write_count):
                self.client.post_json.reset_mock()
                self.client.post_json.return_value["usage"] = {
                    "prompt_tokens": 1000,
                    "completion_tokens": 50,
                    "prompt_tokens_details": {
                        "cached_tokens": 200,
                        "cache_creation_input_tokens": write_count,
                        "cache_creation_5m_input_tokens": 100,
                        "cache_creation_1h_input_tokens": 300,
                    },
                }

                status, output, error = self.invoke(
                    "--max-spend", "0.4096", "--max-tokens", "4096",
                )

                self.client.post_json.assert_called_once()
                if write_count == 400:
                    self.assertEqual(status, 0, error)
                    reply = json.loads(output)
                    self.assertAlmostEqual(reply["usage"]["billed_total"], 0.0064, places=9)
                elif status == 0:
                    # The full-window bound is independent of reported usage.
                    # The assessment may still be useful, but pricing the
                    # contradictory breakdown as a measured charge is not.
                    reply = json.loads(output)
                    self.assertEqual(reply["cost_upper_bound_usd"], 0.4096)
                    usage = reply["usage"]
                    self.assertTrue(usage is None or usage.get("unpriced"),
                                    "ambiguous cache usage cannot support a priced estimate")
                else:
                    self.assertEqual(output, "")
                    self.assertRegex(error.lower(), r"usage|token|cache|spend")

    def test_extended_tier_can_set_a_zero_cache_write_rate(self):
        self.spec["pricing"]["cache_write_1h"] = {"usd": 11}
        self.spec["pricing"]["extended"] = {
            "context_token_threshold": 20_000,
            "input": {"usd": 8},
            "output": {"usd": 30},
            "cache_write_1h": {"usd": 0},
        }
        self.client.post_json.return_value["usage"] = {
            "prompt_tokens": 20_001,
            "completion_tokens": 200,
            "prompt_tokens_details": {"cache_creation_1h_input_tokens": 300},
        }

        # The extended tier's full-window quote exceeds the base tier's $0.30192.
        status, output, error = self.invoke("--max-spend", "0.385024", "--max-tokens", "4096")

        self.assertEqual(status, 0, error)
        self.client.post_json.assert_called_once()
        reply = json.loads(output)
        self.assertEqual(reply["cost_upper_bound_usd"], 0.385024)
        self.assertEqual(reply["usage"]["cache_write_tokens"], 300)
        self.assertAlmostEqual(reply["usage"]["billed_total"], 0.163608, places=9)

    def test_unusable_catalog_data_blocks_before_completion(self):
        cases = (
            {"availableContextTokens": None},
            {"availableContextTokens": 0},
            {"availableContextTokens": True},
            {"pricing": {"input": {"usd": 4}}},
            {"pricing": {"input": {"usd": -1}, "output": {"usd": 20}}},
            {"pricing": {"input": {"usd": 4}, "output": {"usd": "NaN"}}},
        )
        for fields in cases:
            with self.subTest(fields=fields), mock.patch.dict(self.spec, fields):
                status, output, error = self.invoke("--max-spend", "1", "--max-tokens", "4096")

                self.assertNotEqual(status, 0)
                self.assertEqual(output, "")
                self.assertIn("pricing", error)
                self.client.post_json.assert_not_called()

    def test_catalog_outage_blocks_even_with_explicit_model(self):
        self.client.get_json.side_effect = VeniceAPIError(503, "/models", "Unavailable")
        status, output, error = self.invoke(
            "--model", "test-model", "--max-spend", "1", "--max-tokens", "4096",
        )

        self.assertNotEqual(status, 0)
        self.assertEqual(output, "")
        self.assertIn("catalog", error)
        self.client.post_json.assert_not_called()

    def test_missing_or_invalid_limits_fail_before_authentication(self):
        for options in (
            ("--max-tokens", "4096"),
            ("--max-spend", "1"),
            ("--max-spend", "1", "--max-tokens", "0"),
            ("--max-spend", "1", "--max-tokens", "-1"),
            ("--max-spend", "-1", "--max-tokens", "4096"),
            ("--max-spend", "nan", "--max-tokens", "4096"),
            ("--max-spend", "inf", "--max-tokens", "4096"),
        ):
            with self.subTest(options=options):
                status, output, _ = self.invoke(*options)

                self.assertEqual(status, 2)
                self.assertEqual(output, "")
                self.build_client.assert_not_called()
