"""Balance error and formatting contracts against the loopback fake API (#269)."""
import contextlib
import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from tests import _drive
from tests import _venice_fake_server as fake
from venice import billing
from venice.client import VeniceClient


class TestBalanceErrors(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.home = Path(temp.name)

    @contextlib.contextmanager
    def server(self, payload=None, *, status=200, raw=None):
        make_handler = fake._make_handler

        def balance_handler(api):
            base = make_handler(api)

            class Handler(base):
                def do_GET(self):
                    self._dispatch("GET")
                    if raw is None:
                        self._send_json(payload, status=status)
                    else:
                        self.send_response(status)
                        self.send_header("Content-Type", "application/json")
                        self.send_header("Content-Length", str(len(raw)))
                        self.send_header("Connection", "close")
                        self.end_headers()
                        self.wfile.write(raw)

            return Handler

        with mock.patch.object(fake, "_make_handler", side_effect=balance_handler), fake.FakeVenice() as api:
            yield api
            self.assertTrue(api.requests)
            for request in api.requests:
                self.assertEqual((request["method"], request["path"], request["body"]),
                                 ("GET", "/api_keys/rate_limits", None))
                self.assertTrue(request["has_auth"])

    def fetch(self, api):
        return billing.fetch_balance(VeniceClient("test-fake-key", base_url=api.base_url))

    def invoke(self, api, *args):
        result = _drive.run("balance", *args, home=self.home, cwd=self.home, base_url=api.base_url)
        return result.returncode, result.stdout, result.stderr

    def test_5xx_returns_unavailable_and_cli_reports_no_data(self):
        for status in (500, 503):
            with self.subTest(status=status), self.server({"error": {"message": "fixture outage"}}, status=status) as api:
                self.assertIsNone(self.fetch(api))
                self.assertEqual(self.invoke(api), (5, "", "balance: API returned no data block\n"))
                self.assertEqual(self.invoke(api, "--json"), (5, "", "balance: API returned no data block\n"))

    def test_malformed_json_and_missing_data_do_not_produce_balance(self):
        cases = ((None, b"{"), ({}, None), ({"data": None}, None), ({"data": []}, None))
        for payload, raw in cases:
            with self.subTest(payload=payload, raw=raw), self.server(payload, raw=raw) as api:
                self.assertIsNone(self.fetch(api))
                self.assertEqual(self.invoke(api, "--min", "0"), (5, "", "balance: API returned no data block\n"))

    def test_missing_fields_remain_unknown_not_zero(self):
        for data in ({}, {"balances": [], "apiTier": "bad"}):
            with self.subTest(data=data), self.server({"data": data}) as api:
                self.assertEqual(self.fetch(api), {
                    "usd": None, "diem": None, "total": None, "tier": None,
                    "is_charged": None, "next_epoch": None, "key_expires": None,
                })
                self.assertEqual(self.invoke(api), (0, "$?.?? USD\n", ""))
                self.assertEqual(self.invoke(api, "--min", "1"), (
                    1, "$?.?? USD\n", "balance: total unknown; cannot verify floor\n",
                ))
                rc, out, err = self.invoke(api, "--json")
                self.assertEqual((rc, err), (0, ""))
                document = json.loads(out)
                for field in ("USD", "DIEM", "total_usd_equiv", "tier", "next_epoch", "key_expires"):
                    self.assertIsNone(document[field])
        with self.server({"data": {"balances": {"USD": 3.5}}}) as api:
            info = self.fetch(api)
            self.assertEqual((info["usd"], info["diem"], info["total"]), (3.5, None, 3.5))
            self.assertEqual(self.invoke(api), (0, "$3.50 USD\n", ""))

    def test_floor_requires_a_known_finite_total_in_every_output_mode(self):
        diagnostic = "balance: total unknown; cannot verify floor\n"
        for balances in (
            {},
            {"USD": "unavailable", "DIEM": 2.0},
            {"USD": "NaN", "DIEM": 2.0},
            {"USD": "Infinity", "DIEM": 2.0},
            {"USD": 1e308, "DIEM": 1e308},
            {"USD": True},
        ):
            with self.subTest(balances=balances), self.server({"data": {"balances": balances}}) as api:
                self.assertEqual(self.invoke(api, "--min", "0"),
                                 (1, "$?.?? USD\n", diagnostic))
                rc, out, err = self.invoke(api, "--json", "--min", "0")
                self.assertEqual((rc, err), (1, diagnostic))
                doc = json.loads(out)
                self.assertIsNone(doc["total_usd_equiv"])
                self.assertEqual(doc["USD"], balances.get("USD"))
                self.assertEqual(doc["DIEM"], balances.get("DIEM"))
                rc, out, err = self.invoke(api, "--verbose", "--min", "0")
                self.assertEqual((rc, err), (1, diagnostic))
                self.assertIn("Spendable:      $?.?? USD", out)
                self.assertEqual(self.invoke(api), (0, "$?.?? USD\n", ""))

    def test_floor_accepts_a_known_total_equal_to_the_threshold(self):
        with self.server({"data": {"balances": {"USD": 3.0, "DIEM": 2.0}}}) as api:
            self.assertEqual(self.invoke(api, "--min", "5"), (0, "$5.00 USD\n", ""))

    def test_negative_balance_is_preserved_and_fails_positive_floor(self):
        with self.server({"data": {"balances": {"USD": -2.5, "DIEM": 1.0}}}) as api:
            info = self.fetch(api)
            self.assertEqual((info["usd"], info["diem"], info["total"]), (-2.5, 1.0, -1.5))
            self.assertEqual(billing.format_balance_breakdown(info),
                             "$-1.50 USD (1.00 DIEM allowance + -2.50 USD cash)")
            self.assertEqual(self.invoke(api, "--min", "0"), (
                1, "$-1.50 USD\n", "balance: total $-1.50 USD is below floor $0.0000 USD\n",
            ))
            self.assertEqual(self.invoke(api), (0, "$-1.50 USD\n", ""))

    def test_nonnumeric_balance_reports_unknown_while_preserving_raw_values(self):
        for usd, diem, breakdown, diem_line, usd_line in (
            ("unavailable", 2.0, "$?.?? USD (2.00 DIEM allowance)",
             "  DIEM allow.:  2.0000  (this epoch; resets ?)", "  USD cash:     unavailable USD"),
            (3.0, "unavailable", "$?.?? USD (3.00 USD cash)",
             "  DIEM allow.:  unavailable", "  USD cash:     $3.00 USD"),
        ):
            with self.subTest(usd=usd, diem=diem), self.server({"data": {"balances": {"USD": usd, "DIEM": diem}}}) as api:
                info = self.fetch(api)
                self.assertEqual((info["usd"], info["diem"], info["total"]), (usd, diem, None))
                self.assertEqual(billing.format_balance_breakdown(info), breakdown)
                self.assertEqual(self.invoke(api), (0, "$?.?? USD\n", ""))
                self.assertEqual(self.invoke(api, "--min", "10"), (
                    1, "$?.?? USD\n", "balance: total unknown; cannot verify floor\n",
                ))
                rc, out, err = self.invoke(api, "--json")
                self.assertEqual((rc, err), (0, ""))
                doc = json.loads(out)
                self.assertEqual((doc["USD"], doc["DIEM"], doc["total_usd_equiv"]), (usd, diem, None))
                self.assertEqual(self.invoke(api, "--verbose"), (0, "\n".join([
                    "Tier:           unknown", f"Spendable:      {breakdown}", diem_line,
                    "  monthly:      (not exposed via inference key; drains before cash)",
                    usd_line, "Spend order:    DIEM allowance -> monthly credit -> USD cash",
                    "Key expires:    never", "",
                ]), ""))
