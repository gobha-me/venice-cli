"""Unit tests for `venice balance` (mocks urlopen)."""
import argparse
import io
import json
import os
import sys
import unittest
from unittest import mock

from tests.test_client import FakeResp


_FAKE_DATA = {
    "data": {
        "accessPermitted": True,
        "apiTier": {"id": "paid", "isCharged": True},
        "balances": {"USD": 12.3456, "DIEM": 1.234},
        "nextEpochBegins": "2026-05-23T00:00:00.000Z",
        "keyExpiration": None,
        "rateLimits": [],
    }
}


def _args(**ov):
    base = dict(json=False, verbose=False, min=None)
    base.update(ov)
    return argparse.Namespace(**base)


def _patched_env():
    return mock.patch.dict(os.environ, {"VENICE_API_KEY": "fake"})


class TestBalance(unittest.TestCase):
    def setUp(self):
        # `balance._run` calls `userconfig.apply_defaults` since #57 Class D, so
        # without this it would read the developer's real config.json -- and a
        # `defaults.balance.min` there gates the EXIT CODE, silently flipping
        # the threshold tests below depending on whose machine ran them.
        _cfg = mock.patch(
            "venice.userconfig.load_config",
            lambda *a, **k: {"version": 1, "mcpServers": {}, "defaults": {}},
        )
        _cfg.start()
        self.addCleanup(_cfg.stop)

    def test_default_prints_combined_total_to_stdout(self):
        from venice.commands import balance

        buf = io.StringIO()
        with _patched_env(), \
             mock.patch(
                 "venice.client.urllib.request.urlopen",
                 lambda *a, **kw: FakeResp(
                     200, json.dumps(_FAKE_DATA).encode(), "application/json"
                 ),
             ), \
             mock.patch.object(sys, "stdout", buf):
            rc = balance._run(_args())
        self.assertEqual(rc, 0)
        # USD 12.3456 + DIEM 1.234 = 13.5796 -> "$13.58 USD"
        self.assertIn("$13.58 USD", buf.getvalue())

    def test_verbose_shows_breakdown(self):
        from venice.commands import balance

        buf = io.StringIO()
        with _patched_env(), \
             mock.patch(
                 "venice.client.urllib.request.urlopen",
                 lambda *a, **kw: FakeResp(
                     200, json.dumps(_FAKE_DATA).encode(), "application/json"
                 ),
             ), \
             mock.patch.object(sys, "stdout", buf):
            rc = balance._run(_args(verbose=True))
        self.assertEqual(rc, 0)
        out = buf.getvalue()
        self.assertIn("Spendable:", out)
        self.assertIn("$13.58", out)
        # DIEM listed FIRST in breakdown (mirrors spend order)
        self.assertIn("1.23 DIEM allowance", out)
        self.assertIn("12.35 USD cash", out)
        # explicit reset hint + monthly note + spend order line
        self.assertIn("resets ", out)
        self.assertIn("monthly", out)
        self.assertIn("Spend order:", out)
        self.assertIn("DIEM allowance -> monthly credit -> USD cash", out)

    def test_json_includes_total_tier_epoch_and_spend_order(self):
        from venice.commands import balance

        buf = io.StringIO()
        with _patched_env(), \
             mock.patch(
                 "venice.client.urllib.request.urlopen",
                 lambda *a, **kw: FakeResp(
                     200, json.dumps(_FAKE_DATA).encode(), "application/json"
                 ),
             ), \
             mock.patch.object(sys, "stdout", buf):
            rc = balance._run(_args(json=True))
        self.assertEqual(rc, 0)
        out = json.loads(buf.getvalue())
        self.assertEqual(out["USD"], 12.3456)
        self.assertEqual(out["DIEM"], 1.234)
        self.assertAlmostEqual(out["total_usd_equiv"], 12.3456 + 1.234, places=6)
        self.assertEqual(out["tier"], "paid")
        self.assertEqual(out["next_epoch"], "2026-05-23T00:00:00.000Z")
        self.assertEqual(
            out["spend_order"],
            ["DIEM allowance", "monthly credit", "USD cash"],
        )
        self.assertIn("BUNDLED_CREDITS", out["notes"])

    def _run_with(self, doc, *, payload=_FAKE_DATA, **argov):
        """Run the real handler against `doc`. `_args` builds min=None, so the
        only way `min` becomes 100 is `apply_defaults` filling it -- which is
        exactly the call this asserts is present."""
        from venice.commands import balance

        buf = io.StringIO()
        with mock.patch("venice.userconfig.load_config", lambda *a, **k: doc), \
             _patched_env(), \
             mock.patch(
                 "venice.client.urllib.request.urlopen",
                 lambda *a, **kw: FakeResp(
                     200, json.dumps(payload).encode(), "application/json"
                 ),
             ), \
             mock.patch.object(sys, "stdout", buf), \
             mock.patch.object(sys, "stderr", io.StringIO()):
            return balance._run(_args(**argov))

    def test_config_min_gates_the_exit_code(self):
        """#57 Class D. Balance is 13.58; a config floor of 100 must fail the
        run. Note what this means: `defaults.balance.min` is the one config key
        that can make `venice balance` exit 1 in a script that never passed the
        flag."""
        doc = {"version": 1, "mcpServers": {},
               "defaults": {"balance": {"min": 100.0}}}
        self.assertEqual(self._run_with(doc), 1)

    def test_config_min_fails_closed_when_total_unknown(self):
        doc = {"version": 1, "mcpServers": {},
               "defaults": {"balance": {"min": 0.0}}}
        payload = {"data": {"balances": {}}}
        self.assertEqual(self._run_with(doc, payload=payload), 1)
        self.assertEqual(self._run_with({"defaults": {}}, payload=payload), 0)

    def test_explicit_min_beats_config(self):
        doc = {"version": 1, "mcpServers": {},
               "defaults": {"balance": {"min": 100.0}}}
        self.assertEqual(self._run_with(doc, min=5.0), 0)

    def test_no_config_means_no_floor(self):
        self.assertEqual(self._run_with({"defaults": {}}), 0)

    def test_min_threshold_below_returns_exit_1(self):
        from venice.commands import balance

        buf = io.StringIO()
        with _patched_env(), \
             mock.patch(
                 "venice.client.urllib.request.urlopen",
                 lambda *a, **kw: FakeResp(
                     200, json.dumps(_FAKE_DATA).encode(), "application/json"
                 ),
             ), \
             mock.patch.object(sys, "stdout", buf):
            rc = balance._run(_args(min=100.0))
        self.assertEqual(rc, 1)

    def test_min_threshold_above_returns_exit_0(self):
        from venice.commands import balance

        buf = io.StringIO()
        with _patched_env(), \
             mock.patch(
                 "venice.client.urllib.request.urlopen",
                 lambda *a, **kw: FakeResp(
                     200, json.dumps(_FAKE_DATA).encode(), "application/json"
                 ),
             ), \
             mock.patch.object(sys, "stdout", buf):
            rc = balance._run(_args(min=5.0))
        self.assertEqual(rc, 0)

    def test_missing_api_key_returns_exit_2(self):
        from venice.commands import balance
        import importlib
        import tempfile

        tmp = tempfile.TemporaryDirectory()
        with mock.patch.dict(os.environ, {"HOME": tmp.name}, clear=False):
            os.environ.pop("VENICE_API_KEY", None)
            import venice.config as _cfg
            import venice.auth as _auth
            importlib.reload(_cfg)
            importlib.reload(_auth)
            rc = balance._run(_args())
        tmp.cleanup()
        self.assertEqual(rc, 2)


if __name__ == "__main__":
    unittest.main()
