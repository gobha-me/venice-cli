"""Tests for the session store + `venice sessions` CLI (#47).

Redirects the store to a throwaway dir via ``$VENICE_SESSIONS_DIR`` (which also
exercises the env override) so nothing touches ~/.config/venice/sessions.
"""
import concurrent.futures
import io
import json
import os
import stat
import sys
import tempfile
import threading
import unittest
from pathlib import Path
from unittest import mock

from venice import cli
from venice.commands import _context_archive as A
from venice.commands import _session as S
from venice.commands._agent import CostLedger


def _capture(fn, *args):
    out, err = io.StringIO(), io.StringIO()
    with mock.patch.object(sys, "stdout", out), mock.patch.object(sys, "stderr", err):
        rc = fn(*args)
    return rc, out.getvalue(), err.getvalue()


class _Base(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.zone = Path(self.tmp.name) / "sessions"
        env = mock.patch.dict(os.environ, {"VENICE_SESSIONS_DIR": str(self.zone)})
        env.start()
        self.addCleanup(env.stop)


class TestStore(_Base):
    def _mk(self, command="chat", **ov):
        kw = dict(model="m-1", gen_kwargs={"temperature": 0.5}, max_tool_calls=8,
                  messages=[{"role": "user", "content": "hi"}])
        kw.update(ov)
        return S.new_session(command, **kw)

    def test_save_roundtrip_and_modes(self):
        sess = self._mk(gen_kwargs={
            "temperature": 0.7,
            "extra_body": {"venice_parameters": {"enable_web_search": "on"}},
        })
        sess.usage = {"total": 1.5, "prompt_tokens": 20, "cache_read_tokens": 4}
        path = S.save(sess)
        self.assertEqual(stat.S_IMODE(os.stat(path).st_mode), 0o600)
        self.assertEqual(stat.S_IMODE(os.stat(path.parent).st_mode), 0o700)

        r = S.load(sess.id, "chat")
        self.assertEqual(r.id, sess.id)              # in-place keeps the id
        self.assertEqual(r.model, "m-1")
        self.assertEqual(r.max_tool_calls, 8)
        self.assertEqual(r.gen_kwargs["temperature"], 0.7)
        self.assertEqual(
            r.gen_kwargs["extra_body"]["venice_parameters"]["enable_web_search"], "on")
        self.assertEqual(r.usage["cache_read_tokens"], 4)
        self.assertEqual([m["content"] for m in r.messages], ["hi"])

    def test_overlapping_saves_publish_complete_snapshots(self):
        initial = self._mk()
        path = S.save(initial)
        long = S.load(initial.id, "chat")
        short = S.load(initial.id, "chat")
        long.messages = [{"role": "user", "content": "x" * 4096}]
        short.messages = [{"role": "user", "content": "y"}]

        # Coordinate immediately after each real scratch open, before any
        # writes. Hold the second writer until the first has published.
        opened = threading.Barrier(3)
        long_go = threading.Event()
        short_go = threading.Event()
        worker = threading.local()
        real_open = os.open

        def pause_open(file, flags, *args, **kwargs):
            fd = real_open(file, flags, *args, **kwargs)
            gate = getattr(worker, "gate", None)
            if gate is not None and flags & os.O_CREAT:
                try:
                    opened.wait(timeout=10)
                    if not gate.wait(timeout=10):
                        raise TimeoutError("writer was not released")
                except BaseException:
                    os.close(fd)
                    raise
            return fd

        def write(session, gate):
            worker.gate = gate
            return S.save(session)

        with mock.patch.object(S.os, "open", side_effect=pause_open):
            with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
                a = pool.submit(write, long, long_go)
                b = pool.submit(write, short, short_go)
                try:
                    opened.wait(timeout=10)
                    self.assertEqual(S.load(initial.id, "chat").messages, initial.messages)
                    long_go.set()
                    self.assertEqual(a.result(timeout=10), path)
                    self.assertEqual(S.load(initial.id, "chat").messages, long.messages)
                    short_go.set()
                    self.assertEqual(b.result(timeout=10), path)
                    self.assertEqual(S.load(initial.id, "chat").messages, short.messages)
                finally:
                    long_go.set()
                    short_go.set()
        self.assertEqual(stat.S_IMODE(path.stat().st_mode), 0o600)
        self.assertEqual(stat.S_IMODE(self.zone.stat().st_mode), 0o700)
        self.assertEqual(list(self.zone.iterdir()), [path])

    def test_failed_replace_preserves_envelope_and_cleans_own_scratch(self):
        session = self._mk()
        path = S.save(session)
        before = path.read_bytes()
        other = self.zone / "another-writer.tmp"
        other.write_text("other writer")
        session.messages = [{"role": "user", "content": "changed"}]
        with mock.patch.object(S.os, "replace", side_effect=OSError("replace failed")):
            with self.assertRaisesRegex(OSError, "replace failed"):
                S.save(session)
        self.assertEqual(path.read_bytes(), before)
        self.assertEqual(S.load(session.id, "chat").messages,
                         [{"role": "user", "content": "hi"}])
        self.assertEqual(other.read_text(), "other writer")
        self.assertEqual(set(self.zone.iterdir()), {path, other})
        self.assertEqual(stat.S_IMODE(path.stat().st_mode), 0o600)

    def test_v3_archive_round_trips_and_v1_defaults_empty(self):
        sess = self._mk()
        archive = A.ContextArchive()
        archive.bind(S.context_archive_dir(sess.id))
        archive.commit(archive.stage([{"role": "user", "content": "evidence"}]))
        sess.context_archive = archive.to_envelope()
        path = S.save(sess)
        self.assertEqual(json.loads(path.read_text())["venice_session"], 3)
        self.assertEqual(S.load(sess.id, "chat").context_archive,
                         archive.to_envelope())
        self.assertEqual(
            S.load(sess.id, "chat").context_archive_source,
            str(S.context_archive_dir(sess.id)),
        )

        old = sess.to_envelope()
        old["venice_session"] = 1
        old.pop("context_archive")
        old.pop("protected_system_messages")
        self.assertEqual(S.Session.from_envelope(old).context_archive, [])

    def test_protected_system_count_round_trips_and_v1_infers_safely(self):
        messages = [
            {"role": "system", "content": "operator policy"},
            {"role": "user", "content": "hello"},
        ]
        sess = self._mk(messages=messages)
        S.save(sess)
        self.assertEqual(S.load(sess.id, "chat").protected_system_messages, 1)

        old = sess.to_envelope()
        old["venice_session"] = 1
        old.pop("protected_system_messages")
        self.assertEqual(S.Session.from_envelope(old).protected_system_messages, 1)

        bad = sess.to_envelope()
        bad["protected_system_messages"] = 2
        with self.assertRaisesRegex(S.SessionError, "protected_system_messages"):
            S.Session.from_envelope(bad)

    def test_tampered_archive_is_rejected_on_resume(self):
        sess = self._mk()
        archive = A.ContextArchive()
        archive.bind(S.context_archive_dir(sess.id))
        archive.commit(archive.stage([{"role": "user", "content": "evidence"}]))
        sess.context_archive = archive.to_envelope()
        path = S.save(sess)
        doc = json.loads(path.read_text())
        doc["context_archive"][0]["sha256"] = "tampered"
        path.write_text(json.dumps(doc))
        with self.assertRaisesRegex(S.SessionError, "invalid context archive"):
            S.load(sess.id, "chat")

    def test_resolved_models_round_trip_and_old_envelopes_default_empty(self):
        selection = {
            "review": {"id": "reviewer", "source": "auto"},
            "web_search": {
                "id": "searcher", "source": "config",
                "config_key": "defaults.code.web_search_model",
            },
        }
        sess = self._mk(command="code", resolved_models=selection)
        S.save(sess)
        self.assertEqual(S.load(sess.id, "code").resolved_models, selection)

        old = sess.to_envelope()
        old.pop("resolved_models")
        self.assertEqual(S.Session.from_envelope(old).resolved_models, {})
        old["resolved_models"] = ["not", "a", "mapping"]
        self.assertEqual(S.Session.from_envelope(old).resolved_models, {})

    def test_save_rejects_non_finite_usage_without_replacing_destination(self):
        sess = self._mk()
        path = S.save(sess)
        original = path.read_bytes()
        sess.usage = {"total": float("nan")}
        with self.assertRaisesRegex(OSError, "non-finite JSON"):
            S.save(sess)
        self.assertEqual(path.read_bytes(), original)
        self.assertFalse(path.with_suffix(".tmp").exists())
        self.assertEqual(list(self.zone.iterdir()), [path])

    def test_load_rejects_non_standard_non_finite_json(self):
        sess = self._mk()
        self.zone.mkdir(parents=True)
        path = self.zone / f"{sess.id}.json"
        path.write_text('{"version":1,"usage":{"total":Infinity}}')
        with self.assertRaisesRegex(S.SessionError, "non-finite JSON number"):
            S.load(sess.id, "chat")

    def test_reasoning_extension_round_trips_without_schema_loss(self):
        sess = self._mk(messages=[
            {"role": "user", "content": "question"},
            {
                "role": "assistant",
                "content": "answer",
                "reasoning_content": "provider state \u2603",
            },
        ])
        S.save(sess)
        got = S.load(sess.id, "chat")
        self.assertEqual(
            got.messages[1]["reasoning_content"],
            "provider state \u2603",
        )

    def test_native_vision_message_round_trips_for_reinspection(self):
        content = [
            {"type": "text", "text": "Inspect the alignment"},
            {"type": "image_url", "image_url": {
                "url": "data:image/png;base64,iVBORw0KGgo=",
            }},
        ]
        sess = self._mk(messages=[
            {"role": "user", "content": "look at the screenshot"},
            {"role": "user", "content": content},
        ])
        S.save(sess)
        got = S.load(sess.id, "chat")
        self.assertEqual(got.messages[1]["content"], content)

    def test_envelope_has_version_and_no_key(self):
        sess = self._mk()
        path = S.save(sess)
        doc = json.loads(path.read_text())
        self.assertEqual(doc["venice_session"], S.SESSION_VERSION)
        # Hygiene: the envelope carries only messages/settings/usage, never a key.
        self.assertNotIn("VENICE_API_KEY", path.read_text())
        self.assertNotIn("api_key", doc)

    def test_new_id_sortable(self):
        a = S.new_id()
        b = S.new_id()
        self.assertNotEqual(a, b)
        self.assertRegex(a, r"^\d{8}T\d{6}-[0-9a-f]{6}$")

    def test_load_bare_list_mints_new_id_and_leaves_file(self):
        f = Path(self.tmp.name) / "old.json"
        payload = [{"role": "system", "content": "brief"},
                   {"role": "user", "content": "hi"}]
        f.write_text(json.dumps(payload))
        before = f.read_bytes()
        s = S.load(str(f), "chat")
        self.assertTrue(s.id)
        self.assertEqual(s.command, "chat")           # command from caller
        self.assertEqual(len(s.messages), 2)
        self.assertEqual(f.read_bytes(), before)       # original untouched

    def test_load_envelope_file_mints_new_id(self):
        sess = self._mk(model="mm")
        path = S.save(sess)
        imported = S.load(str(path), "code")
        self.assertNotEqual(imported.id, sess.id)      # imported -> fresh identity
        self.assertEqual(imported.model, "mm")

    def test_load_unknown_id_raises(self):
        with self.assertRaises(S.SessionError):
            S.load("nope", "chat")

    def test_load_traversal_rejected(self):
        with self.assertRaises(S.SessionError):
            S.load("../credentials", "chat")

    def test_load_missing_path_reports_transcript(self):
        with self.assertRaises(S.SessionError) as cm:
            S.load("/no/such/file.json", "chat")
        self.assertIn("transcript", str(cm.exception))

    def test_load_malformed_dict_reports_list(self):
        f = Path(self.tmp.name) / "bad.json"
        f.write_text('{"not": "a list"}')
        with self.assertRaises(S.SessionError) as cm:
            S.load(str(f), "chat")
        self.assertIn("list of message objects", str(cm.exception))

    def test_most_recent_filters_by_command(self):
        c = self._mk("chat"); S.save(c)
        k = self._mk("code"); S.save(k)
        self.assertEqual(S.most_recent("chat").id, c.id)
        self.assertEqual(S.most_recent("code").id, k.id)

    def test_most_recent_carries_context_archive_source(self):
        sess = self._mk("chat")
        S.save(sess)
        restored = S.most_recent("chat")
        self.assertEqual(
            restored.context_archive_source,
            str(S.context_archive_dir(sess.id)),
        )

    def test_most_recent_none(self):
        self.assertIsNone(S.most_recent("chat"))

    def test_list_and_delete(self):
        a = self._mk(); S.save(a)
        b = self._mk(); S.save(b)
        sidecar = S.context_archive_dir(a.id)
        sidecar.mkdir(parents=True)
        (sidecar / "owned").write_text("evidence")
        rows = S.list_sessions()
        self.assertEqual(len(rows), 2)
        # newest first (b saved last)
        self.assertEqual(rows[0][0], b.id)
        self.assertTrue(S.delete(a.id))
        self.assertFalse(sidecar.parent.exists())
        self.assertFalse(S.delete(a.id))               # already gone
        self.assertEqual(len(S.list_sessions()), 1)

    def test_apply_to_args_only_fills_none(self):
        sess = self._mk(model="saved-m",
                        gen_kwargs={"temperature": 0.9, "max_tokens": 128},
                        max_tool_calls=17)
        ns = mock.Mock(model=None, temperature=0.1, max_tokens=None, max_tool_calls=None)
        S.apply_to_args(ns, sess, "chat")
        self.assertEqual(ns.model, "saved-m")          # was None -> restored
        self.assertEqual(ns.temperature, 0.1)          # explicit -> kept
        self.assertEqual(ns.max_tokens, 128)           # was None -> restored
        self.assertEqual(ns.max_tool_calls, 17)

    def test_merge_gen_kwargs_deep_merges_vp(self):
        saved = {"temperature": 0.5,
                 "extra_body": {"venice_parameters": {"enable_web_search": "on",
                                                      "character_slug": "x"}}}
        fresh = {"extra_body": {"venice_parameters": {"character_slug": "y"}}}
        merged = S.merge_gen_kwargs(saved, fresh)
        vp = merged["extra_body"]["venice_parameters"]
        self.assertEqual(vp["enable_web_search"], "on")   # from saved
        self.assertEqual(vp["character_slug"], "y")       # fresh wins
        self.assertEqual(merged["temperature"], 0.5)

    def test_resolve_from_args(self):
        c = self._mk("chat"); S.save(c)
        # --resume <id>
        ns = mock.Mock(resume=c.id, cont=None)
        self.assertEqual(S.resolve_from_args(ns, "chat").id, c.id)
        # --continue
        ns2 = mock.Mock(resume=None, cont=True)
        self.assertEqual(S.resolve_from_args(ns2, "chat").id, c.id)
        # neither
        ns3 = mock.Mock(resume=None, cont=None)
        self.assertIsNone(S.resolve_from_args(ns3, "chat"))
        # empty --continue for a fresh command
        ns4 = mock.Mock(resume=None, cont=True)
        with self.assertRaises(S.SessionError):
            S.resolve_from_args(ns4, "code")


class TestLedgerSnapshot(unittest.TestCase):
    def test_to_dict_restore_roundtrip(self):
        led = CostLedger()
        led.bind_pricing({"input": {"usd": 1.0}, "output": {"usd": 2.0}})
        led.record({"prompt_tokens": 100, "completion_tokens": 10,
                    "prompt_tokens_details": {"cached_tokens": 30}})
        snap = led.to_dict()
        self.assertEqual(snap["cache_read_tokens"], 30)
        # A fresh ledger seeded from the snapshot carries the totals forward.
        led2 = CostLedger()
        led2.restore(snap)
        self.assertEqual(led2.prompt_tokens, 100)
        self.assertEqual(led2.cache_read_tokens, 30)
        self.assertAlmostEqual(led2.total, led.total)

    def test_restore_tolerates_partial_and_raw_names(self):
        led = CostLedger()
        led.restore({"cached_tokens": 5, "cache_creation_input_tokens": 2})
        self.assertEqual(led.cache_read_tokens, 5)      # raw #75 name accepted
        self.assertEqual(led.cache_write_tokens, 2)
        led.restore({})                                 # empty -> no crash
        led.restore("garbage")                          # non-dict -> no crash

    # -- per-tool timing across a resume (#82) ------------------------------ #

    def test_tools_block_survives_a_session_round_trip(self):
        # Additive per NAME through the envelope, so `--resume` reports where the
        # whole session's tool time went and not just the latest leg.
        led = CostLedger()
        led.record_tool("shell", 4.0)
        led.record_tool("shell", 2.0)
        led.record_tool("read_file", 1.0)
        snap = led.to_dict()
        self.assertEqual(snap["tools"]["shell"], {"seconds": 6.0, "calls": 2})
        self.assertEqual(snap["tool_seconds"], 7.0)
        led2 = CostLedger()
        led2.restore(snap)
        led2.restore(snap)
        self.assertEqual(led2.tools["shell"], {"seconds": 12.0, "calls": 4})
        # Derived, never accumulated: 14.0 and not 28.0 (the `cache_hit_percent` rule).
        self.assertEqual(led2.tool_seconds(), 14.0)

    def test_a_pre_82_envelope_restores_with_no_tools(self):
        led = CostLedger()
        led.restore({"prompt_tokens": 100, "elapsed_seconds": 5.0, "turns": 1})
        self.assertEqual(led.tools, {})
        self.assertNotIn("tools", led.usage_report())

    # -- three-state cache flags across a resume (#98) ---------------------- #

    def test_unreported_flags_survive_a_resume_round_trip(self):
        # The whole point of #98 is lost if `/usage` after `--resume` forgets that
        # the pre-resume turns never reported a cache field.
        led = CostLedger()
        led.record({"prompt_tokens": 100, "completion_tokens": 10})
        snap = led.to_dict()
        self.assertTrue(snap["cache_read_unreported"])
        self.assertTrue(snap["cache_write_unreported"])
        led2 = CostLedger()
        led2.restore(snap)
        self.assertTrue(led2.cache_read_unreported)
        self.assertTrue(led2.cache_write_unreported)
        self.assertIn("cache hit rate: n/a", led2.usage_report())

    def test_restore_sticky_ors_the_unreported_flags(self):
        # Sticky like `unpriced`: a later fully-reported snapshot cannot un-say that
        # some earlier turn was blind. Plain assignment would erase the doubt.
        led = CostLedger()
        led.restore({"cache_read_unreported": True, "cache_write_unreported": True})
        led.restore({"cache_read_unreported": False, "cache_write_unreported": False})
        self.assertTrue(led.cache_read_unreported)
        self.assertTrue(led.cache_write_unreported)

    def test_pre_98_envelope_does_not_claim_unknown(self):
        # A session saved before #98 has neither key. Defaulting those to True would
        # slap "n/a" on every resumed session that had perfectly good numbers.
        led = CostLedger()
        led.restore({"prompt_tokens": 5, "cache_read_tokens": 5})
        self.assertFalse(led.cache_read_unreported)
        self.assertFalse(led.cache_write_unreported)


class TestSessionsCLI(_Base):
    def _mk_saved(self, command="chat", model="m-1"):
        s = S.new_session(command, model=model,
                          messages=[{"role": "user", "content": "hi"},
                                    {"role": "assistant", "content": "yo"}])
        S.save(s)
        return s

    def test_ls_empty(self):
        rc, out, err = _capture(cli.main, ["sessions", "ls"])
        self.assertEqual(rc, 0)
        self.assertIn("no saved sessions", err)

    def test_ls_lists(self):
        s = self._mk_saved()
        rc, out, err = _capture(cli.main, ["sessions", "ls"])
        self.assertEqual(rc, 0)
        self.assertIn(s.id, out)
        self.assertIn("[chat]", out)
        self.assertIn("m-1", out)

    def test_show(self):
        s = self._mk_saved()
        rc, out, err = _capture(cli.main, ["sessions", "show", s.id])
        self.assertEqual(rc, 0)
        self.assertIn(s.id, out)
        self.assertIn("messages: 2", out)

    def test_show_bounds_a_large_usage_trace(self):
        # #99: `sessions show` prints `usage` as a one-line repr, and `api_calls` can
        # hold 250 rows -- roughly 30KB on ONE line, drowning every scalar beside it.
        # The rows stay in the JSON for jq; this surface reports their count.
        s = self._mk_saved()
        s.usage = {
            "total": 1.5, "prompt_tokens": 900, "turns": 2,
            "api_calls_total": 300,
            "api_calls": [{"n": i, "prompt_tokens": 100} for i in range(1, 251)],
            "context_events": [{"kind": "compaction", "after_n": 4}],
            # #101: `tools` (#82) and `buckets` are DICTS, and the old filter excluded
            # lists only -- so `tools` was already being dumped inline here and this
            # fixture, carrying neither key, was hiding it. Both are present now.
            "tools": {f"tool_{i}": {"seconds": 1.0, "calls": 3} for i in range(40)},
            # #117: more than one bucket -- `compaction` plus the subagent rails, each
            # of which renders its own row. A single-bucket fixture cannot tell a
            # per-name loop apart from one that prints whatever it finds first.
            "buckets": {"compaction": {"calls": 2, "cost": 0.0031,
                                       "prompt_tokens": 91200,
                                       "completion_tokens": 400,
                                       "seconds": 3.2, "unpriced": False},
                        "review": {"calls": 3, "cost": 0.0090,
                                   "prompt_tokens": 12000,
                                   "completion_tokens": 1800,
                                   "seconds": 8.1, "unpriced": False},
                        "scout": {"calls": 4, "cost": 0.0038,
                                  "prompt_tokens": 6200, "completion_tokens": 900,
                                  "seconds": 5.0, "unpriced": False}},
        }
        S.save(s)
        rc, out, err = _capture(cli.main, ["sessions", "show", s.id])
        self.assertEqual(rc, 0)
        usage_line = next(ln for ln in out.splitlines() if ln.startswith("usage:"))
        self.assertLess(len(usage_line), 200, "the usage line dumped the whole trace")
        self.assertIn("'prompt_tokens': 900", usage_line)
        self.assertIn("'api_calls_total': 300", usage_line)
        # the nested maps are summarized below the line, never inside it
        self.assertNotIn("tool_0", usage_line)
        self.assertNotIn("compaction", usage_line)
        self.assertIn("  buckets:", out.split("\n"))
        self.assertIn("    compaction: $0.0031 over 2 call(s)", out.split("\n"))
        self.assertIn("    review: $0.0090 over 3 call(s)", out.split("\n"))
        self.assertIn("    scout: $0.0038 over 4 call(s)", out.split("\n"))
        self.assertIn("  tools: 40 entries", out)
        self.assertNotIn("'n': 7", usage_line)
        self.assertIn("  api_calls: 250 row(s)", out)
        self.assertIn("  context_events: 1 row(s)", out)

    def test_show_survives_a_hand_edited_bucket_row(self):
        # This command exists to inspect a suspect session file, so it has to survive
        # one. The first cut read the cost through a bare `float()`, which turned a
        # junk value into an uncaught ValueError mid-output -- after `id:` and `usage:`
        # had already printed. `CostLedger.restore` reads the same field tolerantly.
        s = self._mk_saved()
        s.usage = {"total": 0.1, "buckets": {
            "compaction": {"calls": "two", "cost": "oops"},
            "broken": "not a dict",
            "unpriced_one": {"calls": 1, "cost": 0.0, "unpriced": True},
        }}
        S.save(s)
        rc, out, err = _capture(cli.main, ["sessions", "show", s.id])
        self.assertEqual(rc, 0)
        self.assertIn("    compaction: $0.0000 over 0 call(s)", out.split("\n"))
        self.assertIn("    broken: $0.0000 over 0 call(s)", out.split("\n"))
        # an unpriced bucket must not render a measured-looking zero
        self.assertIn("    unpriced_one: (unpriced) over 1 call(s)", out.split("\n"))
        self.assertIn("messages: 2", out)  # ...and the rest of the page still printed

    def test_show_missing(self):
        rc, out, err = _capture(cli.main, ["sessions", "show", "nope"])
        self.assertEqual(rc, 1)

    def test_rm(self):
        s = self._mk_saved()
        rc, out, err = _capture(cli.main, ["sessions", "rm", s.id])
        self.assertEqual(rc, 0)
        self.assertIsNone(S.most_recent("chat"))
        rc, out, err = _capture(cli.main, ["sessions", "rm", s.id])
        self.assertEqual(rc, 1)                          # already gone

    def test_bare_sessions_prints_help(self):
        rc, out, err = _capture(cli.main, ["sessions"])
        self.assertEqual(rc, 2)
        self.assertIn("ACTION", err)


if __name__ == "__main__":
    unittest.main()
