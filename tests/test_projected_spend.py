"""#294: a capped code session prices each completion before dispatch."""
import concurrent.futures
import threading
import time
import unittest
from types import SimpleNamespace
from unittest import mock

from venice import _deadline
from venice.commands import _agent, _compact, _spend


def ledger(cap, *, pricing=None, mirror=None):
    result = _agent.CostLedger(max_spend=cap, mirror=mirror)
    result.bind_pricing(pricing or {"input": {"usd": 0}, "output": {"usd": 1000}})
    result.projected_spend = cap is not None
    return result


def fake_client():
    response = SimpleNamespace(
        usage={"prompt_tokens": 11, "completion_tokens": 3},
        choices=[SimpleNamespace(message=SimpleNamespace(content="done"))],
    )
    create = mock.Mock(return_value=response)
    return SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))


class TestProjectedSpend(unittest.TestCase):
    def test_unset_max_tokens_is_estimate_only(self):
        client = fake_client()
        allowed = ledger(40)
        _spend.completion(client, ledger=allowed, model="m", messages=[])
        self.assertNotIn("max_tokens", client.chat.completions.create.call_args.kwargs)
        self.assertAlmostEqual(allowed.billed_total(), .003)
        refused = ledger(1)
        with self.assertRaises(_spend.Refused):
            _spend.completion(client, ledger=refused, model="m", messages=[])
        self.assertEqual(client.chat.completions.create.call_count, 1)
        self.assertEqual(refused.billed_total(), 0)

    def test_input_projection_includes_tools_and_message_content(self):
        client = fake_client()
        cap = ledger(.0002, pricing={"input": {"usd": 1}, "output": {"usd": 0}})
        for request in (
            {"messages": [{"role": "user", "content": "x" * 300}]},
            {"messages": [], "tools": [{"description": "x" * 300}]},
        ):
            with self.subTest(request=request), self.assertRaises(_spend.Refused):
                _spend.completion(client, ledger=cap, model="m", max_tokens=1, **request)
        client.chat.completions.create.assert_not_called()

    def test_missing_pricing_fails_closed_only_when_projecting(self):
        client = fake_client()
        capped = _agent.CostLedger(max_spend=1)
        capped.projected_spend = True
        with self.assertRaises(_spend.Refused):
            _spend.completion(client, ledger=capped, model="m", messages=[])
        client.chat.completions.create.assert_not_called()
        capped.projected_spend = False
        _spend.completion(client, ledger=capped, model="m", messages=[])
        client.chat.completions.create.assert_called_once()

    def test_compaction_refusal_preserves_history_and_does_not_bill(self):
        client = fake_client()
        cap = ledger(.002)
        messages = [
            {"role": role, "content": str(i)}
            for i in range(6) for role in ("user", "assistant")
        ]
        original = messages[:]
        with self.assertRaises(_spend.Refused):
            _compact.compact_messages(
                client, "m", messages, keep_turns=1, ledger=cap,
                base_kwargs={"max_tokens": 3},
            )
        self.assertEqual(messages, original)
        client.chat.completions.create.assert_not_called()
        self.assertEqual(cap.billed_total(), 0)
        self.assertEqual(cap.context_events, [])

    def test_delegated_vision_uses_parent_cap_at_resolved_model_rate(self):
        parent = ledger(.0045, pricing={"input": {"usd": 0}, "output": {"usd": 1}})
        client = fake_client()
        models = [{"id": "vision", "model_spec": {
            "pricing": {"input": {"usd": 0}, "output": {"usd": 1000}},
        }}]

        def delegated(_client, *, _completion, **kwargs):
            response = _completion(client, models, model="vision", messages=[],
                                   max_tokens=3)
            return {"status": "ok", "content": response.choices[0].message.content}

        with mock.patch.object(_agent._mcp, "vision_tool", side_effect=delegated):
            tool, = _agent.builtin_tools(object(), only={"venice_vision"}, config={})
            runtime = _agent._ToolRuntime("author", models, parent)
            args = {"mode": "delegate", "image_url": "https://example.test/image.png"}
            self.assertEqual(tool.invoke(args, runtime=runtime)["status"], "ok")
            with self.assertRaises(_spend.Refused):
                tool.invoke(args, runtime=runtime)
        self.assertEqual(client.chat.completions.create.call_count, 1)
        self.assertAlmostEqual(parent.billed_total(), .003)
        self.assertEqual(parent.buckets["vision"]["calls"], 1)

    def test_unreported_response_usage_refuses_further_paid_calls(self):
        for usage in (None, {}, {"prompt_tokens": 11}, {"completion_tokens": 3}):
            with self.subTest(usage=usage):
                parent = ledger(.02)
                client = fake_client()
                client.chat.completions.create.return_value.usage = usage
                child = ledger(None, mirror=(parent, "scout"))
                _spend.completion(client, ledger=child, model="m", messages=[], max_tokens=3)
                with self.assertRaises(_spend.Refused):
                    _spend.completion(client, ledger=parent, model="m", messages=[], max_tokens=3)
                self.assertEqual(client.chat.completions.create.call_count, 1)

    def test_unknown_transport_bill_blocks_subsequent_completion(self):
        parent = ledger(.02)
        client = fake_client()
        client.chat.completions.create.side_effect = TimeoutError("response lost")
        with self.assertRaises(TimeoutError):
            _spend.completion(client, ledger=parent, model="m", messages=[], max_tokens=3)
        with self.assertRaises(_spend.Refused):
            _spend.completion(client, ledger=parent, model="m", messages=[], max_tokens=3)
        self.assertEqual(client.chat.completions.create.call_count, 1)

    def test_deadline_final_does_not_wait_for_in_flight_worker(self):
        parent = ledger(.02)
        client = fake_client()
        held = threading.Event()
        release = threading.Event()

        def worker():
            with parent._spend_lock:
                held.set()
                release.wait(timeout=2)

        thread = threading.Thread(target=worker)
        thread.start()
        try:
            self.assertTrue(held.wait(timeout=1))
            # Model finalization has only a tiny remaining grace. The call must
            # stop while the worker still holds the lock, not after it releases.
            with _deadline.session(time.monotonic(), .05), _deadline.finalizing():
                with self.assertRaises(_deadline.Stop):
                    _spend.completion(client, ledger=parent, model="m",
                                      messages=[], max_tokens=3)
                self.assertTrue(parent._spend_lock.locked())
            client.chat.completions.create.assert_not_called()
        finally:
            release.set()
            thread.join(timeout=3)
        self.assertFalse(thread.is_alive())

    def test_parallel_children_share_parent_gate_but_use_child_model_price(self):
        parent = ledger(.0045, pricing={"input": {"usd": 0}, "output": {"usd": 1}})
        client = fake_client()
        barrier = threading.Barrier(2)
        response = client.chat.completions.create.return_value

        def complete(**kwargs):
            self.assertTrue(parent._spend_lock.locked())
            return response

        client.chat.completions.create.side_effect = complete

        def attempt():
            child = ledger(None, mirror=(parent, "scout"))
            barrier.wait(timeout=5)
            try:
                _spend.completion(client, ledger=child, model="child",
                                  messages=[], max_tokens=3)
            except _spend.Refused:
                return False
            return True

        with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
            jobs = [pool.submit(attempt) for _ in range(2)]
            self.assertEqual(sorted(job.result(timeout=5) for job in jobs), [False, True])
        self.assertEqual(client.chat.completions.create.call_count, 1)
        self.assertAlmostEqual(parent.billed_total(), .003)
        self.assertEqual(parent.buckets["scout"]["calls"], 1)
        self.assertEqual(parent.total, 0)
