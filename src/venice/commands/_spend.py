"""Projected chat-completion spend gate for capped one-shot code sessions."""
from __future__ import annotations

import contextlib
import json
import time

from .. import _deadline


# Estimation only: never add this to the outgoing request. Without a provider
# quote or tokenizer, the gate is conservative but cannot guarantee the bill.
DEFAULT_OUTPUT_BOUND = 32768
REASON = "session-max-spend"


class Refused(Exception):
    """A locally refused completion (no request was sent)."""


def owner(ledger):
    if ledger is None:
        return None
    # Rail ledgers price their own model, but bank their actual usage into
    # the parent. Use the same cap and lock for all sibling calls.
    mirror = getattr(ledger, "_mirror", None)
    owner = mirror[0] if mirror is not None else ledger
    return owner if getattr(owner, "projected_spend", False) is True else None


@contextlib.contextmanager
def _deadline_lock(lock):
    # A finalization turn may contend with a worker the deadline path has
    # stopped waiting for. Poll rather than wait past its finalization grace.
    while True:
        _deadline.check()
        if lock.acquire(timeout=0.05):
            break
    try:
        _deadline.check()
        yield
    finally:
        lock.release()


@contextlib.contextmanager
def _guard(ledger, kwargs):
    cap_owner = owner(ledger)
    if cap_owner is None:
        yield
        return
    # Hold through usage recording, not just the check. Concurrent rails
    # otherwise each see the same remaining money and can both spend it.
    with _deadline_lock(cap_owner._spend_lock):
        if cap_owner._spend_uncertain:
            raise Refused("prior completion usage is unknown; refusing further --session-max-spend calls")
        if ledger.invalid_pricing or ledger._in is None or ledger._out is None:
            raise Refused("unknown or invalid model pricing for --session-max-spend")
        # Count serialized UTF-8 bytes (one estimated token per byte), including
        # tool schemas and message framing; assume no cache discount. A cache
        # write may cost more than plain list input, so reserve the higher rate.
        prompt = len(json.dumps({
            "messages": kwargs.get("messages", []),
            "tools": kwargs.get("tools", []),
        }, ensure_ascii=False, default=str).encode("utf-8"))
        output = kwargs.get("max_tokens")
        if output is None:
            output = DEFAULT_OUTPUT_BOUND
        if output < 1:
            raise Refused("invalid max_tokens for --session-max-spend projection")
        rate = max(ledger._in, ledger._cache_write or 0, ledger._cache_in or 0)
        projected = prompt * rate + output * ledger._out
        if cap_owner.billed_total() + projected > cap_owner.max_spend:
            raise Refused(
                "next completion would exceed --session-max-spend "
                f"(${cap_owner.billed_total():.6f} billed + ${projected:.6f} projected)"
            )
        yield


def completion(oai, *, ledger=None, bucket=None, **kwargs):
    """Gate a completion and record its returned usage as one accounting step."""
    with _guard(ledger, kwargs):
        started = time.monotonic()
        cap_owner = owner(ledger)
        if cap_owner is not None:
            with_options = getattr(oai, "with_options", None)
            if callable(with_options):
                oai = with_options(max_retries=0)
        try:
            resp = _deadline.completion(oai, **kwargs)
            cost = 0.0
            if ledger is not None:
                cost = ledger.record(
                    getattr(resp, "usage", None),
                    seconds=time.monotonic() - started, bucket=bucket,
                )
            return resp, cost
        except BaseException:
            # A failed/interrupted transport may have reached the provider,
            # or accounting may itself have failed. Without a response bill
            # we cannot safely buy another turn.
            if cap_owner is not None:
                cap_owner._spend_uncertain = True
            raise
