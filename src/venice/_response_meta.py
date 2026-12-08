"""Allowlisted public Venice response metadata (not request headers)."""
from __future__ import annotations

import json
import sys
from contextvars import ContextVar

from . import _numeric, _redact

_TEXT = (
    "x-request-id", "x-inference-request-id", "cf-ray", "x-venice-version",
    "x-venice-deprecated-replacement", "x-venice-model-deprecation-warning",
    "x-venice-responses-lane",
)
_LIMITS = tuple(
    f"x-ratelimit-{field}-{unit}"
    for field in ("limit", "remaining", "reset")
    for unit in ("requests", "tokens")
)
_BALANCES = ("x-venice-balance-diem", "x-venice-balance-usd")
_DEPRECATED = "x-venice-deprecated"
_show: ContextVar = ContextVar("venice_show_headers", default=False)
_sdk_meta: ContextVar = ContextVar("venice_sdk_response_meta", default=None)


def capture(headers, key: str) -> dict:
    """Parse known fields independently; absent or unreadable values are null."""
    def read(name):
        value = headers.get(name) if headers is not None else None
        if not isinstance(value, str):
            return None
        value = value.strip()
        if not value or len(value) > 2048 or not value.isprintable():
            return None
        return _redact.redact_text(value, key)

    meta = {name: read(name) for name in _TEXT}
    for name in _LIMITS:
        value = read(name)
        try:
            number = int(value)
            meta[name] = number if number >= 0 else None
        except (TypeError, ValueError):
            meta[name] = None
    for name in _BALANCES:
        try:
            meta[name] = _numeric.finite_float(read(name))
        except ValueError:
            meta[name] = None
    flag = (read(_DEPRECATED) or "").lower()
    meta[_DEPRECATED] = {"true": True, "false": False}.get(flag)
    replacement = meta["x-venice-deprecated-replacement"]
    warning = meta["x-venice-model-deprecation-warning"]
    if meta[_DEPRECATED] or replacement or warning:
        detail = f"; replacement: {replacement}" if replacement else ""
        print(f"venice: warning: deprecated model{detail}", file=sys.stderr)
    if _show.get():
        print("venice-meta: " + json.dumps(meta, sort_keys=True), file=sys.stderr)
    return meta


def sdk_meta():
    return _sdk_meta.get()


def clear_sdk_meta(client=None):
    _sdk_meta.set(None)
    if client is not None:
        client.last_meta = None


def capture_sdk(response, client):
    meta = capture(response.headers, client.api_key)
    client.last_meta = meta
    _sdk_meta.set(meta)


def take_sdk_meta():
    meta = sdk_meta()
    clear_sdk_meta()
    return meta


def attach(doc, meta):
    return {**doc, "venice_meta": meta} if isinstance(meta, dict) else doc


def attach_usage(doc, usage):
    rows = (usage or {}).get("api_calls", [])
    return attach(doc, rows[-1].get("venice_meta")) if rows else doc
