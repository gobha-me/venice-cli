"""Transport-independent lifecycle and bounded response decoding for API traces."""
from __future__ import annotations

import datetime
import json
import os
import sys
import threading
import time

from . import _trace_api

_UNSET = object()
_cli_path = _UNSET
MAX_TRACE_BODY = 2 * 1024 * 1024


def configure(path, ephemeral=False):
    global _cli_path
    previous = _cli_path
    _cli_path = None if ephemeral else (path or os.environ.get("VENICE_TRACE_API") or None)
    return previous


def reset(previous):
    global _cli_path
    _cli_path = previous


def path_for_client():
    if _cli_path is _UNSET:
        return os.environ.get("VENICE_TRACE_API") or None
    return _cli_path


def decode(raw, ctype):
    if raw is None or len(raw) > MAX_TRACE_BODY:
        return None
    mime = (ctype or "").split(";", 1)[0].strip().lower()
    if mime == "application/json" or mime.endswith("+json"):
        try:
            return json.loads(raw.decode("utf-8"))
        except (ValueError, UnicodeError):
            return None
    if mime == "text/event-stream":
        events, pending = [], []
        for line in raw.splitlines() + [b""]:
            if line.startswith(b"data:"):
                pending.append(line[5:].lstrip(b" "))
            elif not line and pending:
                frame = b"\n".join(pending)
                pending.clear()
                if frame == b"[DONE]":
                    continue
                try:
                    events.append(json.loads(frame.decode("utf-8")))
                except (ValueError, UnicodeError):
                    continue
        return events
    if mime == "text/plain":
        try:
            return raw.decode("utf-8")
        except UnicodeError:
            return None
    return None  # Binary and unknown content types are metadata only.


def usage_and_finish(payload):
    usage = finish = None
    for row in payload if isinstance(payload, list) else [payload]:
        if not isinstance(row, dict):
            continue
        if isinstance(row.get("response"), dict):
            row = row["response"]
        if isinstance(row.get("usage"), dict):
            usage = row["usage"]
        if isinstance(row.get("status"), str):
            finish = row["status"]
        choices = row.get("choices")
        if isinstance(choices, list):
            for choice in choices:
                if isinstance(choice, dict) and choice.get("finish_reason") is not None:
                    finish = choice["finish_reason"]
    return usage, finish


def _stream_payload(events):
    """Keep SSE structure, but do not persist unredactable partial credentials."""
    text = []
    for index, event in enumerate(events):
        if not isinstance(event, dict):
            continue
        kind = event.get("type")
        if (isinstance(kind, str) and kind.startswith("response.")
                and kind not in {"response.completed", "response.failed",
                                 "response.incomplete", "response.cancelled"}):
            delta = event.get("delta")
            if kind == "response.output_text.delta" and isinstance(delta, str):
                text.append(delta)
            # Credentials and signed URLs may span many provider deltas.
            # Preserve event metadata, never the raw fragment.
            events[index] = {key: value for key, value in event.items()
                             if key in {"type", "sequence_number", "output_index", "content_index"}}
        choices = event.get("choices")
        if isinstance(choices, list):
            for choice in choices:
                if not isinstance(choice, dict) or not isinstance(choice.get("delta"), dict):
                    continue
                delta = choice["delta"]
                if isinstance(delta.get("content"), str):
                    text.append(delta["content"])
                choice["delta"] = ({"role": delta["role"]}
                                   if isinstance(delta.get("role"), str) else {})
    return "".join(text)


class Call:
    def __init__(self, path, key, method, endpoint, request):
        self.path, self.key = path, key
        self.started = time.monotonic()
        self.timestamp = datetime.datetime.now(datetime.timezone.utc).isoformat()
        self.method, self.endpoint, self.request = method, endpoint, request
        self._lock = threading.Lock()
        self._finished = False

    def finish(self, status, headers, ctype, raw, error=None, omitted=False):
        with self._lock:
            if self._finished or not self.path:
                return
            self._finished = True
        try:
            response = decode(raw, ctype)
            usage, finish = usage_and_finish(response)
            stream_text = None
            if isinstance(response, list) and (ctype or "").split(";", 1)[0].strip().lower() == "text/event-stream":
                stream_text = _stream_payload(response)
            _trace_api.append(self.path, {
                "timestamp": self.timestamp, "endpoint": self.endpoint,
                "method": self.method, "request": self.request, "status": status,
                "headers": headers, "response": response if status < 400 else None,
                "response_omitted": omitted or (raw is not None and response is None),
                "stream_text": stream_text, "usage": usage,
                "latency_ms": round((time.monotonic() - self.started) * 1000, 3),
                "finish_reason": finish,
                "error_body": response if status >= 400 and response is not None else error,
            }, self.key)
        except Exception:  # diagnostics must never turn a paid success into a retry
            print("venice: could not write private API trace", file=sys.stderr)
