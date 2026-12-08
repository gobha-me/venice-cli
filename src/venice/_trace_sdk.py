"""SDK hooks record each HTTP attempt without pre-reading a streaming response."""
from __future__ import annotations

import sys
from urllib.parse import parse_qs, urlsplit

from . import _trace_http

_CALL = "venice_trace_call"


def _request_hook(client, request):
    try:
        request.extensions.pop(_CALL, None)
        target = urlsplit(str(request.url))
        base = urlsplit(client.base_url)
        if (target.scheme, target.hostname, target.port) != (
                base.scheme, base.hostname, base.port):
            return  # Never trace an alternate or redirected external origin.
        prefix = base.path.rstrip("/")
        if prefix and not target.path.startswith(prefix + "/"):
            return
        endpoint = target.path[len(prefix):] or "/"
        try:
            body = _trace_http.decode(request.content, request.headers.get("content-type", ""))
        except Exception:
            body = None
        request.extensions[_CALL] = _trace_http.Call(
            client.trace_path, client.api_key, request.method, endpoint,
            {"body": body, "params": parse_qs(target.query) or None})
    except Exception:
        print("venice: could not prepare API trace", file=sys.stderr)


def _response_hook(client, response):
    call = response.request.extensions.get(_CALL)
    if call is None:
        return
    status, meta = response.status_code, client.last_meta
    ctype = response.headers.get("content-type", "")
    try:
        if response.is_stream_consumed:
            call.finish(status, meta, ctype, response.content)
            return

        original_iter, original_close = response.iter_bytes, response.close
        buffer = bytearray()
        state = {"iterating": False, "omitted": False}

        def finish(error=None):
            call.finish(status, meta, ctype,
                        None if state["omitted"] else bytes(buffer),
                        error, omitted=state["omitted"])

        def iter_bytes(*args, **kwargs):
            state["iterating"] = True
            try:
                for chunk in original_iter(*args, **kwargs):
                    if not state["omitted"]:
                        if len(buffer) + len(chunk) > _trace_http.MAX_TRACE_BODY:
                            state["omitted"] = True
                            buffer.clear()
                        else:
                            buffer.extend(chunk)
                    yield chunk
            except BaseException as exc:
                finish(type(exc).__name__)
                raise
            finally:
                state["iterating"] = False
                finish()

        def close():
            try:
                return original_close()
            finally:
                # HTTPX closes the raw stream *inside* iter_bytes on EOF.
                # The iterator itself records after the final decoded chunk.
                if not state["iterating"]:
                    finish()

        response.iter_bytes = iter_bytes
        response.close = close
    except Exception:
        call.finish(status, meta, ctype, None, "response trace unavailable", omitted=True)


def hooks(client):
    return (lambda request: _request_hook(client, request),
            lambda response: _response_hook(client, response))


def wrap_send(http_client):
    original_send = http_client.send

    def send(request, *args, **kwargs):
        try:
            return original_send(request, *args, **kwargs)
        except BaseException as exc:
            call = request.extensions.get(_CALL)
            if call is not None:
                call.finish(0, None, "", None, type(exc).__name__)
            raise

    http_client.send = send
