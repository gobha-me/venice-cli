"""Call Venice's documented OpenAI-format Responses endpoint."""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

from .. import _response_meta, auth
from ..client import VeniceAPIError, build_client_from_auth
from . import _agent, _models, _shared

_REASONING = ("none", "minimal", "low", "medium", "high", "xhigh", "max")


def register(subparsers):
    p = subparsers.add_parser("responses", help="Send a prompt via POST /responses.")
    p.add_argument("prompt")
    p.add_argument("--model", "-m")
    p.add_argument("--image", type=Path, action="append", default=[],
                   help="Attach a local image (repeatable).")
    p.add_argument("--reasoning-effort", choices=_REASONING)
    p.add_argument("--max-output-tokens", type=int)
    p.add_argument("--json", action="store_true", help="Print the full response object.")
    p.set_defaults(handler=_run)


def _text(doc):
    for item in doc.get("output") or []:
        if isinstance(item, dict) and item.get("type") == "message":
            for part in item.get("content") or []:
                if isinstance(part, dict) and part.get("type") == "output_text":
                    text = part.get("text")
                    if isinstance(text, str):
                        yield text


def _body(args, model, images):
    body = {"model": model, "input": args.prompt}
    if images:
        body["input"] = [{"type": "message", "role": "user", "content": [
            {"type": "input_text", "text": args.prompt},
            *({"type": "input_image", "image_url": image} for image in images),
        ]}]
    if args.reasoning_effort is not None:
        body["reasoning"] = {"effort": args.reasoning_effort}
    if args.max_output_tokens is not None:
        body["max_output_tokens"] = args.max_output_tokens
    return body


def _run(args):
    try:
        if args.max_output_tokens is not None and args.max_output_tokens <= 0:
            raise ValueError("--max-output-tokens must be positive")
        images = [_shared.load_user_image(path) for path in args.image]
    except (ValueError, _shared.MediaPathError) as exc:
        print(f"responses: {exc}", file=sys.stderr)
        return 2
    try:
        client = build_client_from_auth()
    except auth.AuthError as exc:
        print(str(exc), file=sys.stderr)
        return 2
    models = _models.catalog(client, "text")
    model, rc = _models.resolve_model(args.model, models, label="responses", noun="text model")
    if rc is not None:
        return rc
    if images and _models.supports_capability(models, model, "supportsVision") is not True:
        print("responses: selected model is not verified to support vision", file=sys.stderr)
        return 2
    body = _body(args, model, images)
    started = time.monotonic()
    try:
        doc = client.post_json("/responses", body)
        if not isinstance(doc, dict):
            raise ValueError("expected a response object")
        ledger = _agent.CostLedger(model_id=doc.get("model") or model, models=models)
        ledger.record(doc.get("usage"), seconds=time.monotonic() - started,
                      venice_meta=client.last_meta)
        if args.json:
            print(json.dumps(_response_meta.attach(doc, client.last_meta),
                             indent=2, allow_nan=False))
        else:
            print("".join(_text(doc)))
    except VeniceAPIError as exc:
        print(f"responses: {exc}", file=sys.stderr)
        return _shared.status_to_exit(exc)
    except (TypeError, ValueError) as exc:
        print(f"responses: invalid response: {exc}", file=sys.stderr)
        return 5
    print(f"responses: {ledger.summary(cache=True)}", file=sys.stderr)
    if doc.get("status") != "completed":
        print("responses: response did not complete", file=sys.stderr)
        return 5
    return 0
