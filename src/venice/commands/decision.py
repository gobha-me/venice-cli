"""Human-invoked access to Venice's beta typed decision endpoints."""
from __future__ import annotations

import json
import math
import re
import sys
from contextlib import redirect_stdout
from pathlib import Path

from .. import _numeric, _response_meta, auth
from ..client import VeniceAPIError, build_client_from_auth
from . import _shared

_MAX_REQUEST = 16 * 1024 * 1024  # aggregate client input bound; never read all of stdin
_MAX_IMAGE = 13_631_488
_MIMES = ("image/png", "image/jpeg", "image/jpg")
_BASE64 = re.compile(r"[A-Za-z0-9+/]+=*")
_DATA_IMAGE = re.compile(r"data:image/(?:png|jpeg|jpg);base64,[A-Za-z0-9+/]+=*")
_QUESTION_TYPES = ("noul", "choice", "score")
_PROBABILITY_TOLERANCE = 0.001


def register(subparsers):
    p = subparsers.add_parser("decision", help="Evaluate typed questions against JSON state (beta).")
    p.add_argument("request", help="JSON file, or - to read JSON from stdin.")
    p.add_argument("--system-one", action="store_true", help="Use the /systemone compatibility alias.")
    p.add_argument("--json", action="store_true",
                   help="Archive the validated vendor response, including any echoed input.")
    p.add_argument("--dry-run", action="store_true", help="Validate locally without credentials or network.")
    p.add_argument("--max-spend", type=_numeric.non_negative_float,
                   help="Fails closed: a pre-call bearer-auth quote is not available.")
    p.add_argument("--yes", "-y", action="store_true", help="Confirm the potentially paid request.")
    p.set_defaults(handler=_run)


def _unique_object(pairs):
    result = {}
    for name, value in pairs:
        if name in result:
            raise ValueError("duplicate JSON object key")
        result[name] = value
    return result


def _strict_json(raw):
    return json.loads(raw.decode("utf-8"), object_pairs_hook=_unique_object,
                      parse_constant=_numeric.reject_json_constant, parse_float=_numeric.finite_float)


def _read_request(source):
    if source == "-":
        raw = sys.stdin.buffer.read(_MAX_REQUEST + 1)
    else:
        path = Path(source)
        if not path.is_file():
            raise ValueError("expected a regular JSON request file")
        with path.open("rb") as handle:
            raw = handle.read(_MAX_REQUEST + 1)
    if len(raw) > _MAX_REQUEST:
        raise ValueError("request JSON exceeds the 16 MiB client limit")
    try:
        return _strict_json(raw)
    except UnicodeDecodeError:
        raise ValueError("request must be UTF-8 JSON") from None
    except json.JSONDecodeError as exc:
        raise ValueError(f"invalid JSON (line {exc.lineno}, column {exc.colno})") from None


def _is_state(value):
    return isinstance(value, dict) or (
        isinstance(value, (str, list)) and bool(value)
    )


def _encoded_value(value, pattern, limit):
    return isinstance(value, str) and 0 < len(value) <= limit and bool(pattern.fullmatch(value))


def _validate_body(body):
    if not isinstance(body, dict):
        raise ValueError("request must be a JSON object")
    if body.keys() - {"state", "model", "questions", "images", "assets"}:
        raise ValueError("request contains unsupported fields")
    if not _is_state(body.get("state")):
        raise ValueError("state must be an object, nonempty string, or nonempty array")
    if not isinstance(body.get("model"), str) or not body["model"].strip():
        raise ValueError("model must be a nonempty model ID")
    questions = body.get("questions")
    if not isinstance(questions, dict) or not questions:
        raise ValueError("questions must be a nonempty object")
    for index, question in enumerate(questions.values(), 1):
        label = f"questions entry {index}"
        if not isinstance(question, dict) or question.keys() - {"type", "instructions", "criteria"}:
            raise ValueError(f"{label} has an invalid shape")
        kind = question.get("type")
        if kind not in _QUESTION_TYPES or not _is_state(question.get("instructions")):
            raise ValueError(f"{label} requires a supported type and valid instructions")
        criteria = question.get("criteria")
        if kind == "noul":
            if "criteria" in question and (not isinstance(criteria, dict) or any(
                key in criteria and not isinstance(criteria[key], str) for key in ("true", "false")
            )):
                raise ValueError(f"{label} noul criteria must be an object with string true/false labels")
        elif kind == "choice":
            if not isinstance(criteria, dict) or not criteria or not all(
                value is None or isinstance(value, str) for value in criteria.values()
            ):
                raise ValueError(f"{label} choice criteria must be a nonempty map of options to strings or null")
        elif not isinstance(criteria, list) or len(criteria) < 2 or not all(
            isinstance(value, str) for value in criteria
        ):
            raise ValueError(f"{label} score criteria must contain at least two string levels")

    if "images" in body:
        images = body["images"]
        if not isinstance(images, list) or not 1 <= len(images) <= 4:
            raise ValueError("images must contain one to four inline PNG or JPEG values")
        for image in images:
            if _encoded_value(image, _DATA_IMAGE, _MAX_IMAGE):
                continue
            if (not isinstance(image, dict) or image.keys() != {"content_type", "base64"}
                    or image["content_type"] not in _MIMES
                    or not _encoded_value(image["base64"], _BASE64, _MAX_IMAGE)):
                raise ValueError("images must use inline PNG/JPEG base64, not URLs")
    if "assets" in body:
        # Swagger documents named assets as Jev-only. Refuse unknown models
        # rather than trying an unverified, potentially billable request.
        if body["model"] != "jev-latest":
            raise ValueError("assets require the documented jev-latest model")
        assets = body["assets"]
        if not isinstance(assets, dict):
            raise ValueError("assets must be an object")
        for asset in assets.values():
            if (not isinstance(asset, dict) or asset.keys() - {"data_base64", "format", "type"}
                    or asset.get("format") not in ("png", "jpg", "jpeg")
                    or asset.get("type", "image") != "image"
                    or not _encoded_value(asset.get("data_base64"), _BASE64, _MAX_REQUEST)):
                raise ValueError("assets must be named inline PNG/JPEG objects")


def _finite_nonnegative(value):
    if type(value) is int:
        return value >= 0
    return type(value) is float and math.isfinite(value) and value >= 0


def _probability(value):
    return _finite_nonnegative(value) and value <= 1


def _validate_answer(answer, question):
    if not isinstance(answer, dict) or not isinstance(answer.get("type"), str):
        raise ValueError("expected a typed answer object")
    kind = answer["type"]
    if kind not in _QUESTION_TYPES:
        # The vendor catch-all allows an unknown string type and extra fields.
        return
    if kind != question["type"]:
        raise ValueError("answer type differs from question type")
    if kind == "noul":
        if not _probability(answer.get("noul")):
            raise ValueError("invalid noul probability")
        return
    probabilities = answer.get("probabilities")
    if (not isinstance(probabilities, dict) or not probabilities
            or not all(_probability(value) for value in probabilities.values())
            or not _probability(answer.get("confidence"))):
        raise ValueError("invalid answer probabilities or confidence")
    if not math.isclose(math.fsum(probabilities.values()), 1.0, rel_tol=0.0, abs_tol=_PROBABILITY_TOLERANCE):
        raise ValueError("answer probabilities do not sum to one")
    if kind == "choice":
        choice = answer.get("choice")
        if probabilities.keys() != question["criteria"].keys():
            raise ValueError("answer probabilities do not match requested choice options")
        if (not isinstance(choice, str) or choice not in probabilities
                or probabilities[choice] != max(probabilities.values())):
            raise ValueError("selected choice is not a highest-probability option")
    else:
        criteria = question["criteria"]
        expected_legend = {str(index): label for index, label in enumerate(criteria)}
        if probabilities.keys() != expected_legend.keys():
            raise ValueError("score probabilities do not match the submitted zero-based levels")
        if answer.get("legend") != expected_legend:
            raise ValueError("score legend does not match the submitted rubric labels")
        score, upper = answer.get("score"), len(criteria) - 1
        if not _finite_nonnegative(score) or score > upper:
            raise ValueError("score is outside the submitted rubric range")
        expected = math.fsum(index * probabilities[str(index)] for index in range(len(criteria)))
        if not math.isclose(score, expected, rel_tol=0.0, abs_tol=upper * _PROBABILITY_TOLERANCE):
            raise ValueError("score does not match its probability-weighted rubric levels")


def _validate_response(doc, questions):
    if not isinstance(doc, dict) or not isinstance(doc.get("model"), str):
        raise ValueError("expected a decision response object")
    answers = doc.get("answers")
    if not isinstance(answers, dict) or answers.keys() != questions.keys():
        raise ValueError("answer IDs do not match request question IDs")
    for name, question in questions.items():
        _validate_answer(answers[name], question)
    usage = doc.get("usage")
    if not isinstance(usage, dict) or any(
        type(usage.get(field)) is not int or usage[field] < 0
        for field in ("input_tokens", "output_tokens")
    ):
        raise ValueError("missing or invalid decision token usage")


def _summary(value):
    kind = value["type"]
    if kind == "noul":
        return str(value["noul"])
    if kind in ("choice", "score"):
        return f"{json.dumps(value[kind])} (confidence {value['confidence']})"
    return "no typed judgment"


def _run(args):
    endpoint = "/systemone" if args.system_one else "/decisions"
    try:
        body = _read_request(args.request)
        _validate_body(body)
    except (OSError, ValueError, RecursionError) as exc:
        detail = str(exc) if isinstance(exc, ValueError) else "could not read or decode request"
        print(f"decision: {detail}", file=sys.stderr)
        return 2
    if args.dry_run:
        summary = {"dry_run": True, "endpoint": endpoint, "model": body["model"],
                   "questions": {name: q["type"] for name, q in body["questions"].items()},
                   "images": len(body.get("images", [])), "assets": len(body.get("assets", {}))}
        print(json.dumps(summary, indent=2 if args.json else None))
        return 0
    if _shared.over_budget(None, args.max_spend):
        print("decision: unknown cost; cannot honor --max-spend", file=sys.stderr)
        return 1
    _shared.print_estimate(None, "no decision quote available")
    with redirect_stdout(sys.stderr):
        rc = _shared.confirm_or_exit(args.yes)
    if rc is not None:
        return rc

    has_media = bool(body.get("images") or body.get("assets"))
    try:
        client = build_client_from_auth()
        _, _, raw = client.request("POST", endpoint, json_body=body)
        try:
            doc = _strict_json(raw)
        except (UnicodeDecodeError, json.JSONDecodeError):
            raise ValueError("expected a valid UTF-8 JSON response") from None
        except (ValueError, RecursionError):
            if not has_media:
                raise
            raise ValueError("expected a valid UTF-8 JSON response") from None
        _validate_response(doc, body["questions"])
        output = (json.dumps(_response_meta.attach(doc, client.last_meta), indent=2, allow_nan=False)
                  if args.json else "\n".join(
                      f"{name if name.isprintable() else json.dumps(name)}: {_summary(doc['answers'][name])}"
                      for name in body["questions"]
                  ))
    except auth.AuthError as exc:
        print(str(exc), file=sys.stderr)
        return 2
    except VeniceAPIError as exc:
        print(f"decision: {exc}", file=sys.stderr)
        return 5 if 200 <= exc.status < 300 else _shared.status_to_exit(exc)
    except (ValueError, RecursionError) as exc:
        print(f"decision: invalid response: {exc}", file=sys.stderr)
        return 5
    print(output)
    if not has_media:
        usage = doc["usage"]
        print(f"decision: tokens input={usage['input_tokens']} output={usage['output_tokens']}",
              file=sys.stderr)
    return 0
