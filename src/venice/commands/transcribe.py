"""Speech-to-text using the supported Venice multipart transcription endpoint."""
from __future__ import annotations

import json
import re
import sys
import uuid
from pathlib import Path

from .. import _numeric, _response_meta, auth, userconfig
from ..client import VeniceAPIError, VeniceClient, build_client_from_auth
from . import _models, _shared

_DEFAULT = "nvidia/parakeet-tdt-0.6b-v3"
# Bound local memory use; the server can impose a lower upload limit.
_MAX_BYTES = 25 * 1024 * 1024
_FORMATS = {
    ".wav": "audio/wav", ".wave": "audio/wav", ".flac": "audio/flac",
    ".m4a": "audio/mp4", ".mp4": "audio/mp4", ".aac": "audio/aac",
    ".mp3": "audio/mpeg", ".ogg": "audio/ogg", ".oga": "audio/ogg",
    ".webm": "audio/webm",
}


def register(subparsers):
    p = subparsers.add_parser("transcribe", help="Transcribe a local audio file.")
    p.add_argument("file", type=Path)
    p.add_argument("--model", "-m", default=None, help=f"ASR model ID (default: {_DEFAULT}).")
    p.add_argument("--timestamps", action="store_true", help="Request timing data (JSON).")
    p.add_argument("--language", "-l", help="ISO 639-1 language hint.")
    p.add_argument("--format", choices=("json", "text"),
                   help="Response format (text by default; JSON with timestamps).")
    p.add_argument("--json", action="store_true", help="Return full JSON response.")
    p.add_argument("--output", "-o", type=Path)
    p.add_argument("--yes", "-y", action="store_true", default=None)
    p.add_argument("--dry-run", action="store_true", help="Do not send a paid request.")
    p.add_argument("--max-spend", type=_numeric.non_negative_float,
                   help="Fails closed: no pre-call STT quote is available.")
    _shared.add_balance_flag(p)
    p.set_defaults(handler=_run)


def _upload(path):
    suffix = path.suffix.lower()
    mime = _FORMATS.get(suffix)
    if not mime or not path.is_file():
        raise ValueError("expected a supported local audio file")
    if not 0 < path.stat().st_size <= _MAX_BYTES:
        raise ValueError("audio file must be nonempty and at most 25 MiB")
    with path.open("rb") as handle:
        data = handle.read(_MAX_BYTES + 1)
    if not 0 < len(data) <= _MAX_BYTES:
        raise ValueError("audio file must be nonempty and at most 25 MiB")
    sniffed = _shared._sniff_media_mime(data[:64], "audio")
    if data.startswith(b"\x1aE\xdf\xa3"):
        sniffed = "audio/webm"
    if sniffed != mime:
        raise ValueError("audio file content does not match its supported format")
    return "audio" + suffix, mime, data


def _multipart(fields, upload):
    boundary = uuid.uuid4().hex
    filename, mime, audio = upload
    parts = [
        (f'--{boundary}\r\nContent-Disposition: form-data; name="{name}"\r\n\r\n'
         f'{value}\r\n').encode("utf-8")
        for name, value in fields.items()
    ]
    parts.extend([
        (f'--{boundary}\r\nContent-Disposition: form-data; name="file"; '
         f'filename="{filename}"\r\nContent-Type: {mime}\r\n\r\n').encode("ascii"),
        audio, f"\r\n--{boundary}--\r\n".encode("ascii"),
    ])
    return f"multipart/form-data; boundary={boundary}", b"".join(parts)


def _run(args):
    userconfig.apply_defaults(args, "transcribe")
    userconfig.apply_literals(args, model=_DEFAULT)
    fmt = args.format or ("json" if args.json or args.timestamps else "text")
    try:
        if fmt == "text" and (args.json or args.timestamps):
            raise ValueError("--timestamps/--json require JSON format")
        if args.language and not re.fullmatch("[A-Za-z]{2}", args.language):
            raise ValueError("--language must be a two-letter ISO 639-1 code")
        upload = _upload(args.file)
    except (OSError, ValueError) as exc:
        print(f"transcribe: {exc}", file=sys.stderr)
        return 2
    try:
        client = build_client_from_auth()
    except auth.AuthError as exc:
        print(str(exc), file=sys.stderr)
        return 2
    catalog = _models.catalog(client, "asr")
    if catalog is None:
        print("transcribe: cannot verify ASR model catalog", file=sys.stderr)
        return 2
    model, rc = _models.resolve_model(args.model, catalog, label="transcribe", noun="ASR model")
    if rc is not None:
        return rc
    _shared.print_estimate(None, "no transcription quote available")
    _shared.print_balance_and_remaining(client, None, show=not args.no_balance)
    if args.dry_run:
        return 0
    if _shared.over_budget(None, args.max_spend):
        print("transcribe: unknown cost; cannot honor --max-spend", file=sys.stderr)
        return 1
    rc = _shared.confirm_or_exit(args.yes)
    if rc is not None:
        return rc
    fields = {"model": model, "response_format": fmt,
              "timestamps": "true" if args.timestamps else "false"}
    if args.language:
        fields["language"] = args.language.lower()
    try:
        status, ctype, raw = client.request("POST", "/audio/transcriptions",
                                            multipart=_multipart(fields, upload))
        if fmt == "json":
            doc = VeniceClient._decode_json(status, "/audio/transcriptions", ctype, raw)
            if not isinstance(doc, dict) or not isinstance(doc.get("text"), str):
                raise ValueError("invalid transcription JSON: missing text")
            output = json.dumps(_response_meta.attach(doc, client.last_meta),
                                indent=2, allow_nan=False)
        else:
            if ctype.split(";", 1)[0].strip().lower() != "text/plain":
                raise ValueError("expected a text/plain transcription response")
            output = raw.decode("utf-8")
    except VeniceAPIError as exc:
        print(f"transcribe: {exc}", file=sys.stderr)
        return _shared.status_to_exit(exc)
    except (ValueError, UnicodeError) as exc:
        print(f"transcribe: {exc}", file=sys.stderr)
        return 5
    if args.output:
        try:
            path = _shared.resolve_output(args.output, "transcript." + ("json" if fmt == "json" else "txt"))
            path.write_text(output + "\n", encoding="utf-8")
        except OSError as exc:
            print(f"transcribe: could not write output: {exc}", file=sys.stderr)
            return 2
    else:
        print(output)
    return 0
