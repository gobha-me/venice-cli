"""Private, opt-in API tracing primitives. Never resolve or read credentials."""
from __future__ import annotations

import json
import math
import os
import re
import stat
from pathlib import Path
from urllib.parse import urlsplit

from . import _redact

_REDACTED = "[REDACTED]"
_MEDIA = "[REDACTED_MEDIA]"
_SECRET_NAMES = ("authorization", "cookie", "apikey", "password", "passwd",
                 "secret", "token", "credential", "privatekey")
_SECRET_SUFFIXES = _SECRET_NAMES + ("credentials", "secrets", "key")
_URL_FIELDS = {"downloadurl", "uploadurl", "signedurl", "presignedurl"}
_SECRET_LABEL = re.compile(
    r"(?i)\b(?:api[ _-]?key|access[ _-]?token|refresh[ _-]?token|"
    r"password|passwd|client[ _-]?secret|authorization|cookie|secret|token|credential)"
    r"[\"']?"
    r'\s*[:=]\s*(?:"[^"]*"|\'[^\']*\'|[^\s,;]+)'
)
_AUTH = re.compile(r"(?i)\b(?:Bearer|Basic)\s+[A-Za-z0-9._~+/=-]+")
_TOKEN = re.compile(r"\b(?:sk-[A-Za-z0-9_-]{8,}|gh[pousr]_[A-Za-z0-9_]{8,}|"
                    r"github_pat_[A-Za-z0-9_]{8,}|xox[baprs]-[A-Za-z0-9-]{8,})")
_PRIVATE_KEY = re.compile(r"-----BEGIN [^\n]*PRIVATE KEY-----.*?"
                          r"(?:-----END [^\n]*PRIVATE KEY-----|$)", re.DOTALL)
_URL = re.compile(r"[a-z][a-z0-9+.-]*://[^\s<>\"']+", re.IGNORECASE)
_DATA = re.compile(r"data:[^\s<>\"']+", re.IGNORECASE)
_BASE64 = re.compile(r"[A-Za-z0-9+/=_-]{128,}")


def _name(value):
    return re.sub(r"[^a-z0-9]", "", str(value).lower())


def _sensitive(name):
    normalized = _name(name)
    return (normalized.endswith(_SECRET_SUFFIXES) or normalized in _URL_FIELDS
            or any(part in normalized for part in ("authorization", "apikey", "password",
                   "passwd", "secret", "privatekey", "credential", "accesstoken",
                   "refreshtoken", "sessiontoken", "authheader"))
            or normalized in {"auth", "databaseurl", "redisurl"})


def _safe_url(match):
    try:
        parts = urlsplit(match.group())
        if parts.query or parts.fragment or parts.username or parts.password:
            return "[REDACTED_URL]"
    except ValueError:
        return "[REDACTED_URL]"
    return match.group()


def _text(value, known):
    value = _redact.redact_text(value, *known)
    value = _PRIVATE_KEY.sub(_REDACTED, value)
    value = _AUTH.sub(_REDACTED, value)
    value = _SECRET_LABEL.sub(_REDACTED, value)
    value = _TOKEN.sub(_REDACTED, value)
    value = _DATA.sub(_MEDIA, value)
    value = _URL.sub(_safe_url, value)
    return _BASE64.sub(_MEDIA, value)


def _clean(value, known, depth=0):
    if depth > 24:
        return "[OMITTED_NESTING]"
    if isinstance(value, dict):
        result = {}
        for name, item in value.items():
            safe_name = _text(str(name), known)
            if _sensitive(name):
                result[safe_name] = _REDACTED
            elif _name(name) in {"images", "b64json", "base64"}:
                result[safe_name] = _MEDIA
            else:
                result[safe_name] = _clean(item, known, depth + 1)
        return result
    if isinstance(value, (list, tuple)):
        return [_clean(item, known, depth + 1) for item in value]
    if isinstance(value, str):
        # Tool-call arguments and some API error fields are JSON encoded inside
        # strings. Apply the same structural redaction before recording them.
        if value.lstrip().startswith(("{", "[")):
            try:
                embedded = json.loads(value)
            except (ValueError, RecursionError):
                pass
            else:
                if isinstance(embedded, (dict, list)):
                    return json.dumps(_clean(embedded, known, depth + 1),
                                      ensure_ascii=True, allow_nan=False, separators=(",", ":"))
        return _text(value, known)
    if value is None or isinstance(value, bool):
        return value
    if isinstance(value, (int, float)):
        if str(value) in known:
            return _REDACTED
        return value if not isinstance(value, float) or math.isfinite(value) else None
    return "[OMITTED_VALUE]"


def redact(record, *keys):
    """Scrub loaded keys, secret-named values, credential syntax and signed URLs."""
    known = tuple(set(keys) | {
        value for name, value in os.environ.items()
        if _sensitive(name) and isinstance(value, str) and len(value) >= 4
    })
    return _clean(record, known)


def _protected(path):
    return (path.name in {"credentials", "secrets.json"} or
            (path.name == "key" and path.parent.name == ".venice"))


def append(path, record, api_key):
    """Append a whole private JSON line, serialized across threads/processes."""
    import fcntl

    path = Path(path).expanduser()
    if _protected(path) or _protected(path.resolve()):
        raise OSError("refusing protected trace destination")
    payload = (json.dumps(redact(record, api_key), ensure_ascii=True,
                          allow_nan=False, separators=(",", ":")) + "\n").encode("utf-8")
    flags = os.O_WRONLY | os.O_CREAT | os.O_APPEND | os.O_NOFOLLOW | os.O_NONBLOCK
    fd = os.open(path, flags, 0o600)
    try:
        info = os.fstat(fd)
        if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1 or info.st_uid != os.getuid():
            raise OSError("trace destination is not a private regular file")
        os.fchmod(fd, 0o600)
        fcntl.flock(fd, fcntl.LOCK_EX)
        pending = memoryview(payload)
        while pending:
            written = os.write(fd, pending)
            if not written:
                raise OSError("trace write failed")
            pending = pending[written:]
    finally:
        os.close(fd)
