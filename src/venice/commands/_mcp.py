"""MCP tool implementations for `venice mcp-serve` (issue #14, Direction A of #16).

Import-clean by design: this module must NOT import `mcp` (or `openai`) at module
scope, so `venice --help` and the base, stdlib-only install keep working, and the
tests here run on Python 3.9 where the `mcp` SDK cannot even be installed. The thin
MCPServer wiring lives in `venice.mcp_server`; everything with real logic lives here:
the lazy `import_mcp` probe, the spend gate, the output-dir resolver, and the
print-free `*_tool` functions the server delegates to.

CRITICAL invariant -- an MCP stdio server owns **stdout** for JSON-RPC framing, so
every function here is *print-free*: it composes the print-free client/command
primitives (`poll_retrieve`, `_build_body`, `_decode_images`, price lookups, ...),
writes any output file itself, and returns a structured dict. It never writes to
stdout and never raises to the host -- API/validation problems come back as
`{"status": "error", ...}`. (Reused helpers that write to *stderr* -- clamp/validate
warnings, progress ticks -- are fine; stderr is not the transport.)
"""
from __future__ import annotations

import contextvars
import os
import sys
import threading
from decimal import Decimal
from pathlib import Path
from types import SimpleNamespace
from typing import List, Optional

from .. import _deadline, _numeric, _redact
from ..client import VeniceAPIError
from . import (
    _audio, _browser, _index, _memory, _models, _openai, _queue, _shared,
    _video_jobs,
)
from . import bg_remove as _bg
from . import chat as _chat
from . import image as _image
from . import image_edit as _image_edit
from . import models as _models_cmd
from . import music as _music
from . import sfx as _sfx
from . import tts as _tts
from . import upscale as _upscale
from . import video as _video


# ---- lazy SDK probe (mirrors _openai.import_openai) --------------------------

def import_mcp(label: str):
    """Import the mcp SDK lazily. None (after printing a hint) if absent.

    `label` names the command in the hint (e.g. "mcp-serve"). The hint notes the
    Python >=3.10 floor because the `[mcp]` extra is gated to 3.10+.
    """
    try:
        import mcp
    except ImportError:
        print(
            f"venice {label} needs the mcp package (Python >=3.10): "
            'pip install "venice-cli[mcp]" (or: pip install mcp)',
            file=sys.stderr,
        )
        return None
    return mcp


# ---- spend gate --------------------------------------------------------------

DEFAULT_MCP_MAX_SPEND = 0.10  # USD: auto-approve ceiling for a single tool call


def resolve_max_spend(max_spend: Optional[float]) -> float:
    """Cap precedence: explicit arg -> $VENICE_MCP_MAX_SPEND -> DEFAULT."""
    if max_spend is not None:
        return _numeric.non_negative_float(max_spend)
    env = os.environ.get("VENICE_MCP_MAX_SPEND")
    if env:
        return _numeric.non_negative_float(env)
    return DEFAULT_MCP_MAX_SPEND


class MediaSpendCeiling:
    """Process-local, thread-safe reservation ledger for estimated media USD.

    Reserve immediately before a paid call is authorized; never refund an
    attempted call, since a failed response need not mean no charge occurred.
    """
    def __init__(self, cap: float, *, allow_unknown: bool = False):
        self.cap = Decimal(str(_numeric.non_negative_float(cap)))
        self.allow_unknown = allow_unknown
        self.spent = Decimal(0)
        self.lock = threading.Lock()

    def reserve(self, cost: Optional[float], label: str) -> Optional[dict]:
        with self.lock:
            if cost is None:
                if self.allow_unknown:
                    return None
                return _err(f"{label}: unknown price; cumulative media ceiling requires a quote")
            amount = Decimal(str(cost))
            if self.spent + amount > self.cap:
                return _err(
                    f"{label}: estimated cost ${amount:.4f} exceeds remaining "
                    f"cumulative media ceiling of ${self.cap - self.spent:.4f} "
                    f"(reserved ${self.spent:.4f} of ${self.cap:.4f})"
                )
            self.spent += amount
        return None


# Set only around a code-session media tool invocation; no global MCP policy
# changes, and each parallel invocation reserves against the same locked ledger.
_media_ceiling = contextvars.ContextVar("media_ceiling", default=None)


def check_spend(
    cost: Optional[float], *, confirm: bool, max_spend: Optional[float], label: str,
    hard_max_spend: Optional[float] = None,
    require_confirmation: bool = False,
) -> Optional[dict]:
    """Gate a paid call. None => proceed; dict => the host must re-call with confirm.

    Auto-approves a known cost that is <= the cap. Requires `confirm=true` when the
    cost is over the cap OR unknown (dynamic-priced upscale/bg-remove). Reuses
    `_shared.over_budget` for the comparison.
    """
    try:
        cap = resolve_max_spend(max_spend)
    except ValueError as e:
        return _err(f"{label}: invalid max_spend: {e}")
    if cost is not None:
        try:
            cost = _numeric.non_negative_float(cost)
        except ValueError as e:
            return _err(f"{label}: invalid estimated cost: {e}")
    if hard_max_spend is not None:
        try:
            hard_cap = _numeric.non_negative_float(hard_max_spend)
        except ValueError as e:
            return _err(f"{label}: invalid operator spend ceiling: {e}")
        if cost is not None and _shared.over_budget(cost, hard_cap):
            return _err(
                f"{label}: estimated cost ${cost:.4f} exceeds the operator's "
                f"hard per-call ceiling of ${hard_cap:.4f}"
            )
    if not confirm and (require_confirmation or cost is None or _shared.over_budget(cost, cap)):
        shown = f"${cost:.4f}" if cost is not None else "unknown"
        if require_confirmation:
            message = (
                f"{label}: estimated cost {shown}; the operator requires explicit "
                "confirmation for remote media. Re-call with confirm=true to proceed."
            )
        else:
            message = (
                f"{label}: estimated cost {shown} is over the auto-approve cap of "
                f"${cap:.4f} (or could not be estimated). Re-call with confirm=true "
                "to proceed, or raise the cap via the max_spend argument / "
                "VENICE_MCP_MAX_SPEND."
            )
        return {
            "status": "confirmation_required",
            "estimated_cost_usd": cost,
            "max_spend_usd": cap,
            "message": message,
        }
    ceiling = _media_ceiling.get()
    return ceiling.reserve(cost, label) if ceiling is not None else None


# ---- output + result helpers -------------------------------------------------

def resolve_output_dir(output_dir: Optional[str]) -> Path:
    """Where tools write files: arg -> $VENICE_MCP_OUTPUT_DIR -> cwd."""
    return Path(output_dir or os.environ.get("VENICE_MCP_OUTPUT_DIR") or os.getcwd())


def media_path_authority(path_authority=None) -> _shared.MediaPathAuthority:
    """Return the caller-bound authority or a fail-closed cwd authority."""
    return path_authority or _shared.MediaPathAuthority(os.getcwd())


def _model_media_path(path_authority, value, *, kind: str, max_bytes: int, label: str, client=None):
    try:
        return media_path_authority(path_authority).resolve(
            value, kind=kind, max_bytes=max_bytes
        )
    except _shared.MediaPathError as e:
        return _err(f"{label}: {e}", client=client)


def _write(path: Path, data: bytes) -> Optional[str]:
    """Write bytes to path (creating parents). Returns an error string, else None."""
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
    except OSError as e:
        return str(e)
    return None


def _err(message: str, *, client=None) -> dict:
    # The client already holds the effective key, including file-origin keys.
    # Never resolve auth here: many errors occur before authentication.
    return {"status": "error", "message": _redact.redact_text(message, getattr(client, "api_key", ""))}


# ---- async job handles (#62: background media renders) -----------------------

# Which retrieve/complete route family serves each queued media type. sfx and
# music share the audio queue; video has its own. `venice_job_status` /
# `venice_job_result` use this to route a bare (queue_id, type, model) handle.
_JOB_ROUTE = {"sfx": "audio", "music": "audio", "video": "video"}


def _job_handle(queue_id: str, *, type: str, model: str, quote_value) -> dict:
    """The opaque handle a `background=True` media call returns.

    The agent holds these fields and passes them back to `venice_job_status` /
    `venice_job_result`. The charge already landed at queue time, so fetching the
    result later is free.
    """
    handle = {
        "status": "queued",
        "queue_id": queue_id,
        "type": type,
        "model": model,
        "cost_estimate_usd": quote_value,
        "message": (
            "queued; keep working, then poll venice_job_status or fetch with "
            "venice_job_result using this queue_id, type, and model"
        ),
    }
    return handle


def _job_retry_hint(queue_id: str, *, type: str, model: str) -> str:
    """Return model-facing recovery guidance without exposing private URLs."""
    return (
        "retry venice_job_result with "
        f"queue_id={queue_id!r}, type={type!r}, and model={model!r}"
    )


def _interrupted_job(client, queue_id: str, *, type: str, model: str) -> dict:
    """Preserve the paid job's public recovery hint when polling is stopped."""
    result = _err(
        f"{type}: session stopping during retrieval; the job may still finish server-side; "
        f"{_job_retry_hint(queue_id, type=type, model=model)}",
        client=client,
    )
    result["interrupted_job"] = True
    return result


# ---- tools -------------------------------------------------------------------

def image_tool(
    client,
    prompt: str,
    *,
    model: str = _image.DEFAULT_IMAGE_MODEL,
    variants: int = _image.DEFAULT_VARIANTS,
    format: str = _image.DEFAULT_FORMAT,
    width: Optional[int] = None,
    height: Optional[int] = None,
    negative_prompt: Optional[str] = None,
    seed: Optional[int] = None,
    cfg_scale: Optional[float] = None,
    steps: Optional[int] = None,
    style_preset: Optional[str] = None,
    style_references: Optional[List[dict]] = None,
    aspect_ratio: Optional[str] = None,
    resolution: Optional[str] = None,
    embed_exif_metadata: Optional[bool] = None,
    lora_strength: Optional[int] = None,
    quality: Optional[str] = None,
    enable_web_search: Optional[bool] = None,
    disable_prompt_optimization_thinking: Optional[bool] = None,
    enhance_prompt: Optional[bool] = None,
    transparent_background: Optional[bool] = None,
    safe_mode: bool = True,
    hide_watermark: bool = False,
    output_dir: Optional[str] = None,
    confirm: bool = False,
    max_spend: Optional[float] = None,
    path_authority=None,
    hard_max_spend: Optional[float] = None,
    require_confirmation: bool = False,
) -> dict:
    """Generate 1-4 image variants via /image/generate; write files, return paths."""
    if not prompt or not prompt.strip():
        return _err("image: prompt is required", client=client)
    if not (_image.MIN_VARIANTS <= variants <= _image.MAX_VARIANTS):
        return _err(
            f"image: variants {variants} out of range "
            f"({_image.MIN_VARIANTS}-{_image.MAX_VARIANTS})",
            client=client,
        )
    if format not in _image.FORMATS:
        return _err(
            f"image: unknown format {format!r}; choose from {', '.join(_image.FORMATS)}",
            client=client,
        )
    try:
        _image.validate_lora_strength(lora_strength)
    except ValueError as e:
        return _err(f"image: {e}", client=client)

    prompt = prompt.strip()
    ns = SimpleNamespace(
        model=model, prompt=prompt, format=format, safe_mode=safe_mode,
        hide_watermark=hide_watermark, variants=variants, width=width, height=height,
        aspect_ratio=aspect_ratio, resolution=resolution, negative_prompt=negative_prompt,
        seed=seed, cfg_scale=cfg_scale, steps=steps, style_preset=style_preset,
        style_references=style_references, embed_exif_metadata=embed_exif_metadata,
        lora_strength=lora_strength, quality=quality,
        enable_web_search=enable_web_search,
        disable_prompt_optimization_thinking=disable_prompt_optimization_thinking,
        enhance_prompt=enhance_prompt, style_prefix=None,
        transparent_background=transparent_background,
    )
    try:
        price = _image.prepare_request(
            client, ns, path_authority=media_path_authority(path_authority)
        )
        cost = _image._estimate_cost(price, variants)
    except ValueError as e:
        return _err(f"image: {e}", client=client)
    gate = check_spend(
        cost, confirm=confirm, max_spend=max_spend, label="image",
        hard_max_spend=hard_max_spend,
        require_confirmation=require_confirmation,
    )
    if gate is not None:
        return gate

    body = _image._build_body(prompt, ns)
    try:
        doc = client.post_json("/image/generate", body)
    except VeniceAPIError as e:
        return _err(f"image failed: {e}", client=client)

    images = _image._decode_images(doc)
    if not images:
        return _err("image: server returned no images", client=client)

    out_dir = resolve_output_dir(output_dir)
    ext = _image.EXT_BY_FORMAT.get(format, ".bin")
    base = f"venice-image-{_image._short_id(prompt, model, seed)}"
    total = len(images)
    paths: List[str] = []
    for i, data in enumerate(images):
        p = _image._variant_path(out_dir, base, i + 1, total, ext)
        werr = _write(p, data)
        if werr:
            return _err(f"image: could not write {p}: {werr}", client=client)
        paths.append(str(p.resolve()))
    return {
        "status": "ok",
        "paths": paths,
        "count": total,
        "bytes": sum(len(d) for d in images),
        "model": model,
        "cost_estimate_usd": cost,
    }


def tts_tool(
    client,
    text: str,
    *,
    model: str = _tts.DEFAULT_TTS_MODEL,
    voice: Optional[str] = None,
    format: Optional[str] = None,
    speed: Optional[float] = None,
    output_dir: Optional[str] = None,
    confirm: bool = False,
    max_spend: Optional[float] = None,
    hard_max_spend: Optional[float] = None,
    require_confirmation: bool = False,
) -> dict:
    """Synthesize speech via /audio/speech; write an audio file, return its path."""
    if not text or not text.strip():
        return _err("tts: text is required", client=client)
    if speed is not None and not (0.25 <= speed <= 4.0):
        return _err(f"tts: speed {speed} out of range (0.25-4.0)", client=client)

    text = text.strip()
    try:
        resolved = _tts._resolve_tts(client, model, format)
        cost = _tts._estimate_cost(len(text), resolved.price_per_million)
    except ValueError as e:
        return _err(f"tts: {e}", client=client)
    gate = check_spend(
        cost, confirm=confirm, max_spend=max_spend, label="tts",
        hard_max_spend=hard_max_spend,
        require_confirmation=require_confirmation,
    )
    if gate is not None:
        return gate

    body = _tts.request_body(
        text, model, resolved.requested_format, voice, speed
    )
    try:
        _status, ctype, audio = client.request("POST", "/audio/speech", json_body=body)
    except VeniceAPIError as e:
        return _err(f"tts failed: {e}", client=client)
    if not audio:
        return _err("tts: server returned empty body", client=client)

    short = _tts._short_id(text, model, voice)
    output_format = _tts._response_format(ctype, resolved.output_format)
    out_path = _tts._resolve_output_path(
        resolve_output_dir(output_dir), short, output_format
    )
    werr = _write(out_path, audio)
    if werr:
        return _err(f"tts: could not write {out_path}: {werr}", client=client)
    return {
        "status": "ok",
        "path": str(out_path.resolve()),
        "bytes": len(audio),
        "model": model,
        "format": output_format,
        "cost_estimate_usd": cost,
    }


def _queue_media(
    client,
    *,
    model: str,
    queue_body: dict,
    quote_value,
    confirm: bool,
    max_spend: Optional[float],
    label: str,
    name_prefix: str,
    output_dir: Optional[str],
    max_wait: float,
    # #57 Class C2: passed in rather than hardcoded to the sfx constant. This
    # helper serves sfx AND music, and the two cadences are separate names now
    # (config.MUSIC_POLL_*), so borrowing sfx's here would silently pin music
    # to sfx's cadence the moment anyone diverges them.
    poll_interval: float,
    background: bool = False,
    hard_max_spend: Optional[float] = None,
    require_confirmation: bool = False,
) -> dict:
    """Shared quote-gated queue -> poll -> save for sfx/music (print-free).

    The caller has already fetched the quote (`quote_value`) and built the
    `/audio/queue` body; here we gate on spend, queue, poll via the print-free
    `_audio.retrieve_bytes`, write the file, and best-effort `/audio/complete`.

    With `background=True` we still gate + queue (so the charge lands up front),
    then return a `{"status": "queued", ...}` job handle *before* polling -- the
    caller fetches the file later via `venice_job_result`.
    """
    try:
        quote_value = _shared.quote_cost(quote_value)
        max_wait = _numeric.non_negative_float(max_wait)
        poll_interval = _numeric.non_negative_float(poll_interval)
    except ValueError as e:
        return _err(f"{label}: {e}", client=client)

    gate = check_spend(
        quote_value, confirm=confirm, max_spend=max_spend, label=label,
        hard_max_spend=hard_max_spend,
        require_confirmation=require_confirmation,
    )
    if gate is not None:
        return gate

    try:
        queued = client.post_json("/audio/queue", queue_body)
    except VeniceAPIError as e:
        return _err(f"{label} queue failed: {e}", client=client)
    queue_id = queued.get("queue_id") or queued.get("id") or ""
    if not queue_id:
        return _err(f"{label}: queue response missing queue_id", client=client)

    if background:
        return _job_handle(queue_id, type=label, model=model, quote_value=quote_value)

    try:
        ctype, audio = _audio.retrieve_bytes(
            client, model, queue_id,
            poll_interval=poll_interval, max_wait=max_wait,
        )
    except _deadline.Stop:
        return _interrupted_job(client, queue_id, type=label, model=model)
    except VeniceAPIError as e:
        return _err(
            f"{label} retrieve failed: {e}; "
            f"{_job_retry_hint(queue_id, type=label, model=model)}",
            client=client,
        )
    except TimeoutError as e:
        return _err(
            f"{label}: {e}; the job may still finish server-side; "
            f"{_job_retry_hint(queue_id, type=label, model=model)}",
            client=client,
        )

    ext, _unknown = _audio.ext_for(ctype)
    out_path = _queue.resolve_output_path(
        resolve_output_dir(output_dir), queue_id, ext, prefix=name_prefix
    )
    werr = _write(out_path, audio)
    if werr:
        return _err(
            f"{label}: could not write {out_path}: {werr}; "
            f"{_job_retry_hint(queue_id, type=label, model=model)}",
            client=client,
        )

    try:  # best-effort cleanup; the file is already saved
        client.post_json("/audio/complete", _audio.job_body(model, queue_id))
    except VeniceAPIError:
        pass
    return {
        "status": "ok",
        "path": str(out_path.resolve()),
        "bytes": len(audio),
        "model": model,
        "queue_id": queue_id,
        "cost_estimate_usd": quote_value,
    }


def sfx_tool(
    client,
    prompt: str,
    *,
    model: str = _sfx.DEFAULT_SFX_MODEL,
    duration: int = _sfx.DEFAULT_DURATION,
    output_dir: Optional[str] = None,
    confirm: bool = False,
    max_spend: Optional[float] = None,
    max_wait: float = _sfx.config.SFX_POLL_MAX_WAIT_SEC,
    background: bool = False,
    hard_max_spend: Optional[float] = None,
    require_confirmation: bool = False,
) -> dict:
    """Generate a sound effect via the async audio queue; write a file, return path.

    With `background=True` the call queues the job (charging up front) and returns
    a `{"status": "queued", ...}` handle immediately instead of blocking on the
    poll; fetch the audio later via `venice_job_result`.
    """
    if not prompt or not prompt.strip():
        return _err("sfx: prompt is required", client=client)
    try:
        max_wait = _numeric.non_negative_float(max_wait)
    except ValueError as e:
        return _err(f"sfx: invalid max_wait: {e}", client=client)
    if model not in _sfx.SFX_MODELS:
        return _err(f"sfx: unknown model {model!r}; choose from {', '.join(sorted(_sfx.SFX_MODELS))}", client=client)

    duration = _sfx._clamp_duration(model, duration)  # stderr warnings only
    try:
        quote = client.post_json(
            "/audio/quote", _sfx.quote_body(model, duration)
        )
    except VeniceAPIError as e:
        return _err(f"sfx quote rejected: {e}", client=client)
    quote_value = quote.get("quote", quote)

    return _queue_media(
        client,
        model=model,
        queue_body=_sfx.queue_body(model, prompt.strip(), duration),
        quote_value=quote_value,
        confirm=confirm,
        max_spend=max_spend,
        label="sfx",
        name_prefix="venice-sfx",
        output_dir=output_dir,
        max_wait=max_wait,
        poll_interval=_sfx.config.SFX_POLL_INTERVAL_SEC,
        background=background,
        hard_max_spend=hard_max_spend,
        require_confirmation=require_confirmation,
    )


def music_tool(
    client,
    prompt: str,
    *,
    model: str = _music.DEFAULT_MUSIC_MODEL,
    duration: Optional[int] = None,
    instrumental: Optional[bool] = None,
    lyrics: Optional[str] = None,
    speed: Optional[float] = None,
    output_dir: Optional[str] = None,
    confirm: bool = False,
    max_spend: Optional[float] = None,
    max_wait: float = _music.config.MUSIC_POLL_MAX_WAIT_SEC,
    background: bool = False,
    hard_max_spend: Optional[float] = None,
    require_confirmation: bool = False,
) -> dict:
    """Generate long-form music/ambience via the async audio queue; return the path.

    With `background=True` the call queues the job (charging up front) and returns
    a `{"status": "queued", ...}` handle immediately instead of blocking on the
    poll; fetch the audio later via `venice_job_result`.
    """
    if not prompt or not prompt.strip():
        return _err("music: prompt is required", client=client)
    try:
        max_wait = _numeric.non_negative_float(max_wait)
    except ValueError as e:
        return _err(f"music: invalid max_wait: {e}", client=client)

    # NOTE: no `resolve_instrumental` here, deliberately. On this path a model's
    # explicit `instrumental=true` and an operator's defaults.music.instrumental
    # are already merged into one value, so coercing would silently charge for a
    # vocal track when the caller explicitly asked for instrumental. `_validate`
    # keeps returning exit 2 for the both-set case: loud beats silent. (#57)
    ns = SimpleNamespace(
        prompt=prompt.strip(), model=model, duration=duration,
        instrumental=instrumental, lyrics=lyrics, speed=speed,
    )
    spec = _music.fetch_music_spec(client, model)
    rc = _music._validate(ns, spec)  # stderr warnings only
    if rc is not None:
        return _err(f"music: request rejected by client-side validation (exit {rc})", client=client)

    quote_body = _music.quote_body(model, duration)
    try:
        quote = client.post_json("/audio/quote", quote_body)
    except VeniceAPIError as e:
        return _err(f"music quote rejected: {e}", client=client)
    quote_value = quote.get("quote", quote)

    queue_body = _music.queue_body(ns)

    return _queue_media(
        client,
        model=model,
        queue_body=queue_body,
        quote_value=quote_value,
        confirm=confirm,
        max_spend=max_spend,
        label="music",
        name_prefix="venice-music",
        output_dir=output_dir,
        max_wait=max_wait,
        poll_interval=_music.config.MUSIC_POLL_INTERVAL_SEC,
        background=background,
        hard_max_spend=hard_max_spend,
        require_confirmation=require_confirmation,
    )


def _binary_op_tool(
    client, *, endpoint: str, body: dict, out_path: Path, label: str,
    confirm: bool, max_spend: Optional[float],
    hard_max_spend: Optional[float] = None,
    require_confirmation: bool = False,
) -> dict:
    """Shared dynamic-priced (always confirm) binary op for upscale/bg-remove.

    Cost is unknown up front, so `check_spend(None, ...)` forces `confirm=true`.
    Cannot reuse `_shared.post_binary_op` -- it prints the path to stdout.
    """
    gate = check_spend(
        None, confirm=confirm, max_spend=max_spend, label=label,
        hard_max_spend=hard_max_spend,
        require_confirmation=require_confirmation,
    )
    if gate is not None:
        return gate
    try:
        _ctype, payload = client.post_for_bytes_or_json(endpoint, body)
    except VeniceAPIError as e:
        return _err(f"{label} failed: {e}", client=client)
    if not isinstance(payload, (bytes, bytearray)):
        return _err(f"{label}: unexpected non-image response from {endpoint}", client=client)
    werr = _write(out_path, bytes(payload))
    if werr:
        return _err(f"{label}: could not write {out_path}: {werr}", client=client)
    return {
        "status": "ok",
        "path": str(out_path.resolve()),
        "bytes": len(payload),
        "cost_estimate_usd": None,
    }


def upscale_tool(
    client,
    input_path: str,
    *,
    scale: float = _upscale.DEFAULT_SCALE,
    creativity: Optional[float] = None,
    output_dir: Optional[str] = None,
    confirm: bool = False,
    max_spend: Optional[float] = None,
    path_authority=None,
    hard_max_spend: Optional[float] = None,
    require_confirmation: bool = False,
) -> dict:
    """Upscale an image via /image/upscale (dynamic price -> needs confirm)."""
    resolved = _model_media_path(
        path_authority, input_path, kind="image",
        max_bytes=_shared.MAX_IMAGE_BYTES, label="upscale",
        client=client,
    )
    if isinstance(resolved, dict):
        return resolved
    inp, _mime = resolved
    ns = SimpleNamespace(input=inp, scale=scale, creativity=creativity)
    rc = _upscale._validate(ns)  # stderr warnings only
    if rc is not None:
        return _err(f"upscale: invalid arguments (exit {rc})", client=client)

    image_b64 = _shared.encode_base64(inp)
    body = _upscale._build_body(ns, image_b64)
    out_path = resolve_output_dir(output_dir) / f"{inp.stem}-upscaled.png"
    return _binary_op_tool(
        client, endpoint=_upscale.ENDPOINT, body=body, out_path=out_path,
        label="upscale", confirm=confirm, max_spend=max_spend,
        hard_max_spend=hard_max_spend,
        require_confirmation=require_confirmation,
    )


def bg_remove_tool(
    client,
    input_path: Optional[str] = None,
    *,
    image_url: Optional[str] = None,
    output_dir: Optional[str] = None,
    confirm: bool = False,
    max_spend: Optional[float] = None,
    path_authority=None,
    hard_max_spend: Optional[float] = None,
    require_confirmation: bool = False,
) -> dict:
    """Remove an image background via /image/background-remove (dynamic -> confirm)."""
    if bool(input_path) == bool(image_url):
        return _err("bg-remove: exactly one of input_path or image_url is required", client=client)
    inp = None
    if input_path:
        resolved = _model_media_path(
            path_authority, input_path, kind="image",
            max_bytes=_shared.MAX_IMAGE_BYTES, label="bg-remove",
            client=client,
        )
        if isinstance(resolved, dict):
            return resolved
        inp, _mime = resolved
    ns = SimpleNamespace(input=inp, image_url=image_url)
    rc = _bg._validate(ns)  # stderr warnings only
    if rc is not None:
        return _err(f"bg-remove: invalid arguments (exit {rc})", client=client)

    body = _bg._build_body(ns)
    default_name = f"{inp.stem}-nobg.png" if inp is not None else _bg.URL_DEFAULT_NAME
    out_path = resolve_output_dir(output_dir) / default_name
    return _binary_op_tool(
        client, endpoint=_bg.ENDPOINT, body=body, out_path=out_path,
        label="bg-remove", confirm=confirm, max_spend=max_spend,
        hard_max_spend=hard_max_spend,
        require_confirmation=require_confirmation,
    )


def chat_tool(
    client,
    message: str,
    *,
    model: Optional[str] = None,
    system: Optional[str] = None,
    temperature: Optional[float] = None,
    max_tokens: Optional[int] = None,
    web_search: Optional[str] = None,
    character: Optional[str] = None,
) -> dict:
    """One-shot chat completion via /chat/completions; return the reply text.

    Cheap relative to media generation, so it is not spend-gated. Needs the
    `[openai]` extra (Venice is OpenAI-compatible); returns an error dict if absent.
    """
    if not message or not message.strip():
        return _err("chat: message is required", client=client)

    openai = _openai.import_openai("chat")  # stderr hint if missing
    if openai is None:
        return _err('chat: needs the openai package: pip install "venice-cli[openai]"', client=client)

    models = _models.catalog(client, "text")
    resolved, rc = _models.resolve_model(
        model, models, label="chat", noun="text model",
        config_key="defaults.chat.model",
    )
    if rc is not None:
        return _err(f"chat: could not resolve model (exit {rc})", client=client)

    ns = SimpleNamespace(
        system=system, temperature=temperature, max_tokens=max_tokens,
        web_search=web_search, web_citations=False, web_scraping=False,
        character=character, no_venice_system_prompt=False, strip_thinking=False,
        no_thinking=False, x_search=False,
    )
    oai = _openai.build_openai(openai, client)
    kwargs = _chat._build_kwargs(ns, resolved, message.strip())
    try:
        resp = _deadline.completion(oai, **kwargs)
    except openai.OpenAIError as e:
        detail = _openai._safe_api_error(e, getattr(e, "status_code", None), getattr(client, "api_key", ""))
        return _err(f"chat: API error: {detail}", client=client)

    content = ""
    if getattr(resp, "choices", None):
        content = resp.choices[0].message.content or ""
    out = {"status": "ok", "content": content, "model": resolved}
    usage = _chat._as_dict(getattr(resp, "usage", None))
    if usage:
        out["usage"] = usage
    return out


DEFAULT_VISION_PROMPT = "Describe this image in detail."


def _vision_default(models: List[dict]) -> Optional[str]:
    """The default-trait text model if vision-capable, else the first
    catalog model advertising supportsVision, else None."""
    default = _models.default_model(models)
    if default and _models.supports_capability(models, default, "supportsVision"):
        return default
    for m in models:
        mid = m.get("id") if isinstance(m, dict) else None
        if mid and _models.supports_capability(models, mid, "supportsVision"):
            return mid
    return None


def prepare_vision_input(
    input_path: Optional[str] = None,
    *,
    image_url: Optional[str] = None,
    path_authority=None,
    client=None,
) -> dict:
    """Validate one vision source and return its request-ready image URL.

    Local paths cross the same authority, size, and signature boundary as the
    delegated vision path, then become a bounded data URL.  Keeping this step
    separate lets the agent loop attach the exact same authorized image to its
    active frontend model without buying a second completion.
    """
    if bool(input_path) == bool(image_url):
        return _err("vision: exactly one of input_path or image_url is required", client=client)

    if input_path:
        resolved = _model_media_path(
            path_authority, input_path, kind="image",
            max_bytes=_shared.MAX_IMAGE_BYTES, label="vision",
            client=client,
        )
        if isinstance(resolved, dict):
            return resolved
        p, mime = resolved
        image_url = _shared.encode_data_url(
            p, default_mime="image/png", detected_mime=mime
        )

    return {"status": "ok", "image_url": image_url}


def vision_tool(
    client,
    input_path: Optional[str] = None,
    *,
    image_url: Optional[str] = None,
    prompt: Optional[str] = None,
    model: Optional[str] = None,
    max_tokens: Optional[int] = None,
    mode: Optional[str] = None,
    path_authority=None,
    _completion=None,  # private loop-controlled accounting callback
) -> dict:
    """Describe/inspect an image via a delegated multimodal completion.

    The image is a local `input_path` (sent as a base64 data: URL) or an
    `image_url` passed through verbatim -- exactly one of the two. The model
    must be vision-capable: an explicit non-vision `model` is rejected
    client-side (the API would reject the image content anyway); when `model`
    is omitted the default-trait text model is used if it advertises
    supportsVision, else the first catalog model that does. Cheap relative to
    media generation, so it is not spend-gated. Needs the `[openai]` extra.

    ``mode`` is accepted so ``defaults.vision.mode`` participates in the shared
    tool-default allowlist.  The in-process agent wrapper consumes it before
    reaching this delegated implementation.
    """
    prepared = prepare_vision_input(
        input_path, image_url=image_url, path_authority=path_authority,
        client=client,
    )
    if prepared.get("status") != "ok":
        return prepared
    url = prepared["image_url"]

    openai = _openai.import_openai("vision")  # stderr hint if missing
    if openai is None:
        return _err('vision: needs the openai package: pip install "venice-cli[openai]"', client=client)

    models = _models.catalog(client, "text")
    if model:
        # #27: deliberately NO config_key -- there is no "vision" section in
        # userconfig._COMMAND_MAP, so defaults.vision.model does not exist.
        resolved, rc = _models.resolve_model(
            model, models, label="vision", noun="text model"
        )
        if rc is not None:
            return _err(f"vision: could not resolve model (exit {rc})", client=client)
        if _models.supports_capability(models, resolved, "supportsVision") is False:
            return _err(
                f"vision: model {resolved!r} does not advertise supportsVision; "
                "pick a vision-capable model (see venice_model_details) or omit model",
                client=client,
            )
    else:
        if models is None:
            return _err("vision: could not fetch the model catalog; pass model explicitly", client=client)
        resolved = _vision_default(models)
        if resolved is None:
            return _err(
                "vision: no vision-capable text model found in the catalog; "
                "pass model (see venice_models / venice_model_details)",
                client=client,
            )

    kwargs: dict = {
        "model": resolved,
        "messages": [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": (prompt or DEFAULT_VISION_PROMPT).strip()},
                    {"type": "image_url", "image_url": {"url": url}},
                ],
            }
        ],
    }
    if max_tokens is not None:
        kwargs["max_tokens"] = int(max_tokens)

    oai = _openai.build_openai(openai, client)
    try:
        resp = (_deadline.completion(oai, **kwargs) if _completion is None
                else _completion(oai, models, **kwargs))
    except openai.OpenAIError as e:
        detail = _openai._safe_api_error(e, getattr(e, "status_code", None), getattr(client, "api_key", ""))
        return _err(f"vision: API error: {detail}", client=client)

    content = ""
    if getattr(resp, "choices", None):
        content = resp.choices[0].message.content or ""
    out = {"status": "ok", "content": content, "model": resolved}
    usage = _chat._as_dict(getattr(resp, "usage", None))
    if usage:
        out["usage"] = usage
    return out


def video_tool(
    client,
    prompt: str,
    *,
    model: Optional[str] = None,
    duration: str = _video.DEFAULT_VIDEO_DURATION,
    negative_prompt: Optional[str] = None,
    resolution: Optional[str] = None,
    aspect_ratio: Optional[str] = None,
    no_audio: Optional[bool] = None,
    image_url: Optional[str] = None,
    image_strength: Optional[float] = None,
    end_image_url: Optional[str] = None,
    video_url: Optional[str] = None,
    audio_url: Optional[str] = None,
    reference_image_urls: Optional[List[str]] = None,
    reference_video_urls: Optional[List[str]] = None,
    reference_audio_urls: Optional[List[str]] = None,
    scene_image_urls: Optional[List[str]] = None,
    reference_video_duration: Optional[float] = None,
    output_dir: Optional[str] = None,
    confirm: bool = False,
    max_spend: Optional[float] = None,
    max_wait: float = _video.config.VIDEO_POLL_MAX_WAIT_SEC,
    background: bool = False,
    path_authority=None,
    job_store=None,
    hard_max_spend: Optional[float] = None,
    require_confirmation: bool = False,
) -> dict:
    """Generate a video via Venice's async /video queue; write a file, return path.

    Text-to-video (prompt only) plus image/reference conditioning (#18): each
    `*_url` accepts an http(s)/data URL or a local path (encoded to a data URL).
    Long-running -- blocks while polling up to `max_wait`. Paid: a quote is
    fetched first; over-cap or dynamic quotes need confirm=true.

    With `background=True` the call queues the job (charging up front) and returns
    a `{"status": "queued", ...}` handle immediately instead of blocking on the
    poll; fetch the mp4 later via `venice_job_result`. VPS retrieval metadata is
    retained privately and is not returned to the model.
    """
    if not prompt or not prompt.strip():
        return _err("video: prompt is required", client=client)
    try:
        _video.validate_queue_options(prompt, negative_prompt, image_strength)
    except ValueError as e:
        return _err(f"video: {e}", client=client)
    try:
        max_wait = _numeric.non_negative_float(max_wait)
    except ValueError as e:
        return _err(f"video: invalid max_wait: {e}", client=client)

    ns = SimpleNamespace(
        duration=duration,
        image=image_url, end_image=end_image_url, video=video_url,
        audio_input=audio_url, reference_image=reference_image_urls,
        reference_video=reference_video_urls, reference_audio=reference_audio_urls,
        scene_image=scene_image_urls, element=None,
        reference_video_duration=reference_video_duration,
        resolution=resolution, aspect_ratio=aspect_ratio, no_audio=no_audio,
    )
    quote_media, queue_media, rc = _video._collect_media(
        ns, path_authority=media_path_authority(path_authority)
    )  # stderr on bad media
    if rc is not None:
        return _err(f"video: invalid media input (exit {rc})", client=client)

    models = _models.catalog(client, "video")
    if models is None:
        return _err(
            "video: could not fetch the live video catalog; cannot validate "
            "model-specific options",
            client=client,
        )
    model, rc = _models.resolve_model(
        model, models, label="video", noun="video model",
        config_key="defaults.video.model",
    )
    if rc is not None:
        return _err(f"video: could not resolve model (exit {rc})", client=client)

    try:
        _video.validate_model_options(
            models,
            model,
            duration=duration,
            resolution=resolution,
            aspect_ratio=aspect_ratio,
        )
    except ValueError as e:
        return _err(f"video: {e}", client=client)

    extra = _video._shared_params(ns)
    quote_body = _video.quote_body(model, extra, quote_media)
    try:
        quote = client.post_json("/video/quote", quote_body)
    except VeniceAPIError as e:
        return _err(f"video quote rejected: {e}", client=client)
    try:
        quote_value = _shared.quote_cost(quote)
    except ValueError as e:
        return _err(f"video: {e}", client=client)

    gate = check_spend(
        quote_value, confirm=confirm, max_spend=max_spend, label="video",
        hard_max_spend=hard_max_spend,
        require_confirmation=require_confirmation,
    )
    if gate is not None:
        return gate

    queue_body = _video.queue_body(
        model, prompt.strip(), extra, queue_media, negative_prompt, image_strength
    )
    try:
        queued = client.post_json("/video/queue", queue_body)
    except VeniceAPIError as e:
        return _err(f"video queue failed: {e}", client=client)
    queue_id = queued.get("queue_id") or queued.get("id") or ""
    if not queue_id:
        return _err("video: queue response missing queue_id", client=client)
    download_url = queued.get("download_url") or None

    if background:
        private_jobs = job_store or _video_jobs
        if download_url:
            try:
                private_jobs.remember(queue_id, model, download_url)
            except _video_jobs.VideoJobStoreError as e:
                return _err(
                    f"video: queued as {queue_id}, but could not save private "
                    f"retrieval metadata: {e}; "
                    f"{_job_retry_hint(queue_id, type='video', model=model)}",
                    client=client,
                )
        return _job_handle(queue_id, type="video", model=model, quote_value=quote_value)

    output_root = resolve_output_dir(output_dir)
    try:
        output_root.mkdir(parents=True, exist_ok=True)
    except OSError as e:
        return _err(
            f"video: could not create output directory {output_root}: {e}; "
            f"{_job_retry_hint(queue_id, type='video', model=model)}",
            client=client,
        )
    try:
        ctype, payload, byte_count = _video.retrieve_bytes(
            client, model, queue_id,
            poll_interval=_video.config.VIDEO_POLL_INTERVAL_SEC,
            max_wait=max_wait, download_url=download_url,
            download_dir=output_root,
        )
    except _deadline.Stop:
        return _interrupted_job(client, queue_id, type="video", model=model)
    except VeniceAPIError as e:
        return _err(
            f"video retrieve failed: {e}; "
            f"{_job_retry_hint(queue_id, type='video', model=model)}",
            client=client,
        )
    except TimeoutError as e:
        return _err(
            f"video: {e}; the job may still finish server-side; "
            f"{_job_retry_hint(queue_id, type='video', model=model)}",
            client=client,
        )
    except _video.NoVideoStream:
        return _err(
            f"video: job {queue_id} completed but returned no video stream; "
            f"{_job_retry_hint(queue_id, type='video', model=model)}",
            client=client,
        )

    ext, _unknown = _queue.ext_for(ctype, _video.VIDEO_EXT_BY_CTYPE, default=".mp4")
    out_path = _queue.resolve_output_path(
        output_root, queue_id, ext, prefix="venice-video"
    )
    if isinstance(payload, Path):
        try:
            os.replace(payload, out_path)
        except OSError as e:
            try:
                payload.unlink()
            except OSError:
                pass
            return _err(
                f"video: could not write {out_path}: {e}; "
                f"{_job_retry_hint(queue_id, type='video', model=model)}",
                client=client,
            )
    else:
        werr = _write(out_path, payload)
        if werr:
            return _err(
                f"video: could not write {out_path}: {werr}; "
                f"{_job_retry_hint(queue_id, type='video', model=model)}",
                client=client,
            )

    try:  # best-effort cleanup; the file is already saved
        client.post_json("/video/complete", _video.job_body(model, queue_id))
    except VeniceAPIError:
        pass
    return {
        "status": "ok",
        "path": str(out_path.resolve()),
        "bytes": byte_count,
        "model": model,
        "queue_id": queue_id,
        "cost_estimate_usd": quote_value,
    }


def _job_route(type: str) -> Optional[str]:
    """Retrieve/complete route base for a queued media type, or None if unknown."""
    return _JOB_ROUTE.get((type or "").lower())


def job_status_tool(client, *, queue_id: str, type: str, model: str) -> dict:
    """Peek at a backgrounded media job (from a `background=True` sfx/music/video call).

    Free, read-only, non-blocking: one probe of the media type's retrieve route.
    Returns status `processing` / `done` / `failed` / `not_found` / `error`.

    Note: Venice has no status-only endpoint -- retrieve *is* the status check and
    streams the finished media once ready. So a `done` probe of an audio (or
    non-VPS video) job transfers the media server-side and this tool discards it;
    once you expect completion, call `venice_job_result` (which writes the file).
    """
    if not queue_id:
        return _err("job_status: queue_id is required", client=client)
    base = _job_route(type)
    if base is None:
        return _err(
            f"job_status: unknown type {type!r}; expected one of "
            f"{', '.join(sorted(_JOB_ROUTE))}",
            client=client,
        )
    try:
        body = (
            _audio.job_body(model, queue_id)
            if base == "audio"
            else _video.job_body(model, queue_id)
        )
        ctype, payload = client.post_for_bytes_or_json(f"/{base}/retrieve", body)
    except VeniceAPIError as e:
        if e.status == 404:
            return {
                "status": "not_found",
                "queue_id": queue_id,
                "message": f"job {queue_id} not found (expired, wrong type, or bad id)",
            }
        return _err(
            f"job_status: {e}; "
            f"{_job_retry_hint(queue_id, type=type, model=model)}",
            client=client,
        )

    if isinstance(payload, (bytes, bytearray)):
        return {"status": "done", "ready": True, "queue_id": queue_id,
                "bytes_available": len(payload)}
    state = (payload or {}).get("status") if isinstance(payload, dict) else None
    if state == "COMPLETED":  # VPS video: terminal JSON, media at download_url
        return {"status": "done", "ready": True, "queue_id": queue_id}
    if state in (None, "PROCESSING"):
        return {"status": "processing", "queue_id": queue_id}
    return {"status": "failed", "queue_id": queue_id, "detail": payload}


def job_result_tool(
    client,
    *,
    queue_id: str,
    type: str,
    model: str,
    # #57 Class C2: deliberately NOT tri-stated, unlike the generate-path
    # max_wait. Here 0.0 is a MEANING ("one non-blocking probe"), not a default
    # standing in for a preference, and this tool is not config-reachable --
    # `_tool_section("venice_job_result")` is "job_result", which has no
    # `_COMMAND_MAP` section. A sweep that made every max_wait Optional would
    # silently turn this into a blocking call. Leave it.
    max_wait: float = 0.0,
    output_dir: Optional[str] = None,
    job_store=None,
    complete: bool = True,
) -> dict:
    """Fetch a backgrounded media job's file (from a `background=True` call).

    Free (the job was charged at queue time). `max_wait=0` (default) makes a
    single non-blocking attempt: if the media is ready it is written and the path
    returned; otherwise `{"status": "processing"}` comes back so the agent can
    keep working and retry. Pass a larger `max_wait` to block-poll up to that many
    seconds. Writes to $VENICE_MCP_OUTPUT_DIR or the cwd.
    """
    if not queue_id:
        return _err("job_result: queue_id is required", client=client)
    try:
        max_wait = _numeric.non_negative_float(max_wait)
    except ValueError as e:
        return _err(f"job_result: invalid max_wait: {e}", client=client)
    base = _job_route(type)
    if base is None:
        return _err(
            f"job_result: unknown type {type!r}; expected one of "
            f"{', '.join(sorted(_JOB_ROUTE))}",
            client=client,
        )
    try:
        if base == "audio":
            # Clamp to the blocking tool's own ceiling so a model can't turn a
            # "keep working" fetch into an arbitrarily long block of the loop.
            wait = max(0.0, min(max_wait, _sfx.config.SFX_POLL_MAX_WAIT_SEC))
            ctype, data = _audio.retrieve_bytes(
                client, model, queue_id,
                poll_interval=_sfx.config.SFX_POLL_INTERVAL_SEC, max_wait=wait,
            )
            ext, _unknown = _audio.ext_for(ctype)
            name_prefix = f"venice-{(type or '').lower()}"
            byte_count = len(data)
        else:  # video
            wait = max(0.0, min(max_wait, _video.config.VIDEO_POLL_MAX_WAIT_SEC))
            private_jobs = job_store or _video_jobs
            try:
                download_url = private_jobs.lookup(queue_id, model)
            except _video_jobs.VideoJobStoreError as e:
                return _err(
                    f"job_result: cannot read private retrieval metadata: {e}; "
                    f"{_job_retry_hint(queue_id, type=type, model=model)}",
                    client=client,
                )
            output_root = resolve_output_dir(output_dir)
            try:
                output_root.mkdir(parents=True, exist_ok=True)
            except OSError as e:
                return _err(
                    f"job_result: could not create output directory: {e}; "
                    f"{_job_retry_hint(queue_id, type=type, model=model)}",
                    client=client,
                )
            ctype, data, byte_count = _video.retrieve_bytes(
                client, model, queue_id,
                poll_interval=_video.config.VIDEO_POLL_INTERVAL_SEC,
                max_wait=wait, download_url=download_url,
                download_dir=output_root,
            )
            ext, _unknown = _queue.ext_for(ctype, _video.VIDEO_EXT_BY_CTYPE, default=".mp4")
            name_prefix = "venice-video"
    except TimeoutError:
        return {
            "status": "processing",
            "queue_id": queue_id,
            "message": "not ready yet; keep working and retry venice_job_result later",
        }
    except _video.NoVideoStream:
        return _err(
            f"job_result: video job {queue_id} completed but returned no stream; "
            "no private download metadata is available; "
            f"{_job_retry_hint(queue_id, type=type, model=model)}",
            client=client,
        )
    except VeniceAPIError as e:
        return _err(
            f"job_result: retrieve failed: {e}; "
            f"{_job_retry_hint(queue_id, type=type, model=model)}",
            client=client,
        )

    out_path = _queue.resolve_output_path(
        resolve_output_dir(output_dir), queue_id, ext, prefix=name_prefix
    )
    if isinstance(data, Path):
        try:
            os.replace(data, out_path)
        except OSError as e:
            try:
                data.unlink()
            except OSError:
                pass
            return _err(
                f"job_result: could not write {out_path}: {e}; "
                f"{_job_retry_hint(queue_id, type=type, model=model)}",
                client=client,
            )
    else:
        werr = _write(out_path, data)
        if werr:
            return _err(
                f"job_result: could not write {out_path}: {werr}; "
                f"{_job_retry_hint(queue_id, type=type, model=model)}",
                client=client,
            )

    if complete:
        complete_job(
            client, queue_id=queue_id, type=type, model=model, job_store=job_store
        )
    return {
        "status": "ok",
        "path": str(out_path.resolve()),
        "bytes": byte_count,
        "model": model,
        "queue_id": queue_id,
    }


def complete_job(client, *, queue_id: str, type: str, model: str, job_store=None) -> None:
    """Best-effort backend/private cleanup after an output is durably committed."""
    base = _job_route(type)
    if base is None:
        return
    try:
        body = (
            _audio.job_body(model, queue_id)
            if base == "audio"
            else _video.job_body(model, queue_id)
        )
        client.post_json(f"/{base}/complete", body)
    except VeniceAPIError:
        pass
    if base == "video":
        private_jobs = job_store or _video_jobs
        try:
            private_jobs.forget(queue_id, model)
        except _video_jobs.VideoJobStoreError:
            pass


def image_edit_tool(
    client,
    prompt: str,
    *,
    input_path: Optional[str] = None,
    image_url: Optional[str] = None,
    layer_paths: Optional[List[str]] = None,
    model: Optional[str] = None,
    aspect_ratio: Optional[str] = None,
    resolution: Optional[str] = None,
    output_format: Optional[str] = None,
    quality: Optional[str] = None,
    disable_prompt_optimization_thinking: Optional[bool] = None,
    enhance_prompt: Optional[bool] = None,
    transparent_background: Optional[bool] = None,
    safe_mode: Optional[bool] = None,
    output_dir: Optional[str] = None,
    confirm: bool = False,
    max_spend: Optional[float] = None,
    path_authority=None,
    hard_max_spend: Optional[float] = None,
    require_confirmation: bool = False,
) -> dict:
    """Edit/inpaint an image via /image/edit (dynamic price -> needs confirm).

    Base image is a local `input_path` or an `image_url`; repeatable
    `layer_paths` (masks/overlays) route to /image/multi-edit. Writes the
    result and returns its path.
    """
    if bool(input_path) == bool(image_url):
        return _err("image-edit: exactly one of input_path or image_url is required", client=client)
    if not prompt:
        return _err("image-edit: prompt is required", client=client)
    if len(prompt) > _image_edit.MAX_PROMPT:
        return _err(f"image-edit: prompt exceeds {_image_edit.MAX_PROMPT} chars", client=client)
    if quality is not None and not layer_paths:
        return _err("image-edit: quality is supported only with layer_paths", client=client)
    inp = None
    if input_path:
        resolved = _model_media_path(
            path_authority, input_path, kind="image",
            max_bytes=_shared.MAX_IMAGE_BYTES, label="image-edit",
            client=client,
        )
        if isinstance(resolved, dict):
            return resolved
        inp, _mime = resolved
    layers = []
    for layer_path in layer_paths or []:
        resolved = _model_media_path(
            path_authority, layer_path, kind="image",
            max_bytes=_shared.MAX_IMAGE_BYTES, label="image-edit",
            client=client,
        )
        if isinstance(resolved, dict):
            return resolved
        layer, _mime = resolved
        layers.append(layer)
    if layers:
        try:
            model = _image_edit.resolve_multi_edit_model(
                client, model, 1 + len(layers), quality,
                transparent_background=transparent_background,
            )
        except ValueError as e:
            return _err(f"image-edit: {e}", client=client)
    elif transparent_background is True:
        try:
            model = model or _image_edit.DEFAULT_EDIT_MODEL
            _models.require_transparency(_models.catalog(client, "inpaint"), model)
        except ValueError as e:
            return _err(f"image-edit: {e}", client=client)
    ns = SimpleNamespace(
        input=inp, image_url=image_url, prompt=prompt, layer=layers or None,
        model=model, aspect_ratio=aspect_ratio, resolution=resolution,
        output_format=output_format, quality=quality, safe_mode=safe_mode,
        disable_prompt_optimization_thinking=disable_prompt_optimization_thinking,
        enhance_prompt=enhance_prompt,
        transparent_background=transparent_background,
    )
    rc = _image_edit._validate(ns)  # stderr warnings only
    if rc is not None:
        return _err(f"image-edit: invalid arguments (exit {rc})", client=client)

    base_image = _shared.encode_base64(inp) if inp is not None else image_url
    layers_b64 = [_shared.encode_base64(p) for p in layers]
    endpoint, body = _image_edit._build_body(ns, base_image, layers_b64)

    ext = _image_edit.EXT_BY_FORMAT.get(output_format or "png", ".png")
    name = (
        f"{inp.stem}-edit{ext}"
        if inp is not None
        else f"{_image_edit.URL_DEFAULT_STEM}{ext}"
    )
    out_path = resolve_output_dir(output_dir) / name
    return _binary_op_tool(
        client, endpoint=endpoint, body=body, out_path=out_path,
        label="image-edit", confirm=confirm, max_spend=max_spend,
        hard_max_spend=hard_max_spend,
        require_confirmation=require_confirmation,
    )


def search_tool(client, query, *, k: int = 8) -> dict:
    """Semantic search over the project's local `.venice` index (issue #24).

    Cheap (one query embedding + an in-process cosine scan), so not spend-gated.
    Discovers the index by walking up from the process cwd; returns the top-`k`
    chunks as ``{path, start, end, score, preview}``. Never builds an index
    (indexing is slow/paid) -- if none exists it returns an error telling the
    caller to run `venice index` first. Requires the `[openai]` extra for the
    query embedding.
    """
    if not query or not str(query).strip():
        return _err("search: query is required", client=client)
    store_dir = _index.discover_store(None)
    if store_dir is None:
        return _err("search: no .venice index found; run `venice index` first", client=client)
    try:
        results = _index.search_index(store_dir, str(query), k=int(k or 8))
    except _index.IndexingError as e:
        return _err(str(e) or f"search: failed (exit {e.exit_code})", client=client)
    return {"status": "ok", "results": results, "count": len(results)}


def reindex_tool(
    client, *, confirm: bool = False, max_spend: Optional[float] = None,
    output_dir: Optional[str] = None,
) -> dict:
    """Rebuild the project's `.venice` index so `project_search` reflects edits (#44).

    `project_search` is a *snapshot* of the last `venice index`; `grep` is live.
    After the agent edits files this session, project_search recall is stale until
    the index is rebuilt -- this tool reruns the incremental builder (only files
    whose contents changed are re-embedded), recovering the embedding backend from
    the existing store's meta so the vector space stays consistent (never
    re-resolved against a possibly-changed catalog). Paid (embeds the changed
    files), so it routes through the spend/confirm gate; the cost is unknown up
    front (depends on how much changed), so it always needs `confirm=true`. Never
    creates an index from nothing -- if none exists it says to run `venice index`
    first. Requires the `[openai]` extra. `output_dir` is unused (accepted for the
    paid-tool wrapper's uniform signature).
    """
    store_dir = _index.discover_store(None)
    if store_dir is None:
        return _err("reindex: no .venice index found; run `venice index` first", client=client)
    store = _index.load_store(_index.store_file(store_dir), strict=False)
    if store is None:
        return _err("reindex: index store missing or unreadable; run `venice index`", client=client)
    meta = store["meta"]
    root = _index._root_of(store_dir)

    gate = check_spend(None, confirm=confirm, max_spend=max_spend, label="reindex")
    if gate is not None:
        return gate

    kwargs = {"dimensions": meta.get("requested_dimensions")}
    if meta.get("backend") == "local":
        kwargs["embed_base_url"] = meta.get("base_url")
        kwargs["embed_model"] = meta.get("model")
    else:
        kwargs["model"] = meta.get("model")

    try:
        summary = _index.build_index(str(root), **kwargs)
    except _index.IndexingError as e:
        return _err(str(e) or f"reindex: failed (exit {e.exit_code})", client=client)
    return {"status": "ok", **summary}


# --------------------------------------------------------------------------- #
# Persistent memory + task tools (issue #49)
#
# Free, local, stdlib-only (no client, no network, no spend gate) -- the agent's
# own durable notes + checklist, delegated to the print-free `_memory` store. Two
# memory tiers (project rides `<root>/.venice/memory`, global rides
# `~/.config/venice/memory`); tasks are project-only. `client` is accepted but
# unused (the free-tool wrapper always passes it). Task results NEST the task under
# `task`/`tasks` so a task's own `status` never collides with the envelope `status`.
# --------------------------------------------------------------------------- #
def memory_write_tool(client, *, name, content, scope: str = "project",
                      type=None, description=None) -> dict:
    """Save (or overwrite) a durable memory note. `scope`: "project" (default, rides
    the repo's .venice/ so subagents share it) or "global" (travels with the agent)."""
    try:
        meta = _memory.write_entry(
            name, content, scope=scope, type=type, description=description)
    except _memory.MemStoreError as e:
        return _err(f"memory_write: {e}", client=client)
    return {"status": "ok", **meta}


def memory_read_tool(client, *, name, scope=None) -> dict:
    """Read one memory note by name. Omit `scope` to try project then global."""
    try:
        entry = _memory.read_entry(name, scope=scope)
    except _memory.MemStoreError as e:
        return _err(f"memory_read: {e}", client=client)
    if entry is None:
        return _err(f"memory_read: no memory named {str(name)!r}", client=client)
    return {"status": "ok", **entry}


def memory_search_tool(client, *, query, scope=None) -> dict:
    """Plain substring search over memory names/descriptions/bodies. Omit `scope` to
    search both tiers; each hit is tagged with its scope + a preview snippet."""
    try:
        results = _memory.search_entries(query, scope=scope)
    except _memory.MemStoreError as e:
        return _err(f"memory_search: {e}", client=client)
    return {"status": "ok", "results": results, "count": len(results)}


def memory_list_tool(client, *, scope=None) -> dict:
    """List memory notes (metadata only -- name/type/description/updated/scope, no
    bodies). Omit `scope` to list both tiers."""
    try:
        entries = _memory.list_entries(scope=scope)
    except _memory.MemStoreError as e:
        return _err(f"memory_list: {e}", client=client)
    return {"status": "ok", "entries": entries, "count": len(entries)}


def task_add_tool(client, *, text) -> dict:
    """Add a project task (starts `pending`). Returns the created task under `task`."""
    try:
        task = _memory.add_task(text)
    except _memory.MemStoreError as e:
        return _err(f"task_add: {e}", client=client)
    return {"status": "ok", "task": task}


def task_update_tool(client, *, id, status=None, text=None) -> dict:
    """Update a task's status (pending/in_progress/done) and/or text by id."""
    try:
        task = _memory.update_task(id, status=status, text=text)
    except _memory.MemStoreError as e:
        return _err(f"task_update: {e}", client=client)
    return {"status": "ok", "task": task}


def task_list_tool(client, *, status=None) -> dict:
    """List project tasks, optionally filtered by status. Returns them under `tasks`."""
    try:
        tasks = _memory.list_tasks(status=status)
    except _memory.MemStoreError as e:
        return _err(f"task_list: {e}", client=client)
    return {"status": "ok", "tasks": tasks, "count": len(tasks)}


def web_fetch_tool(
    url, *, mode: str = "text", max_bytes: Optional[int] = None,
    timeout: Optional[int] = None, allow=(), deny=(), private_hosts=(),
    private_ranges=(),
) -> dict:
    """Fetch through the pinned operator-owned HTTP(S) egress boundary."""
    if not url or not str(url).strip():
        return _err("web_fetch: url is required")
    res = _browser.web_fetch(
        str(url), mode=(mode or "text"), max_bytes=max_bytes, timeout=timeout,
        allow=allow, deny=deny, private_hosts=private_hosts,
        private_ranges=private_ranges,
    )
    if not res.get("ok"):
        return _err(f"web_fetch: {res.get('error', 'failed')}")
    out = {
        "status": "ok", "url": str(url), "final_url": res.get("final_url"),
        "content_type": res.get("content_type"),
        "truncated": res.get("truncated", False),
    }
    for key in ("text", "html"):
        if key in res:
            out[key] = res[key]
    return out


def browser_capture_tool(
    url, *, mode: str = "dom", wait_ms: Optional[int] = None, timeout: Optional[int] = None,
    assert_contains: Optional[str] = None, output_dir: Optional[str] = None,
    allow=(), deny=(), private_hosts=(), private_ranges=(),
) -> dict:
    """Render through sandboxed Chromium and its enforced loopback proxy."""
    if not url or not str(url).strip():
        return _err("browser_capture: url is required")
    selected = mode or "dom"
    out_path = None
    if selected in ("screenshot", "both"):
        out_dir = resolve_output_dir(output_dir)
        try:
            out_dir.mkdir(parents=True, exist_ok=True)
        except OSError as exc:
            return _err(f"browser_capture: cannot create output dir {out_dir}: {exc}")
        out_path = str(out_dir / _browser.capture_filename(url))
    res = _browser.capture(
        str(url), out_path=out_path, mode=selected, wait_ms=wait_ms,
        timeout=timeout, assert_contains=assert_contains, allow=allow, deny=deny,
        private_hosts=private_hosts, private_ranges=private_ranges,
    )
    if not res.get("ok"):
        return _err(f"browser_capture: {res.get('error', 'failed')}")
    out = {
        "status": "ok", "url": str(url), "mode": selected,
        "browser": res.get("browser"), "family": res.get("family"),
    }
    for key in ("screenshot_path", "dom", "truncated", "assert_contains", "contains"):
        if key in res:
            out[key] = res[key]
    return out


def models_tool(client, *, type: str,
                supports_transparent_background: Optional[bool] = None) -> dict:
    """List available Venice model ids for a catalog `type` (or "all").

    Wraps the free `/models?type=...` GET (`_models.catalog`) so an agent can
    discover valid model ids before choosing a `model` for the other tools.
    Read-only; not spend-gated. Returns a flat id list for one type, or a
    {type: [ids]} map for "all".
    """
    valid = _models_cmd.MODEL_TYPES
    if type != "all" and type not in valid:
        return _err(
            f"models: unknown type {type!r}; choose from "
            + ", ".join(("all", *valid)),
            client=client,
        )
    if supports_transparent_background is not None and type not in ("image", "inpaint"):
        return _err("models: transparency filter requires type 'image' or 'inpaint'",
                    client=client)
    if type == "all":
        try:
            catalog = _models_cmd._fetch_all(client)
        except VeniceAPIError:
            return _err("models: /models catalog unavailable for type 'all'", client=client)
        by_type = {
            t: [m["id"] for m in cat
                if isinstance(m, dict) and m.get("id")]
            for t, cat in catalog.items()
        }
        return {"status": "ok", "type": "all",
                "count": sum(len(v) for v in by_type.values()),
                "models": by_type}
    cat = _models.catalog(client, type)
    if cat is None:
        return _err(f"models: /models catalog unavailable for type {type!r}", client=client)
    models = [m["id"] for m in cat
              if isinstance(m, dict) and m.get("id")
              and (supports_transparent_background is None
                   or _models.transparency_support(m) is supports_transparent_background)]
    return {"status": "ok", "type": type,
            "count": len(models), "models": models}


def model_details_tool(client, *, model: str) -> dict:
    """Details for one model id: pricing (cost), plus capabilities and constraints
    so an agent can budget input and confirm a model fits before using it.

    `capabilities` (supportsVision/supportsFunctionCalling/... ) is populated only
    for text/LLM models. Image/media models expose their metadata under
    `constraints` (aspectRatios, resolutions, qualities, promptCharacterLimit).
    `voices`, `supported_formats`, and `default_format` expose the selection data
    needed for TTS calls (null for models where they do not apply).
    The full `model_spec` is returned too so nothing is dropped. Read-only; not
    spend-gated. May scan the catalog by type to locate the id.
    """
    if not model or not str(model).strip():
        return _err("models: a model id is required", client=client)
    m = _models_cmd._find_model(client, str(model).strip())
    if m is None:
        return _err(f"models: no model with id {model!r}", client=client)
    spec = m.get("model_spec") if isinstance(m.get("model_spec"), dict) else {}
    constraints = spec.get("constraints")
    if not isinstance(constraints, dict):
        constraints = {}
    return {
        "status": "ok",
        "id": m.get("id"),
        "type": m.get("type"),
        "name": spec.get("name") or m.get("name"),
        "pricing": spec.get("pricing"),
        # Text/LLM models only; null for image/media models.
        "capabilities": spec.get("capabilities"),
        # Image/media metadata: aspectRatios, resolutions, qualities, etc.
        "constraints": spec.get("constraints"),
        "available_context_tokens": spec.get("availableContextTokens"),
        # promptCharacterLimit is nested under constraints; fall back to top level.
        "prompt_character_limit": (
            constraints.get("promptCharacterLimit")
            if constraints.get("promptCharacterLimit") is not None
            else spec.get("promptCharacterLimit")
        ),
        "traits": spec.get("traits"),
        # TTS voice-id list (flat list of strings); null for non-voice models.
        "voices": spec.get("voices"),
        "supported_formats": spec.get("supported_formats"),
        "default_format": spec.get("default_format"),
        # Full spec so nothing curated-away is lost (#59 / kimi-k3 feedback).
        "model_spec": spec,
    }
