"""`venice video` -- generate a video via Venice's async queue.

Same quote -> queue -> poll -> retrieve -> complete flow as `sfx`/`music`
(shared engine in `_queue`), but against the `/video` endpoints. Two wrinkles
versus audio: `duration` is a string enum ("5s", "Auto", ...), and VPS-backed
models return a `download_url` at queue time -- for those, `/video/retrieve`
reports JSON status only and the mp4 is fetched from that presigned URL once
COMPLETED. Non-VPS models stream `video/mp4` straight from `/video/retrieve`.

A free `/models?type=video` catalog GET (via the lean client) resolves the model
and validates its advertised duration/resolution/aspect-ratio constraints before
the paid quote.
"""
from __future__ import annotations

import json
import os
import shlex
import sys
import time
from pathlib import Path
from typing import Optional, Tuple, Union

from .. import _egress, _numeric, billing, config, userconfig
from ..client import VeniceAPIError
from . import _models, _queue, _shared, _video_jobs

VIDEO_EXT_BY_CTYPE = {
    "video/mp4": ".mp4",
    "video/webm": ".webm",
    "video/quicktime": ".mov",
}


def _status_retry_hint(queue_id: str, model: str) -> str:
    return (
        f"venice video-status {shlex.quote(queue_id)} "
        f"--model {shlex.quote(model)}"
    )


def _private_download_error(error: Exception, download_url: Optional[str]) -> str:
    detail = str(error)
    if isinstance(download_url, str) and download_url:
        # The signature may be in the path, which safe_url preserves.
        detail = detail.replace(download_url, "<private download URL>")
        detail = detail.replace(_egress.safe_url(download_url), "<private download URL>")
    return detail


# Media inputs (issue #18): a value is passed through when it is already an
# http(s)/data URL, otherwise it is treated as a local file, size-checked, and
# encoded to a `data:` URL via `_shared.encode_data_url`. Size caps and array
# caps below mirror the `/video/queue` (`QueueVideoRequest`) schema.
MEDIA_LIMITS = {
    "image": 25 * 1024 * 1024,  # image inputs < 25 MB
    "video": 50 * 1024 * 1024,  # reference/input video <= 50 MB per clip
    "audio": 15 * 1024 * 1024,  # audio inputs <= 15 MB
}
DEFAULT_MIME = {"image": "image/png", "video": "video/mp4", "audio": "audio/mpeg"}
REF_IMAGE_MAX = 50
REF_VIDEO_MAX = 10
REF_AUDIO_MAX = 10
SCENE_MAX = 4
ELEMENTS_MAX = 4
ELEMENT_REF_IMAGE_MAX = 3

DEFAULT_VIDEO_DURATION = "5s"
MAX_PROMPT = 32000


def register(subparsers) -> None:
    p = subparsers.add_parser(
        "video",
        help="Generate a video via Venice's async queue.",
        description=(
            "Generates a video from a text prompt. Async flow: quote -> queue "
            "-> poll -> save (mp4). Use --dry-run to see only the cost quote. "
            "To fetch a backgrounded job by its queue_id, use `venice "
            "video-status`. Available durations/resolutions vary by model."
        ),
    )
    p.add_argument("prompt", nargs="?", help="Video description.")
    p.add_argument(
        "--model",
        default=None,
        help="Video model id (default: the catalog's 'default'-trait model).",
    )
    p.add_argument(
        "--duration", default=None,
        help=f"Clip length (default {DEFAULT_VIDEO_DURATION}); validated against "
        "the selected model's live catalog constraints. Config-backable via "
        "defaults.video.duration; an explicit --duration still wins.",
    )
    p.add_argument(
        "--resolution", default=None,
        help="Output resolution; validated against the selected model's live catalog.",
    )
    p.add_argument(
        "--aspect-ratio", default=None, dest="aspect_ratio",
        help="Output aspect ratio; validated against the selected model's live catalog.",
    )
    p.add_argument("--negative-prompt", default=None, dest="negative_prompt")
    # Tri-stated so `defaults.video.no_audio` can reach the dest (#57 Class B).
    # The positive counterpart is `--with-audio`, NOT `--audio`: `--audio` is
    # already taken below by the background-music media input (dest audio_input),
    # and a second registration would raise at parser-build time.
    audio_grp = p.add_mutually_exclusive_group()
    audio_grp.add_argument(
        "--no-audio",
        action="store_true",
        dest="no_audio",
        default=None,
        help="Disable audio (models that support it generate audio by default). "
        "Config-backable via defaults.video.no_audio; an explicit "
        "--no-audio/--with-audio still wins.",
    )
    audio_grp.add_argument(
        "--with-audio",
        action="store_false",
        dest="no_audio",
        default=None,
        help="Force the generated audio track on (beats defaults.video.no_audio). "
        "Distinct from --audio, which supplies an input audio file.",
    )
    # Media inputs (#18). Each accepts a local file path OR an http(s)/data URL;
    # local files are encoded to a `data:` URL. See _collect_media below.
    p.add_argument(
        "--image", default=None, metavar="PATH|URL",
        help="Start-frame image for image-to-video (local file or URL).",
    )
    p.add_argument(
        "--image-strength", type=_numeric.finite_float, default=None,
        metavar="N", help="Image conditioning strength (0-1; model-dependent).",
    )
    p.add_argument(
        "--end-image", default=None, dest="end_image", metavar="PATH|URL",
        help="End-frame image for models that support transitions.",
    )
    p.add_argument(
        "--video", default=None, metavar="PATH|URL",
        help="Input video for video-to-video / upscale models.",
    )
    p.add_argument(
        "--audio", default=None, dest="audio_input", metavar="PATH|URL",
        help="Background-music audio input, e.g. WAV/MP3 (distinct from --no-audio).",
    )
    p.add_argument(
        "--reference-image", action="append", default=None, dest="reference_image",
        metavar="PATH|URL",
        help=f"Reference image for character/style consistency (repeatable, up to {REF_IMAGE_MAX}).",
    )
    p.add_argument(
        "--reference-video", action="append", default=None, dest="reference_video",
        metavar="PATH|URL",
        help=f"Reference video (repeatable, up to {REF_VIDEO_MAX}).",
    )
    p.add_argument(
        "--reference-audio", action="append", default=None, dest="reference_audio",
        metavar="PATH|URL",
        help=f"Reference audio (repeatable, up to {REF_AUDIO_MAX}); must accompany a "
             "reference image or video.",
    )
    p.add_argument(
        "--scene-image", action="append", default=None, dest="scene_image",
        metavar="PATH|URL",
        help=f"Scene reference image (@Image1.., repeatable, up to {SCENE_MAX}).",
    )
    p.add_argument(
        "--reference-video-duration", type=_numeric.finite_float, default=None,
        dest="reference_video_duration", metavar="SECONDS",
        help="Aggregate reference-video duration (s); sent to the quote for R2V pricing.",
    )
    p.add_argument(
        "--element", action="append", default=None, metavar="JSON",
        help="Advanced @Element as a JSON object (frontal_image_url / "
             f"reference_image_urls / video_url), repeatable up to {ELEMENTS_MAX}. "
             "Local paths inside are encoded like the other media flags.",
    )
    p.add_argument("--output", "-o", type=Path, default=None)
    p.add_argument("--yes", "-y", action="store_true", default=None)
    p.add_argument("--background", action="store_true")
    p.add_argument("--dry-run", action="store_true")
    _shared.add_cleanup_flag(p, section="video", endpoint="/video/complete")
    p.add_argument(
        "--max-spend",
        type=_numeric.non_negative_float,
        default=None,
        metavar="USD",
        help="Refuse to queue if the quote exceeds this USD cap.",
    )
    _shared.add_balance_flag(p)
    _shared.add_poll_flags(p, section="video",
                           interval=config.VIDEO_POLL_INTERVAL_SEC,
                           max_wait=config.VIDEO_POLL_MAX_WAIT_SEC)
    p.set_defaults(handler=_run_generate)


def register_status(subparsers) -> None:
    sp = subparsers.add_parser(
        "video-status",
        help="Fetch a previously-backgrounded video job by queue_id.",
        description=(
            "Polls /video/retrieve for an already-queued job (typically from "
            "`venice video ... --background`) and downloads the media when ready. "
            "Current jobs resolve private download metadata from the local registry."
        ),
    )
    sp.add_argument("queue_id")
    sp.add_argument(
        "--model",
        default=None,
        help="Model used for the job (default: catalog 'default'-trait model).",
    )
    sp.add_argument(
        "--download-url",
        default=None,
        dest="download_url",
        help="Deprecated: presigned URL for a job queued before v0.83.10.",
    )
    sp.add_argument("--output", "-o", type=Path, default=None)
    _shared.add_cleanup_flag(sp, section="video", endpoint="/video/complete")
    _shared.add_poll_flags(sp, section="video",
                           interval=config.VIDEO_POLL_INTERVAL_SEC,
                           max_wait=config.VIDEO_POLL_MAX_WAIT_SEC)
    sp.set_defaults(handler=_run_status)


def _shared_params(args) -> dict:
    """Params accepted by both /video/quote and /video/queue."""
    extra: dict = {"duration": args.duration}
    if args.resolution:
        extra["resolution"] = args.resolution
    if args.aspect_ratio:
        extra["aspect_ratio"] = args.aspect_ratio
    if args.no_audio:
        extra["audio"] = False
    return extra


def quote_body(model: str, shared: dict, media: dict) -> dict:
    body = {"model": model}
    body.update(shared)
    body.update(media)
    return body


def validate_queue_options(prompt, negative_prompt=None, image_strength=None) -> None:
    """Validate queue-only fields before catalog, quote, or paid requests."""
    if not isinstance(prompt, str) or not prompt.strip():
        raise ValueError("prompt is required")
    if len(prompt) > MAX_PROMPT:
        raise ValueError(f"prompt exceeds {MAX_PROMPT} chars")
    if negative_prompt is not None:
        if not isinstance(negative_prompt, str):
            raise ValueError("negative_prompt must be a string")
        if len(negative_prompt) > MAX_PROMPT:
            raise ValueError(f"negative_prompt exceeds {MAX_PROMPT} chars")
    if image_strength is not None:
        strength = _numeric.finite_float(image_strength)
        if not 0 <= strength <= 1:
            raise ValueError("image_strength must be between 0 and 1")


def queue_body(
    model: str, prompt: str, shared: dict, media: dict, negative_prompt=None,
    image_strength=None,
) -> dict:
    validate_queue_options(prompt, negative_prompt, image_strength)
    body = {"model": model, "prompt": prompt}
    body.update(shared)
    if negative_prompt:
        body["negative_prompt"] = negative_prompt
    if image_strength is not None:
        body["image_strength"] = _numeric.finite_float(image_strength)
    body.update(media)
    return body


def job_body(model: str, queue_id: str) -> dict:
    return {"model": model, "queue_id": queue_id}


def _constraint_values(constraints: dict, field: str, model: str) -> Tuple[str, ...]:
    values = constraints.get(field)
    if (
        not isinstance(values, list)
        or any(not isinstance(value, str) or not value.strip() for value in values)
    ):
        raise ValueError(
            f"live video catalog entry for {model!r} has invalid "
            f"constraints.{field}"
        )
    return tuple(values)


def validate_model_options(
    models,
    model: str,
    *,
    duration: str,
    resolution: Optional[str] = None,
    aspect_ratio: Optional[str] = None,
) -> None:
    """Validate request choices against one selected live video catalog entry.

    Unlike the generic model resolver, generation cannot proceed with an explicit
    model when the catalog is unavailable: the catalog is the authority for these
    model-specific values, and guessing could reach a paid request with stale
    options.
    """
    if models is None:
        raise ValueError("could not fetch the live video catalog")

    entry = next(
        (
            item
            for item in models
            if isinstance(item, dict) and item.get("id") == model
        ),
        None,
    )
    if entry is None:
        raise ValueError(f"model {model!r} is not in the live video catalog")
    spec = entry.get("model_spec")
    constraints = spec.get("constraints") if isinstance(spec, dict) else None
    if not isinstance(constraints, dict):
        raise ValueError(
            f"live video catalog entry for {model!r} has no constraints object"
        )

    available = {
        "duration": _constraint_values(constraints, "durations", model),
        "resolution": _constraint_values(constraints, "resolutions", model),
        "aspect ratio": _constraint_values(constraints, "aspect_ratios", model),
    }
    requested = {
        "duration": duration,
        "resolution": resolution,
        "aspect ratio": aspect_ratio,
    }
    for label, value in requested.items():
        if value is None:
            if label == "duration":
                raise ValueError("duration must be a non-empty string")
            continue
        if not isinstance(value, str) or not value.strip():
            raise ValueError(f"{label} must be a non-empty string")
        choices = available[label]
        if value not in choices:
            if choices:
                suffix = "choose from " + ", ".join(choices)
            else:
                suffix = f"{model!r} advertises no {label} values"
            raise ValueError(
                f"{label} {value!r} is not supported by {model!r}; {suffix}"
            )


def _is_url(value: str) -> bool:
    return value.startswith(("http://", "https://", "data:"))


def _resolve_media(value: str, *, kind: str, path_authority=None):
    """Resolve one media input to a URL string. A value that is already an
    http(s)/data URL passes through; anything else is a local file that is
    size-checked and encoded to a `data:` URL. Returns (url_or_None, rc_or_None).
    """
    if _is_url(value):
        return value, None
    detected_mime = None
    if path_authority is not None:
        try:
            path, detected_mime = path_authority.resolve(
                value, kind=kind, max_bytes=MEDIA_LIMITS[kind]
            )
        except _shared.MediaPathError as e:
            print(f"video: {e}", file=sys.stderr)
            return None, 2
    else:
        path = Path(value)
    if not path.is_file():
        print(f"video: input file not found: {value}", file=sys.stderr)
        return None, 2
    size = path.stat().st_size
    if size == 0:
        print(f"video: input {value} is empty", file=sys.stderr)
        return None, 2
    limit = MEDIA_LIMITS[kind]
    if size > limit:
        print(
            f"video: input {value} is {size} bytes; {kind} inputs must be "
            f"< {limit // (1024 * 1024)} MB",
            file=sys.stderr,
        )
        return None, 2
    return _shared.encode_data_url(
        path, default_mime=DEFAULT_MIME[kind], detected_mime=detected_mime
    ), None


def _resolve_media_list(
    values, *, kind: str, cap: int, flag: str, path_authority=None
):
    """Resolve a repeatable media flag. Returns (list_or_None, rc_or_None);
    (None, None) when the flag was not given."""
    if values is None:
        return None, None
    if len(values) > cap:
        print(f"video: at most {cap} {flag}", file=sys.stderr)
        return None, 2
    out = []
    for value in values:
        url, rc = _resolve_media(value, kind=kind, path_authority=path_authority)
        if rc is not None:
            return None, rc
        out.append(url)
    return out, None


def _resolve_elements(raw_list, *, path_authority=None):
    """Parse `--element` JSON objects, resolving any media paths inside. Returns
    (list_or_None, rc_or_None). Unknown keys pass through verbatim so the JSON
    escape hatch stays forward-compatible with the schema."""
    if raw_list is None:
        return None, None
    if len(raw_list) > ELEMENTS_MAX:
        print(f"video: at most {ELEMENTS_MAX} --element", file=sys.stderr)
        return None, 2
    out = []
    for raw in raw_list:
        try:
            el = json.loads(raw)
        except (ValueError, TypeError) as e:
            print(f"video: --element is not valid JSON: {e}", file=sys.stderr)
            return None, 2
        if not isinstance(el, dict):
            print("video: --element must be a JSON object", file=sys.stderr)
            return None, 2
        resolved = dict(el)  # keep any unknown keys as-is
        for key, kind in (("frontal_image_url", "image"), ("video_url", "video")):
            if el.get(key) is not None:
                url, rc = _resolve_media(
                    el[key], kind=kind, path_authority=path_authority
                )
                if rc is not None:
                    return None, rc
                resolved[key] = url
        refs = el.get("reference_image_urls")
        if refs is not None:
            if not isinstance(refs, list):
                print("video: element reference_image_urls must be a list", file=sys.stderr)
                return None, 2
            urls, rc = _resolve_media_list(
                refs, kind="image", cap=ELEMENT_REF_IMAGE_MAX,
                flag="element reference_image_urls",
                path_authority=path_authority,
            )
            if rc is not None:
                return None, rc
            resolved["reference_image_urls"] = urls
        out.append(resolved)
    return out, None


def _collect_media(args, *, path_authority=None):
    """Resolve every media input up front (before any spend). Returns
    (quote_media, queue_media, rc). `quote_media` holds fields valid on
    /video/quote (video_url + reference_video_total_duration); `queue_media`
    holds the /video/queue-only fields. On any failure returns (None, None, rc).
    """
    quote_media: dict = {}
    queue_media: dict = {}

    # Single-value inputs: (arg attr, kind, queue field, also-in-quote?)
    for attr, kind, field, in_quote in (
        ("image", "image", "image_url", False),
        ("end_image", "image", "end_image_url", False),
        ("audio_input", "audio", "audio_url", False),
        ("video", "video", "video_url", True),  # valid on both endpoints
    ):
        value = getattr(args, attr, None)
        if value is None:
            continue
        url, rc = _resolve_media(
            value, kind=kind, path_authority=path_authority
        )
        if rc is not None:
            return None, None, rc
        queue_media[field] = url
        if in_quote:
            quote_media[field] = url

    # Repeatable array inputs (queue-only): (arg attr, kind, cap, flag, field)
    for attr, kind, cap, flag, field in (
        ("reference_image", "image", REF_IMAGE_MAX, "--reference-image", "reference_image_urls"),
        ("reference_video", "video", REF_VIDEO_MAX, "--reference-video", "reference_video_urls"),
        ("reference_audio", "audio", REF_AUDIO_MAX, "--reference-audio", "reference_audio_urls"),
        ("scene_image", "image", SCENE_MAX, "--scene-image", "scene_image_urls"),
    ):
        urls, rc = _resolve_media_list(
            getattr(args, attr, None), kind=kind, cap=cap, flag=flag,
            path_authority=path_authority,
        )
        if rc is not None:
            return None, None, rc
        if urls is not None:
            queue_media[field] = urls

    elements, rc = _resolve_elements(
        getattr(args, "element", None), path_authority=path_authority
    )
    if rc is not None:
        return None, None, rc
    if elements is not None:
        queue_media["elements"] = elements

    # Reference-video total duration -> quote only (R2V pricing tier).
    dur = getattr(args, "reference_video_duration", None)
    if dur is not None:
        quote_media["reference_video_total_duration"] = dur

    return quote_media, queue_media, None


def _run_generate(args) -> int:
    userconfig.apply_defaults(args, "video")
    # #57 Class C1: built-in literal last, before the quote body is built.
    userconfig.apply_literals(args, duration=DEFAULT_VIDEO_DURATION)
    args.poll_interval, args.max_wait = _shared.resolve_poll(
        args.poll_interval, args.max_wait, label="video",
        interval=config.VIDEO_POLL_INTERVAL_SEC,
        max_wait_default=config.VIDEO_POLL_MAX_WAIT_SEC)
    if not args.prompt:
        print("video: prompt required (or use: venice video-status <id>)", file=sys.stderr)
        return 2
    try:
        validate_queue_options(
            args.prompt, args.negative_prompt, getattr(args, "image_strength", None)
        )
    except ValueError as e:
        print(f"video: {e}", file=sys.stderr)
        return 2

    client, rc = _queue.build_client()
    if rc != 0:
        return rc

    models = _models.catalog(client, "video")
    if models is None:
        print(
            "video: could not fetch the live video catalog; cannot validate "
            "model-specific options",
            file=sys.stderr,
        )
        return 2
    model, rc = _models.resolve_model(
        args.model, models, label="video", noun="video model",
        config_key="defaults.video.model",
    )
    if rc is not None:
        return rc

    try:
        validate_model_options(
            models,
            model,
            duration=args.duration,
            resolution=args.resolution,
            aspect_ratio=args.aspect_ratio,
        )
    except ValueError as e:
        print(f"video: {e}", file=sys.stderr)
        return 2

    quote_media, queue_media, rc = _collect_media(args)
    if rc is not None:
        return rc

    extra = _shared_params(args)
    quote_request = quote_body(model, extra, quote_media)
    try:
        quote = client.post_json("/video/quote", quote_request)
    except VeniceAPIError as e:
        print(f"quote rejected: {e}", file=sys.stderr)
        return _queue.status_to_exit(e)

    try:
        quote_value = _shared.quote_cost(quote)
    except ValueError as e:
        print(f"video: {e}", file=sys.stderr)
        return 2
    label = f"model={model}, duration={args.duration}"
    if args.resolution:
        label += f", {args.resolution}"
    _shared.print_estimate(quote_value, label)
    _shared.print_balance_and_remaining(client, quote_value, show=not args.no_balance)

    if _shared.over_budget(quote_value, args.max_spend):
        print(
            f"video: quote {billing.format_usd(quote_value)} exceeds "
            f"--max-spend {billing.format_usd(args.max_spend)}; aborting",
            file=sys.stderr,
        )
        return 1

    if args.dry_run:
        return 0

    if not args.background:
        rc = _shared.confirm_or_exit(args.yes)
        if rc is not None:
            return rc

    queue_request = queue_body(
        model, args.prompt, extra, queue_media, args.negative_prompt,
        getattr(args, "image_strength", None),
    )

    try:
        queued = client.post_json("/video/queue", queue_request)
    except VeniceAPIError as e:
        print(f"queue failed: {e}", file=sys.stderr)
        return _queue.status_to_exit(e)

    queue_id = queued.get("queue_id") or queued.get("id") or ""
    if not queue_id:
        print("queue response missing queue_id: no job handle returned", file=sys.stderr)
        return 5
    download_url = queued.get("download_url") or None

    if download_url:
        try:
            _video_jobs.remember(queue_id, model, download_url)
        except _video_jobs.VideoJobStoreError as e:
            print(
                f"video: queued as {queue_id}, but could not save private "
                f"retrieval metadata: {_private_download_error(e, download_url)}; "
                "check later with: "
                f"{_status_retry_hint(queue_id, model)}",
                file=sys.stderr,
            )
            if args.background:
                return 9

    if args.background:
        sys.stdout.write(queue_id + "\n")
        sys.stdout.flush()
        msg = f"queued as {queue_id}; fetch with: venice video-status {queue_id} --model {model}"
        print(msg, file=sys.stderr)
        return 0

    return _retrieve_and_save(
        client, model, queue_id, download_url,
        args.output, args.poll_interval, args.max_wait, bool(args.no_cleanup),
    )


def _run_status(args) -> int:
    # #57 Class B: status shares its parent's section, so a config default like
    # defaults.video.no_cleanup applies to `venice video` and `venice
    # video-status` alike rather than only the former. EXCEPT `model`: here it is
    # job identity (it is sent in the /video/retrieve body), not a preference, so
    # defaults.video.model must not retarget a job that was queued with another.
    queued_model = args.model
    userconfig.apply_defaults(args, "video")
    args.model = queued_model
    # #57 Class C2: the cadence literals, AFTER the model restore above so the
    # two config layers can't interleave.
    args.poll_interval, args.max_wait = _shared.resolve_poll(
        args.poll_interval, args.max_wait, label="video-status",
        interval=config.VIDEO_POLL_INTERVAL_SEC,
        max_wait_default=config.VIDEO_POLL_MAX_WAIT_SEC)
    client, rc = _queue.build_client()
    if rc != 0:
        return rc
    model = args.model
    if not model:
        models = _models.catalog(client, "video")
        # #27: deliberately NO config_key here. The model restore above means
        # defaults.video.model can never fill args.model on this path, so
        # "set one permanently with..." would advertise a key that does nothing.
        model, rc = _models.resolve_model(
            args.model, models, label="video", noun="video model"
        )
        if rc is not None:
            return rc
    download_url = args.download_url
    if not download_url:
        try:
            download_url = _video_jobs.lookup(args.queue_id, model)
        except _video_jobs.VideoJobStoreError as e:
            print(
                "video-status: cannot read private retrieval metadata: "
                f"{e}; retry with: {_status_retry_hint(args.queue_id, model)}",
                file=sys.stderr,
            )
            return 9
    return _retrieve_and_save(
        client, model, args.queue_id, download_url,
        args.output, args.poll_interval, args.max_wait, bool(args.no_cleanup),
    )


class NoVideoStream(Exception):
    """A job reported COMPLETED but returned no video bytes and no `download_url`
    is known to fetch them from."""


def retrieve_bytes(
    client, model, queue_id, *,
    poll_interval, max_wait, download_url=None, on_tick=None, download_dir=None,
) -> Tuple[str, Union[bytes, Path], int]:
    """Poll until ready and return ``(ctype, bytes-or-temp-path, byte_count)``.

    Print-free core of `_retrieve_and_save`: the bare poll plus the VPS-model
    download-url fallback, with no stderr or cleanup -- so callers
    that own stdout (e.g. the MCP stdio server) can reuse it without corrupting
    their transport. Non-VPS models stream the mp4 straight from /video/retrieve;
    VPS-backed models report COMPLETED (JSON) and the mp4 is fetched from the
    presigned `download_url`.

    Raises VeniceAPIError on a terminal API error, TimeoutError on `max_wait`,
    and NoVideoStream when a COMPLETED job yields no bytes and no download_url.
    """
    ctype, payload = client.poll_retrieve(
        "/video/retrieve",
        job_body(model, queue_id),
        interval=poll_interval,
        max_wait=max_wait,
        on_tick=on_tick,
        terminal_statuses=("COMPLETED",),
    )
    if isinstance(payload, (bytes, bytearray)):
        data = bytes(payload)
        return ctype, data, len(data)
    # VPS-backed model: retrieve reported COMPLETED (JSON) -- fetch the mp4.
    if not download_url:
        raise NoVideoStream(queue_id)
    if download_dir is None:
        raise ValueError("download_dir is required for a VPS video download")
    return client.download_url_to_temp(download_url, Path(download_dir))


def _retrieve_and_save(
    client, model, queue_id, download_url, out_arg,
    poll_interval, max_wait, no_cleanup,
) -> int:
    start = time.monotonic()
    retry_hint = _status_retry_hint(queue_id, model)
    staging_hint = _queue.resolve_output_path(
        out_arg, queue_id, ".mp4", prefix="venice-video"
    )
    staged_path: Optional[Path] = None
    try:
        ctype, payload, byte_count = retrieve_bytes(
            client, model, queue_id,
            poll_interval=poll_interval, max_wait=max_wait,
            download_url=download_url, on_tick=_queue.progress_tick(start),
            download_dir=staging_hint.parent,
        )
        if isinstance(payload, Path):
            staged_path = payload
    except VeniceAPIError as e:
        sys.stderr.write("\n")
        print(
            f"retrieve failed: {_private_download_error(e, download_url)}; "
            f"check later with: {retry_hint}",
            file=sys.stderr,
        )
        return _queue.status_to_exit(e)
    except TimeoutError as e:
        sys.stderr.write("\n")
        print(f"{e}; check later with: {retry_hint}", file=sys.stderr)
        return 7
    except NoVideoStream:
        sys.stderr.write("\n")
        print(
            "video: job completed but returned no video stream and no "
            "private download metadata is known; for a pre-v0.83.10 job, re-run "
            f"`{retry_hint} --download-url <url>`.",
            file=sys.stderr,
        )
        return 2
    sys.stderr.write("\n")

    ext, unknown = _queue.ext_for(ctype, VIDEO_EXT_BY_CTYPE, default=".mp4")
    if unknown:
        print(f"warning: unexpected content-type {ctype!r}; saving as .mp4", file=sys.stderr)
    out_path = _queue.resolve_output_path(out_arg, queue_id, ext, prefix="venice-video")

    try:
        if staged_path is not None:
            os.replace(staged_path, out_path)
            staged_path = None
        else:
            out_path.write_bytes(payload)
    except OSError as e:
        print(
            f"could not write {out_path}: {e}; retry with: {retry_hint}",
            file=sys.stderr,
        )
        return 9
    finally:
        if staged_path is not None:
            try:
                staged_path.unlink()
            except OSError:
                pass

    try:
        _video_jobs.forget(queue_id, model)
    except _video_jobs.VideoJobStoreError as e:
        print(f"warning: could not clear private video job metadata: {e}", file=sys.stderr)

    abs_path = out_path.resolve()
    print(str(abs_path))
    print(f"wrote {byte_count} bytes to {abs_path}", file=sys.stderr)

    if not no_cleanup:
        try:
            client.post_json("/video/complete", job_body(model, queue_id))
        except VeniceAPIError as e:
            print(f"warning: cleanup call failed: {e}", file=sys.stderr)
    return 0
