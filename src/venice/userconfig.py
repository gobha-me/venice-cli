"""Persistent, non-secret user config at ~/.config/venice/config.json.

Two things live here:

- ``mcpServers`` -- an MCP server registry (like ``claude mcp add``) that the
  ``venice chat --mcp`` external-MCP client (#21) will load. (The built-in
  tool-calling loop, #15, is in-process and needs no registry.)
- ``defaults`` -- config-backed default flag values so users stop repeating
  ``--model`` / ``-o`` / ``--yes`` / ``--max-spend`` on every call (#17).

Precedence for a flag is CLI > env > config file > argparse default; this module
owns only the "config file" layer. The API key NEVER lives here -- it stays in
``credentials`` (see auth.py). The file is written mode 0600 because an MCP
``env``/``headers`` entry can carry a bearer token.
"""
import inspect
import json
import os
import sys
from pathlib import Path

from . import _numeric, config


class ConfigError(Exception):
    """Config file present but unusable. Message is safe to print."""


def _default_doc() -> dict:
    """A fresh, empty config document (never share a mutable literal)."""
    return {"version": 1, "mcpServers": {}, "defaults": {}}


# --------------------------------------------------------------------------- #
# Read / write
# --------------------------------------------------------------------------- #
def load_config(*, parse_float=float) -> dict:
    """Read config.json tolerantly. Missing or malformed -> a fresh default doc
    plus a one-line stderr warning. NEVER raises -- this runs at the top of every
    command, so a broken file must degrade to "no defaults", not a crash."""
    p = config.CONFIG_FILE
    if not p.exists():
        return _default_doc()
    try:
        doc = json.loads(
            p.read_text(encoding="utf-8"),
            parse_constant=_numeric.reject_json_constant,
            parse_float=parse_float,
        )
    except (OSError, ValueError, ArithmeticError) as e:
        print(f"warning: ignoring unreadable {p}: {e}", file=sys.stderr)
        return _default_doc()
    if not isinstance(doc, dict):
        print(f"warning: ignoring {p}: top level is not a JSON object", file=sys.stderr)
        return _default_doc()
    return doc


def load_config_for_write() -> dict:
    """Like load_config, but raise ConfigError on a present-but-malformed file so
    a mutating command never silently clobbers user data. Absent -> fresh doc."""
    p = config.CONFIG_FILE
    if not p.exists():
        return _default_doc()
    try:
        doc = json.loads(
            p.read_text(encoding="utf-8"),
            parse_constant=_numeric.reject_json_constant,
        )
    except (OSError, ValueError) as e:
        raise ConfigError(f"{p} is unreadable ({e}); fix or remove it first") from None
    if not isinstance(doc, dict):
        raise ConfigError(f"{p} is not a JSON object; fix or remove it first")
    return doc


def save_config(doc: dict) -> Path:
    """Atomically write config.json with mode 0600 (mirrors auth.save_key).
    Raises OSError on a disk failure (callers map that to exit 9)."""
    config.CONFIG_DIR.mkdir(parents=True, exist_ok=True)
    try:
        os.chmod(config.CONFIG_DIR, 0o700)
    except OSError:
        pass

    tmp = config.CONFIG_FILE.with_suffix(".tmp")
    fd = os.open(str(tmp), os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            json.dump(doc, f, indent=2, sort_keys=True, allow_nan=False)
            f.write("\n")
            f.flush()
            os.fsync(f.fileno())
    except Exception:
        try:
            os.unlink(tmp)
        except OSError:
            pass
        raise
    os.replace(tmp, config.CONFIG_FILE)
    try:
        os.chmod(config.CONFIG_FILE, 0o600)
    except OSError:
        pass
    return config.CONFIG_FILE


# --------------------------------------------------------------------------- #
# Dotted-key access (mutates the loaded doc in place; unknown keys survive a
# round-trip because save_config writes the whole doc back).
# --------------------------------------------------------------------------- #
def get_value(doc: dict, dotted: str):
    """Nested lookup by dotted key (e.g. "defaults.chat.model"). KeyError if absent."""
    node = doc
    for part in dotted.split("."):
        if not isinstance(node, dict) or part not in node:
            raise KeyError(dotted)
        node = node[part]
    return node


def set_value(doc: dict, dotted: str, value) -> None:
    """Set a dotted key, creating intermediate tables. ConfigError if an
    intermediate key exists but is not a table."""
    parts = dotted.split(".")
    node = doc
    for part in parts[:-1]:
        nxt = node.get(part)
        if nxt is None:
            nxt = {}
            node[part] = nxt
        elif not isinstance(nxt, dict):
            raise ConfigError(f"cannot set {dotted!r}: {part!r} is not a table")
        node = nxt
    node[parts[-1]] = value


def unset_value(doc: dict, dotted: str) -> bool:
    """Delete a dotted key. Returns True if it existed, False otherwise."""
    parts = dotted.split(".")
    node = doc
    for part in parts[:-1]:
        if not isinstance(node, dict) or part not in node:
            return False
        node = node[part]
    if isinstance(node, dict) and parts[-1] in node:
        del node[parts[-1]]
        return True
    return False


# --------------------------------------------------------------------------- #
# MCP server registry helpers
# --------------------------------------------------------------------------- #
def mcp_map(doc: dict) -> dict:
    m = doc.get("mcpServers")
    return m if isinstance(m, dict) else {}


def mcp_get(doc: dict, name: str):
    return mcp_map(doc).get(name)


def mcp_add(doc: dict, name: str, entry: dict) -> None:
    servers = doc.get("mcpServers")
    if not isinstance(servers, dict):
        servers = {}
        doc["mcpServers"] = servers
    servers[name] = entry


def mcp_remove(doc: dict, name: str) -> bool:
    servers = doc.get("mcpServers")
    if isinstance(servers, dict) and name in servers:
        del servers[name]
        return True
    return False


# --------------------------------------------------------------------------- #
# Shell allow/deny policy (issue #33)
# --------------------------------------------------------------------------- #
def shell_policy(doc: dict) -> dict:
    """Read the top-level ``shell`` policy section (single source of truth for both
    `venice chat --shell` and `venice code`'s `run` tool). Returns
    ``{"allow": [...], "deny": [...]}`` -- string lists, empty when unset/malformed.

    Mirrors :func:`mcp_map`: a non-`defaults` top-level section with its own reader
    (it isn't a per-command preference, so it doesn't flow through `apply_defaults`).
    ``venice config set shell.deny '["rm *"]'`` round-trips through the generic
    dotted-key store with no extra plumbing.
    """
    section = doc.get("shell")
    if not isinstance(section, dict):
        return {"allow": [], "deny": []}
    return {
        "allow": _as_list(section["allow"]) if section.get("allow") else [],
        "deny": _as_list(section["deny"]) if section.get("deny") else [],
    }


def browser_policy(doc: dict) -> dict:
    """Read operator-owned browser network authority.

    Mirrors :func:`shell_policy` (a non-`defaults` top-level section with its own reader);
    ``venice config set browser.deny '["*.internal"]'`` round-trips through the generic
    dotted-key store with no extra plumbing. Private access requires both an exact
    hostname and an address range, keeping the two grants independently auditable.
    """
    section = doc.get("browser")
    if not isinstance(section, dict):
        return {"allow": [], "deny": [], "private_hosts": [], "private_ranges": []}
    return {
        "allow": _as_list(section["allow"]) if section.get("allow") else [],
        "deny": _as_list(section["deny"]) if section.get("deny") else [],
        "private_hosts": _as_list(section["private_hosts"])
        if section.get("private_hosts") else [],
        "private_ranges": _as_list(section["private_ranges"])
        if section.get("private_ranges") else [],
    }


def roots_policy(doc: dict) -> dict:
    """Read the top-level ``roots`` policy section: the extra writable / read-only
    project roots for `venice code`'s file tools (#76). Returns
    ``{"allow": [...], "deny": [...]}`` -- string lists (directory paths), empty
    when unset/malformed.

    Mirrors :func:`shell_policy`/:func:`browser_policy` (a non-`defaults` top-level
    section with its own reader): ``allow`` roots are readable **and** writable in
    addition to the startup root; ``deny`` roots are excluded from writes (deny wins,
    so a deny root nested under an allow root is readable but not writable). Round-trips
    through the generic dotted-key store: ``venice config set roots.deny '["*/vendor"]'``.
    The agent can also widen the set at runtime with the ``attach_root`` tool; this is
    the startup floor.
    """
    section = doc.get("roots")
    if not isinstance(section, dict):
        return {"allow": [], "deny": []}
    return {
        "allow": _as_list(section["allow"]) if section.get("allow") else [],
        "deny": _as_list(section["deny"]) if section.get("deny") else [],
    }


# --------------------------------------------------------------------------- #
# #17 default-flag loader
# --------------------------------------------------------------------------- #
def _as_path(v):
    return Path(str(v)).expanduser()


def _as_bool(v):
    if isinstance(v, bool):
        return v
    if isinstance(v, str):
        return v.strip().lower() in ("1", "true", "yes", "on")
    return bool(v)


def _as_list(v):
    """A config default that feeds an ``action="append"`` flag: pass a JSON list
    through, wrap a bare string as a single-element list."""
    if isinstance(v, list):
        return [str(x) for x in v]
    return [str(v)]


def _as_object_list(v):
    """Preserve a JSON object array for structured repeatable API inputs."""
    values = v if isinstance(v, list) else [v]
    if any(not isinstance(item, dict) for item in values):
        raise ValueError("expected a JSON object or array of objects")
    return [dict(item) for item in values]


def _exact_int(v):
    """int(), but refusing a value that would lose information.

    Plain `int` silently truncates: `int(24.9)` is 24, so a config
    `bit_depth: 24.9` would master at 24-bit while `--bit-depth 24.9` exits 2 on
    argparse's `type=int`. That inverts this layer's rule -- config must never be
    able to set a value the command line would refuse. A float that IS integral
    (`24.0`, which is what a JSON writer may emit) is still accepted. (#57 C2)
    """
    if isinstance(v, bool):  # bool is an int subclass; never a sensible count
        raise ValueError("expected an integer")
    val = int(v)  # raises TypeError/ValueError for junk, as callers expect
    if isinstance(v, float) and val != v:
        raise ValueError(f"expected a whole number, got {v!r}")
    return val


def _non_negative(cast):
    """Coercer for a numeric key where a negative value is never meaningful.

    This belongs in the coercer layer, NOT in a handler, because the two config
    surfaces are separate: a range check on the argparse path protects only the
    CLI, while `config_defaults_for` feeds these SAME rows to the agent/MCP tool
    impls. A negative `max_wait` there is expensive rather than merely wrong --
    `_queue_media` has already POSTed `/audio/queue`, so the job is queued and
    CHARGED, and `poll_retrieve`'s deadline is then already in the past, so the
    first poll abandons it. A negative `poll_interval` reaches `time.sleep()`.

    Raising ValueError routes into the warn-and-skip path both callers already
    have, leaving the dest None so the built-in default applies -- the same
    "degrade, never crash" contract as `_one_of`. (#57 Class C2)
    """
    def _check(v):
        val = cast(v)
        if val < 0:
            raise ValueError("must be >= 0")
        return val

    return _check


def _positive(cast):
    """Like :func:`_non_negative`, but zero is meaningless too.

    The distinction is per-key and load-bearing: `max_wait=0` is a single
    non-blocking probe and `loop_crossfade=0` is "no crossfade", both real
    settings -- but a 0 Hz `sample_rate` is not a setting, it is `-ar 0` in the
    ffmpeg argv, discovered only after the media is paid for. (#57 Class C2)
    """
    def _check(v):
        val = cast(v)
        if val <= 0:
            raise ValueError("must be > 0")
        return val

    return _check


def _one_of(module: str, attr: str, cast=str):
    """Coercer factory for a config key whose flag carries argparse ``choices=``.

    The config layer does no membership validation, so without this a typo like
    ``defaults.sfx.model = "bogus"`` reaches ``SFX_MODELS[model]`` as a raw
    KeyError traceback -- something the command line itself cannot do (argparse
    exits 2 with "invalid choice"). Config must never be able to do what the CLI
    can't. Raising ValueError routes the bad value into `apply_defaults`' existing
    warn-and-skip path, leaving the dest None so the built-in literal applies --
    the same "degrade to no defaults, never crash" contract `load_config` keeps.
    (#57 Class C)

    The allowed set is resolved LAZILY inside the closure: every command module
    imports this one, so a module-scope import would be a cycle and would take
    `venice --help` down with it. By the time a coercer runs we are already
    inside a command, so the import is free.

    That laziness makes the reference stringly-typed, and a stale one would raise
    ImportError/AttributeError -- which callers do NOT catch (they expect only
    TypeError/ValueError), turning this module's "degrade, never crash" contract
    into a traceback for every user with that key set. So a broken reference is
    re-raised as ValueError: the key degrades to its built-in default and says so
    on stderr, instead of taking the command down. `test_config` resolves every
    row so a stale string fails CI long before it reaches anyone.

    `cast` is the member type of the choices collection, and defaults to `str`
    because every choice set in the tree was string-valued until `--bit-depth`
    (`choices=(16, 24, 32)`). Without it this coercer is unusable for an int
    choice set in two separate ways: `str(24)` never matches the int member `24`,
    so EVERY legal value is rejected, and building the error message blows up on
    `', '.join` before it can say so. (#57 Class C2)
    """
    def coerce(v):
        import importlib

        # Resolve BEFORE casting: a bad `cast` must not mask a stale reference,
        # which is what `test_every_one_of_row_resolves_to_a_real_collection`
        # probes for -- its throwaway value would otherwise die at the cast and
        # never touch the module attribute.
        try:
            allowed = getattr(importlib.import_module(module), attr)
        except (ImportError, AttributeError) as e:  # pragma: no cover - see above
            raise ValueError(f"choices {module}.{attr} unavailable ({e})") from None
        legal = ", ".join(sorted(str(x) for x in allowed))
        try:
            val = cast(v)
        except (TypeError, ValueError):
            raise ValueError(f"expected one of: {legal}") from None
        if val not in allowed:
            raise ValueError(f"expected one of: {legal}")
        return val

    return coerce


# config key -> (argparse dest, coercer). Globals apply to any command that
# declares the flag; a per-command section overrides them.
#
# These maps are deliberately an explicit, fail-closed allow-list. Do not derive
# them from argparse actions: a newly added per-run input, output mode, path, or
# spend-sensitive flag must not silently become persistent configuration. The
# parser-inventory guard in tests/test_config.py requires each new command/flag
# to be classified, so map drift fails CI without granting config authority.
_GLOBAL_MAP = {
    "output_dir": ("output", _as_path),
    "max_spend": ("max_spend", _numeric.non_negative_float),
    "yes": ("yes", _as_bool),
    # #57 Class B: `--no-balance`/`--balance` is tri-state (default None) on all
    # eight spend-incurring commands. A global rather than eight sections -- the
    # `hasattr` guard in `apply_defaults` skips commands that don't declare it,
    # and `resolve_default` still lets `defaults.<cmd>.no_balance` override this.
    # Deliberately NOT in `_COMMAND_MAP`: no agent tool prints a balance.
    "no_balance": ("no_balance", _as_bool),
    # #57 Class C2: the shared audio mastering chain. `audio_post.add_master_flags`
    # registers these five on `master`, `sfx` and `music` alike -- ONE chain in
    # three places -- so they are globals rather than three duplicated sections,
    # the same reasoning as `no_balance` above. The `hasattr` guard in
    # `apply_defaults` skips every command that doesn't declare them (verified:
    # exactly those three do), and `resolve_default` still lets
    # `defaults.sfx.lufs` override the global with NO `_COMMAND_MAP` row needed.
    # Deliberately absent from `_COMMAND_MAP`: no agent tool masters anything,
    # and `defaults.master` is already the `venice master` command's SECTION.
    # lufs/true_peak are dB targets and are legitimately NEGATIVE, so they get
    # no sign check. sample_rate and loop_crossfade do: both reach ffmpeg on the
    # same post-spend path as the poll cadence -- `defaults.sample_rate = 0`
    # lands in the pass-2 argv as `-ar 0` only AFTER a sfx/music job has been
    # queued, charged and downloaded. (#57 Class C2)
    "lufs": ("lufs", _numeric.finite_float),
    "true_peak": ("true_peak", _numeric.finite_float),
    "sample_rate": ("sample_rate", _positive(_exact_int)),
    # `--bit-depth` is the only flag in the tree whose `choices=` are ints, hence
    # the cast -- see `_one_of`.
    "bit_depth": ("bit_depth", _one_of("venice.audio_post", "BIT_DEPTHS", _exact_int)),
    "loop_crossfade": ("loop_crossfade", _non_negative(_numeric.finite_float)),
}
_COMMAND_MAP = {
    "chat": {
        "model": ("model", str),
        "system": ("system", str),
        "persona": ("persona", str),
        "temperature": ("temperature", _numeric.finite_float),
        "max_tokens": ("max_tokens", int),
        "web_search": ("web_search", _one_of("venice.commands.chat", "WEB_SEARCH_CHOICES")),
        "character": ("character", str),
        "tools": ("tools", _as_bool),
        "max_tool_calls": ("max_tool_calls", int),
        "mcp": ("mcp", _as_list),
        "auto_compact": ("auto_compact", _as_bool),
        "compact_threshold": ("compact_threshold", int),
        "compact_keep_turns": ("compact_keep_turns", int),
        "compact_loss_policy": (
            "compact_loss_policy",
            _one_of("venice.commands._compact", "LOSS_POLICY_CHOICES"),
        ),
        "context_archive_max_mib": (
            "context_archive_max_mib", _positive(_exact_int),
        ),
        "session_max_spend": ("session_max_spend", _numeric.finite_float),
    },
    "embed": {
        "model": ("model", str),
        "dimensions": ("dimensions", int),
        "encoding_format": ("encoding_format", str),
        "embed_base_url": ("embed_base_url", str),
        "embed_model": ("embed_model", str),
        "embed_ca_bundle": ("embed_ca_bundle", str),
    },
    "index": {
        "model": ("model", str),
        "dimensions": ("dimensions", int),
        "embed_base_url": ("embed_base_url", str),
        "embed_model": ("embed_model", str),
        "embed_ca_bundle": ("embed_ca_bundle", str),
        "batch": ("batch", int),
        "chunk_lines": ("chunk_lines", int),
        "chunk_overlap": ("chunk_overlap", int),
        "exclude": ("exclude", _as_list),
    },
    "search": {
        "top_k": ("top_k", int),
        "embed_ca_bundle": ("embed_ca_bundle", str),
    },
    "code": {
        "model": ("model", str),
        "system": ("system", str),
        "root": ("root", str),
        "auto": ("auto", _as_bool),
        "assets": ("assets", _as_bool),
        "scout": ("scout", _as_bool),  # #52: opt-in read-only scout subagent
        "spawn": ("spawn", _as_bool),  # #52 slice 2: opt-in write-capable worker subagent
        "spawn_max_spend": ("spawn_max_spend", _numeric.finite_float),  # #52: per-worker media USD cap
        "subagent_max_tokens": ("subagent_max_tokens", int),  # #52: per-subagent token cap
        "planner": ("planner", _as_bool),  # #52: planner harness (implies scout/spawn/memory)
        "parallel": ("parallel", _as_bool),  # #52: concurrent scout/spawn dispatch
        "web_search": ("web_search", _as_bool),  # #77: opt-in web-discovery rail
        "web_search_model": ("web_search_model", str),  # #77: supportsWebSearch model override
        "max_tool_calls": ("max_tool_calls", int),
        "exec_timeout": ("exec_timeout", int),
        "auto_compact": ("auto_compact", _as_bool),
        "compact_threshold": ("compact_threshold", int),
        "compact_keep_turns": ("compact_keep_turns", int),
        "compact_loss_policy": (
            "compact_loss_policy",
            _one_of("venice.commands._compact", "LOSS_POLICY_CHOICES"),
        ),
        "context_archive_max_mib": (
            "context_archive_max_mib", _positive(_exact_int),
        ),
        "session_max_spend": ("session_max_spend", _numeric.finite_float),
        "cache_guard": (
            "cache_guard",
            _one_of("venice.commands._agent", "CACHE_GUARD_CHOICES"),
        ),
        # #80 part 1a: the cold-context reviewer rail. `review_model` is the
        # decorrelation knob -- the reviewer should not be the model that authored.
        "review": ("review", _as_bool),
        "review_model": ("review_model", str),
        "review_rounds": ("review_rounds", int),
    },
    # #80 part 1a: `venice review`. Every row here is a standing preference (which
    # model reviews, how hard to look, what counts as a failure); the per-invocation
    # knobs (--json, --path, the focus positional) stay CLI-only.
    "review": {
        "model": ("model", str),
        "base": ("base", str),
        "rounds": ("rounds", _positive),
        "effort": ("effort", _one_of("venice.commands._review", "EFFORT_CHOICES")),
        "context": ("context", _one_of("venice.commands._review", "CONTEXT_CHOICES")),
        "fail_on": ("fail_on", _one_of("venice.commands._review", "FAIL_ON_CHOICES")),
        "max_diff_chars": ("max_diff_chars", _positive),
        "max_tool_calls": ("max_tool_calls", _positive),
        "subagent_max_tokens": ("subagent_max_tokens", int),
        "exec_timeout": ("exec_timeout", _positive),
    },
    # Standing policy for the model-facing venice_vision tool. `prompt` remains
    # per-call content rather than a durable preference.
    "vision": {
        "mode": (
            "mode",
            _one_of("venice.commands._agent", "VISION_MODE_CHOICES"),
        ),
        "model": ("model", str),
        "max_tokens": ("max_tokens", int),
    },
    "image": {
        "transparent_background": ("transparent_background", _as_bool),
        # `--hide-watermark` / `--safe-mode` are tri-state (default None) so these
        # defaults can win; an explicit CLI flag still wins over config.
        "hide_watermark": ("hide_watermark", _as_bool),
        "safe_mode": ("safe_mode", _as_bool),
        # Sizing / style / passthrough knobs (all default None on the CLI).
        "width": ("width", int),
        "height": ("height", int),
        "aspect_ratio": ("aspect_ratio", str),
        "resolution": ("resolution", str),
        "style_prefix": ("style_prefix", str),
        "preset": ("preset", str),
        "preset_file": ("preset_file", _as_path),
        "negative_prompt": ("negative_prompt", str),
        "cfg_scale": ("cfg_scale", _numeric.finite_float),
        "steps": ("steps", int),
        "style_preset": ("style_preset", str),
        "style_references": ("style_references", _as_object_list),
        "embed_exif_metadata": ("embed_exif_metadata", _as_bool),
        "lora_strength": ("lora_strength", _exact_int),
        "quality": (
            "quality", _one_of("venice.commands.image", "QUALITY_CHOICES")
        ),
        "enable_web_search": ("enable_web_search", _as_bool),
        "disable_prompt_optimization_thinking": (
            "disable_prompt_optimization_thinking", _as_bool
        ),
        "enhance_prompt": ("enhance_prompt", _as_bool),
        # #57 Class C: the valued generation knobs. Their argparse defaults moved
        # to None and the literals now live in `image._run`'s `apply_literals`
        # call, which runs AFTER the --from-json replay merge.
        "model": ("model", str),
        "format": ("format", _one_of("venice.commands.image", "FORMATS")),
        "variants": ("variants", int),
    },
    "image_edit": {
        "transparent_background": ("transparent_background", _as_bool),
        # #57 Class B: tri-stated --safe-mode/--no-safe-mode, matching
        # defaults.image.safe_mode (the dest was renamed off `no_safe_mode` so
        # the two image commands read alike here and on the tool surfaces).
        "safe_mode": ("safe_mode", _as_bool),
        "model": ("model", str),
        "aspect_ratio": (
            "aspect_ratio", _one_of("venice.commands.image_edit", "ASPECT_RATIOS")
        ),
        "resolution": ("resolution", str),  # free-form tier, no argparse choices
        "output_format": (
            "output_format", _one_of("venice.commands.image_edit", "OUTPUT_FORMATS")
        ),
        "quality": (
            "quality", _one_of("venice.commands.image", "QUALITY_CHOICES")
        ),
        "disable_prompt_optimization_thinking": (
            "disable_prompt_optimization_thinking", _as_bool
        ),
        "enhance_prompt": ("enhance_prompt", _as_bool),
    },
    "tts": {
        # Model and format are validated against the live TTS catalog before spend.
        "model": ("model", str),
        "format": ("format", str),
        "voice": ("voice", str),
        "speed": ("speed", _numeric.finite_float),
        # `--play`/`--no-play` is a tri-stated store_true(None)/store_false pair.
        "play": ("play", _as_bool),
    },
    "sfx": {
        # #57 Class C: literals now live in `sfx._run_generate`. Note `model`
        # reaches the GENERATE parser only -- `sfx-status --model` keeps its
        # concrete default because there it is job identity, not a preference.
        "model": ("model", _one_of("venice.commands.sfx", "SFX_MODELS")),
        "duration": ("duration", int),
        "play": ("play", _as_bool),
        # #57 Class B: tri-stated --no-cleanup/--cleanup (CLI-only -- no
        # agent tool exposes a no_cleanup parameter).
        "no_cleanup": ("no_cleanup", _as_bool),
        "master": ("master", _as_bool),
        "loop": ("loop", _as_bool),
        # #57 Class C2: async poll cadence. Sections, not globals: the literals
        # differ per command (video polls slower by design), and only
        # `_COMMAND_MAP` feeds `config_defaults_for`, so `max_wait` reaches
        # `_mcp.sfx_tool` (which declares it) with zero wrapper edits.
        # `poll_interval` is CLI-only -- the tool impls fix their own cadence --
        # the same documented asymmetry as `no_cleanup`.
        # `_non_negative`, not bare float: these rows also feed the agent/MCP
        # tool impls via `config_defaults_for`, where a negative max_wait
        # abandons an already-charged job.
        "poll_interval": ("poll_interval", _non_negative(_numeric.finite_float)),
        "max_wait": ("max_wait", _non_negative(_numeric.finite_float)),
    },
    "music": {
        # #57 Class C: literal now lives in `music._run_generate`. Generate
        # parser only -- `music-status --model` is job identity (see sfx).
        # No `_one_of`: --model has no `choices=` (the catalog is fetched).
        "model": ("model", str),
        # `lyrics` is deliberately CLI-only -- it's per-song content, not a
        # persistent preference.
        "duration": ("duration", int),
        "speed": ("speed", _numeric.finite_float),
        "play": ("play", _as_bool),
        "no_cleanup": ("no_cleanup", _as_bool),  # #57 Class B
        "instrumental": ("instrumental", _as_bool),
        "master": ("master", _as_bool),
        "loop": ("loop", _as_bool),
        # #57 Class C2: async poll cadence. Sections, not globals: the literals
        # differ per command (video polls slower by design), and only
        # `_COMMAND_MAP` feeds `config_defaults_for`, so `max_wait` reaches
        # `_mcp.music_tool` (which declares it) with zero wrapper edits.
        # `poll_interval` is CLI-only -- the tool impls fix their own cadence --
        # the same documented asymmetry as `no_cleanup`.
        # `_non_negative`, not bare float: these rows also feed the agent/MCP
        # tool impls via `config_defaults_for`, where a negative max_wait
        # abandons an already-charged job.
        "poll_interval": ("poll_interval", _non_negative(_numeric.finite_float)),
        "max_wait": ("max_wait", _non_negative(_numeric.finite_float)),
    },
    # #57 Class B: the standalone `venice master` command. Only `loop` -- the
    # valued knobs (--lufs/--true-peak/--sample-rate/--bit-depth/
    # --loop-crossfade) are GLOBALS as of Class C2, because `add_master_flags`
    # puts the same chain on master/sfx/music -- see `_GLOBAL_MAP`. This section
    # holds only what is specific to this command, and (via `resolve_default`)
    # may still override any of those globals for `venice master` alone.
    # No "master" key here: master.py registers the flags with
    # include_toggle=False, so that namespace has no `master` attr.
    # NOTE `defaults.master` is this SECTION; the sfx/music --master toggle
    # is the KEY defaults.sfx.master / defaults.music.master.
    "master": {
        "loop": ("loop", _as_bool),
    },
    "video": {
        "image_strength": ("image_strength", _numeric.finite_float),
        # #57 Class C: literal now lives in `video._run_generate`. `_run_status`
        # already snapshots/restores args.model around apply_defaults, since
        # there the model is job identity rather than a preference.
        # These three are model-specific and validated against the selected
        # model's live catalog constraints before quote/spend.
        "duration": ("duration", str),
        "model": ("model", str),
        "resolution": ("resolution", str),
        "aspect_ratio": ("aspect_ratio", str),
        "negative_prompt": ("negative_prompt", str),
        # #57 Class B: tri-stated --no-audio/--with-audio and --no-cleanup.
        "no_audio": ("no_audio", _as_bool),
        "no_cleanup": ("no_cleanup", _as_bool),
        # #57 Class C2: async poll cadence. Sections, not globals: the literals
        # differ per command (video polls slower by design), and only
        # `_COMMAND_MAP` feeds `config_defaults_for`, so `max_wait` reaches
        # `_mcp.video_tool` (which declares it) with zero wrapper edits.
        # `poll_interval` is CLI-only -- the tool impls fix their own cadence --
        # the same documented asymmetry as `no_cleanup`.
        # `_non_negative`, not bare float: these rows also feed the agent/MCP
        # tool impls via `config_defaults_for`, where a negative max_wait
        # abandons an already-charged job.
        "poll_interval": ("poll_interval", _non_negative(_numeric.finite_float)),
        "max_wait": ("max_wait", _non_negative(_numeric.finite_float)),
    },
    # #57 Class D: `venice balance`, which had no `apply_defaults` call. Only
    # `min` -- `--json`/`--verbose` are per-invocation OUTPUT MODES, not
    # preferences, and stay CLI-only. Caveat worth knowing: `--min` gates the
    # EXIT CODE, so this is the one config key that can make `venice balance`
    # return 1 in a script that never passed the flag. Note a bare top-level
    # `defaults.min` does NOT reach this: globals are an explicit allow-list
    # (see `resolve_default`), and `min` is a per-command preference.
    "balance": {
        "min": ("min", _numeric.finite_float),
    },
    # #57 Class D: `venice contact-sheet`, which had no `apply_defaults` call at
    # all until now. Section name uses an UNDERSCORE (the `image_edit`
    # precedent): dotted config keys split on `.` only, so a hyphenated section
    # would be unreachable from `venice config set`.
    # NOTE `background` here is a COLOR string. The identically-named dest on
    # sfx/music/video is the `--background` store_true, but they never cross --
    # those sections carry no `background` key, and `resolve_default` consults a
    # top-level scalar only for a key some section actually declares.
    # `output` is deliberately absent: the `output_dir` global already covers it,
    # via `_shared.resolve_output`. This command has no agent/MCP tool surface.
    "contact_sheet": {
        "cols": ("cols", _exact_int),
        "cell": ("cell", str),
        "label": ("label", _as_bool),
        "background": ("background", str),
        "padding": ("padding", _exact_int),
        "engine": ("engine", _one_of("venice.image_montage", "ENGINES")),
    },
    "upscale": {
        # #57 Class C: literal now lives in `upscale._run`.
        "scale": ("scale", _numeric.finite_float),
        "creativity": ("creativity", _numeric.finite_float),
    },
    # #71/#127 browser resource defaults; hard caps remain in the implementation.
    "browser": {
        "wait_ms": ("wait_ms", int),
        "timeout": ("timeout", int),
        "max_bytes": ("max_bytes", int),
    },
}


def _resolve_default_with_source(command: str, key: str, doc=None):
    """Return ``(value, dotted_source)`` for a config-backed default.

    ``dotted_source`` names the exact winning key, so callers can distinguish a
    command override (``defaults.chat.max_spend``) from a global fallback
    (``defaults.max_spend``). An absent or explicit JSON ``null`` value is
    unresolved and therefore has no source.
    """
    if doc is None:
        doc = load_config()
    defaults = doc.get("defaults")
    if not isinstance(defaults, dict):
        return None, None
    section = defaults.get(command)
    if isinstance(section, dict) and key in section:
        value = section[key]
        if value is not None:
            return value, f"defaults.{command}.{key}"
        return None, None
    if key not in _GLOBAL_MAP:
        # Globals are an explicit ALLOW-LIST: only a `_GLOBAL_MAP` key may be
        # written as a top-level scalar. Anything a command section declares is
        # a per-command preference and is reachable only as
        # `defaults.<cmd>.<key>`. (#57 Class C2)
        #
        # This used to fall through for any key that didn't NAME a section, so a
        # bare `defaults.max_wait = 60` reached sfx, music AND video alike --
        # silently replacing video's deliberately-longer 900s built-in, which
        # queues and CHARGES for a render and then abandons it. The same
        # fallthrough let a bare `defaults.model` retarget every command with a
        # `model` row. Both were undocumented; the section form still works and
        # is what the README has always shown.
        return None, None
    val = defaults.get(key)
    if isinstance(val, dict):  # a command section, not a global scalar
        return None, None
    return (val, f"defaults.{key}") if val is not None else (None, None)


def resolve_default(command: str, key: str, doc=None):
    """Value for a defaults key, per-command section overriding a global scalar.
    None if unset. `key` is the config key (e.g. "model", "output_dir")."""
    value, _ = _resolve_default_with_source(command, key, doc)
    return value


def config_defaults_for(section: str, impl, doc=None, *, sources=None) -> dict:
    """Config-backed defaults for a tool `impl`, as a kwargs dict (issue #58).

    Only keys in ``_COMMAND_MAP[section]`` (the #57 allow-list) whose ``dest`` the
    `impl` actually accepts are included; each value is coerced. ``doc=None`` (no
    config) or an unknown section yields ``{}``. Never raises -- a bad value is
    skipped so tool building can't be broken by config. Callers layer this UNDER a
    tool's explicit args (precedence: explicit arg > config default > impl hardcoded
    default), the tool-path analogue of the CLI-side :func:`apply_defaults`.

    When ``sources`` is a mutable mapping, each successfully returned kwarg is
    also recorded as ``dest -> exact dotted config key``. This is additive:
    existing callers still receive a plain kwargs dict, while a caller that must
    distinguish host/model input from config can opt into provenance before it
    applies the higher-precedence explicit arguments.
    """
    if doc is None:
        return {}
    section_map = _COMMAND_MAP.get(section)
    if not section_map:
        return {}
    try:
        params = set(inspect.signature(impl).parameters)
    except (TypeError, ValueError):
        return {}
    out: dict = {}
    for key, (dest, coerce) in section_map.items():
        if dest not in params:
            continue  # tool doesn't take this preference
        raw, source = _resolve_default_with_source(section, key, doc)
        if raw is None:
            continue
        try:
            out[dest] = coerce(raw)
            if sources is not None:
                sources[dest] = source
        except (TypeError, ValueError) as e:
            # Skip it -- a bad config value must never break tool building -- but
            # say so. Silence here meant a typo'd key applied on the CLI and
            # inexplicably not inside `venice chat --tools`/`code`/`mcp-serve`,
            # with nothing printed to explain the difference. stderr is safe on
            # every transport: the MCP stdio server owns stdout, not stderr.
            print(
                f"{section}: ignoring invalid config default {key}={raw!r} ({e})",
                file=sys.stderr,
            )
    return out


def rows_for(command: str) -> dict:
    """The key -> (dest, coercer) mapping that applies to `command`: the
    command-agnostic globals, overlaid with the command's own section.

    Public because tests assert "every configurable dest is covered" and must
    ask the real resolver rather than rebuild this by hand -- a hand-copy silently
    exempts any layer added later, which is exactly how the mastering chain
    escaped the pre-C2 `_COMMAND_MAP`-only sweep. (#57 Class C2)
    """
    mapping = dict(_GLOBAL_MAP)
    mapping.update(_COMMAND_MAP.get(command, {}))
    return mapping


def apply_defaults(args, command: str, doc=None, *, coercers=None) -> None:
    """Fill config-backed defaults onto `args`, but only where the dest is still
    None (so an explicit CLI flag always wins -- mirrors image._resolve_preset).
    Never raises: a bad config value is warned about and skipped.

    Successful fills are recorded on ``args._config_sources`` as
    ``dest -> exact dotted config key``. Values already supplied by the CLI, a
    restored session, or an environment layer are not config-sourced and are
    therefore absent from the map.

    ``coercers`` can override value conversion by config key for this invocation.
    """
    if doc is None:
        doc = load_config()
    sources = getattr(args, "_config_sources", None)
    if not isinstance(sources, dict):
        sources = {}
        args._config_sources = sources
    mapping = rows_for(command)
    coercers = coercers or {}
    for key, (dest, coerce) in mapping.items():
        if not hasattr(args, dest):
            continue  # this command doesn't declare the flag
        if getattr(args, dest) is not None:
            continue  # CLI (or an earlier layer) already set it
        raw, source = _resolve_default_with_source(command, key, doc)
        if raw is None:
            continue
        try:
            setattr(args, dest, coercers.get(key, coerce)(raw))
            sources[dest] = source
        except (TypeError, ValueError) as e:
            # Include the coercer's message: for a `choices=` key that is the
            # list of legal values, which is what argparse would have printed.
            # Without it the user is told the value was ignored but not why.
            print(
                f"{command}: ignoring invalid config default {key}={raw!r} ({e})",
                file=sys.stderr,
            )


def apply_literals(args, **literals) -> None:
    """Fill a flag's BUILT-IN literal default, but only where the dest is still
    None -- the last layer of `explicit CLI flag > config file > built-in default`.

    The counterpart to :func:`apply_defaults`. A flag whose argparse default is a
    hardcoded value can never be reached by config, because `apply_defaults` only
    fills a dest that is still None; relocating that default to ``default=None``
    is what opens the flag up, and this is where the literal goes instead.
    (#57 Class C)

    ALWAYS call this AFTER `apply_defaults` -- and, for `image`, after the
    ``--from-json`` replay merge, whose "was this set explicitly?" test compares
    against a virgin parser namespace (see image._apply_replay). Call it BEFORE
    any range check or request-body build that would choke on None.

    `is not None`, never `or`: a config-set ``0`` is a value the user typed, and
    it must reach the command's own validator rather than be silently rewritten
    to the literal.

    Unlike :func:`apply_defaults`, an unknown dest raises rather than being
    skipped. The two have opposite key sets: `apply_defaults` applies the
    command-agnostic ``_GLOBAL_MAP`` to every command, so "this command doesn't
    declare the flag" is a normal skip; the literals here are written by hand in
    the handler that owns the parser, so a dest that isn't there is always a bug
    -- a renamed flag, or a stale kwarg. Silently minting a dead attribute would
    hide it until the real dest blew up somewhere downstream as a None.
    """
    for dest, literal in literals.items():
        if not hasattr(args, dest):
            raise AttributeError(
                f"apply_literals: namespace has no dest {dest!r} -- the flag was "
                "renamed or removed but its literal was left behind"
            )
        if getattr(args, dest) is None:
            setattr(args, dest, literal)
