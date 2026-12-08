"""Interactive multi-turn REPL for `venice chat` (issue #22).

`venice chat` is one-shot by default. With `-i`/`--interactive` -- or simply no
message on an interactive terminal -- it drops into a REPL that holds the
conversation in memory across turns: read a line, append it to the history, run
one completion turn, print the reply, repeat. Streaming is on by default; when
tools are enabled (`--tools`, #15) each turn is an agent turn via
:func:`_agent.run_loop` (non-streamed, matching one-shot `--tools`).

This is purely a loop + state layer over `chat`'s existing request plumbing -- it
adds no new API surface. It reuses ``chat._gen_kwargs`` (per-turn generation
kwargs), ``chat._consume_stream`` (streamed reply accumulation), and
``chat._tools_for`` (built-in tool resolution + capability guard), plus
:func:`_agent.run_loop` and :func:`_models.resolve_model`.

Slash-commands (minimal set): ``/system`` ``/model`` ``/reset`` ``/save``
``/exit`` (plus ``/help`` and the ``/quit`` alias). Transcripts round-trip as a
JSON list of messages via ``--resume FILE`` and ``/save``.

Secret hygiene (AGENTS.md): the REPL prints only model output and message
content; it never echoes the API key. A saved transcript holds only the
``messages`` array (roles + content), never auth material.
"""
from __future__ import annotations

import contextlib
import copy
import json
import os
import shlex
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import List, Optional

from .. import _deadline, config
from . import _agent, _compact, _context_archive, _models, _persona, _session, _shared, _steer

_PROMPT = "you> "
_CONT_PROMPT = "... "  # continuation prompt for /paste block mode (#65)

_HELP = """\
Commands:
  /system [text]   show, or set, the system prompt (reseeds the conversation)
  /persona [name]  load a saved system prompt from ~/.config/venice/personas/ (no name lists them)
  /model [name]    switch model; with no name, show the current one and list the catalog
  /models          list the available models (marks the current and default)
  /auto            auto-accept paid/side-effecting tool calls for following turns
  /manual          confirm each paid/side-effecting tool call (undo /auto)
  /compact [N] [MODEL]
                   summarize older history; optionally use MODEL for this call only
  /context list    list archived evidence metadata (up to 50 entries)
  /context read ID [OFFSET]
                   read up to 32 KiB of exact archived message JSON
  /cost            this session's estimated spend so far + cache hit rate (--session-max-spend caps it)
  /usage           token + cost breakdown for this session (cache-read/write split)
  /reset           clear the conversation (keeps the system prompt)
  /save [file]     write the transcript JSON (default: the --resume file)
  /paste           compose a multi-line message; end with /end (/cancel aborts)
  /edit [text]     compose your next message in $EDITOR (like git commit)
  /help            show this help
  /exit, /quit     leave the REPL
Anything else is sent to the model as your next message."""

# Slash-commands, in help order -- the single source of truth for tab-completion
# (#40). Keep in sync with `_dispatch_slash` and `_HELP`. (/end and /cancel are
# only meaningful inside a /paste block, so they stay out of top-level completion.)
_COMMANDS = (
    "/system", "/persona", "/model", "/models", "/auto", "/manual", "/compact",
    "/context",
    "/cost", "/usage", "/reset", "/save", "/paste", "/edit", "/help", "/exit",
    "/quit",
)


class _TranscriptError(Exception):
    """A --resume transcript file is missing or malformed. Message is printable."""


# --------------------------------------------------------------------------- #
# Transcript I/O (--resume / /save)
# --------------------------------------------------------------------------- #
def _load_transcript(path: str) -> List[dict]:
    p = Path(path)
    try:
        raw = p.read_text(encoding="utf-8")
    except OSError as e:
        raise _TranscriptError(f"cannot read transcript {path}: {e}")
    try:
        data = json.loads(raw)
    except ValueError as e:
        raise _TranscriptError(f"invalid transcript JSON in {path}: {e}")
    if not isinstance(data, list) or not all(
        isinstance(m, dict) and "role" in m for m in data
    ):
        raise _TranscriptError(
            f"transcript {path} must be a JSON list of message objects"
        )
    return data


def _save_transcript(path: str, messages: List[dict]) -> None:
    Path(path).write_text(
        json.dumps(messages, indent=2, default=str, allow_nan=False) + "\n",
        encoding="utf-8",
    )


# --------------------------------------------------------------------------- #
# History state
# --------------------------------------------------------------------------- #
def _seed_messages(args) -> List[dict]:
    """Initial history: a resumed transcript, else an optional system prompt."""
    resume = getattr(args, "resume", None)
    if resume:
        msgs = _load_transcript(resume)
        if args.system and not any(m.get("role") == "system" for m in msgs):
            msgs.insert(0, {"role": "system", "content": args.system})
        return msgs
    if args.system:
        return [{"role": "system", "content": args.system}]
    return []


def _reset_messages(messages: List[dict], system: Optional[str] = None) -> None:
    """Clear history in place, restoring only the authoritative system prompt."""
    messages.clear()
    if system is not None:
        messages.append({"role": "system", "content": system})


def _set_system(messages: List[dict], text: str) -> None:
    if messages and messages[0].get("role") == "system":
        messages[0]["content"] = text
    else:
        messages.insert(0, {"role": "system", "content": text})


def _current_system(messages: List[dict]) -> Optional[str]:
    if messages and messages[0].get("role") == "system":
        return messages[0].get("content")
    return None


def _set_protected_system_messages(state: dict, count: int) -> None:
    """Keep structural system authority synchronized with auto-compaction."""
    state["protected_system_messages"] = count
    budget = state.get("budget")
    if budget is not None:
        budget.protected_system_messages = count


# --------------------------------------------------------------------------- #
# Model listing (#39) + tab-completion (#40)
# --------------------------------------------------------------------------- #
def _format_model_list(models, current: Optional[str]) -> str:
    """One id per line for `/models` and bare `/model`.

    Marks the current model with ``*`` and the catalog's default-trait model with
    a trailing ``(default)``; appends ``model_spec.name`` when present. Reuses the
    already-fetched `models` list (no catalog re-fetch). Returns a printable block.
    """
    if not models:
        return "(model catalog unavailable; pass --model or /model <id> to switch)"
    default = _models.default_model(models)
    lines = []
    for m in models:
        if not isinstance(m, dict):
            continue
        mid = m.get("id")
        if not mid:
            continue
        spec = m.get("model_spec") if isinstance(m.get("model_spec"), dict) else {}
        name = spec.get("name")
        marker = "*" if mid == current else " "
        tags = " (default)" if mid == default else ""
        line = f"  {marker} {mid}{tags}"
        if name:
            line += f"  -- {name}"
        lines.append(line)
    return "\n".join(lines) if lines else "(no models advertised)"


def _format_persona_list() -> str:
    """One persona per line for bare `/persona`, name + first-line description.

    Enumerates only the personas dir (never the config root). Empty/missing dir
    returns a printable hint instead of a list. Returns a stderr-bound block.
    """
    personas = _persona.available()
    if not personas:
        return "(no personas yet; drop a .md in ~/.config/venice/personas/)"
    lines = []
    for name, desc in personas:
        line = f"  {name}"
        if desc:
            line += f"  -- {desc}"
        lines.append(line)
    return "\n".join(lines)


def _make_completer(models, rl):
    """Build a `readline` completer over the slash-commands and model ids (#40).

    `rl` is the readline module (injected so the closure is unit-testable without
    a real terminal). The returned ``completer(text, state)`` completes the leading
    ``/command`` token, and model ids after ``/model ``; it is a no-op on non-slash
    lines so ordinary prose is never auto-completed.
    """
    model_ids = [
        m.get("id") for m in (models or [])
        if isinstance(m, dict) and m.get("id")
    ]

    def completer(text, state):
        buf = rl.get_line_buffer()
        if not buf.lstrip().startswith("/"):
            return None
        # Empty prefix left of the token => we're completing the command word.
        if not buf[: rl.get_begidx()].strip():
            candidates = _COMMANDS
        elif buf.lstrip().split(maxsplit=1)[0].lower() in ("/model", "/compact"):
            candidates = model_ids
        elif buf.lstrip().split(maxsplit=1)[0].lower() == "/persona":
            candidates = [name for name, _ in _persona.available()]
        else:
            candidates = ()
        matches = [c for c in candidates if c.startswith(text)]
        return matches[state] if state < len(matches) else None

    return completer


def _install_completer(rl, models, stack) -> None:
    """Register the tab-completer for the session, restoring the previous one on exit.

    Sets whitespace-only delimiters so a leading ``/command`` is one token, installs
    the `_make_completer` closure, and binds Tab (libedit vs GNU readline). The
    `stack` callback restores the prior completer + delims so we never leak into a
    parent readline context (e.g. a REPL launched from another readline program).
    """
    prev_completer = rl.get_completer()
    prev_delims = rl.get_completer_delims()

    def _restore():
        rl.set_completer(prev_completer)
        rl.set_completer_delims(prev_delims)

    stack.callback(_restore)
    rl.set_completer_delims(" \t\n")
    rl.set_completer(_make_completer(models, rl))
    if "libedit" in (getattr(rl, "__doc__", "") or ""):
        rl.parse_and_bind("bind ^I rl_complete")
    else:
        rl.parse_and_bind("tab: complete")


# --------------------------------------------------------------------------- #
# Multi-line composition (#65)
# --------------------------------------------------------------------------- #
def _read_paste_block() -> Optional[str]:
    """Read a multi-line block for `/paste`. Accumulate raw lines (formatting and
    indentation preserved) until a line that is `/end` (send) or `/cancel` (abort);
    EOF (^D) finishes with what's accumulated, Ctrl-C aborts. Returns the joined
    text, or None when there's nothing to send (cancelled or empty)."""
    lines: List[str] = []
    while True:
        try:
            line = input(_CONT_PROMPT)
        except EOFError:
            print(file=sys.stderr)  # newline after ^D, then send what we have
            break
        except KeyboardInterrupt:
            print("\n(paste cancelled)", file=sys.stderr)
            return None
        stripped = line.strip()
        if stripped == "/end":
            break
        if stripped == "/cancel":
            print("(paste cancelled)", file=sys.stderr)
            return None
        lines.append(line)
    text = "\n".join(lines).strip()
    return text or None


def _compose_in_editor(initial: str = "") -> Optional[str]:
    """Compose a turn in `$EDITOR` (like `git commit`). Opens the user's editor on
    a temp file (optionally pre-seeded with `initial`), reads the saved buffer, and
    returns it. Returns None when the buffer is empty, the editor exits non-zero
    (treated as an abort), or no editor is available."""
    editor = os.environ.get("VISUAL") or os.environ.get("EDITOR") or "vi"
    fd, path = tempfile.mkstemp(suffix=".md", prefix="venice-edit-")
    try:
        with os.fdopen(fd, "w") as fh:
            if initial:
                fh.write(initial)
        try:
            rc = subprocess.call(shlex.split(editor) + [path])
        except (FileNotFoundError, OSError) as e:
            print(f"(could not launch editor {editor!r}: {e}; set $EDITOR)",
                  file=sys.stderr)
            return None
        if rc != 0:
            print(f"(editor exited {rc}; nothing sent)", file=sys.stderr)
            return None
        with open(path, encoding="utf-8") as fh:
            text = fh.read().strip()
        if not text:
            print("(empty; nothing sent)", file=sys.stderr)
            return None
        return text
    finally:
        with contextlib.suppress(OSError):
            os.unlink(path)


# --------------------------------------------------------------------------- #
# One turn
# --------------------------------------------------------------------------- #
def _stream_turn(oai, chat, model: str, messages: List[dict], gen_kwargs: dict):
    """One streamed turn; returns (assistant_message, usage) for replay + budget."""
    kwargs = dict(gen_kwargs)
    kwargs["model"] = model
    kwargs["messages"] = messages
    kwargs["stream"] = True
    kwargs["stream_options"] = {"include_usage": True}
    return chat._consume_stream_message_full(oai.chat.completions.create(**kwargs))


def _do_turn(oai, openai, chat, text, messages, gen_kwargs, state, args) -> None:
    """Run one turn and stamp the wall-clock window it blocked the prompt for (#81).

    This is the "input -> able to type again" seam: `input(_PROMPT)` sits outside it
    in `run`, so time spent thinking at the prompt is excluded for free, and all three
    call sites are covered at once. It is also strictly more accurate than stamping
    inside `run_loop` -- auto-compaction makes its own separate completion (billed to
    the ledger's off-loop bucket as of #101, but never a `run_loop` turn), and it falls
    inside this window automatically.

    The stamp lands in `finally` so the gate-skip, both rollback paths and an
    unexpected exception are all timed; a turn that cost you 40 seconds and then
    raised still cost you 40 seconds. `_autosave` then runs *after*, on a committed
    turn only -- which is why the turn body lives in :func:`_turn` rather than being
    wrapped in place. Python runs a try's `else` clause BEFORE its `finally`, so
    autosaving inside the timed body would persist every session's elapsed exactly
    one turn behind while its token counts were current. The atomic local rewrite
    `_autosave` performs is not meaningfully part of the wait.
    """
    ledger = state.get("ledger")
    t0 = time.monotonic()
    try:
        committed = _turn(oai, openai, chat, text, messages, gen_kwargs, state, args)
    finally:
        if ledger is not None:
            ledger.record_turn(time.monotonic() - t0)
    if committed:
        state.pop("pending_images", None)
        # Committed turn only (the rollback paths return False): persist the
        # session (#47), now including this turn's wall-clock.
        _autosave(state, messages, gen_kwargs)


def _turn(oai, openai, chat, text, messages, gen_kwargs, state, args) -> bool:
    """One turn's body; True when it committed (see :func:`_do_turn` for the window).

    Any failure/interrupt rolls the turn's messages back so the
    persistent history stays a valid, replayable conversation, and the session
    survives (only `/exit`/EOF ends the REPL).

    Auto-compaction (#48): when the session carries a `budget`, an over-budget
    history is summarized BEFORE the completion call, outside the rollback
    window -- a turn failure then rolls back only that turn, not the compaction.
    Tool turns pass the budget to `run_loop`, which compacts between calls and
    observes `usage` itself; streamed turns compact here and observe usage from
    the stream's final chunk. It happens AFTER the spend gate below, not before
    (#101): compaction costs money now, so a capped session must not pay to
    prepare a turn it is about to refuse.
    """
    budget = state.get("budget")
    ledger = state.get("ledger")
    # Spend gate (#66): refuse a new turn once the session cap is hit (the
    # tool-loop gates mid-run; a streamed turn gates here).
    #
    # #101: this now runs BEFORE compaction, where it used to run after. Compaction
    # costs real money as of this issue, so gating second meant a capped session paid
    # to compact and then refused the very turn the compaction was preparing -- and
    # again on the next message, and the next, spending without bound on work it would
    # never use. `run_loop` has always had this order (gate, then compact); this makes
    # the REPL agree. Still outside the rollback window either way: the user message is
    # appended below, after this returns, so a skipped turn leaves nothing behind.
    if ledger is not None and ledger.over():
        print(f"(max-spend reached: {ledger.summary()}; turn skipped)",
              file=sys.stderr)
        return False
    _compact.maybe_compact(
        oai, state["model"], messages, budget, gen_kwargs,
        on_compact=lambda b, a: print(
            f"(auto-compacted history: {b} -> {a} messages)", file=sys.stderr,
        ),
        on_blocked=lambda reason: print(
            f"(auto-compaction refused: {reason})", file=sys.stderr,
        ),
        on_fallback=lambda reason: print(
            f"(auto-compaction recovery: {reason})", file=sys.stderr,
        ),
        ledger=ledger,  # #99
    )
    if budget is not None and budget.hard_blocked:
        return False
    # Mid-run steering: a tool-loop turn drains this session's mailbox at each
    # checkpoint (#78, detached). On an interactive tty, #79 also makes the first Ctrl+C
    # pause and prompt for a steering line at the checkpoint; a second Ctrl+C (or Ctrl+C
    # at the prompt) falls through to the abort/rollback handler below. Off a tty this is
    # just the plain #78 mailbox drain and no signal handler is installed.
    sess = state.get("session")
    sid = sess.id if sess is not None else None
    mark = len(messages)
    messages.append({"role": "user", "content": _shared.user_image_content(
        text, state.get("pending_images"))})
    if (state.get("image_attachments") and budget is not None
            and budget.over_bytes(messages)):
        del messages[mark:]
        print("(retained image attachments exceed request safety limit; use smaller images or /reset)",
              file=sys.stderr)
        return False
    try:
        if state["tools_on"]:
            with _steer.pause_and_steer(sid, enabled=sys.stdin.isatty()) as steer_drain:
                _agent.run_loop(
                    oai, state["model"], messages, gen_kwargs, state["tools"],
                    max_tool_calls=state["max_tool_calls"],
                    yes=state["yes"],
                    json_out=False,
                    budget=budget,
                    ledger=ledger,
                    steer_drain=steer_drain,
                    parallel=bool(getattr(args, "parallel", None)),  # #52
                    models=state.get("models"),
                )
        else:
            _t0 = time.monotonic()
            with _deadline.work():
                reply_message, usage = _stream_turn(
                    oai, chat, state["model"], messages, gen_kwargs,
                )
            if budget is not None:
                budget.observe(usage, messages)
            if ledger is not None:
                # #99: `_stream_turn` drains the whole generator, so this window is
                # time-to-LAST-token, not time-to-response like every other row. The
                # difference is real -- do not compare a streamed row against a buffered
                # one and conclude the provider got slower.
                ledger.record(usage, seconds=time.monotonic() - _t0)
            messages.append(reply_message)
    except KeyboardInterrupt:
        # Ctrl-C aborts just this turn -- roll it back and keep the session. With #79's
        # attached steering this is the *second* Ctrl+C (or Ctrl+C at the steer prompt);
        # the first paused and prompted at the checkpoint without ending the turn.
        del messages[mark:]
        print("\n[turn aborted]", file=sys.stderr)
        return False
    except (_deadline.Stop, openai.OpenAIError) as e:
        if _deadline.reason() is None:
            del messages[mark:]
            chat._openai.status_to_exit(openai, e, "chat")  # prints; session survives
            return False
        _agent.finish_stopped(
            oai, openai, state["model"], messages, gen_kwargs, state["tools"],
            budget=budget, ledger=ledger,
        )
    return True


def _autosave(state, messages, gen_kwargs) -> None:
    """Persist the active session after a committed turn / on clean exit (#47).

    No-op when there is no active session (``--ephemeral`` or a code-path that
    never set one). Refreshes the mutable fields from live REPL state -- the model
    (`/model` can switch it), the leading system prompt (`/system`), gen_kwargs,
    the usage ledger snapshot, and the transcript -- then atomically rewrites the
    envelope. A disk error is warned once and swallowed: a persistence hiccup must
    never crash a live conversation.
    """
    sess = state.get("session")
    if sess is None:
        return
    sess.model = state.get("model", sess.model)
    sess.system = state.get("system")
    sess.gen_kwargs = gen_kwargs
    sess.max_tool_calls = state.get("max_tool_calls", sess.max_tool_calls)
    ledger = state.get("ledger")
    if ledger is not None:
        sess.usage = ledger.to_dict()
    sess.messages = messages
    archive = state.get("archive")
    if archive is not None:
        sess.context_archive = archive.to_envelope()
    sess.protected_system_messages = state.get(
        "protected_system_messages", sess.protected_system_messages
    )
    try:
        _session.save(sess)
    except OSError as e:
        print(f"(session auto-save failed: {e})", file=sys.stderr)


# --------------------------------------------------------------------------- #
# Slash-commands
# --------------------------------------------------------------------------- #
def _dispatch_slash(line, messages, state, args, models, oai=None, gen_kwargs=None) -> str:
    """Handle a ``/command``. Returns ``"exit"`` to leave the REPL, else
    ``"continue"``. `oai`/`gen_kwargs` are needed only by `/compact` (#48)."""
    # Direct callers predating #74 may not carry this explicit authority bit.
    # Infer it once, before any compaction-generated system message can appear.
    state.setdefault("system", _current_system(messages))
    state.setdefault(
        "protected_system_messages", 1 if state["system"] is not None else 0
    )
    parts = line[1:].split(maxsplit=1)
    cmd = parts[0].lower() if parts else ""
    rest = parts[1].strip() if len(parts) > 1 else ""

    if cmd in ("exit", "quit"):
        return "exit"
    if cmd == "help":
        print(_HELP, file=sys.stderr)
    elif cmd == "reset":
        _reset_messages(messages, state.get("system"))
        _set_protected_system_messages(
            state, 1 if state.get("system") is not None else 0
        )
        archive = state.get("archive")
        if archive is not None:
            archive.clear()
        budget = state.get("budget")
        if budget is not None:
            budget.hard_blocked = False
            budget.last_error = None
        print("(conversation cleared)", file=sys.stderr)
    elif cmd == "system":
        if rest:
            if state.get("system") is None:
                messages.insert(0, {"role": "system", "content": rest})
                state["protected_system_messages"] += 1
            else:
                _set_system(messages, rest)
            state["system"] = rest
            _set_protected_system_messages(
                state, state["protected_system_messages"]
            )
            print("(system prompt set)", file=sys.stderr)
        else:
            print(f"system: {state.get('system') or '(none)'}", file=sys.stderr)
    elif cmd == "persona":
        if rest:
            try:
                text = _persona.load(rest)
            except _persona.PersonaError as e:
                print(f"/persona: {e}", file=sys.stderr)
            else:
                if state.get("system") is None:
                    messages.insert(0, {"role": "system", "content": text})
                    state["protected_system_messages"] += 1
                else:
                    _set_system(messages, text)
                state["system"] = text
                _set_protected_system_messages(
                    state, state["protected_system_messages"]
                )
                print(f"(persona {rest!r} loaded)", file=sys.stderr)
        else:
            # Create the drop-dir lazily so a first-time user has somewhere to
            # put files; a failure here is non-fatal (we just list nothing).
            with contextlib.suppress(OSError):
                config.PERSONAS_DIR.mkdir(parents=True, exist_ok=True)
            print(_format_persona_list(), file=sys.stderr)
    elif cmd == "model":
        if rest:
            # #27: deliberately NO config_key. `rest` is always non-empty here,
            # so only the unknown-model branch (which never hints) is reachable
            # -- and "set it permanently" is the wrong advice for a typo the
            # user can just retype at the next prompt.
            new, rc = _models.resolve_model(
                rest, models, label="chat", noun="text model"
            )
            if rc is not None:
                pass  # resolve_model printed why; keep the current model
            elif (state.get("image_attachments") and
                  (state.get("pending_images") or _shared.user_image_messages(messages)) and
                  _models.supports_capability(models, new, "supportsVision") is not True):
                print("(model is not verified to support retained image attachments)", file=sys.stderr)
            else:
                ledger = state.get("ledger")
                if ledger is not None:
                    ledger.bind_model(new, models)
                state["model"] = new
                if state["tools_on"] and (
                    _agent.supports_function_calling(models, new) is False
                ):
                    state["tools_on"] = False
                    print(
                        f"(model {new} has no function calling; tools disabled)",
                        file=sys.stderr,
                    )
                print(f"(model -> {new})", file=sys.stderr)
        else:
            print(f"model: {state['model']}", file=sys.stderr)
            print(_format_model_list(models, state["model"]), file=sys.stderr)
    elif cmd == "models":
        print(_format_model_list(models, state["model"]), file=sys.stderr)
    elif cmd in ("auto", "manual"):
        if not state["tools_on"]:
            print("(no tools this session; nothing to auto-accept)", file=sys.stderr)
        else:
            state["yes"] = cmd == "auto"
            on = "on" if state["yes"] else "off"
            print(f"(auto-accept {on})", file=sys.stderr)
    elif cmd == "compact":
        # Manual compaction (#48): summarize the older prefix with the session
        # model; an optional one-off MODEL never changes the active session model.
        keep = _compact.DEFAULT_KEEP_TURNS
        if state.get("budget") is not None:
            keep = state["budget"].keep_turns
        summary_model = state["model"]
        words = rest.split()
        if len(words) > 2:
            print("usage: /compact [N] [MODEL]", file=sys.stderr)
            return "continue"
        if words:
            try:
                keep = max(1, int(words[0]))
            except ValueError:
                if len(words) == 2:
                    print(f"/compact: bad turn count {words[0]!r}", file=sys.stderr)
                    return "continue"
                summary_model = words[0]
            else:
                if len(words) == 2:
                    summary_model = words[1]
        if summary_model != state["model"]:
            summary_model, rc = _models.resolve_model(
                summary_model, models, label="/compact", noun="text model",
            )
            if rc is not None:
                return "continue"
        before = len(messages)
        ledger = state.get("ledger")
        # The compaction bucket must be priced at the model that actually handled the
        # one-off request. Rebind only for the synchronous summary call, then restore
        # the active conversation model even when compaction refuses or the call fails.
        if ledger is not None and summary_model != state["model"]:
            ledger.bind_model(summary_model, models)
        try:
            compacted = _compact.compact_messages(
                oai, summary_model, messages,
                keep_turns=keep, base_kwargs=gen_kwargs,
                # #99: a hand-typed compaction is still a prefix event and still shows up as
                # a cache cliff on the next call, so it is traced like the automatic one --
                # `trigger` is what lets the operator tell the two apart afterwards.
                ledger=ledger, budget=state.get("budget"), trigger="manual",
                loss_policy=state["loss_policy"], archive=state.get("archive"),
                protected_system_messages=state["protected_system_messages"],
                preserve_images=state.get("image_attachments", False),
                max_live_bytes=(_compact.DEFAULT_REQUEST_BYTES
                                if state.get("image_attachments") else None),
                on_fallback=lambda reason: print(
                    f"(/compact recovery: {reason})", file=sys.stderr,
                ),
            )
        finally:
            if ledger is not None and summary_model != state["model"]:
                ledger.bind_model(state["model"], models)
        if compacted:
            # #116: no budget reset here any more -- `compact_messages` owns it, so this
            # site cannot forget it and cannot disagree with `maybe_compact` about when
            # it happens. Only the wording below is this site's to keep.
            model_note = (
                f"; summary model {summary_model}"
                if summary_model != state["model"] else ""
            )
            print(
                f"(compacted: {before} -> {len(messages)} messages; "
                f"last {keep} turn(s) verbatim"
                f"{model_note})",
                file=sys.stderr,
            )
        else:
            budget = state.get("budget")
            if budget is not None and budget.last_error:
                print(f"(/compact refused: {budget.last_error})", file=sys.stderr)
                return "continue"
            archive = state.get("archive")
            if archive is not None and archive.last_error:
                print(f"(/compact refused: {archive.last_error})", file=sys.stderr)
            else:
                print("(nothing to compact)", file=sys.stderr)
    elif cmd == "context":
        archive = state.get("archive")
        if archive is None:
            print("(no evidence archive for this session)", file=sys.stderr)
        else:
            words = rest.split()
            try:
                if words and words[0] == "list" and len(words) <= 2:
                    cursor = int(words[1]) if len(words) == 2 else 0
                    print(json.dumps(archive.list_page(cursor), indent=2), file=sys.stderr)
                elif words and words[0] == "read" and len(words) in (2, 3):
                    offset = int(words[2]) if len(words) == 3 else 0
                    print(json.dumps(archive.read(words[1], offset), indent=2),
                          file=sys.stderr)
                else:
                    print("usage: /context list [CURSOR] | /context read ID [OFFSET]",
                          file=sys.stderr)
            except (ValueError, _context_archive.ArchiveError) as e:
                print(f"/context: {e}", file=sys.stderr)
    elif cmd == "cost":
        # Session spend so far (#66). The REPL ledger is always-on (#75), so this
        # reports the running total; `--session-max-spend` only adds the cap line.
        # cache=True (#100): what a session costs and how well it is caching are the
        # same question over a long REPL, and `/cost` is the one people actually type.
        led = state.get("ledger")
        if led is None:
            print("(no session cost tracking)", file=sys.stderr)
        else:
            print(led.summary(cache=True), file=sys.stderr)
    elif cmd == "usage":
        # Token + cost breakdown with the cache buckets kept distinct (#75).
        led = state.get("ledger")
        if led is None:
            print("(no session usage tracking)", file=sys.stderr)
        else:
            print(led.usage_report(), file=sys.stderr)
    elif cmd == "save":
        target = rest or getattr(args, "resume", None)
        if not target:
            print(
                "/save: give a file path (or start with --resume FILE)",
                file=sys.stderr,
            )
        else:
            try:
                _save_transcript(target, messages)
                print(f"(saved {len(messages)} msg(s) -> {target})", file=sys.stderr)
            except OSError as e:
                print(f"/save: {e}", file=sys.stderr)
    else:
        print(f"unknown command /{cmd}; /help for the list", file=sys.stderr)
    return "continue"


# --------------------------------------------------------------------------- #
# The loop
# --------------------------------------------------------------------------- #
def run(args, oai, openai, client, models, model, initial=None, *,
        tools_session=None, gen_kwargs=None, label="venice chat",
        max_tool_calls=8, session=None, ephemeral=False, root=None,
        system_reseed=False, ledger=None, resolved_models=None,
        context_archive=None, initial_images=None) -> int:
    """Drive the interactive REPL until `/exit`, `/quit`, or EOF (Ctrl-D).

    `initial` is an already-resolved first message (e.g. `venice chat -i "hi"`);
    when set it runs as the opening turn before the prompt loop starts.

    `tools_session` / `gen_kwargs` / `label` let another command reuse this REPL
    with its own tool set and generation kwargs: `venice code` (#30) injects a
    coding tools session + minimal gen kwargs so the REPL never touches chat's
    Venice-extension flags. Defaults preserve `venice chat`'s behavior exactly.

    `max_tool_calls` is the per-turn budget when no `--max-tool-calls` is given
    (chat=8, `venice code` passes its higher default); `--max-tool-calls 0`/`<=0`
    means unlimited. `/auto` and `/manual` flip per-turn auto-accept live (#55).

    Session store (#47): `session` is a resumed :class:`_session.Session` (its
    messages seed the history and its usage seeds the ledger); when None and not
    `ephemeral`, a fresh session is minted. Either way the active session is
    auto-saved (atomic 0600) after every committed turn and on clean exit, so
    `--resume <id>`/`--continue` restore settings + usage, not just messages.
    `root` (code) is recorded on the session; `system_reseed` overwrites a stale
    leading system message with `args.system` (code rebuilds it against the live
    root each launch). `resolved_models` records the current invocation's enabled
    auxiliary-model selections; it replaces stale selection metadata on resume.
    """
    from . import chat  # lazy: chat imports this module at top (avoid a cycle)

    try:
        import readline as _rl  # line editing + in-session history + completion
    except Exception:  # pragma: no cover - platform without readline
        _rl = None

    if session is not None:
        messages = copy.deepcopy(session.messages)
    else:
        try:
            messages = _seed_messages(args)
        except _TranscriptError as e:
            print(f"chat: {e}", file=sys.stderr)
            return 2

    archive = context_archive
    if archive is None:
        archive = _context_archive.ContextArchive.from_envelope(
            session.context_archive if session is not None else None,
            source_dir=(
                session.context_archive_source if session is not None else None
            ),
        )

    if gen_kwargs is None:
        gen_kwargs = chat._gen_kwargs(args)
    if session is not None:
        # Restore the saved session's venice_parameters etc. (scalar params already
        # flowed back through `args`); a re-specified flag on resume still wins.
        gen_kwargs = _session.merge_gen_kwargs(session.gen_kwargs, gen_kwargs)
    # Code rebuilds its prompt against the live root; chat can also supply a new
    # prompt on resume. Replace the persisted leading system message in either case.
    resume_reseeded = False
    if system_reseed and getattr(args, "system", None):
        resume_reseeded = (
            session is not None and _current_system(messages) != args.system
        )
        if resume_reseeded:
            print(
                f"{_session.command_from_label(label)}: resumed with a different "
                "system prompt; prompt cache will be cold",
                file=sys.stderr,
            )
        _set_system(messages, args.system)

    if system_reseed and getattr(args, "system", None):
        # An imported transcript may have no protected system prefix.
        # The newly inserted system prompt must survive compaction.
        protected_system_messages = max(
            1, session.protected_system_messages if session is not None else 0
        )
    else:
        protected_system_messages = (
            session.protected_system_messages
            if session is not None
            else _compact.leading_system_count(messages)
        )

    # `--tools`/`--mcp` (or an injected `tools_session`) turns the REPL into an
    # agent session. Any MCP servers stay attached for the whole session via the
    # ExitStack, torn down on exit; the capability guard runs inside the session.
    if tools_session is not None:
        tools_on = True
        session_cm = tools_session
    else:
        tools_on = bool(getattr(args, "tools", None)) or bool(
            chat._requested_mcp_servers(args)
        )
        session_cm = (
            chat._tools_session(args, client, models, model) if tools_on else None
        )
    with contextlib.ExitStack() as stack:
        tools = None
        if tools_on:
            tools, rc = stack.enter_context(session_cm)
            if tools is None:
                if rc is not None:
                    return rc      # invalid --tool subset / MCP attach error
                tools_on = False   # model lacks function calling -> plain chat
        if (tools_on and getattr(args, "compact_loss_policy", "aggressive") == "evidence"
                and not any(t.name == "venice_context_archive" for t in tools)):
            tools.append(_context_archive.archive_tool(archive))
        cap = getattr(args, "max_tool_calls", None)
        if cap is None and session is not None and session.max_tool_calls is not None:
            cap = session.max_tool_calls
        state = {
            "model": model,
            "models": models,
            "pending_images": list(initial_images or []),
            "image_attachments": bool(initial_images or _shared.user_image_messages(messages))
                                 and _session.command_from_label(label) == "chat",
            "tools": tools,
            "tools_on": tools_on,
            "yes": bool(getattr(args, "yes", False)),  # /auto and /manual flip this
            "max_tool_calls": cap if cap is not None else max_tool_calls,
            "archive": archive,
            "loss_policy": getattr(args, "compact_loss_policy", "aggressive"),
            "system": (
                args.system
                if system_reseed and getattr(args, "system", None)
                else (session.system
                      if session is not None and session.system is not None
                      else _current_system(messages))
            ),
            "protected_system_messages": protected_system_messages,
        }
        # Auto-compaction (#48) is opt-in: `--auto-compact` or
        # `defaults.<cmd>.auto_compact` (it costs a summarization call).
        state["budget"] = _compact.budget_from_args(args)
        if state["budget"] is not None:
            state["budget"].archive = archive
            state["budget"].protected_system_messages = protected_system_messages
            state["budget"].preserve_images = state["image_attachments"]
        # Usage + spend ledger: always-on in the REPL so `/usage` and `/cost`
        # work in any session (#75); `--session-max-spend` (#66) only adds a cap.
        #
        # #117: ADOPTED when the caller already built one (`venice code` must, because
        # its subagent rails mirror into it at factory time, before this runs). Adopted
        # by identity, not copied: `_save_session` persists `state["ledger"].to_dict()`,
        # so a copy here would write the wrong object's totals to the session file.
        # `venice chat` passes nothing and keeps building its own.
        state["ledger"] = (ledger if ledger is not None
                           else _agent.usage_ledger(args, models, model))
        # Carry usage across resume (#47/#75): seed the fresh, currently-priced
        # ledger with the saved totals so `/usage` and `/cost` are cumulative.
        if session is not None and session.usage:
            state["ledger"].restore(session.usage, legacy_model=session.model)
        if resume_reseeded:
            state["ledger"].record_context_event({"kind": "resume_reseed"})

        # The active session (#47): the resumed one, or a freshly minted one.
        # --ephemeral means persist nothing -- so no active session at all, even on
        # resume (the resumed context is still loaded above; it just isn't saved back).
        if ephemeral:
            active = None
        else:
            active = session or _session.new_session(
                _session.command_from_label(label), label=label,
                model=state["model"], system=_current_system(messages),
                gen_kwargs=gen_kwargs, root=root,
                max_tool_calls=state["max_tool_calls"], messages=messages,
                resolved_models=resolved_models,
                context_archive=archive.to_envelope(),
            )
            active.resolved_models = dict(resolved_models or {})
            if root is not None:
                active.root = root
        state["session"] = active

        if archive.entries or state["loss_policy"] == "evidence":
            try:
                archive_limit = _context_archive.max_bytes_from_args(args)
                if active is None:
                    archive.bind_temporary(max_bytes=archive_limit)
                else:
                    archive.bind(
                        _session.context_archive_dir(active.id),
                        max_bytes=archive_limit,
                    )
                    active.context_archive = archive.to_envelope()
            except _context_archive.ArchiveError as e:
                print(
                    f"{_session.command_from_label(label)}: context archive: {e}",
                    file=sys.stderr,
                )
                return 2
        stack.callback(archive.close)

        if _rl is not None:
            _install_completer(_rl, models, stack)

        _banner(model, tools_on, getattr(args, "resume", None), messages,
                label=label, auto=state["yes"], session=active,
                ephemeral=ephemeral)

        # The session flush lives in exactly one place -- the `finally` below -- so that
        # no exit path can skip it (#92). It used to be hand-copied into the ^D handler
        # and the /exit branch, and the ^D copy was skippable: a SIGINT delivered *inside*
        # an `except` block is not caught by a sibling clause of the same `try`, so the
        # `except KeyboardInterrupt` here only ever guarded `input()`, never the recovery
        # code after it. ^D-then-^C (or a lone ^C hitting the readline EOF/SIGINT race)
        # landed between the newline and the save, and the save never ran. Same structural
        # move as #86's ledger `_finish`: one call, in a `finally`, unskippable.
        try:
            # An explicit message (`venice chat -i "hello"`) becomes the first turn.
            if initial:
                _do_turn(oai, openai, chat, initial, messages, gen_kwargs, state, args)

            while True:
                try:
                    with _deadline.work():
                        line = input(_PROMPT)
                except EOFError:
                    print(file=sys.stderr)  # newline after ^D
                    return 0
                except KeyboardInterrupt:
                    print(file=sys.stderr)  # ^C at the prompt: discard the line, re-prompt
                    continue
                line = line.strip()
                if not line:
                    continue
                if line.startswith("/"):
                    # /paste and /edit compose a multi-line turn, then submit it like a
                    # normal message. They're handled here (not in _dispatch_slash, which
                    # lacks `openai`/`chat`) so they can call _do_turn directly. (#65)
                    cmd, _, rest = line[1:].partition(" ")
                    if cmd.lower() in ("paste", "edit"):
                        with _deadline.work():
                            text = (_read_paste_block() if cmd.lower() == "paste"
                                    else _compose_in_editor(rest.strip()))
                        if text:
                            _do_turn(oai, openai, chat, text, messages, gen_kwargs,
                                     state, args)
                        continue
                    if _dispatch_slash(
                        line, messages, state, args, models, oai=oai, gen_kwargs=gen_kwargs
                    ) == "exit":
                        return 0
                    continue
                _do_turn(oai, openai, chat, line, messages, gen_kwargs, state, args)
        except _deadline.Stop:
            print(f"\n{label}: stopped ({_deadline.reason()})", file=sys.stderr)
            return 1
        except KeyboardInterrupt:
            # Whatever the inner clauses didn't already handle: a ^C inside the ^D
            # teardown, or during a slash-command's own API call. The per-turn abort
            # (`_turn`, above) and the at-the-prompt re-prompt fire first and never reach
            # here, so this is always "something unexpected got interrupted" -- end the
            # session, the way every other command's Ctrl-C handler does. 130 is what
            # CPython already exited with; this just makes it deliberate and quiet.
            print(f"\n{label}: aborted", file=sys.stderr)
            return 130
        finally:
            # Also runs on an unexpected crash, which is new: a session that died mid-run
            # is now persisted rather than lost. `_autosave` no-ops without an active
            # session (--ephemeral) and swallows disk errors, so this can't itself fail.
            _autosave(state, messages, gen_kwargs)


def _banner(model, tools_on, resume, messages, *, label="venice chat",
            auto=False, session=None, ephemeral=False) -> None:
    bits = [f"model {model}"]
    if tools_on:
        bits.append("tools on")
        bits.append("auto-accept on" if auto else "auto-accept off (/auto to enable)")
    if resume:
        bits.append(f"resumed {len(messages)} msg(s) from {resume}")
    if ephemeral:
        bits.append("ephemeral (not saved)")
    elif session is not None:
        bits.append(f"session {session.id} (auto-saving)")
    print(
        f"{label} -- interactive ({', '.join(bits)}). "
        "/help for commands; /exit or Ctrl-D to quit.",
        file=sys.stderr,
    )
