"""Context-window compaction for long chat/code sessions (issue #48).

`run_loop` and the REPL only ever append to `messages`; nothing prunes. This
module adds the missing half: estimate how large the history has grown, and
when it crosses a budget, summarize the older prefix into one synthetic
message so the session can continue instead of dying on an over-long prompt.

Design constraints (repo-wide):

- **Stdlib only, no SDK imports.** The OpenAI client is passed in and only its
  ``chat.completions.create`` is called, mirroring how `_agent.run_loop` stays
  SDK-agnostic. No tokenizer dependency: token counts are *estimated* from
  character counts, or taken from the server's own `usage` block when a
  response supplies one (see :class:`Budget`).
- **Tool-call pairing is preserved.** Trimming never orphans a ``tool``
  message from the assistant ``tool_calls`` turn that produced it: messages
  are cut on *group* boundaries (:func:`_groups`), where an assistant message
  and the tool-result messages that answer it move together.
- **Non-destructive.** Compaction mutates the live history in place (so the
  REPL's rollback markers and `run_loop`'s appends keep working), but a failed
  summarization call leaves the history unchanged -- compaction is an
  optimization, never a fatal error.
- **The summary is a system message**, inserted after the real system prompt.
  It carries no ``tool_calls``/``tool_call_id`` plumbing, so the message
  contract of the kept tail is untouched.

The summarization turn reuses the session's own model with
``tool_choice="none"`` -- the same pattern as `venice code`'s plan/verify
turns (`code.py`), and the answer to the issue's open question #2 (session
model vs a fixed cheap one): the session model preserves the conversation's
style and language, and this CLI has no separate cheap tier to hardcode.

Two behavioral notes:

- **Compaction can re-fire.** The trigger is the *observed* prompt size; if a
  run keeps appending large tool results, the history can re-cross the
  threshold after a compaction and summarize again. That's intended (each
  compaction buys headroom), not a bug.
- **Where it runs.** Auto-compaction hooks `run_loop` (per turn and before the
  forced-final turn) and the REPL's turn runner, so `venice chat -i` and
  `venice code -i` are covered. `venice code`'s one-shot plan/verify turns
  (`code.py:_no_tool_turn`) are outside `run_loop` and not compacted -- a
  one-shot's history rarely outgrows the window before its execute phase, and
  keeping this module decoupled from `code.py`'s flow is the v1 trade-off.
"""
from __future__ import annotations

import math
import time
from dataclasses import dataclass
from typing import List, Optional, Tuple

from .. import _deadline
from . import _context_archive, _openai, _shared

# Rough chars-per-token for English/code text. Deliberately conservative
# (overestimate tokens) so the fallback triggers compaction a little early
# rather than a little late; real counts from `usage` override it anyway.
CHARS_PER_TOKEN = 4
# Fixed per-message overhead the API charges (role, separators, tool metadata).
_PER_MESSAGE_TOKENS = 4
# Cap on the summary's own length, so a pathological prefix can't make the
# summarization request itself overflow.
SUMMARY_MAX_TOKENS = 1024
# HTTP payload bytes are independent of model tokens: a native-vision data URL
# can be tens of MiB while contributing little to the text-token estimate. Stay
# below common proxy limits and compact old attachments before sending them.
DEFAULT_REQUEST_BYTES = 16 * 1024 * 1024
COMPACTED_OVERHEAD_BYTES = 256 * 1024

DEFAULT_THRESHOLD_TOKENS = 100_000
DEFAULT_KEEP_TURNS = 10
LOSS_POLICY_CHOICES = ("aggressive", "evidence")

_SUMMARY_PREFIX = "[Summary of earlier conversation]"
EVIDENCE_FALLBACK_SUMMARY = (
    "The summarizer returned no text, so the earlier conversation was archived "
    "exactly instead of being discarded. Use venice_context_archive when it is "
    "available, or ask the operator to retrieve /context entries, before relying "
    "on missing details."
)
EVIDENCE_FALLBACK_NOTICE = (
    "summarizer returned an empty response; continuing from the exact evidence archive"
)
_INSTRUCT = (
    "Summarize the conversation so far into a compact brief for continuing it. "
    "Keep: decisions made, file paths and identifiers mentioned, code changes, "
    "pending tasks, and user preferences. Drop: chit-chat, redundant tool "
    "output, and anything later messages make obsolete. Reply with the summary "
    "only -- no preamble, no headers beyond short labels."
)


# --------------------------------------------------------------------------- #
# Token accounting
# --------------------------------------------------------------------------- #
def _content_chars(msg: dict) -> int:
    c = msg.get("content")
    if isinstance(c, str):
        return len(c)
    if isinstance(c, list):  # OpenAI content parts
        return sum(len(str(p.get("text", ""))) for p in c if isinstance(p, dict))
    return 0


def estimate_tokens(messages: List[dict]) -> int:
    """A conservative token estimate for a message list (no tokenizer dep).

    Counts content characters / CHARS_PER_TOKEN plus a per-message overhead,
    and folds in ``tool_calls`` argument JSON (which the API bills as prompt
    tokens too).
    """
    total = 0
    for m in messages:
        if not isinstance(m, dict):
            continue
        total += _PER_MESSAGE_TOKENS
        total += math.ceil(_content_chars(m) / CHARS_PER_TOKEN)
        tcs = m.get("tool_calls")
        if isinstance(tcs, list):
            for tc in tcs:
                fn = tc.get("function") if isinstance(tc, dict) else None
                if isinstance(fn, dict):
                    args = fn.get("arguments")
                    if isinstance(args, str):
                        total += math.ceil(len(args) / CHARS_PER_TOKEN)
    return total


def _json_string_bytes(value: str) -> int:
    """Exact compact-JSON UTF-8 size of a string without materializing it."""
    total = 2  # quotes
    for char in value:
        code = ord(char)
        if char in ('"', "\\") or char in ("\b", "\f", "\n", "\r", "\t"):
            total += 2
        elif code < 0x20:
            total += 6
        else:
            total += len(char.encode("utf-8"))
    return total


def _json_bytes(value) -> int:
    """Exact compact-JSON byte count for request-shaped finite values."""
    if value is None:
        return 4
    if value is True:
        return 4
    if value is False:
        return 5
    if isinstance(value, str):
        return _json_string_bytes(value)
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        # Request values have already passed the project's finite-number guards.
        return len(str(value).encode("ascii"))
    if isinstance(value, list):
        return 2 + max(0, len(value) - 1) + sum(_json_bytes(v) for v in value)
    if isinstance(value, dict):
        return 2 + max(0, len(value) - 1) + sum(
            _json_string_bytes(str(k)) + 1 + _json_bytes(v)
            for k, v in value.items()
        )
    return _json_string_bytes(str(value))


def estimate_request_bytes(messages: List[dict]) -> int:
    """Serialized byte size of the message array, including image data URLs."""
    return _json_bytes(messages)


def request_bytes_over(messages: List[dict], limit: int) -> bool:
    """Whether messages plus a bounded request-envelope reserve reach ``limit``."""
    return limit > 0 and (
        estimate_request_bytes(messages) + COMPACTED_OVERHEAD_BYTES >= limit
    )


@dataclass
class Budget:
    """The auto-compact budget: when to fire and how much tail to keep.

    `threshold_tokens` / `keep_turns` are the configured knobs.
    `last_prompt_tokens` is filled in from a response's `usage` block via
    :meth:`observe` -- the server's own count of the prompt we just sent,
    which is the ground truth the heuristic only approximates.
    `last_prompt_estimate` binds that count to the exact message snapshot sent,
    so later message growth can be added to the measured baseline.
    """

    threshold_tokens: int = DEFAULT_THRESHOLD_TOKENS
    keep_turns: int = DEFAULT_KEEP_TURNS
    last_prompt_tokens: Optional[int] = None
    last_prompt_estimate: Optional[int] = None
    last_error: Optional[str] = None
    loss_policy: str = "aggressive"
    archive: Optional[_context_archive.ContextArchive] = None
    protected_system_messages: Optional[int] = None
    request_bytes: int = DEFAULT_REQUEST_BYTES
    hard_blocked: bool = False
    preserve_images: bool = False

    def observe(self, usage, messages: Optional[List[dict]] = None) -> None:
        """Record prompt tokens and the message snapshot that produced them."""
        if usage is None:
            return
        if hasattr(usage, "model_dump"):
            usage = usage.model_dump()
        if isinstance(usage, dict):
            pt = usage.get("prompt_tokens")
            if isinstance(pt, (int, float)):
                self.last_prompt_tokens = int(pt)
                self.last_prompt_estimate = (
                    estimate_tokens(messages) if messages is not None else None
                )

    def over(self, messages: List[dict]) -> bool:
        """True when the history has crossed the compaction threshold.

        The last observed server count is exact for its request snapshot. Add
        the heuristic change since that snapshot so assistant replies, tool
        results, and new user turns cannot remain invisible until restart.
        """
        if self.hard_blocked:
            return False
        byte_over = request_bytes_over(messages, self.request_bytes)
        if self.threshold_tokens <= 0:
            return byte_over
        current_estimate = estimate_tokens(messages)
        if self.last_prompt_tokens is None:
            effective_tokens = current_estimate
        elif self.last_prompt_estimate is None:
            # Compatibility for restored/tests-created budgets without a bound
            # snapshot: neither known value may safely hide the other.
            effective_tokens = max(self.last_prompt_tokens, current_estimate)
        else:
            effective_tokens = max(
                0,
                self.last_prompt_tokens
                + current_estimate
                - self.last_prompt_estimate,
            )
        return effective_tokens >= self.threshold_tokens or byte_over

    def over_bytes(self, messages: List[dict]) -> bool:
        return request_bytes_over(messages, self.request_bytes)


def budget_from_args(args, archive=None) -> Optional[Budget]:
    """The auto-compact Budget for a parsed-args namespace, or None when it
    isn't opted into (#48).

    Enabled by ``--auto-compact`` / ``defaults.<cmd>.auto_compact``; threshold
    and keep-turns fall back to the module defaults when unset (argparse leaves
    them None). Shared by every command surface (chat REPL, chat --tools, code)
    so opting in behaves identically everywhere.
    """
    if not getattr(args, "auto_compact", False):
        return None
    return Budget(
        threshold_tokens=(
            getattr(args, "compact_threshold", None) or DEFAULT_THRESHOLD_TOKENS
        ),
        keep_turns=(
            getattr(args, "compact_keep_turns", None) or DEFAULT_KEEP_TURNS
        ),
        loss_policy=getattr(args, "compact_loss_policy", None) or "aggressive",
        archive=archive,
    )


# --------------------------------------------------------------------------- #
# Splitting on group boundaries (never orphan a tool result)
# --------------------------------------------------------------------------- #
def _groups(messages: List[dict]) -> List[List[dict]]:
    """Group the non-system tail into conversation turns.

    A group is one *exchange*: a user message plus the assistant turns that
    answer it -- including the tool-call round-trips in between (an assistant
    message and the ``tool`` messages answering its ``tool_calls`` stay glued
    together). A stray leading assistant message (e.g. a resumed transcript
    that starts mid-conversation) forms its own group. Cutting only on group
    boundaries guarantees a ``tool`` message is never separated from the
    assistant turn that produced its ``tool_call_id``, and a kept turn never
    strands the assistant's reply.
    """
    groups: List[List[dict]] = []
    i = 0
    n = len(messages)
    while i < n:
        m = messages[i]
        if m.get("role") == "user":
            group = [m]
            i += 1
            # Absorb assistant turns (with their tool results) up to the next
            # user message -- those are this exchange's answer.
            while i < n and messages[i].get("role") != "user":
                group.append(messages[i])
                i += 1
            groups.append(group)
        else:
            # Assistant (with its tool results) or a standalone message.
            group = [m]
            i += 1
            if m.get("role") == "assistant":
                while i < n and messages[i].get("role") == "tool":
                    group.append(messages[i])
                    i += 1
            groups.append(group)
    return groups


def leading_system_count(messages: List[dict]) -> int:
    """Count the contiguous authoritative/generated system prefix."""
    count = 0
    while count < len(messages) and messages[count].get("role") == "system":
        count += 1
    return count


def split_for_compaction(
    messages: List[dict], keep_turns: int,
    protected_system_messages: Optional[int] = None,
    max_live_bytes: Optional[int] = None,
) -> Optional[Tuple[List[dict], List[dict]]]:
    """Split history into (prefix to summarize, tail to keep verbatim).

    The split preserves the system prefix (leading system messages stay out of
    both halves -- they're kept separately) and cuts the rest on group
    boundaries so at most `keep_turns` conversation turns remain. Returns None
    when there's nothing worth summarizing (too few turns).
    """
    keep_turns = max(keep_turns, 1)
    leading_systems = leading_system_count(messages)
    # None is the conservative compatibility path: every leading system
    # message is authoritative. Session-aware callers persist the exact count,
    # which lets later generated summary/index messages be replaced without
    # classifying authority from forgeable content text.
    if protected_system_messages is None:
        sys_end = leading_systems
    else:
        sys_end = min(max(0, protected_system_messages), leading_systems)
    generated_end = leading_systems
    tail_groups = _groups(messages[generated_end:])
    byte_pressure = (
        max_live_bytes is not None
        and request_bytes_over(messages, max_live_bytes)
    )
    if len(tail_groups) <= keep_turns and not byte_pressure:
        return None
    cut = max(0, len(tail_groups) - keep_turns)
    # `keep_turns` is a recency preference, not permission to send a body the
    # transport will reject. Under byte pressure archive additional oldest
    # complete groups, always retaining at least the newest exchange.
    if byte_pressure:
        sys_msgs = messages[:sys_end]
        while cut < len(tail_groups) - 1:
            kept = [item for group in tail_groups[cut:] for item in group]
            if (estimate_request_bytes(sys_msgs + kept)
                    + COMPACTED_OVERHEAD_BYTES < max_live_bytes):
                break
            cut += 1
    if cut <= 0:
        return None
    prefix: List[dict] = list(messages[sys_end:generated_end])
    for g in tail_groups[:cut]:
        prefix.extend(g)
    tail: List[dict] = []
    for g in tail_groups[cut:]:
        tail.extend(g)
    return prefix, tail


# --------------------------------------------------------------------------- #
# The summarization turn
# --------------------------------------------------------------------------- #
def build_summary_prompt(prefix: List[dict], *, preserve_images=False) -> List[dict]:
    """A fresh, self-contained message list for the summarization call."""
    transcript = []
    for m in prefix:
        role = m.get("role", "?")
        text = m.get("content")
        if preserve_images and _shared.user_image_messages([m]):
            # Summarizers receive text only; the actual native parts stay live.
            text = " ".join(part["text"] for part in text
                            if isinstance(part, dict) and part.get("type") == "text"
                            and isinstance(part.get("text"), str))
            text += " (image attachment retained verbatim)"
        if not isinstance(text, str) or not text:
            if role == "tool":
                text = "(tool result)"
            elif m.get("tool_calls"):
                names = [
                    (tc.get("function") or {}).get("name", "?")
                    for tc in m.get("tool_calls", [])
                    if isinstance(tc, dict)
                ]
                text = "(called tools: %s)" % ", ".join(names)
            else:
                text = ""
        transcript.append(f"{role}: {text}")
    return [
        {"role": "system", "content": _INSTRUCT},
        {"role": "user", "content": "\n".join(transcript)},
    ]


def synthetic_message(summary: str) -> dict:
    """The system-role message a summary rides in on the compacted history."""
    return {"role": "system", "content": f"{_SUMMARY_PREFIX}\n{summary.strip()}"}


def compact_messages(
    oai,
    model: str,
    messages: List[dict],
    *,
    keep_turns: int = DEFAULT_KEEP_TURNS,
    base_kwargs: Optional[dict] = None,
    ledger=None,
    budget: Optional[Budget] = None,
    trigger: str = "auto",
    loss_policy: str = "aggressive",
    archive: Optional[_context_archive.ContextArchive] = None,
    protected_system_messages: Optional[int] = None,
    max_live_bytes: Optional[int] = None,
    preserve_images: bool = False,
    on_fallback=None,
) -> bool:
    """Summarize the older prefix in place; keep system + last `keep_turns`.

    Returns True when the history was compacted, False when there was nothing
    to do or the summarization call failed (in which case `messages` is left
    untouched). An empty response is also a failure in aggressive mode; evidence
    mode can instead commit its exact staged archive with a deterministic bridge.
    Only the summary text is taken from the response; the model's own wording is
    never trusted with roles.

    #99: when `ledger` is given, a successful compaction is logged to it as a context
    event. Recorded HERE, in the worker, rather than at the compaction sites -- the gate
    (`maybe_compact`) is only three of the four, `/compact` calls straight into this
    function, and copying the bookkeeping into each site is the shape that lets one
    site quietly forget it. (Two callers reach this function; four sites compact.)
    `ledger` is duck-typed: this module imports nothing from `_agent` and does not need
    to. `trigger` distinguishes the automatic gate from a hand-typed `/compact`, which
    answers "was this sawtooth self-inflicted".

    #101: the summarization call is billed to the ledger's "compaction" bucket, off to
    the side of the main-loop counters, and its cost rides the event. Billed on API
    success rather than compaction success: an empty summary still spent the tokens.

    #116: `budget` is now MUTATED, not merely read -- a successful compaction clears
    the observed prompt baseline and its bound estimate. That reset belongs here rather
    than being hand-copied at each call site; otherwise a new site can leave
    `Budget.over` reading observation state for history that no longer exists and
    immediately re-fire compaction.
    """
    if budget is not None:
        budget.last_error = None
        budget.hard_blocked = False
    if archive is not None:
        archive.last_error = None

    split = split_for_compaction(
        messages, keep_turns,
        protected_system_messages=protected_system_messages,
        max_live_bytes=max_live_bytes,
    )
    if split is None:
        if (max_live_bytes is not None
                and request_bytes_over(messages, max_live_bytes)):
            reason = (
                f"newest retained turn is too large for the {max_live_bytes}-byte "
                "request safety limit; render or attach a smaller image"
            )
            if budget is not None:
                budget.last_error = reason
                budget.hard_blocked = True
        return False
    prefix, tail = split
    sys_msgs = messages[: len(messages) - len(prefix) - len(tail)]
    retained_images = _shared.user_image_messages(prefix) if preserve_images else []
    if (retained_images and max_live_bytes is not None
            and request_bytes_over(sys_msgs + retained_images + tail, max_live_bytes)):
        reason = "retained image attachments exceed the request safety limit; use smaller images or /reset"
        if budget is not None:
            budget.last_error = reason
            budget.hard_blocked = True
        if archive is not None:
            archive.last_error = reason
        return False

    # Evidence mode refuses before spending a summarization call if the exact
    # removed messages cannot fit. Staging is side-effect-free; commit happens
    # only after a usable summary exists, alongside the live-history rewrite.
    staged = []
    if loss_policy == "evidence":
        if archive is None:
            if budget is not None:
                budget.last_error = "evidence mode requires a context archive"
            return False
        try:
            retained_ids = {id(message) for message in retained_images}
            staged = archive.stage([message for message in prefix if id(message) not in retained_ids])
        except _context_archive.ArchiveError as e:
            archive.last_error = str(e)
            if budget is not None:
                budget.last_error = archive.last_error
                budget.hard_blocked = True
            return False

    # #128: compaction is a deliberately fresh summarization conversation. Reusing
    # the parent session's routing identity would mix unrelated prefixes on one cache
    # affinity key; preserve all other generation/Venice parameters while stripping it.
    kwargs = _openai.without_prompt_cache_key(base_kwargs)
    kwargs.pop("stream", None)
    kwargs.pop("stream_options", None)
    kwargs.pop("tools", None)
    kwargs.setdefault("max_tokens", SUMMARY_MAX_TOKENS)
    _t0 = time.monotonic()
    try:
        resp = _deadline.completion(
            oai,
            model=model,
            messages=build_summary_prompt(prefix, preserve_images=preserve_images),
            tool_choice="none",
            **kwargs,
        )
    except _deadline.Stop:
        if archive is not None:
            archive.discard(staged)
        raise
    except Exception:
        if archive is not None:
            archive.discard(staged)
        # Nothing recorded on this path, deliberately: there is no usage block to read,
        # and the SDK may have retried or never reached the server at all. `record()`'s
        # row-on-every-path rule is about calls the caller KNOWS completed.
        if budget is not None:
            budget.last_error = "summary request failed"
        return False  # compaction is best-effort; the run continues un-compacted
    # #101: billed on API SUCCESS, not on compaction success -- note this sits ABOVE the
    # empty-summary return below. The call has completed and the tokens are spent
    # whether or not the summary that comes back is usable; a compaction that achieved
    # nothing is precisely the one an operator needs to see the price of.
    #
    # `bucket=` keeps it out of the main-loop counters and out of the per-call trace:
    # this is a FRESH prefix (system + a flattened transcript), so it reads ~0% cached
    # every time and would fabricate a cache cliff in the one artifact that exists to
    # detect real ones.
    cost = 0.0
    if ledger is not None:
        cost = ledger.record(
            getattr(resp, "usage", None),
            seconds=time.monotonic() - _t0,
            bucket="compaction",
        )
    summary = ""
    if getattr(resp, "choices", None):
        summary = (resp.choices[0].message.content or "").strip()
    evidence_fallback = False
    if not summary:
        if loss_policy == "evidence" and archive is not None:
            # The semantic summary failed, but evidence mode has already staged
            # every removed message exactly. A deterministic bridge plus the
            # bounded live index keeps the request small without destroying the
            # only copy of the work. The archive commit remains transactional
            # with the history rewrite below.
            summary = EVIDENCE_FALLBACK_SUMMARY
            evidence_fallback = True
        else:
            if archive is not None:
                archive.discard(staged)
            if budget is not None:
                budget.last_error = "summarizer returned an empty response"
            return False

    # #99: measure BEFORE the rewrite below, then record AFTER it, and only on this
    # success path. The module's contract is that a failed summarization leaves history
    # untouched, so an event row for a compaction that did not happen would be a fresh
    # lie in the artifact that exists to stop one.
    est_before = estimate_tokens(messages)
    msgs_before = len(messages)
    replacement = sys_msgs + [synthetic_message(summary)]
    if loss_policy == "evidence":
        replacement.append(archive.live_index_message(staged))
    replacement.extend(retained_images)
    if (max_live_bytes is not None
            and request_bytes_over(replacement + tail, max_live_bytes)):
        # The conservative reserve should make this unreachable, but do not send
        # a known-oversized request if an unusually large summary/index defeats it.
        reason = (
            f"compacted history still exceeds the {max_live_bytes}-byte "
            "request safety limit"
        )
        if budget is not None:
            budget.last_error = reason
            budget.hard_blocked = True
        if archive is not None:
            archive.discard(staged)
        return False
    if loss_policy == "evidence":
        try:
            archive.commit(staged)
        except _context_archive.ArchiveError as e:
            archive.last_error = str(e)
            if budget is not None:
                budget.last_error = archive.last_error
                budget.hard_blocked = True
            return False
    messages[:] = replacement + tail
    if ledger is not None:
        event = {
            "trigger": trigger,
            # The manual command can use a one-off summarizer model without changing
            # the session model. Keep that routing decision beside the cost it caused.
            "summary_model": model,
            "messages_before": msgs_before,
            "messages_after": len(messages),
            # `est_*` vs `observed_*` carries the measured-vs-estimated distinction in
            # the KEY NAMES rather than in a `measured: true` flag -- cheaper, and it
            # cannot drift out of agreement with the value beside it. Both estimates use
            # the same 4-chars-per-token yardstick, so neither absolute means much but
            # the RATIO between them does.
            "est_tokens_before": est_before,
            "est_tokens_after": estimate_tokens(messages),
            # The server-reported prompt size of the PREVIOUS call -- a LOWER BOUND on
            # what the next one would have cost, since the history grew by an assistant
            # reply and its tool results after that number was observed. None when there
            # is no budget (the `/compact`-without-`--auto-compact` shape), which is
            # exactly the case where an unlabelled number would read as measured.
            "observed_tokens_before": (
                None if budget is None else budget.last_prompt_tokens
            ),
            # #101: what this compaction COST to perform -- the summarization call
            # above, which #99 shipped unledgered and which this key finally prices.
            #
            # #99 declined the field on the grounds that tokens-saved beside a cost
            # invites "the compaction paid for itself". That objection was about the
            # RENDERING, and it is answered there: the marker line reads "$0.0031 to
            # summarize", which cannot be misread as a saving. Per-event rather than
            # bucket-only because the bucket totals every compaction, and which ONE of
            # them was expensive is the question a sawtooth makes you ask.
            "cost": round(cost, 6),
        }
        if evidence_fallback:
            event["summary_mode"] = "evidence_fallback"
        ledger.record_compaction(event)
    # #116: the LAST piece of post-compaction bookkeeping to move in here, and it must
    # stay BELOW the event above -- `observed_tokens_before` reads the value this line
    # clears, so a reset hoisted above the recording silently nulls every automatic
    # event and leaves the estimate as the only number. Deliberately NOT nested inside
    # the `if ledger is not None` block one line up: a `/compact` in a session with a
    # budget and no ledger still has a stale count to clear.
    if budget is not None:
        budget.last_prompt_tokens = None  # observation is stale after compaction
        budget.last_prompt_estimate = None
        budget.hard_blocked = False
    if evidence_fallback and on_fallback is not None:
        on_fallback(EVIDENCE_FALLBACK_NOTICE)
    return True


def maybe_compact(oai, model: str, messages: List[dict],
                  budget: Optional[Budget], base_kwargs: Optional[dict] = None,
                  on_compact=None, on_blocked=None, on_fallback=None,
                  ledger=None) -> bool:
    """Compact `messages` in place when `budget` says they're over budget.

    The shared gate for every compaction site (`run_loop`'s per-turn check, its
    forced-final turn, and the REPL). `budget=None` (auto-compact off) or an
    under-budget history is a no-op. `on_compact(before, after)` is invoked on
    success (for progress output). Returns True iff the history was compacted.

    #99/#116: `ledger` and `budget` are forwarded, not consumed here. Everything that
    must happen when a compaction succeeds -- the event, the bill, and clearing the now
    stale prompt observation -- belongs to `compact_messages`, because this
    gate is only three of the four compaction sites and `/compact` calls straight past
    it. `on_compact` stays here: it is presentation (the REPL and `run_loop` word it
    differently), not an invariant.
    """
    if budget is None or not budget.over(messages):
        return False
    before = len(messages)
    if not compact_messages(
        oai, model, messages,
        keep_turns=budget.keep_turns, base_kwargs=base_kwargs,
        ledger=ledger, budget=budget, trigger="auto",
        loss_policy=budget.loss_policy, archive=budget.archive,
        protected_system_messages=budget.protected_system_messages,
        max_live_bytes=budget.request_bytes,
        preserve_images=budget.preserve_images,
        on_fallback=on_fallback,
    ):
        if budget.over_bytes(messages):
            budget.hard_blocked = True
        reason = budget.last_error
        if reason is None and budget.archive is not None:
            reason = budget.archive.last_error
        if on_blocked is not None and reason:
            on_blocked(reason)
        return False
    if on_compact is not None:
        on_compact(before, len(messages))
    return True
