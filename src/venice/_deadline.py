"""Scoped wall-clock and soft-stop handling for a code session."""
from __future__ import annotations

import contextlib
import contextvars
import signal
import threading
import time

from . import _numeric

_MAX_RESERVE = 60.0
_TERM_GRACE = 15.0
_MAX_TIMER_INTERVAL = 86400.0
_current = contextvars.ContextVar("code_deadline", default=None)
_finalizing = contextvars.ContextVar("code_deadline_finalizing", default=False)


class Stop(BaseException):
    """Unwind blocking work without entering API retries or tool error handlers."""


def seconds(value) -> float:
    value = _numeric.finite_float(value)
    if value <= 0:
        raise ValueError("must be > 0")
    return value


class _Deadline:
    def __init__(self, started, limit):
        self.end = None if limit is None else started + limit
        self.cutoff = None if limit is None else self.end - min(_MAX_RESERVE, limit / 2)
        self.term_end = None
        self.reason = None
        self.interruptible = False
        self.timer = False

    def stop_reason(self):
        if self.reason is None and self.cutoff is not None:
            if time.monotonic() >= self.cutoff:
                self.reason = "deadline"
        return self.reason

    def remaining(self):
        finishing = _finalizing.get()
        until = self.end if finishing else self.cutoff
        if finishing and self.term_end is not None:
            until = self.term_end if until is None else min(until, self.term_end)
        return None if until is None else until - time.monotonic()

    def arm(self):
        if self.timer:
            remaining = self.remaining()
            # Keep setitimer's argument representable even for very large limits.
            interval = (
                0 if remaining is None else min(_MAX_TIMER_INTERVAL, max(1e-6, remaining))
            )
            signal.setitimer(signal.ITIMER_REAL, interval)

    def on_term(self, _signum, _frame):
        if self.term_end is None:
            self.term_end = time.monotonic() + _TERM_GRACE
            self.reason = self.reason or "sigterm"
            if _finalizing.get():
                self.arm()
            elif self.interruptible:
                raise Stop()

    def on_alarm(self, _signum, _frame):
        remaining = self.remaining()
        if remaining is None:
            return
        if remaining > 0:
            self.arm()
            return
        if not _finalizing.get():
            self.stop_reason()
        if self.interruptible:
            raise Stop()


@contextlib.contextmanager
def session(started, limit):
    state = _Deadline(started, limit)
    token = _current.set(state)
    try:
        with contextlib.ExitStack() as cleanup:
            if threading.current_thread() is threading.main_thread():
                previous = signal.signal(signal.SIGTERM, state.on_term)
                cleanup.callback(signal.signal, signal.SIGTERM, previous)
                # An embedding application may already own the process timer.
                if hasattr(signal, "setitimer") and not any(
                    signal.getitimer(signal.ITIMER_REAL)
                ):
                    previous = signal.signal(signal.SIGALRM, state.on_alarm)
                    cleanup.callback(signal.signal, signal.SIGALRM, previous)
                    cleanup.callback(signal.setitimer, signal.ITIMER_REAL, 0)
                    state.timer = True
                    state.arm()
            yield
    finally:
        _current.reset(token)


def reason():
    state = _current.get()
    return state.stop_reason() if state is not None else None


def check():
    state = _current.get()
    if state is not None:
        if _finalizing.get():
            remaining = state.remaining()
            if remaining is not None and remaining <= 0:
                raise Stop()
        elif state.stop_reason() is not None:
            raise Stop()


@contextlib.contextmanager
def work():
    """Interrupt blocking work on the main thread; leave bookkeeping intact."""
    state = _current.get()
    if state is None or threading.current_thread() is not threading.main_thread():
        check()
        yield
        return
    previous = state.interruptible
    try:
        state.interruptible = True
        check()
        yield
    finally:
        state.interruptible = previous


@contextlib.contextmanager
def finalizing():
    state = _current.get()
    token = _finalizing.set(True)
    try:
        state.arm()
        yield
    finally:
        if state.timer:
            signal.setitimer(signal.ITIMER_REAL, 0)
        _finalizing.reset(token)


def io_timeout(timeout):
    """Bound transport waits, including requests running in worker threads."""
    state = _current.get()
    if state is not None:
        check()
        remaining = state.remaining()
        if remaining is not None:
            remaining = max(1e-6, remaining)
            return remaining if timeout is None else min(timeout, remaining)
    return timeout


def completion(oai, **kwargs):
    with work():
        state = _current.get()
        if state is not None:
            timeout = io_timeout(None)
            if timeout is not None:
                kwargs["timeout"] = min(timeout, _MAX_TIMER_INTERVAL)
                with_options = getattr(oai, "with_options", None)
                if callable(with_options):
                    oai = with_options(max_retries=0)
        return oai.chat.completions.create(**kwargs)
