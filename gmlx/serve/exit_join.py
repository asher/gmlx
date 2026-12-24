"""Worker threads stopped before the interpreter finalizes.

MLX keeps one compile cache per thread, and a thread that ran a compiled
function empties its cache under the GIL as it exits. A daemon thread still
alive when the interpreter finalizes exits inside its next take of the GIL,
after the interpreter is gone, and that emptying then crashes the process
(SIGSEGV, exit code -11) after a clean shutdown (docs/upstream-defects.md).
A worker registered here is stopped at exit, ahead of the finalization, so
its thread ends while Python still runs.

The workers stop one after another, each joined for up to 10 s, and the
joins take at most 12 s of gmlx serve stop's 15 s before its SIGKILL: a
later worker gets what is left, and none once it is spent. A worker not
joined is logged by name. A second Ctrl-C during a join ends the exit hook
there, and the workers after it are not stopped: on a server with several
models, that is the way to leave at once.

A worker still loading a model cannot be stopped, and a load can run far
past the joins. When the serve ends with one loading in the background (a
preload or a keep-warm load) on a stop's SIGTERM or Ctrl-C,
``end_if_loading`` stops the ready workers, runs the exit hooks registered
with ``at_exit`` and ends the process, all within 14 s: Python's own exit
would first wait for every thread pool's queued work, then finalize with
the loader alive. The other exit hooks do not run then; they stop threads
and print diagnostics, which the process end makes moot. That end comes
after uvicorn's graceful shutdown, which waits, as before, for every open
request, one waiting on an on-demand load or a long stream included, until
serve stop ends the process with SIGKILL at 15 s. Any other exit that
leaves a worker running ends from the last exit hook, after every hook
registered since, so the finalization never runs with the worker's thread
alive.
"""

from __future__ import annotations

import atexit
import logging
import os
import sys
import threading
import time
import weakref

_log = logging.getLogger(__name__)

# The longest join of one worker at exit, and of all of them, and the
# longest end of the serve with a model still loading.
_JOIN_S = 10.0
_EXIT_JOIN_S = 12.0
_END_S = 14.0

_lock = threading.Lock()
# Weak references to the (stop, loading, tell) methods registered, in
# order, and whether loading() names only some of the stop's workers.
_stops: list = []
_hooked = False
_exiting = False
# Whether the exit left a worker running, and the status the process ends
# with then: the serve's, else a failure.
_left = False
_code = 1
# The exit hooks that run as well when the serve ends with a model
# loading, as (first, hook).
_also: list = []


def _weak(fn):
    if fn is None:
        return lambda: None
    return weakref.WeakMethod(fn) if hasattr(fn, "__self__") else (lambda: fn)


def stop_at_exit(stop, loading=None, *, tell=None, some: bool = False) -> None:
    """Call ``stop(timeout=...)`` at interpreter exit: a bound method that
    stops its worker, joins the worker's thread for up to ``timeout``
    seconds, logs the worker by name if it is still running and returns
    False then. ``loading()`` tells whether the worker is still loading its
    model. A stop of several threads may pass ``tell()``, which tells them
    to end and is called for every such stop before the first join, so
    they end while earlier workers are joined, and ``some``: loading()
    then means some of them load, and the stop still has its join for the
    others. Held weakly, so a worker dropped before then is not kept alive
    or stopped again."""
    global _hooked
    with _lock:
        _stops[:] = [r for r in _stops if r[0]() is not None]
        _stops.append((_weak(stop), _weak(loading), _weak(tell), bool(some)))
        if not _hooked:
            atexit.register(_stop_all)
            _hooked = True


def stops_at_exit(stop) -> bool:
    """Whether ``stop`` is registered with :func:`stop_at_exit`."""
    with _lock:
        return any(r[0]() == stop for r in _stops)


def run_first() -> None:
    """Put the exit hook ahead of every atexit hook registered so far
    (atexit runs the last registered first). A worker's load registers
    hooks of its own, such as the stream feeder's and the prefetcher's
    closes, which must run after the worker has stopped."""
    with _lock:
        if _hooked:
            atexit.unregister(_stop_all)
            atexit.register(_stop_all)


def at_exit(fn, *, first: bool = False) -> None:
    """Register ``fn`` with atexit, to run as well when the serve ends with
    a model still loading (``end_if_loading``): an exit hook whose work a
    user would miss, such as writes still queued. There the ``first`` hooks
    run ahead of the others, in the order registered: writes of user data
    come before work that only saves time later."""
    atexit.register(fn)
    _also.append((first, fn))


def exiting() -> bool:
    """Whether the exit hook has started stopping the workers."""
    return _exiting


def exit_on_sigterm() -> None:
    """End the process on SIGTERM through a normal exit, so atexit runs:
    the workers' stops, the held prompt cache stores, the APC disk drain
    and the residency flush. uvicorn takes SIGTERM while it serves, then
    puts back the handler it found and raises the signal again, and the
    default handler would end the process there, before atexit. Only
    Python's default handling (SIG_DFL) is replaced, so a parent that
    ignored SIGTERM or installed its own handler keeps it. The exit
    status is 143, what a shell reports for a SIGTERM death. Main thread
    only."""
    import signal

    if signal.getsignal(signal.SIGTERM) is not signal.SIG_DFL:
        return

    def _exit(signum, _frame):
        raise SystemExit(128 + signum)

    signal.signal(signal.SIGTERM, _exit)


def end_if_loading(code: int, error: BaseException | None = None) -> None:
    """The serve ends with exit status ``code``, on ``error`` if one left
    it. If a worker is still loading, log the error, stop the ready workers,
    run the ``at_exit`` hooks and end the process with ``code`` within
    ``_END_S``, skipping the thread pool joins, the other exit hooks and
    the finalization."""
    global _code
    _code = code
    with _lock:
        refs = [r[1]() for r in _stops]
    if not any(fn is not None and fn() for fn in refs):
        return
    if error is not None:
        # The process ends before Python could print it.
        _log.error("the server stopped on an error with a model loading",
                   exc_info=error)
    # A hook that outlasts the budget is cut short with the process.
    timer = threading.Timer(_END_S, _end, (code,))
    timer.daemon = True
    timer.start()
    try:
        _stop_all()
        hooks = ([fn for first, fn in _also if first]
                 + [fn for first, fn in reversed(_also) if not first])
        for fn in hooks:
            try:
                fn()
            except Exception:  # noqa: BLE001
                _log.exception("an exit hook failed")
    finally:
        _end(code)


def _stop_all() -> None:
    global _exiting, _left
    _exiting = True
    with _lock:
        refs, _stops[:] = list(_stops), []
    end = time.monotonic() + _EXIT_JOIN_S
    stopped = 0
    try:
        for _stop, _loading, tell_ref, _some in refs:
            tell = tell_ref()
            if tell is not None:
                try:
                    tell()
                except Exception:  # noqa: BLE001
                    _log.exception("stopping a worker at exit failed")
        for stop_ref, loading_ref, _tell, some in refs:
            stop, loading = stop_ref(), loading_ref()
            if stop is not None:
                try:
                    # A load does not stop, so its join is not waited on.
                    wait = (0.0 if not some and loading is not None and loading() else
                            max(0.0, min(_JOIN_S, end - time.monotonic())))
                    if stop(timeout=wait) is False:
                        _left = True
                except Exception:  # noqa: BLE001
                    _left = True
                    _log.exception("stopping a worker at exit failed")
            stopped += 1
    finally:
        if stopped < len(refs):
            _left = True


def _end(code: int) -> None:
    """Flush the logs and the standard streams and end the process with
    ``code``, with no thread pool join, atexit hook or finalization."""
    try:
        logging.shutdown()
        for stream in (sys.stdout, sys.stderr):
            if stream is not None:
                stream.flush()
    finally:
        os._exit(code)


def _last() -> None:
    # Registered at import, so it runs after the hooks registered since:
    # the workers' stops and what their loads registered.
    if _left:
        _end(_code)


atexit.register(_last)
