"""Worker threads stopped before the interpreter finalizes.

MLX keeps one compile cache per thread, and a thread that ran a compiled
function empties its cache under the GIL as it exits. A daemon thread still
alive when the interpreter finalizes exits inside its next take of the GIL,
after the interpreter is gone, and that emptying then crashes the process
(SIGSEGV, exit code -11) after a clean shutdown (docs/upstream-defects.md).
A worker registered here is stopped at exit, ahead of the finalization, so
its thread ends while Python still runs.

The workers stop one after another, each joined for up to 10 s and all of
them for up to 12 s, so a stop's exit stays inside gmlx serve stop's 15 s
before its SIGKILL: a later worker gets what is left, and none once it is
spent. A worker not joined is logged by name, and the exit goes on without
it. A second Ctrl-C during a join ends the exit hook there, and the workers
after it are not stopped: on a server with several models, that is the way
to leave at once.
"""

from __future__ import annotations

import atexit
import logging
import threading
import time
import weakref

_log = logging.getLogger(__name__)

# The longest join of one worker at exit, and of all of them.
_JOIN_S = 10.0
_EXIT_JOIN_S = 12.0

_lock = threading.Lock()
# Weak references to the stop methods registered, in order.
_stops: list = []
_hooked = False
_exiting = False


def stop_at_exit(stop) -> None:
    """Call ``stop(timeout=...)`` at interpreter exit: a bound method that
    stops its worker, joins the worker's thread for up to ``timeout``
    seconds and logs the worker by name if it is still running. Held
    weakly, so a worker dropped before then is not kept alive or stopped
    again."""
    global _hooked
    ref = (weakref.WeakMethod(stop) if hasattr(stop, "__self__")
           else (lambda: stop))
    with _lock:
        _stops[:] = [r for r in _stops if r() is not None]
        _stops.append(ref)
        if not _hooked:
            atexit.register(_stop_all)
            _hooked = True


def run_first() -> None:
    """Put the exit hook ahead of every atexit hook registered so far
    (atexit runs the last registered first). A worker's load registers
    hooks of its own, such as the stream feeder's and the prefetcher's
    closes, which must run after the worker has stopped."""
    with _lock:
        if _hooked:
            atexit.unregister(_stop_all)
            atexit.register(_stop_all)


def exiting() -> bool:
    """Whether the exit hook has started stopping the workers."""
    return _exiting


def exit_on_sigterm() -> None:
    """End the process on SIGTERM through a normal exit, so atexit runs:
    the workers' stops, the held prompt cache stores, the APC disk drain
    and the residency flush. uvicorn takes SIGTERM while it serves, then
    puts back the handler it found and raises the signal again, and the
    default handler would end the process there, before atexit. The exit
    status is 143, what a shell reports for a SIGTERM death. Main thread
    only."""
    import signal

    def _exit(signum, _frame):
        raise SystemExit(128 + signum)

    signal.signal(signal.SIGTERM, _exit)


def _stop_all() -> None:
    global _exiting
    _exiting = True
    with _lock:
        refs, _stops[:] = list(_stops), []
    end = time.monotonic() + _EXIT_JOIN_S
    for ref in refs:
        stop = ref()
        if stop is None:
            continue
        try:
            stop(timeout=max(0.0, min(_JOIN_S, end - time.monotonic())))
        except Exception:  # noqa: BLE001
            _log.exception("stopping a worker at exit failed")
