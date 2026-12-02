"""Worker threads stopped before the interpreter finalizes.

MLX keeps one compile cache per thread, and a thread that ran a compiled
function empties its cache under the GIL as it exits. A daemon thread still
alive when the interpreter finalizes exits inside its next take of the GIL,
after the interpreter is gone, and that emptying then crashes the process
(SIGSEGV, exit code -11) after a clean shutdown (docs/upstream-defects.md).
A worker registered here is stopped at exit, ahead of the finalization, so
its thread ends while Python still runs.
"""

from __future__ import annotations

import atexit
import logging
import threading
import weakref

_log = logging.getLogger(__name__)

_lock = threading.Lock()
# Weak references to the stop methods registered, in order.
_stops: list = []
_hooked = False


def stop_at_exit(stop) -> None:
    """Call ``stop`` at interpreter exit: a bound method that stops its
    worker and joins the worker's thread. Held weakly, so a worker dropped
    before then is not kept alive or stopped again."""
    global _hooked
    ref = (weakref.WeakMethod(stop) if hasattr(stop, "__self__")
           else (lambda: stop))
    with _lock:
        _stops.append(ref)
        if not _hooked:
            atexit.register(_stop_all)
            _hooked = True


def _stop_all() -> None:
    with _lock:
        refs, _stops[:] = list(_stops), []
    for ref in refs:
        stop = ref()
        if stop is None:
            continue
        try:
            stop()
        except Exception:  # noqa: BLE001
            _log.exception("stopping a worker at exit failed")
