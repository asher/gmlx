"""Tables a load holds in memory as their file bytes, priced as reclaimable.

An arch that holds its tables when they fit (``table_stream.holds_tables``,
Hy4-flash's 63 GB engram table) keeps them as one array each
(``table_pread.install_deferred_tables``). The sizings that read memory
(the pool, the governor, the MLX cache limit, the prompt cache) count
those bytes as room, as when the table is read from the file. Before a
model is refused, evicted or has its experts streamed for memory, and
before the prompt cache gives up room, ``reclaim_held_tables`` drops held
tables: from then on the table is read from the file.

A drop runs on the holder's generation worker, between two steps
(``at_step_boundary``): a request thread never drops, books or claims.
A serve load runs on the worker that then steps the model, so the hold
names the thread that loads it.
A table the model's ``tables: memory`` pins is not registered here, and is
priced as a weight.
"""
from __future__ import annotations

import itertools
import logging
import threading
import weakref

_log = logging.getLogger(__name__)

_LOCK = threading.Lock()
_SEQ = itertools.count()
# How long a reclaim waits for the holder's worker to reach a step boundary.
_WAIT_S = 120.0


class _Holder:
    __slots__ = ("ref", "nbytes", "seq", "thread", "steps", "due")

    def __init__(self, model, nbytes: int):
        self.ref = weakref.ref(model)
        self.nbytes = int(nbytes)
        self.seq = next(_SEQ)
        # The thread that loaded the model, and whether it steps it.
        self.thread = threading.get_ident()
        self.steps = False
        # Set by a reclaim; the worker drops the tables and sets it.
        self.due: threading.Event | None = None


_HOLDERS: dict[int, _Holder] = {}


def hold(model, nbytes: int) -> None:
    """Register ``model``'s tables held in memory, ``nbytes`` in all, as
    reclaimable."""
    if nbytes <= 0:
        return
    with _LOCK:
        _HOLDERS[id(model)] = _Holder(model, nbytes)
        weakref.finalize(model, _forget, id(model))


def _forget(key: int) -> None:
    with _LOCK:
        _HOLDERS.pop(key, None)


def released(model) -> None:
    """``model`` holds no table any more."""
    _forget(id(model))


def reclaimable_bytes() -> int:
    """Bytes of the held tables a reclaim can drop: those of models a
    worker steps. A ``run`` or ``chat`` has none, and its table is a
    weight."""
    with _LOCK:
        return sum(h.nbytes for h in _HOLDERS.values()
                   if h.steps and h.ref() is not None)


def reclaim_held_tables(need: int) -> int:
    """Drop held tables, the oldest hold first, until ``need`` bytes are
    freed or none is left. Each drop runs on its holder's worker at its
    next step boundary; the call waits for them, except for the caller's
    own worker's, which drops at the end of the step the caller runs in.
    A holder whose worker has never stepped is left alone. Returns the
    bytes dropped or due to drop."""
    if need <= 0:
        return 0
    me = threading.get_ident()
    waits = []
    freed = 0
    with _LOCK:
        for h in sorted(_HOLDERS.values(), key=lambda h: h.seq):
            if freed >= need:
                break
            if h.ref() is None or not h.steps:
                continue
            if h.due is None:
                h.due = threading.Event()
            freed += h.nbytes
            if h.thread != me:
                waits.append(h.due)
    for due in waits:
        if not due.wait(_WAIT_S):
            _log.warning("[tables] a held table's worker did not reach a "
                         "step boundary in %.0f s", _WAIT_S)
    if freed:
        _log.info("[tables] reclaimed %.1f GB of held tables for %.1f GB",
                  freed / 1e9, need / 1e9)
    return freed


def at_step_boundary() -> None:
    """A generation worker calls this between steps: it drops the held
    tables of the models it loaded when a reclaim asked for them."""
    if not _HOLDERS:
        return
    me = threading.get_ident()
    with _LOCK:
        mine = [h for h in _HOLDERS.values() if h.thread == me]
    for h in mine:
        h.steps = True
        model = h.ref()
        if h.due is None or model is None:
            continue
        from .table_pread import drop_held_tables

        try:
            dropped = drop_held_tables(model)
            _log.warning("[tables] the tables held in memory, %.1f GB, are "
                         "read from the file: another load or cache needs "
                         "the room", dropped / 1e9)
        finally:
            released(model)
            h.due.set()
