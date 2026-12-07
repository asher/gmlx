"""Tables a load holds in memory by its arch's rule, priced as reclaimable.

An arch that holds its tables when they fit (``table_stream.holds_tables``)
keeps them in memory: Hy4-flash's 63 GB engram table as one array of its
file bytes (``table_pread.install_deferred_tables``), and the per-layer
embedding table of Qwen4 and Qwen3.8-Flash-Next as the weight its load
maps (``table_stream.hold_gathered_tables``). The sizings that read memory
(the pool, the governor, the MLX cache limit, the prompt cache) count
those bytes as room, as when the table is read from the file. Before a
model is refused, evicted or has its experts streamed for memory, and
before the prompt cache gives up room, ``reclaim_held_tables`` drops held
tables: from then on the table is read from the file.

A drop runs on the holder's generation worker: inline when that worker
asks, else between two steps (``at_step_boundary``) while the asking
thread waits. The ask wakes a worker that waits for its next request, so
the drop runs at once and not when that wait ends. A serve load runs on
the worker that then steps the model, so the hold names the thread that
loads it. A table a reclaim asked for is no longer room, and a reclaim
counts only the bytes whose drop ran.
A table the model's ``tables: memory`` pins is not registered here, and
is priced as a weight; so is one whose worker ended or whose drop failed.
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
    __slots__ = ("ref", "key", "nbytes", "seq", "thread", "steps", "asked",
                 "done", "freed", "wake", "__weakref__")

    def __init__(self, model, nbytes: int):
        self.ref = weakref.ref(model)
        self.key = id(model)
        self.nbytes = int(nbytes)
        self.seq = next(_SEQ)
        # The thread that loaded the model, and whether it steps it.
        self.thread = threading.get_ident()
        self.steps = False
        # Set by a reclaim: the worker drops the tables at its next
        # boundary, and they are room no more.
        self.asked = False
        # Set when the holder leaves; ``freed`` says whether its bytes
        # left memory (a drop that ran, or the model collected).
        self.done = threading.Event()
        self.freed = False
        # Wakes the worker from its wait for a request (``at_step_boundary``).
        self.wake = None


_HOLDERS: dict[int, _Holder] = {}


def hold(model, nbytes: int) -> None:
    """Register ``model``'s tables held in memory, ``nbytes`` in all, as
    reclaimable."""
    if nbytes <= 0:
        return
    h = _Holder(model, nbytes)
    with _LOCK:
        _HOLDERS[h.key] = h
    weakref.finalize(model, _collected, weakref.ref(h))


def _leave(h: _Holder, freed: bool) -> None:
    """``h`` holds no table any more, its bytes gone when ``freed``; a
    reclaim waiting on it wakes."""
    with _LOCK:
        if _HOLDERS.get(h.key) is not h:
            return
        del _HOLDERS[h.key]
        h.freed = freed
    h.done.set()


def _collected(href) -> None:
    h = href()
    if h is not None:
        _leave(h, True)


def released(model) -> None:
    """``model``'s held tables were dropped: their bytes are freed."""
    with _LOCK:
        h = _HOLDERS.get(id(model))
    if h is not None and h.ref() is model:
        _leave(h, True)


def worker_exited() -> None:
    """The calling generation worker ends. The tables of the models it
    loaded are room no more, since no boundary will drop them, and a
    reclaim waiting on them wakes with nothing freed."""
    me = threading.get_ident()
    with _LOCK:
        mine = [h for h in _HOLDERS.values() if h.thread == me]
    for h in mine:
        _leave(h, False)


def reclaimable_bytes() -> int:
    """Bytes of the held tables a reclaim can drop: those of models a
    worker steps that no reclaim asked for yet. A ``run`` or ``chat`` has
    none, and its table is a weight."""
    with _LOCK:
        return sum(h.nbytes for h in _HOLDERS.values()
                   if h.steps and not h.asked and h.ref() is not None)


class Held:
    """The tables reclaimable at one read, followed through later drops.
    A caller that priced them as room judges its ask by these: a table
    that left between the read and the ask, through its own worker's drop
    or its model's collection, counts as freed."""

    def __init__(self):
        with _LOCK:
            self._hs = tuple(h for h in _HOLDERS.values()
                             if h.steps and not h.asked
                             and h.ref() is not None)
        self.nbytes = sum(h.nbytes for h in self._hs)

    def __or__(self, other: "Held") -> "Held":
        """The tables of both reads, each once."""
        out = object.__new__(Held)
        out._hs = self._hs + tuple(
            h for h in other._hs if not any(h is g for g in self._hs))
        out.nbytes = sum(h.nbytes for h in out._hs)
        return out

    def freed(self) -> int:
        """Bytes of these tables that left memory since the read."""
        return sum(h.nbytes for h in self._hs
                   if h.done.is_set() and h.freed)

    def unfreed(self) -> int:
        """Bytes of these tables still in memory that are room no more:
        asked for and not dropped yet, or left without a drop (a drop that
        failed, a worker that ended)."""
        return sum(h.nbytes for h in self._hs
                   if (h.asked or h.done.is_set())
                   and not (h.done.is_set() and h.freed))


def reclaim_held_tables(need: int) -> int:
    """Drop held tables until ``need`` bytes are freed or none is left:
    the caller's own worker's first, inline, then the oldest hold first.
    Another worker drops at its next step boundary while the call waits,
    up to ``_WAIT_S``. A caller that is itself a holder's worker asks the
    others and does not wait, so two such workers never wait on each
    other. A holder whose worker has never stepped is left alone, and so
    is another worker's that a reclaim asked for already: it is room no
    more, and counts nothing toward ``need``. A caller still short after
    its own asks waits on those too, so a ``Held`` read before that ask
    credits their drop. Returns the bytes whose drop ran on this call's
    asks."""
    if need <= 0:
        return 0
    me = threading.get_ident()
    picks = []
    skipped = []
    asked = 0
    with _LOCK:
        holder_worker = any(h.thread == me for h in _HOLDERS.values())
        for h in sorted(_HOLDERS.values(),
                        key=lambda h: (h.thread != me, h.seq)):
            if asked >= need:
                break
            if h.ref() is None or not h.steps:
                continue
            if h.asked and h.thread != me:
                skipped.append(h)
                continue
            h.asked = True
            asked += h.nbytes
            picks.append(h)
    for h in picks:
        if h.thread != me and h.wake is not None:
            # An idle worker drops at once, not when its wait ends.
            h.wake()
    freed = 0
    for h in picks:
        if h.thread == me:
            freed += _drop(h)
        elif not holder_worker:
            if not h.done.wait(_WAIT_S):
                _log.warning("[tables] a held table's worker did not reach "
                             "a step boundary in %.0f s", _WAIT_S)
            elif h.freed:
                freed += h.nbytes
    if freed < need and not holder_worker:
        for h in skipped:
            if not h.done.wait(_WAIT_S):
                _log.warning("[tables] a held table's worker did not reach "
                             "a step boundary in %.0f s", _WAIT_S)
    if freed:
        _log.info("[tables] reclaimed %.1f GB of held tables for %.1f GB",
                  freed / 1e9, need / 1e9)
    return freed


def _drop(h: _Holder) -> int:
    """On ``h``'s worker: drop its tables, and return the bytes freed. A
    drop that raises is logged and frees nothing: the table stays, priced
    as a weight, and the worker's requests go on."""
    model = h.ref()
    if model is None:
        return 0
    from .table_pread import drop_held_tables

    try:
        dropped = drop_held_tables(model)
    except Exception:
        _log.warning("[tables] dropping a held table failed; it stays in "
                     "memory", exc_info=True)
        _leave(h, False)
        return 0
    if dropped:
        _log.warning("[tables] the tables held in memory, %.1f GB, are "
                     "read from the file: another load or cache needs the "
                     "room", dropped / 1e9)
    _leave(h, bool(dropped))
    return h.nbytes if dropped else 0


def at_step_boundary(wake=None) -> None:
    """A generation worker calls this between steps: it drops the held
    tables of the models it loaded when a reclaim asked for them.
    ``wake`` ends the worker's wait for its next request; a reclaim calls
    it when it asks."""
    if not _HOLDERS:
        return
    me = threading.get_ident()
    with _LOCK:
        mine = [h for h in _HOLDERS.values() if h.thread == me]
    for h in mine:
        h.steps = True
        if wake is not None:
            h.wake = wake
        if h.asked:
            _drop(h)
