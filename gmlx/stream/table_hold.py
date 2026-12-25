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
A table held only by its arch's rule where a load that cannot hold it
reads it from the file (``early``: the per-layer tables of Qwen4 and
Flash-Next) drops before any other, and a load drops it before it waits
for the memory to settle: with it gone the memory is that of a load that
reads it from the file. Any other table (Hy4-flash's engram table) drops
only once the settled memory is short.
A table the model's ``tables: memory`` pins is not registered here, and
is priced as a weight; so is one whose worker ended or whose drop failed
(``failed_bytes``). A load does not wait for the drop it asks for, so a
drop that fails tells those that priced it as room (``on_drop_failed``):
the serve pool then evicts for it at once, as a load over its budget does.

A load that reads its table from the file from the start reads a decode's
rows through mlx-kquant's row cache (``table_stream._file_rows``), so a
request finds the rows of the requests before it there. A held table
reads none: its worker keeps the tokens of the requests it served
(``row_record``), and after the drop, while the worker is idle and no
model load runs (``loading``), reads their rows into the row cache
(``table_stream.replay_table_rows``). The next request then finds them as
it would on that load.
"""
from __future__ import annotations

import collections
import contextlib
import itertools
import logging
import sys
import threading
import time
import weakref

_log = logging.getLogger(__name__)

_LOCK = threading.Lock()
_SEQ = itertools.count()
# How long a reclaim waits for the holder's worker to reach a step boundary.
_WAIT_S = 120.0
# How often such a wait lets go of the holders of collected models.
_REAP_S = 0.05
# The tokens a holder keeps of the requests it served, newest first: the
# drop reads their rows into the row cache, 16 a token on Qwen4, each a
# page read.
_RECORD_TOKENS = 4096
# How often a worker that waits between its passes, on a drop or on a
# prompt cache's lock, drops its own tables a reclaim asked for.
_SERVE_S = 0.002
# Per thread: whether it is between two passes of the models it steps
# (``between_passes``).
_PASSES = threading.local()
# Thread -> the threads whose tables it waits on while it cannot drop its
# own (``give_way``): a wait that would close a cycle is not taken.
_BLOCKED: dict[int, frozenset] = {}


class _Holder:
    __slots__ = ("ref", "key", "nbytes", "seq", "thread", "steps", "asked",
                 "done", "freed", "gone", "left", "released", "wake",
                 "record", "records", "recorded", "prep", "early",
                 "in_drop", "asked_at", "asker", "stream", "__weakref__")

    def __init__(self, model, nbytes: int, record=None, early=False):
        self.ref = weakref.ref(model)
        self.key = id(model)
        self.nbytes = int(nbytes)
        self.seq = next(_SEQ)
        # The thread that loaded the model, and whether it steps it.
        self.thread = threading.get_ident()
        self.steps = False
        # Set by a reclaim: the worker drops the tables at its next
        # boundary, and they are room no more. When, and the thread that
        # asked (``dropping``).
        self.asked = False
        self.asked_at = 0.0
        self.asker = None
        # Set when the holder leaves; ``freed`` says whether its bytes
        # left memory (a drop that ran, or the model collected).
        self.done = threading.Event()
        self.freed = False
        # Set by its drop, under the lock and before it lets go of the
        # tables' bytes (``_drop``), or when its model goes. ``left``: the
        # bytes that leave memory then; a table the drop reads from an
        # MLX-tracked map stays in it.
        self.gone = False
        self.left = 0
        # Set under the lock once the drop let go of the tables' bytes:
        # from ``gone`` until then they may still be in memory.
        self.released = False
        # Wakes the worker from its wait for a request (``at_step_boundary``).
        self.wake = None
        # (tokens of history a row hashes, the id that fills a short one),
        # or None for tables read through no row cache; the token records
        # of the requests served, and their tokens.
        self.record = record
        self.records: collections.deque = collections.deque()
        self.recorded = 0
        # (set when made, what ``table_pread.prepare_drop`` made): the
        # drop's maps, made off the worker once a reclaim asks.
        self.prep = None
        # Drops before any other, and before a wait for memory to settle
        # (``hold``).
        self.early = bool(early)
        # Set while its worker drops the tables (``_drop``), which tells
        # the waiters itself once the bytes left memory.
        self.in_drop = False
        # Its worker's default stream, read at its step boundaries: the
        # drop waits for the steps on it (``_settle``).
        self.stream = None


_HOLDERS: dict[int, _Holder] = {}
# By model id: (the model, weakly, the bytes) of tables whose drop failed,
# still in memory and a weight from then on (``failed_bytes``).
_FAILED: dict = {}
# Bound methods a failed drop calls, held weakly (``on_drop_failed``).
_ON_FAILED: list = []


def on_drop_failed(method) -> None:
    """Call the bound ``method`` on the dropping worker each time a drop
    fails: the table stays in memory, so a caller that priced it as room
    judges its memory again. It must not block. Held weakly."""
    with _LOCK:
        _ON_FAILED[:] = [r for r in _ON_FAILED if r() is not None]
        _ON_FAILED.append(weakref.WeakMethod(method))


def _of(h: _Holder, early) -> bool:
    return early is None or h.early == bool(early)


def failed_bytes(*models) -> int:
    """Bytes of the tables of ``models`` whose drop failed: still in
    memory, and a weight."""
    if not _FAILED:
        return 0
    total = 0
    with _LOCK:
        for m in models:
            got = None if m is None else _FAILED.get(id(m))
            if got is not None and got[0]() is m:
                total += got[1]
    return total


def _failed(h: _Holder, model, nbytes: int | None = None) -> None:
    """``h``'s drop failed: count its tables still in memory, ``nbytes``
    (all of them when None), as ``model``'s weight while ``model`` lives,
    then tell the callers that priced them as room."""
    key = id(model)
    with _LOCK:
        _FAILED[key] = (weakref.ref(model, lambda _r: _FAILED.pop(key, None)),
                        h.nbytes if nbytes is None else int(nbytes))
    _leave(h, False)
    with _LOCK:
        calls = [r() for r in _ON_FAILED]
        _ON_FAILED[:] = [r for r, f in zip(_ON_FAILED, calls)
                         if f is not None]
    for call in calls:
        if call is None:
            continue
        try:
            call()
        except Exception:
            _log.warning("[tables] a failed drop's memory check did not "
                         "start", exc_info=True)


def hold(model, nbytes: int, record=None, early: bool = False) -> None:
    """Register ``model``'s tables held in memory, ``nbytes`` in all, as
    reclaimable. ``record``: ``(context, fill)`` of a table whose rows,
    once read from the file, go through the row cache
    (``table_stream.table_row_record``); its worker keeps the tokens of
    the requests it serves (``row_record``). ``early``: tables a load
    that cannot hold them reads from the file; they drop before any
    other, and before a wait for the memory to settle."""
    _reap()
    if nbytes <= 0:
        return
    h = _Holder(model, nbytes, record, early)
    with _LOCK:
        _HOLDERS[h.key] = h
    weakref.finalize(model, _collected, weakref.ref(h))
    from gmlx.memory import reclaim as _reclaim

    _reclaim.register_reclaimable(
        "table_hold",
        "table_hold",
        reclaimable_bytes,
        lambda want: (0, int(reclaim_held_tables(int(want), wait=False))),
    )


def _leave(h: _Holder, freed: bool) -> None:
    """``h`` holds no table any more, its bytes gone when ``freed``; a
    reclaim waiting on it wakes."""
    with _LOCK:
        if _HOLDERS.get(h.key) is not h:
            return
        del _HOLDERS[h.key]
        h.freed = freed
        if freed and not h.gone:
            h.gone, h.left = True, h.nbytes
        if freed and not any(h is g for g in _LETTING_GO):
            h.released = True
        made = None
        if h.prep is not None:
            made, h.prep[1] = h.prep[1], None
        # Under the lock, with the take above: a prep that ends after it
        # finds the holder gone and closes what it made (``_prepare``).
        h.done.set()
    if made is not None:
        # Made for a drop that will not run: the worker ended, or the
        # model went.
        made.close()


# Holders whose model was collected, left at the next call here
# (``_reap``).
_GONE: collections.deque = collections.deque()
# Holders a drop outside their worker's told gone while it still holds
# their tables' bytes (``letting_go``).
_LETTING_GO: list = []


def _collected(href) -> None:
    # A finalizer, which a collection may run inside any ``with _LOCK``
    # of its thread: it takes no lock, and the next call here lets go of
    # the holder.
    _GONE.append(href)


def _reap() -> None:
    """Let go of the holders whose model was collected (``_collected``)."""
    while _GONE:
        try:
            href = _GONE.popleft()
        except IndexError:
            return
        h = href()
        if h is not None:
            _leave(h, True)


def _wait_done(h: _Holder) -> bool:
    """Wait up to ``_WAIT_S`` for ``h`` to leave, letting go meanwhile of
    the holders whose model was collected. False on timeout."""
    end = time.monotonic() + _WAIT_S
    while True:
        _reap()
        left = end - time.monotonic()
        if h.done.wait(max(0.0, min(_REAP_S, left))):
            return True
        if left <= 0:
            return False


def between_passes() -> bool:
    """Whether the calling thread is between two passes of the models it
    steps: its last step boundary (``at_step_boundary``) came after the
    last read of a held table on it (``reading``). Every step it submitted
    then reads the table on the GPU or not at all, and a drop waits for
    those steps (``_settle``)."""
    return getattr(_PASSES, "between", False)


def reading() -> None:
    """A read of a held table starts on the calling thread: the graph it
    builds reads the table until the thread submits it, so the thread
    drops no table inline (``_serve_asks``) until its next step
    boundary."""
    _PASSES.between = False


def pass_submitted() -> None:
    """The calling thread evaluated the graph of the pass it built, or
    submitted it for evaluation: a prefill chunk's, before the prompt
    cache stores a checkpoint of it. Every read of a held table in that
    graph runs on the GPU or has run, as at a step boundary
    (``between_passes``), and a drop waits for it (``_settle``), so a
    room making before the thread's next read may drop its tables
    inline. Nothing is dropped here."""
    _PASSES.between = True


def holding() -> bool:
    """Whether any model holds a table this module prices."""
    _reap()
    return bool(_HOLDERS)


def _serve_asks() -> bool:
    """Between the calling thread's passes, drop its tables a reclaim
    asked for, as its step boundary does. True when it holds a table
    there, so a wait it is in looks again soon."""
    if not between_passes() or not _HOLDERS:
        return False
    me = threading.get_ident()
    with _LOCK:
        mine = [h for h in _HOLDERS.values() if h.thread == me]
    for h in mine:
        if h.asked and h.steps and not h.in_drop:
            _drop(h)
    with _LOCK:
        return any(h.thread == me for h in _HOLDERS.values())


class ServingLock:
    """A reentrant lock whose blocking acquire, on a thread between its
    passes, drops that thread's tables a reclaim asked for while it waits
    (``_serve_asks``). A prompt cache that waits for a drop under its own
    lock then never waits on the worker that waits for that lock: the
    governor tick of a model that holds a table reads every model's
    prompt cache under its lock."""

    def __init__(self):
        self._lock = threading.RLock()

    def acquire(self, blocking: bool = True, timeout: float = -1) -> bool:
        lock = self._lock
        if not blocking or timeout != -1:
            return lock.acquire(blocking, timeout)
        if lock.acquire(blocking=False):
            return True
        while _serve_asks():
            if lock.acquire(timeout=_SERVE_S):
                return True
        return lock.acquire()

    def release(self) -> None:
        self._lock.release()

    def __enter__(self):
        self.acquire()
        return self

    def __exit__(self, *exc) -> None:
        self._lock.release()

    def _is_owned(self) -> bool:
        return self._lock._is_owned()


def give_way(need: int) -> int:
    """For a prompt cache ``need`` bytes short, with no held table counted
    as room: free them from held tables before it evicts. The drops the
    calling thread asked for and that have not run give their room
    first; held tables are asked for the rest, those ``hold`` marked
    early first, then the caller's own, then the oldest, none asked for
    twice. A table another reclaim asked for is that reclaim's room. The
    call waits for every drop it counts on, at most ``_WAIT_S`` in all,
    and stops once the bytes freed cover ``need``. Between its passes
    the caller drops its own tables inline, and those other reclaims ask
    for while it waits. A caller that holds a table and is not between
    its passes neither drops it nor waits on a worker that waits on it.
    Returns the bytes freed."""
    if need <= 0 or not holding():
        return 0
    me = threading.get_ident()
    serving = between_passes()
    now = time.monotonic()
    end = now + _WAIT_S
    with _LOCK:
        hs = list(_HOLDERS.values())
        # Its own tables wait for its next boundary: a worker that waits
        # on them is not waited on, and its tables are not asked for, so
        # the asks go on to those of workers that can drop.
        guard = not serving and any(h.thread == me for h in hs)
        cycle = ({h.thread for h in hs
                  if h.thread != me and _reaches(h.thread, me)}
                 if guard else set())
        counted = [h for h in hs
                   if h.asked and h.steps and h.asker == me
                   and h.asked_at > now - _WAIT_S
                   and (serving or h.thread != me)
                   and h.thread not in cycle]
        got = sum(h.nbytes for h in counted)
        picks = []
        for h in sorted(hs, key=lambda h: (not h.early, h.thread != me,
                                           h.seq)):
            if got >= need:
                break
            if (h.asked or h.ref() is None or not h.steps
                    or (h.thread == me and not serving)
                    or h.thread in cycle):
                continue
            h.asked = True
            h.asked_at = now
            h.asker = me
            got += h.nbytes
            picks.append(h)
        counted += picks
        if guard:
            _BLOCKED[me] = frozenset(h.thread for h in counted
                                     if h.thread != me)
    for h in picks:
        if h.thread != me:
            _prepare(h)
            if h.wake is not None:
                h.wake()
    try:
        while True:
            _reap()
            freed = sum(h.nbytes for h in counted
                        if h.done.is_set() and h.freed)
            covered = freed >= need or all(h.done.is_set() for h in counted)
            # After the look: a drop it saw ran after the asks made before
            # it, and those of its own tables are dropped before it goes
            # on, so their waiter waits for no pass of its.
            fast = _serve_asks()
            if covered:
                return freed
            left = end - time.monotonic()
            if left <= 0:
                _log.warning("[tables] a held table's worker did not reach "
                             "a step boundary in %.0f s", _WAIT_S)
                return freed
            h = next((h for h in counted if not h.done.is_set()), None)
            if h is not None:
                h.done.wait(min(_SERVE_S if fast else _REAP_S, left))
    finally:
        with _LOCK:
            _BLOCKED.pop(me, None)


def _reaches(start: int, me: int) -> bool:
    """Under ``_LOCK``: whether thread ``start`` waits, through workers
    that cannot drop their tables, on a table of ``me``."""
    seen, todo = set(), [start]
    while todo:
        t = todo.pop()
        if t == me:
            return True
        if t in seen:
            continue
        seen.add(t)
        todo.extend(_BLOCKED.get(t, ()))
    return False


def released(model) -> None:
    """``model``'s held tables were dropped: their bytes are freed. Within
    its worker's drop (``_drop``), the drop tells the waiters itself, once
    the bytes left MLX's active memory."""
    _reap()
    with _LOCK:
        h = _HOLDERS.get(id(model))
    if h is not None and h.ref() is model and not h.in_drop:
        _leave(h, True)


def letting_go(model):
    """Before ``released``, by a drop that lets go of ``model``'s tables
    only after it: a watch lists the holder until ``let_go``, which takes
    what this returns. None within its worker's drop, which keeps the
    tables itself (``_drop``)."""
    with _LOCK:
        h = _HOLDERS.get(id(model))
        if h is None or h.ref() is not model or h.in_drop:
            return None
        _LETTING_GO.append(h)
    return h


def let_go(h) -> None:
    """The bytes of the tables of ``h`` (``letting_go``) left memory."""
    if h is None:
        return
    with _LOCK:
        _LETTING_GO[:] = [g for g in _LETTING_GO if g is not h]
        h.released = h.gone


def worker_exited() -> None:
    """The calling generation worker ends. The tables of the models it
    loaded are room no more, since no boundary will drop them, and a
    reclaim waiting on them wakes with nothing freed."""
    me = threading.get_ident()
    _REPLAYS.pop(me, None)
    _reap()
    with _LOCK:
        mine = [h for h in _HOLDERS.values() if h.thread == me]
    for h in mine:
        _leave(h, False)


def _mine_recording() -> _Holder | None:
    """The holder of the calling worker that keeps token records."""
    _reap()
    if not _HOLDERS:
        return None
    me = threading.get_ident()
    with _LOCK:
        return next((h for h in _HOLDERS.values()
                     if h.thread == me and h.record is not None
                     and not h.asked), None)


def row_record(prompt_ids) -> list | None:
    """The token record of a request the calling worker starts, or None
    when its model holds no table that keeps one: the prompt's last
    tokens, as many as the decode's first row hashes, then each token
    the request generates (the worker appends them). ``row_record_done``
    keeps it."""
    h = _mine_recording()
    if h is None:
        return None
    context, fill = h.record
    head = [int(t) for t in list(prompt_ids)[-(context + 1):]]
    return [fill] * (context + 1 - len(head)) + head


def row_record_done(rec: list) -> None:
    """Keep the record of a request the calling worker finished, for the
    drop of its model's table: the newest ``_RECORD_TOKENS`` tokens of
    such records, less each record's last token, which no step reads.
    Nothing once the table dropped."""
    h = _mine_recording()
    if h is None or len(rec) <= h.record[0] + 1:
        return
    import numpy as np

    context = h.record[0]
    arr = np.asarray(rec[-(_RECORD_TOKENS + context + 1):-1],
                     dtype=np.int64)
    with _LOCK:
        h.records.append(arr)
        h.recorded += arr.size - context
        while h.recorded > _RECORD_TOKENS and len(h.records) > 1:
            h.recorded -= h.records.popleft().size - context


# By worker thread: the reads of the rows of the token records of the
# table its worker dropped, still to run (``table_stream.replay_table_rows``).
_REPLAYS: dict = {}
# Model loads in flight (``loading``).
_LOADS = 0


@contextlib.contextmanager
def loading():
    """A model load runs inside: a dropped table's rows are read into the
    row cache (``at_step_boundary``) only once no load runs, so those
    reads do not slow the load that had the table dropped."""
    global _LOADS
    with _LOCK:
        _LOADS += 1
    try:
        yield
    finally:
        with _LOCK:
            _LOADS -= 1


def load_running() -> bool:
    """Whether a model load runs now (``loading``)."""
    return _LOADS > 0


def reclaimable_bytes(early: bool | None = None, *, but=()) -> int:
    """Bytes of the held tables a reclaim can drop: those of models a
    worker steps that no reclaim asked for yet. A ``run`` or ``chat`` has
    none, and its table is a weight. ``early``: only those ``hold``
    marked so, or only the others. ``but``: models whose tables are left
    out."""
    _reap()
    skip = {id(m) for m in but if m is not None}
    with _LOCK:
        return sum(h.nbytes for h in _HOLDERS.values()
                   if h.steps and not h.asked and h.ref() is not None
                   and _of(h, early) and h.key not in skip)


class Held:
    """The tables reclaimable at one read, followed through later drops.
    A caller that priced them as room judges its ask by these: a table
    that left between the read and the ask, through its own worker's drop
    or its model's collection, counts as freed."""

    def __init__(self, early: bool | None = None):
        _reap()
        with _LOCK:
            self._hs = tuple(h for h in _HOLDERS.values()
                             if h.steps and not h.asked
                             and h.ref() is not None and _of(h, early))
        self.nbytes = sum(h.nbytes for h in self._hs)

    def __or__(self, other: "Held") -> "Held":
        """The tables of both reads, each once."""
        out = object.__new__(Held)
        out._hs = self._hs + tuple(
            h for h in other._hs if not any(h is g for g in self._hs))
        out.nbytes = sum(h.nbytes for h in out._hs)
        return out

    def only(self, early: bool) -> "Held":
        """These tables ``hold`` marked ``early``, or the others."""
        out = object.__new__(Held)
        out._hs = tuple(h for h in self._hs if h.early == bool(early))
        out.nbytes = sum(h.nbytes for h in out._hs)
        return out

    def freed(self) -> int:
        """Bytes of these tables that left memory since the read."""
        _reap()
        return sum(h.nbytes for h in self._hs
                   if h.released or (h.done.is_set() and h.freed))

    def dropping(self) -> int:
        """Bytes of these tables a reclaim asked for whose drop has not
        run yet (``reclaim_held_tables`` with ``wait`` False). One whose
        drop let go of its bytes is out of memory: freed, and no room on
        top of the memory measured."""
        return sum(h.nbytes for h in self._hs
                   if h.asked and not h.done.is_set() and not h.released)

    def unfreed(self) -> int:
        """Bytes of these tables still in memory that are room no more:
        asked for and not dropped yet, or left without a drop (a drop that
        failed, a worker that ended)."""
        return sum(h.nbytes - (h.left if h.done.is_set() else 0)
                   for h in self._hs
                   if (h.asked or h.done.is_set()) and not h.released
                   and not (h.done.is_set() and h.freed))


def reclaim_held_tables(need: int, wait: bool = True,
                        early: bool | None = None) -> int:
    """Drop held tables until ``need`` bytes are freed or none is left:
    those ``hold`` marked ``early`` first, then the caller's own
    worker's, inline, then the oldest hold first; with ``early`` given,
    only those it names.
    Another worker drops at its next step boundary while the call waits,
    up to ``_WAIT_S``. A caller that is itself a holder's worker asks the
    others and does not wait, so two such workers never wait on each
    other; nor does a call with ``wait`` False, whose caller judges the
    memory as it is and waits only when that is short
    (``await_dropping``). A holder whose worker has never stepped is left
    alone, and so is another worker's that a reclaim asked for already:
    it is room no more, and counts nothing toward ``need``. A caller
    still short after its own asks waits on those too, so a ``Held``
    read before that ask credits their drop. Returns the bytes whose drop
    ran on this call's asks."""
    if need <= 0:
        return 0
    _reap()
    me = threading.get_ident()
    picks = []
    skipped = []
    asked = 0
    with _LOCK:
        holder_worker = (not wait
                         or any(h.thread == me for h in _HOLDERS.values()))
        for h in sorted(_HOLDERS.values(),
                        key=lambda h: (not h.early, h.thread != me, h.seq)):
            if asked >= need:
                break
            if h.ref() is None or not h.steps or not _of(h, early):
                continue
            if h.asked and h.thread != me:
                skipped.append(h)
                continue
            h.asked = True
            h.asked_at = time.monotonic()
            h.asker = me
            asked += h.nbytes
            picks.append(h)
    for h in picks:
        if h.thread != me:
            _prepare(h)
            if h.wake is not None:
                # An idle worker drops at once, not when its wait ends.
                h.wake()
    freed = 0
    for h in picks:
        if h.thread == me:
            freed += _drop(h)
        elif not holder_worker:
            if not _wait_done(h):
                _log.warning("[tables] a held table's worker did not reach "
                             "a step boundary in %.0f s", _WAIT_S)
            elif h.freed:
                freed += h.nbytes
    if freed < need and not holder_worker:
        for h in skipped:
            if not _wait_done(h):
                _log.warning("[tables] a held table's worker did not reach "
                             "a step boundary in %.0f s", _WAIT_S)
    if freed:
        _log.info("[tables] reclaimed %.1f GB of held tables for %.1f GB",
                  freed / 1e9, need / 1e9)
    return freed


def dropping(early: bool | None = None, mine: bool = False,
             since: float | None = None) -> int:
    """Bytes of held tables a reclaim asked for whose drop has not run
    yet: room no more, and still in memory until their worker's next step
    boundary. One whose worker has not reached it within ``_WAIT_S`` of
    the ask is not counted, as a reclaim that waited for it would have
    stopped waiting. One whose drop let go of its bytes is not counted
    either, while the drop ends: the memory measured shows them free.
    ``early`` as in ``reclaimable_bytes``; ``mine``: only those the
    calling thread asked for; ``since``: only those asked at or after
    that ``time.monotonic()``."""
    _reap()
    after = time.monotonic() - _WAIT_S
    me = threading.get_ident()
    with _LOCK:
        return sum(h.nbytes for h in _HOLDERS.values()
                   if h.asked and h.steps and _of(h, early)
                   and not h.released
                   and h.asked_at > after and (not mine or h.asker == me)
                   and (since is None or h.asked_at >= since))


class _Watch(list):
    """The tables of ``watch_drops``. ``leaving``: one of them was gone
    already, so a part of its bytes may be out of the memory the caller
    measured, and what ``dropped_for_others`` reads back for it may be
    more than left that measure."""

    leaving = False


def watch_drops() -> list:
    """The held tables whose bytes are or may be in memory, for
    ``dropped_for_others``: a caller that measured the memory just before
    reads back later the bytes of those that left it in between for
    another asker. A drop marks a table gone before it lets go of the
    table's bytes and released after (``_drop``), so each table watched
    and not gone was in the memory measured, and one gone and not
    released, whose bytes are leaving, is watched still: it counts as
    another's drop, never as memory the caller recovered."""
    _reap()
    with _LOCK:
        hs = list(_HOLDERS.values())
        hs += [h for h in _LETTING_GO if not any(h is g for g in hs)]
        out = _Watch(h for h in hs
                     if not h.released and h.ref() is not None)
        out.leaving = any(h.gone for h in out)
        return out


def dropped_for_others(watched, since: float | None) -> int:
    """Bytes of the ``watched`` tables (``watch_drops``) that left memory
    since the watch, other than those the calling thread asked for at or
    after ``since``: room a load, a cache or a request asked for, or the
    caller itself before ``since``."""
    _reap()
    me = threading.get_ident()
    with _LOCK:
        return sum(h.left for h in watched or ()
                   if h.gone and not (h.asker == me and since is not None
                                      and h.asked_at >= since))


def await_dropping(early: bool | None = None) -> int:
    """Wait, up to ``_WAIT_S`` each, for the drops a reclaim asked for
    and that have not run (``dropping``): the caller's own worker's run
    here, inline. A caller that is another holder's worker does not wait,
    as in ``reclaim_held_tables``. ``early`` as in
    ``reclaimable_bytes``. Returns the bytes freed."""
    _reap()
    me = threading.get_ident()
    with _LOCK:
        holder_worker = any(h.thread == me for h in _HOLDERS.values())
        pending = [h for h in _HOLDERS.values()
                   if h.asked and h.steps and _of(h, early)]
    freed = 0
    for h in pending:
        if h.thread == me:
            freed += _drop(h)
        elif not holder_worker:
            if not _wait_done(h):
                _log.warning("[tables] a held table's worker did not reach "
                             "a step boundary in %.0f s", _WAIT_S)
            elif h.freed:
                freed += h.nbytes
    return freed


def _prepare(h: _Holder) -> None:
    """Make ``h``'s drop's maps and read-aheads on a thread of their own
    (``table_pread.prepare_drop``), so its worker, which may be in a
    request, waits at the drop for no map, no thread start and no lock a
    load beside it holds."""
    prep = h.prep = [threading.Event(), None]

    def run():
        try:
            model = h.ref()
            made = None
            if model is not None:
                from .table_pread import prepare_drop

                made = prepare_drop(model)
                del model
            with _LOCK:
                late = h.done.is_set()
                if not late:
                    prep[1] = made
            if late and made is not None:
                made.close()
        except Exception:
            _log.debug("[tables] the drop's maps were not made ahead; the "
                       "drop makes them", exc_info=True)
        finally:
            prep[0].set()

    try:
        threading.Thread(target=run, daemon=True,
                         name="gmlx-table-drop-prep").start()
    except Exception:
        # The drop makes its maps itself, and does not wait for these.
        _log.debug("[tables] the drop's maps could not be made ahead",
                   exc_info=True)
        prep[0].set()


def _drop(h: _Holder) -> int:
    """On ``h``'s worker: drop its tables, and return the bytes freed. A
    drop that raises is logged and frees nothing: the table stays, priced
    as a weight (``failed_bytes``), the callers that priced it as room are
    told (``on_drop_failed``), and the worker's requests go on."""
    model = h.ref()
    if model is None:
        return 0
    from .table_pread import drop_held_tables

    prepared = None
    if h.prep is not None:
        h.prep[0].wait(_WAIT_S)
        with _LOCK:
            prepared, h.prep[1] = h.prep[1], None
    arrays = _holds_arrays(model)
    # The tables' arrays, held here until the drop's steps are done:
    # their bytes leave memory where the drop lets go of them, after it
    # marked the holder ``gone``, which a watch reads (``watch_drops``).
    keep = _held_arrays(model)
    # None: the arrays cannot be told, nor whether they stay in memory.
    told, keep = keep is not None, keep or []
    h.in_drop = True
    try:
        dropped = (drop_held_tables(model) if prepared is None
                   else drop_held_tables(model, prepared=prepared))
    except Exception as exc:
        # Counted by what left memory before it raised
        # (``table_stream.DropError``).
        gone = min(h.nbytes, int(getattr(exc, "freed", 0)))
        if gone < h.nbytes:
            _log.warning("[tables] dropping a held table failed; %.1f GB "
                         "of it stay in memory", (h.nbytes - gone) / 1e9,
                         exc_info=True)
            # A watch reads back the bytes that did leave as this drop's.
            with _LOCK:
                h.left, h.gone = gone, bool(gone)
            keep.clear()
            _failed(h, model, h.nbytes - gone)
            return 0
        _log.warning("[tables] a held table's drop raised after its "
                     "memory went; it is read from the file",
                     exc_info=True)
        dropped = h.nbytes
    finally:
        h.in_drop = False
        if prepared is not None:
            prepared.close()
    if dropped:
        _settle(h.stream)
    staying = _staying(model, keep) if told else h.nbytes
    left = (max(0, min(h.nbytes, int(dropped) - staying))
            if dropped else 0)
    with _LOCK:
        h.left = left
        h.gone = bool(dropped)
    # Outside the lock, which every step boundary takes: the release of a
    # map waits on Metal.
    keep.clear()
    with _LOCK:
        # Out of memory from here: room no more (``dropping``). Between
        # the release and this flag a tick may still count the table as
        # dropping on top of memory that shows it free: one tick, and not
        # closable without erring toward a false shed.
        h.released = h.gone
    if dropped:
        if arrays:
            _clear_cache()
        _log.warning("[tables] the tables held in memory, %.1f GB, are "
                     "read from the file: another load or cache needs the "
                     "room", dropped / 1e9)
    _leave(h, bool(dropped))
    if dropped and h.records:
        # After the waiter goes on: the reads run while the worker idles.
        from .table_stream import replay_table_rows

        with _LOCK:
            records = list(h.records)
            h.records.clear()
        try:
            _REPLAYS[h.thread] = replay_table_rows(model, records)
        except Exception:
            _log.debug("[tables] the reads of the held rows did not start",
                       exc_info=True)
    return h.nbytes if dropped else 0


def _holds_arrays(model) -> bool:
    """Whether ``model`` holds a table as an MLX array of the file's bytes
    (``table_pread.install_deferred_tables``), which goes to MLX's cache
    when its last reader ends. A per-layer map does not."""
    try:
        from .table_stream import streamable_tables_for

        return any(getattr(mod, "_kq_table_in_ram", False)
                   for _, mod in streamable_tables_for(model,
                                                       include_in_ram=True))
    except Exception:
        return True


def _settle(stream=None) -> None:
    """On the worker, after its drop and before the waiter is told: wait
    for the steps the worker had on the GPU at its boundary (the next
    decode step a double-buffered loop submits ahead, a speculative
    round's verify). They read the old table; once they are done the drop
    lets go of it, and a waiter that measures the memory then finds it
    gone. A plain decode steps on the worker's default stream
    (``stream``, also when the drop runs in another stream's context), a
    speculative round on a stream of its own
    (``gmlx.spec.helpers.generation_stream``)."""
    try:
        import mlx.core as mx

        mx.synchronize()
        if stream is not None:
            mx.synchronize(stream)
        spec = sys.modules.get("gmlx.spec.helpers")
        gen = getattr(spec, "generation_stream", None)
        if gen is not None:
            mx.synchronize(gen)
    except Exception:
        _log.debug("[tables] waiting for a dropped table's steps failed",
                   exc_info=True)


def _clear_cache() -> None:
    """A table that is an array of the file's bytes went to MLX's cache
    when its drop let go of it: the cache gives it back here, before the
    waiter is told. The cache other models allocate from stays
    otherwise."""
    try:
        import mlx.core as mx

        mx.clear_cache()
    except Exception:
        _log.debug("[tables] clearing a dropped table from mlx's cache "
                   "failed", exc_info=True)


def _staying(model, keep) -> int:
    """Bytes of ``keep`` that ``model``'s tables still read after their
    drop: a held map the drop could not map again outside MLX's tracker
    stays MLX-tracked, its bytes in memory
    (``table_stream.drop_gathered_tables``). All of them when that cannot
    be told."""
    if not keep:
        return 0
    try:
        from .table_stream import held_table_arrays

        now = {id(a) for a in held_table_arrays(model, every=True)}
    except Exception:
        return sum(int(a.nbytes) for a in keep)
    return sum(int(a.nbytes) for a in keep if id(a) in now)


def _held_arrays(model) -> list | None:
    """``table_stream.held_table_arrays`` of ``model``, or None when they
    cannot be told."""
    try:
        from .table_stream import held_table_arrays

        return held_table_arrays(model)
    except Exception:
        return None


def _default_stream():
    """The calling thread's default stream, or None."""
    try:
        import mlx.core as mx

        return mx.default_stream(mx.default_device())
    except Exception:
        return None


def at_step_boundary(wake=None, idle: bool = False, waiting=None) -> None:
    """A generation worker calls this between steps: it drops the held
    tables of the models it loaded when a reclaim asked for them.
    ``wake`` ends the worker's wait for its next request; a reclaim calls
    it when it asks. On an ``idle`` worker, while no model load runs
    (``loading``), it reads the rows of a dropped table's token records
    into the row cache, a slice at a time, until ``waiting`` says a
    request came or a load starts."""
    # Every step the worker submitted reads a table on the GPU or not at
    # all: it may drop its tables inline until its next read of one.
    _PASSES.between = True
    if not _HOLDERS and not _REPLAYS:
        return
    _reap()
    me = threading.get_ident()
    with _LOCK:
        mine = [h for h in _HOLDERS.values() if h.thread == me]
    stream = _default_stream() if mine else None
    for h in mine:
        h.stream = stream
        if not h.steps:
            # From here a reclaim can drop them.
            _log.info("[tables] the tables held in memory, %.1f GB, are "
                      "read from the file once another load or cache "
                      "needs the room", h.nbytes / 1e9)
        h.steps = True
        if wake is not None:
            h.wake = wake
        if h.asked:
            _drop(h)
    replay = _REPLAYS.get(me) if idle and not _LOADS else None
    if replay is None:
        return
    try:
        for _ in replay:
            if _LOADS or (waiting is not None and waiting()):
                return
    except Exception:
        _log.debug("[tables] reading the held rows into the row cache "
                   "failed", exc_info=True)
    _REPLAYS.pop(me, None)
