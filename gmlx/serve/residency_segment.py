"""The residency pool's segments: layers of a split model that another Mac
placed here.

A segment is a pool entry of its own kind (``SEGMENT_KIND``) on the chat
build path. The pool prices it at the tensors of its layers plus the KV
room its load names, gates it as it gates a model of this Mac, and evicts
it: an idle segment goes before any idle model of this Mac. Unlike this
Mac's own models it never overcommits the budget; a segment that the
idle entries cannot make room for is refused, and nothing is evicted for
it. Its host (``gmlx.cluster.host.SegmentHost``) loads it, runs its ops
and tears it down, each on the segment's own thread.

A segment is busy while its links hold live request caches; the host
counts them into ``busy``. While a link holds it, it has no idle TTL;
once the last link drops, the reaper may unload it after the time its
host keeps it.

A load of this Mac's own that the idle entries cannot make room for
drains busy segments, least recently used first, when they can make it;
one short of the measured room takes the idle segments first, and the
busy ones only for what is left. Each is marked ``draining``, its links'
replies carry the DRAINING flag, and it is torn down the moment its last
live cache goes, an idle one at once. The load waits
for that with no lock held, up to ``drain_wait_s``, and then takes the
normal path; a segment past the limit keeps draining, so a retry finds
the room. An acquire for a draining entry's key is refused with the
retryable ``DrainDeferred``, but for the warm, which waits for its
teardown and builds fresh; a draining segment's own load is refused.

The memory governor takes idle segments too, for its peer bytes
(``gmlx.cluster.memory``): each leaves the pool at once and tears down on
a thread of its own, and its bytes are pending until that teardown ends.
That teardown takes no build lock, which a cold build holds for as long
as it loads: the join the governor frees the bytes for would wait that
long. A gate that measures waits for those teardowns before it measures
instead (``_shed_settled``), so their free never defers a load.

A segment's entry counts the prefix-cache snapshots its peer stores here
besides its weights and KV room: each snapshot, and each prefix entry
cloned from one, from its clone until it is freed or runs as a request's
cache, at the bytes the clone holds. A new one fits the budget beside
everything the pool holds, the room drains hold and the request bodies
being read, or the oldest peer snapshots of any segment make its room;
else it is refused, and nothing is evicted for it. The governor takes
them oldest first too. A snapshot taken leaves the count at once, and its
bytes are pending until its segment's thread drops it, which lets go of
its caches with no lock held.

Each take is booked (``_Take``) to the consumer it was taken for: the
load or LoRA turn of the scope it runs in (``_deadline_scope``), a join
of the governor's, or no one. A measure of a load or turn reads its own
takes' pending snapshot bytes as free and waits for none of them
(``_coming_free``): a peer's long op on the segment's thread would hold
it. A take that is not back after ``drain_wait_s`` counts as used again.

Every room check of this Mac's takes peer snapshots first: a load's
eviction, its drain walk, a segment's room check, a LoRA turn and the
figures plans and uploads read count the landed ones as room, before idle
segments, before this Mac's own idle models and before any busy segment
is marked draining. A check takes them only when it goes on with what it
takes: one that refuses or defers anyway takes none. A load, and a LoRA
turn, share one deadline among all its cluster waits, its settles and
its drains (``_deadline_scope``).
"""

from __future__ import annotations

import contextlib
import os
import threading
import time
import weakref
from collections import OrderedDict
from contextvars import ContextVar

from gmlx.cluster import memory as cluster_memory
from gmlx.cluster.memory import ANY

from .residency_types import (SEGMENT_KIND, SegmentNoRoom, _WORKER_ORDER,
                              _Drained, _DrainWait, _Entry, _log,
                              _victim_order, rehoming_load)

# Cap on total peer snapshot records held in the pool book (strictly below
# host.MAX_HANDLES_PER_SEGMENT and MAX_HANDLES_PER_LINK so snapshot LRU
# rotation leaves room for live request caches).
MAX_PEER_SNAPSHOTS = 2048

# The monotonic deadline of the load or LoRA turn on this thread, which
# every settle and drain wait in it shares; None outside one.
_DEADLINE: ContextVar[float | None] = ContextVar("gmlx_pool_deadline",
                                                 default=None)

# Box [(done_s, active_since)] tracking actual drain/settle wait time inside a
# _deadline_scope so a coalesced waiter inherits only drain time that elapsed
# while it waited (never pre-arrival drain, weight-load, or split-make time).
_DRAIN_SPENT: ContextVar[list[tuple[float, float | None]] | None] = ContextVar(
    "gmlx_pool_drain_spent", default=None)


@contextlib.contextmanager
def _track_drain_wait():
    box = _DRAIN_SPENT.get()
    if box is None:
        yield
        return
    done, since = box[0]
    if since is not None:
        yield
        return
    t0 = time.monotonic()
    box[0] = (done, t0)
    try:
        yield
    finally:
        elapsed = max(0.0, time.monotonic() - t0)
        box[0] = (done + elapsed, None)


# The consumer the peer bytes taken in that scope are booked to; None
# outside one.
_OWNER: ContextVar[object | None] = ContextVar("gmlx_pool_owner",
                                               default=None)

_FOLLOWER_DRAINS = "a follower drains its segment for a load of its own"


def _sheddable(e: _Entry) -> bool:
    """Whether the governor may take ``e`` for its peer bytes: an idle
    segment that is not draining."""
    return (e.kind == SEGMENT_KIND and e.busy == 0 and not e.draining
            and not e.pinned)


def _dead_segment(e: _Entry) -> bool:
    """Whether ``e`` is a segment whose thread has ended: no op runs on it
    again, so no acquire returns it."""
    return e.kind == SEGMENT_KIND and e.segment is not None and e.segment.stopped


def _names(entries) -> str:
    """The segments ``entries`` by file and layer range, for a log line."""
    return ", ".join(f"{os.path.basename(str(e.model_path))} layers "
                     f"{e.cache_key[3]}-{e.cache_key[4]}" for e in entries)


class _Snap:
    """One peer snapshot on a segment: its handle and bytes, and whether
    its clone has landed. One whose clone runs is never taken."""

    __slots__ = ("entry", "handle", "nbytes", "ready")

    def __init__(self, entry: _Entry, handle: int, nbytes: int):
        self.entry = entry
        self.handle = handle
        self.nbytes = nbytes
        self.ready = False


class _Take:
    """Peer bytes a take let go of that are not back yet: snapshots posted
    to their segment's thread to drop, ``key`` their host and handle, or
    a segment the governor took whose teardown runs (``seg``), ``key`` its
    entry. Only ``owner``, the consumer it was taken for, counts it as
    coming free; None is no one. ``freeing``: its drop is letting go of
    the arrays, and no measure reads it as coming free from then on. A
    segment's take holds ``weights``, the zero-copy weight bytes it alone
    holds, and ``tracked``, its weights held as copies (``_seg_frees``);
    its caches are read off its host (``_seg_take_bytes``)."""

    __slots__ = ("key", "nbytes", "owner", "at", "seg", "freeing", "stale",
                 "weights", "tracked")

    def __init__(self, key, nbytes: int, owner, at: float, *,
                 seg: bool = False, weights: int = 0, tracked: int = 0):
        self.key = key
        self.nbytes = int(nbytes)
        self.owner = owner
        self.at = at
        self.seg = seg
        self.freeing = False
        self.stale = False
        self.weights = int(weights)
        self.tracked = int(tracked)


def _seg_frees(e: _Entry) -> tuple[int, int]:
    """``(weights, tracked)`` of segment ``e``: the zero-copy weight bytes
    it alone holds, which its teardown takes out of the weight estimate,
    and its weights held as copies in MLX's active bytes, its layers'
    bytes past every zero-copy byte attributed to it. Its caches aside."""
    from gmlx.gen.prefill_decay import untracked_weight_bytes_of

    sole, held = untracked_weight_bytes_of(e.cache_key)
    host = e.segment
    spec = getattr(host, "spec", None)
    layers = int(getattr(spec, "weight_bytes", 0) or 0)
    return int(sole), max(0, layers - int(held))


def _snaps_taken_on(host, takes) -> int:
    """The bytes of the snapshot takes of ``takes`` on ``host`` not yet
    dropped: its caches still hold them, and their takes count them."""
    return sum(t.nbytes for t in takes if not t.seg and t.key[0] is host)


def _seg_take_bytes(t: _Take, takes) -> int:
    """What segment take ``t`` has still to free: its zero-copy weights
    until it lands, and its copies and caches until its host has let go of
    them and cleared MLX's cache (``dropped``), the snapshots taken on it
    aside, which their own takes count."""
    host = getattr(t.key, "segment", None)
    if host is None:
        return t.weights
    # Read before ``dropped``, which the teardown sets before it zeroes it.
    held = int(host.cache_bytes)
    if host.dropped:
        return t.weights
    caches = max(0, held - _snaps_taken_on(host, takes))
    return t.weights + t.tracked + caches


class SnapshotRoom:
    """A segment host's door to the pool's count of its snapshots, called
    on the segment's thread."""

    def __init__(self, pool, entry: _Entry):
        self.pool = pool
        self.entry = entry

    def take(self, short: int, keep: int | None = None, *, owner=None) -> list:
        """Take the oldest landed snapshots covering ``short`` bytes (aside
        from ``keep`` on this segment), returning ``[(host, handle, nbytes)]``
        for the caller to drop."""
        return self.pool.take_snapshots(self.entry, short, keep, owner=owner)

    def coming(self, owner) -> int:
        """Bytes of the snapshots ``owner`` took whose drop has not started
        freeing them yet."""
        return self.pool._coming_bytes(owner)

    def book(self, handle: int, nbytes: int, source: int, *, min_self: int = 0) -> list:
        """Room for a snapshot of ``nbytes`` under ``handle``, before its
        clone from ``source``, which is used and never taken. Returns the
        older snapshots taken for it, ``[(host, handle, nbytes)]``; raises
        SegmentNoRoom, with nothing taken, when they cannot make it."""
        if min_self:
            return self.pool.book_snapshot(self.entry, handle, nbytes, source,
                                           min_self=min_self)
        return self.pool.book_snapshot(self.entry, handle, nbytes, source)

    def changed(self, sizes: dict, used=()) -> None:
        """After an op: each handle of ``sizes`` holds that many bytes
        now, or None once it is freed or runs as a request's cache; each
        of ``used`` was cloned from."""
        self.pool.snapshots_changed(self.entry, sizes, used)

    def freeing(self, handles) -> None:
        """The snapshots ``handles`` the pool took are about to be let go
        of: no measure reads them as coming free from now on."""
        self.pool.snapshots_freeing(self.entry.segment, handles)

    def dropped(self, handles, *, freed=None) -> None:
        """The snapshots ``handles`` the pool took are let go of: their
        bytes are back."""
        self.pool.snapshots_dropped(self.entry.segment, handles, freed=freed)


def _peer_room(e: _Entry) -> bool:
    """Whether a segment's load may count ``e`` as room: any idle entry
    that is not pinned, this Mac's own models too. Idle segments go
    first (``_victim_order``), so a rule of idle segments only changes
    here."""
    return not e.pinned and e.busy == 0


class _Segments:
    """The pool's side of the segments other Macs place here."""

    # Seconds a load waits for the segments it drains; None reads the
    # cluster config's default.
    drain_wait_s: float | None = None
    # Bytes kept back from peer segment offers and segment admission
    # (``cluster.reserve_gb``).
    cluster_reserve_bytes: int = 0
    # The bytes of every segment whose teardown runs, inside _tearing.
    _seg_tearing: int = 0
    # The bytes of this Mac's loads that drained segments, from the mark
    # until each reaches the eviction or gives up: a segment's load counts
    # them as held, so the room a drain frees stays its load's.
    _drain_held: int = 0
    # By cache key, the bytes the load of that key holds in _drain_held:
    # one hold per key, however many requests wait for it. Made on first
    # use. Under _lock.
    _drain_keys: dict | None = None
    # The cache key of the cold build in flight, while _building counts
    # it.
    _building_key: tuple | None = None
    # The peer snapshots on the segments, least recently used first, by
    # (host, handle); made on first use. Under _lock.
    _snaps: OrderedDict | None = None
    # The peer bytes taken and not back yet (_Take), oldest first. Replaced
    # whole under _lock and never changed in place, so a reader with no
    # lock, the governor's, reads one whole tuple.
    _takes: tuple = ()
    # The bytes the request bodies being read hold in RAM, as body intake
    # last counted them; a plain store it makes, read under _lock.
    _body_bytes: int = 0

    def _drain_wait_limit(self) -> float:
        if self.drain_wait_s is not None:
            return float(self.drain_wait_s)
        from gmlx.config import ClusterCfg

        return float(ClusterCfg.drain_wait_s)

    @contextlib.contextmanager
    def _deadline_scope(self, until: float | None = None, *,
                        spent: list[tuple[float, float | None]] | None = None):
        """One deadline for every cluster wait of the load or LoRA turn
        in the block, its settles and drains: ``until``, capped at
        ``drain_wait_s`` from now. The peer bytes taken in the block are
        booked to it, one consumer. A scope inside another keeps the outer
        one's deadline and consumer."""
        if _DEADLINE.get() is not None:
            yield
            return
        cap = time.monotonic() + self._drain_wait_limit()
        token = _DEADLINE.set(cap if until is None else min(until, cap))
        owner = _OWNER.set(object())
        spent_tok = _DRAIN_SPENT.set(spent)
        try:
            yield
        finally:
            _DRAIN_SPENT.reset(spent_tok)
            _OWNER.reset(owner)
            _DEADLINE.reset(token)

    @staticmethod
    def _scope_end() -> float | None:
        """The deadline of the scope this thread runs in, or None."""
        return _DEADLINE.get()

    @staticmethod
    def _extend_deadline(by_s: float) -> None:
        """Move the deadline of the scope this thread runs in ``by_s``
        later: the time a split's make took, which no wait of the load
        spends. The scope's end puts back the deadline before it."""
        end = _DEADLINE.get()
        if end is not None and by_s > 0:
            _DEADLINE.set(end + by_s)

    def _wait_deadline(self) -> float:
        """The deadline of the wait about to start: the scope's, else
        ``drain_wait_s`` from now."""
        d = _DEADLINE.get()
        return time.monotonic() + self._drain_wait_limit() if d is None else d

    def _not_draining(self, entry: _Entry) -> None:
        """Under _lock, at an acquire's lookup that found ``entry``: a
        draining segment is refused, and a draining entry of this Mac's
        raises ``_Drained``, which the acquire waits out with no lock
        held. A split entry whose hop broke, or whose follower closed a
        link since the last request or drains its segment, drains from
        here: it takes no new request, and goes once its last one ends, at
        once when it has none."""
        split = entry.split
        if split is not None and not entry.draining:
            check = getattr(split, "check_links", None)
            why = (check() if callable(check) else split.broken) or (
                _FOLLOWER_DRAINS if split.draining else None)
            if why:
                self._mark_split_draining(entry, why)
        if not entry.draining:
            return
        if entry.kind == SEGMENT_KIND:
            raise SegmentNoRoom(
                f"the layers of {os.path.basename(str(entry.model_path))} on "
                "this Mac are draining for a load of its own")
        raise _Drained(entry.gone, split.broken if split is not None else None)

    def _mark_split_draining(self, entry: _Entry, why: str) -> None:
        """Under _lock: split ``entry`` takes no new request from now on,
        and goes once its last one ends, at once when it has none."""
        entry.draining = True
        _log.warning("cluster: %s is torn down and planned again at the next "
                     "request: %s", os.path.basename(str(entry.model_path)), why)
        self._retire_if_drained(entry)
        self._publish()

    def _watch_split(self, entry: _Entry) -> None:
        """Have split ``entry`` drain as soon as a reply of one of its hops
        says that follower drains the segment, not at the next lookup."""
        ref = weakref.ref(entry)

        def drains() -> None:
            e = ref()
            if e is None:
                return
            with self._lock:
                if not e.draining and self._in_pool(e):
                    self._mark_split_draining(e, _FOLLOWER_DRAINS)
        entry.split.watch_draining(drains)

    def _drain_for(self, incoming: int) -> list:
        """Under _lock: the busy segments a load of ``incoming`` bytes must
        drain, each marked ``draining``. The walk is the evictors': the
        idle entries ``_evict_for_room`` takes, in its order, under the
        same ``_over_capacity``, and a load the pool empties for fits, as
        it loads alone there; then the busy segments, least recently used
        first, which among busy ones is the one busy the longest, until
        the load fits. Empty, with none marked, when the landed peer
        snapshots or the idle entries make the room, or the busy segments
        cannot. The snapshots count first, as the eviction takes them
        first. Another load's build in flight is not counted: it lands
        busy or idle, which the walk cannot tell. Once it is in, only the
        measure under the build lock (``_drain_measured``) drains for it,
        counting it busy or idle as it is; the eviction takes it only when
        it is idle. The load of the same entry takes it then."""
        held = self._resident_bytes() - self._building - self._ready_snaps()
        count = len(self._entries)

        def fits() -> bool:
            return count == 0 or not self._over_capacity(incoming, held, count)

        for e in sorted((e for e in self._entries.values()
                         if not e.pinned and e.busy == 0),
                        key=_victim_order):
            if fits():
                return []
            held -= self._entry_bytes(e) - self._ready_of(e)
            count -= 1
        if fits():
            return []
        drain = []
        for e in sorted((e for e in self._entries.values()
                         if e.kind == SEGMENT_KIND and e.busy > 0),
                        key=_victim_order):
            drain.append(e)
            held -= self._entry_bytes(e) - self._ready_of(e)
            count -= 1
            if fits():
                break
        else:
            return []
        for e in drain:
            e.draining = True
        return drain

    def _drain_busy(self, rest: float, why: str, ids=frozenset(), *,
                    idle: bool = True, busy: bool = True) -> list:
        """The segments other Macs placed here, past those whose ids are
        in ``ids``, that cover ``rest`` bytes, each marked ``draining``
        and logged with ``why``. Empty, with none marked, when they cannot
        cover it. Takes _lock. The segments draining already count first,
        as their bytes come free whatever this marks. With ``idle`` the
        idle segments go next, each torn down at once on a thread of its
        own, and with ``busy`` the busy ones follow (a caller that counts
        idle entries itself passes ``idle=False``, and one that only takes
        idle segments while a chat model is busy passes ``busy=False``).
        Each kind goes least recently used first, and each segment counts
        its bytes past its landed snapshots, which its caller takes first."""
        with self._lock:
            drain, got = [], 0
            for e in sorted((e for e in self._entries.values()
                             if e.kind == SEGMENT_KIND
                             and ((e.busy > 0 and busy) or (e.busy == 0 and idle))
                             and not e.pinned and id(e) not in ids),
                            key=lambda e: (not e.draining, e.busy > 0,
                                           _victim_order(e))):
                if got >= rest:
                    break
                drain.append(e)
                got += self._entry_bytes(e) - self._ready_of(e)
            if got < rest:
                return []
            new = [e for e in drain if not e.draining]
            for e in new:
                e.draining = True
                self._retire_if_drained(e)
            if new:
                self._publish()
                quiet = sum(1 for e in new if e.busy == 0)
                _log.info("draining %d segment(s) of other Macs, %d of them "
                          "idle, %s: %s", len(new), quiet, why, _names(new))
            return drain

    def _drain_wait(self, incoming: int, model_path, drained: list,
                    key=None) -> None:
        """Drain the busy segments a load of ``incoming`` bytes needs the
        room of, and wait for their teardowns with no lock held, up to
        ``drain_wait_s``, the load's deadline. Past it the load takes the
        normal path and they keep draining. Every attempt of the load
        walks again, under the same deadline: the room a wait found can be
        taken by another load meanwhile. ``drained`` boxes the bytes it
        holds in ``_drain_held``, one hold for all the attempts, which
        the caller lets go with ``_drain_done``; a wait that raises lets
        go of one it set itself. The hold is the load's of ``key``, its
        cache key: another request for that key holds nothing more
        (``_hold_drain``), and once the key is resident or its build is in
        flight none drains for it, as the build lock's wait finds it. A
        re-home's load drains nothing (``_rehome_room``), and a build in
        flight counts no bytes against it (``_drain_for``)."""
        if rehoming_load():
            return
        with self._lock:
            if key is not None and (key in self._entries
                                    or self._builds(key)):
                return
            drain = self._drain_for(incoming)
            if not drain:
                return
            mine = self._hold_drain(key, incoming, drained)
        handed = False
        try:
            names = _names(drain)
            _log.info("draining %d busy segment(s) of other Macs to fit "
                      "%.1f GB of %s: %s", len(drain), incoming / 1e9,
                      os.path.basename(str(model_path)), names)
            self._hit("draining")
            self._wait_gone(drain, os.path.basename(str(model_path)), names)
            handed = True
        finally:
            if mine and not handed:
                with self._lock:
                    self._drain_done(incoming, key)
                    drained[0] = 0

    def _wait_gone(self, drain: list, name: str, names: str) -> None:
        """Wait with no lock held for the teardowns of ``drain``, up to the
        deadline; past it ``name`` loads on the normal path."""
        deadline = self._wait_deadline()
        with _track_drain_wait():
            for e in drain:
                if not e.gone.wait(max(0.0, deadline - time.monotonic())):
                    _log.warning(
                        "segments still draining at the load's deadline of "
                        "%.0f s; %s loads on the normal path and they keep "
                        "draining: %s", self._drain_wait_limit(), name, names)
                    return

    def _drain_measured(self, short: int, why: str, *,
                        retried: bool = True) -> None:
        """A measure of a load of this Mac's own is ``short`` bytes short.
        The landed peer snapshots, then the idle segments and then the
        busy ones whose bytes cover the rest (``_drain_busy``), are what
        it takes, all or none: the snapshots taken, the segments marked
        draining, the idle ones torn down, and, before the load's
        deadline, _DrainWait raised for it to wait for them with no lock
        held and measure again. Returns, with nothing taken, when they
        cannot cover it. Past the deadline a load that defers for a retry
        (``retried``) takes them and returns, so the segments marked keep
        draining for its retry; one that goes on in another mode, the
        keep and table steps, takes nothing and marks nothing new, and
        those marked before keep draining. A re-home's load, whole or its
        split formed again, takes nothing (``rehoming_load``): its gate
        defers, and its keep and table steps take their other mode."""
        if short <= 0 or rehoming_load():
            return
        late = time.monotonic() >= self._wait_deadline()
        if late and not retried:
            return
        with self._lock:
            ready = self._ready_snaps()
            drain = (self._drain_busy(short - ready, why)
                     if ready < short else [])
            if ready < short and not drain:
                return
            taken = self._free_snaps(min(short, ready), why)
        if (taken or drain) and not late:
            raise _DrainWait(drain, taken)

    def _drain_done(self, held: int, key=None) -> None:
        """Under _lock: a load that drained reached the eviction or gave
        up; the room it held is anyone's again, and with ``key`` its hold
        of that cache key ends."""
        self._drain_held -= held
        if held and key is not None and self._drain_keys:
            self._drain_keys.pop(key, None)

    def _builds(self, key) -> bool:
        """Under _lock: whether the cold build in flight is of ``key``."""
        return bool(self._building) and self._building_key == key

    def _drains_hold(self) -> int:
        """Under _lock: the room the drains hold for loads and LoRA turns
        of this Mac's, past the holds of keys whose build is in flight,
        which ``_building`` counts already, or that are resident, which
        their entry's footprint counts."""
        held = self._drain_held
        for key, nbytes in (self._drain_keys or {}).items():
            if key in self._entries or self._builds(key):
                held -= nbytes
        return held

    def _hold_drain(self, key, nbytes: int, drained: list) -> bool:
        """Under _lock: hold ``nbytes`` in ``_drain_held`` for the load of
        cache key ``key``, boxed in ``drained``, unless the box holds
        already, another request's load of ``key`` holds the room, or its
        build is in flight and counts it: two requests for one cold model
        hold its room once. Returns whether this set the hold."""
        if drained[0]:
            return False
        if key is not None:
            book = self._drain_keys
            if (book and key in book) or self._builds(key):
                return False
            if book is None:
                book = self._drain_keys = {}
            book[key] = int(nbytes)
        self._drain_held += nbytes
        drained[0] = nbytes
        self._publish()
        return True

    def _retire_if_drained(self, entry: _Entry) -> None:
        """Under _lock, once a segment's or a split entry's use falls to 0:
        a draining one is torn down now, on a thread of its own, as the
        build lock it waits for may be held."""
        # A preload's hold kept past its request (``retained``) is no use:
        # it holds a pinned primary's split as it holds no other drain.
        if ((entry.kind == SEGMENT_KIND or entry.split is not None)
                and entry.draining and self._live_count(entry, ignore_retained=True) == 0
                and self._in_pool(entry)):
            threading.Thread(target=self._retire_drained, args=(entry,),
                             daemon=True, name="gmlx-segment-drained").start()

    def _retire_drained(self, entry: _Entry) -> None:
        """``retire_draining`` on a thread of its own. A teardown that
        fails logged its traceback; this adds one line."""
        try:
            self.retire_draining(entry)
        except Exception as e:  # noqa: BLE001 - the thread's end
            _log.warning("the drained %s of %s did not tear down: %s",
                         "segment" if entry.kind == SEGMENT_KIND else "split",
                         os.path.basename(str(entry.model_path)), e)

    def mark_draining(self, entry: _Entry) -> None:
        """Mark ``entry`` draining: no acquire returns it from now on, and
        one for its key waits for its teardown. A segment or a split entry
        goes once its last use ends, at once when it has none, as the
        drains of the pool and of a split's hops take them."""
        with self._lock:
            entry.draining = True
            self._retire_if_drained(entry)
            self._publish()

    def retire_draining(self, entry: _Entry) -> bool:
        """Tear draining ``entry`` down once it has no live use, under the
        build lock as every teardown is. False when it is not draining,
        not in the pool or still in use. Its waiters wake however the
        teardown ends, a LoRA turn that waits for the room among them: the
        teardown of a draining entry counts as a release
        (``_teardown_all``)."""
        released: list = []
        torn: list = []
        with self._teardown_window(released, lambda e: e is entry):
            try:
                with self._lock:
                    if (not entry.draining or not self._in_pool(entry)
                            or self._live_count(entry, ignore_retained=True)):
                        return False
                    self._detach(entry, torn)
                    self._publish()
            finally:
                if torn:
                    self._drop_retained_holds(torn)
                self._teardown_all(torn, released)
        return True

    def idle_segment_bytes(self) -> int:
        """The bytes the idle segments the governor may take would free, as
        of ``figures`` (group-aware zero-copy weights, tracked copies and the
        caches each holds), their snapshots aside, which it counts first, and
        so are the ones taken and not dropped: read with no lock, as the
        governor runs on an engine thread. ``shed_segments`` checks each one
        again under the lock."""
        from gmlx.gen.prefill_decay import untracked_weight_bytes_of_owners

        fig = self.figures
        takes = fig.takes
        snaps_by_entry = fig.entry_snapshots
        if len(snaps_by_entry) == len(fig.entries):
            sheddable = [(e, s) for e, s in zip(fig.entries, snaps_by_entry)
                         if _sheddable(e)]
        else:
            sheddable = [(e, e.snapshot_bytes) for e in fig.entries if _sheddable(e)]
        if not sheddable:
            return 0
        # Compute zero-copy weight bytes across all sheddable idle segments
        # together so entries sharing a segment_source_key count once.
        total = int(untracked_weight_bytes_of_owners([e.cache_key for e, _ in sheddable])[0])
        for e, snap_bytes in sheddable:
            _sole, tracked = _seg_frees(e)
            host = e.segment
            caches = int(getattr(host, "cache_bytes", 0) or 0)
            total += tracked + max(
                0, caches - snap_bytes - _snaps_taken_on(host, takes))
        return total

    def idle_segment_owner_keys(self) -> list:
        """Cache keys of sheddable idle peer segments (owners in
        ``prefill_decay._UNTRACKED_OWNERS``)."""
        return [e.cache_key for e in self.figures.entries if _sheddable(e)]

    def idle_segment_model_ids(self) -> list[int]:
        """Model ``id()`` keys in ``prefill_decay._RESIDENT`` belonging to
        sheddable idle peer segments."""
        keys: list[int] = []
        for e in self.figures.entries:
            if not _sheddable(e):
                continue
            model = getattr(e.segment, "model", None)
            if model is not None:
                keys.append(id(model))
        return keys

    def idle_segment_untracked_bytes(self) -> int:
        """Zero-copy weight bytes held exclusively by sheddable idle peer
        segments, credited back to preflight drained-room estimates."""
        from gmlx.gen.prefill_decay import untracked_weight_bytes_of_owners

        owners = self.idle_segment_owner_keys()
        if not owners:
            return 0
        return int(untracked_weight_bytes_of_owners(owners)[0])

    def idle_segment_resident_bytes(self) -> int:
        """Resident weight bytes in ``prefill_decay._RESIDENT`` held
        exclusively by sheddable idle peer segments, credited back to
        ``prefill_room_bytes()``."""
        from gmlx.gen.prefill_decay import resident_model_bytes_of_keys

        keys = self.idle_segment_model_ids()
        if not keys:
            return 0
        return int(resident_model_bytes_of_keys(keys))

    # Peer snapshots.

    def _snap_book(self) -> OrderedDict:
        if self._snaps is None:
            self._snaps = OrderedDict()
        return self._snaps

    def _ready_snaps(self) -> int:
        """Under _lock: the bytes of the landed peer snapshots of segments
        in the pool, which every room check takes first."""
        if not self._snaps:
            return 0
        return sum(s.nbytes for s in self._snaps.values()
                   if s.ready and self._in_pool(s.entry))

    def _ready_of(self, entry: _Entry) -> int:
        """Under _lock: the bytes of the landed peer snapshots of
        segment ``entry``."""
        if not self._snaps or entry.kind != SEGMENT_KIND:
            return 0
        return sum(s.nbytes for s in self._snaps.values()
                   if s.ready and s.entry is entry)

    def _free_snaps(self, short: int, why: str, *, mine: bool = True) -> int:
        """Under _lock: take the oldest landed peer snapshots until their
        bytes cover ``short``, or all of them, and post their drops to
        their segments' threads. Their bytes leave the count at once and
        are pending until dropped, booked to the load or turn of the scope
        this runs in, or with ``mine`` False to no one. Returns the bytes
        taken."""
        if short <= 0:
            return 0
        taken = self._taken(self._take_snaps(int(short)),
                            _OWNER.get() if mine else None)
        if not taken:
            return 0
        self._publish()
        _drop_taken(taken)
        got = sum(n for _h, _x, n in taken)
        _log.info("freeing %d peer snapshot(s), %.2f GB, %s", len(taken),
                  got / 1e9, why)
        return got

    def _take_snaps(self, want: int, keep=None, *, prefer_segment=None) -> list:
        """Under _lock: the oldest landed snapshots of segments in the
        pool, ``keep`` aside (one key or a collection of keys), whose bytes
        cover ``want``, or all of them when they cannot. When
        ``prefer_segment`` is given, ready snapshots on that segment are
        taken first so same-segment drops run synchronously. Drops the
        records of segments that left the pool on the way."""
        if isinstance(keep, (set, frozenset)):
            keep_set = keep
        elif keep is None:
            keep_set = frozenset()
        else:
            keep_set = frozenset({keep})
        book = self._snap_book()
        out: list = []
        other: list = []
        got = 0
        for key, snap in list(book.items()):
            if not self._in_pool(snap.entry):
                del book[key]
                continue
            if not snap.ready or key in keep_set:
                continue
            if prefer_segment is not None and snap.entry.segment is not prefer_segment:
                other.append(snap)
                continue
            if got < want:
                out.append(snap)
                got += snap.nbytes
        if got < want and other:
            for snap in other:
                if got >= want:
                    break
                out.append(snap)
                got += snap.nbytes
        return out

    def _taken(self, snaps: list, owner=None) -> list:
        """Under _lock: ``snaps`` leave the count and are pending until
        their segments drop them, each a take booked to ``owner``.
        Returns ``[(host, handle, nbytes)]``."""
        book = self._snap_book()
        now = time.monotonic()
        new = []
        for s in snaps:
            del book[(s.entry.segment, s.handle)]
            s.entry.snapshot_bytes -= s.nbytes
            new.append(_Take((s.entry.segment, s.handle), s.nbytes, owner,
                             now))
        if new:
            self._takes = (*self._takes, *new)
        return [(s.entry.segment, s.handle, s.nbytes) for s in snaps]

    def _fresh(self, t: _Take, now: float, limit: float) -> bool:
        """Whether take ``t`` still counts as pending: one older than
        ``drain_wait_s`` counts as used again, as a drop stuck behind a
        peer's op or a teardown that hangs may never land. One line when
        it first does."""
        if now - t.at < limit:
            return True
        if not t.stale:
            t.stale = True
            what = ("segment of " + os.path.basename(str(t.key.model_path))
                    if t.seg else "peer snapshot")
            _log.warning("the %s taken %.0f s ago is not back yet; its %.2f "
                         "GB count as used", what, now - t.at, t.nbytes / 1e9)
        return False

    def _pending_of(self, owner, *, seg: bool, coming: bool = False) -> int:
        """The bytes of the fresh takes of one kind, snapshots or segments
        (``seg``), booked to ``owner``, or to anyone for ``ANY``. With
        ``coming``, a measure's: those whose drop is freeing them now
        aside. Reads the takes with no lock."""
        takes = self._takes
        if not takes:
            return 0
        now, limit = time.monotonic(), self._drain_wait_limit()
        return sum(_seg_take_bytes(t, takes) if seg else t.nbytes
                   for t in takes
                   if t.seg is seg and (owner is ANY or t.owner is owner)
                   and not (coming and t.freeing)
                   and self._fresh(t, now, limit))

    def shed_figures(self, owners) -> list[tuple[int, int]]:
        """For each of ``owners``, ``(pending, landed)``: the bytes of its
        fresh takes of both kinds, and the zero-copy weights of the
        segments taken for it whose teardown landed, ``owner.weights`` less
        those of its segment takes still here, stale ones included. Read
        under the lock as one: no take lands between two figures, nor
        between a landing and the forget of its weights."""
        with self._lock:
            takes = self._takes
            now, limit = time.monotonic(), self._drain_wait_limit()
            out = []
            for o in owners:
                mine = [t for t in takes if t.owner is o]
                pending = sum(_seg_take_bytes(t, takes) if t.seg else t.nbytes
                              for t in mine if self._fresh(t, now, limit))
                here = sum(t.weights for t in mine if t.seg)
                out.append((pending, int(getattr(o, "weights", 0)) - here))
            return out

    def _land(self, match, *, cleared: bool = False, credit=None) -> None:
        """Under _lock: the takes ``match(take)`` names are back, and
        MLX's cache may hold their buffers (``cluster_memory.note_landed``),
        a store's room among them: the new clone need not reuse them. A
        segment's teardown (``cleared``) already called ``note_cache_cleared``
        inside ``SegmentHost._drop``, so it advances the landing counter
        without clobbering concurrent snapshot landings."""
        landed = [t for t in self._takes if match(t)]
        if not landed:
            return
        self._takes = tuple(t for t in self._takes if not match(t))
        credited = 0 if cleared else sum(
            t.nbytes for t in landed if credit is None or credit(t)
        )
        cluster_memory.note_landed(
            credited,
            cached=(not cleared and credited > 0),
            reset=False,
        )
        self._publish()
        self._idle.notify_all()

    def note_body_bytes(self, nbytes: int) -> None:
        """Body intake's count of the bytes the request bodies being read
        hold, before it takes room for them and as they drop: a peer
        snapshot books beside them. A plain store, with no lock, as the
        intake runs on the event loop."""
        self._body_bytes = max(0, int(nbytes))

    def book_snapshot(self, entry: _Entry, handle: int, nbytes: int,
                      source: int | None = None, *, min_self: int = 0) -> list:
        """Count a snapshot of ``nbytes`` under ``handle`` on segment
        ``entry`` before its clone from ``source``: it fits the budget and
        live headroom beside what the pool holds, tearing and incoming
        bytes, the room drains hold and the request bodies being read, or
        the oldest peer snapshots other than ``source`` make the room, all
        or none. Those come back as ``[(host, handle, nbytes)]`` for the
        caller to drop, taken for no consumer of this Mac's. SegmentNoRoom
        when they cannot, with nothing taken, and for a segment that drains."""
        nbytes = max(0, int(nbytes))
        head = self._lora_head(0) if nbytes > 0 else None
        reclaimable = 0
        if head is not None and nbytes > 0:
            from gmlx.stream.table_hold import reclaimable_bytes

            # headroom_bytes() includes reclaimable held tables, which
            # book_snapshot never reclaims. Under cap_applies(), dropped
            # snapshots still sitting in MLX's cache are reusable space.
            reclaimable = reclaimable_bytes()
            if self._headroom_fn is None:
                from gmlx.cluster.memory import landed_in_cache

                from .capacity import cap_applies

                if cap_applies():
                    head = head + landed_in_cache()
        fallback_budget = 0
        if not self._budget and head is None and nbytes > 0:
            from gmlx.cluster.placement import local_room_bytes

            fallback_budget = local_room_bytes()
        with self._lock:
            if not self._in_pool(entry):
                raise SegmentNoRoom("the segment left this Mac's pool")
            if entry.draining:
                raise SegmentNoRoom("the segment drains for a load of this "
                                    "Mac's own")
            book = self._snap_book()
            for k, snap in list(book.items()):
                if not self._in_pool(snap.entry):
                    del book[k]
            reserve = self._segment_reserve()
            held = (self._resident_bytes() + self._drains_hold()
                    + self._body_bytes + self._tearing + self._incoming)
            eff_budget = max(0, self._budget - reserve) if self._budget else (
                max(0, fallback_budget - reserve) if fallback_budget else 0)
            budget_short = (held + nbytes - eff_budget) if (
                self._budget or fallback_budget) else 0
            head_short = 0
            head_room = 0
            if head is not None and nbytes > 0:
                unready = sum(s.nbytes for s in book.values() if not s.ready)
                lora_pending = sum(
                    e.lora.pending for e in self._entries.values()
                    if e.lora is not None
                )
                head_room = (
                    int(head) - reclaimable - self._incoming - self._body_bytes
                    - unready - self._building - self._drains_hold()
                    - self._reserved_room_bytes() - lora_pending - reserve
                )
                head_short = nbytes - head_room
            short = max(budget_short, head_short, 0)
            keep = (entry.segment, source)
            snaps = self._take_snaps(short, keep) if short > 0 else []
            if short > sum(s.nbytes for s in snaps):
                if head is not None and head_short > budget_short:
                    raise SegmentNoRoom(
                        f"no room for a prefix snapshot of {nbytes / 1e9:.2f} GB "
                        f"in {max(0, head_room) / 1e9:.2f} GB of live headroom")
                raise SegmentNoRoom(
                    f"no room for a prefix snapshot of {nbytes / 1e9:.2f} GB "
                    f"in the {eff_budget / 1e9:.1f} GB budget beside "
                    f"{held / 1e9:.1f} GB held")
            chosen = {(s.entry.segment, s.handle) for s in snaps}
            excess = len(book) - len(snaps) + 1 - MAX_PEER_SNAPSHOTS
            if excess > 0:
                for k, snap in list(book.items()):
                    if excess <= 0:
                        break
                    if snap.ready and k != keep and k not in chosen:
                        snaps.append(snap)
                        chosen.add(k)
                        excess -= 1
                if excess > 0:
                    raise SegmentNoRoom(
                        f"no room for another peer snapshot at the "
                        f"{MAX_PEER_SNAPSHOTS} snapshot cap")
            if min_self > 0:
                self_need = min_self - sum(1 for s in snaps if s.entry.segment is entry.segment)
                for k, snap in list(book.items()):
                    if self_need <= 0:
                        break
                    if (snap.ready and snap.entry.segment is entry.segment
                            and k != keep and k not in chosen):
                        snaps.append(snap)
                        chosen.add(k)
                        self_need -= 1
                if self_need > 0:
                    raise SegmentNoRoom(
                        "no evictable snapshot on this segment to free a handle")
            taken = self._taken(snaps)
            book[(entry.segment, handle)] = _Snap(entry, handle, nbytes)
            entry.snapshot_bytes += nbytes
            self._publish()
        return taken

    def take_snapshots(self, entry: _Entry, short: int,
                       keep_handles=None, *, owner=None) -> list:
        """Take the oldest landed peer snapshots covering ``short`` bytes
        (keeping ``keep_handles`` on ``entry.segment``, preferring
        ``entry.segment`` first) all or none, and return
        ``[(host, handle, nbytes)]`` for the caller to drop."""
        if short <= 0:
            return []
        if keep_handles is None:
            keep = frozenset()
        elif isinstance(keep_handles, int):
            keep = frozenset({(entry.segment, keep_handles)})
        else:
            keep = frozenset((entry.segment, h) for h in keep_handles)
        with self._lock:
            snaps = self._take_snaps(int(short), keep, prefer_segment=entry.segment)
            if not snaps or sum(s.nbytes for s in snaps) < short:
                return []
            taken = self._taken(snaps, owner)
            self._publish()
        return taken

    def snapshots_changed(self, entry: _Entry, sizes: dict, used=()) -> None:
        """Each handle of ``sizes`` on segment ``entry`` holds that many
        bytes, its clone landed; or None, once it is freed or runs as a
        request's cache. Each of ``used`` becomes the newest."""
        with self._lock:
            book = self._snap_book()
            for h, n in sizes.items():
                key = (entry.segment, h)
                snap = book.get(key)
                if snap is None:
                    continue
                if n is None:
                    del book[key]
                    entry.snapshot_bytes -= snap.nbytes
                else:
                    entry.snapshot_bytes += int(n) - snap.nbytes
                    snap.nbytes, snap.ready = int(n), True
            for h in used:
                if (entry.segment, h) in book:
                    book.move_to_end((entry.segment, h))
            self._publish()

    def snapshots_freeing(self, host, handles) -> None:
        """The drop of the taken snapshots ``handles`` on ``host`` is about
        to let go of their arrays: from now on no measure reads them as
        coming free, so none reads a byte as free twice. They stay pending
        for the governor until they land (``snapshots_dropped``)."""
        keys = {(host, h) for h in handles}
        with self._lock:
            for t in self._takes:
                if not t.seg and t.key in keys:
                    t.freeing = True

    def snapshots_dropped(self, host, handles, *, freed=None) -> None:
        """The taken snapshots ``handles`` on ``host`` are let go of, their
        arrays freed with no lock held: their bytes are back. When ``freed``
        is given, only handles actually freed credit ``note_landed`` (a handle
        promoted to live before ``_unhold`` freed nothing)."""
        keys = {(host, h) for h in handles}
        freed_keys = None if freed is None else {(host, h) for h in freed}
        with self._lock:
            self._land(
                lambda t: not t.seg and t.key in keys,
                credit=(None if freed_keys is None
                        else lambda t: t.key in freed_keys),
            )

    def _coming_bytes(self, owner) -> int:
        """The bytes of the snapshots ``owner``, a load or turn, took whose
        drop has not started freeing them: 0 for no owner."""
        if owner is None:
            return 0
        return self._pending_of(owner, seg=False, coming=True)

    def _coming_free(self, measure):
        """``measure(coming)`` with no lock held. ``coming()`` reads the
        bytes of the peer snapshots the load or turn of this scope took
        whose drop has not started to free them: the measure reads them as
        free and waits for none. It reads ``coming()`` after it reads
        memory, and a drop stops counting as coming before it frees a
        byte, so no byte reads as free twice. Under the wired cap, where
        MLX's cache reads as used, a take of this Mac's that landed since
        the last clear has MLX's cache cleared first, outside the pool's
        lock, so a dropped byte never reads as used either; the kernel's
        checks clear for themselves. A take that lands while the measure
        runs, after that clear, can leave its buffers in the cache the
        measure read: a measure that defers, or returns a figure, while
        one landed reads once more, after the clear. A measure that passes
        (None) stands."""
        from .capacity import LoadDeferred

        owner = _OWNER.get()

        def read():
            clear_landed()
            return measure(lambda: self._coming_bytes(owner))
        seen = cluster_memory.peer_landings()
        try:
            got = read()
        except LoadDeferred:
            if cluster_memory.peer_landings() == seen:
                raise
            return read()
        if got is None or cluster_memory.peer_landings() == seen:
            return got
        return read()

    def take_body_room(self, nbytes: int, why: str) -> bool:
        """Request bodies of ``nbytes`` held in RAM, which the pool does
        not count, that reach into the room of the landed peer snapshots,
        which ``figures`` reads as free: take the oldest of those for the
        part past the room without them, all or none, for no consumer of
        this Mac's. False, with nothing taken, when they cannot make it."""
        with self._lock:
            f = self.figures
            if not f.budget:
                return True
            dip = int(nbytes) - (f.budget - f.resident - f.incoming)
            if dip <= 0:
                return True
            if self._ready_snaps() < dip:
                return False
            self._free_snaps(dip, why, mine=False)
            return True

    def snapshot_bytes(self) -> int:
        """The landed peer snapshots' bytes, which the governor can take,
        as of ``figures``, read with no lock. One whose clone runs counts
        nowhere until it lands."""
        return self.figures.snapshots_ready

    def snapshot_pending(self, owner=ANY) -> int:
        """The bytes of the snapshots taken for ``owner``, or anyone for
        ``ANY``, and not dropped yet; one past ``drain_wait_s`` counts as
        used again."""
        return self._pending_of(owner, seg=False)

    def evict_snapshots(self, want: int, owner=None) -> int:
        """Take peer snapshots oldest first until their bytes cover
        ``want``, for the governor, booked to ``owner``, a join of its or
        its sheds. Each segment's thread drops its own; their bytes are
        pending until it has. Returns the bytes taken."""
        if want <= 0:
            return 0
        with self._lock:
            taken = self._taken(self._take_snaps(int(want)), owner)
            self._publish()
        _drop_taken(taken)
        got = sum(n for _h, _x, n in taken)
        if got:
            _log.info("memory governor: evicting %d peer snapshot(s), %.2f GB",
                      len(taken), got / 1e9)
        return got

    def _forget_snapshots(self, entry: _Entry) -> None:
        """A torn-down segment's snapshots leave the book; their bytes
        left with its entry. A drop taken from it that never ran is back
        too: the teardown let go of every cache."""
        with self._lock:
            book = self._snap_book()
            for key in [k for k, s in book.items() if s.entry is entry]:
                del book[key]
            host = entry.segment
            self._land(lambda t: not t.seg and t.key[0] is host, cleared=True)

    def shed_segment_bytes(self) -> int:
        """The bytes of the segments ``shed_segments`` took whose teardown
        has not ended. One past ``drain_wait_s`` counts as used again, with
        one log line (``_fresh``): a teardown that hangs holds no later
        measure's settle."""
        return self._pending_of(ANY, seg=True)

    def shed_pending_bytes(self, owner=ANY) -> int:
        """``shed_segment_bytes`` of the segments taken for ``owner``, or
        anyone for ``ANY``; one past ``drain_wait_s`` counts as used
        again."""
        return self._pending_of(owner, seg=True)

    def shed_segments(self, want: int, owner=None) -> int:
        """Take idle segments out of the pool, least recently used first,
        until what their teardowns free (``_seg_frees`` and their caches)
        covers ``want``, for the governor, booked to ``owner``, a join of
        its or one of its sheds, which keeps their zero-copy weight bytes.
        Each tears down on a thread of its own with no build lock, and its
        bytes are pending until that ends (``shed_pending_bytes``); neither
        the caller nor the teardown waits for a build. Returns the bytes
        taken."""
        if want <= 0:
            return 0
        from gmlx.gen.prefill_decay import untracked_sheddable_groups

        taken: list = []
        groups_to_run: list[tuple[list[_Entry], int]] = []
        with self._lock:
            got = 0
            new: list = []
            now = time.monotonic()
            candidates = sorted(
                (e for e in self._entries.values() if _sheddable(e)),
                key=_victim_order,
            )
            by_key = {e.cache_key: e for e in candidates}
            shared_by_owner: dict = {}
            for g_owners, g_bytes in untracked_sheddable_groups(list(by_key)):
                g_entries = [by_key[k] for k in by_key if k in g_owners]
                if len(g_entries) > 1:
                    shared_info = (g_entries, int(g_bytes))
                    for ge in g_entries:
                        shared_by_owner[ge.cache_key] = shared_info
            picked: set = set()
            for e in candidates:
                if got >= want:
                    break
                if e.cache_key in picked:
                    continue
                shared_info = shared_by_owner.get(e.cache_key)
                if shared_info is not None:
                    group, shared_w = shared_info
                    group = [ge for ge in group if ge.cache_key not in picked]
                else:
                    group, shared_w = [e], 0
                group_takes: list = []
                group_total = 0
                for idx, ge in enumerate(group):
                    weights, tracked = _seg_frees(ge)
                    # Attach shared group weights to the last entry so sequential
                    # group teardown only reports them landed after the last
                    # member calls forget_untracked_weights.
                    if idx == len(group) - 1:
                        weights += shared_w
                    t = _Take(ge, 0, owner, now, seg=True, weights=weights,
                              tracked=tracked)
                    t.nbytes = _seg_take_bytes(t, self._takes)
                    group_takes.append(t)
                    group_total += t.nbytes
                if group_total <= 0:
                    # Its weights are held by a non-sheddable owner too and it
                    # holds nothing else: its teardown would free nothing.
                    continue
                for ge, t in zip(group, group_takes):
                    picked.add(ge.cache_key)
                    self._detach(ge, taken)
                    new.append(t)
                    if isinstance(owner, cluster_memory.Shed):
                        owner.weights += t.weights
                got += group_total
                groups_to_run.append((group, group_total))
            if not taken:
                return 0
            self._takes = (*self._takes, *new)
            self._publish()
        names = _names(taken)
        _log.info("memory governor: evicting %d idle segment(s) of other "
                  "Macs, %.1f GB: %s", len(taken), got / 1e9, names)
        for group, n in groups_to_run:
            if len(group) == 1:
                threading.Thread(target=self._shed_teardown, args=(group[0], n),
                                 daemon=True, name="gmlx-segment-shed").start()
            else:
                threading.Thread(target=self._shed_teardown_group, args=(group,),
                                 daemon=True, name="gmlx-segment-shed").start()
        return got

    def _shed_teardown(self, entry: _Entry, nbytes: int) -> None:
        """Tear down one shed segment with no build lock and land its take."""
        self._shed_teardown_group([entry])

    def _shed_teardown_group(self, entries: list[_Entry]) -> None:
        """Tear down a shed segment or shared-key segment group sequentially
        with no build lock, landing each take in order so shared weights only
        report landed after the last owner calls ``forget_untracked_weights``."""
        try:
            self._teardown_all(list(entries), [])
        except Exception as e:  # noqa: BLE001 - the thread's end
            _log.warning("the segment of %s the memory governor took did not "
                         "tear down: %s",
                         os.path.basename(str(entries[0].model_path)), e)
        finally:
            dead = {id(e) for e in entries}
            with self._lock:
                self._land(lambda t: t.seg and id(t.key) in dead, cleared=True)

    def _shed_settled(self) -> None:
        """Wait, with no lock held on entry, for the teardowns of the
        segments the governor took, up to the deadline of the load or turn
        it runs in. A gate that measures calls it first: their bytes are
        coming free, and the measure reads them as free only once they
        are. Bytes past the deadline read as used, as a slow free always
        did. The peer snapshots taken are no wait: the measure reads its
        own as free (``_coming_free``)."""
        with self._lock:
            if self.shed_segment_bytes() <= 0:
                return
            self._hit("shed-wait")
            deadline = self._wait_deadline()
            with _track_drain_wait():
                while (tearing := self.shed_segment_bytes()) > 0:
                    now = time.monotonic()
                    left = deadline - now
                    if left <= 0:
                        _log.warning(
                            "the segments the memory governor took are still "
                            "tearing down at the deadline of %.0f s; measuring "
                            "with their %.1f GB in use",
                            self._drain_wait_limit(), tearing / 1e9)
                        return
                    self._idle.wait(min(left, self._shed_stale_in(now)))

    def _shed_stale_in(self, now: float) -> float:
        """Under _lock: the seconds until the oldest shed segment's take
        counts as used (``_fresh``)."""
        limit = self._drain_wait_limit()
        ats = [t.at for t in self._takes if t.seg and not t.stale]
        return max(0.0, min(ats) + limit - now) if ats else limit

    def _segment_reserve(self) -> int:
        return max(0, int(self.cluster_reserve_bytes))

    def peer_offer_bytes(self) -> int:
        """The room this Mac offers to paired Macs for segment placement:
        the pool budget capped by local room (or local room when unbudgeted)
        less ``cluster_reserve_bytes`` and non-evictable resident bytes
        (pinned, busy, building, drain holds, bodies, tearing, and incoming).
        Returns 0 when the model count cap leaves no evictable slot."""
        from gmlx.cluster.placement import local_room_bytes

        cap = local_room_bytes()
        with self._lock:
            held = (self._resident_bytes() + self._drains_hold()
                    + self._body_bytes + self._tearing + self._incoming
                    - self._ready_snaps())
            count = len(self._entries)
            for e in self._entries.values():
                if _peer_room(e):
                    held -= self._entry_bytes(e) - self._ready_of(e)
                    count -= 1
            if self._max is not None and count >= self._max:
                return 0
            budget = self._budget
            reserve = self._segment_reserve()
        ceiling = min(int(budget), cap) if budget else cap
        return max(0, int(ceiling) - reserve - max(0, int(held)))

    def _segment_extra(self, *, body_bytes: int | None = None,
                       exclude_tearing: int = 0) -> int:
        """Under _lock: non-entry bytes a segment load or KV growth must
        leave free alongside resident models, matching :meth:`_segment_room`."""
        body = self._body_bytes if body_bytes is None else body_bytes
        tearing = max(0, self._tearing - exclude_tearing)
        return (self._segment_reserve() + self._drains_hold()
                + body + tearing + self._incoming)

    def _segment_over_capacity(self, incoming: int, held: int, count: int,
                               fallback_budget: int = 0, *,
                               existing: bool = False) -> bool:
        reserve = self._segment_reserve()
        if self._budget:
            if held + incoming + reserve > self._budget:
                return True
        elif fallback_budget > 0 and held + incoming + reserve > fallback_budget:
            return True
        if not existing and self._max is not None and count >= self._max:
            return True
        return False

    def _segment_room(self, incoming: int, model_path, *,
                      existing: bool = False,
                      body_bytes: int | None = None,
                      fallback_budget: int | None = None,
                      exclude_tearing: int = 0) -> None:
        """Under _lock: raise SegmentNoRoom unless the idle entries a
        segment's load may take (``_peer_room``), in the evictors' order,
        make ``incoming`` bytes fit the budget less ``cluster_reserve_bytes``
        and the count cap beside the room the drains of this Mac's loads
        hold for them, once the landed peer snapshots, which go first, are
        taken. Evicts nothing."""
        reserve = self._segment_reserve()
        drains = self._drains_hold()
        body = self._body_bytes if body_bytes is None else body_bytes
        tearing = max(0, self._tearing - exclude_tearing)
        extra = reserve + drains + body + tearing + self._incoming
        if fallback_budget is None:
            fallback_budget = 0
            if not self._budget and extra > 0:
                from gmlx.cluster.placement import local_room_bytes

                fallback_budget = local_room_bytes()
        held = (self._resident_bytes() + drains
                + body + tearing + self._incoming
                - self._ready_snaps())
        count = len(self._entries)
        for e in sorted((e for e in self._entries.values() if _peer_room(e)),
                        key=_victim_order):
            if not self._segment_over_capacity(incoming, held, count,
                                               fallback_budget,
                                               existing=existing):
                return
            held -= self._entry_bytes(e) - self._ready_of(e)
            count -= 1
        if not self._segment_over_capacity(incoming, held, count,
                                           fallback_budget, existing=existing):
            return
        if self._budget:
            if reserve:
                bound = (f"the {max(0, self._budget - reserve) / 1e9:.1f} GB cluster budget "
                         f"({self._budget / 1e9:.1f} GB less {reserve / 1e9:.1f} GB reserved)")
            else:
                bound = f"the {self._budget / 1e9:.1f} GB budget"
        elif fallback_budget:
            bound = f"the {max(0, fallback_budget - reserve) / 1e9:.1f} GB cluster budget"
        else:
            bound = "the model count cap"
        raise SegmentNoRoom(
            f"the layers of {os.path.basename(str(model_path))} priced at "
            f"{incoming / 1e9:.1f} GB do not fit {bound} beside "
            f"{held / 1e9:.1f} GB of models in use or pinned; nothing was "
            "evicted for them")

    @contextlib.contextmanager
    def segment_attaching(self, entry: _Entry, *, acquired: bool = False):
        """Mark a link as attaching to ``entry`` across KV resize and link
        registration so concurrent LOADs see an attaching-aware shared count.
        When ``acquired`` is True, ``acquire(..., attaching=True)`` already
        incremented ``entry.attaching`` under ``_lock``."""
        if not acquired:
            with self._lock:
                entry.attaching += 1
        try:
            yield
        finally:
            with self._lock:
                entry.attaching = max(0, entry.attaching - 1)

    def segment_kv_bytes(self, entry: _Entry, kv_bytes: int, *,
                         shared: bool = False) -> None:
        """Adjust a kept segment's booked ``kv_bytes`` when a LOAD reuses it.
        Growing checks pool budget and live headroom (evicting idle entries
        first) and raises SegmentNoRoom when it does not fit; shrinking runs
        only when no other link shares or is attaching to the segment."""
        from .residency_workers import _holds_worker

        def _is_shared() -> bool:
            return bool(shared) or (
                int(getattr(entry.segment, "links", 0)) + int(entry.attaching)
            ) > 1

        kv_bytes = max(0, int(kv_bytes))
        with self._lock:
            if not self._in_pool(entry) or entry.segment is None:
                raise SegmentNoRoom("the segment left this Mac's pool")
            if entry.draining:
                raise SegmentNoRoom("the segment drains for a load of this "
                                    "Mac's own")
            spec = entry.segment.spec
            target = max(int(spec.kv_bytes), kv_bytes) if _is_shared() else kv_bytes
            delta = target - int(spec.kv_bytes)
            if delta == 0:
                return
            if delta < 0:
                spec.kv_bytes = target
                entry.footprint = int(spec.weight_bytes) + target
                self._publish()
                return
            # Hold entry busy across eviction so it cannot evict itself.
            entry.busy += 1
            self._publish()
        try:
            force: frozenset = frozenset()
            for _attempt in range(len(_WORKER_ORDER) + 1):
                with self._lock:
                    if not self._in_pool(entry) or entry.segment is None:
                        raise SegmentNoRoom("the segment left this Mac's pool")
                    if entry.draining:
                        raise SegmentNoRoom("the segment drains for a load of "
                                            "this Mac's own")
                    spec = entry.segment.spec
                    target = (max(int(spec.kv_bytes), kv_bytes)
                              if _is_shared() else kv_bytes)
                    delta = target - int(spec.kv_bytes)
                    if delta <= 0:
                        return
                    reserve_est = self._segment_extra()
                with self._worker_for(SEGMENT_KIND, incoming=delta,
                                      force=force, extra=reserve_est), \
                        self._build_lock:
                    torn: list = []
                    released: list = []
                    booked = False
                    try:
                        try:
                            with self._lock:
                                if not self._in_pool(entry) or entry.segment is None:
                                    raise SegmentNoRoom(
                                        "the segment left this Mac's pool")
                                if entry.draining:
                                    raise SegmentNoRoom(
                                        "the segment drains for a load of this "
                                        "Mac's own")
                                spec = entry.segment.spec
                                target = (max(int(spec.kv_bytes), kv_bytes)
                                          if _is_shared() else kv_bytes)
                                delta = target - int(spec.kv_bytes)
                                if delta <= 0:
                                    return
                                body_snap = self._body_bytes
                                reserve = self._segment_extra(body_bytes=body_snap)
                                fallback_budget = 0
                                if not self._budget and reserve > 0:
                                    from gmlx.cluster.placement import local_room_bytes

                                    fallback_budget = local_room_bytes()
                                missing = frozenset(
                                    k for k in self._victim_kinds(
                                        delta, extra=reserve, existing=True,
                                        fallback_budget=fallback_budget)
                                    if not _holds_worker(k))
                                if missing:
                                    force = force | missing
                                    continue
                                self._segment_room(
                                    delta, entry.model_path,
                                    existing=True, body_bytes=body_snap,
                                    fallback_budget=fallback_budget)
                                if not self._evict_for_room(
                                        delta, torn=torn, extra=reserve,
                                        existing=True,
                                        fallback_budget=fallback_budget):
                                    raise SegmentNoRoom(
                                        f"the layers of "
                                        f"{os.path.basename(str(entry.model_path))} "
                                        f"could not free {delta / 1e9:.1f} GB of "
                                        "additional KV room")
                                # Reserve delta across teardown + _gate so
                                # concurrent snapshots/uploads cannot take it.
                                self._building = delta
                                self._building_key = None
                                self._loading = os.path.basename(
                                    str(entry.model_path))
                                booked = True
                                self._publish()
                        finally:
                            try:
                                self._teardown_all(torn, released)
                            finally:
                                self._release_images(released)
                        try:
                            self._gate(delta, entry.model_path)
                        except RuntimeError as e:
                            raise SegmentNoRoom(str(e)) from e
                        with self._lock:
                            if not self._in_pool(entry) or entry.segment is None:
                                raise SegmentNoRoom(
                                    "the segment left this Mac's pool")
                            if entry.draining:
                                raise SegmentNoRoom(
                                    "the segment drains for a load of this "
                                    "Mac's own")
                            spec = entry.segment.spec
                            target = (max(int(spec.kv_bytes), kv_bytes)
                                      if _is_shared() else kv_bytes)
                            if target > int(spec.kv_bytes):
                                spec.kv_bytes = target
                                entry.footprint = int(spec.weight_bytes) + target
                            self._building = 0
                            self._building_key = None
                            self._loading = None
                            booked = False
                            self._publish()
                        return
                    finally:
                        if booked:
                            with self._lock:
                                self._building = 0
                                self._building_key = None
                                self._loading = None
                                self._publish()
            raise SegmentNoRoom(
                f"the layers of {os.path.basename(str(entry.model_path))} "
                "could not reserve worker slots for additional KV room")
        finally:
            self.release(entry)

    def _build_segment(self, cache_key, model_path, footprint, *, ttl=None,
                       build_spec=None) -> _Entry:
        """Gate the segment's bytes, then load its layers on a thread of its
        own. A gate's refusal is SegmentNoRoom. What the load registers as
        untracked weight bytes is attributed thread-locally to ``cache_key``
        on the segment's thread, so concurrent loads and workers see no
        process-global mutation; its teardown or a failed load forgets them."""
        from gmlx.cluster.host import SegmentHost
        from gmlx.gen.prefill_decay import forget_untracked_weights

        try:
            self._gate(footprint, model_path)
        except RuntimeError as e:
            raise SegmentNoRoom(str(e)) from e
        host = SegmentHost(build_spec)
        try:
            host.load(owner=cache_key)
        except BaseException:
            try:
                host.stop()
            finally:
                forget_untracked_weights(cache_key)
            raise
        entry = self._new_entry(cache_key, model_path, footprint, ttl,
                                kind=SEGMENT_KIND, segment=host)
        host.snapshot_room = SnapshotRoom(self, entry)
        host.on_died = lambda: self._segment_died(entry)
        return entry

    def _segment_died(self, entry: _Entry) -> None:
        """The thread of segment ``entry`` ended on an error. It leaves the
        pool now, whatever holds it, on a thread of its own, as the build
        lock its teardown takes may be held; the next LOAD of it builds a
        fresh one."""
        threading.Thread(target=self._retire_dead, args=(entry,), daemon=True,
                         name="gmlx-segment-dead").start()

    def _retire_dead(self, entry: _Entry) -> None:
        released: list = []
        torn: list = []
        try:
            with self._teardown_window(released, lambda e: e is entry):
                try:
                    with self._lock:
                        if not self._in_pool(entry):
                            return
                        self._detach(entry, torn)
                        self._publish()
                finally:
                    self._teardown_all(torn, released)
        except Exception as e:  # noqa: BLE001 - the thread's end
            _log.warning("the dead segment of %s did not tear down: %s",
                         os.path.basename(str(entry.model_path)), e)

    def _teardown_segment(self, entry: _Entry) -> None:
        """Stop the segment's host: it ends the ops it has queued, then
        drops its caches and layers on its own thread, and this waits for
        that. Its untracked weight bytes leave the estimate however the
        stop ends."""
        from gmlx.gen.prefill_decay import forget_untracked_weights

        host = entry.segment
        try:
            if host is not None:
                host.stop()
        finally:
            self._forget_snapshots(entry)
            with self._lock:
                # The governor's take of it lands before its weights leave
                # the estimate, and a gate it wakes measures after both: no
                # measure counts them twice.
                try:
                    self._land(lambda t: t.seg and t.key is entry, cleared=True)
                finally:
                    forget_untracked_weights(entry.cache_key)

    def segment_rows(self, entry: _Entry, delta: int) -> bool:
        """Count ``delta`` more live request caches on segment ``entry``. A
        segment with any is busy, and no evictor takes it. The count's
        fall to 0 is the segment's last use, which orders the idle
        segments the evictors take. False, with nothing counted, for a
        count that grows on a segment the pool no longer holds. A draining
        segment's fall to 0 tears it down, on a thread of its own."""
        with self._lock:
            if delta > 0 and not self._in_pool(entry):
                return False
            entry.busy = max(0, entry.busy + int(delta))
            if delta < 0:
                if entry.busy == 0:
                    self._clock += 1
                    entry.seq = self._clock
                    self._retire_if_drained(entry)
                self._releases += 1
                self._idle.notify_all()
        return True

    def segment_link(self, entry: _Entry, delta: int, keep_s: float) -> None:
        """A link attached to (``delta`` 1) or left (-1) segment ``entry``.
        While any link holds it the segment has no idle TTL. Once none
        does, the reaper may unload it ``keep_s`` after, so a link that
        comes back meanwhile finds its layers loaded."""
        with self._lock:
            host = entry.segment
            if host is None:
                return
            host.links = max(0, host.links + int(delta))
            if host.links:
                entry.ttl = None
            else:
                entry.ttl = keep_s
                entry.last_access = self._time_fn()

    def unload_segment(self, entry: _Entry) -> bool:
        """Tear segment ``entry`` down now, when it is idle and no link
        holds it, as the last link's UNLOAD asks. It tears down under the
        build lock, as every teardown does, so no load's gate measures
        while it frees, and on its own thread, which this waits for.
        False when it stays."""
        released: list = []
        torn: list = []
        with self._teardown_window(released, lambda e: e is entry):
            try:
                with self._lock:
                    host = entry.segment
                    if (not self._in_pool(entry) or entry.busy
                            or (host is not None and host.links)):
                        return False
                    self._detach(entry, torn)
                    self._publish()
            finally:
                self._teardown_all(torn, released)
        return True


def clear_landed() -> None:
    """Under the wired cap, where MLX's buffer cache reads as used, clear
    it once before a measure when a take of peer bytes of this Mac's
    landed since the last clear (``gmlx.cluster.memory.clear_if_dirty``).
    Called with no pool lock held."""
    from .capacity import cap_applies

    cluster_memory.clear_if_dirty(cap_applies)


def _drop_taken(taken: list) -> None:
    """Have each segment's thread drop the snapshots taken from it."""
    by_host: dict = {}
    for host, handle, nbytes in taken:
        by_host.setdefault(host, []).append((handle, nbytes))
    for host, victims in by_host.items():
        host.drop_snapshots(victims)
