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
drains busy segments, least recently used first, when they can make it:
each is marked ``draining``, its links' replies carry the DRAINING flag,
and it is torn down the moment its last live cache goes. The load waits
for that with no lock held, up to ``drain_wait_s``, and then takes the
normal path; a segment past the limit keeps draining, so a retry finds
the room. An acquire for a draining entry's key is refused with the
retryable ``DrainDeferred``, but for the warm, which waits for its
teardown and builds fresh; a draining segment's own load is refused.

The memory governor takes idle segments too, for its peer bytes
(``gmlx.cluster.memory``): each leaves the pool at once and tears down on
a thread of its own, and its bytes count in ``shed_segment_bytes`` until
that teardown ends. That teardown takes no build lock, which a cold
build holds for as long as it loads: the join the governor frees the
bytes for would wait that long. A gate that measures counts the bytes as
coming free instead: it waits for those teardowns before it measures
(``_shed_settled``), so their free never defers a load.

A segment's entry counts the prefix-cache snapshots its peer stores here
besides its weights and KV room: each snapshot, and each prefix entry
cloned from one, from its clone until it is freed or runs as a request's
cache. A new one fits the budget beside everything the pool holds, or
the oldest peer snapshots of any segment make its room; else it is
refused, and nothing is evicted for it. The governor takes them oldest
first too. A snapshot taken leaves the count at once, and its bytes are
pending until its segment's thread drops it, which lets go of its caches,
clears MLX's cache and counts the bytes down in one hold of the pool's
lock. A measure reads the pending bytes as free and waits for none of
them (``_coming_free``): a peer's long op on the segment's thread would
hold it.

Every room check of this Mac's takes peer snapshots first: a load's
eviction, its drain walk, a segment's room check, a LoRA turn and the
figures plans and uploads read count the landed ones as room, before idle
segments, before this Mac's own idle models and before any busy segment
is marked draining. A check takes them only when it goes on with what it
takes: one that refuses or defers anyway takes none. A load, and a LoRA
turn, share one deadline among all its waits (``_deadline_scope``).
"""

from __future__ import annotations

import contextlib
import os
import threading
import time
from collections import OrderedDict
from contextvars import ContextVar

from .residency_types import (SEGMENT_KIND, SegmentNoRoom, _Drained,
                              _DrainWait, _Entry, _log, _victim_order)

# How many times a measure is made while drops of taken snapshots land
# during it (``_coming_free``).
_MEASURE_TRIES = 3

# The monotonic deadline of the load or LoRA turn on this thread, which
# every settle and drain wait in it shares; None outside one.
_DEADLINE: ContextVar[float | None] = ContextVar("gmlx_pool_deadline",
                                                 default=None)


def _sheddable(e: _Entry) -> bool:
    """Whether the governor may take ``e`` for its peer bytes: an idle
    segment that is not draining."""
    return (e.kind == SEGMENT_KIND and e.busy == 0 and not e.draining
            and not e.pinned)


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


class SnapshotRoom:
    """A segment host's door to the pool's count of its snapshots, called
    on the segment's thread."""

    def __init__(self, pool, entry: _Entry):
        self.pool = pool
        self.entry = entry

    def book(self, handle: int, nbytes: int, source: int) -> list:
        """Room for a snapshot of ``nbytes`` under ``handle``, before its
        clone from ``source``, which is used and never taken. Returns the
        older snapshots taken for it, ``[(host, handle, nbytes)]``; raises
        SegmentNoRoom, with nothing taken, when they cannot make it."""
        return self.pool.book_snapshot(self.entry, handle, nbytes, source)

    def changed(self, sizes: dict, used=()) -> None:
        """After an op: each handle of ``sizes`` holds that many bytes
        now, or None once it is freed or runs as a request's cache; each
        of ``used`` was cloned from."""
        self.pool.snapshots_changed(self.entry, sizes, used)

    def dropped(self, nbytes: int, release=None) -> None:
        """Snapshots the pool took are dropped: ``release()`` lets go of
        them under the pool's lock, and their bytes are back."""
        self.pool.snapshots_dropped(nbytes, release)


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
    # The bytes of the segments the governor took whose teardown runs.
    _shed_tearing: int = 0
    # The bytes of every segment whose teardown runs, inside _tearing.
    _seg_tearing: int = 0
    # The bytes of this Mac's loads that drained segments, from the mark
    # until each reaches the eviction or gives up: a segment's load counts
    # them as held, so the room a drain frees stays its load's.
    _drain_held: int = 0
    # The peer snapshots on the segments, least recently used first, by
    # (host, handle); made on first use. Under _lock.
    _snaps: OrderedDict | None = None
    # The bytes of the snapshots taken whose segment has not dropped them.
    _snap_pending: int = 0
    # Counts the drops of taken snapshots that landed: a measure that read
    # the pending bytes on both sides of one reads them again.
    _snap_epoch: int = 0

    def _drain_wait_limit(self) -> float:
        if self.drain_wait_s is not None:
            return float(self.drain_wait_s)
        from gmlx.config import ClusterCfg

        return float(ClusterCfg.drain_wait_s)

    @contextlib.contextmanager
    def _deadline_scope(self, until: float | None = None):
        """One deadline for every wait of the load or LoRA turn in the
        block: ``until``, capped at ``drain_wait_s`` from now. A scope
        inside another keeps the outer one's."""
        if _DEADLINE.get() is not None:
            yield
            return
        cap = time.monotonic() + self._drain_wait_limit()
        token = _DEADLINE.set(cap if until is None else min(until, cap))
        try:
            yield
        finally:
            _DEADLINE.reset(token)

    @staticmethod
    def _scope_end() -> float | None:
        """The deadline of the scope this thread runs in, or None."""
        return _DEADLINE.get()

    def _wait_deadline(self) -> float:
        """The deadline of the wait about to start: the scope's, else
        ``drain_wait_s`` from now."""
        d = _DEADLINE.get()
        return time.monotonic() + self._drain_wait_limit() if d is None else d

    def _not_draining(self, entry: _Entry) -> None:
        """Under _lock, at an acquire's lookup that found ``entry``: a
        draining segment is refused, and a draining entry of this Mac's
        raises ``_Drained``, which the acquire waits out with no lock
        held."""
        if not entry.draining:
            return
        if entry.kind == SEGMENT_KIND:
            raise SegmentNoRoom(
                f"the layers of {os.path.basename(str(entry.model_path))} on "
                "this Mac are draining for a load of its own")
        raise _Drained(entry.gone)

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
        first."""
        held = self._resident_bytes() - self._ready_snaps()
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
                    idle: bool = True) -> list:
        """The busy segments other Macs placed here, past those whose ids
        are in ``ids``, that cover ``rest`` bytes, each marked ``draining``
        and logged with ``why``. Empty, with none marked, when they cannot
        cover it. Takes _lock. The segments draining already count first,
        as their bytes come free whatever this marks; with ``idle`` so do
        the ones whose use has ended, which their teardown is about to
        free (a caller that counts idle entries itself passes False). The
        rest go least recently used first. Each counts its bytes past its
        landed snapshots, which its caller takes first."""
        with self._lock:
            drain, got = [], 0
            for e in sorted((e for e in self._entries.values()
                             if e.kind == SEGMENT_KIND
                             and (e.busy > 0 or (idle and e.draining))
                             and not e.pinned and id(e) not in ids),
                            key=lambda e: (not e.draining, _victim_order(e))):
                if got >= rest:
                    break
                drain.append(e)
                got += self._entry_bytes(e) - self._ready_of(e)
            if got < rest:
                return []
            new = [e for e in drain if not e.draining]
            for e in new:
                e.draining = True
            if new:
                self._publish()
                _log.info("draining %d busy segment(s) of other Macs %s: %s",
                          len(new), why, _names(new))
            return drain

    def _drain_wait(self, incoming: int, model_path, drained: list) -> None:
        """Drain the busy segments a load of ``incoming`` bytes needs the
        room of, and wait for their teardowns with no lock held, up to
        ``drain_wait_s``, the load's deadline. Past it the load takes the
        normal path and they keep draining. Every attempt of the load
        walks again, under the same deadline: the room a wait found can be
        taken by another load meanwhile. ``drained`` boxes the bytes it
        holds in ``_drain_held``, one hold for all the attempts, which
        the caller lets go with ``_drain_done``; a wait that raises lets
        go of one it set itself."""
        with self._lock:
            drain = self._drain_for(incoming)
            if not drain:
                return
            mine = not drained[0]
            if mine:
                self._drain_held += incoming
                drained[0] = incoming
                self._publish()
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
                    self._drain_done(incoming)
                    drained[0] = 0

    def _wait_gone(self, drain: list, name: str, names: str) -> None:
        """Wait with no lock held for the teardowns of ``drain``, up to the
        deadline; past it ``name`` loads on the normal path."""
        deadline = self._wait_deadline()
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
        The landed peer snapshots, then the busy segments whose bytes
        cover the rest, are what it takes, all or none: the snapshots
        taken, the segments marked draining, and, before the load's
        deadline, _DrainWait raised for it to wait for them with no lock
        held and measure again. Returns, with nothing taken, when they
        cannot cover it. Past the deadline a load that defers for a retry
        (``retried``) takes them and returns, so the segments marked keep
        draining for its retry; one that goes on in another mode, the
        keep and table steps, takes nothing and marks nothing new, and
        those marked before keep draining."""
        if short <= 0:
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

    def _drain_done(self, held: int) -> None:
        """Under _lock: a load that drained reached the eviction or gave
        up; the room it held is anyone's again."""
        self._drain_held -= held

    def _retire_if_drained(self, entry: _Entry) -> None:
        """Under _lock, once a segment's use falls to 0: a draining one is
        torn down now, on a thread of its own, as the build lock it waits
        for may be held."""
        if (entry.kind == SEGMENT_KIND and entry.draining and entry.busy == 0
                and self._in_pool(entry)):
            threading.Thread(target=self._retire_drained, args=(entry,),
                             daemon=True, name="gmlx-segment-drained").start()

    def _retire_drained(self, entry: _Entry) -> None:
        """``retire_draining`` on a thread of its own. A teardown that
        fails logged its traceback; this adds one line."""
        try:
            self.retire_draining(entry)
        except Exception as e:  # noqa: BLE001 - the thread's end
            _log.warning("the drained segment of %s did not tear down: %s",
                         os.path.basename(str(entry.model_path)), e)

    def mark_draining(self, entry: _Entry) -> None:
        """Mark ``entry`` draining: no acquire returns it from now on, and
        one for its key waits for its teardown. For a split entry whose
        follower drains its segment."""
        with self._lock:
            entry.draining = True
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
                self._teardown_all(torn, released)
        return True

    def idle_segment_bytes(self) -> int:
        """The bytes of the idle segments the governor may take, as of
        ``figures``, their snapshots aside, which it counts first: read
        with no lock, as the governor runs on an engine thread.
        ``shed_segments`` checks each one again under the lock."""
        return sum(self._entry_bytes(e) - e.snapshot_bytes
                   for e in self.figures.entries if _sheddable(e))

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

    def _free_snaps(self, short: int, why: str) -> int:
        """Under _lock: take the oldest landed peer snapshots until their
        bytes cover ``short``, or all of them, and post their drops to
        their segments' threads. Their bytes leave the count at once and
        are pending until dropped. Returns the bytes taken."""
        if short <= 0:
            return 0
        taken = self._taken(self._take_snaps(int(short)))
        if not taken:
            return 0
        self._publish()
        _drop_taken(taken)
        got = sum(n for _h, _x, n in taken)
        _log.info("freeing %d peer snapshot(s), %.2f GB, %s", len(taken),
                  got / 1e9, why)
        return got

    def _take_snaps(self, want: int, keep=None) -> list:
        """Under _lock: the oldest landed snapshots of segments in the
        pool, ``keep`` aside, whose bytes cover ``want``, or all of them
        when they cannot. Drops the records of segments that left the pool
        on the way."""
        book = self._snap_book()
        out: list = []
        got = 0
        for key, snap in list(book.items()):
            if got >= want:
                break
            if not self._in_pool(snap.entry):
                del book[key]
            elif snap.ready and key != keep:
                out.append(snap)
                got += snap.nbytes
        return out

    def _taken(self, snaps: list) -> list:
        """Under _lock: ``snaps`` leave the count and are pending until
        their segments drop them. Returns ``[(host, handle, nbytes)]``."""
        book = self._snap_book()
        for s in snaps:
            del book[(s.entry.segment, s.handle)]
            s.entry.snapshot_bytes -= s.nbytes
            self._snap_pending += s.nbytes
        return [(s.entry.segment, s.handle, s.nbytes) for s in snaps]

    def book_snapshot(self, entry: _Entry, handle: int, nbytes: int,
                      source: int | None = None) -> list:
        """Count a snapshot of ``nbytes`` under ``handle`` on segment
        ``entry`` before its clone from ``source``: it fits the budget
        beside what the pool holds and the room drains hold, or the oldest
        peer snapshots other than ``source`` make the room, all or none.
        Those come back as ``[(host, handle, nbytes)]`` for the caller to
        drop. SegmentNoRoom when they cannot, with nothing taken, and for
        a segment that drains."""
        nbytes = max(0, int(nbytes))
        with self._lock:
            if not self._in_pool(entry):
                raise SegmentNoRoom("the segment left this Mac's pool")
            if entry.draining:
                raise SegmentNoRoom("the segment drains for a load of this "
                                    "Mac's own")
            held = self._resident_bytes() + self._drain_held
            short = held + nbytes - self._budget if self._budget else 0
            keep = (entry.segment, source)
            snaps = self._take_snaps(short, keep) if short > 0 else []
            if short > sum(s.nbytes for s in snaps):
                raise SegmentNoRoom(
                    f"no room for a prefix snapshot of {nbytes / 1e9:.2f} GB "
                    f"in the {self._budget / 1e9:.1f} GB budget beside "
                    f"{held / 1e9:.1f} GB held")
            taken = self._taken(snaps)
            self._snap_book()[(entry.segment, handle)] = _Snap(entry, handle, nbytes)
            entry.snapshot_bytes += nbytes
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

    def snapshots_dropped(self, nbytes: int, release=None) -> None:
        """Snapshots taken are dropped on their segment's thread:
        ``release()`` lets go of their caches and clears MLX's cache, and
        their bytes leave the pending count, in one hold of _lock, so a
        measure (``_coming_free``) reads each byte as pending or as free,
        never both and never neither."""
        with self._lock:
            try:
                if release is not None:
                    release()
            finally:
                self._snap_pending = max(0, self._snap_pending - int(nbytes))
                self._snap_epoch += 1
                self._idle.notify_all()

    def _coming_free(self, measure):
        """``measure(coming)``, with no lock held, where ``coming`` is the
        bytes of the taken peer snapshots whose drop is still queued on
        their segments' threads: the measure reads them as free and waits
        for none. A drop that lands while it measures moves bytes from
        ``coming`` into what it reads as free, so it measures again; past
        a few tries it keeps the last answer. An answer the measure raises
        counts as one."""
        for tries in range(_MEASURE_TRIES, 0, -1):
            with self._lock:
                epoch, coming = self._snap_epoch, self._snap_pending
            try:
                out = measure(coming)
            except Exception:
                with self._lock:
                    if self._snap_epoch == epoch or tries == 1:
                        raise
                continue
            with self._lock:
                if self._snap_epoch == epoch:
                    break
        return out

    def take_body_room(self, nbytes: int, why: str) -> bool:
        """Request bodies of ``nbytes`` held in RAM, which the pool does
        not count, that reach into the room of the landed peer snapshots,
        which ``figures`` reads as free: take the oldest of those for the
        part past the room without them, all or none. False, with nothing
        taken, when they cannot make it."""
        with self._lock:
            f = self.figures
            if not f.budget:
                return True
            dip = int(nbytes) - (f.budget - f.resident - f.incoming)
            if dip <= 0:
                return True
            if self._ready_snaps() < dip:
                return False
            self._free_snaps(dip, why)
            return True

    def snapshot_bytes(self) -> int:
        """The landed peer snapshots' bytes, which the governor can take,
        as of ``figures``, read with no lock. One whose clone runs counts
        nowhere until it lands."""
        return self.figures.snapshots_ready

    def snapshot_pending(self) -> int:
        """The bytes of the snapshots taken and not dropped yet."""
        return self._snap_pending

    def evict_snapshots(self, want: int) -> int:
        """Take peer snapshots oldest first until their bytes cover
        ``want``, for the governor. Each segment's thread drops its own;
        their bytes are pending until it has. Returns the bytes taken."""
        if want <= 0:
            return 0
        with self._lock:
            taken = self._taken(self._take_snaps(int(want)))
            self._publish()
        _drop_taken(taken)
        got = sum(n for _h, _x, n in taken)
        if got:
            _log.info("memory governor: evicting %d peer snapshot(s), %.2f GB",
                      len(taken), got / 1e9)
        return got

    def _forget_snapshots(self, entry: _Entry) -> None:
        """A torn-down segment's snapshots leave the book; their bytes
        left with its entry."""
        with self._lock:
            book = self._snap_book()
            for key in [k for k, s in book.items() if s.entry is entry]:
                del book[key]

    def shed_segment_bytes(self) -> int:
        """The bytes of the segments ``shed_segments`` took whose teardown
        has not ended."""
        return self._shed_tearing

    def shed_segments(self, want: int) -> int:
        """Take idle segments out of the pool, least recently used first,
        until their bytes cover ``want``, for the governor. Each tears down
        on a thread of its own with no build lock, and its bytes count in
        ``shed_segment_bytes`` until that ends; neither the caller nor the
        teardown waits for a build. Returns the bytes taken."""
        if want <= 0:
            return 0
        taken: list = []
        with self._lock:
            got = 0
            for e in sorted((e for e in self._entries.values()
                             if _sheddable(e)), key=_victim_order):
                if got >= want:
                    break
                self._detach(e, taken)
                got += e.tearing
            if not taken:
                return 0
            sizes = [(e, e.tearing) for e in taken]
            self._shed_tearing += got
            self._publish()
        names = _names(taken)
        _log.info("memory governor: evicting %d idle segment(s) of other "
                  "Macs, %.1f GB: %s", len(taken), got / 1e9, names)
        for e, n in sizes:
            threading.Thread(target=self._shed_teardown, args=(e, n),
                             daemon=True, name="gmlx-segment-shed").start()
        return got

    def _shed_teardown(self, entry: _Entry, nbytes: int) -> None:
        """Tear down a segment ``shed_segments`` took, with no build lock,
        and take its bytes off ``shed_segment_bytes`` however that ends,
        waking the gates that wait for them. A segment holds no worker, so
        its teardown needs no reservation either."""
        try:
            self._teardown_all([entry], [])
        except Exception as e:  # noqa: BLE001 - the thread's end
            _log.warning("the segment of %s the memory governor took did not "
                         "tear down: %s",
                         os.path.basename(str(entry.model_path)), e)
        finally:
            with self._lock:
                self._shed_tearing -= nbytes
                self._idle.notify_all()

    def _shed_settled(self) -> None:
        """Wait, with no lock held on entry, for the teardowns of the
        segments the governor took, up to the deadline of the load or turn
        it runs in. A gate that measures calls it first: their bytes are
        coming free, and the measure reads them as free only once they
        are. Bytes past the deadline read as used, as a slow free always
        did. The peer snapshots taken are no wait: the measure reads them
        as free (``_coming_free``)."""
        with self._lock:
            if self._shed_tearing <= 0:
                return
            self._hit("shed-wait")
            deadline = self._wait_deadline()
            while self._shed_tearing > 0:
                left = deadline - time.monotonic()
                if left <= 0:
                    _log.warning(
                        "the segments the memory governor took are still "
                        "tearing down at the deadline of %.0f s; measuring "
                        "with their %.1f GB in use",
                        self._drain_wait_limit(), self._shed_tearing / 1e9)
                    return
                self._idle.wait(left)

    def _segment_room(self, incoming: int, model_path) -> None:
        """Under _lock: raise SegmentNoRoom unless the idle entries a
        segment's load may take (``_peer_room``), in the evictors' order,
        make ``incoming`` bytes fit the budget and the count cap beside the
        room the drains of this Mac's loads hold for them, once the landed
        peer snapshots, which go first, are taken. Evicts nothing."""
        held = self._resident_bytes() + self._drain_held - self._ready_snaps()
        count = len(self._entries)
        for e in sorted((e for e in self._entries.values() if _peer_room(e)),
                        key=_victim_order):
            if not self._over_capacity(incoming, held, count):
                return
            held -= self._entry_bytes(e) - self._ready_of(e)
            count -= 1
        if not self._over_capacity(incoming, held, count):
            return
        bound = (f"the {self._budget / 1e9:.1f} GB budget" if self._budget
                 else "the model count cap")
        raise SegmentNoRoom(
            f"the layers of {os.path.basename(str(model_path))} priced at "
            f"{incoming / 1e9:.1f} GB do not fit {bound} beside "
            f"{held / 1e9:.1f} GB of models in use or pinned; nothing was "
            "evicted for them")

    def _build_segment(self, cache_key, model_path, footprint, *, ttl=None,
                       build_spec=None) -> _Entry:
        """Gate the segment's bytes, then load its layers on a thread of its
        own. A gate's refusal is SegmentNoRoom. What the load registers as
        untracked weight bytes is the entry's, as a chat build's is: its
        teardown forgets them, and so does a load that fails."""
        from gmlx.cluster.host import SegmentHost
        from gmlx.gen.prefill_decay import (forget_untracked_weights,
                                            set_untracked_weights_owner)

        try:
            self._gate(footprint, model_path)
        except RuntimeError as e:
            raise SegmentNoRoom(str(e)) from e
        host = SegmentHost(build_spec)
        # The window reaches the segment's thread as a chat build's reaches
        # the engine's; the build lock keeps one open at a time.
        set_untracked_weights_owner(cache_key)
        try:
            host.load()
        except BaseException:
            try:
                host.stop()
            finally:
                forget_untracked_weights(cache_key)
            raise
        finally:
            set_untracked_weights_owner(None)
        entry = self._new_entry(cache_key, model_path, footprint, ttl,
                                kind=SEGMENT_KIND, segment=host)
        host.snapshot_room = SnapshotRoom(self, entry)
        return entry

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


def _drop_taken(taken: list) -> None:
    """Have each segment's thread drop the snapshots taken from it."""
    by_host: dict = {}
    for host, handle, nbytes in taken:
        by_host.setdefault(host, []).append((handle, nbytes))
    for host, victims in by_host.items():
        host.drop_snapshots(victims)
