"""The coordinator's stand-in for the KV caches of a remote segment.

``make_cache()`` on a split model returns the real caches of the local
layers plus one :class:`RemoteSegmentCache` per remote segment. The
follower holds the real caches of that segment's layers under a handle
and applies gmlx's own cache helpers to them; every batch op the engine
runs on the stand-in becomes one cache op on the follower.

The stand-in deliberately has no ``keys``, ``values``, ``offset``,
``caches``, ``bits``, ``is_single_row`` or ``from_state``, so every engine
probe that looks for a KV layout, a cache list or a quantized cache takes
the branch that leaves it alone. Its ``nbytes`` is 0: the bytes live on
the follower and its pool prices them. It is registered as a checkpoint
cache, so the prefix cache stores it whole. The prefix cache's clone
helper copies it through :meth:`RemoteSegmentCache.prefix_cache_clone`,
one clone on the follower: a store's is a snapshot, a lookup's a copy
that runs as a request's cache from its clone.

A snapshot the follower declined, or a handle it no longer holds, raises
ClusterCacheMiss. The prefix cache's clone helper takes that as a cache
it cannot clone: a store is declined, and a lookup is a miss that drops
the entry and prefills from zero.

The follower prices those snapshots and drops the oldest when it needs
the room, and its replies name them in ``evicted``. :func:`mark_evicted`
marks the stand-ins that hold them: each is then a prefix miss with no
op, and frees nothing. A prefix cache that stores a copy of a stand-in
registers with its segment (:func:`watch_prefix_cache`), which then drops
the entries that hold a dropped one as the drop is named
(:func:`drop_evicted_prefix_entries`).

The engine's shared-prefix stamp (``_gmlx_cascade``, see
``gmlx.upstream.cascade_sdpa``) lands on the stand-in as on a local cache,
and filter and extend keep it as a batch cache does. The follower's caches
take its prefix length, the one fact the decode route claims on, when it
meets this Mac's GMLX_CASCADE_MIN_P; the follower claims on it with no
threshold of its own. CACHE_MAKE, CACHE_FILTER and CACHE_EXTEND carry it as
``cascade``, and :meth:`ensure`, which runs before every FORWARD, sends a
stamp set since the last op as a CACHE_FILTER that names no rows. So the
follower's layers take the cascade route exactly when the coordinator's do.

A cache reply the stand-in cannot read (not a map, a handle missing or not
a handle, a size, bytes or empty of another type) closes the link through
the segment's ``bad_reply`` and raises ClusterProtocolError, a
ClusterLinkError.
"""
from __future__ import annotations

import copy
import threading
import weakref
from typing import Sequence

from gmlx._vendor.mlx_vlm.apc_adapters import Capability, register_capability
from gmlx.cache.kv_cache import _BaseCache, _cascade_extend, _cascade_filter
from gmlx.envflags import env_int

from .errors import ClusterCacheMiss, ClusterProtocolError, ClusterRemoteError, Status
from .protocol import Op

# Statuses that mean the follower no longer holds a handle.
_GONE = frozenset({Status.E_NOT_FOUND, Status.E_STALE, Status.E_EVICTED})
# Statuses of a prefix copy the follower could not make: a snapshot with no
# room, a cache its clone helper refuses, a clone that ran out of memory.
# The prefix cache is a shortcut, so each is a store declined or a miss.
_DECLINED = frozenset({Status.E_NO_ROOM, Status.E_REFUSED, Status.E_MEMORY})

# The stand-ins that hold a follower handle, by (segment, handle), so the
# handles a reply names in ``evicted`` reach them.
_HOLDERS: weakref.WeakValueDictionary = weakref.WeakValueDictionary()
_HOLDERS_LOCK = threading.Lock()

# Bounds of the integers a cache reply or a stamp carries.
_U64 = (1 << 64) - 1
_I63 = (1 << 63) - 1
CASCADE_MAX_P = (1 << 31) - 1


def cascade_prefix(stamp) -> int | None:
    """The shared prefix length of a cascade stamp, the one fact a
    follower's caches take; None for no stamp or one the route never
    claims on here. The threshold is this Mac's GMLX_CASCADE_MIN_P, which
    the follower's caches then take in place of their own."""
    if not isinstance(stamp, dict) or not stamp.get("tok"):
        return None
    p = stamp.get("P")
    if not isinstance(p, int) or isinstance(p, bool) or not 0 < p <= CASCADE_MAX_P:
        return None
    if p < env_int("GMLX_CASCADE_MIN_P", 1024):
        return None
    return p


class _Same:
    """A segment as a key by identity, whatever its own equality: a
    dataclass ref compares by value or does not hash, and two refs of
    equal fields are two segments."""

    __slots__ = ("obj",)

    def __init__(self, obj):
        self.obj = obj

    def __hash__(self) -> int:
        return id(self.obj)

    def __eq__(self, other) -> bool:
        return isinstance(other, _Same) and other.obj is self.obj


def mark_evicted(segment: "SegmentRef", handles) -> int:
    """The follower of ``segment`` dropped ``handles`` to free memory:
    the stand-in that holds each is a prefix miss from now on,
    with no op, and frees nothing. Returns how many are held here. For
    the link's ``on_evicted``."""
    n = 0
    key = _Same(segment)
    with _HOLDERS_LOCK:
        for h in handles:
            obj = _HOLDERS.pop((key, int(h)), None)
            if obj is not None:
                obj.evicted = True
                n += 1
    return n


def watch_prefix_cache(manager, prompt_cache) -> None:
    """``manager``, a prefix cache, stored a copy of ``prompt_cache``: the
    segment of each stand-in in it drops at once the entries of
    ``manager`` that hold a snapshot its follower drops for room."""
    seen_segs: set[int] = set()
    stack = list(prompt_cache)
    while stack:
        c = stack.pop()
        subs = getattr(c, "caches", None)
        if isinstance(subs, (list, tuple)):
            stack.extend(subs)
            continue
        if getattr(c, "holds_row_caches", False):
            rows = getattr(c, "rows", None)
            if isinstance(rows, (list, tuple)):
                stack.extend(rows)
                continue
        if isinstance(c, RemoteSegmentCache) and id(c.segment) not in seen_segs:
            seen_segs.add(id(c.segment))
            watch = getattr(c.segment, "watch_prefix_cache", None)
            if callable(watch):
                watch(manager)


def drop_evicted_prefix_entries(manager, segment: "SegmentRef") -> int:
    """Drop the exact and anchor entries of ``manager`` that hold a
    stand-in of ``segment`` whose follower dropped it; returns how many.
    The entries are let go of after the manager's lock."""
    lock = getattr(manager, "lock", None)
    if lock is None:
        return 0
    # (index, the stand-in stack of an entry): exact entries hold one in
    # ``prompt_cache``, anchors are ``(clones, nbytes)``.
    tiers = ((getattr(manager, "_exact_cache", None),
              lambda e: getattr(e, "prompt_cache", None)),
             (getattr(manager, "_kq_anchor_cache", None),
              lambda e: e[0] if isinstance(e, tuple) and e else None))
    gone = []
    with lock:
        for index, stack in tiers:
            if not isinstance(index, dict):
                continue
            keys = [k for k, e in index.items() if _holds_evicted(stack(e) or (), segment)]
            gone.extend((stack(e), e) for e in (index.pop(k) for k in keys))
    from gmlx.cache.kv_cache import release_prompt_cache

    for caches_g, _entry in gone:
        if caches_g:
            release_prompt_cache(caches_g)
    n = len(gone)
    del gone
    return n


def _holds_evicted(caches, segment) -> bool:
    for c in caches:
        if isinstance(c, RemoteSegmentCache):
            if c.segment is segment and c.evicted:
                return True
            continue
        subs = c if isinstance(c, (list, tuple)) else getattr(c, "caches", None)
        if isinstance(subs, (list, tuple)) and _holds_evicted(subs, segment):
            return True
    return False


def _rebind(obj, segment, old: int | None, new: int | None) -> None:
    """``obj`` holds ``new`` of ``segment`` in place of ``old``."""
    key = _Same(segment)
    with _HOLDERS_LOCK:
        if old is not None and _HOLDERS.get((key, old)) is obj:
            del _HOLDERS[(key, old)]
        if segment is not None and new is not None:
            _HOLDERS[(key, new)] = obj


class SegmentRef:
    """The coordinator's end of one remote segment: the link to its
    follower and its layer range. :class:`RemoteSegmentCache` sends its
    cache ops through here. Two refs are two segments, whatever their
    fields: the stand-ins key a ref by its identity. ``one_row_prefill``
    is what the follower answered at the LOAD for its own caches:
    whether a prompt batch over them must hold one row
    (``gmlx.cache.apc_pooling.prefills_one_row``)."""

    start: int = 0
    end: int = 0
    peer: str = ""
    one_row_prefill: bool = False

    def cache_op(self, op: int, handles: Sequence[int] = (), meta: dict | None = None) -> dict:
        """Run one cache op on the follower and return the reply's meta.
        Raises ClusterRemoteError for a refused op and ClusterLinkError for
        a broken link.

        The follower applies gmlx's own cache helpers to the segment's
        caches, as the engine applies them to local ones. Every reply on a
        cache carries ``size`` (its tokens), ``bytes`` (its KV bytes on
        the follower) and ``empty`` (whether it holds no state), and an op
        that makes a cache carries its ``handle``. Each op mirrors one
        engine helper: EXTEND promotes a single-row cache as the engine's
        ``_extend_cache`` does. A
        snapshot CLONE, and one with ``reserve`` (a copy with room for that
        many tokens, a request's cache from its clone), clone each layer
        with the prefix cache's clone helper, answering E_REFUSED when that
        helper refuses one (a batch of several rows) and a snapshot
        E_NO_ROOM when the follower cannot hold it."""
        raise NotImplementedError

    def queue_free(self, handle: int) -> None:
        """Queue a free of ``handle``. It goes out with the next op, or on
        the idle timer; this call never sends."""
        raise NotImplementedError


class _Absent:
    """A class attribute that reads as missing, so ``hasattr`` is False
    for a name the base class defines."""

    def __set_name__(self, owner, name):
        self.name = name

    def __get__(self, obj, owner=None):
        raise AttributeError(self.name)


def _queue_free(segment, handle) -> None:
    if segment is None or handle is None:
        return
    try:
        segment.queue_free(handle)
    except Exception:  # noqa: BLE001, S110 - a finalizer never raises, at exit too
        pass


class RemoteSegmentCache(_BaseCache):
    kv_policy_exempt = True
    cluster_remote = True
    from_state = _Absent()  # pyright: ignore[reportAssignmentType]

    def __init__(self, segment: SegmentRef | None = None, *, handle: int | None = None,
                 batch: bool = False, left_padding: Sequence[int] | None = None):
        self.segment = segment
        self.handle: int | None = None
        self.evicted = False
        self._bind(handle)
        self.batch = batch
        self._left_padding = None if left_padding is None else [int(p) for p in left_padding]
        self._size = 0
        self._empty: bool | None = None
        self.remote_bytes = 0
        # The stamp last seen here, and the prefix length the follower's
        # caches hold (None: unstamped, as every cache an op makes is).
        self._casc_seen = None
        self._casc_sent: int | None = None
        self._evictable = False
        self._lock = threading.Lock()

    # The surface the engine probes.

    @property
    def state(self):
        return []

    @state.setter
    def state(self, v):
        raise ValueError("a remote segment cache holds no local state")

    @property
    def nbytes(self) -> int:
        return 0

    @property
    def one_row_prefill(self) -> bool:
        """The follower's answer for its segment's caches: a prompt batch
        over them must hold one row."""
        return getattr(self.segment, "one_row_prefill", False) is True

    def size(self):  # pyright: ignore[reportIncompatibleMethodOverride]
        return self._size

    def empty(self) -> bool:
        # Recurrent layers hold state but no tokens: the follower says
        # which, and a reply without the field leaves the size to tell.
        if self.handle is None:
            return True
        return self._size == 0 if self._empty is None else self._empty

    def is_trimmable(self):
        return False

    def trim(self, n: int) -> int:
        return 0

    def admit_bytes(self) -> tuple[int, int, int]:
        """Nothing for local admission: the follower's pool prices the
        bytes, and the cluster memory hook reports them."""
        return 0, 0, 0

    # Ops on the follower.

    def _bind(self, handle: int | None) -> int | None:
        """Hold ``handle`` in place of the handle before, which it returns."""
        old = self.handle
        _rebind(self, self.segment, old, handle)
        self.handle, self.evicted = handle, False
        return old

    def _op(self, op: int, handles=(), meta=None, *, mine: bool = True) -> dict:
        """Send one op. ``mine`` is False for an op whose reply describes
        another cache (a child, a merge, a snapshot), which notes it. An op
        on a handle the follower dropped for room is a prefix miss."""
        if self.segment is None:
            raise RuntimeError("this remote segment cache is not bound to a segment")
        if self.evicted and self.handle in handles:
            raise ClusterCacheMiss("the follower dropped this prefix cache to free memory")
        reply = self.segment.cache_op(op, list(handles), meta)
        if reply is None:
            reply = {}
        if not isinstance(reply, dict):
            raise self._bad(f"a cache op's reply is {type(reply).__name__}, not a map")
        if mine:
            self._note(reply)
        return reply

    def _bad(self, why: str) -> ClusterProtocolError:
        """A follower's reply the stand-in cannot read: the segment closes
        its link where it can, and the error is a link error."""
        seg = self.segment
        bad = getattr(seg, "bad_reply", None)
        if callable(bad):
            err = bad(why)
            if isinstance(err, ClusterProtocolError):
                return err
        peer = getattr(seg, "peer", None)
        return ClusterProtocolError(f"{peer}: {why}" if peer else why, peer=peer or None)

    def _note(self, reply: dict) -> None:
        """Take ``size``, ``bytes`` and ``empty`` from a reply on this
        cache; a field of another type is a bad reply."""
        if not isinstance(reply, dict):
            raise self._bad(f"a cache reply is {type(reply).__name__}, not a map")
        size, nbytes, empty = reply.get("size"), reply.get("bytes"), reply.get("empty")
        for key, v in (("size", size), ("bytes", nbytes)):
            if v is not None and (not isinstance(v, int) or isinstance(v, bool)
                                  or not 0 <= v <= _I63):
                raise self._bad(f"a cache reply's {key} is {v!r:.40}, not a count")
        if empty is not None and not isinstance(empty, bool):
            raise self._bad(f"a cache reply's empty is {empty!r:.40}, not a boolean")
        if size is not None:
            self._size = size
        if empty is not None:
            self._empty = empty
        if nbytes is not None:
            self.remote_bytes = nbytes

    def _handle_of(self, reply: dict) -> int:
        """The handle a reply that made a cache names."""
        h = reply.get("handle")
        if not isinstance(h, int) or isinstance(h, bool) or not 0 < h <= _U64:
            raise self._bad(f"a reply that makes a cache names handle {h!r:.40}")
        return h

    def _child(self, reply: dict, *, batch: bool) -> "RemoteSegmentCache":
        handle = self._handle_of(reply)
        # If the follower evicted the newly created handle before this reply
        # went out, its handle appears in reply["evicted"] and Link._take_evicted
        # already ran before _child bound _HOLDERS. Return an evicted stand-in
        # without binding _HOLDERS or scheduling a spurious CACHE_FREE.
        evicted = reply.get("evicted")
        if isinstance(evicted, list) and handle in evicted:
            out = RemoteSegmentCache(self.segment, handle=None, batch=batch)
            out.evicted = True
            out._note(reply)
            return out
        out = RemoteSegmentCache(self.segment, handle=handle, batch=batch)
        out._note(reply)
        return out

    def ensure(self) -> int:
        """The follower handle, making the follower's caches on first use.
        A cascade stamp set here since the last op goes to the follower's
        caches first, so a FORWARD after it runs on caches that hold it."""
        return self._ensure(sync=True)

    def _ensure(self, *, sync: bool) -> int:
        with self._lock:
            if self.evicted:
                raise ClusterCacheMiss("the follower dropped this prefix cache to free memory")
            handle = self.handle
            st = self.__dict__.get("_gmlx_cascade")
            if handle is None:
                p = cascade_prefix(st)
                meta = {"batch": self.batch, "left_padding": self._left_padding}
                if p is not None:
                    meta["cascade"] = p
                reply = self._op(Op.CACHE_MAKE, (), meta)
                handle = self._handle_of(reply)
                self._bind(handle)
                self._casc_seen, self._casc_sent = st, p
            elif sync and st is not self._casc_seen and not self.evicted:
                p = cascade_prefix(st)
                if p != self._casc_sent:
                    self._op(Op.CACHE_FILTER, (handle,), {"cascade": p})
                    self._casc_sent = p
                self._casc_seen = st
            return handle

    def _restamped(self, op: int, handles, meta: dict, change) -> None:
        """Run ``op``, which leaves this cache's rows changed, with the
        cascade stamp ``change`` leaves here as its ``cascade``. A refused
        op leaves the stamp as it was."""
        had = "_gmlx_cascade" in self.__dict__
        old = self.__dict__.get("_gmlx_cascade")
        change()
        st = self.__dict__.get("_gmlx_cascade")
        p = cascade_prefix(st)
        if p is not None or self._casc_sent is not None:
            meta = {**meta, "cascade": p}
        try:
            self._op(op, handles, meta)
        except BaseException:
            if had:
                self._gmlx_cascade = old
            else:
                self.__dict__.pop("_gmlx_cascade", None)
            raise
        self._casc_seen, self._casc_sent = st, p

    def to_batch(self, left_padding) -> "RemoteSegmentCache":
        """The batch form of a fresh cache, as the engine makes one per
        layer before a batch prefill."""
        if self.evicted:
            raise ClusterCacheMiss("the follower dropped this prefix cache to free memory")
        if self.handle is not None:
            raise ValueError("to_batch takes a fresh remote segment cache")
        return RemoteSegmentCache(self.segment, batch=True, left_padding=_ints(left_padding))

    def prepare(self, *, left_padding=None, lengths=None, right_padding=None) -> None:
        meta = {k: _ints(v) for k, v in (("left_padding", left_padding), ("lengths", lengths),
                                          ("right_padding", right_padding)) if v is not None}
        self._op(Op.CACHE_PREPARE, (self.ensure(),), meta)
        self._evictable = False

    def finalize(self) -> None:
        self._op(Op.CACHE_FINALIZE, (self.ensure(),))
        self._evictable = False

    def extend(self, other: "RemoteSegmentCache") -> None:
        if not isinstance(other, RemoteSegmentCache) or other.segment is not self.segment:
            raise TypeError("a remote segment cache extends only with one of the same segment")
        handles = (self._ensure(sync=False), other._ensure(sync=False))
        # The stamp covers both sides' rows, as a batch cache's extend makes it.
        self._restamped(Op.CACHE_EXTEND, handles, {}, lambda: _cascade_extend(self, other))
        self.batch = True
        self._evictable = False

    def filter(self, batch_indices) -> None:
        rows = _ints(batch_indices)
        handle = self._ensure(sync=False)
        # The stamp keeps the surviving rows, as a batch cache's filter does.
        self._restamped(Op.CACHE_FILTER, (handle,), {"rows": rows},
                        lambda: _cascade_filter(self, rows))
        self._evictable = False

    def extract(self, idx: int) -> "RemoteSegmentCache":
        reply = self._op(Op.CACHE_EXTRACT, (self.ensure(),), {"row": int(idx)}, mine=False)
        return self._child(reply, batch=False)

    def _row_view(self, idx: int) -> "RemoteSegmentRow":
        """Row ``idx`` with nothing copied, for a prefix store that copies
        it once: its clone is one snapshot of that row on the follower."""
        return RemoteSegmentRow(self, int(idx))

    @classmethod
    def merge(cls, caches, prefix_lens=None) -> "RemoteSegmentCache":
        caches = list(caches)
        if not caches:
            raise ValueError("nothing to merge")
        first = caches[0]
        if any(not isinstance(c, RemoteSegmentCache) or c.segment is not first.segment
               for c in caches):
            raise TypeError("remote segment caches merge only with ones of the same segment")
        if any(c.evicted for c in caches):
            raise ClusterCacheMiss("the follower dropped a row to merge to free memory")
        meta = None if prefix_lens is None else {"prefix_lens": _ints(prefix_lens)}
        try:
            # The merged caches start unstamped, so a row's unsent stamp
            # is not sent first.
            reply = first._op(Op.CACHE_MERGE, [c._ensure(sync=False) for c in caches],
                              meta, mine=False)
        except ClusterRemoteError as e:
            if e.status in _GONE or e.status in _DECLINED:
                raise ClusterCacheMiss(f"the follower declined the merge or no longer holds "
                                       f"a row to merge ({Status(e.status).name})") from e
            raise
        return first._child(reply, batch=True)

    # The prefix cache.

    def prefix_cache_clone(self, *, min_capacity_tokens: int | None = None
                           ) -> "RemoteSegmentCache":
        """The prefix cache's copy of this cache, one clone on the
        follower. A store's (no ``min_capacity_tokens``) is a snapshot,
        which the follower counts with its peer snapshots before the clone
        and declines when it has no room. A lookup's is a copy with room
        for ``min_capacity_tokens`` that runs as a request's cache from its
        clone, so it takes no snapshot's room, and the entry it copies
        becomes the newest. A cache never made on the follower copies as
        empty, with no op. Raises ClusterCacheMiss for a copy the follower
        declined or ran out of memory for, a handle it no longer holds, or
        a stand-in bound to no segment."""
        if self.segment is None:
            raise ClusterCacheMiss("a remote segment cache bound to no segment")
        if self.evicted:
            raise ClusterCacheMiss("the follower dropped this prefix cache to free memory")
        if self.handle is None:
            return RemoteSegmentCache(self.segment)
        if min_capacity_tokens is None:
            meta: dict = {"snapshot": True}
        else:
            meta = {"snapshot": False, "reserve": int(min_capacity_tokens)}
        return self._prefix_clone(meta)

    def _prefix_clone(self, meta: dict) -> "RemoteSegmentCache":
        try:
            reply = self._op(Op.CACHE_CLONE, (self.handle,), meta, mine=False)
        except ClusterRemoteError as e:
            if e.status in _GONE or e.status in _DECLINED:
                raise ClusterCacheMiss(f"the follower declined the prefix copy or no "
                                       f"longer holds its source "
                                       f"({Status(e.status).name})") from e
            raise
        child = self._child(reply, batch=False)
        if child.evicted:
            raise ClusterCacheMiss(
                "the follower evicted the new prefix snapshot before the clone reply arrived"
            )
        if meta.get("snapshot"):
            child._evictable = True
        return child

    def prefix_cache_snapshot(self):
        """Refused with no op: the stand-in's state lives on the follower,
        so the prefix cache copies it whole (:meth:`prefix_cache_clone`)
        and its disk tier declines it."""
        raise ClusterCacheMiss("a remote segment cache is copied on its follower, "
                               "never snapshotted here")

    def prefix_cache_restore(self, snapshot) -> None:
        """Refused with no op, as no snapshot of a stand-in is made."""
        raise ClusterCacheMiss("a remote segment cache is copied on its follower, "
                               "never restored from a snapshot")

    def prefix_cache_reserve(self, min_capacity_tokens: int) -> tuple:
        """Room for ``min_capacity_tokens`` on the follower. A stand-in
        bound to no segment raises ClusterCacheMiss."""
        if self.segment is None:
            raise ClusterCacheMiss("a remote segment cache bound to no segment")
        try:
            self._op(Op.CACHE_RESERVE, (self.ensure(),), {"tokens": int(min_capacity_tokens)})
        except ClusterRemoteError as e:
            if e.status in _GONE or e.status in _DECLINED:
                raise ClusterCacheMiss(f"the follower declined the reserve or no longer holds "
                                       f"the restored cache ({Status(e.status).name})") from e
            raise
        self._evictable = False
        return ()

    def prefix_cache_merge(self, rows, prefix_lens):  # pyright: ignore[reportIncompatibleMethodOverride]
        """One batched cache from the single-row caches ``rows``: restored
        ones and fresh cold ones, as the prefix cache's warm admission
        passes them. None when a row is not a stand-in of this segment.
        A row the follower no longer holds raises ClusterCacheMiss, which
        the warm merge takes as a miss, so the batch prefills cold."""
        rows = list(rows)
        if not rows or any(not isinstance(r, RemoteSegmentCache) or r.segment is not self.segment
                           for r in rows):
            return None
        return RemoteSegmentCache.merge(rows, prefix_lens)

    # Copies and lifetime.

    def __deepcopy__(self, memo) -> "RemoteSegmentCache":
        if self.evicted:
            raise ClusterCacheMiss("the follower dropped this prefix cache to free memory")
        if self.handle is None:
            out = RemoteSegmentCache(self.segment, batch=self.batch,
                                     left_padding=self._left_padding)
        else:
            clone_evictable = getattr(self.segment, "clone_evictable", None)
            if self._evictable and callable(clone_evictable):
                reply = clone_evictable(self.handle)
            else:
                reply = self._op(Op.CACHE_CLONE, (self.handle,), {"snapshot": False}, mine=False)
            if not isinstance(reply, dict):
                raise self._bad(f"a cache op's reply is {type(reply).__name__}, not a map")
            out = self._child(reply, batch=self.batch)
            if out.evicted:
                raise ClusterCacheMiss(
                    "the follower evicted the cloned cache before the clone reply arrived"
                )
            if self._evictable:
                out._evictable = True
        # A deep copy keeps the stamp, as a local cache's does; the next op
        # or FORWARD sends it to the copy's caches.
        st = self.__dict__.get("_gmlx_cascade")
        if st is not None:
            out._gmlx_cascade = copy.deepcopy(st, memo)
        return out

    def __reduce__(self):
        raise TypeError("a remote segment cache lives on another Mac and cannot be pickled")

    def __del__(self, _free=_queue_free):
        # Bound at definition: the module's globals may be gone at exit.
        if not getattr(self, "evicted", True):
            _free(getattr(self, "segment", None), getattr(self, "handle", None))


class RemoteSegmentRow(RemoteSegmentCache):
    """One row of a stand-in, read where it lies: holds no handle and
    makes no cache. Its only copy is the prefix store's, one snapshot
    clone of the row on the follower, so a retiring row is copied once
    there and booked as a snapshot."""

    def __init__(self, source: RemoteSegmentCache, row: int):
        super().__init__(source.segment)
        self.source, self.row = source, row

    def size(self):  # pyright: ignore[reportIncompatibleMethodOverride]
        return self.source.size()

    def empty(self) -> bool:
        return self.source.empty()

    def ensure(self) -> int:
        raise TypeError("a row view of a remote segment cache makes no cache")

    def _ensure(self, *, sync: bool) -> int:
        raise TypeError("a row view of a remote segment cache makes no cache")

    def extract(self, idx: int) -> "RemoteSegmentRow":
        return self._row_view(idx)

    def _row_view(self, idx: int) -> "RemoteSegmentRow":
        if int(idx) != 0:
            raise IndexError(f"row {idx} of a one-row view")
        return self

    def prefix_cache_clone(self, *, min_capacity_tokens: int | None = None
                           ) -> RemoteSegmentCache:
        src = self.source
        if min_capacity_tokens is not None:
            raise ClusterCacheMiss("a row view is copied only as a snapshot")
        if src.segment is None:
            raise ClusterCacheMiss("a remote segment cache bound to no segment")
        if src.evicted:
            raise ClusterCacheMiss("the follower dropped this prefix cache to free memory")
        if src.handle is None:
            return RemoteSegmentCache(src.segment)
        return src._prefix_clone({"snapshot": True, "row": self.row})

    def __deepcopy__(self, memo):
        raise TypeError("a row view of a remote segment cache is copied by the prefix cache")


def _ints(v) -> list[int]:
    if hasattr(v, "tolist"):
        v = v.tolist()
    return [int(x) for x in v]


register_capability(RemoteSegmentCache, Capability.CHECKPOINT)
