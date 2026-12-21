"""Memory across the Macs of a split model, and the bytes this Mac holds
for its peers.

A split model's engine thread runs on the memory of every Mac that holds
its layers. Each forward a follower runs answers with that Mac's report
(:func:`node_memory_report`), and the coordinator keeps the last one of
each follower. Two hooks read them, and neither changes a number without
a split:

- ``gmlx.gen.prefill_decay.split_headroom_bytes`` returns :func:`floor`
  of this Mac's headroom: while a split model's forward or its prefill
  sizing runs on the thread (:func:`bound`), the least of it and the
  followers' headrooms; otherwise the local figure. The prefill caps and
  the admission projection read it. The governor reads
  ``headroom_bytes``, this Mac's alone, as it sheds and evicts only here.
- ``gmlx.serve.memory.project_admission`` reads :func:`split_admission`,
  which prices each follower's share of the new KV against that
  follower's headroom and returns the follower with the least room left
  beside this Mac's own headroom. The admit gate declines a join that
  follower has no room for before the governor evicts anything here,
  and judges this Mac's own projection against this Mac's headroom.

Peer bytes are the prefix-cache snapshots held here for the segments other
Macs placed on this Mac, and those segments while they are idle. The
governor frees them before this Mac's own caches, by bytes: snapshots oldest
first, then a whole idle segment, least recently used first, only when the
snapshots cannot cover the need. A segment counts at what its teardown
frees, not at the room its load was priced at: the zero-copy weights it
alone holds, its weights held as copies, and the caches it holds. A
segment taken this way leaves the pool at once and tears down on a thread
of its own; its bytes are pending until that teardown ends, the copies and
caches only until it has let go of them and cleared MLX's cache. Pending
bytes count as freed only for the consumer they were taken for, the
``owner`` each take names: a join of the governor's, a load, a LoRA turn,
an upload or a shed (:class:`Shed`). A shed's take counts for none of the
others, and as freed in the governor's reads of memory after that shed.

Each take of this Mac's own that lands (a snapshot dropped, a segment torn
down, a store's room made) moves :func:`peer_landings` and marks MLX's
buffer cache dirty: its buffers may sit there. A measure that reads that
cache as used clears it once when it is dirty, before it reads and with
no pool lock held (:func:`clear_if_dirty`): the headroom under the wired
cap, and every check of the kernel's memory not wired, which counts the
cache as wired while a generation holds MLX's wired limit raised. A
measure that a landing moved while it ran reads once more. A read on a
decode step, a frame's receipt, a follower's report or the event loop
never clears: it counts the landed bytes MLX's cache may still hold as
free instead, in the headroom under the cap (:func:`landed_in_cache`)
and in the memory not wired only while the wired limit is raised
(:func:`landed_wired`). At limit 0 those buffers read as unwired
already.

With no segment hosted here and no snapshot store installed, each function
returns 0 and frees nothing, so the governor's numbers are what they are
without a cluster.
"""
from __future__ import annotations

import contextlib
import logging
import sys
import threading
import weakref
from typing import Protocol

_log = logging.getLogger(__name__)

# The split model whose engine runs on a thread, and the local headroom the
# floor last read there.
_tl = threading.local()


def node_memory_report() -> dict:
    """This Mac's memory as it reports it to a peer: ``headroom_bytes``,
    the free working set the governor and the gates read, and
    ``wired_bytes``, the bytes this process holds wired. Each is None when
    MLX's counters cannot be read. The one builder of a node's report;
    called on a listener's threads, which run no split model, so the
    headroom is this Mac's own. It rides every FORWARD reply, so it never
    clears MLX's cache: under the wired cap, where the headroom counts
    that cache as used, the landed peer bytes it may hold read as free
    (:func:`landed_in_cache`)."""
    from gmlx.gen.prefill_decay import headroom_bytes, own_wired_bytes
    from gmlx.serve.capacity import cap_applies

    def whole(v):
        return None if v is None else int(v)
    head = headroom_bytes()
    if head is not None and cap_applies():
        head += landed_in_cache()
    return {"headroom_bytes": whole(head), "wired_bytes": whole(own_wired_bytes())}


def bind_thread(split) -> None:
    """Bind ``split`` to the calling thread: its :func:`floor` counts that
    split's followers until the binding is given back (:func:`bound`)."""
    _tl.split = weakref.ref(split)


@contextlib.contextmanager
def bound(split):
    """Bind ``split`` to the calling thread for the block, and give back
    what was bound before in a finally, the block raising or not. A split
    model's forward and its prefill sizing run so. None binds nothing."""
    if split is None:
        yield
        return
    prev = getattr(_tl, "split", None)
    bind_thread(split)
    try:
        yield
    finally:
        _tl.split = prev


def bound_split():
    """The split model bound to this thread (its forward or its prefill
    sizing runs here), or None. A split that has closed is left out by the
    hooks."""
    ref = getattr(_tl, "split", None)
    split = ref() if ref is not None else None
    return split


def _peer_snap_bytes(split) -> dict:
    snap_fn = getattr(split, "peer_snapshot_bytes", None)
    return snap_fn() if callable(snap_fn) else {}


def floor(local):
    """``local``, this Mac's headroom, or while a split model is bound to
    this thread the least of it and each follower's last reported
    headroom plus its reported evictable peer snapshot bytes. None stays
    None."""
    _tl.local = local
    if local is None:
        return None
    split = bound_split()
    if split is None or split.closed:
        return local
    snap_by_peer = _peer_snap_bytes(split)
    peers = [
        h + max(0, int(snap_by_peer.get(name, 0)))
        for name, h in split.peer_headrooms()
        if h is not None
    ]
    return min([local, *peers]) if peers else local


def split_of(model):
    """The split installed on ``model``, or on the model a language-model
    wrapper holds, or None."""
    for _ in range(4):
        if model is None:
            return None
        split = getattr(model, "_gmlx_split", None)
        if split is not None:
            return split
        inner = getattr(model, "_model", None)
        model = inner if inner is not None else getattr(model, "language_model", None)
    return None


def split_admission(model, kv_bytes: float, transient: float, head: float, *,
                    width: int | None = None, tokens: int | None = None,
                    live_rows: int = 0, live_depth: int | None = None):
    """This Mac's headroom for an admission, and the follower of a split
    model with the least room left: ``(head, follower)``. ``head`` is the
    one :func:`floor` last read on this thread, this Mac's own. When the
    split carries per-layer KV costs and ``(width, tokens)`` are given, each
    follower is priced directly from its own layers' KV costs at
    ``(width, tokens)`` minus its live ``hop.live_bytes`` (excluding peer APC
    snapshots); otherwise each follower is priced at its plan KV share of
    ``kv_bytes``. Plus
    ``transient``; ``follower`` is ``(projected, headroom, node, kv)`` of
    the one whose headroom (including its reported evictable peer snapshot
    bytes) less its price is least, or None."""
    split = split_of(model)
    if split is None or split.closed:
        return head, None
    local = getattr(_tl, "local", None)
    if local is None:
        local = head
    best = None
    snap_by_peer = _peer_snap_bytes(split)
    peer_costs_fn = getattr(split, "peer_kv_costs", None)
    peer_costs = (peer_costs_fn()
                  if width is not None and tokens is not None and callable(peer_costs_fn)
                  else None)
    if peer_costs is not None:
        from gmlx.cache.kv_append import grid_capacity
        from gmlx.serve.mem_preflight import FixedRows, StepTokens
        from gmlx.serve.memory import _STEP_BLOCK

        def _peer_span(win, n_toks: int) -> int:
            if isinstance(win, FixedRows):
                return int(win) if n_toks > 0 else 0
            if isinstance(win, StepTokens):
                step = int(win)
                return -(-max(int(n_toks), 1) // step) * step if n_toks > 0 else 0
            if n_toks <= 0:
                return 0
            if win is None:
                return grid_capacity(n_toks, _STEP_BLOCK)
            cap = -(-max(int(n_toks), 1) // _STEP_BLOCK) * _STEP_BLOCK
            w_cap = -(-max(int(win), 1) // _STEP_BLOCK) * _STEP_BLOCK
            return min(cap, w_cap)

        for name, entries, live_kv, h in peer_costs:
            if h is None:
                continue
            eff_h = h + max(0, int(snap_by_peer.get(name, 0)))
            per_row = sum(float(bpt) * _peer_span(win, tokens)
                          for win, bpt in entries)
            total = width * per_row
            if live_rows > 0:
                if live_depth is not None:
                    live_per_row = sum(
                        float(bpt) * _peer_span(win, live_depth)
                        for win, bpt in entries
                    )
                    already = min(float(live_kv), live_rows * live_per_row)
                else:
                    already = min(float(live_kv), live_rows * per_row)
            else:
                already = 0.0
            kv = max(0.0, total - already)
            has_attn = any(not isinstance(win, FixedRows) for win, _ in entries)
            mine = kv + (transient if has_attn else 0.0)
            if best is None or eff_h - mine < best[1] - best[0]:
                best = (mine, eff_h, name, kv)
        return local, best
    for name, share, h in split.peer_shares():
        if h is None:
            continue
        eff_h = h + max(0, int(snap_by_peer.get(name, 0)))
        kv = kv_bytes * share
        mine = kv + transient
        if best is None or eff_h - mine < best[1] - best[0]:
            best = (mine, eff_h, name, kv)
    return local, best


# ``owner`` of the pending queries: the bytes of every take, whoever it was
# made for.
ANY = object()


class Shed:
    """The consumer one shed of the governor's books its takes of peer
    bytes to. ``weights`` adds up the zero-copy weight bytes of the
    segments taken for it, as the pool takes them: what their teardowns
    take out of the weight estimate, which MLX's active bytes never held."""

    __slots__ = ("weights",)

    def __init__(self) -> None:
        self.weights = 0

    def __repr__(self) -> str:
        return f"governor shed ({self.weights / 1e9:.2f} GB of weights)"


class SnapshotStore(Protocol):
    """The prefix-cache snapshots this Mac holds for its peers."""

    def nbytes(self) -> int:
        """The bytes held, pending ones aside."""

    def pending(self, owner=ANY) -> int:
        """The bytes of snapshots freed for ``owner`` and not yet back."""

    def evict(self, want: int, owner=None) -> tuple[int, int]:
        """Free snapshots oldest first until ``want`` bytes are covered,
        for ``owner``: ``(freed now, newly pending)``."""


# The snapshot store the segment hosts install; None until one does, and the
# snapshots then count 0.
_snapshots: SnapshotStore | None = None


def set_snapshot_store(store: SnapshotStore | None) -> None:
    """Install the store of the snapshots held here for peers, or None.
    The segment hosting installs its own (``gmlx.cluster.host.Hosting``)."""
    global _snapshots
    _snapshots = store


def snapshot_store() -> SnapshotStore | None:
    """The store installed, or None."""
    return _snapshots


def _pool():
    """The server's residency pool when it can host segments, else None."""
    pkg = sys.modules.get("gmlx._vendor.mlx_vlm.server")
    pool = getattr(pkg, "_kq_residency_pool", None) if pkg else None
    return pool if hasattr(pool, "shed_segments") else None


def peer_reclaimable_bytes() -> int:
    """Peer snapshots plus the idle segments on this Mac."""
    try:
        store, pool = _snapshots, _pool()
        return ((int(store.nbytes()) if store is not None else 0)
                + (int(pool.idle_segment_bytes()) if pool is not None else 0))
    except Exception:
        _log.warning("peer bytes unreadable; counting none", exc_info=True)
        return 0


def idle_segment_owner_keys() -> list:
    """Owner keys of sheddable idle peer segments, empty without hosting."""
    pool = _pool()
    if pool is None or not hasattr(pool, "idle_segment_owner_keys"):
        return []
    try:
        return list(pool.idle_segment_owner_keys())
    except Exception:
        return []


def idle_segment_model_ids() -> list[int]:
    """Model ``id()`` keys of sheddable idle peer segments, empty without
    hosting."""
    pool = _pool()
    if pool is None or not hasattr(pool, "idle_segment_model_ids"):
        return []
    try:
        return list(pool.idle_segment_model_ids())
    except Exception:
        return []


def idle_segment_untracked_bytes() -> int:
    """Zero-copy weight bytes held exclusively by sheddable idle peer
    segments, 0 with no cluster hosting."""
    pool = _pool()
    if pool is None or not hasattr(pool, "idle_segment_untracked_bytes"):
        return 0
    try:
        return int(pool.idle_segment_untracked_bytes())
    except Exception:
        return 0


def idle_segment_resident_bytes() -> int:
    """Resident weight bytes in ``prefill_decay._RESIDENT`` held exclusively
    by sheddable idle peer segments, 0 with no cluster hosting."""
    pool = _pool()
    if pool is None or not hasattr(pool, "idle_segment_resident_bytes"):
        return 0
    try:
        return int(pool.idle_segment_resident_bytes())
    except Exception:
        return 0


def peer_pending_bytes(owner=ANY) -> int:
    """Peer bytes freed for ``owner`` and not yet back: segments still
    tearing down, and snapshots the store has not let go of yet. A
    snapshot whose drop has waited past the pool's drain limit counts as
    used again. ``ANY`` counts every take."""
    try:
        store, pool = _snapshots, _pool()
        return ((int(store.pending(owner)) if store is not None else 0)
                + (int(pool.shed_pending_bytes(owner)) if pool is not None
                   else 0))
    except Exception:
        _log.warning("pending peer bytes unreadable; counting none",
                     exc_info=True)
        return 0


def peer_shed_figures(owners) -> list[tuple[int, int]]:
    """For each of ``owners``, each a :class:`Shed`, ``(pending, landed)``:
    its peer bytes not yet back, as :func:`peer_pending_bytes` counts
    them, and the zero-copy weights of the segments taken for it whose
    teardown landed. One read of the pool's takes: a take landing while
    it runs counts in one of the two, never in neither."""
    owners = list(owners)
    try:
        store, pool = _snapshots, _pool()
        figs = (pool.shed_figures(owners) if pool is not None
                else [(0, 0)] * len(owners))
        if store is not None and getattr(store, "pool", None) is not pool:
            figs = [(p + int(store.pending(o)), n)
                    for (p, n), o in zip(figs, owners)]
        return [(int(p), int(n)) for p, n in figs]
    except Exception:
        _log.warning("pending peer bytes unreadable; counting none",
                     exc_info=True)
        return [(0, 0)] * len(owners)


def evict_peer_bytes(want: int, owner=None) -> tuple[int, int]:
    """Free ``want`` bytes of peer bytes for ``owner``: snapshots oldest
    first, then whole idle segments, least recently used first, only for
    what the snapshots cannot cover. ``(freed now, newly pending)``; a
    segment's bytes are pending until its teardown ends, and count only
    for ``owner`` meanwhile (:func:`peer_pending_bytes`)."""
    want = int(want)
    if want <= 0:
        return 0, 0
    freed = pending = 0
    try:
        store = _snapshots
        if store is not None:
            freed, pending = (int(n) for n in store.evict(want, owner))
        rest = want - freed - pending
        pool = _pool()
        if rest > 0 and pool is not None:
            pending += int(pool.shed_segments(rest, owner))
    except Exception:
        _log.warning("peer bytes eviction failed after %.2f GB",
                     (freed + pending) / 1e9, exc_info=True)
    return freed, pending


# Landings of this Mac's own takes, and whether MLX's buffer cache may hold
# buffers of one that landed since the last clear.
_LANDED_LOCK = threading.Lock()
_landings = 0
_dirty = False
# The bytes of the takes that landed since the last clear.
_landed_bytes = 0


def note_landed(nbytes: int = 0, *, cached: bool = True,
                reset: bool = True) -> None:
    """A take of this Mac's own of ``nbytes`` landed: its bytes are back,
    and its buffers may sit in MLX's buffer cache. A teardown that cleared
    that cache itself (``cached`` False) moves the landings counter and,
    when ``reset`` is true, resets the dirty cache count. Teardown paths
    whose ``_drop()`` already called :func:`note_cache_cleared` pass
    ``reset=False`` so they do not wipe concurrent snapshot drops that
    landed after the clear."""
    global _landings, _dirty, _landed_bytes
    with _LANDED_LOCK:
        _landings += 1
        if cached:
            _dirty = True
            next_bytes = _landed_bytes + max(0, int(nbytes))
            try:
                import mlx.core as mx

                cap = int(mx.get_cache_memory())
                if cap >= 0:
                    next_bytes = min(next_bytes, cap)
            except Exception:  # noqa: BLE001, S110 - best-effort cap
                pass
            _landed_bytes = next_bytes
        elif reset:
            _dirty = False
            _landed_bytes = 0


def note_cache_cleared() -> None:
    """Record that MLX's buffer cache was cleared directly, resetting the
    dirty landed-bytes estimate."""
    global _dirty, _landed_bytes
    with _LANDED_LOCK:
        _dirty = False
        _landed_bytes = 0


def landed_in_cache() -> int:
    """The bytes of the takes that landed since the last clear, as far as
    MLX's buffer cache holds that many: what a read of the headroom under
    the wired cap that must not clear counts as free. 0 when nothing
    landed. A read of the memory not wired takes :func:`landed_wired`."""
    if not _dirty:
        return 0
    try:
        import mlx.core as mx

        cached = int(mx.get_cache_memory())
    except Exception:  # noqa: BLE001 - no counter: nothing counted
        return 0
    return max(0, min(_landed_bytes, cached))


def landed_wired() -> int:
    """:func:`landed_in_cache` while MLX's wired limit is raised, where
    the buffers of its cache read as wired to the kernel; else 0, where
    they read as unwired already. What a read of the memory not wired
    that must not clear counts as free."""
    from gmlx.stream.wired_limit import wired_limit_raised

    if not _dirty or not wired_limit_raised():
        return 0
    return landed_in_cache()


def peer_landings() -> int:
    """How many takes of this Mac's own have landed; it moves at each."""
    return _landings


# Held while one measure clears MLX's buffer cache for a landing.
_CLEAR_LOCK = threading.Lock()


def clear_if_dirty(applies=None) -> bool:
    """Clear MLX's buffer cache once, before a measure reads memory that
    counts it as used, when a take of this Mac's own landed since the
    last clear: under the wired cap (``applies``, ``capacity.cap_applies``),
    or always, with None, for a check of the memory not wired. Called with
    no pool lock held. One measure makes the clear, and one that comes
    while it runs waits for it, under a lock of its own, so neither reads
    the landed buffers as used. True when this call cleared."""
    global _dirty, _landed_bytes
    if not _dirty and not _CLEAR_LOCK.locked():
        return False
    if applies is not None and not applies():
        return False
    with _CLEAR_LOCK:
        with _LANDED_LOCK:
            was, _dirty = _dirty, False
            _landed_bytes = 0
        if was:
            try:
                import mlx.core as mx

                mx.clear_cache()
            except Exception:  # noqa: S110 - cache release is advisory
                pass
    return was
