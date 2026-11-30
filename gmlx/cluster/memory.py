"""Memory across the Macs of a split model, and the bytes this Mac holds
for its peers.

A split model's engine thread runs on the memory of every Mac that holds
its layers. Each forward a follower runs answers with that Mac's report
(:func:`node_memory_report`), and the coordinator keeps the last one of
each follower. Two hooks read them, and neither changes a number without
a split:

- ``gmlx.gen.prefill_decay.headroom_bytes`` returns :func:`floor` of its
  local figure: on the engine thread of a split model, the least of it and
  the followers' headrooms; on every other thread, the local figure.
- ``gmlx.serve.memory.project_admission`` passes its projection through
  :func:`worst_node`, which prices each follower's share of the new KV
  against that follower's headroom and returns the Mac with the least
  room left.

Peer bytes are the prefix-cache snapshots held here for the segments other
Macs placed on this Mac, and those segments while they are idle. The
governor frees them before this Mac's own caches, by bytes: snapshots oldest
first, then a whole idle segment, least recently used first, only when the
snapshots cannot cover the need. A segment taken this way leaves the pool at
once and tears down on a thread of its own; its bytes are pending until that
teardown ends, and count as freed meanwhile.

With no segment hosted here and no snapshot store installed, each function
returns 0 and frees nothing, so the governor's numbers are what they are
without a cluster.
"""
from __future__ import annotations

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
    headroom is this Mac's own."""
    from gmlx.gen.prefill_decay import headroom_bytes, own_wired_bytes

    def whole(v):
        return None if v is None else int(v)
    return {"headroom_bytes": whole(headroom_bytes()), "wired_bytes": whole(own_wired_bytes())}


def bind_thread(split) -> None:
    """The calling thread runs ``split``'s engine: its :func:`floor`
    counts that split's followers from now on."""
    _tl.split = weakref.ref(split)


def bound_split():
    """The split model whose engine runs on this thread, or None. A split
    that has closed is left out by the hooks."""
    ref = getattr(_tl, "split", None)
    split = ref() if ref is not None else None
    return split


def floor(local):
    """``local``, this Mac's headroom, or on the engine thread of a split
    model the least of it and each follower's last reported headroom.
    None stays None."""
    _tl.local = local
    if local is None:
        return None
    split = bound_split()
    if split is None or split.closed:
        return local
    peers = [h for _name, h in split.peer_headrooms() if h is not None]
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


def worst_node(model, kv_bytes: float, transient: float, projected: float, head: float):
    """The admission projection of the Mac with the least room left:
    ``(projected, headroom, node)``, node None for this Mac. For a split
    model each follower that has reported is priced at its share of
    ``kv_bytes``, this Mac's new KV, by the plan's KV bytes of each range,
    plus ``transient``; this Mac keeps ``projected`` against its own
    headroom, the one :func:`floor` last read on this thread. Without a
    split it returns ``(projected, head, None)``."""
    split = split_of(model)
    if split is None or split.closed:
        return projected, head, None
    local = getattr(_tl, "local", None)
    if local is None:
        local = head
    best = (projected, local, None)
    for name, share, h in split.peer_shares():
        if h is None:
            continue
        mine = kv_bytes * share + transient
        if h - mine < best[1] - best[0]:
            best = (mine, h, name)
    return best


class SnapshotStore(Protocol):
    """The prefix-cache snapshots this Mac holds for its peers."""

    def nbytes(self) -> int:
        """The bytes held, pending ones aside."""

    def pending(self) -> int:
        """The bytes of snapshots freed and not yet back."""

    def evict(self, want: int) -> tuple[int, int]:
        """Free snapshots oldest first until ``want`` bytes are covered:
        ``(freed now, newly pending)``."""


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


def peer_pending_bytes() -> int:
    """Peer bytes freed and not yet back: segments still tearing down, and
    snapshots the store has not let go of yet."""
    try:
        store, pool = _snapshots, _pool()
        return ((int(store.pending()) if store is not None else 0)
                + (int(pool.shed_segment_bytes()) if pool is not None
                   else 0))
    except Exception:
        _log.warning("pending peer bytes unreadable; counting none",
                     exc_info=True)
        return 0


def evict_peer_bytes(want: int) -> tuple[int, int]:
    """Free ``want`` bytes of peer bytes: snapshots oldest first, then whole
    idle segments, least recently used first, only for what the snapshots
    cannot cover. ``(freed now, newly pending)``; a segment's bytes are
    pending until its teardown ends."""
    want = int(want)
    if want <= 0:
        return 0, 0
    freed = pending = 0
    try:
        store = _snapshots
        if store is not None:
            freed, pending = (int(n) for n in store.evict(want))
        rest = want - freed - pending
        pool = _pool()
        if rest > 0 and pool is not None:
            pending += int(pool.shed_segments(rest))
    except Exception:
        _log.warning("peer bytes eviction failed after %.2f GB",
                     (freed + pending) / 1e9, exc_info=True)
    return freed, pending
