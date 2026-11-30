"""The bytes this Mac holds for its peers, as its memory governor frees them.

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
from typing import Protocol

_log = logging.getLogger(__name__)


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
