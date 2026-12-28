"""Report-only inventory of who holds memory, for /v1/metrics.

Every read is a host counter or attribute sum. Nothing syncs the device,
nothing touches a running batch, and nothing blocks on a cache lock held
during a store (_unblocked).
"""

from __future__ import annotations

import logging
import sys

from . import ceiling as _ceiling
from . import kernel as _kernel
from . import limits as _limits

_log = logging.getLogger(__name__)

# Owner rows counted inside mx.get_active_memory(). Buffer cache, held
# tables, and peer segments are reported separately so they do not skew
# mlx_unowned_bytes.
_IN_ACTIVE = (
    "weights",
    "live_kv",
    "kv_pool",
    "prompt_cache",
    "prompt_anchors",
    "drafter_prefix",
    "drafter_sidecars",
    "decode_snapshots",
    "decode_arena",
    "prefill_ring",
    "media_adapters",
    "media_caches",
    "audio_rows",
    "peer_snapshots",
)

_KIND = {
    "kv_pool": "kvpool",
    "prompt_cache": "apc",
    "prompt_anchors": "anchors",
    "drafter_prefix": "spec_prefix",
    "drafter_sidecars": "sidecars",
    "decode_snapshots": "decode_snaps",
    "decode_arena": "arena",
    "peer_snapshots": "peer_snapshots",
    "peer_segments": "peer_segments",
    "held_tables": "table_hold",
    "audio_rows": "audio_rows",
}

_LAST = "_kq_metrics_bytes"
_LAST_SIDE = "_kq_metrics_side_bytes"


def machine_view() -> dict | None:
    """Whole-Mac kernel memory counters and outside-wired cross-check."""
    snap = _kernel.snapshot()
    unwired = _kernel.unwired_bytes()
    if snap is None and unwired is None:
        return None
    out: dict[str, int | None] = {
        "wired_bytes": None,
        "unwired_bytes": None if unwired is None else int(unwired),
        "compressor_bytes": None,
        "file_backed_bytes": None,
        "outside_wired_bytes": None,
    }
    if snap is not None:
        out["wired_bytes"] = int(snap["wired"])
        out["compressor_bytes"] = int(snap["compressor"])
        out["file_backed_bytes"] = int(snap["filebacked"])
        own = _ceiling.own_wired_bytes()
        if own is not None:
            out["outside_wired_bytes"] = int(max(0.0, snap["wired"] - own))
    return out


def _total(holders, read) -> int | None:
    """Sum read(h) across holders, returning None when holders is empty."""
    total: int | None = None
    for h in holders:
        try:
            total = (total or 0) + int(read(h) or 0)
        except Exception:
            _log.debug("owner row: a holder could not be read", exc_info=True)
    return total


def _unblocked(cache, read=None, slot: str = _LAST):
    """Read cache bytes without waiting on a lock held by an in-flight store."""
    lock = getattr(cache, "lock", None) or getattr(cache, "_lock", None)
    if lock is None or lock.acquire(blocking=False):
        try:
            got = int(cache.governor_bytes()) if read is None else read(cache)
            setattr(cache, slot, got)
            return got
        finally:
            if lock is not None:
                lock.release()
    return getattr(cache, slot, None)


def _cached(holders) -> int | None:
    total = 0
    for cache in holders:
        try:
            nbytes = _unblocked(cache)
        except Exception:
            _log.debug("owner row: a cache could not be read", exc_info=True)
            continue
        if nbytes is None:
            return None
        total += nbytes
    return total


def _side_rows(pools, snaps, known: bool) -> tuple[tuple, tuple]:
    """Return ((anchors_bytes, anchors_room), (sidecars_bytes, sidecars_room))."""
    if snaps is None:
        return (0, None), (0, None)
    held: list[int | None] = [0, 0] if known else [None, None]
    for cache in pools if known else ():
        try:
            got = _unblocked(cache, snaps.side_index_bytes, _LAST_SIDE)
        except Exception:
            _log.debug(
                "owner row: a cache's side indexes could not be read",
                exc_info=True,
            )
            continue
        if got is None:
            held = [None, None]
            break
        held = [int(held[0] or 0) + int(got[1]), int(held[1] or 0) + int(got[0])]

    def room(attr: str, what: str) -> int | None:
        return _total(
            [c for c in pools if getattr(c, attr, None) is not None],
            lambda c: snaps.side_budget(c, what),
        )

    return (
        (held[0], room("_kq_anchor_cache", "anchor")),
        (held[1], room("_kq_sidecar_cache", "sidecar")),
    )


def _media_rows() -> tuple[tuple[int, int | None], tuple[int, int | None]]:
    """Return ((adapters_bytes, None), (caches_bytes, caches_room))."""
    pkg = sys.modules.get("gmlx._vendor.mlx_vlm.server")
    figures = getattr(getattr(pkg, "_kq_residency_pool", None), "figures", None)
    adapters = caches = 0
    room: int | None = None
    seen: set[int] = set()
    for entry in getattr(figures, "entries", ()):
        served = getattr(entry, "pipeline", None)
        read = getattr(served, "cache_figures", None)
        if read is None or id(served) in seen:
            continue
        seen.add(id(served))
        try:
            held, cached, bound = read()
        except Exception:
            _log.debug(
                "owner row: a media entry could not be read", exc_info=True
            )
            continue
        adapters += int(held)
        caches += int(cached)
        room = (room or 0) + int(bound)
    service = sys.modules.get("gmlx.serve.image_service")
    if service is not None and hasattr(service, "run_state_bytes"):
        try:
            caches += int(service.run_state_bytes())
        except Exception:
            _log.debug(
                "owner row: step runs could not be read", exc_info=True
            )
    return (adapters, None), (caches, room)


def _audio_row() -> tuple[int, int | None]:
    mod = sys.modules.get("gmlx.serve.patches.native_audio")
    if mod is None or not hasattr(mod, "cache_figures"):
        return 0, None
    try:
        return mod.cache_figures()
    except Exception:
        _log.debug("owner row: audio rows could not be read", exc_info=True)
        return 0, None


def _cluster_rows() -> tuple[tuple[int, None], tuple[int, None]]:
    """Return ((peer_snapshots_bytes, None), (peer_segments_bytes, None))."""
    from . import reclaim as _reclaim

    snaps_b = 0
    segs_b = 0
    try:
        store = _reclaim.snapshot_store()
        if store is not None:
            snaps_b = int(store.nbytes())
    except Exception:
        _log.debug("owner row: peer snapshots could not be read", exc_info=True)
    try:
        pool = _reclaim._pool()
        if pool is not None and hasattr(pool, "idle_segment_bytes"):
            segs_b = int(pool.idle_segment_bytes())
    except Exception:
        _log.debug("owner row: peer segments could not be read", exc_info=True)
    return (snaps_b, None), (segs_b, None)


def _held_tables_row() -> tuple[int, None]:
    mod = sys.modules.get("gmlx.stream.table_hold")
    if mod is None:
        return 0, None
    try:
        return int(mod.reclaimable_bytes()), None
    except Exception:
        _log.debug("owner row: held tables could not be read", exc_info=True)
        return 0, None


def _kvpool_row(kv_pools) -> tuple[int, int | None]:
    """Resident slab bytes and deduplicated peer-group idle budget across PagePools."""
    if not kv_pools:
        return 0, None
    slab_total = 0
    room_total = 0
    seen_groups: set[int] = set()
    for p in kv_pools:
        try:
            slab_total += max(0, int(p.slab_bytes() or 0))
            gid = id(getattr(p, "_lock", p))
            if gid not in seen_groups:
                seen_groups.add(gid)
                ib = getattr(p, "idle_budget_bytes", None)
                if callable(ib):
                    room_total += max(0, int(ib() or 0))
        except Exception:
            _log.debug("owner row: kvpool could not be read", exc_info=True)
    return slab_total, room_total if seen_groups else None


def _held() -> dict[str, tuple[int | float | None, int | None]]:
    import mlx.core as mx

    from . import policy as _policy
    from . import reclaim as _reclaim
    from gmlx.stream.installs import live_arenas, live_rings

    pools = _reclaim.registered_holders("apc")
    kv_pools = _reclaim.registered_holders("kvpool")
    layers = _reclaim.registered_holders("spec_prefix")
    arenas = live_arenas()
    rings = live_rings()
    media_adapters, media_caches = _media_rows()
    peer_snapshots, peer_segments = _cluster_rows()
    known = _policy.governor_enabled()
    snaps = sys.modules.get("gmlx.cache.snapshot")
    anchors, sidecars = _side_rows(pools, snaps, known)
    return {
        "weights": (_ceiling.tracked_weight_bytes(), None),
        "live_kv": (_policy.live_kv_bytes(), None),
        "kv_pool": _kvpool_row(kv_pools),
        "prompt_cache": (
            _cached(pools) if known else None,
            _total(pools, lambda m: m.memory_max_bytes),
        ),
        "prompt_anchors": anchors,
        "drafter_prefix": (
            _cached(layers) if known else None,
            _total(layers, lambda c: c._max_bytes),
        ),
        "drafter_sidecars": sidecars,
        "decode_snapshots": (
            0 if snaps is None else snaps.snapshot_ring_bytes(),
            None,
        ),
        "decode_arena": (
            _total(arenas, lambda f: f.arena_bytes) or 0,
            _total(arenas, lambda f: getattr(f, "nominal_bytes", f.arena_bytes)),
        ),
        "prefill_ring": (
            _total(rings, lambda f: f.held_bytes()[0]) or 0,
            _total(rings, lambda f: f.held_bytes()[1]),
        ),
        "media_adapters": media_adapters,
        "media_caches": media_caches,
        "audio_rows": _audio_row(),
        "peer_snapshots": peer_snapshots,
        "peer_segments": peer_segments,
        "held_tables": _held_tables_row(),
        "buffer_cache": (mx.get_cache_memory(), _limits.cache_limit()),
    }


def owners_view() -> tuple[list[dict], int | None]:
    """Return (owner_rows, mlx_unowned_bytes_or_None)."""
    import mlx.core as mx

    from . import reclaim as _reclaim

    evicted = _reclaim.evicted_by_kind()
    rows: list[dict] = []
    for owner, (nbytes, room) in _held().items():
        kind = _KIND.get(owner)
        gave = evicted.get(kind, (0, 0)) if kind else (0, 0)
        rows.append(
            {
                "owner": owner,
                "bytes": None if nbytes is None else int(nbytes),
                "room_bytes": None if room is None else int(room),
                "evictable": kind is not None,
                "evictions_total": int(gave[0]),
                "evicted_bytes_total": int(gave[1]),
            }
        )
    owned = [r["bytes"] for r in rows if r["owner"] in _IN_ACTIVE]
    if any(b is None for b in owned):
        return rows, None
    return rows, int(mx.get_active_memory()) - sum(int(b) for b in owned)
