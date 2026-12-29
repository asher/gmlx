"""Cache reclaim registry, eviction accounting, and cluster peer memory.

Owns:
- The cache eviction registry (APC, decode arena, decode snapshots,
  speculative prefix cache) and the unified reclaimable participant
  registry for all evictable cache families (anchors, sidecars, prefix
  caches, held tables, peer snapshots/segments, audio row caches).
- Peer snapshot / idle-segment byte shedding, dirty landed-buffer tracking,
  and split-model headroom / admission floor helpers.

No top-level ``mlx.core`` import: lightweight commands and cluster protocol
modules can import this module without initializing Metal.
"""

from __future__ import annotations

import contextlib
import logging
import sys
import threading
import weakref
from typing import Any, Callable, Protocol

_log = logging.getLogger(__name__)

# ---- Cache eviction registry and accounting ---------------------------------

_REG_LOCK = threading.RLock()

# Legacy governor registrants: name -> (bytes_fn, evict_fn). Values may be dead
# weakref-bound callables; a registrant that raises is dropped. Readers skip a
# name gone since their snapshot: another model's teardown can unregister while
# a tick is inside a registrant.
_REG: dict = {}

# Unified reclaimable participants for every evictable cache family:
# name -> (kind, bytes_fn, evict_bytes_fn) where evict_bytes_fn(want: int) -> int.
_PARTICIPANTS: dict[str, tuple[str, Callable, Callable]] = {}

# kind -> [evictions_total, evicted_bytes_total] for /v1/metrics owner rows.
_EVICTED: dict[str, list[int]] = {}

_APC_REFS: dict = {}           # registry name -> weakref of the manager
_ARENA_REFS: dict = {}         # registry name -> weakref of the feeder
_SPEC_PREFIX_REFS: dict = {}   # registry name -> weakref of the cache
_KVPOOL_REFS: dict = {}        # registry name -> weakref of the PagePool
_SNAPS_NAME = "decode_snaps"


def _record_eviction(kind: str, nbytes: float) -> None:
    if nbytes <= 0:
        return
    with _REG_LOCK:
        rec = _EVICTED.setdefault(kind, [0, 0])
        rec[0] += 1
        rec[1] += int(nbytes)


def evicted_by_kind() -> dict[str, tuple[int, int]]:
    """Return kind -> (evictions_total, evicted_bytes_total)."""
    with _REG_LOCK:
        return {k: (v[0], v[1]) for k, v in _EVICTED.items()}


def registered_holders(kind: str) -> list:
    """Live holders registered under ``apc``, ``arena``, ``spec_prefix``, or ``kvpool``."""
    with _REG_LOCK:
        refs = {
            "apc": _APC_REFS,
            "arena": _ARENA_REFS,
            "spec_prefix": _SPEC_PREFIX_REFS,
            "kvpool": _KVPOOL_REFS,
        }.get(kind, {})
        snap = list(refs.values())
    return [h for h in (r() for r in snap) if h is not None]


def register_kvpool(pool) -> str:
    """Register a PagePool under ``kvpool:<id>`` with direct byte-targeted
    ``(freed_now, pending)`` eviction."""
    name = f"kvpool:{id(pool)}"
    _register_weak(_KVPOOL_REFS, name, pool)
    ref = _KVPOOL_REFS.get(name)
    if ref is not None and hasattr(pool, "evict_bytes_result"):
        def _bytes() -> int:
            h = ref()
            return h.governor_bytes() if h is not None else 0

        def _evict_res(want: int) -> tuple[int, int]:
            h = ref()
            if h is None or int(want) <= 0:
                return 0, 0
            f, p = h.evict_bytes_result(int(want))
            return int(f or 0), int(p or 0)

        with _REG_LOCK:
            _PARTICIPANTS[name] = ("kvpool", _bytes, _evict_res)
    return name


def unregister_kvpool(pool) -> None:
    name = f"kvpool:{id(pool)}"
    with _REG_LOCK:
        _KVPOOL_REFS.pop(name, None)
        unregister_cache(name)


def register_reclaimable(
    kind: str, name: str, bytes_fn: Callable, evict_fn: Callable
) -> None:
    """Register an evictable cache family participant under ``(kind, name)``.

    ``evict_fn(want: int) -> tuple[int, int]`` evicts or schedules reclaim up
    to ``want`` bytes and returns ``(freed_now, pending)``.
    """
    with _REG_LOCK:
        _PARTICIPANTS[name] = (kind, bytes_fn, evict_fn)


def unregister_reclaimable(name: str) -> None:
    """Remove a reclaimable participant by name."""
    with _REG_LOCK:
        _PARTICIPANTS.pop(name, None)


def reclaimables(kind: str | None = None) -> list[tuple[str, str, Callable, Callable]]:
    """Return registered ``(name, kind, bytes_fn, evict_fn)`` entries."""
    with _REG_LOCK:
        items = list(_PARTICIPANTS.items())
    out = []
    for name, (k, bfn, efn) in items:
        if kind is None or k == kind:
            out.append((name, k, bfn, efn))
    return out


def register_cache(name: str, bytes_fn: Callable, evict_fn: Callable) -> None:
    """Register a reclaimable cache for governor eviction."""
    kind = name.split(":", 1)[0]

    def _evict_bytes(want: int) -> tuple[int, int]:
        want_i = int(want)
        if want_i <= 0:
            return 0, 0
        have = float(bytes_fn() or 0)
        frac = 1.0 if have <= 0 else min(1.0, want_i / have)
        return int(evict_fn(frac) or 0), 0

    with _REG_LOCK:
        _REG[name] = (bytes_fn, evict_fn)
        _PARTICIPANTS[name] = (kind, bytes_fn, _evict_bytes)


def unregister_cache(name: str) -> None:
    with _REG_LOCK:
        _REG.pop(name, None)
        _PARTICIPANTS.pop(name, None)


def _register_weak(refs: dict, name: str, holder) -> bool:
    """Register ``holder``'s governor_bytes and governor_evict under
    ``name`` through a weak reference, kept in ``refs``. Idempotent for a
    live holder; a dead one at the same address is replaced. Returns True
    when a new registration was installed."""
    with _REG_LOCK:
        live = refs.get(name)
        if name in _REG and live is not None and live() is holder:
            return False
        ref = weakref.ref(holder)
        refs[name] = ref

        def _bytes():
            h = ref()
            return h.governor_bytes() if h is not None else 0

        def _evict(fraction):
            h = ref()
            return h.governor_evict(fraction) if h is not None else 0

        register_cache(name, _bytes, _evict)
        # Prefer direct byte-targeted evict_bytes(want) on _PARTICIPANTS when available.
        if hasattr(holder, "evict_bytes"):
            kind = name.split(":", 1)[0]

            def _evict_direct(want: int) -> tuple[int, int]:
                h = ref()
                if h is None or int(want) <= 0:
                    return 0, 0
                return int(h.evict_bytes(int(want)) or 0), 0

            _PARTICIPANTS[name] = (kind, _bytes, _evict_direct)
        return True


def _apc_name(mgr) -> str:
    return f"apc:{id(mgr)}"


def _maybe_register_apc(gen) -> None:
    """Self-register the serve APC manager the first time a governed
    tick sees it: each model's own, so the pool of a model loaded after a
    swap, or beside another, gives way too. The model's teardown
    unregisters it (``unregister_apc``)."""
    mgr = getattr(gen, "apc_manager", None)
    if mgr is None or not hasattr(mgr, "governor_bytes"):
        return
    name = _apc_name(mgr)
    anc_key = f"anchors:{id(mgr)}"
    side_key = f"sidecars:{id(mgr)}"
    added = _register_weak(_APC_REFS, name, mgr)
    with _REG_LOCK:
        if not added and anc_key in _PARTICIPANTS and side_key in _PARTICIPANTS:
            return
        ref = _APC_REFS.get(name)
        if ref is None or ref() is not mgr:
            return

        def _side_bytes(which: str) -> int:
            h = ref()
            if h is None:
                return 0
            from gmlx.cache.snapshot import side_index_bytes

            lock = getattr(h, "lock", None)
            if lock is not None:
                with lock:
                    side_b, anc_b = side_index_bytes(h)
            else:
                side_b, anc_b = side_index_bytes(h)
            return anc_b if which == "anchors" else side_b

        def _side_evict(which: str, want: int) -> tuple[int, int]:
            h = ref()
            if h is None:
                return 0, 0
            from gmlx.cache.snapshot import evict_side_index_bytes

            return int(evict_side_index_bytes(h, which, int(want))), 0

        _PARTICIPANTS[anc_key] = (
            "anchors",
            lambda: _side_bytes("anchors"),
            lambda want: _side_evict("anchors", want),
        )
        _PARTICIPANTS[side_key] = (
            "sidecars",
            lambda: _side_bytes("sidecars"),
            lambda want: _side_evict("sidecars", want),
        )


def unregister_apc(mgr) -> None:
    name = _apc_name(mgr)
    unregister_cache(name)
    unregister_reclaimable(f"anchors:{id(mgr)}")
    unregister_reclaimable(f"sidecars:{id(mgr)}")
    with _REG_LOCK:
        _APC_REFS.pop(name, None)


def _arena_name(feeder) -> str:
    return f"arena:{id(feeder)}"


def _maybe_register_arena(gen) -> None:
    """Self-register a streaming model's decode arena the first time a
    governed tick sees it. The arena is MLX-tracked and the largest
    reclaimable block on an over-RAM model; shrinking it costs decode
    speed, where a shed costs a request."""
    model = getattr(gen, "model", None)
    if model is None:
        return
    try:
        from gmlx.stream.installs import streaming_owner

        feeder = getattr(streaming_owner(model), "_kq_decode_feeder", None)
    except Exception:
        return
    if feeder is None or not hasattr(feeder, "governor_evict"):
        return
    _register_weak(_ARENA_REFS, _arena_name(feeder), feeder)


def unregister_arena(feeder) -> None:
    name = _arena_name(feeder)
    unregister_cache(name)
    with _REG_LOCK:
        _ARENA_REFS.pop(name, None)


def _maybe_register_snaps() -> None:
    """Register the decode snapshot rings of every live request, which
    a ckpt model's rows fill while they decode: one registrant for all
    models, holding nothing once no request runs."""
    with _REG_LOCK:
        if _SNAPS_NAME in _REG:
            return
    from gmlx.cache.snapshot import (
        evict_snapshot_rings,
        evict_snapshot_rings_bytes,
        snapshot_ring_bytes,
    )

    register_cache(_SNAPS_NAME, snapshot_ring_bytes, evict_snapshot_rings)
    register_reclaimable(
        _SNAPS_NAME,
        _SNAPS_NAME,
        snapshot_ring_bytes,
        lambda want: (int(evict_snapshot_rings_bytes(int(want))), 0),
    )


def _spec_prefix_name(cache) -> str:
    return f"spec_prefix:{id(cache)}"


def register_spec_prefix(cache) -> None:
    """Register a drafter's prefix layer (``SpecPrefixCache``, its
    whole-prompt snapshots and hiddens) when it comes up, so orange, red,
    the kernel floor and the admit-ceiling handoff evict it, least
    recently used first. Idempotent; a dead cache at the same address is
    replaced."""
    _register_weak(_SPEC_PREFIX_REFS, _spec_prefix_name(cache), cache)


def unregister_spec_prefix(cache) -> None:
    name = _spec_prefix_name(cache)
    unregister_cache(name)
    with _REG_LOCK:
        _SPEC_PREFIX_REFS.pop(name, None)


def unregister_spec_prefix_of(model) -> None:
    """Unregister the drafter's prefix layer of a model at its teardown.
    It rides the generator's model, the language model on the serve
    path."""
    for holder in (model, getattr(model, "language_model", None)):
        cache = getattr(holder, "_spec_prefix_cache", None)
        if cache is not None:
            unregister_spec_prefix(cache)


def spec_prefix_of(gen):
    """The drafter's prefix layer on the generator's model, or None."""
    model = getattr(gen, "model", None)
    for holder in (model, getattr(model, "language_model", None)):
        cache = getattr(holder, "_spec_prefix_cache", None)
        if cache is not None:
            return cache
    return None


# ---- Cluster / split memory and peer byte shedding --------------------------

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
    from gmlx.memory.ceiling import cap_applies, headroom_bytes, own_wired_bytes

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


def floor(local):
    """``local``, this Mac's headroom, or while a split model is bound to
    this thread the least of it and each follower's last reported
    headroom. None stays None."""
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


def split_admission(
    model,
    kv_bytes: float,
    transient: float,
    head: float,
    *,
    width: int | None = None,
    tokens: int | None = None,
    live_rows: int = 0,
    live_depth: int | None = None,
):
    """This Mac's headroom for an admission, and the follower of a split
    model with the least room left: ``(head, follower)``. ``head`` is the
    one :func:`floor` last read on this thread, this Mac's own. When the
    split carries per-layer KV costs and ``(width, tokens)`` are given, each
    follower is priced directly from its own layers' KV costs at
    ``(width, tokens)`` minus its live ``hop.live_bytes`` (excluding peer APC
    snapshots); otherwise each follower is priced at its plan KV share of
    ``kv_bytes``. Plus ``transient``; ``follower`` is
    ``(projected, headroom, node, kv)`` of the one whose headroom (including
    its reported evictable peer snapshot bytes) less its price is least, or
    None."""
    split = split_of(model)
    if split is None or split.closed:
        return head, None
    local = getattr(_tl, "local", None)
    if local is None:
        local = head
    best = None
    snap_fn = getattr(split, "peer_snapshot_bytes", None)
    snap_by_peer = snap_fn() if callable(snap_fn) else {}
    peer_costs_fn = getattr(split, "peer_kv_costs", None)
    peer_costs = (
        peer_costs_fn()
        if width is not None and tokens is not None and callable(peer_costs_fn)
        else None
    )
    if peer_costs is not None:
        from gmlx.cache.kv_append import grid_capacity
        from gmlx.serve.mem_preflight import FixedRows, StepTokens

        step_block = 256

        def _peer_span(win, n_toks: int) -> int:
            if isinstance(win, FixedRows):
                return int(win) if n_toks > 0 else 0
            if isinstance(win, StepTokens):
                step = int(win)
                return -(-max(int(n_toks), 1) // step) * step if n_toks > 0 else 0
            if n_toks <= 0:
                return 0
            if win is None:
                return grid_capacity(n_toks, step_block)
            cap = -(-max(int(n_toks), 1) // step_block) * step_block
            w_cap = -(-max(int(win), 1) // step_block) * step_block
            return min(cap, w_cap)

        for name, entries, live_kv, h in peer_costs:
            if h is None:
                continue
            eff_h = h + max(0, int(snap_by_peer.get(name, 0)))
            per_row = sum(
                float(bpt) * _peer_span(win, tokens) for win, bpt in entries
            )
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


def _peer_snap_bytes() -> int:
    s = _snapshots
    return int(s.nbytes()) if s is not None else 0


def _peer_snap_evict_bytes(want: int) -> tuple[int, int]:
    s = _snapshots
    if s is None or int(want) <= 0:
        return 0, 0
    freed, pending = s.evict(int(want), None)
    return int(freed), int(pending)


def _peer_seg_bytes() -> int:
    p = _pool()
    return int(p.idle_segment_bytes()) if p is not None else 0


def _peer_seg_evict_bytes(want: int) -> tuple[int, int]:
    p = _pool()
    if p is None or int(want) <= 0:
        return 0, 0
    return 0, int(p.shed_segments(int(want), None))


def set_snapshot_store(store: SnapshotStore | None) -> None:
    """Install the store of the snapshots held here for peers, or None.
    The segment hosting installs its own (``gmlx.cluster.host.Hosting``)."""
    global _snapshots
    _snapshots = store
    if store is not None:
        register_reclaimable(
            "peer_snapshots",
            "peer_snapshots",
            _peer_snap_bytes,
            _peer_snap_evict_bytes,
        )
        register_reclaimable(
            "peer_segments",
            "peer_segments",
            _peer_seg_bytes,
            _peer_seg_evict_bytes,
        )
    else:
        unregister_reclaimable("peer_snapshots")
        unregister_reclaimable("peer_segments")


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
        return (int(store.nbytes()) if store is not None else 0) + (
            int(pool.idle_segment_bytes()) if pool is not None else 0
        )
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
        return (int(store.pending(owner)) if store is not None else 0) + (
            int(pool.shed_pending_bytes(owner)) if pool is not None else 0
        )
    except Exception:
        _log.warning(
            "pending peer bytes unreadable; counting none", exc_info=True
        )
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
        figs = (
            pool.shed_figures(owners)
            if pool is not None
            else [(0, 0)] * len(owners)
        )
        if store is not None and getattr(store, "pool", None) is not pool:
            figs = [
                (p + int(store.pending(o)), n)
                for (p, n), o in zip(figs, owners)
            ]
        return [(int(p), int(n)) for p, n in figs]
    except Exception:
        _log.warning(
            "pending peer bytes unreadable; counting none", exc_info=True
        )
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
        _log.warning(
            "peer bytes eviction failed after %.2f GB",
            (freed + pending) / 1e9,
            exc_info=True,
        )
    return freed, pending


# Landings of this Mac's own takes, and whether MLX's buffer cache may hold
# buffers of one that landed since the last clear.
_LANDED_LOCK = threading.Lock()
_landings = 0
_dirty = False
# The bytes of the takes that landed since the last clear.
_landed_bytes = 0


def note_landed(
    nbytes: int = 0, *, cached: bool = True, reset: bool = True
) -> None:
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
    from gmlx.memory.limits import wired_limit_raised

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
    last clear: under the wired cap (``applies``, ``ceiling.cap_applies``),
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
                from gmlx.gen import deferred_clear as _dc

                mx.clear_cache()
                _dc.settled()
            except Exception:  # noqa: S110 - cache release is advisory
                pass
    return was


# ---- Unified reclaim executor and metrics -----------------------------------

STEP_A_CACHE_CAP_BYTES = 2 * (1 << 30)
STEP_A_CLEAN_RELEASE_STEPS = 8
_STEP_A_CAP_KEY = "reclaim_step_a"

_RECLAIM_STATS = {
    "step_a_runs_total": 0,
    "step_a_freed_bytes_total": 0,
    "step_b_runs_total": 0,
    "step_c_runs_total": 0,
    "step_c_freed_bytes_total": 0,
    "step_d_runs_total": 0,
    "step_d_freed_bytes_total": 0,
    "step_e_runs_total": 0,
    "solo_failures_total": 0,
}

_PEER_RECLAIM_STATS = {
    "requests_total": 0,
    "freed_bytes_total": 0,
    "failures_total": 0,
    "served_total": 0,
    "served_freed_bytes_total": 0,
}

_STEP_A_CAP_HELD = False
_STEP_A_CLEAN_STREAK = 0


def reclaim_stats() -> dict[str, int]:
    with _REG_LOCK:
        return {k: int(v) for k, v in _RECLAIM_STATS.items()}


def peer_reclaim_stats() -> dict[str, int]:
    with _REG_LOCK:
        return {k: int(v) for k, v in _PEER_RECLAIM_STATS.items()}


def reset_reclaim_stats() -> None:
    global _STEP_A_CAP_HELD, _STEP_A_CLEAN_STREAK
    with _REG_LOCK:
        for k in _RECLAIM_STATS:
            _RECLAIM_STATS[k] = 0
        for k in _PEER_RECLAIM_STATS:
            _PEER_RECLAIM_STATS[k] = 0
        _STEP_A_CAP_HELD = False
        _STEP_A_CLEAN_STREAK = 0


def note_step_b() -> None:
    with _REG_LOCK:
        _RECLAIM_STATS["step_b_runs_total"] += 1


def note_step_e() -> None:
    with _REG_LOCK:
        _RECLAIM_STATS["step_e_runs_total"] += 1


def note_solo_failure() -> None:
    with _REG_LOCK:
        _RECLAIM_STATS["solo_failures_total"] += 1


def note_peer_reclaim_request(freed: int, *, failed: bool = False) -> None:
    with _REG_LOCK:
        _PEER_RECLAIM_STATS["requests_total"] += 1
        if failed:
            _PEER_RECLAIM_STATS["failures_total"] += 1
        elif freed > 0:
            _PEER_RECLAIM_STATS["freed_bytes_total"] += int(freed)


def note_peer_reclaim_served(freed: int) -> None:
    with _REG_LOCK:
        _PEER_RECLAIM_STATS["served_total"] += 1
        if freed > 0:
            _PEER_RECLAIM_STATS["served_freed_bytes_total"] += int(freed)


def arm_step_a_cache_cap() -> None:
    """Hold MLX buffer cache limit at 2 GiB while Step a pressure is active."""
    global _STEP_A_CAP_HELD, _STEP_A_CLEAN_STREAK
    with _REG_LOCK:
        _STEP_A_CLEAN_STREAK = 0
        if _STEP_A_CAP_HELD:
            return
        try:
            from . import limits as _limits

            _limits.hold_cache_limit(
                _STEP_A_CAP_KEY,
                STEP_A_CACHE_CAP_BYTES,
                how="lower",
                holder="reclaim_step_a",
            )
            _STEP_A_CAP_HELD = True
        except Exception:
            _STEP_A_CAP_HELD = False


def release_step_a_cache_cap() -> None:
    """Release the temporary Step a 2 GiB buffer-cache cap hold."""
    global _STEP_A_CAP_HELD, _STEP_A_CLEAN_STREAK
    with _REG_LOCK:
        _STEP_A_CLEAN_STREAK = 0
        if not _STEP_A_CAP_HELD:
            return
        _STEP_A_CAP_HELD = False
        try:
            from . import limits as _limits

            _limits.release_cache_limit(_STEP_A_CAP_KEY)
        except Exception:
            _log.debug("reclaim: Step a cache cap release failed", exc_info=True)


def note_clean_step() -> None:
    """Count consecutive clean steps and release the Step a cache cap after 8."""
    global _STEP_A_CLEAN_STREAK
    with _REG_LOCK:
        if _STEP_A_CAP_HELD:
            _STEP_A_CLEAN_STREAK += 1
            if _STEP_A_CLEAN_STREAK >= STEP_A_CLEAN_RELEASE_STEPS:
                release_step_a_cache_cap()


def _clear_mlx_cache_measured() -> int:
    """Clear MLX's buffer cache and return approximate bytes released."""
    try:
        import mlx.core as mx

        before = int(mx.get_cache_memory())
        mx.clear_cache()
        note_cache_cleared()
        after = int(mx.get_cache_memory())
        return max(0, before - after)
    except Exception:
        return 0


def _call_evict(efn: Callable, want: int) -> tuple[int, int]:
    res = efn(int(want))
    if isinstance(res, tuple) and len(res) == 2:
        return int(res[0] or 0), int(res[1] or 0)
    return int(res or 0), 0


def _evict_kinds(kinds: tuple[str, ...], want: int) -> tuple[int, int]:
    """Evict shortfall ``want`` across ``kinds`` in exact priority order."""
    want_i = max(0, int(want))
    if want_i <= 0:
        return 0, 0
    freed = 0
    pending = 0
    for kind in kinds:
        rem = want_i - (freed + pending)
        if rem <= 0:
            break
        for name, _k, _bfn, efn in reclaimables(kind):
            with _REG_LOCK:
                if name not in _PARTICIPANTS:
                    continue
            rem = want_i - (freed + pending)
            if rem <= 0:
                break
            try:
                f, p = _call_evict(efn, rem)
            except Exception:
                _log.warning(
                    "[memory] reclaim participant %r failed; unregistering",
                    name,
                    exc_info=True,
                )
                unregister_reclaimable(name)
                continue
            if f > 0:
                _record_eviction(kind, f)
                freed += f
            if p > 0:
                _record_eviction(kind, p)
                pending += p
    return freed, pending


def run_step_a(
    want_bytes: int,
    *,
    include_arena: bool = True,
    include_peer_snapshots: bool = True,
    set_cache_cap: bool = False,
    clear_mlx_cache: bool = True,
) -> tuple[int, int]:
    """Step a (cheap): MLX buffer cache + 2 GiB cap, peer snapshots,
    audio rows, decode arena above floor (engine thread only)."""
    want = max(0, int(want_bytes))
    freed = _clear_mlx_cache_measured() if clear_mlx_cache else 0
    if set_cache_cap:
        arm_step_a_cache_cap()
    pending = 0
    if freed < want:
        if include_peer_snapshots and _snapshots is not None:
            with _REG_LOCK:
                if "peer_snapshots" not in _PARTICIPANTS:
                    _PARTICIPANTS["peer_snapshots"] = (
                        "peer_snapshots",
                        _peer_snap_bytes,
                        _peer_snap_evict_bytes,
                    )
        kinds_list: list[str] = []
        if include_peer_snapshots:
            kinds_list.append("peer_snapshots")
        kinds_list.append("audio_rows")
        if include_arena:
            kinds_list.append("arena")
        f, p = _evict_kinds(tuple(kinds_list), want - freed)
        freed += f
        pending += p
        if f > 0:
            # Flush newly freed MLX arrays back to the OS without double-counting
            # their bytes on top of f.
            _clear_mlx_cache_measured()
    with _REG_LOCK:
        _RECLAIM_STATS["step_a_runs_total"] += 1
        _RECLAIM_STATS["step_a_freed_bytes_total"] += int(freed + pending)
    return freed, pending


def run_step_c(
    want_bytes: int,
    *,
    exclude_entry: Any = None,
    wait_tables: bool = True,
) -> tuple[int, int]:
    """Step c (slow to rebuild): non-pinned held tables and idle peer
    segments (never pinned tables: memory and never ``exclude_entry``)."""
    want = max(0, int(want_bytes))
    freed = 0
    pending = 0
    if want > 0:
        from gmlx.stream.table_hold import (
            Held,
            await_dropping,
            dropping,
            reclaim_held_tables,
            reclaimable_bytes as _tables_reclaimable,
        )

        held_snap = Held()
        held_before = int(_tables_reclaimable())
        drop_before = int(dropping())
        if held_before > 0:
            freed_inline = int(
                reclaim_held_tables(min(want, held_before), wait=False)
            )
            if held_snap.nbytes > 0:
                # Real table holders: Held tracks exactly the tables not yet
                # asked before this call, isolating concurrent drop_before exits.
                freed_now = max(freed_inline, int(held_snap.freed()))
                scheduled = int(held_snap.dropping())
            else:
                drop_after = int(dropping())
                held_after = int(_tables_reclaimable())
                scheduled = max(0, drop_after - drop_before)
                dropped_fast = max(
                    0, (held_before - held_after) - freed_inline - scheduled
                )
                freed_now = freed_inline + dropped_fast
            drop_after = int(dropping())
            if freed_now > 0:
                freed += freed_now
                _record_eviction("table_hold", freed_now)
            if scheduled > 0:
                if wait_tables:
                    dropped = int(await_dropping())
                    if held_snap.nbytes > 0:
                        # Measure strictly from held_snap so concurrent
                        # drop_before teardowns are never double-counted.
                        freed_total = max(freed_now, int(held_snap.freed()))
                        extra_freed = max(0, freed_total - freed_now)
                        still_mine = int(held_snap.dropping())
                        if extra_freed > 0:
                            freed += extra_freed
                            _record_eviction("table_hold", extra_freed)
                        if still_mine > 0:
                            pending += still_mine
                            _record_eviction("table_hold", still_mine)
                    else:
                        still_dropping = int(dropping())
                        if dropped > 0:
                            freed += dropped
                            _record_eviction("table_hold", dropped)
                        if still_dropping > 0:
                            pending += still_dropping
                            _record_eviction("table_hold", still_dropping)
                else:
                    pending += scheduled
                    _record_eviction("table_hold", scheduled)
            elif drop_after > 0:
                if wait_tables:
                    dropped = int(await_dropping())
                    still_dropping = int(dropping())
                    if dropped > 0:
                        freed += dropped
                    if still_dropping > 0:
                        pending += still_dropping
                else:
                    pending += drop_after
        elif drop_before > 0:
            if wait_tables:
                dropped = int(await_dropping())
                still_dropping = int(dropping())
                if dropped > 0:
                    freed += dropped
                if still_dropping > 0:
                    pending += still_dropping
            else:
                pending += drop_before
        rem = want - (freed + pending)
        if rem > 0:
            pool = _pool()
            if pool is not None:
                shed = Shed()
                try:
                    # Exclude caller's own segment entry if the pool supports it.
                    if exclude_entry is not None and hasattr(
                        pool, "shed_segments_excluding"
                    ):
                        seg_p = int(
                            pool.shed_segments_excluding(
                                rem, exclude_entry, owner=shed
                            )
                        )
                    else:
                        seg_p = int(pool.shed_segments(rem, shed))
                except Exception:
                    seg_p = 0
                if seg_p > 0:
                    _record_eviction("peer_segments", seg_p)
                    pending += seg_p
        if freed > 0:
            _clear_mlx_cache_measured()
    with _REG_LOCK:
        _RECLAIM_STATS["step_c_runs_total"] += 1
        _RECLAIM_STATS["step_c_freed_bytes_total"] += int(freed + pending)
    return freed, pending


def _accepts_kwarg(fn: Any, kw: str) -> bool:
    """True if ``fn`` explicitly accepts keyword argument ``kw`` (or ``**kwargs``)."""
    import inspect

    try:
        sig = inspect.signature(fn)
    except (TypeError, ValueError):
        return False
    p = sig.parameters.get(kw)
    if p is not None and p.kind in (
        inspect.Parameter.POSITIONAL_OR_KEYWORD,
        inspect.Parameter.KEYWORD_ONLY,
    ):
        return True
    return any(
        param.kind == inspect.Parameter.VAR_KEYWORD
        for param in sig.parameters.values()
    )


def _evict_apc_tier(method: str, want: int) -> int:
    """Evict a specific APC tier across live registered APC managers."""
    rem = max(0, int(want))
    if rem <= 0:
        return 0
    freed = 0
    for mgr in registered_holders("apc"):
        if rem <= 0:
            break
        fn = getattr(mgr, method, None)
        if fn is None:
            continue
        # Skip paged-only APC managers when every paged entry is trapped in
        # live extents (os_evictable_bytes == 0). In a mixed manager that still
        # holds dense reclaimable bytes alongside trapped paged entries, evict
        # only the dense entries so trapped paged blocks are never unpinned for
        # 0 freed OS bytes.
        kv_pool = getattr(mgr, "kv_pool", None)
        allow_paged = True
        evictable_pools: set[int] | None = None
        if kv_pool is not None:
            from gmlx.cache.page_pool import iter_pools

            rec_fn = getattr(mgr, "reclaimable_bytes", None)
            pools = iter_pools(kv_pool)
            if pools:
                evictable_pools = {
                    id(p)
                    for p in pools
                    if callable(getattr(p, "os_evictable_bytes", None))
                    and int(p.os_evictable_bytes() or 0) > 0
                }
                if not evictable_pools:
                    allow_paged = False
                    if callable(rec_fn) and int(rec_fn() or 0) == 0:
                        continue
        try:
            if not allow_paged:
                got = (
                    int(fn(rem, include_paged=False) or 0)
                    if _accepts_kwarg(fn, "include_paged")
                    else 0
                )
            elif evictable_pools is not None:
                if _accepts_kwarg(fn, "evictable_pools"):
                    got = int(
                        fn(rem, include_paged=True, evictable_pools=evictable_pools)
                        or 0
                    )
                else:
                    got = (
                        int(fn(rem) or 0)
                        if len(evictable_pools) == len(pools)
                        else 0
                    )
            else:
                got = int(fn(rem) or 0)
        except Exception:
            _log.warning(
                "[memory] APC %s failed; skipping manager",
                method,
                exc_info=True,
            )
            continue
        if got > 0:
            _record_eviction("apc", got)
            freed += got
            rem -= got
    return freed


def _evict_spec_prefix_tier(want: int) -> tuple[int, int]:
    """Evict L0 SpecPrefixCache entries, scoping paged spans to pools with
    ``os_evictable_bytes() > 0`` so trapped extents are never wiped, then
    fall back to any non-holder ``spec_prefix`` participants."""
    rem = max(0, int(want))
    if rem <= 0:
        return 0, 0
    live_pools = registered_holders("kvpool")
    evictable_pools: set[int] | None = None
    allow_paged = True
    if live_pools:
        evictable_pools = {
            id(p)
            for p in live_pools
            if callable(getattr(p, "os_evictable_bytes", None))
            and int(p.os_evictable_bytes() or 0) > 0
        }
        if not evictable_pools:
            allow_paged = False
    with _REG_LOCK:
        holder_items = [
            (name, h)
            for name, ref in _SPEC_PREFIX_REFS.items()
            if (h := ref()) is not None
            and callable(getattr(h, "evict_bytes", None))
        ]
    handled_names = {name for name, _ in holder_items}
    freed = 0
    pending = 0
    for _name, sc in holder_items:
        left = rem - (freed + pending)
        if left <= 0:
            break
        ev_fn = getattr(sc, "evict_bytes", None)
        if not callable(ev_fn):
            continue
        try:
            if not allow_paged:
                gb_fn = getattr(sc, "governor_bytes", None)
                if callable(gb_fn) and int(gb_fn() or 0) == 0:
                    continue
                got = (
                    int(ev_fn(left, include_paged=False) or 0)
                    if _accepts_kwarg(ev_fn, "include_paged")
                    else 0
                )
            elif evictable_pools is not None:
                if _accepts_kwarg(ev_fn, "evictable_pools"):
                    got = int(
                        ev_fn(
                            left,
                            include_paged=True,
                            evictable_pools=evictable_pools,
                        )
                        or 0
                    )
                else:
                    got = (
                        int(ev_fn(left) or 0)
                        if len(evictable_pools) == len(live_pools)
                        else 0
                    )
            else:
                got = int(ev_fn(left) or 0)
        except Exception:
            _log.warning(
                "[memory] spec_prefix evict_bytes failed; skipping cache",
                exc_info=True,
            )
            continue
        if got > 0:
            _record_eviction("spec_prefix", got)
            freed += got
    for name, _k, _bfn, efn in reclaimables("spec_prefix"):
        if name in handled_names:
            continue
        with _REG_LOCK:
            if name not in _PARTICIPANTS:
                continue
        left = rem - (freed + pending)
        if left <= 0:
            break
        try:
            f, p = _call_evict(efn, left)
        except Exception:
            _log.warning(
                "[memory] reclaim participant %r failed; unregistering",
                name,
                exc_info=True,
            )
            unregister_reclaimable(name)
            continue
        if f > 0:
            _record_eviction("spec_prefix", f)
            freed += f
        if p > 0:
            _record_eviction("spec_prefix", p)
            pending += p
    return freed, pending


def _evict_fallback_apc_participants(want: int) -> tuple[int, int]:
    """Evict non-tiered ``apc`` participants (e.g. test fakes without split methods)."""
    rem = max(0, int(want))
    if rem <= 0:
        return 0, 0
    with _REG_LOCK:
        tiered_names = {
            name
            for name, ref in _APC_REFS.items()
            if (h := ref()) is not None and hasattr(h, "evict_idle_blocks_bytes")
        }
    freed = 0
    pending = 0
    for name, _k, _bfn, efn in reclaimables("apc"):
        if name in tiered_names:
            continue
        with _REG_LOCK:
            if name not in _PARTICIPANTS:
                continue
        left = rem - (freed + pending)
        if left <= 0:
            break
        try:
            f, p = _call_evict(efn, left)
        except Exception:
            _log.warning(
                "[memory] reclaim participant %r failed; unregistering",
                name,
                exc_info=True,
            )
            unregister_reclaimable(name)
            continue
        if f > 0:
            _record_eviction("apc", f)
            freed += f
        if p > 0:
            _record_eviction("apc", p)
            pending += p
    return freed, pending


def run_step_d(
    want_bytes: int,
    *,
    pool_pending_out: dict[int, int] | None = None,
) -> tuple[int, int]:
    """Step d (costly to rebuild): non-evicting PagePool reclaim (soft tails,
    idle dedup, empty extents) first, then local prompt caches in coldest-
    first order: APC idle blocks -> decode_snaps -> APC exact clones ->
    sidecars -> spec_prefix -> anchors -> APC ckpt records -> kvpool."""
    want = max(0, int(want_bytes))
    freed = 0
    pending = 0
    # Cumulative off-thread pending drop bytes already credited per PagePool
    # within this run_step_d call so inter-tier flushes never double-count.
    pool_pending: dict[int, int] = {}

    def _rem() -> int:
        return max(0, want - (freed + pending))

    def _credit_pool(pool, ff: int, fp: int) -> None:
        nonlocal freed, pending
        if ff > 0:
            _record_eviction("kvpool", ff)
            freed += ff
        pid = id(pool)
        prev_p = pool_pending.get(pid, 0)
        delta_p = max(0, fp - prev_p)
        if delta_p > 0:
            pool_pending[pid] = fp
            _record_eviction("kvpool", delta_p)
            pending += delta_p

    # Reclaim retired soft tails, dedup idle pages, and drop empty extents
    # BEFORE evicting any APC or L0 cache entry.
    for pool in registered_holders("kvpool"):
        if _rem() <= 0:
            break
        res_fn = getattr(pool, "reclaim_non_evicting_result", None)
        fn = getattr(pool, "reclaim_non_evicting_bytes", None)
        if res_fn is None and fn is None:
            continue
        try:
            if res_fn is not None:
                got_f, got_p = res_fn(_rem())
                got_f, got_p = int(got_f or 0), int(got_p or 0)
            else:
                got_f, got_p = int(fn(_rem()) or 0), 0  # type: ignore[misc]
        except Exception:
            _log.warning(
                "[memory] kvpool non-evicting reclaim failed; skipping",
                exc_info=True,
            )
            continue
        _credit_pool(pool, got_f, got_p)

    def _flush_kvpools() -> None:
        for pool in registered_holders("kvpool"):
            has_work = getattr(pool, "has_flushable_work", None)
            if callable(has_work) and not has_work():
                continue
            flush_res = getattr(pool, "flush_reclaimed_extents_result", None)
            flush_fn = getattr(pool, "flush_reclaimed_extents", None)
            if not callable(flush_res) and not callable(flush_fn):
                continue
            try:
                if callable(flush_res):
                    ff, fp = flush_res()
                    ff, fp = int(ff or 0), int(fp or 0)
                else:
                    ff, fp = int(flush_fn() or 0), 0  # type: ignore[misc]
            except Exception:
                _log.debug("[memory] kvpool flush_reclaimed_extents failed", exc_info=True)
                continue
            _credit_pool(pool, ff, fp)

    if _rem() > 0:
        freed += _evict_apc_tier("evict_idle_blocks_bytes", _rem())
        _flush_kvpools()
    if _rem() > 0:
        f, p = _evict_fallback_apc_participants(_rem())
        freed += f
        pending += p
    if _rem() > 0:
        f, p = _evict_kinds(("decode_snaps",), _rem())
        freed += f
        pending += p
        _flush_kvpools()
    if _rem() > 0:
        freed += _evict_apc_tier("evict_exact_bytes", _rem())
        _flush_kvpools()
    if _rem() > 0:
        f, p = _evict_kinds(("sidecars",), _rem())
        freed += f
        pending += p
    if _rem() > 0:
        f, p = _evict_spec_prefix_tier(_rem())
        freed += f
        pending += p
        _flush_kvpools()
    if _rem() > 0:
        f, p = _evict_kinds(("anchors",), _rem())
        freed += f
        pending += p
        _flush_kvpools()
    if _rem() > 0:
        freed += _evict_apc_tier("evict_ckpt_bytes", _rem())
        _flush_kvpools()
    if _rem() > 0:
        # Target cumulative pending + remaining bytes on live PagePools so
        # off-thread pools do not double-count previously credited pending bytes.
        live_pools = registered_holders("kvpool")
        if live_pools:
            for pool in live_pools:
                if _rem() <= 0:
                    break
                ev_res = getattr(pool, "evict_bytes_result", None)
                ev_fn = getattr(pool, "evict_bytes", None)
                if not callable(ev_res) and not callable(ev_fn):
                    continue
                target = _rem() + pool_pending.get(id(pool), 0)
                try:
                    if callable(ev_res):
                        ff, fp = ev_res(target)
                        ff, fp = int(ff or 0), int(fp or 0)
                    else:
                        ff, fp = int(ev_fn(target) or 0), 0  # type: ignore[misc]
                except Exception:
                    _log.warning(
                        "[memory] kvpool evict failed; skipping",
                        exc_info=True,
                    )
                    continue
                _credit_pool(pool, ff, fp)
                _flush_kvpools()
        else:
            f, p = _evict_kinds(("kvpool",), _rem())
            freed += f
            pending += p
    if pool_pending_out is not None:
        pool_pending_out.update(pool_pending)
    if freed > 0:
        _clear_mlx_cache_measured()
    with _REG_LOCK:
        _RECLAIM_STATS["step_d_runs_total"] += 1
        _RECLAIM_STATS["step_d_freed_bytes_total"] += int(freed + pending)
    return freed, pending
