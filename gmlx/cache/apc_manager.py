"""gmlx-owned APC manager: a subclass of mlx-vlm's APCManager plus its builder.

Ownership posture: gmlx behavior lands as subclass overrides here, never as
method assignments on the upstream class. The server's manager is constructed
by the load bridge (``server_bridge_vlm.load_model_resources``) from the same
env vars ``apc.from_env`` reads. ``from_env`` itself stays unpatched and
unused for gmlx-served loads. The residency build window pins
``APC_ENABLED=0`` around the stock load (after capturing the effective value
into ``GMLX_APC_ENABLED``), so the stock call returns ``None`` and never
builds a manager to discard.

Override rule: an override may wrap, pre/post-process, or replace an
inherited method outright. Three overrides mirror a stock body instead:

* ``_store_kv_blocks_copy`` mirrors the stock store, because the chunked
  eval sits mid-loop where no wrapper reaches it. It came from the retired
  ``install_apc_batched_store_eval`` method patch. It also carries the
  ckpt-store policy (``_ckpt_disk``: suppress layer-major, optionally
  memory-only) and hashes each block under the image salt at its end
  (``block_chain``).
* ``lookup_prefix`` mirrors the stock memory walk and
  ``lookup_prefix_disk_cache`` the stock disk restore. A prompt with
  images takes them, and they walk ``block_chain`` as the store does.

A mirrored body would call for vendoring the upstream file. APC moves into
owned code with the generate loop and spec decode in the engine step after
0.5, so nothing is vendored now. Until then the seam pins on the stock
store and both lookups report any upstream change to the bodies they
mirror.
"""

from __future__ import annotations

import logging
import os
import time
from contextlib import contextmanager
from pathlib import Path
from typing import Any

from gmlx._vendor.mlx_vlm import apc as _apc
from gmlx._vendor.mlx_vlm.apc_storage import KVBlockHandle

from gmlx.envflags import env_int
from gmlx.upstream.patching import wrapped_with

from .media_salt import MediaSalt, salt_at, salt_windows

_log = logging.getLogger(__name__)


def block_chain(
    token_ids,
    extra_hash,
    n_blocks: int,
    block_size: int,
    *,
    start_offset: int = 0,
):
    """``(chunk, hash)`` of each of the first ``n_blocks`` blocks of
    ``token_ids`` in the stock hash chain. Block ``i`` hashes under the
    salt of the prefix that ends at its end (``salt_at``), so it keys on
    the images that start before that end and on no later image. A plain
    salt keys every block alike, as the stock chain does.

    When ``start_offset > 0`` (KVarN sealed records past ``sink_cap``),
    the leading prefix ``token_ids[:start_offset]`` is mixed into the seed
    under ``salt_at(extra_hash, start_offset)`` and each subsequent block
    samples ``salt_at`` at its true absolute token end.
    """
    parent = _apc.SEED_PARENT_HASH
    off = int(start_offset)
    if off > 0:
        lead = tuple(int(t) for t in token_ids[:off])
        parent = _apc._hash_tokens(parent, lead, salt_at(extra_hash, off))
    for i in range(n_blocks):
        end = off + (i + 1) * block_size
        chunk = tuple(int(t) for t in token_ids[end - block_size:end])
        parent = _apc._hash_tokens(parent, chunk, salt_at(extra_hash, end))
        yield chunk, parent

# Private upstream helpers the store override needs, resolved once. None means
# the pinned mlx-vlm drifted: the override falls back to the stock store (the
# cache still works, slower) and warns once.
_HELPERS = None
_HELPERS_FAILED = False


def _store_helpers():
    global _HELPERS, _HELPERS_FAILED
    if _HELPERS is not None or _HELPERS_FAILED:
        return _HELPERS
    try:
        _HELPERS = {
            "clone_lm": _apc._clone_layer_major_kv_cache_for_apc,
            "seq_hash": _apc._sequence_hash,
            "entry_cls": _apc.APCExactCacheEntry,
            "seed_parent": _apc.SEED_PARENT_HASH,
            "hash_tokens": _apc._hash_tokens,
            "disk_block_cls": _apc._DiskLayerMajorBlock,
            "nbytes": _apc._cache_nbytes,
        }
    except AttributeError as e:
        _HELPERS_FAILED = True
        print(f"[apc] prompt-cache fast path not installed ({e}); the cache "
              "still works, slower. Reinstall the pinned mlx-vlm "
              "(pip install mlx-vlm==0.7.3)")
    return _HELPERS


def _iter_cache_leaves(items):
    """Yield leaf cache / span entries, unwrapping any nested CacheList."""
    stack = list(reversed(items or ()))
    while stack:
        node = stack.pop()
        subs = getattr(node, "caches", None)
        if isinstance(subs, (list, tuple)):
            stack.extend(reversed(subs))
            continue
        yield node


def _release_exact_entry(entry) -> None:
    """Release any PageSpan / LayerPageSpan held by an exact-tier entry."""
    if entry is None:
        return
    pc = getattr(entry, "prompt_cache", None)
    if not pc:
        return
    for item in _iter_cache_leaves(pc):
        rel = getattr(item, "release", None)
        if callable(rel):
            try:
                rel()
            except Exception:
                _log.debug("exact entry span release failed", exc_info=True)


def _exact_entry_is_paged(entry) -> bool:
    pc = getattr(entry, "prompt_cache", None)
    if not pc:
        return False
    from .page_pool import KVarNPageSpan, LayerPageSpan

    return any(
        isinstance(item, (LayerPageSpan, KVarNPageSpan))
        for item in _iter_cache_leaves(pc)
    )


class GmlxAPCManager(_apc.APCManager):
    """APCManager with the per-block store eval batched into chunks.

    The stock store loop deep-copies each 16-token block's K/V slices and
    evaluates them one block at a time: ~0.4-0.5 ms of dispatch/sync per
    block regardless of data size, which compounds to ~1 s of synchronous
    prefill-thread stall for a 32k-token store on a 27B model. The copies
    are pure materialization (nothing in the loop consumes their values), so
    they can be evaluated in chunks: same data volume, ~30x fewer syncs.

    ``_store_kv_blocks_copy`` mirrors the stock store with the eval hoisted
    into ``GMLX_APC_STORE_EVAL_CHUNK``-block batches (default 32; <=0 means
    a single eval before return), plus the ckpt-store policy and the
    per-block image salt the module docstring lists. All evals still
    complete before the method returns, preserving the stock guarantee that
    block tensors are decoupled from the caller's cache before
    ``mx.clear_cache`` can release it. If the private helpers it references
    drift upstream, the override defers to the stock store instead.
    """

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        # A thread that waits for this lock between its passes drops its
        # own tables a reclaim asked for meanwhile: a room making that
        # waits for a drop under it never waits on the dropping worker.
        from gmlx.stream.table_hold import ServingLock

        self.lock = ServingLock()
        # The stock checkpoint defaults changed to a 1-token guard plus a
        # checkpoint every 2048 tokens. gmlx keeps the 16-token guard and
        # schedules intermediate checkpoints in its own ckpt tier, so
        # both stay at their prior values unless set explicitly.
        if not (os.environ.get("APC_CHECKPOINT_GUARD_TOKENS")
                or os.environ.get("APC_EXACT_PREFIX_GUARD_TOKENS")):
            self.exact_cache_guard_tokens = 16
        if not os.environ.get("APC_CHECKPOINT_INTERVAL_TOKENS"):
            self.checkpoint_interval_tokens = 0
        # What each store created, by engine tick and owner, so a command
        # buffer failure can take back what its window stored.
        self._kq_tick = 0
        self._kq_owner = None
        self._kq_stores: list = []
        self._kq_dropped: dict = {}

    # The failure window. A command buffer failure reports at a wait that
    # can come a tick after the failed work, so the tick guard evicts what
    # the reporting tick and the tick before it stored, and every store of
    # the prompt batch it drops. Only what a store created is recorded: a
    # block reused through _acquire_existing was written before the window.

    def kq_mark_tick(self, tick: int, live_owner=None) -> None:
        """Start engine tick ``tick``. Records older than the window go,
        except those of ``live_owner``, the prompt batch still running."""
        with self.lock:
            self._kq_tick = int(tick)
            self._kq_stores = [
                r for r in self._kq_stores
                if r[0] >= tick - 1
                or (r[1] is not None and r[1] is live_owner)]

    @contextmanager
    def kq_scope(self, owner):
        """Stores in the scope belong to ``owner``, a prompt batch."""
        held = self._kq_owner
        self._kq_owner = owner
        try:
            yield
        finally:
            self._kq_owner = held

    def kq_record(self, kind: str, key, block=None) -> None:
        with self.lock:
            self._kq_stores.append(
                (self._kq_tick, self._kq_owner, kind, key, block))

    def kq_evict(self, since_tick: int, owner=None) -> int:
        """Take back every store recorded at ``since_tick`` or later, and
        every store of ``owner``: from the pool, the exact entries, the
        sidecar index and the disk tier. Returns the count."""
        n, disk = 0, []
        with self.lock:
            keep = []
            for rec in self._kq_stores:
                tick, own, kind, key, block = rec
                if tick >= since_tick or (owner is not None and own is owner):
                    n += self._kq_take_back(kind, key, block, disk)
                else:
                    keep.append(rec)
            self._kq_stores = keep
        if disk and self.disk is not None:
            drop = getattr(self.disk, "drop_hashes", None)
            if drop is not None:
                drop(disk)
        return n

    def _kq_take_back(self, kind, key, block, disk) -> int:
        if kind == "block":
            if block.block_hash != key:
                return 0            # evicted and reused since
            if self.hash_table.get(key) is block:
                del self.hash_table[key]
            if block.ref_cnt <= 0:
                self._kq_free(block)
            else:
                # Held by a live row or a prompt batch: no lookup finds it
                # now, and its last release frees it.
                self._kq_dropped[id(block)] = block
            return 1
        if kind == "exact":
            disk.append(key)
            popped = self._exact_cache.pop(key, None)
            _release_exact_entry(popped)
            return int(popped is not None)
        if kind == "ckpt":
            from .snapshot import _ckpt_records, _release_record

            idx = _ckpt_records(self)
            rec = idx.pop(key, None)
            if rec is not None:
                _release_record(self, rec)
                return 1
            return 0
        if kind == "sidecar":
            idx = getattr(self, "_kq_sidecar_cache", None)
            return int(idx is not None and idx.pop(key, None) is not None)
        if kind == "disk":
            disk.append(key)
            return 1
        return 0

    @staticmethod
    def _kq_free(block) -> None:
        block.block_hash = None
        block.token_ids = ()
        block.release_components()

    def _release_one(self, b) -> None:
        super()._release_one(b)
        if b.ref_cnt == 0 and self._kq_dropped.pop(id(b), None) is not None:
            self._kq_free(b)

    # The stock manager sizes a reserve for the prefill in flight at every
    # prepare, observe, lookup and store, and `_make_room` evicts idle
    # blocks and exact entries until the reserve fits the headroom. After
    # autosize the governor owns memory pressure, so the reserve reads 0
    # unless APC_MEMORY_RESERVE_GB asks for the stock reserves. The disk
    # flush in `prepare_prefill` is unaffected.
    @property
    def _prefill_reserve_bytes(self) -> int:
        return self.__dict__.get("_gmlx_prefill_reserve", 0)

    @_prefill_reserve_bytes.setter
    def _prefill_reserve_bytes(self, value: int) -> None:
        self.__dict__["_gmlx_prefill_reserve"] = (
            0 if self.__dict__.get("_gmlx_no_prefill_reserve") else int(value))

    # Evictions and MLX cache size at the last headroom read inside the
    # running `_make_room`.
    _gmlx_headroom_mark: tuple[int, int] | None = None
    _gmlx_making_room = False
    # Whether the headroom counts the held tables a reclaim drops as room
    # (``_make_room`` reads it without them).
    _gmlx_tables_room = True

    def _make_room(self, allocation_bytes: int = 0, *,
                   retain_bytes: int = 0) -> bool:
        """Enforce this cache's own byte cap (``memory_max_bytes``) on
        ``retain_bytes`` only and ask ``gmlx.memory.policy.check_cache_copy``
        whether the copy fits under the macOS GPU limit (with same-cache
        coldest-first replacement). Never drops held tables or touches other
        models, and never evicts when the copy still cannot fit."""
        alloc = max(0, int(allocation_bytes))
        retain = max(0, int(retain_bytes))
        max_b = int(getattr(self, "memory_max_bytes", 0) or 0)
        if max_b > 0 and retain > 0:
            if retain > max_b:
                return False
            cur = int(self.governor_bytes())
            if cur + retain > max_b:
                need_cap = cur + retain - max_b
                reclaimable = (
                    int(self.reclaimable_bytes())
                    if hasattr(self, "reclaimable_bytes")
                    else cur
                )
                if reclaimable < need_cap:
                    return False
                if self.evict_bytes(need_cap, include_paged=False) < need_cap:
                    if int(self.governor_bytes()) + retain > max_b:
                        return False
        mem_res = max(0, int(getattr(self, "memory_reserve_bytes", 0) or 0))
        prefill_res = max(0, int(getattr(self, "_prefill_reserve_bytes", 0) or 0))
        # Match stock apc._make_room: temporary loads (retain == 0) need
        # mem_res + max(prefill_res, alloc); retained stores need
        # mem_res + prefill_res + alloc.
        reserve = (
            mem_res + prefill_res
            if retain > 0
            else mem_res + max(0, prefill_res - alloc)
        )
        from gmlx.memory.policy import check_cache_copy

        self._gmlx_making_room = True
        self._gmlx_headroom_mark = None
        custom_headroom = (
            self._memory_headroom if "_memory_headroom" in self.__dict__ else None
        )
        fallback_headroom = getattr(self, "_memory_headroom", None)
        try:
            return bool(
                check_cache_copy(
                    alloc,
                    cache=self,
                    reserve_bytes=reserve,
                    headroom_fn=custom_headroom,
                    fallback_headroom_fn=fallback_headroom,
                )
            )
        finally:
            self._gmlx_making_room = False
            self._gmlx_headroom_mark = None

    def _memory_headroom(self) -> int:
        """Stock headroom, with a cached free-RAM reading dropped once
        memory went back to the system since the last read in the same
        `_make_room`: it evicts, clears the MLX cache, then reads the
        headroom again."""
        if self._gmlx_making_room:
            import mlx.core as mx

            mark = (self.stats.memory_evictions, mx.get_cache_memory())
            last, self._gmlx_headroom_mark = self._gmlx_headroom_mark, mark
            if last is not None and (mark[0] != last[0]
                                     or mark[1] < last[1]):
                _invalidate_free_ram()
        return super()._memory_headroom()

    def autosize(self, model, budget_fraction: float | None = None) -> None:
        """Size the caches to the box post-load. Pool: raise the block
        cap to a working-budget share when APC_NUM_BLOCKS is unset
        (blocks allocate lazily, so the cap costs nothing until
        committed; never shrinks, committed blocks would dangle).
        Exact tier: when APC_EXACT_CACHE_ENTRIES is unset, replace the
        2-entry count cap with a byte budget (entries are full KV
        snapshots; counting them says nothing about their cost).
        Byte cap: the stock manager evicts to its own memory cap and
        reserves, sized from the Metal working set; the cap follows the
        gmlx working budget instead and both reserves read 0, since the
        governor owns pressure."""
        if model is None:
            return
        if budget_fraction is None:
            budget_fraction = _POOL_BUDGET_FRACTION
        from gmlx.memory.ceiling import working_budget_bytes
        from gmlx.serve.mem_preflight import block_costs, per_token_bytes

        # What a stored block holds per token, which can be less than the
        # live cache: qwen4_exp's indexer keys ride the record whole.
        costs = block_costs(model)
        budget = working_budget_bytes()
        if not costs or not budget:
            return
        per_tok = per_token_bytes(costs)
        if per_tok <= 0:
            return
        # Stashed for stats: lets /metrics report committed pool bytes so
        # harnesses can separate evictable cache growth from real residue.
        self._pool_per_token_bytes = per_tok
        free = _cache_room_bytes(budget)
        if not os.environ.get("APC_EXACT_CACHE_ENTRIES"):
            self._exact_budget_bytes = free * _EXACT_BUDGET_FRACTION
            self._exact_cache_max = 64
            _log.info("APC exact tier budget: %.1f GB (count cap 64)",
                      self._exact_budget_bytes / 1e9)
        if not os.environ.get("APC_NUM_BLOCKS"):
            self._grow_pool(free * budget_fraction, per_tok)
        # Checkpoint records share the pool's room with its blocks
        # (snapshot._record_room): the share the pool cap is sized from,
        # or the pool APC_NUM_BLOCKS sets, never less than the pool's cap.
        pool_cap = self.num_blocks * self.block_size * per_tok
        share = (pool_cap if os.environ.get("APC_NUM_BLOCKS")
                 else max(free * budget_fraction, pool_cap))
        self._kq_ckpt_share_bytes = int(share)
        _log.info("APC pool share: %.1f GB for pool blocks and checkpoint "
                  "records together", share / 1e9)
        self._working_set_bytes = int(budget)
        if not os.environ.get("APC_MEMORY_MAX_GB"):
            cap = (self.num_blocks * self.block_size * per_tok
                   + (getattr(self, "_exact_budget_bytes", None) or 0))
            self.memory_max_bytes = max(self.memory_max_bytes, int(cap))
        if not os.environ.get("APC_MEMORY_RESERVE_GB"):
            self.memory_reserve_bytes = 0
            self._gmlx_no_prefill_reserve = True
            self._prefill_reserve_bytes = 0

    def _grow_pool(self, pool_bytes: float, per_tok: float) -> None:
        target = int(pool_bytes // (self.block_size * per_tok))
        # The pool competes with everything else against the Metal resource
        # limit, which APC_MAX_POOL_TENSORS guards. The cap reads one buffer
        # a block, as when its layers share a shape (KVBlockHandle). A block
        # of more shapes holds more, and the store guard counts them.
        max_tensors = _max_pool_tensors()
        if max_tensors:
            target = min(target, max_tensors)
        if target <= self.num_blocks:
            return
        with self.lock:
            for _ in range(len(self.pool), target):
                b = _apc.APCBlock()
                b._tally = self._pool_bytes
                self.pool.append(b)
                self._free_push(b)
            self.num_blocks = target
        _log.info(
            "APC pool auto-sized: %d blocks (%.1f GB cap, %.1f KB/token)",
            target, target * self.block_size * per_tok / 1e9, per_tok / 1e3)

    def _trim_exact_to_budget(self) -> None:
        """Evict oldest exact entries until their bytes fit the budget
        autosize stashed. No-op without a budget (explicit
        APC_EXACT_CACHE_ENTRIES keeps stock count semantics)."""
        budget = getattr(self, "_exact_budget_bytes", None)
        if not budget:
            return
        from gmlx.serve.memtrace import _arrays

        has_pool = getattr(self, "kv_pool", None) is not None

        def entry_bytes(e):
            # _iter_cache_leaves unwraps nested CacheList layers (deepseek_v4
            # wraps local + pools per layer); walking the wrapper's vars sees
            # cache objects, not arrays, and counts zero. When kv_pool is
            # attached, paged PageSpans are governed by PagePool's unified
            # 0.65 idle budget rather than this legacy exact-tier cap.
            total = 0
            seen = set()
            for c in _iter_cache_leaves(e.prompt_cache):
                if getattr(c, "is_kvarn_span", False):
                    total += int(getattr(c, "side_nbytes", 0) or 0)
                    if not has_pool:
                        sp_k = getattr(c, "span", None)
                        if sp_k is not None and not getattr(sp_k, "is_released", False):
                            total += int(sp_k.layer_nbytes(int(c.layer_idx)))
                    continue
                if getattr(c, "span", None) is not None and hasattr(c, "layer_idx"):
                    if not has_pool:
                        total += int(getattr(c, "nbytes", 0) or 0)
                    continue
                for v in vars(c).values():
                    for a in _arrays(v):
                        # One count per array (the append's ``_kv_own``
                        # holds a second handle on a cache's buffers).
                        if id(a) not in seen:
                            seen.add(id(a))
                            total += a.nbytes
            return total

        with self.lock:
            sizes = {k: entry_bytes(e) for k, e in self._exact_cache.items()}
            total = sum(sizes.values())
            while total > budget and len(self._exact_cache) > 1:
                k, evicted = self._exact_cache.popitem(last=False)
                _release_exact_entry(evicted)
                total -= sizes.pop(k, 0)
            # Mirror of pool_bytes for the exact tier: lets harnesses
            # separate budgeted, evictable retention from real residue.
            # gmlx side counter on the stock stats dataclass.
            self.stats.exact_bytes = int(total)  # pyright: ignore[reportAttributeAccessIssue]

    def stats_snapshot(self) -> dict:
        """Stock snapshot plus the gmlx ckpt-tier side counters (pure
        wrap: super() + merge). Visible at /v1/cache/stats. A ckpt model
        with zeroed ckpt_* keys is broken, not idle."""
        from .snapshot import ckpt_stats_snapshot
        from .prefix_cache import spec_prefix_stats
        snap = super().stats_snapshot()
        snap.update(ckpt_stats_snapshot(self))
        snap.update(spec_prefix_stats())
        # Upstream's APCStats.snapshot is a fixed whitelist; the byte
        # gauges the budget trims maintain have to be merged here or
        # they never reach /metrics.
        for key in ("pool_bytes", "exact_bytes"):
            val = getattr(self.stats, key, None)
            if val is not None:
                snap[key] = int(val)
        # Hits a prompt batch dropped because its rows' caches do not merge
        # into batch caches (ar._apc_hits_dropped): those rows prefill cold.
        for key in ("hits_dropped", "hit_tokens_dropped"):
            snap[key] = int(getattr(self.stats, key, 0))
        kv_pool = getattr(self, "kv_pool", None)
        if kv_pool is not None:
            def _pool_snap(p):
                return {
                    "page_size": int(getattr(p, "page_size", 0)),
                    "supports_paged_view": bool(
                        getattr(p, "supports_paged_view", False)
                    ),
                    "live_pages": int(p.live_page_count()),
                    "slab_bytes": int(p.slab_bytes()),
                    "pool_unclosed_leases": int(
                        getattr(p, "pool_unclosed_leases", 0)
                    ),
                    "pool_rollback_moves": int(
                        getattr(p, "pool_rollback_moves", 0)
                    ),
                    "pool_hit_maps": int(getattr(p, "pool_hit_maps", 0)),
                    "pool_hit_adopts": int(getattr(p, "pool_hit_adopts", 0)),
                    "pool_hit_copies": int(getattr(p, "pool_hit_copies", 0)),
                }

            from .page_pool import pool_for_kind

            dp = pool_for_kind(kv_pool, "dense")
            wp = pool_for_kind(kv_pool, "window")
            kp = pool_for_kind(kv_pool, "kvarn")
            qp = pool_for_kind(kv_pool, "qsa")
            if dp is not None:
                snap["kv_pool"] = _pool_snap(dp)
            if wp is not None:
                snap["window_kv_pool"] = _pool_snap(wp)
            if kp is not None:
                snap["kvarn_kv_pool"] = _pool_snap(kp)
            if qp is not None:
                snap["qsa_kv_pool"] = _pool_snap(qp)
        return snap

    def reset_stats(self) -> None:
        from .snapshot import ckpt_stats_clear
        from .prefix_cache import spec_prefix_stats_clear
        super().reset_stats()
        ckpt_stats_clear(self)
        spec_prefix_stats_clear()

    def clear(self) -> None:
        """Drop everything cached: the checkpoint tier first (records give
        their chains back, ``ckpt_reset``), then the pool and the exact
        tier. A block no one holds is freed at once. A block a holder
        still leases (a prompt batch, a lookup, a store in flight) leaves
        the hash table and is marked dropped, as ``_kq_take_back`` does:
        it keeps its tensors for that holder, and the holder's last
        release frees it. The stock clear zeroed every refcount instead,
        so a holder's release pushed a free block twice, or freed one a
        new owner had taken since. One lock span (RLock) so a concurrent
        lookup can never pin a record between the record drop and the
        pool wipe."""
        from .snapshot import ckpt_reset
        from .prefix_cache import clear_all_spec_prefix_caches
        with self.lock:
            ckpt_reset(self)
            self._free_head = self._free_tail = None
            for b in self.pool:
                if b.ref_cnt > 0:
                    self._kq_dropped[id(b)] = b
                    continue
                self._kq_dropped.pop(id(b), None)
                b.ref_cnt = 0
                self._kq_free(b)
                b.prev = b.next = None
                self._free_push(b)
            self.hash_table.clear()
            for e in self._exact_cache.values():
                _release_exact_entry(e)
            self._exact_cache.clear()
            self.stats = _apc.APCStats()
            self._kq_stores = []
        # Outside the manager lock: the spec prefix cache has its own
        # lifetime and its pinned snapshots must not survive a reset.
        clear_all_spec_prefix_caches()
        kv_pool = getattr(self, "kv_pool", None)
        if kv_pool is not None:
            from .page_pool import iter_pools

            for p in iter_pools(kv_pool):
                if callable(getattr(p, "flush_reclaimed_extents", None)):
                    p.flush_reclaimed_extents()

    def governor_bytes(self) -> int:
        """Resident GPU bytes this manager holds: committed pool blocks
        plus exact-prefix clones. Attribute math only, no device sync;
        the governor samples this on a slow cadence. Paged handles and
        spans are accounted by PagePool.governor_bytes() to avoid double
        counting."""
        from .page_pool import KVarNPageSpan, LayerPageSpan

        with self.lock:
            has_pool = getattr(self, "kv_pool", None) is not None
            total = 0 if has_pool else self._pool_bytes.bytes
            if has_pool:
                for b in self.pool:
                    h = b.kv_handle()
                    if h is not None and not getattr(h, "is_paged", False):
                        total += b.resident_bytes()
            for e in self._exact_cache.values():
                for c in _iter_cache_leaves(e.prompt_cache):
                    if has_pool and isinstance(c, LayerPageSpan):
                        continue
                    if has_pool and isinstance(c, KVarNPageSpan):
                        total += int(c.side_nbytes)
                        continue
                    nb = getattr(c, "nbytes", 0)
                    total += int(nb) if isinstance(nb, int) else 0
            idx = getattr(self, "_kq_ckpt_records", None)
            for rec in (idx or {}).values():
                nb = int(getattr(rec, "nbytes", 0) or 0)
                if has_pool:
                    for span_attr in ("kv_span", "rot_span", "kvarn_span"):
                        sp = getattr(rec, span_attr, None)
                        if sp is not None:
                            nb = max(0, nb - int(getattr(sp, "nbytes", 0) or 0))
                total += nb
        return total

    def governor_evict(self, fraction: float) -> int:
        """Evict ``fraction`` of reclaimable bytes for the governor's
        orange rung: exact-prefix clones oldest-first, then unreferenced
        pool blocks through the stock LRU eviction (hash entry removed,
        slabs nulled, block returned empty to the free queue). Rows in
        flight never lose blocks: only ref_cnt 0 blocks sit in the free
        queue."""
        fraction = min(1.0, max(0.0, float(fraction)))
        freed = 0
        # Ckpt records first: releasing them unpins their blocks, so the
        # pool eviction below can reclaim those in the same pass. Without
        # this the pinned share is invisible to red-band reclaim.
        from .page_pool import KVarNPageSpan, LayerPageSpan
        from .snapshot import ckpt_governor_release
        has_pool = getattr(self, "kv_pool", None) is not None
        freed += ckpt_governor_release(self, fraction)
        with self.lock:
            n = len(self._exact_cache)
            for _ in range(max(1, round(n * fraction)) if n else 0):
                if not self._exact_cache:
                    break
                _, e = self._exact_cache.popitem(last=False)
                for c in _iter_cache_leaves(e.prompt_cache):
                    if has_pool and isinstance(c, LayerPageSpan):
                        continue
                    if has_pool and isinstance(c, KVarNPageSpan):
                        freed += int(c.side_nbytes)
                        continue
                    nb = getattr(c, "nbytes", 0)
                    freed += int(nb) if isinstance(nb, int) else 0
                _release_exact_entry(e)
            committed = sum(
                1 for b in self.pool
                if b.kv_handle() is not None and b.ref_cnt == 0)
            target = int(committed * fraction)
            evicted = 0
            guard = len(self.pool)
            while evicted < target and guard > 0:
                guard -= 1
                head = self._free_head
                if head is None:
                    break
                handle = head.kv_handle()
                had_slabs = handle is not None
                is_paged_blk = has_pool and bool(getattr(handle, "is_paged", False))
                nb = head.resident_bytes()
                b = self._evict_lru()
                if b is None:
                    break
                # Return the emptied block to the queue tail; empty
                # blocks cycling there is harmless (order matters only
                # among committed blocks).
                self._free_push(b)
                if had_slabs:
                    if not is_paged_blk:
                        freed += nb
                    evicted += 1
        if freed:
            _invalidate_free_ram()
        return freed

    def reclaimable_bytes(self) -> int:
        """Bytes ``evict_bytes`` can free back to OS headroom: idle dense pool
        blocks, dense exact-prefix clones, and non-paged ckpt record bytes.
        A block a row leases is not counted; paged handles and spans are
        accounted by PagePool.os_reclaimable_bytes / os_evictable_bytes so
        idle paged entries trapped inside a live extent never overstate OS
        headroom."""
        from .page_pool import KVarNPageSpan, LayerPageSpan

        total = 0
        with self.lock:
            has_pool = getattr(self, "kv_pool", None) is not None
            pins: dict = {}
            idx = getattr(self, "_kq_ckpt_records", None)
            for rec in (idx or {}).values():
                nb = int(getattr(rec, "nbytes", 0) or 0)
                if has_pool:
                    for span_attr in ("kv_span", "rot_span", "kvarn_span"):
                        sp = getattr(rec, span_attr, None)
                        if sp is not None:
                            nb = max(0, nb - int(getattr(sp, "nbytes", 0) or 0))
                total += nb
                for blocks in (rec.main_blocks, rec.bounded_blocks):
                    for b in blocks or ():
                        pins[id(b)] = pins.get(id(b), 0) + 1
            for b in self.pool:
                if b.ref_cnt == pins.get(id(b), 0):
                    h = b.kv_handle()
                    if has_pool and h is not None and getattr(h, "is_paged", False):
                        continue
                    total += b.resident_bytes()
            for e in self._exact_cache.values():
                for c in _iter_cache_leaves(e.prompt_cache):
                    if has_pool and isinstance(c, LayerPageSpan):
                        continue
                    if has_pool and isinstance(c, KVarNPageSpan):
                        total += int(c.side_nbytes)
                        continue
                    nb = getattr(c, "nbytes", 0)
                    total += int(nb) if isinstance(nb, int) else 0
        return total

    def _free_push_head(self, b) -> None:
        b.prev = None
        b.next = self._free_head
        if self._free_head is not None:
            self._free_head.prev = b
        else:
            self._free_tail = b
        self._free_head = b

    def _evict_idle_blocks_split(
        self,
        want: int,
        *,
        include_paged: bool = True,
        include_non_paged: bool = True,
        evictable_pools: set[int] | None = None,
    ) -> tuple[int, int]:
        """Evict idle blocks from the head of the free queue until progress
        reaches ``want``. Paged blocks excluded by ``include_paged=False`` or
        ``evictable_pools`` (and non-paged blocks when
        ``include_non_paged=False``) are skipped and restored to the head in
        their original LRU order without unpinning."""
        if not include_paged and not include_non_paged:
            return 0, 0
        has_pool = getattr(self, "kv_pool", None) is not None
        os_freed = 0
        unpinned = 0
        skipped: list = []
        guard = len(self.pool)
        try:
            while (
                (os_freed if include_non_paged else 0)
                + (unpinned if include_paged else 0)
            ) < want and guard > 0:
                guard -= 1
                head = self._free_head
                if head is None:
                    break
                h = head.kv_handle()
                is_paged = has_pool and h is not None and getattr(h, "is_paged", False)
                if is_paged:
                    if not include_paged or (
                        evictable_pools is not None
                        and id(getattr(h, "pool", None)) not in evictable_pools
                    ):
                        self._free_remove(head)
                        skipped.append(head)
                        continue
                elif not include_non_paged:
                    self._free_remove(head)
                    skipped.append(head)
                    continue
                nb = head.resident_bytes()
                b = self._evict_lru()
                if b is None:
                    break
                # An emptied block goes back to the tail, as in governor_evict.
                self._free_push(b)
                if nb > 0:
                    self.stats.memory_evictions += 1
                if is_paged:
                    unpinned += nb
                else:
                    os_freed += nb
        finally:
            for sb in reversed(skipped):
                self._free_push_head(sb)
        return os_freed, unpinned

    def _evict_idle_blocks(
        self, want: int, *, include_paged: bool = True
    ) -> int:
        """Evict idle blocks up to ``want`` bytes; return non-paged OS bytes freed."""
        return self._evict_idle_blocks_split(
            want, include_paged=include_paged
        )[0]

    def _exact_entry_bytes_split(
        self,
        prompt_cache,
        has_pool: bool,
        *,
        evictable_pools: set[int] | None = None,
    ) -> tuple[int, int]:
        from .page_pool import KVarNPageSpan, LayerPageSpan

        os_b = 0
        elig_paged_b = 0
        for c in _iter_cache_leaves(prompt_cache):
            nb = getattr(c, "nbytes", 0)
            nb_i = int(nb) if isinstance(nb, int) else 0
            if has_pool and isinstance(c, LayerPageSpan):
                if (
                    evictable_pools is None
                    or id(c.span.pool) in evictable_pools
                ):
                    elig_paged_b += nb_i
            elif has_pool and isinstance(c, KVarNPageSpan):
                side_i = int(c.side_nbytes)
                pool_i = max(0, nb_i - side_i)
                os_b += side_i
                if c.span is not None and (
                    evictable_pools is None
                    or id(c.span.pool) in evictable_pools
                ):
                    elig_paged_b += pool_i
            else:
                os_b += nb_i
        return os_b, elig_paged_b

    def evict_idle_blocks_bytes(
        self,
        want: int,
        *,
        include_paged: bool = True,
        include_non_paged: bool = True,
        evictable_pools: set[int] | None = None,
    ) -> int:
        """Evict coldest idle pool blocks up to ``want`` bytes. Returns actual
        non-paged OS bytes freed (paged handles are accounted by PagePool)."""
        want = int(want)
        if want <= 0:
            return 0
        with self.lock:
            freed, _ = self._evict_idle_blocks_split(
                want,
                include_paged=include_paged,
                include_non_paged=include_non_paged,
                evictable_pools=evictable_pools,
            )
        if freed:
            _invalidate_free_ram()
        return freed

    def evict_exact_bytes(
        self,
        want: int,
        *,
        include_paged: bool = True,
        include_non_paged: bool = True,
        evictable_pools: set[int] | None = None,
    ) -> int:
        """Evict oldest exact-prefix entries up to ``want`` bytes. Returns
        actual non-paged OS bytes freed (LayerPageSpans are accounted by PagePool)."""
        want = int(want)
        if want <= 0 or (not include_paged and not include_non_paged):
            return 0
        has_pool = getattr(self, "kv_pool", None) is not None
        os_freed = 0
        unpinned = 0
        with self.lock:
            while (
                (os_freed if include_non_paged else 0)
                + (unpinned if include_paged else 0)
            ) < want and self._exact_cache:
                victim_key = None
                victim_split = (0, 0)
                for k, cand in self._exact_cache.items():
                    eb_os, eb_paged = self._exact_entry_bytes_split(
                        cand.prompt_cache,
                        has_pool,
                        evictable_pools=evictable_pools,
                    )
                    if (include_non_paged and eb_os > 0) or (
                        include_paged
                        and (
                            eb_paged > 0
                            if (
                                evictable_pools is not None
                                or not include_non_paged
                            )
                            else True
                        )
                    ):
                        victim_key = k
                        victim_split = (eb_os, eb_paged)
                        break
                if victim_key is None:
                    break
                e = self._exact_cache.pop(victim_key)
                os_freed += victim_split[0]
                unpinned += victim_split[1]
                _release_exact_entry(e)
                self.stats.memory_evictions += 1
        if os_freed:
            _invalidate_free_ram()
        return os_freed

    def evict_ckpt_bytes(
        self,
        want: int,
        *,
        include_paged: bool = True,
        include_non_paged: bool = True,
        evictable_pools: set[int] | None = None,
    ) -> int:
        """Evict coldest ckpt records (and blocks they unpin) up to ``want``
        bytes. Returns actual non-paged OS bytes freed."""
        want = int(want)
        if want <= 0 or (not include_paged and not include_non_paged):
            return 0
        from .snapshot import ckpt_release_coldest_split

        os_freed = 0
        unpinned = 0
        with self.lock:
            while (
                (os_freed if include_non_paged else 0)
                + (unpinned if include_paged else 0)
            ) < want:
                res = ckpt_release_coldest_split(
                    self,
                    include_paged=include_paged,
                    include_non_paged=include_non_paged,
                    evictable_pools=evictable_pools,
                )
                if res is None:
                    break
                own_os, span_paged = res
                os_freed += own_os
                unpinned += span_paged
                self.stats.memory_evictions += 1
                progress = (
                    (os_freed if include_non_paged else 0)
                    + (unpinned if include_paged else 0)
                )
                rem = max(0, want - progress)
                if rem > 0:
                    bf_os, bf_paged = self._evict_idle_blocks_split(
                        rem,
                        include_paged=include_paged,
                        include_non_paged=include_non_paged,
                        evictable_pools=evictable_pools,
                    )
                    os_freed += bf_os
                    unpinned += bf_paged
        if os_freed:
            _invalidate_free_ram()
        return os_freed

    def evict_bytes(
        self,
        want: int,
        *,
        include_paged: bool = True,
        include_non_paged: bool = True,
        evictable_pools: set[int] | None = None,
    ) -> int:
        """Evict at least ``want`` bytes, the coldest first, and return actual
        non-paged OS bytes freed (paged handles and spans are unpinned for
        PagePool to reclaim/drop). Idle pool blocks go first, exact-prefix
        clones follow, and ckpt records last. Rows in flight never lose blocks."""
        want = int(want)
        if want <= 0 or (not include_paged and not include_non_paged):
            return 0
        from .snapshot import ckpt_release_coldest_split

        has_pool = getattr(self, "kv_pool", None) is not None
        with self.lock:
            os_freed, unpinned = self._evict_idle_blocks_split(
                want,
                include_paged=include_paged,
                include_non_paged=include_non_paged,
                evictable_pools=evictable_pools,
            )
            while (
                (os_freed if include_non_paged else 0)
                + (unpinned if include_paged else 0)
            ) < want and self._exact_cache:
                victim_key = None
                victim_split = (0, 0)
                for k, cand in self._exact_cache.items():
                    eb_os, eb_paged = self._exact_entry_bytes_split(
                        cand.prompt_cache,
                        has_pool,
                        evictable_pools=evictable_pools,
                    )
                    if (include_non_paged and eb_os > 0) or (
                        include_paged
                        and (
                            eb_paged > 0
                            if (
                                evictable_pools is not None
                                or not include_non_paged
                            )
                            else True
                        )
                    ):
                        victim_key = k
                        victim_split = (eb_os, eb_paged)
                        break
                if victim_key is None:
                    break
                e = self._exact_cache.pop(victim_key)
                os_freed += victim_split[0]
                unpinned += victim_split[1]
                _release_exact_entry(e)
                self.stats.memory_evictions += 1
            while (
                (os_freed if include_non_paged else 0)
                + (unpinned if include_paged else 0)
            ) < want:
                res = ckpt_release_coldest_split(
                    self,
                    include_paged=include_paged,
                    include_non_paged=include_non_paged,
                    evictable_pools=evictable_pools,
                )
                if res is None:
                    break
                own_os, span_paged = res
                os_freed += own_os
                unpinned += span_paged
                self.stats.memory_evictions += 1
                progress = (
                    (os_freed if include_non_paged else 0)
                    + (unpinned if include_paged else 0)
                )
                rem = max(0, want - progress)
                if rem > 0:
                    bf_os, bf_paged = self._evict_idle_blocks_split(
                        rem,
                        include_paged=include_paged,
                        include_non_paged=include_non_paged,
                        evictable_pools=evictable_pools,
                    )
                    os_freed += bf_os
                    unpinned += bf_paged
        if os_freed:
            _invalidate_free_ram()
        return os_freed

    # Exact-tier entry salt: nonzero only for kvarn boots, where it keys
    # entries to the wire config (scheme/widths/tail/layout version) so a
    # scheme change never warm-adopts a stale-format entry. The disk
    # namespace is the model path and carries no scheme.
    _exact_extra_salt = 0

    # A prompt with images salts each prefix by the images inside it
    # (``MediaSalt``). An exact entry keys on the salt at its length, and
    # the exact lookup runs the stock body once per window of prefix
    # lengths that share a salt, longest first. A block keys on the salt
    # at its end (``block_chain``), so two turns that share a prefix share
    # its blocks. Stock ``apc_lookup_plan`` drops a memory hit whose prefix
    # holds a media id, so a prefix with an image restores its blocks from
    # the disk tier, and from memory only where the model's media guard
    # sees no media ids.

    def lookup_exact_cache(self, token_ids, extra_hash=0,
                           max_prefix_tokens=None, min_prefix_tokens=0):
        self._trim_exact_to_budget()
        extra = extra_hash ^ self._exact_extra_salt
        for salt, lo, hi in salt_windows(extra, min_prefix_tokens,
                                         max_prefix_tokens):
            paged_cache, paged_len = self._lookup_exact_paged(
                token_ids,
                salt,
                max_prefix_tokens=hi,
                min_prefix_tokens=lo,
                record_stats=False,
            )
            got_cache = None
            returned = False
            try:
                stock_lo = max(lo, paged_len) if paged_cache is not None else lo
                got_cache, got_len = super().lookup_exact_cache(
                    token_ids, salt, max_prefix_tokens=hi, min_prefix_tokens=stock_lo)
                if got_cache is not None and got_len > paged_len:
                    if paged_cache is not None:
                        from .kv_cache import release_prompt_cache

                        pc_rel, paged_cache = paged_cache, None
                        release_prompt_cache(pc_rel)
                    ret_got, got_cache = got_cache, None
                    returned = True
                    return ret_got, got_len
                if got_cache is not None:
                    from .kv_cache import release_prompt_cache

                    gc_rel, got_cache = got_cache, None
                    release_prompt_cache(gc_rel)
                if paged_cache is not None:
                    with self.lock:
                        self.stats.exact_hits += 1
                        self.stats.hits += 1
                        self.stats.matched_tokens += paged_len
                    ret_paged, paged_cache = paged_cache, None
                    returned = True
                    return ret_paged, paged_len
            finally:
                if not returned:
                    from .kv_cache import release_prompt_cache

                    if paged_cache is not None:
                        release_prompt_cache(paged_cache)
                    if got_cache is not None:
                        release_prompt_cache(got_cache)
        return None, 0

    def _lookup_exact_paged(self, token_ids, extra_hash: int,
                            *, max_prefix_tokens=None, min_prefix_tokens=0,
                            record_stats: bool = True):
        """Zero-copy exact-tier lookup for entries backed by LayerPageSpan
        and/or KVarNPageSpan (dense, window, kv8, kvarn, and hybrid stacks)."""
        from .page_pool import KVarNPageSpan, LayerPageSpan
        from .paged_kv import PagedKVCache, PagedWindowKVCache
        from .paged_kvarn import PagedKVarNKVCache
        from .paged_quant import PagedQuantizedKVCache

        token_tuple = tuple(int(t) for t in token_ids)
        max_len = len(token_tuple) - 1
        if max_prefix_tokens is not None and max_prefix_tokens > 0:
            max_len = min(max_len, int(max_prefix_tokens))
        if max_len <= min_prefix_tokens:
            return None, 0

        failed_entries: list[Any] = []
        failed_ids: set[int] = set()
        while True:
            best_key = None
            best_entry = None
            prefix_len = 0
            pinned_spans: list = []
            evicted_dead = None
            stored_items: list = []
            with self.lock:
                for key, entry in self._exact_cache.items():
                    if id(entry) in failed_ids:
                        continue
                    if entry.extra_hash != extra_hash or not _exact_entry_is_paged(entry):
                        continue
                    trimmable = all(
                        isinstance(c, LayerPageSpan)
                        and getattr(c, "kind", "kv")
                        in ("", "kv", "hy_v4", "hy_v4_flash", "msa", "nemochonk")
                        and not (
                            c.span.window_size > 0
                            and (
                                len(entry.token_ids)
                                > int(getattr(c, "max_size", 0) or c.span.window_size)
                                or int(c.span.window_start_pos) > 0
                                or int(c.span.layer_valid_start_pos(c.layer_idx)) > 0
                            )
                        )
                        for c in _iter_cache_leaves(entry.prompt_cache)
                    )
                    cand_len = _apc._checkpoint_match_len(
                        token_tuple,
                        entry.token_ids,
                        max_len,
                        self.block_size,
                        trimmable,
                    )
                    if cand_len <= max(min_prefix_tokens, prefix_len):
                        continue
                    best_key = key
                    best_entry = entry
                    prefix_len = cand_len
                if best_entry is None or best_key is None:
                    return None, 0
                seen_s: set[int] = set()
                pin_ok = True
                for item in _iter_cache_leaves(best_entry.prompt_cache):
                    if isinstance(item, KVarNPageSpan):
                        if id(item) not in seen_s:
                            seen_s.add(id(item))
                            if not item.pin():
                                for prev in pinned_spans:
                                    prev.unpin()
                                pinned_spans.clear()
                                pin_ok = False
                                break
                            pinned_spans.append(item)
                    elif isinstance(item, LayerPageSpan):
                        sp_i = item.span
                        if sp_i is not None and id(sp_i) not in seen_s:
                            seen_s.add(id(sp_i))
                            if not sp_i.pin():
                                for prev in pinned_spans:
                                    prev.unpin()
                                pinned_spans.clear()
                                pin_ok = False
                                break
                            pinned_spans.append(sp_i)
                if not pin_ok:
                    if self._exact_cache.get(best_key) is best_entry:
                        evicted_dead = self._exact_cache.pop(best_key, None)
                    failed_entries.append(best_entry)
                    failed_ids.add(id(best_entry))
                else:
                    self._exact_cache.move_to_end(best_key)
                    stored_items = list(best_entry.prompt_cache)
            if not pin_ok:
                if evicted_dead is not None:
                    _release_exact_entry(evicted_dead)
                continue

            warm: list = []
            pending_clones: list = []
            ok = False
            retry_stale = False
            leases_by_span: dict[Any, Any] = {}
            from .kv_cache import CacheList

            def _apply_span_meta(pc: Any, item: Any) -> Any:
                if getattr(item, "v_dtype", None) is not None and hasattr(
                    pc, "_v_dtype"
                ):
                    object.__setattr__(pc, "_v_dtype", item.v_dtype)
                if getattr(item, "v_heads", None) is not None and hasattr(
                    pc, "_v_heads"
                ):
                    object.__setattr__(pc, "_v_heads", int(item.v_heads))
                if getattr(item, "kv_quant_unsupported", False):
                    object.__setattr__(pc, "kv_quant_unsupported", True)
                if getattr(item, "kv_policy_exempt", False):
                    object.__setattr__(pc, "kv_policy_exempt", True)
                return pc

            def _restore_exact_item(item: Any) -> Any:
                nonlocal retry_stale
                if isinstance(item, CacheList):
                    subs_out: list[Any] = []
                    for sub in item.caches:
                        got_sub = _restore_exact_item(sub)
                        if got_sub is None:
                            return None
                        subs_out.append(got_sub)
                    return CacheList(*subs_out)
                if isinstance(item, LayerPageSpan):
                    sp = item.span
                    lease = leases_by_span.get(id(sp))
                    if lease is None:
                        lease = sp.pool.create_lease(window_size=sp.window_size)
                        leases_by_span[id(sp)] = lease
                    kind = getattr(item, "kind", "") or ""
                    if kind == "qsa":
                        from .paged_qsa import PagedQSAKVCache

                        pc: Any = PagedQSAKVCache.create(
                            sp.pool,
                            lease,
                            item.layer_idx,
                            ratio=int(getattr(item, "ratio", 4) or 4),
                        )
                        _apply_span_meta(pc, item)
                        pc.set_pending_span(
                            sp,
                            prefix_len,
                            has_pos=bool(getattr(item, "has_pos", False)),
                            n_blocks=int(getattr(item, "n_blocks", 0) or 0),
                        )
                        return pc
                    if kind == "hy_v4":
                        from .paged_latent import PagedHyV4KVCache

                        pc = PagedHyV4KVCache.create(sp.pool, lease, item.layer_idx)
                        _apply_span_meta(pc, item)
                        pc.set_pending_span(sp, prefix_len)
                        return pc
                    if kind == "hy_v4_flash":
                        from .paged_latent import PagedHyV4FlashKVCache

                        pc = PagedHyV4FlashKVCache.create(
                            sp.pool, lease, item.layer_idx
                        )
                        _apply_span_meta(pc, item)
                        pc.set_pending_span(sp, prefix_len)
                        return pc
                    if kind == "msa":
                        from .paged_latent import PagedMSAKVCache

                        pc = PagedMSAKVCache.create(sp.pool, lease, item.layer_idx)
                        _apply_span_meta(pc, item)
                        pc.set_pending_span(sp, prefix_len)
                        return pc
                    if kind == "nemochonk":
                        from .paged_latent import PagedNemochonkAttnCache

                        pc = PagedNemochonkAttnCache.create(
                            sp.pool, lease, item.layer_idx
                        )
                        _apply_span_meta(pc, item)
                        pc.set_pending_span(sp, prefix_len)
                        return pc
                    if sp.window_size > 0:
                        w_c = int(getattr(item, "max_size", 0) or sp.window_size)
                        pc = PagedWindowKVCache.create(
                            sp.pool, lease, item.layer_idx, w_c
                        )
                        _apply_span_meta(pc, item)
                    elif int(getattr(item, "bits", 0) or 0) > 0:
                        pc = PagedQuantizedKVCache.create(
                            sp.pool,
                            lease,
                            item.layer_idx,
                            group_size=int(getattr(item, "group_size", 64) or 64),
                            bits=int(item.bits),
                        )
                        _apply_span_meta(pc, item)
                    else:
                        pc = PagedKVCache.create(sp.pool, lease, item.layer_idx)
                        _apply_span_meta(pc, item)
                    pc.set_pending_span(sp, prefix_len)
                    return pc
                if isinstance(item, KVarNPageSpan):
                    kpool = (
                        item.span.pool
                        if item.span is not None
                        else item.pool
                    )
                    if kpool is None:
                        return item.to_dense_kvarn()
                    k_key = (
                        "kvarn",
                        id(kpool),
                        id(item.span) if item.span is not None else 0,
                    )
                    lease = leases_by_span.get(k_key)
                    if lease is None:
                        lease = kpool.create_lease()
                        leases_by_span[k_key] = lease
                    meta = item.meta_state
                    k_bits = int(meta[4])
                    v_bits = int(meta[5])
                    sink_cap = int(meta[6])
                    tail_cap = int(meta[7])
                    pc_k = PagedKVarNKVCache.create(
                        kpool,
                        lease,
                        item.layer_idx,
                        k_bits=k_bits,
                        v_bits=v_bits,
                        tail_tokens=tail_cap,
                        sink_tokens=sink_cap,
                    )
                    pc_k.restore_kvarn_span(item)
                    return pc_k
                cloned = _apc._clone_cache_entry_for_apc(
                    item,
                    min_capacity_tokens=len(token_tuple),
                    eval_targets=pending_clones,
                )
                if cloned is None:
                    evicted_stale = None
                    with self.lock:
                        if (
                            best_key is not None
                            and self._exact_cache.get(best_key) is best_entry
                        ):
                            evicted_stale = self._exact_cache.pop(best_key, None)
                    if evicted_stale is not None:
                        _release_exact_entry(evicted_stale)
                    failed_entries.append(best_entry)
                    failed_ids.add(id(best_entry))
                    retry_stale = True
                    return None
                return cloned

            try:
                for item in stored_items:
                    restored = _restore_exact_item(item)
                    if retry_stale or restored is None:
                        break
                    warm.append(restored)
                if not retry_stale:
                    if pending_clones:
                        import mlx.core as mx

                        mx.eval(*pending_clones)
                    ok = True
            finally:
                if not ok:
                    if warm:
                        from .kv_cache import release_prompt_cache

                        release_prompt_cache(warm)
                    for lease in leases_by_span.values():
                        lease.release()
                for sp in pinned_spans:
                    sp.unpin()
            if retry_stale:
                continue

            if record_stats:
                with self.lock:
                    self.stats.exact_hits += 1
                    self.stats.hits += 1
                    self.stats.matched_tokens += prefix_len
            return warm, prefix_len

    def store_exact_cache(self, token_ids, prompt_cache, *, extra_hash=0,
                          materialize=None, retire: bool = False):
        if any(
            getattr(c, "is_paged_batch", False)
            for c in _iter_cache_leaves(prompt_cache)
        ):
            return False
        salt = salt_at(extra_hash, len(token_ids)) ^ self._exact_extra_salt
        has_remote = any(
            getattr(c, "cluster_remote", False)
            for c in _iter_cache_leaves(prompt_cache)
        )
        if has_remote:
            if materialize is not None and any(
                getattr(c, "cluster_remote", False) and getattr(c, "evicted", False)
                for c in _iter_cache_leaves(prompt_cache)
            ):
                return False
            # Register before inserting into _exact_cache so an eviction
            # arriving right after prefix_cache_clone is not missed.
            from gmlx.cluster.cache import watch_prefix_cache

            watch_prefix_cache(self, prompt_cache)
        if materialize is None and any(
            getattr(c, "is_paged", False) and not getattr(c, "_dense_fallback", False)
            for c in _iter_cache_leaves(prompt_cache)
        ):
            out = self._store_exact_paged(
                token_ids, prompt_cache, extra_hash=extra_hash, salt=salt,
                retire=retire, has_remote=has_remote,
            )
            if out and has_remote:
                from gmlx.cluster.cache import drop_evicted_prefix_entries

                key = _apc._sequence_hash(
                    tuple(int(t) for t in token_ids), salt, self.block_size)
                seen_segs_p: set[int] = set()
                for c in _iter_cache_leaves(prompt_cache):
                    seg = getattr(c, "segment", None)
                    if (getattr(c, "cluster_remote", False) and seg is not None
                            and id(seg) not in seen_segs_p):
                        seen_segs_p.add(id(seg))
                        drop_evicted_prefix_entries(self, seg)
                with self.lock:
                    if key not in self._exact_cache:
                        out = False
            return out
        out = super().store_exact_cache(
            token_ids, prompt_cache, extra_hash=salt, materialize=materialize)
        if out:
            key = _apc._sequence_hash(
                tuple(int(t) for t in token_ids), salt, self.block_size)
            self.kq_record("exact", key)
            if has_remote:
                from gmlx.cluster.cache import drop_evicted_prefix_entries

                seen_segs: set[int] = set()
                for c in _iter_cache_leaves(prompt_cache):
                    seg = getattr(c, "segment", None)
                    if (getattr(c, "cluster_remote", False) and seg is not None
                            and id(seg) not in seen_segs):
                        seen_segs.add(id(seg))
                        drop_evicted_prefix_entries(self, seg)
                with self.lock:
                    if key not in self._exact_cache:
                        out = False
        self._trim_exact_to_budget()
        return out

    def _store_exact_paged(
        self,
        token_ids,
        prompt_cache,
        *,
        extra_hash,
        salt: int,
        retire: bool = False,
        has_remote: bool = False,
    ) -> bool:
        """Zero-copy exact-tier store holding one PageSpan per distinct
        (pool, lease) group (dense, window, kv8, and/or kvarn) and cloning
        remaining non-paged layers (such as SwitchRouterCache)."""
        from .page_pool import KVarNPageSpan, LayerPageSpan

        if len(token_ids) < self.exact_cache_min_tokens:
            return False
        can_disk = self.disk is not None and not has_remote
        if (self._exact_cache_max <= 0 and not can_disk) or not token_ids:
            return False
        if any(
            getattr(c, "is_paged_batch", False)
            for c in _iter_cache_leaves(prompt_cache)
        ):
            return False
        # Group active paged leaves (including inside CacheList) by (pool, lease)
        # and refuse multiple distinct leases on the same pool.
        groups: dict[int, tuple[Any, Any, list[Any]]] = {}
        for c in _iter_cache_leaves(prompt_cache):
            if getattr(c, "is_paged", False) and not getattr(c, "_dense_fallback", False):
                pid = id(c.pool)
                grp = groups.get(pid)
                if grp is None:
                    groups[pid] = (c.pool, c.lease, [c])
                else:
                    if grp[1] is not c.lease:
                        return False
                    grp[2].append(c)
        if not groups:
            return False
        token_tuple = tuple(int(t) for t in token_ids)
        plen = len(token_tuple)
        from .kv_cache import (
            CacheList,
            KVCache,
            QuantizedKVCache,
            RotatingKVCache,
            is_truncatable_kv_layer,
        )

        all_plain_kv = all(is_truncatable_kv_layer(c) for c in prompt_cache)
        for _pid, (_pool, _lease, layers) in groups.items():
            offsets = {int(getattr(c, "offset", 0) or 0) for c in layers}
            if len(offsets) != 1:
                return False
            layer_off = next(iter(offsets))
            if getattr(_pool, "pool_kind", "dense") in ("kvarn", "qsa"):
                if layer_off != plen:
                    return False
            elif _lease.window_size > 0:
                if layer_off != plen:
                    return False
            else:
                if layer_off < plen or (layer_off > plen and not all_plain_kv):
                    return False
        spans_by_pool: dict[int, Any] = {}
        retire_undos: list[tuple[Any, Any]] = []
        stored_items: list = []
        pending_clones: list = []
        disk_pinned_spans: list[Any] = []
        stored_mem = False
        stored_disk = False
        key = _apc._sequence_hash(token_tuple, salt, self.block_size)
        try:
            for pid, (pool, lease, layers) in groups.items():
                page_sz = int(pool.page_size)
                is_kvarn_pool = getattr(pool, "pool_kind", "dense") == "kvarn"
                if is_kvarn_pool:
                    sink_cap = int(getattr(layers[0], "sink_cap", 128))
                    n_sealed_set = {int(getattr(c, "n_sealed", 0)) for c in layers}
                    if len(n_sealed_set) != 1:
                        return False
                    n_sealed = next(iter(n_sealed_set))
                    rec_tokens = n_sealed * 128
                    if rec_tokens > 0:
                        n_full_pages = rec_tokens // page_sz
                        salted_hashes = (
                            tuple(
                                h
                                for _, h in block_chain(
                                    token_tuple,
                                    extra_hash,
                                    n_full_pages,
                                    page_sz,
                                    start_offset=sink_cap,
                                )
                            )
                            if n_full_pages > 0
                            else None
                        )
                        was_retired = bool(lease.retired)
                        span = pool.capture_span(
                            lease,
                            rec_tokens,
                            retire=bool(retire),
                            salted_page_hashes=salted_hashes,
                            layer_indices=tuple(int(c.layer_idx) for c in layers),
                            holder_refs=1,
                        )
                        if span is None or int(span.length) != rec_tokens:
                            if span is not None:
                                span.release()
                            if retire and not was_retired:
                                pool.unretire_lease(lease)
                            return False
                        spans_by_pool[pid] = span
                        if retire and not was_retired:
                            retire_undos.append((pool, lease))
                    else:
                        spans_by_pool[pid] = None
                    continue
                n_full_pages = len(token_tuple) // page_sz
                salted_hashes = (
                    tuple(h for _, h in block_chain(token_tuple, extra_hash, n_full_pages, page_sz))
                    if n_full_pages > 0 and lease.window_size == 0
                    else None
                )
                was_retired = bool(lease.retired)
                span = pool.capture_span(
                    lease,
                    len(token_tuple),
                    retire=bool(retire),
                    salted_page_hashes=salted_hashes,
                    layer_indices=tuple(int(c.layer_idx) for c in layers),
                    holder_refs=1,
                )
                if span is None:
                    return False
                span_cov = (
                    int(span.window_offset)
                    if span.window_size > 0
                    else int(span.length)
                )
                if span_cov != len(token_tuple):
                    span.release()
                    if retire and not was_retired:
                        pool.unretire_lease(lease)
                    return False
                spans_by_pool[pid] = span
                if retire and not was_retired:
                    retire_undos.append((pool, lease))

            from .kv_cache import BatchPoolingCache, PoolingCache
            from gmlx.models.deepseek_v4.cache import (
                DS4BatchPoolingCache,
                DS4PoolingCache,
            )

            def _exact_offset_ok(entry: Any) -> bool:
                subs = getattr(entry, "caches", None)
                if subs is not None:
                    return all(_exact_offset_ok(sub) for sub in subs)
                # Pooled caches count pooled blocks rather than token positions.
                if isinstance(
                    entry,
                    (
                        PoolingCache,
                        BatchPoolingCache,
                        DS4PoolingCache,
                        DS4BatchPoolingCache,
                    ),
                ):
                    return True
                off_e = getattr(entry, "offset", None)
                if isinstance(off_e, int) and not isinstance(off_e, bool):
                    return off_e == plen
                return True

            def _store_exact_item(c: Any) -> Any:
                if isinstance(c, CacheList):
                    sub_items: list[Any] = []
                    for sub in c.caches:
                        got = _store_exact_item(sub)
                        if got is None:
                            for prev in _iter_cache_leaves(sub_items):
                                if isinstance(prev, (LayerPageSpan, KVarNPageSpan)):
                                    prev.release()
                            return None
                        sub_items.append(got)
                    return CacheList(*sub_items)
                if getattr(c, "is_paged", False) and not getattr(
                    c, "_dense_fallback", False
                ):
                    sp = spans_by_pool[id(c.pool)]
                    if getattr(c, "is_paged_kvarn", False):
                        return c.capture_kvarn_span(
                            retire=bool(retire),
                            shared_records_span=sp,
                        )
                    sp.add_holder_ref()
                    kind = ""
                    ratio_v = 0
                    has_pos_v = False
                    n_blocks_v = 0
                    if getattr(c, "is_paged_qsa", False):
                        kind = "qsa"
                        ratio_v = int(getattr(c, "ratio", 4) or 4)
                        has_pos_v = bool(getattr(c, "_has_pos", False))
                        n_blocks_v = min(
                            int(getattr(c, "_n_blocks", 0) or 0),
                            plen // max(1, ratio_v),
                        )
                    elif getattr(c, "is_paged_hy_v4", False):
                        kind = "hy_v4"
                    elif getattr(c, "is_paged_hy_v4_flash", False):
                        kind = "hy_v4_flash"
                    elif getattr(c, "is_paged_msa", False):
                        kind = "msa"
                    elif getattr(c, "is_paged_nemochonk", False):
                        kind = "nemochonk"
                    return LayerPageSpan(
                        sp,
                        c.layer_idx,
                        max_size=int(getattr(c, "max_size", 0) or 0),
                        bits=(
                            int(getattr(c, "bits", 0) or 0)
                            if getattr(c, "is_paged_quant", False)
                            else 0
                        ),
                        group_size=(
                            int(getattr(c, "group_size", 64) or 64)
                            if getattr(c, "is_paged_quant", False)
                            else 64
                        ),
                        kind=kind,
                        ratio=ratio_v,
                        has_pos=has_pos_v,
                        n_blocks=n_blocks_v,
                        v_dtype=getattr(c, "_v_dtype", None),
                        v_heads=getattr(c, "_v_heads", None),
                        kv_quant_unsupported=bool(
                            getattr(c, "kv_quant_unsupported", False)
                        ),
                        kv_policy_exempt=bool(
                            getattr(c, "kv_policy_exempt", False)
                        ),
                    )
                miss_flag: list[bool] = []
                cloned = _apc._clone_cache_entry_for_apc(
                    c,
                    min_capacity_tokens=None,
                    eval_targets=pending_clones,
                    _remote_miss=miss_flag,
                )
                if cloned is None:
                    with self.lock:
                        if miss_flag:
                            self.stats.record_reject(
                                "remote_unavailable",
                                token_len=len(token_tuple),
                            )
                        else:
                            self.stats.record_reject(
                                "unclonable",
                                types=[type(x).__name__ for x in prompt_cache],
                                token_len=len(token_tuple),
                            )
                    return None
                is_trunc_plain = (
                    all_plain_kv
                    and isinstance(cloned, KVCache)
                    and is_truncatable_kv_layer(cloned)
                )
                if isinstance(cloned, RotatingKVCache):
                    if int(getattr(cloned, "offset", 0) or 0) != plen:
                        return None
                elif is_trunc_plain:
                    cl_off = int(getattr(cloned, "offset", 0) or 0)
                    if cl_off > plen:
                        import mlx.core as mx

                        if (
                            type(cloned) is KVCache
                            and cloned.keys is not None
                            and cloned.values is not None
                        ):
                            tk = mx.contiguous(cloned.keys[..., :plen, :])
                            tv = mx.contiguous(cloned.values[..., :plen, :])
                            cloned.keys = tk
                            cloned.values = tv
                            cloned.offset = plen
                            pending_clones.extend((tk, tv))
                        else:
                            if int(cloned.trim(cl_off - plen)) != cl_off - plen:
                                return None
                            st = cloned.state
                            if isinstance(st, tuple):
                                compacted = tuple(
                                    mx.contiguous(a)
                                    if isinstance(a, mx.array)
                                    else a
                                    for a in st
                                )
                                cloned.state = compacted
                                pending_clones.extend(
                                    a
                                    for a in compacted
                                    if isinstance(a, mx.array)
                                )
                    elif cl_off != plen:
                        return None
                elif not _exact_offset_ok(cloned):
                    return None
                return cloned

            for c in prompt_cache:
                got_item = _store_exact_item(c)
                if got_item is None:
                    return False
                stored_items.append(got_item)
            if pending_clones:
                import mlx.core as mx

                mx.eval(*pending_clones)
            disk_pins_ok = True
            if self._exact_cache_max > 0:
                with self.lock:
                    if any(
                        getattr(c, "cluster_remote", False)
                        and getattr(c, "evicted", False)
                        for c in _iter_cache_leaves(stored_items)
                    ):
                        self.stats.record_reject(
                            "remote_unavailable",
                            token_len=len(token_tuple),
                        )
                        return False
                    old = self._exact_cache.pop(key, None)
                    if old is not None:
                        _release_exact_entry(old)
                    self._exact_cache[key] = _apc.APCExactCacheEntry(
                        token_ids=token_tuple,
                        extra_hash=int(salt),
                        prompt_cache=stored_items,
                    )
                    self._exact_cache.move_to_end(key)
                    while len(self._exact_cache) > self._exact_cache_max:
                        _, evicted = self._exact_cache.popitem(last=False)
                        _release_exact_entry(evicted)
                    self.stats.exact_stores += 1
                    self.kq_record("exact", key)
                    stored_mem = True
                    if can_disk and self.disk is not None:
                        seen_dp: set[int] = set()
                        for item in _iter_cache_leaves(stored_items):
                            if isinstance(item, KVarNPageSpan) and id(item) not in seen_dp:
                                seen_dp.add(id(item))
                                if item.pin():
                                    disk_pinned_spans.append(item)
                                else:
                                    disk_pins_ok = False
                                    break
                            elif (
                                isinstance(item, LayerPageSpan)
                                and item.span is not None
                                and id(item.span) not in seen_dp
                            ):
                                seen_dp.add(id(item.span))
                                if item.span.pin():
                                    disk_pinned_spans.append(item.span)
                                else:
                                    disk_pins_ok = False
                                    break
            if can_disk and self.disk is not None and disk_pins_ok:
                try:
                    from gmlx.eval_guard import guard

                    from .kv_cache import KVCache, RotatingKVCache

                    disk_eval: list[Any] = []

                    def _apply_disk_flags(dst: Any, item: Any) -> Any:
                        if getattr(item, "kv_quant_unsupported", False):
                            setattr(dst, "kv_quant_unsupported", True)
                        if getattr(item, "kv_policy_exempt", False):
                            setattr(dst, "kv_policy_exempt", True)
                        return dst

                    def _to_disk_item(item: Any) -> Any:
                        if isinstance(item, CacheList):
                            return CacheList(
                                *[_to_disk_item(sub) for sub in item.caches]
                            )
                        if isinstance(item, KVarNPageSpan):
                            dkv = item.to_dense_kvarn(eval_arrays=False)
                            disk_eval.extend(dkv.state)
                            return _apply_disk_flags(dkv, item)
                        if isinstance(item, LayerPageSpan):
                            kind = getattr(item, "kind", "") or ""
                            if kind == "qsa":
                                from gmlx.models.qwen4_exp.model import QSAKVCache

                                hp = bool(getattr(item, "has_pos", False))
                                s_idx = (0, 1, 2, 4) if hp else (0, 1, 2)
                                arrs, off = item.materialize_streams(
                                    stream_indices=s_idx
                                )
                                qc_q = QSAKVCache(int(getattr(item, "ratio", 4) or 4))
                                if off > 0 and len(arrs) >= 3:
                                    k_q, v_q = arrs[0], arrs[1]
                                    ik_q = arrs[2].reshape(1, int(off), -1)
                                    if hp and len(arrs) >= 4:
                                        pos_q = arrs[3][0, :, : int(off), 0][:, None, :]
                                        disk_eval.extend((k_q, v_q, ik_q, pos_q))
                                        qc_q.state = (k_q, v_q, ik_q, pos_q)
                                    else:
                                        disk_eval.extend((k_q, v_q, ik_q))
                                        qc_q.state = (k_q, v_q, ik_q)
                                return _apply_disk_flags(qc_q, item)
                            if kind == "msa":
                                from gmlx.models.minimax_m3 import MSAKVCache

                                arrs, off = item.materialize_streams(
                                    stream_indices=(0, 1, 2)
                                )
                                mc = MSAKVCache()
                                if off > 0 and len(arrs) >= 3:
                                    k_m, v_m, ik_m = arrs[0], arrs[1], arrs[2]
                                    disk_eval.extend((k_m, v_m, ik_m))
                                    mc.state = (k_m, v_m, ik_m)
                                return _apply_disk_flags(mc, item)
                            if kind == "nemochonk":
                                from gmlx.models.nemochonk.cache import (
                                    NemochonkAttnCache,
                                )

                                arrs, off = item.materialize_streams(
                                    stream_indices=(0, 1, 2)
                                )
                                nc = NemochonkAttnCache()
                                if off > 0 and len(arrs) >= 3:
                                    k_n, v_n = arrs[0], arrs[1]
                                    ik_n = arrs[2].reshape(1, int(off), -1)
                                    disk_eval.extend((k_n, v_n, ik_n))
                                    nc.state = (k_n, v_n, ik_n)
                                return _apply_disk_flags(nc, item)
                            k, v, off = item.materialize()
                            if isinstance(k, tuple):
                                disk_eval.extend(k)
                                disk_eval.extend(v)
                                qc = QuantizedKVCache(
                                    group_size=int(
                                        getattr(item, "group_size", 64) or 64
                                    ),
                                    bits=int(getattr(item, "bits", 8) or 8),
                                )
                                qc.keys = k
                                qc.values = v
                                qc.offset = off
                                return _apply_disk_flags(qc, item)
                            if item.span.window_size > 0:
                                from .paged_kv import PagedWindowKVCache

                                w_c = int(
                                    getattr(item, "max_size", 0)
                                    or item.span.window_size
                                )
                                rc = PagedWindowKVCache._build_dense_window_cache(
                                    w_c, k, v, off, eval_arrays=False
                                )
                                if rc.keys is None and off > 0:
                                    rc.offset = int(off)
                                if rc.keys is not None:
                                    disk_eval.append(rc.keys)
                                    if (
                                        rc.values is not None
                                        and int(rc.values.shape[-1]) > 0
                                    ):
                                        disk_eval.append(rc.values)
                                return _apply_disk_flags(rc, item)
                            disk_eval.append(k)
                            if int(v.shape[-1]) > 0:
                                disk_eval.append(v)
                            if kind == "hy_v4":
                                from gmlx.models.hy_v4.model import HyV4KVCache

                                hc = HyV4KVCache()
                                hc.keys = k
                                hc.values = v
                                hc.offset = off
                                return _apply_disk_flags(hc, item)
                            if kind == "hy_v4_flash":
                                from gmlx.models.hy_v4_flash.model import (
                                    HyV4FlashKVCache,
                                )

                                hfc = HyV4FlashKVCache()
                                hfc.keys = k
                                hfc.values = v
                                hfc.offset = off
                                return _apply_disk_flags(hfc, item)
                            kc = KVCache()
                            kc.keys = k
                            kc.values = v
                            kc.offset = off
                            return _apply_disk_flags(kc, item)
                        return item

                    disk_cache = [_to_disk_item(item) for item in stored_items]
                    if disk_eval:
                        guard.eval(
                            *disk_eval,
                            site="apc-paged-exact-disk",
                            owner="scratch",
                        )
                    if self.disk.save_exact_cache(key, token_tuple, salt, disk_cache):
                        stored_disk = True
                        if not stored_mem:
                            with self.lock:
                                self.stats.exact_stores += 1
                except Exception as e:
                    _apc.logger.warning("APC paged exact disk save failed: %s", e)
        finally:
            for sp_dp in disk_pinned_spans:
                try:
                    sp_dp.unpin()
                except Exception:  # noqa: S110 - best-effort unpin on cleanup
                    pass
            if not stored_mem:
                for item in _iter_cache_leaves(stored_items):
                    if isinstance(item, (LayerPageSpan, KVarNPageSpan)):
                        item.release()
                for pool, lease in retire_undos:
                    pool.unretire_lease(lease)
            for sp in spans_by_pool.values():
                if sp is not None:
                    sp.release()
        if stored_mem:
            first_pool = next(iter(groups.values()))[0]
            first_pool.enforce_idle_budget()
            self._trim_exact_to_budget()
        return stored_mem or stored_disk

    def store_paged_kv_blocks(
        self,
        token_ids,
        paged_caches,
        *,
        extra_hash=0,
        skip_first_n_tokens: int = 0,
        _ckpt_disk=None,
    ):
        """Zero-copy block-tier store backed by PagedBlockHandle.

        Lifts _MAX_POOL_TENSORS for paged layers (PagedBlockHandle allocates
        zero extra Metal buffers) and schedules PageSpan-pinned disk writes.
        """
        h = _store_helpers()
        if h is None or not paged_caches:
            return []
        if any(
            getattr(c, "is_paged_window", False)
            or getattr(c, "is_paged_kvarn", False)
            or getattr(c, "is_paged_qsa", False)
            or getattr(c, "is_paged_msa", False)
            or getattr(c, "is_paged_hy_v4", False)
            or getattr(c, "is_paged_hy_v4_flash", False)
            or getattr(c, "is_paged_nemochonk", False)
            or getattr(c, "preserve_auxiliary_kv_state", False)
            or getattr(c, "is_paged_batch", False)
            for c in paged_caches
        ):
            return []
        pool = paged_caches[0].pool
        lease = paged_caches[0].lease
        if (
            not lease.admitted
            or int(getattr(lease, "window_size", 0)) > 0
            or getattr(pool, "pool_kind", "dense") != "dense"
        ):
            return []
        layer_indices = [int(c.layer_idx) for c in paged_caches]
        bs = int(self.block_size)
        page_sz = int(pool.page_size)
        if bs > page_sz or page_sz % bs != 0:
            lk = []
            lv = []
            for c in paged_caches:
                if getattr(c, "is_paged_quant", False) and hasattr(
                    c, "dequantize_for_apc"
                ):
                    dk, dv = c.dequantize_for_apc()
                    lk.append(dk)
                    lv.append(dv)
                else:
                    lk.append(c.keys)
                    lv.append(c.values)
            return self.store_kv_blocks(
                token_ids, lk, lv, extra_hash=extra_hash,
                skip_first_n_tokens=skip_first_n_tokens,
                _ckpt_disk=_ckpt_disk, paged=True,
            )

        _seed_parent = h["seed_parent"]
        _hash_tokens = h["hash_tokens"]
        _disk_block_cls = h["disk_block_cls"]
        if isinstance(extra_hash, MediaSalt):
            if skip_first_n_tokens and not self._chain_held(
                token_ids, extra_hash, skip_first_n_tokens
            ):
                skip_first_n_tokens = 0
        allow_disk = self.disk is not None and (_ckpt_disk is None or _ckpt_disk)
        n_full = min(len(token_ids), lease.offset) // bs
        skip_full = skip_first_n_tokens // bs
        new_blocks = []
        disk_blocks = []
        disk_span = None
        evicted_b = None

        try:
            with self.lock:
                parent = _seed_parent
                for i in range(skip_full):
                    chunk = tuple(int(t) for t in token_ids[i * bs:(i + 1) * bs])
                    parent = _hash_tokens(parent, chunk, salt_at(extra_hash, (i + 1) * bs))

                for i in range(skip_full, n_full):
                    chunk = tuple(int(t) for t in token_ids[i * bs:(i + 1) * bs])
                    block_salt = salt_at(extra_hash, (i + 1) * bs)
                    h2 = _hash_tokens(parent, chunk, block_salt)
                    if allow_disk and not self.disk.has(h2):
                        self.kq_record("disk", int(h2))
                        disk_blocks.append(
                            _disk_block_cls(
                                block_hash=int(h2),
                                parent_hash=int(parent),
                                extra_hash=int(block_salt),
                                token_ids=chunk,
                                source_block_idx=i,
                            )
                        )
                    existing = self.hash_table.get(h2)
                    if existing is not None and existing.token_ids == chunk:
                        new_blocks.append(self._acquire_existing(existing))
                        parent = h2
                        continue
                    if self._kernel_floor_hit():
                        self.stats.record_reject("kernel_floor", block=i, n_full=n_full)
                        if not allow_disk:
                            break
                        parent = h2
                        continue
                    b = self._evict_lru()
                    if b is None:
                        if not allow_disk:
                            break
                        parent = h2
                        continue
                    evicted_b = b
                    tok_start = i * bs
                    page_idx = tok_start // page_sz
                    row_off = tok_start % page_sz
                    handle = pool.attach_block_handle(
                        lease, page_idx, row_off, bs, layer_indices
                    )
                    if handle is None:
                        self._free_push(b)
                        evicted_b = None
                        break
                    b.set_kv_handle(handle)
                    b.block_hash = h2
                    b.token_ids = chunk
                    b.ref_cnt = 1
                    self.hash_table[h2] = b
                    new_blocks.append(b)
                    evicted_b = None
                    self.kq_record("block", h2, b)
                    self.stats.stores += 1
                    self.stats.stored_tokens += bs
                    parent = h2

                if allow_disk and disk_blocks:
                    disk_span = pool.capture_span(
                        lease,
                        n_full * bs,
                        retire=False,
                        layer_indices=layer_indices,
                    )

                self.stats.pool_used = sum(
                    1 for x in self.pool if x.block_hash is not None
                )
                self.stats.pool_bytes = int(pool.pool_bytes())  # pyright: ignore[reportAttributeAccessIssue]

            # Schedule disk writes outside self.lock so mx.eval / queue.Full
            # backpressure never blocks concurrent governor or lookup threads.
            if disk_span is not None:
                sp_d, disk_span = disk_span, None
                try:
                    self.disk.save_layer_major_blocks(
                        disk_blocks,
                        [],
                        [],
                        bs,
                        paged=True,
                        page_span=sp_d,
                        layer_indices=layer_indices,
                    )
                except Exception as e:
                    _apc.logger.warning(
                        "APC paged disk save scheduling failed: %s", e
                    )
                finally:
                    sp_d.release()

            pool.enforce_idle_budget()
            return new_blocks
        except BaseException:
            if evicted_b is not None:
                with self.lock:
                    if (
                        evicted_b.block_hash is not None
                        and self.hash_table.get(evicted_b.block_hash) is evicted_b
                    ):
                        self.hash_table.pop(evicted_b.block_hash, None)
                    evicted_b.release_components()
                    evicted_b.block_hash = None
                    evicted_b.token_ids = ()
                    evicted_b.ref_cnt = 0
                    self._free_push(evicted_b)
                    evicted_b = None
            if disk_span is not None:
                disk_span.release()
                disk_span = None
            if new_blocks:
                self.release(new_blocks)
                new_blocks.clear()
            with self.lock:
                self.stats.pool_used = sum(
                    1 for x in self.pool if x.block_hash is not None
                )
                self.stats.pool_bytes = int(pool.pool_bytes())  # pyright: ignore[reportAttributeAccessIssue]
            raise

    def lookup_prefix(self, token_ids, extra_hash=0):
        """The stock walk. A prompt with images walks ``block_chain``."""
        if not isinstance(extra_hash, MediaSalt):
            return super().lookup_prefix(token_ids, extra_hash=extra_hash)
        bs = int(self.block_size)
        with self.lock:
            matched = []
            for chunk, h in block_chain(token_ids, extra_hash,
                                        len(token_ids) // bs, bs):
                b = self.hash_table.get(h)
                if b is None or b.token_ids != chunk:
                    break
                matched.append(self._acquire_existing(b))
            n = len(matched) * bs
            if n > 0:
                self.stats.hits += 1
                self.stats.matched_tokens += n
            else:
                self.stats.misses += 1
            return matched, n

    def lookup_prefix_disk_cache(self, token_ids, extra_hash=0,
                                 max_prefix_tokens=None, min_prefix_tokens=0,
                                 allow_memory_overlap=False,
                                 *, dense_only: bool = False):
        """The stock disk restore. A prompt with images walks
        ``block_chain`` and checks each shard block's salt against the
        salt at its end."""
        pool = getattr(self, "kv_pool", None)
        use_pool = (
            pool
            if (
                not dense_only
                and pool is not None
                and getattr(pool, "pool_kind", "dense") == "dense"
            )
            else None
        )
        if not isinstance(extra_hash, MediaSalt) and use_pool is None:
            from gmlx.memory.peaks import gpu_work_scope

            with gpu_work_scope(self, "apc"):
                return super().lookup_prefix_disk_cache(
                    token_ids, extra_hash=extra_hash,
                    max_prefix_tokens=max_prefix_tokens,
                    min_prefix_tokens=min_prefix_tokens,
                    allow_memory_overlap=allow_memory_overlap)
        disk = self.disk
        if disk is None:
            return None, 0
        bs = int(self.block_size)
        with self.lock:
            if self._disk_min_free_ram_bytes > 0:
                free_now = _apc._free_ram_bytes()
                if (free_now is not None
                        and free_now < self._disk_min_free_ram_bytes):
                    _apc.logger.info(
                        "APC: skipping disk prompt-cache restore "
                        "(free RAM %.1f GB < %.1f GB)",
                        free_now / (1 << 30),
                        self._disk_min_free_ram_bytes / (1 << 30),
                    )
                    return None, 0
            n_full = len(token_ids) // bs
            if max_prefix_tokens is not None and max_prefix_tokens > 0:
                n_full = min(n_full, int(max_prefix_tokens) // bs)
            hashes, chunks = [], []
            for chunk, h in block_chain(token_ids, extra_hash, n_full, bs):
                # A prefix the pool holds restores from the pool.
                b = self.hash_table.get(h)
                if (not allow_memory_overlap and b is not None
                        and b.token_ids == chunk):
                    return None, 0
                if not disk.has(h):
                    break
                hashes.append(h)
                chunks.append(chunk)
            matched = len(hashes) * bs
            if not hashes or matched <= min_prefix_tokens:
                return None, 0
        from gmlx.memory.peaks import gpu_work_scope

        with gpu_work_scope(self, "apc"):
            if not self._make_room(2 * disk.prefix_cache_bytes(hashes)):
                with self.lock:
                    self.stats.memory_skips += 1
                return None, 0
            loaded = disk.load_layer_major_prefix(hashes)
        if loaded is None:
            return None, 0
        keys, values, metadatas = loaded
        if len(metadatas) != len(chunks):
            return None, 0
        for i, (chunk, meta) in enumerate(zip(chunks, metadatas)):
            try:
                stored = tuple(int(x) for x in
                               meta.get("token_ids", "").split(",") if x)
                stored_extra = int(meta.get("extra_hash", "0"))
            except (TypeError, ValueError):
                return None, 0
            if (stored != chunk
                    or stored_extra != int(salt_at(extra_hash,
                                                   (i + 1) * bs))):
                return None, 0
        pool_qcfg = getattr(use_pool, "kv_quant_config", None) if use_pool is not None else None
        disk_qcfg = (
            {
                "bits": int(pool_qcfg["bits"]),
                "group_size": int(pool_qcfg.get("group_size", 64)),
            }
            if isinstance(pool_qcfg, dict) and pool_qcfg.get("scheme") == "uniform"
            else None
        )
        warm = _apc.make_warm_kv_cache_from_layers(
            keys, values, matched, kv_quant_config=disk_qcfg, kv_pool=use_pool
        )
        self._prefill_reserve_bytes = self.memory_plan.observe_cache(
            warm, matched)
        with self.lock:
            self.stats.disk_hits += len(hashes)
            self.stats.hits += 1
            self.stats.matched_tokens += matched
        return warm, matched

    def store_ckpt_blocks(self, token_ids, layer_keys, layer_values,
                          *, extra_hash=0, disk=True, eval_async=False,
                          paged=False):
        """Block store for checkpoint chains, always per-block. The
        layer-major branch would return no blocks (an unpinnable record)
        and clone the whole prefix into the 2-slot exact LRU. disk=False
        keeps a chain memory-only (the window chain's position salt makes
        its disk shards undedupable). ``eval_async``: the block copies are
        submitted, not waited for (a memory-only chain)."""
        return self.store_kv_blocks(
            token_ids, layer_keys, layer_values, extra_hash=extra_hash,
            _ckpt_disk=bool(disk), _eval_async=bool(eval_async),
            paged=paged)

    @staticmethod
    def _kernel_floor_hit() -> bool:
        """True when the memory not wired sits below the floor the
        installed governor armed (0 without a governor, so CLI paths and
        tests never stop a store). A block store runs as one
        uninterrupted call between governed ticks (~30 s for an
        80k-token row), so it checks the floor itself per block and
        stops storing rather than wiring the box past it. MLX's cache is
        cleared first when a take of peer bytes landed since the last
        clear, as its buffers may read as wired."""
        from gmlx.memory import reclaim as cluster_memory
        from gmlx.memory.kernel import unwired_bytes
        from gmlx.memory.policy import armed_kernel_floor_bytes

        floor = armed_kernel_floor_bytes()
        if floor <= 0:
            return False
        cluster_memory.clear_if_dirty()
        unw = unwired_bytes()
        return unw is not None and unw < floor

    def store_kv_blocks(self, token_ids, layer_keys, layer_values,
                        *, extra_hash=0, skip_first_n_tokens=0,
                        _ckpt_disk=None, _eval_async=False, paged=False):
        """The block store, with each block of a prompt with images keyed
        on the salt at its end (``block_chain``). A warm turn may have
        restored its prefix from another tier, or from blocks evicted
        since. The chain then lacks the blocks it skips, so the store
        covers the whole prompt."""
        if isinstance(extra_hash, MediaSalt):
            if skip_first_n_tokens and not self._chain_held(
                    token_ids, extra_hash, skip_first_n_tokens):
                skip_first_n_tokens = 0
        return self._store_kv_blocks_copy(
            token_ids, layer_keys, layer_values, extra_hash=extra_hash,
            skip_first_n_tokens=skip_first_n_tokens, _ckpt_disk=_ckpt_disk,
            eval_async=_eval_async, paged=paged)

    def _chain_held(self, token_ids, extra_hash, n_tokens: int) -> bool:
        """Whether ``block_chain`` holds every block of the first
        ``n_tokens``, in the pool or on disk."""
        if _store_helpers() is None:
            return False
        bs = int(self.block_size)
        with self.lock:
            for chunk, h in block_chain(token_ids, extra_hash,
                                        n_tokens // bs, bs):
                b = self.hash_table.get(h)
                if ((b is None or b.token_ids != chunk)
                        and not (self.disk is not None
                                 and self.disk.has(h))):
                    return False
        return True

    def _store_kv_blocks_copy(self, token_ids, layer_keys, layer_values,
                              *, extra_hash=0, skip_first_n_tokens=0,
                              _ckpt_disk=None, eval_async=False, paged=False):
        from gmlx.memory.peaks import gpu_work_scope

        with gpu_work_scope(self, "apc"):
            return self._store_kv_blocks_copy_body(
                token_ids, layer_keys, layer_values,
                extra_hash=extra_hash,
                skip_first_n_tokens=skip_first_n_tokens,
                _ckpt_disk=_ckpt_disk,
                eval_async=eval_async,
                paged=paged,
            )

    def _store_kv_blocks_copy_body(self, token_ids, layer_keys, layer_values,
                                   *, extra_hash=0, skip_first_n_tokens=0,
                                   _ckpt_disk=None, eval_async=False,
                                   paged=False):
        import mlx.core as mx

        h = _store_helpers()
        if h is None:
            # The stock store keys every block on the whole prompt's salt,
            # which the per-block lookups never read: a miss, not a wrong
            # restore.
            out = super().store_kv_blocks(
                token_ids, layer_keys, layer_values,
                extra_hash=int(extra_hash),
                skip_first_n_tokens=skip_first_n_tokens,
                **({"paged": True} if paged else {}))
            # The upstream base store has the same inline exact branch.
            self._trim_exact_to_budget()
            return out
        is_ckpt = _ckpt_disk is not None
        allow_disk = self.disk is not None and (_ckpt_disk is None
                                                or _ckpt_disk)
        _clone_lm = h["clone_lm"]
        _seq_hash = h["seq_hash"]
        _entry_cls = h["entry_cls"]
        _seed_parent = h["seed_parent"]
        _hash_tokens = h["hash_tokens"]
        _disk_block_cls = h["disk_block_cls"]
        _nbytes = h["nbytes"]
        eval_chunk_blocks = env_int("GMLX_APC_STORE_EVAL_CHUNK", 32)

        size = _nbytes(layer_keys + layer_values)
        self._prefill_reserve_bytes = self.memory_plan.observe_kv(
            layer_keys, layer_values, live_bytes=size)
        # Reserve no more than the pool can retain. Larger requests
        # continue directly to disk once the byte budget is exhausted.
        per_token_bytes = (size / max(1, layer_keys[0].shape[2])
                           if layer_keys else 0)
        block_bytes = int(per_token_bytes * self.block_size)
        compact_tokens = (
            max(0, (len(token_ids) - self.exact_cache_guard_tokens)
                // self.block_size) * self.block_size)
        compact_size = int(compact_tokens * per_token_bytes)
        # A ckpt store never takes the layer-major branch below, so its
        # admission is the per-block pool share.
        want_compact = (
            not is_ckpt
            and self._layer_major_memory_min_tokens > 0
            and self._exact_cache_max > 0
            and compact_tokens >= self._layer_major_memory_min_tokens
        )
        admission = min(
            self.memory_max_bytes,
            compact_size if want_compact
            else min(size, self.num_blocks * block_bytes),
        )
        can_store_memory = self.memory_max_bytes > 0 and self._make_room(
            admission, retain_bytes=admission)

        with self.lock:
            memory_slots = (
                max(0, self.memory_max_bytes - self._resident_bytes_locked())
                // max(1, block_bytes)
                if can_store_memory else 0)
            n_full = len(token_ids) // self.block_size
            skip_full = skip_first_n_tokens // self.block_size
            full_prefix_tokens = n_full * self.block_size
            guarded_prefix_tokens = max(
                0, len(token_ids) - self.exact_cache_guard_tokens
            )
            layer_major_prefix_tokens = min(
                full_prefix_tokens,
                (guarded_prefix_tokens // self.block_size) * self.block_size,
            )
            new_blocks = []
            disk_blocks = []
            per_block_tensors = KVBlockHandle.count_parts(
                layer_keys, layer_values)
            token_tuple = tuple(
                int(t) for t in token_ids[:layer_major_prefix_tokens])
            layer_major_stored = False
            if (
                not is_ckpt
                and self._layer_major_memory_min_tokens > 0
                and self._exact_cache_max > 0
                and can_store_memory
                and compact_size <= admission
                and layer_major_prefix_tokens
                >= self._layer_major_memory_min_tokens
            ):
                copied = _clone_lm(
                    layer_keys,
                    layer_values,
                    layer_major_prefix_tokens,
                )
                if copied is not None:
                    # The entry keys on the salt at its length, as
                    # store_exact_cache keys one.
                    entry_salt = int(salt_at(extra_hash,
                                             layer_major_prefix_tokens))
                    key = _seq_hash(token_tuple, entry_salt, self.block_size)
                    old = self._exact_cache.pop(key, None)
                    if old is not None:
                        _release_exact_entry(old)
                    self._exact_cache[key] = _entry_cls(
                        token_ids=token_tuple,
                        extra_hash=entry_salt,
                        prompt_cache=copied,
                    )
                    self._exact_cache.move_to_end(key)
                    while len(self._exact_cache) > self._exact_cache_max:
                        _, evicted = self._exact_cache.popitem(last=False)
                        _release_exact_entry(evicted)
                    self.stats.exact_stores += 1
                    self.kq_record("exact", key)
                    layer_major_stored = True
                    # Inline exact entry: enforce the byte budget here
                    # too, not just in store_exact_cache (lock is an
                    # RLock, safe to re-enter).
                    self._trim_exact_to_budget()
            # Each block hashes under the salt at its end (block_chain).
            parent = _seed_parent
            for i in range(skip_full):
                chunk = tuple(
                    int(t)
                    for t in token_ids[
                        i * self.block_size:(i + 1) * self.block_size]
                )
                parent = _hash_tokens(
                    parent, chunk,
                    salt_at(extra_hash, (i + 1) * self.block_size))

            # Deferred-eval accumulator (the only change vs stock).
            pending = []
            unflushed_blocks = []
            evicted_b = None

            def _flush_pending(force=False):
                if not pending:
                    return
                if force or (eval_chunk_blocks > 0 and len(pending)
                             >= eval_chunk_blocks * per_block_tensors):
                    if eval_async:
                        # One buffer: under the prefill caps each block
                        # would be its own, each waiting on the in-flight
                        # forward.
                        from gmlx.serve.cb_phase import one_buffer
                        with one_buffer():
                            mx.async_eval(pending)
                    else:
                        mx.eval(pending)
                    pending.clear()
                    unflushed_blocks.clear()

            try:
                for i in range(skip_full, n_full):
                    chunk = tuple(
                        int(t)
                        for t in token_ids[
                            i * self.block_size:(i + 1) * self.block_size]
                    )
                    block_salt = salt_at(extra_hash, (i + 1) * self.block_size)
                    h2 = _hash_tokens(parent, chunk, block_salt)
                    if allow_disk and not self.disk.has(h2):
                        self.kq_record("disk", int(h2))
                        disk_blocks.append(
                            _disk_block_cls(
                                block_hash=int(h2),
                                parent_hash=int(parent),
                                extra_hash=int(block_salt),
                                token_ids=chunk,
                                source_block_idx=i,
                            )
                        )
                    if layer_major_stored:
                        parent = h2
                        continue
                    existing = self.hash_table.get(h2)
                    if existing is not None and existing.token_ids == chunk:
                        acquired = self._acquire_existing(existing)
                        new_blocks.append(acquired)
                        parent = h2
                        continue
                    if memory_slots <= 0:
                        parent = h2
                        continue
                    if (
                        self._max_pool_tensors > 0
                        and per_block_tensors > 0
                        and (len(self.hash_table) + 1) * per_block_tensors
                        > self._max_pool_tensors
                    ):
                        _apc.logger.debug(
                            "APC pool tensor limit reached; skipping memory "
                            "store at block %d/%d",
                            i,
                            n_full,
                        )
                        if not allow_disk:
                            break
                        parent = h2
                        continue
                    if self._kernel_floor_hit():
                        self.stats.record_reject(
                            "kernel_floor", block=i, n_full=n_full)
                        _apc.logger.warning(
                            "APC store stopped at block %d/%d: memory not "
                            "wired below the governor floor", i, n_full)
                        if not allow_disk:
                            break
                        parent = h2
                        continue
                    b = self._evict_lru()
                    if b is None:
                        _apc.logger.debug(
                            "APC pool exhausted; skipping memory store at "
                            "block %d/%d",
                            i,
                            n_full,
                        )
                        if not allow_disk:
                            break
                        parent = h2
                        continue
                    evicted_b = b
                    start = i * self.block_size
                    end = start + self.block_size
                    # set_kv copies the slices into the block's own stacked
                    # buffer, decoupled from the caller's cache, which
                    # mlx.clear_cache may release after generation. The copies
                    # are lazy here; _flush_pending materializes them in chunks
                    # and always before return.
                    b.set_kv([k[..., start:end, :] for k in layer_keys],
                             [v[..., start:end, :] for v in layer_values])
                    pending.extend(b.kv_handle().parts or ())
                    _flush_pending()
                    b.block_hash = h2
                    b.token_ids = chunk
                    b.ref_cnt = 1
                    self.hash_table[h2] = b
                    new_blocks.append(b)
                    if pending:
                        unflushed_blocks.append(b)
                    evicted_b = None
                    self.kq_record("block", h2, b)
                    memory_slots -= 1
                    self.stats.stores += 1
                    self.stats.stored_tokens += self.block_size
                    parent = h2
                _flush_pending(force=True)
                if allow_disk and disk_blocks:
                    try:
                        # The shard crosses to the disk writer thread; hand it
                        # evaluated arrays only (loop paths that skip the slab
                        # copies leave these lazy). Owned survivors: the slices
                        # are the live generation's KV, retained by the prompt
                        # cache; the guard drains before this handler continues.
                        # The writer counts disk_writes through its callbacks.
                        from gmlx.eval_guard import guard
                        guard.eval(*(list(layer_keys) + list(layer_values)),
                                   site="apc-disk-save", owner="owned")
                        self.disk.save_layer_major_blocks(
                            disk_blocks, layer_keys, layer_values, self.block_size,
                            paged=bool(paged),
                        )
                    except Exception as e:
                        _apc.logger.warning(
                            "APC disk save scheduling failed: %s", e)
            except BaseException:
                if evicted_b is not None:
                    if (
                        evicted_b.block_hash is not None
                        and self.hash_table.get(evicted_b.block_hash) is evicted_b
                    ):
                        self.hash_table.pop(evicted_b.block_hash, None)
                    evicted_b.release_components()
                    evicted_b.block_hash = None
                    evicted_b.token_ids = ()
                    evicted_b.ref_cnt = 0
                    self._free_push(evicted_b)
                    evicted_b = None
                for ub in unflushed_blocks:
                    if (
                        ub.block_hash is not None
                        and self.hash_table.get(ub.block_hash) is ub
                        and ub.ref_cnt == 1
                    ):
                        self.hash_table.pop(ub.block_hash, None)
                        ub.block_hash = None
                        ub.token_ids = ()
                        ub.release_components()
                for nb in new_blocks:
                    self._release_one(nb)
                new_blocks.clear()
                self.stats.pool_used = sum(
                    1 for x in self.pool if x.block_hash is not None)
                self.stats.pool_bytes = int(  # pyright: ignore[reportAttributeAccessIssue]
                    self.stats.pool_used * self.block_size
                    * getattr(self, "_pool_per_token_bytes", 0))
                raise
            self.stats.pool_used = sum(
                1 for x in self.pool if x.block_hash is not None)
            self.stats.pool_bytes = int(  # pyright: ignore[reportAttributeAccessIssue]
                self.stats.pool_used * self.block_size
                * getattr(self, "_pool_per_token_bytes", 0))
            return new_blocks


# The pool is the cheapest use of free RAM (recompute avoided) and it
# self-registers with the governor as evictable, so it can take a large
# share: pressure reclaims it before any request is shed.
_POOL_BUDGET_FRACTION = 0.5
_EXACT_BUDGET_FRACTION = 0.15
# The pool's block in tokens. It reads no memory figure, so a model takes
# the same block on every boot.
_BLOCK_TOKENS = 128
_BLOCK_SIZES = (16, 32, 64, 128)
# The pool never shrinks below this many tokens of blocks.
_FLOOR_TOKENS = 32768
# APC_MAX_POOL_TENSORS default: the Metal resource ceiling the pool and the
# store guard keep under.
_MAX_POOL_TENSORS = 450000


def _max_pool_tensors() -> int:
    """APC_MAX_POOL_TENSORS, read as the vendored store guard reads it:
    0 means no cap."""
    return max(0, int(os.environ.get("APC_MAX_POOL_TENSORS",
                                     _MAX_POOL_TENSORS)))


def _cache_room_bytes(budget: float, *, exclude_bytes: float = 0.0) -> float:
    """The working budget left to the prompt cache: ``budget`` less the
    weights held now (optionally excluding ``exclude_bytes`` already owned by
    the caller's resident slabs before clamping at zero). The pool's share is
    _POOL_BUDGET_FRACTION of this."""
    import mlx.core as mx

    from gmlx.gen.prefill_decay import (
        streamed_tracked_bytes,
        untracked_weight_bytes,
    )

    from gmlx.stream.table_hold import reclaimable_bytes

    # A table held in memory is room: a reclaim drops it before the
    # prompt cache gives any (``_make_room``).
    held = (float(mx.get_active_memory()) + untracked_weight_bytes()
            - streamed_tracked_bytes() - reclaimable_bytes()
            - max(0.0, float(exclude_bytes)))
    return max(0.0, budget - held)


def _sliding_windows(costs) -> set:
    from gmlx.serve.mem_preflight import FixedRows, StepTokens

    other = (bool, FixedRows, StepTokens)
    return {int(w) for w, _b in costs
            if isinstance(w, int) and not isinstance(w, other)}


def _auto_block_size(model_path):
    """_BLOCK_TOKENS, or the largest of _BLOCK_SIZES under it that divides
    every sliding window, so rotating layers keep their checkpoints. It
    reads the model's header only. None keeps the stock default (non-GGUF
    path, unreadable header, or no size above the stock 16 divides the
    windows)."""
    if not model_path:
        return None
    try:
        from gmlx.commands.tool_preflight import _kv_costs, _shards, _synth_config

        cfg = _synth_config(_shards(str(model_path))[0])
        costs = _kv_costs(cfg) if cfg else None
        if not costs:
            return None
        windows = _sliding_windows(costs)
        bs = max((s for s in _BLOCK_SIZES if s <= _BLOCK_TOKENS
                  and all(w % s == 0 for w in windows)),
                 default=_apc.DEFAULT_BLOCK_SIZE)
        return bs if bs > _apc.DEFAULT_BLOCK_SIZE else None
    except Exception:
        _log.debug("APC block-size derivation skipped", exc_info=True)
        return None


def _floor_blocks(block_size: int) -> int:
    """Blocks of ``block_size`` that hold _FLOOR_TOKENS."""
    return -(-_FLOOR_TOKENS // max(1, block_size))


# Seconds a cached ``vm_stat`` free-RAM read stays valid when the mach read
# is unavailable.
_FREE_RAM_TTL_S = 1.0


def _cached_free_ram(read, ttl=_FREE_RAM_TTL_S, clock=time.monotonic):
    """``read`` called at most once per ``ttl`` seconds; the value in
    between is the last reading. ``invalidate()`` drops the reading."""
    last: list = [None, None]

    def free_ram_bytes():
        now = clock()
        if last[0] is None or now - last[0] >= ttl:
            last[0], last[1] = now, read()
        return last[1]

    def invalidate():
        last[0] = None

    free_ram_bytes.__dict__["_gmlx_cached"] = True
    free_ram_bytes.__dict__["invalidate"] = invalidate
    return free_ram_bytes


def _invalidate_free_ram() -> None:
    """Drop the cached free-RAM reading, if the bound read is cached."""
    invalidate = getattr(_apc._free_ram_bytes, "invalidate", None)
    if callable(invalidate):
        invalidate()


def _vm_stat_free_ram_bytes() -> int | None:
    """free + inactive from ``/usr/bin/vm_stat``, as stock parses it, or
    None. The absolute path keeps the program on PATH out, and
    ``close_fds=False`` lets Python start it with posix_spawn, with no
    fork beside a Metal-mapped arena."""
    import re
    import subprocess

    try:
        out = subprocess.run(["/usr/bin/vm_stat"], capture_output=True, text=True,
                             timeout=1.0, close_fds=False).stdout
    except Exception:
        return None
    size = re.search(r"page size of (\d+) bytes", out)
    free = re.search(r"^Pages free:\s+(\d+)\.", out, re.MULTILINE)
    inactive = re.search(r"^Pages inactive:\s+(\d+)\.", out, re.MULTILINE)
    if size is None or free is None or inactive is None:
        return None
    return (int(free.group(1)) + int(inactive.group(1))) * int(size.group(1))


def _free_ram_bytes() -> int | None:
    """free + inactive, the free memory that the disk-restore gate reads:
    from the mach counters, or from ``/usr/bin/vm_stat`` when the mach read
    fails. None when neither gives it."""
    from gmlx.memory import kernel as kernel_vm

    got = kernel_vm.available_bytes()
    return got if got is not None else _vm_stat_free_ram_bytes()


def _install_fork_free_free_ram() -> None:
    """Rebind ``apc._free_ram_bytes`` to :func:`_free_ram_bytes`, which
    reads the mach counters in process. Stock reads it at the exact
    disk-restore gates and for the memory headroom in every ``_make_room``,
    and shells out to ``vm_stat`` without psutil: a fork beside a
    Metal-mapped decode arena copies the arena before the exec, and the
    ``vm_stat`` it runs is the one on PATH, which can be a program that a
    container client wrote. Without the mach counters the rebound read runs
    ``/usr/bin/vm_stat`` behind a cache, at most once per
    ``_FREE_RAM_TTL_S``. The stock read never stays bound."""
    from gmlx.memory import kernel as kernel_vm

    stock = getattr(_apc, "_free_ram_bytes", None)
    if (stock is None or stock is _free_ram_bytes
            or wrapped_with(stock, "_gmlx_cached")):
        return
    if kernel_vm.snapshot() is not None:
        _apc._free_ram_bytes = _free_ram_bytes
    else:
        _apc._free_ram_bytes = _cached_free_ram(_vm_stat_free_ram_bytes)


def build_apc_manager(model_namespace=None, rope_override=None):
    """Build the gmlx APC manager from the env vars ``from_env`` reads.

    Gated on ``GMLX_APC_ENABLED``, which the residency build window sets to
    the effective ``APC_ENABLED`` value (config-over-ambient) before pinning
    the stock var to ``0``. Absent gate (a non-pooled embedding of the
    bridge) builds nothing, and stock wiring applies there untouched. The knob
    vars keep their stock names and parsing: ``APC_BLOCK_SIZE``,
    ``APC_NUM_BLOCKS``, and the ``APC_DISK_*`` family. The disk namespace
    is ``APC_DISK_NAMESPACE`` when set, else the model path, with the rope
    scaling the model path's header and the options resolve
    (``rope_scaling.cache_suffix``) folded in.
    """
    if os.environ.get("GMLX_APC_ENABLED") != "1":
        return None
    env_bs = os.environ.get("APC_BLOCK_SIZE")
    block_size = (int(env_bs) if env_bs else
                  _auto_block_size(model_namespace)
                  or _apc.DEFAULT_BLOCK_SIZE)
    env_nb = os.environ.get("APC_NUM_BLOCKS")
    num_blocks = int(env_nb) if env_nb else _floor_blocks(block_size)

    disk = None
    disk_path = os.environ.get("APC_DISK_PATH")
    if disk_path:
        from gmlx.load.rope_scaling import cache_suffix

        ns = (os.environ.get("APC_DISK_NAMESPACE") or model_namespace
              or "default") + cache_suffix(model_namespace or "",
                                           rope_override)
        max_gb = float(os.environ.get("APC_DISK_MAX_GB", 0))
        max_bytes = int(max_gb * (1 << 30)) if max_gb > 0 else None
        workers = int(os.environ.get("APC_DISK_WORKERS", "1"))
        try:
            disk = _apc.DiskBlockStore(
                Path(disk_path).expanduser(),
                namespace=ns,
                num_workers=workers,
                max_bytes=max_bytes,
            )
            cap_str = f"{max_gb:.1f} GB" if max_bytes else "unbounded"
            _log.info("APC disk tier at %s (ns=%s, cap=%s)",
                      disk.dir, ns, cap_str)
        except Exception as e:
            _log.warning("APC disk tier disabled (init failed): %s", e)

    _log.info(
        "APC enabled (block_size=%d, num_blocks=%d, disk=%s, gmlx manager)",
        block_size, num_blocks, bool(disk),
    )
    # The kvarn wire salt is applied later, at residency's post-load
    # manager pairing (kvarn_apc.apply_kvarn_salt): it is gated on an
    # actual-conversion probe, and this build runs before the model
    # loads, so there is nothing to probe yet.
    _install_fork_free_free_ram()
    return GmlxAPCManager(
        num_blocks=num_blocks, block_size=block_size, disk=disk)
