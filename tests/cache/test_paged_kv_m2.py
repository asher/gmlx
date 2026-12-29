"""Milestone 2 test suite for dense paged KV cache (GMLX_KV_PAGED=dense).

Covers PagePool core (extent schedule, 1-page fit floor, 2^31 region ceiling,
partial-alloc rollback, Metal residency, placement & far-end admission,
shortfall ladder, quarantine/epochs, cross-stream drain, idle compaction,
unified reverse holder map), PagedKVCache & RowLease (parity vs KVCache,
interleaved slab writes, raising setters, restore_dense_kv, trim/commit,
rollback moves, prepare_paged_capacity, paged_no_grow, cursor snapshot/restore,
adopted-boundary-page abort, MLA bind refusal, Q11a join conversion), draft
loop commit() wiring, all 3 APC tiers + L0 spans (with lookup->restore pin),
Q14(a) salted hash dedup (media-salt isolation, stale-index re-registration,
refcount safety, multi-turn adoption + 1x pressure dedup), disk tier
PageSpan-pinned write + scatter restore with writer paused, governor
integration, GMLX_KV_PAGED_AUDIT=1 NaN checks, and the 9-arch synthetic seam.
"""

from __future__ import annotations

import copy
import gc
import pickle
import threading
import types
from pathlib import Path

import mlx.core as mx
import mlx.nn as nn
import mlx_kquant as kq
import pytest

from gmlx._vendor.mlx_vlm import apc as _apc
from gmlx._vendor.mlx_vlm.generate import ar as _ar
from gmlx.cache.apc_manager import GmlxAPCManager, block_chain
from gmlx.cache.kv_cache import (
    ArraysCache,
    BatchKVCache,
    KVCache,
    RotatingKVCache,
    is_plain_kv_cache,
    make_prompt_cache,
    release_prompt_cache,
)
from gmlx.cache.media_salt import MediaSalt
from gmlx.cache.page_pool import (
    PAGE_FREE,
    PAGE_LIVE,
    PagePool,
    PagedBlockHandle,
    choose_page_size,
    compute_extent_schedule,
    compute_soft_tail_pages,
    decode_page_id,
    paged_dense_enabled,
    paged_kv_modes,
)
from gmlx.cache.paged_kv import (
    PagedKVCache,
    build_page_pool_for_model,
    commit_prompt_cache,
    has_paged_layers,
    kq_has_paged_pool_ops,
    paged_no_grow,
    prepare_paged_capacity,
    queue_release_prompt_cache,
    restore_disk_layers_to_paged,
)
from gmlx.cache.prefix_cache import SpecPrefixCache
from gmlx.cache.snapshot import ckpt_lookup, ckpt_store, retirement_store

_NEEDS_KQ_POOL = pytest.mark.skipif(
    not kq_has_paged_pool_ops(kq),
    reason="needs a kq build with KVStream, kv_append_strided, and kv_pool_* ops",
)


def _make_streams(n_layers: int = 2, heads: int = 2, dim: int = 16, dtype=mx.float16):
    return [
        [kq.KVStream(heads, dim, 1, dtype), kq.KVStream(heads, dim, 1, dtype)]
        for _ in range(n_layers)
    ]


def _make_pool(
    n_layers: int = 2,
    *,
    page_size: int = 128,
    budget_pages: int = 32,
    heads: int = 2,
    dim: int = 16,
    dtype=mx.float16,
    context_length: int = 2048,
    headroom_fn=None,
) -> PagePool:
    streams = _make_streams(n_layers, heads=heads, dim=dim, dtype=dtype)
    # Exact bytes per page: 2 streams * heads * page_size * dim * 2 bytes.
    bpp = n_layers * 2 * heads * page_size * dim * 2
    return PagePool(
        num_layers=n_layers,
        page_size=page_size,
        context_length=context_length,
        budget_bytes=budget_pages * bpp,
        layer_streams=streams,
        headroom_fn=headroom_fn,
        layout_sig=("test", page_size, n_layers),
    )


def _rand_kv(n: int, heads: int = 2, dim: int = 16, seed: int = 0, dtype=mx.float16):
    key = mx.random.key(seed)
    k1, k2 = mx.random.split(key)
    k = mx.random.normal((1, heads, n, dim), key=k1).astype(dtype)
    v = mx.random.normal((1, heads, n, dim), key=k2).astype(dtype)
    mx.eval(k, v)
    return k, v


def _wrap_stack(pool: PagePool, n_layers: int = 2) -> list[PagedKVCache]:
    return pool.wrap_prompt_cache([KVCache() for _ in range(n_layers)])


# ---------------------------------------------------------------------------
# 1. PagePool core: schedule, ceiling, residency, placement, shortfall, drain
# ---------------------------------------------------------------------------


class TestPagePoolCore:
    def test_env_flags_and_page_size_policy(self, monkeypatch):
        monkeypatch.delenv("GMLX_KV_PAGED", raising=False)
        assert not paged_dense_enabled()
        assert paged_kv_modes() == frozenset()

        monkeypatch.setenv("GMLX_KV_PAGED", "dense")
        assert paged_dense_enabled()
        assert paged_kv_modes() == frozenset(("dense",))

        monkeypatch.setenv("GMLX_KV_PAGED", "off")
        assert not paged_dense_enabled()

        assert choose_page_size(65_536) == 256
        assert choose_page_size(147_456) == 128
        assert choose_page_size(100_001) == 128
        with pytest.raises(ValueError):
            choose_page_size(65_536, override=64)

        assert kq_has_paged_pool_ops(types.SimpleNamespace()) is False
        monkeypatch.setenv("GMLX_KV_PAGED", "dense")
        monkeypatch.setattr("gmlx.cache.paged_kv.kq_has_paged_pool_ops", lambda _kq=None: False)
        assert build_page_pool_for_model(types.SimpleNamespace()) is None

    @_NEEDS_KQ_POOL
    def test_extent_schedule_and_region_ceiling(self):
        sched = compute_extent_schedule(budget_pages=256, max_pages_by_ceiling=1024)
        assert len(sched) == 16
        assert sched[0] == 1
        assert sched[1] == 1
        assert sched[2] == 2
        assert sched[3] == 4
        assert sched[4] == 8
        assert sched[5] == 16
        assert sched[6] == 32
        assert sched[-1] == 32

        # Region ceiling clamps cap (2^31-1 elems).
        clamped = compute_extent_schedule(budget_pages=4096, max_pages_by_ceiling=8)
        assert max(clamped) == 8
        assert min(clamped) >= 1

        # Pool computes 2^31 ceiling from widest stream.
        big_stream = [kq.KVStream(64, 512, 1, mx.uint8)]
        pool = PagePool(
            num_layers=1,
            page_size=256,
            budget_bytes=1 << 34,
            layer_streams=[big_stream],
        )
        try:
            # 64 * 256 * 512 = 8,388,608 elems/page -> floor((2^31 - 1)/8,388,608) = 255
            assert pool.max_pages_by_ceiling() == ((1 << 31) - 1) // (64 * 256 * 512)
        finally:
            pool.close()

    @_NEEDS_KQ_POOL
    def test_one_page_fit_floor_and_partial_alloc_rollback(self, monkeypatch):
        # Headroom allows only 1 page -> fit fallback allocates 1-page extent.
        streams = _make_streams(2, heads=2, dim=16)
        bpp = 2 * 2 * 2 * 128 * 16 * 2
        pool = PagePool(
            num_layers=2,
            page_size=128,
            budget_bytes=64 * bpp,
            layer_streams=streams,
            headroom_fn=lambda: bpp,  # exactly 1 page fits
        )
        try:
            ext = pool._allocate_extent(4)
            assert ext is not None
            assert ext.num_pages == 1
        finally:
            pool.close()

        # Partial-allocation rollback: fail on layer 1 when attempt > 1, succeed at 1.
        pool2 = _make_pool(n_layers=3, page_size=128, budget_pages=32)
        orig_alloc = pool2._alloc_extent_layer_slab
        calls = []

        def flaky_alloc(ext, li):
            calls.append((ext.num_pages, li))
            if ext.num_pages > 1 and li == 1:
                raise MemoryError("simulated OOM on layer 1")
            return orig_alloc(ext, li)

        monkeypatch.setattr(pool2, "_alloc_extent_layer_slab", flaky_alloc)
        try:
            ext = pool2._allocate_extent(4)
            assert ext is not None
            assert ext.num_pages == 1
            assert all(s is not None for s in ext.slabs)
            assert any(n > 1 and li == 1 for n, li in calls)
        finally:
            pool2.close()

    @_NEEDS_KQ_POOL
    def test_residency_lifecycle(self):
        pool = _make_pool(n_layers=1, page_size=128, budget_pages=8)
        try:
            if mx.metal.is_available() and hasattr(kq, "residency_insert"):
                assert pool.residency_registered is True
            pool.close()
            assert pool.residency_registered is False
        finally:
            pool.close()

    @_NEEDS_KQ_POOL
    def test_soft_tail_and_far_end_small_admission(self):
        assert compute_soft_tail_pages(1, 512, 256) == 2
        assert compute_soft_tail_pages(4, 2048, 256) == 4
        assert compute_soft_tail_pages(64, 32768, 256) == 32

        # Allocate an 8-page extent; a 1-page admission (< 25% of 8) lands at far end (slot 7).
        pool = _make_pool(n_layers=1, page_size=128, budget_pages=64)
        try:
            ext = pool._allocate_extent(8)
            assert ext is not None and ext.num_pages >= 8
            n = ext.num_pages
            hit = pool._find_contiguous_run(1)
            assert hit is not None
            eid, start = hit
            assert eid == ext.extent_id
            assert start == n - 1  # far-end small admission
        finally:
            pool.close()

    @_NEEDS_KQ_POOL
    def test_never_steal_live_soft_tail_and_retired_soft_tail_reclaim(self):
        pool = _make_pool(n_layers=1, page_size=128, budget_pages=8)
        try:
            # Live row reserves 1 prompt page + 2 soft tail pages = 3 pages.
            c_live = _wrap_stack(pool, 1)
            k, v = _rand_kv(10, seed=1)
            c_live[0].update_and_fetch(k, v)
            mx.eval(*c_live[0].pool_eval_arrays())
            assert len(c_live[0].lease.pages) == 3
            # Reclaiming retired soft tails must never touch live row's soft tail.
            assert pool.reclaim_retired_soft_tails() == 0
            assert len(c_live[0].lease.pages) == 3

            # Retire the row -> its 2 extra pages become retired soft tail.
            span = pool.capture_span(c_live[0].lease, 10, retire=True)
            assert span is not None
            assert len(span.soft_tail) == 2
            release_prompt_cache(c_live)
            assert pool.reclaim_retired_soft_tails() == 2
            assert span.soft_tail == []
            span.release()
            pool.drain()
            assert pool.live_page_count() == 0
            assert pool.pool_unclosed_leases == 0
        finally:
            pool.close()

    @_NEEDS_KQ_POOL
    def test_cross_stream_drain_and_bound_session_wait(self, monkeypatch):
        pool = _make_pool(n_layers=1, page_size=128, budget_pages=8)
        waited = []
        monkeypatch.setattr(pool._kq, "bound_wait", lambda sid: waited.append(sid))
        try:
            caches = _wrap_stack(pool, 1)
            k, v = _rand_kv(8, seed=2)
            caches[0].update_and_fetch(k, v)
            mx.async_eval(*caches[0].pool_eval_arrays())
            pool.note_bound_session(42)
            release_prompt_cache(caches)
            assert pool.quarantined_page_count() > 0
            recycled = pool.drain()
            assert recycled > 0
            assert waited == [42]
            assert pool.quarantined_page_count() == 0
            assert pool.live_page_count() == 0
        finally:
            pool.close()

    @_NEEDS_KQ_POOL
    def test_idle_compaction_moves_idle_only_and_rebinds_holders(self):
        pool = _make_pool(n_layers=2, page_size=128, budget_pages=32)
        try:
            # Allocate two extents explicitly so idle pages sit in extent 1 while
            # extent 0 has free slots.
            e0 = pool._allocate_extent(2)
            e1 = pool._allocate_extent(2)
            assert e0 is not None and e1 is not None

            # Claim extent 0 temporarily to force row B into extent 1.
            c_a = _wrap_stack(pool, 2)
            c_a[0].set_admission_hint(128, 128)
            k_a, v_a = _rand_kv(64, seed=10)
            for li in range(2):
                c_a[li].update_and_fetch(k_a, v_a)
            mx.eval(*(a for c in c_a for a in c.pool_eval_arrays()))

            c_b = _wrap_stack(pool, 2)
            k_b, v_b = _rand_kv(64, seed=11)
            for li in range(2):
                c_b[li].update_and_fetch(k_b, v_b)
            mx.eval(*(a for c in c_b for a in c.pool_eval_arrays()))

            # Capture both a PageSpan and a PagedBlockHandle on row B, then release A and B.
            span_b = pool.capture_span(c_b[0].lease, 64, retire=True)
            assert span_b is not None
            b_pid_before = span_b.pages[0]
            bh = PagedBlockHandle(pool, b_pid_before, 0, 64, (0, 1))
            pool._add_holder(b_pid_before, bh, 64)
            release_prompt_cache(c_a)
            release_prompt_cache(c_b)
            pool.drain()

            # Compact idle pages down into extent 0.
            moved = pool.compact_idle()
            assert moved >= 1
            assert span_b.pages[0] != b_pid_before
            assert bh.page_id == span_b.pages[0]
            assert decode_page_id(span_b.pages[0])[0] == e0.extent_id
            # Data preserved bit-identically after compaction!
            k_out, v_out, length = span_b.materialize_layer(0)
            mx.eval(k_out, v_out)
            assert length == 64
            assert mx.array_equal(k_out, k_a if False else k_b)
            assert mx.array_equal(v_out, v_b)

            bh.release()
            span_b.release()
            pool.drain()
            pool.drop_empty_extents()
            assert pool.slab_bytes() == 0
        finally:
            pool.close()


# ---------------------------------------------------------------------------
# 2. PagedKVCache parity, rollback/commit, audit NaN, hazards, setters, join
# ---------------------------------------------------------------------------


@_NEEDS_KQ_POOL
class TestPagedKVCacheAndHazards:
    def test_parity_random_append_trim_commit_move(self):
        pool = _make_pool(n_layers=2, page_size=128, budget_pages=32)
        try:
            paged = _wrap_stack(pool, 2)
            dense = [KVCache() for _ in range(2)]
            ops = [
                ("append", 40),
                ("append", 95),   # crosses 128 page boundary
                ("trim", 25),
                ("commit", 0),
                ("append", 150),  # triggers run growth/move across extents
                ("trim", 130),    # trim back across page boundary
                ("commit", 0),
                ("append", 60),
            ]
            seed = 100
            for kind, n in ops:
                if kind == "append":
                    for li in range(2):
                        k, v = _rand_kv(n, seed=seed + li)
                        pk, pv = paged[li].update_and_fetch(k, v)
                        dk, dv = dense[li].update_and_fetch(k, v)
                        mx.eval(pk, pv, dk, dv)
                        assert pk.shape == dk.shape
                        assert mx.array_equal(pk, dk)
                        assert mx.array_equal(pv, dv)
                    seed += 10
                elif kind == "trim":
                    for li in range(2):
                        assert paged[li].trim(n) == dense[li].trim(n)
                elif kind == "commit":
                    commit_prompt_cache(paged)
            assert pool.pool_rollback_moves == 0
            release_prompt_cache(paged)
            pool.drain()
            assert pool.live_page_count() == 0
            assert pool.pool_unclosed_leases == 0
        finally:
            pool.close()

    def test_two_live_rows_sharing_one_slab_interleaved_lazy(self):
        pool = _make_pool(n_layers=2, page_size=128, budget_pages=16)
        try:
            # Pre-allocate one extent big enough for both rows to share it.
            ext = pool._allocate_extent(8)
            assert ext is not None
            r1 = _wrap_stack(pool, 2)
            r2 = _wrap_stack(pool, 2)
            d1 = [KVCache() for _ in range(2)]
            d2 = [KVCache() for _ in range(2)]

            # Interleaved lazy appends (no eval between rows).
            outs = []
            for step in range(4):
                for li in range(2):
                    k1, v1 = _rand_kv(16, seed=200 + step * 10 + li)
                    k2, v2 = _rand_kv(12, seed=300 + step * 10 + li)
                    pk1, pv1 = r1[li].update_and_fetch(k1, v1)
                    pk2, pv2 = r2[li].update_and_fetch(k2, v2)
                    dk1, dv1 = d1[li].update_and_fetch(k1, v1)
                    dk2, dv2 = d2[li].update_and_fetch(k2, v2)
                    outs.extend([pk1, pv1, pk2, pv2, dk1, dv1, dk2, dv2])
            mx.eval(*outs)
            assert r1[0].lease.extent_id == r2[0].lease.extent_id
            for li in range(2):
                assert mx.array_equal(r1[li].keys, d1[li].keys[..., : d1[li].offset, :])
                assert mx.array_equal(r2[li].keys, d2[li].keys[..., : d2[li].offset, :])
            release_prompt_cache(r1)
            release_prompt_cache(r2)
            pool.drain()
            assert pool.live_page_count() == 0
        finally:
            pool.close()

    def test_rollback_with_and_without_commit_and_audit_nan(self, monkeypatch):
        monkeypatch.setenv("GMLX_KV_PAGED_AUDIT", "1")
        pool = _make_pool(n_layers=1, page_size=128, budget_pages=16)
        try:
            # Case A: trim across page boundary + commit -> in-place overwrite, 0 rollback moves,
            # rolled-back rows NaN-filled before overwrite.
            c = _wrap_stack(pool, 1)
            k1, v1 = _rand_kv(140, seed=401)
            pk1, pv1 = c[0].update_and_fetch(k1, v1)
            mx.eval(pk1, pv1)
            old_pages = list(c[0].lease.pages)
            c[0].trim(20)  # offset -> 120 (across 128 boundary)
            commit_prompt_cache(c)
            # Audit filled [120, 140) with 0xFF (NaN) while [0, 120) stays finite.
            rk, _ = pool.run_views_for_layer(c[0].lease, 0)
            mx.eval(rk)
            assert not bool(mx.any(mx.isnan(rk[..., :120, :])).item())
            assert bool(mx.all(mx.isnan(rk[..., 120:140, :])).item())

            k2, v2 = _rand_kv(16, seed=402)
            pk2, pv2 = c[0].update_and_fetch(k2, v2)
            mx.eval(pk2, pv2)
            assert pool.pool_rollback_moves == 0
            assert c[0].lease.pages == old_pages  # in-place overwrite!
            expected_k = mx.concatenate([k1[..., :120, :], k2], axis=2)
            assert mx.array_equal(pk2, expected_k)

            # Case B: trim WITHOUT commit -> conservative move-copy, increments pool_rollback_moves,
            # preserving a lazy/held pre-trim view safely.
            pre_trim_view = pk2  # holds rows [0, 136)
            c[0].trim(36)  # offset -> 100, NO commit()!
            k3, v3 = _rand_kv(10, seed=403)
            pk3, pv3 = c[0].update_and_fetch(k3, v3)
            mx.eval(pk3, pv3, pre_trim_view)
            assert pool.pool_rollback_moves == 1
            assert pool.pool_rollback_move_bytes > 0
            assert not bool(mx.any(mx.isnan(pk3)).item())
            assert mx.array_equal(pk3, mx.concatenate([expected_k[..., :100, :], k3], axis=2))

            # Release + drain under audit fills recycled pages with 0xFF (NaN).
            freed_pid = c[0].lease.pages[0]
            release_prompt_cache(c)
            pool.drain()
            eid, slot = decode_page_id(freed_pid)
            ext = pool._extents[eid]
            assert ext is not None and ext.state[slot] == PAGE_FREE
            s_k = pool.layer_streams(0)[0]
            recycled_view = kq.kv_pool_view(
                ext.slabs[0], ext.num_pages, pool.page_size, s_k,
                ext.region_offsets[0][0], slot * pool.page_size, pool.page_size,
            )
            mx.eval(recycled_view)
            assert bool(mx.all(mx.isnan(recycled_view)).item())
        finally:
            pool.close()

    def test_raising_setters_no_arg_dense_pickle_and_restore_dense_kv(self):
        # No-arg PagedKVCache() returns dense KVCache.
        plain = PagedKVCache()
        assert type(plain) is KVCache

        pool = _make_pool(n_layers=1, page_size=128, budget_pages=8)
        try:
            c = _wrap_stack(pool, 1)
            assert is_plain_kv_cache(c[0])
            # Empty read does NOT admit.
            assert c[0].keys is None and c[0].values is None
            assert c[0].state == (None, None)
            assert not c[0].lease.admitted

            k, v = _rand_kv(16, seed=501)
            with pytest.raises(TypeError):
                c[0].keys = k
            with pytest.raises(TypeError):
                c[0].values = v
            with pytest.raises(TypeError):
                c[0].offset = 16
            with pytest.raises(TypeError):
                c[0].state = (k, v)
            with pytest.raises(TypeError):
                pickle.dumps(c[0])

            # restore_dense_kv populates paged storage cleanly.
            c[0].restore_dense_kv(k, v, 16)
            assert c[0].offset == 16
            assert mx.array_equal(c[0].keys, k)
            assert mx.array_equal(c[0].values, v)

            # deepcopy returns detached dense KVCache.
            dc = copy.deepcopy(c[0])
            assert type(dc) is KVCache
            assert mx.array_equal(dc.keys[..., : dc.offset, :], k)

            release_prompt_cache(c)
            pool.drain()
        finally:
            pool.close()

    def test_prepare_paged_capacity_and_paged_no_grow_deferred_cut(self):
        from gmlx.spec.speculative import _cache_restore, _cache_snapshot

        pool = _make_pool(n_layers=1, page_size=128, budget_pages=16)
        try:
            c = _wrap_stack(pool, 1)
            # Fill right up to 4 rows below its initial reservation (3 prompt + 2 soft tail = 5 pages = 640).
            k, v = _rand_kv(380, seed=601)
            pk, pv = c[0].update_and_fetch(k, v)
            mx.eval(pk, pv)
            cap = c[0].lease.capacity_rows
            assert cap == 640
            k_fill, v_fill = _rand_kv(cap - 384, seed=6015)
            pkf, pvf = c[0].update_and_fetch(k_fill, v_fill)
            mx.eval(pkf, pvf)
            assert c[0].offset == cap - 4

            # Inside paged_no_grow, crossing cap must raise RuntimeError!
            k_over, v_over = _rand_kv(8, seed=602)
            with paged_no_grow(c):
                with pytest.raises(RuntimeError, match="paged_no_grow"):
                    c[0].update_and_fetch(k_over, v_over)

            # Calling prepare_paged_capacity outside paged_no_grow moves first.
            moves_before = pool.pool_moves
            prepare_paged_capacity(c, 8)
            assert pool.pool_moves == moves_before + 1
            assert c[0].lease.capacity_rows >= cap + 4

            # Droppable build inside paged_no_grow + _cache_snapshot/_cache_restore succeeds.
            with paged_no_grow(c):
                snap = _cache_snapshot(c)
                assert snap is not None
                # Build a speculative verify graph that appends 8 tokens, then drop & restore.
                _vk, _vv = c[0].update_and_fetch(k_over, v_over)
                assert c[0].offset == cap + 4
                del _vk, _vv
                _cache_restore(snap)
                assert c[0].offset == cap - 4
            release_prompt_cache(c)
            pool.drain()
        finally:
            pool.close()

    def test_adopted_boundary_page_abort_resets_fill_mark(self):
        pool = _make_pool(n_layers=2, page_size=128, budget_pages=16)
        try:
            # Turn 1: write 60 tokens and retire with a PageSpan (shared_bound=60).
            t1 = _wrap_stack(pool, 2)
            k1, v1 = _rand_kv(60, seed=701)
            for li in range(2):
                t1[li].update_and_fetch(k1, v1)
            mx.eval(*(a for c in t1 for a in c.pool_eval_arrays()))
            span1 = pool.capture_span(t1[0].lease, 60, retire=True)
            assert span1 is not None
            b_pid = span1.pages[0]
            release_prompt_cache(t1)

            # Turn 2: adopts Turn 1's boundary page, appends 30 spoiled tokens, then aborts unretired!
            t2 = _wrap_stack(pool, 2)
            for li in range(2):
                t2[li].set_pending_span(span1, 60)
            k_spoil, v_spoil = _rand_kv(30, seed=702)
            for li in range(2):
                t2[li].update_and_fetch(k_spoil, v_spoil)
            mx.eval(*(a for c in t2 for a in c.pool_eval_arrays()))
            assert t2[0].lease.pages[0] == b_pid  # zero-copy adoption!

            # Unretired abort via release_prompt_cache.
            release_prompt_cache(t2)
            ext, slot = pool._ext_slot(b_pid)
            assert ext.owner_of(slot) is None
            assert ext.shared_bound[slot] == 60
            assert ext.fill_mark[slot] == 60  # reset to shared_bound!

            # Turn 1's span is untouched and bit-equal.
            mk, mv, mlen = span1.materialize_layer(0)
            mx.eval(mk, mv)
            assert mlen == 60 and mx.array_equal(mk, k1) and mx.array_equal(mv, v1)

            # Retry Turn 2 adopts cleanly at match_bound=60 with zero copy!
            t2_retry = _wrap_stack(pool, 2)
            for li in range(2):
                t2_retry[li].set_pending_span(span1, 60)
            k_ok, v_ok = _rand_kv(20, seed=703)
            for li in range(2):
                pk, pv = t2_retry[li].update_and_fetch(k_ok, v_ok)
                mx.eval(pk, pv)
                assert mx.array_equal(pk, mx.concatenate([k1, k_ok], axis=2))
            assert t2_retry[0].lease.pages[0] == b_pid  # adopted cleanly!

            release_prompt_cache(t2_retry)
            span1.release()
            pool.drain()
            assert pool.live_page_count() == 0
        finally:
            pool.close()

    def test_q11a_join_conversion_submit_before_release_under_audit(self, monkeypatch):
        from gmlx.cache import paged_kv as _pkv

        monkeypatch.setenv("GMLX_KV_PAGED_AUDIT", "1")
        # Exercise the Q11(a) dense BatchKVCache fallback path when M3 batch
        # pool ops are unavailable (M3 paged+paged joins stay PagedBatchKVCache).
        monkeypatch.setattr(_pkv, "kq_has_paged_batch_ops", lambda _kq=None: False)
        pool = _make_pool(n_layers=2, page_size=128, budget_pages=16)
        try:
            r1 = _wrap_stack(pool, 2)
            r2 = _wrap_stack(pool, 2)
            k1, v1 = _rand_kv(20, seed=801)
            k2, v2 = _rand_kv(12, seed=802)
            for li in range(2):
                r1[li].update_and_fetch(k1, v1)
                r2[li].update_and_fetch(k2, v2)
            mx.eval(*(a for c in r1 + r2 for a in c.pool_eval_arrays()))

            # Join via _extend_cache (releases r1 and r2), immediately drain under
            # audit (0xFF NaN-fill of source pages), verify merged BatchKVCache is exact!
            merged = _ar._extend_cache(r1, r2)
            assert all(isinstance(c, BatchKVCache) for c in merged)
            pool.drain()
            assert pool.live_page_count() == 0
            for li in range(2):
                mk = merged[li].keys
                mv = merged[li].values
                mx.eval(mk, mv)
                assert not bool(mx.any(mx.isnan(mk)).item())
                assert mx.array_equal(mk[0:1, :, :20, :], k1)
                assert mx.array_equal(mk[1:2, :, 8:20, :], k2)
                assert mx.array_equal(mv[0:1, :, :20, :], v1)
                assert mx.array_equal(mv[1:2, :, 8:20, :], v2)
        finally:
            pool.close()

    def test_unclosed_lease_finalizer_counts_leak(self):
        pool = _make_pool(n_layers=1, page_size=128, budget_pages=8)
        try:
            c = _wrap_stack(pool, 1)
            k, v = _rand_kv(8, seed=901)
            c[0].update_and_fetch(k, v)
            mx.eval(*c[0].pool_eval_arrays())
            del c
            gc.collect()
            assert pool.pool_unclosed_leases == 1
            pool.drain()
            assert pool.live_page_count() == 0
        finally:
            pool.close()


# ---------------------------------------------------------------------------
# 3. APC tiers (block, checkpoint, exact, L0), Q14(a) dedup, kq_evict, disk
# ---------------------------------------------------------------------------


@_NEEDS_KQ_POOL
class TestAPCTiersDedupAndDisk:
    def test_block_tier_lifts_max_pool_tensors_and_kq_evict_lowers_shared_bound(self):
        pool = _make_pool(n_layers=2, page_size=256, budget_pages=16)
        mgr = GmlxAPCManager(num_blocks=16, block_size=128)
        mgr._max_pool_tensors = 1  # tiny tensor limit that dense blocks would hit!
        mgr.kv_pool = pool
        try:
            c = _wrap_stack(pool, 2)
            k, v = _rand_kv(256, seed=1001)
            for li in range(2):
                c[li].update_and_fetch(k, v)
            mx.eval(*(a for x in c for a in x.pool_eval_arrays()))
            toks = list(range(1, 257))
            mgr.kq_mark_tick(5)
            blocks = _apc.harvest_blocks_from_batch_cache(mgr, c, toks)
            # Both 128-token blocks stored despite _max_pool_tensors == 1!
            assert len(blocks) == 2
            assert all(getattr(b.kv_handle(), "is_paged", False) for b in blocks)
            pid = c[0].lease.pages[0]
            ext, slot = pool._ext_slot(pid)
            assert ext.shared_bound[slot] == 256

            # Warm restore from paged blocks via make_warm_kv_cache.
            warm = _apc.make_warm_kv_cache(blocks, kv_pool=pool)
            assert all(isinstance(w, PagedKVCache) for w in warm)
            assert warm[0].offset == 256
            assert mx.array_equal(warm[0].keys, k)
            release_prompt_cache(warm)

            # Release live lease and block refs, then trigger kq_evict(since_tick=5).
            mgr.release(blocks)
            evicted = mgr.kq_evict(5)
            assert evicted == 2
            assert ext.shared_bound[slot] == 0  # recomputed downwards accurately!

            release_prompt_cache(c)
            pool.drain()
            assert pool.live_page_count() == 0
        finally:
            pool.close()

    def test_checkpoint_tier_span_and_kq_evict_downward_shared_bound(self):
        pool = _make_pool(n_layers=2, page_size=128, budget_pages=16)
        mgr = GmlxAPCManager(num_blocks=16, block_size=128)
        mgr.kv_pool = pool
        try:
            # Hybrid stack: 2 paged KV layers + 1 ArraysCache recurrent state.
            kv = _wrap_stack(pool, 2)
            arr = ArraysCache(size=1)
            arr.cache[0] = mx.full((1, 4), 7.0, dtype=mx.float16)
            mx.eval(arr.cache[0])
            stack = [kv[0], arr, kv[1]]

            k, v = _rand_kv(150, seed=1101)  # unaligned (not a multiple of 128)
            kv[0].update_and_fetch(k, v)
            kv[1].update_and_fetch(k, v)
            mx.eval(*(a for x in kv for a in x.pool_eval_arrays()))

            toks = list(range(100, 250))
            mgr.kq_mark_tick(10)
            stored = ckpt_store(mgr, toks, stack, skeleton_disk=False, kind="retire")
            assert stored == 150

            # Record uses kv_span with no b_full / no unaligned tails.
            rec = next(iter(mgr._kq_ckpt_records.values()))
            assert rec.kv_span is not None
            assert rec.b_full == 0 and rec.tails is None and rec.main_blocks == []
            p0, p1 = rec.kv_span.pages
            assert pool._ext_slot(p0)[0].shared_bound[pool._ext_slot(p0)[1]] == 128
            assert pool._ext_slot(p1)[0].shared_bound[pool._ext_slot(p1)[1]] == 22

            release_prompt_cache(stack)

            # Lookup restores paged layers zero-copy + cloned ArraysCache.
            warm, matched = ckpt_lookup(mgr, toks + [999])
            assert matched == 150 and warm is not None
            assert isinstance(warm[0], PagedKVCache) and isinstance(warm[2], PagedKVCache)
            assert isinstance(warm[1], ArraysCache)
            assert mx.array_equal(warm[0].keys, k)
            assert mx.array_equal(warm[1].cache[0], arr.cache[0])
            release_prompt_cache(warm)

            # kq_evict drops the paged ckpt record and lowers shared_bound to 0.
            assert mgr.kq_evict(10) >= 1
            assert pool._ext_slot(p0)[0].shared_bound[pool._ext_slot(p0)[1]] == 0
            assert pool._ext_slot(p1)[0].shared_bound[pool._ext_slot(p1)[1]] == 0
            pool.drain()
            assert pool.live_page_count() == 0
        finally:
            pool.close()

    def test_exact_tier_span_and_retirement_store(self):
        pool = _make_pool(n_layers=2, page_size=128, budget_pages=16)
        mgr = GmlxAPCManager(num_blocks=16, block_size=128)
        mgr.kv_pool = pool
        try:
            c = _wrap_stack(pool, 2)
            k, v = _rand_kv(140, seed=1201)
            for li in range(2):
                c[li].update_and_fetch(k, v)
            mx.eval(*(a for x in c for a in x.pool_eval_arrays()))
            toks = list(range(1, 141))

            stored = retirement_store(mgr, "exact", toks, c)
            assert stored == 140
            release_prompt_cache(c)

            warm, matched = mgr.lookup_exact_cache(toks + [500])
            assert matched == 140 and warm is not None
            assert all(isinstance(w, PagedKVCache) for w in warm)
            assert mx.array_equal(warm[0].keys, k)
            release_prompt_cache(warm)

            mgr.clear()
            pool.drain()
            assert pool.live_page_count() == 0
        finally:
            pool.close()

    def test_l0_span_pinning_survives_concurrent_eviction_and_dense_restore(self):
        pool = _make_pool(n_layers=2, page_size=128, budget_pages=16)
        spec_cache = SpecPrefixCache(max_entries=2, min_prefix=8, max_bytes=1 << 28)
        try:
            c = _wrap_stack(pool, 2)
            k, v = _rand_kv(32, seed=1301)
            for li in range(2):
                c[li].update_and_fetch(k, v)
            mx.eval(*(a for x in c for a in x.pool_eval_arrays()))
            hidden = mx.ones((1, 32, 8), dtype=mx.float16)
            ids = mx.array([list(range(10, 42))], dtype=mx.int32)
            spec_cache.store(ids, c, hidden)
            release_prompt_cache(c)

            # Lookup with pin=True, then evict the entry BEFORE calling restore()!
            query = mx.array([list(range(10, 42)) + [99]], dtype=mx.int32)
            hit = spec_cache.lookup(query, pin=True)
            assert hit is not None
            n_hit, entry = hit
            assert n_hit == 32
            # Evict completely from L0 while pinned.
            spec_cache.clear()
            pool.drain()
            # Pages must STILL be alive because entry is pinned!
            assert pool.live_page_count() >= 1

            # Restore into a fresh paged cache succeeds, then unpin releases eviction ref.
            dst = _wrap_stack(pool, 2)
            try:
                spec_cache.restore(entry, dst)
            finally:
                entry.unpin()
            assert dst[0].offset == 32
            assert mx.array_equal(dst[0].keys, k)
            release_prompt_cache(dst)
            pool.drain()
            assert pool.live_page_count() == 0

            # Also verify dense L0 entry restores cleanly into PagedKVCache via restore_dense_kv.
            dense_src = [KVCache(), KVCache()]
            for li in range(2):
                dense_src[li].update_and_fetch(k, v)
            mx.eval(dense_src[0].keys, dense_src[1].keys)
            spec_cache.store(ids, dense_src, hidden)
            hit2 = spec_cache.lookup(query)
            assert hit2 is not None
            dst2 = _wrap_stack(pool, 2)
            spec_cache.restore(hit2[1], dst2)
            assert dst2[0].offset == 32
            assert mx.array_equal(dst2[0].keys, k)
            release_prompt_cache(dst2)
            spec_cache.clear()
            pool.drain()
            assert pool.live_page_count() == 0
        finally:
            pool.close()

    def test_q14a_media_salt_isolation_stale_reregister_and_refcount_safe_dedup(self):
        pool = _make_pool(n_layers=1, page_size=128, budget_pages=32)
        try:
            toks = list(range(1, 257))  # 2 full pages
            # Media-salt isolation: same placeholder tokens, different image hashes -> different hashes.
            ms_img1 = MediaSalt(0, ((10, 0xAAAA),))
            ms_img2 = MediaSalt(0, ((10, 0xBBBB),))
            h_img1 = tuple(h for _, h in block_chain(toks, ms_img1, 2, 128))
            h_img2 = tuple(h for _, h in block_chain(toks, ms_img2, 2, 128))
            assert h_img1 != h_img2

            c1 = _wrap_stack(pool, 1)
            c2 = _wrap_stack(pool, 1)
            k1, v1 = _rand_kv(256, seed=1401)
            k2, v2 = _rand_kv(256, seed=1402)
            c1[0].update_and_fetch(k1, v1)
            c2[0].update_and_fetch(k2, v2)
            mx.eval(*c1[0].pool_eval_arrays(), *c2[0].pool_eval_arrays())
            sp1 = pool.capture_span(c1[0].lease, 256, retire=True, salted_page_hashes=h_img1)
            sp2 = pool.capture_span(c2[0].lease, 256, retire=True, salted_page_hashes=h_img2)
            release_prompt_cache(c1)
            release_prompt_cache(c2)
            assert pool.dedup_span(sp2) == 0  # different media salts never dedup!
            assert sp1.pages != sp2.pages
            sp1.release()
            sp2.release()
            pool.drain()

            # Stale-index re-registration: Chat A registers -> Chat A evicted -> Chat B re-registers -> Chat C dedups against B.
            shared_hashes = tuple(h for _, h in block_chain(toks, 0, 2, 128))
            ca = _wrap_stack(pool, 1)
            cb = _wrap_stack(pool, 1)
            cc = _wrap_stack(pool, 1)
            for cx in (ca, cb, cc):
                cx[0].update_and_fetch(k1, v1)
            mx.eval(
                *ca[0].pool_eval_arrays(),
                *cb[0].pool_eval_arrays(),
                *cc[0].pool_eval_arrays(),
            )
            spa = pool.capture_span(ca[0].lease, 256, retire=True, salted_page_hashes=shared_hashes)
            spb = pool.capture_span(cb[0].lease, 256, retire=True, salted_page_hashes=shared_hashes)
            spc = pool.capture_span(cc[0].lease, 256, retire=True, salted_page_hashes=shared_hashes)
            release_prompt_cache(ca)
            release_prompt_cache(cb)
            release_prompt_cache(cc)

            # Evict Chat A -> page_hash_index now points to dead generation of Chat A.
            spa.release()
            pool.drain()

            # Dedup Chat B -> sees stale index, re-registers Chat B's live pages!
            assert pool.dedup_span(spb) == 0
            # Dedup Chat C -> dedups 2 pages onto Chat B's canonical pages!
            assert pool.dedup_span(spc) == 2
            assert spc.pages == spb.pages
            # Under pressure, retired soft tails are reclaimed before eviction.
            pool.reclaim_retired_soft_tails()
            pool.drain()
            # 3 branches collapsed to 1x unique cached prefix pages (2 pages total)!
            assert pool.idle_cached_page_count() == 2

            # Refcount-safe dedup: Chat D Turn 2 adopts Turn 1 in place; deduping Turn 1
            # against Chat B must NOT quarantine Turn 2's live pages!
            cd1 = _wrap_stack(pool, 1)
            cd1[0].update_and_fetch(k1, v1)
            mx.eval(*cd1[0].pool_eval_arrays())
            spd1 = pool.capture_span(cd1[0].lease, 256, retire=True, salted_page_hashes=shared_hashes)
            d1_pages = list(spd1.pages)
            release_prompt_cache(cd1)

            # Turn 2 adopts Turn 1 in place (adds owner refcount -> refcount=2).
            cd2 = _wrap_stack(pool, 1)
            cd2[0].set_pending_span(spd1, 256)
            k_ext, v_ext = _rand_kv(16, seed=1405)
            cd2[0].update_and_fetch(k_ext, v_ext)
            mx.eval(*cd2[0].pool_eval_arrays())
            assert cd2[0].lease.pages[:2] == d1_pages

            # Now dedup Turn 1's span against canonical Chat B!
            assert pool.dedup_span(spd1) == 2
            assert spd1.pages == spb.pages
            # Turn 2's live pages must still be PAGE_LIVE with refcount == 1 (NOT quarantined!).
            for pid in d1_pages:
                ext, slot = pool._ext_slot(pid)
                assert ext.state[slot] == PAGE_LIVE
                assert ext.owner_of(slot) is cd2[0].lease
                assert ext.refcount[slot] == 1

            release_prompt_cache(cd2)
            spd1.release()
            spb.release()
            spc.release()
            pool.drain()
            assert pool.live_page_count() == 0
        finally:
            pool.close()

    def test_disk_tier_pagespan_pinned_write_paused_and_scatter_restore(
        self, tmp_path: Path, monkeypatch
    ):
        monkeypatch.setenv("GMLX_KV_PAGED_AUDIT", "1")
        pool = _make_pool(n_layers=2, page_size=256, budget_pages=16)
        disk = _apc.DiskBlockStore(tmp_path / "disk_shards", namespace="m2test", num_workers=1)
        mgr = GmlxAPCManager(num_blocks=16, block_size=128, disk=disk)
        mgr._disk_min_free_ram_bytes = 0
        mgr.kv_pool = pool

        # Pause the disk writer thread so we prove PageSpan keeps pages pinned
        # even after the live request releases and drains!
        started = threading.Event()
        gate = threading.Event()
        orig_write = disk._write_payload

        def paused_write(shard_id, block_hashes, payload):
            started.set()
            gate.wait(timeout=10.0)
            return orig_write(shard_id, block_hashes, payload)

        monkeypatch.setattr(disk, "_write_payload", paused_write)
        try:
            c = _wrap_stack(pool, 2)
            k, v = _rand_kv(256, seed=1501)
            for li in range(2):
                c[li].update_and_fetch(k, v)
            mx.eval(*(a for x in c for a in x.pool_eval_arrays()))
            toks = list(range(1, 257))

            blocks = _apc.harvest_blocks_from_batch_cache(mgr, c, toks)
            assert len(blocks) == 2
            assert started.wait(timeout=5.0)

            # Drop memory blocks and release live request WHILE writer thread is paused!
            pid = c[0].lease.pages[0]
            mgr.release(blocks)
            mgr.clear()
            release_prompt_cache(c)
            pool.drain()
            # Page MUST still be pinned by the queued disk job's PageSpan!
            ext, slot = pool._ext_slot(pid)
            assert ext.state[slot] == PAGE_LIVE
            assert ext.refcount[slot] >= 1

            # Unblock writer thread and wait for flush.
            gate.set()
            disk.flush()
            # Writer's finally posted pool.queue_release(span); drain now reclaims the page!
            pool.drain()
            assert pool.live_page_count() == 0

            # Restore from disk into PagePool via chunked scatter restore!
            warm, matched = mgr.lookup_prefix_disk_cache(toks + [999])
            assert matched == 256 and warm is not None
            assert all(isinstance(w, PagedKVCache) for w in warm)
            for li in range(2):
                rk, rv = warm[li].keys, warm[li].values
                mx.eval(rk, rv)
                assert not bool(mx.any(mx.isnan(rk)).item())
                assert mx.array_equal(rk, k)
                assert mx.array_equal(rv, v)
            release_prompt_cache(warm)
            pool.drain()
            assert pool.live_page_count() == 0
        finally:
            gate.set()
            disk.close()
            pool.close()

    def test_restore_disk_layers_to_paged_chunked(self):
        pool = _make_pool(n_layers=2, page_size=128, budget_pages=16)
        try:
            k0, v0 = _rand_kv(300, seed=1601)
            k1, v1 = _rand_kv(300, seed=1602)
            warm = restore_disk_layers_to_paged(
                pool, [k0, k1], [v0, v1], 300, chunk_tokens=100
            )
            assert len(warm) == 2 and all(isinstance(w, PagedKVCache) for w in warm)
            assert mx.array_equal(warm[0].keys, k0)
            assert mx.array_equal(warm[1].values, v1)
            release_prompt_cache(warm)
            pool.drain()
            assert pool.live_page_count() == 0
        finally:
            pool.close()


# ---------------------------------------------------------------------------
# 4. Governor, _drop_engine, _drop_held_stores, _owned_spec_cache, 9-arch seam
# ---------------------------------------------------------------------------


@_NEEDS_KQ_POOL
class TestGovernorServeAndSeam:
    def test_governor_registration_admit_bytes_and_eviction(self):
        from gmlx.memory import reclaim as _reclaim

        pool = _make_pool(n_layers=2, page_size=128, budget_pages=16)
        mgr = GmlxAPCManager(num_blocks=16, block_size=128)
        mgr.kv_pool = pool
        pool.register_evict_callback(lambda want: mgr.evict_bytes(want))
        reg_name = pool.register_governor()
        try:
            assert reg_name.startswith("kvpool:")
            assert any(n == reg_name for n, _, _, _ in _reclaim.reclaimables("kvpool"))

            # Live row admit_bytes prices unique pages without double-counting shared pages.
            c = _wrap_stack(pool, 2)
            k, v = _rand_kv(128, seed=1701)
            for li in range(2):
                c[li].update_and_fetch(k, v)
            mx.eval(*(a for x in c for a in x.pool_eval_arrays()))
            rate1, depth1, const1 = c[0].admit_bytes()
            assert depth1 == 128 and rate1 > 0 and const1 == 0.0

            # Capture exact-tier span (shares page 0 -> page 0 refcount becomes 2).
            toks = list(range(1, 129))
            assert mgr.store_exact_cache(toks, c)
            rate2, depth2, _ = c[0].admit_bytes()
            # M2 batch joins copy all tokens into dense BatchKVCache, so
            # admit_bytes must keep pricing the full dense per-token rate even
            # when pages are shared with a checkpoint.
            assert depth2 == 128
            assert rate2 == pytest.approx(rate1)

            release_prompt_cache(c)
            before_slabs = pool.slab_bytes()
            assert before_slabs > 0
            freed = pool.governor_evict(1.0)
            assert freed == before_slabs
            assert pool.slab_bytes() == 0
        finally:
            pool.close()

    def test_drop_engine_drains_pool_and_drop_held_stores_queues_release(self):
        from gmlx.serve import tick_guard
        from gmlx.spec import speculative as _spec

        pool = _make_pool(n_layers=1, page_size=128, budget_pages=8)
        try:
            c = _wrap_stack(pool, 1)
            k, v = _rand_kv(16, seed=1801)
            c[0].update_and_fetch(k, v)
            mx.eval(*c[0].pool_eval_arrays())

            # _drop_held_stores runs from governor callback -> must queue_release!
            queue_release_prompt_cache(c)
            assert len(pool._release_deque) == 1
            assert pool.live_page_count() > 0  # not mutated until engine drain!

            # _drop_engine drains pool so requeued rows can re-admit cleanly.
            model = types.SimpleNamespace(_generator_injections=[])
            gb = types.SimpleNamespace(model=model, uids=[], prompt_cache=[], _rounds_iter=None)
            gen = types.SimpleNamespace(
                model=model,
                kv_pool=pool,
                apc_manager=None,
                _generation_batch=gb,
                _prompt_batch=None,
                _unprocessed_sequences=[],
                _kq_empty_generation_batch=lambda: None,
            )
            st = tick_guard._TickState()
            tick_guard._drop_engine(gen, st, RuntimeError("cb timeout"))
            assert len(pool._release_deque) == 0
            assert pool.live_page_count() == 0
            assert pool.pool_drain_count >= 1

            # Also verify _drop_held_stores uses queue_release for paged caches.
            c2 = _wrap_stack(pool, 1)
            c2[0].update_and_fetch(k, v)
            mx.eval(*c2[0].pool_eval_arrays())
            _spec._held_stores.append(
                _spec._HeldStore(
                    job=lambda: None,
                    key=(1,),
                    nbytes=1024,
                    prompt_cache=c2,
                )
            )
            _spec._drop_held_stores(1.0)
            assert len(pool._release_deque) == 1
            pool.drain()
            assert pool.live_page_count() == 0
        finally:
            pool.close()

    def test_owned_spec_cache_forwards_kv_pool_for_all_lone_draft_kinds(self):
        from gmlx._vendor.mlx_vlm.speculative import utils as _su
        from gmlx.spec.engine import install_owned_b1_spec_cache

        install_owned_b1_spec_cache()
        pool = _make_pool(n_layers=2, page_size=128, budget_pages=8)

        class _FakeLM(nn.Module):
            def __init__(self):
                super().__init__()
                self.layers = [nn.Identity(), nn.Identity()]

        lm = _FakeLM()
        try:
            # Owned MTP speculative path (used by mtp, gemma4_assistant, and
            # dflash2 drafters) uses paged caches at B=1; stock non-MTP loops
            # (eagle3, dflash) do not commit paged leases and stay dense.
            mtp_caches = _su.make_speculative_prompt_cache(
                lm,
                draft_kind="mtp",
                batch_size=1,
                left_padding=[0],
                make_cache=lambda m, lp: [BatchKVCache(lp), BatchKVCache(lp)],
                kv_pool=pool,
            )
            assert all(isinstance(c, PagedKVCache) for c in mtp_caches)
            release_prompt_cache(mtp_caches)

            for kind in ("eagle3", "dflash"):
                caches = _su.make_speculative_prompt_cache(
                    lm,
                    draft_kind=kind,
                    batch_size=1,
                    left_padding=[0],
                    make_cache=lambda m, lp: [BatchKVCache(lp), BatchKVCache(lp)],
                    kv_pool=pool,
                )
                assert all(type(c) is BatchKVCache for c in caches), kind
                release_prompt_cache(caches)

            # Drafters always pass kv_pool=None -> stay dense.
            drafter_caches = make_prompt_cache(lm, kv_pool=None)
            assert all(type(c) is KVCache for c in drafter_caches)
            pool.drain()
        finally:
            pool.close()

    def test_nine_arch_synthetic_seam_and_mla_refusal(self):
        """Synthetic seam across all 9 M2 full-attention arch shapes + MLA refusal
        + model without make_cache."""

        class _CustomFlagKV(KVCache):
            pass

        class _RouterCache:
            def empty(self):
                return True

        class _SynthModel(nn.Module):
            def __init__(self, maker=None, n_layers: int = 2):
                super().__init__()
                self._maker = maker
                self.layers = [nn.Identity() for _ in range(n_layers)]
                if maker is not None:
                    self.make_cache = maker

        # 9 M2 layouts:
        def _inkling_caches():
            c0, c1 = KVCache(), KVCache()
            c0.kv_quant_unsupported = True
            return [c0, c1]

        arch_makers = [
            ("plain", lambda: [KVCache(), KVCache()]),
            ("gdn_hybrid", lambda: [ArraysCache(size=2), KVCache(), ArraysCache(size=2), KVCache()]),
            ("window_hybrid", lambda: [RotatingKVCache(max_size=64), KVCache(), RotatingKVCache(max_size=64), KVCache()]),
            ("ssm_hybrid", lambda: [ArraysCache(size=1), KVCache()]),
            ("conv_window_full", lambda: [ArraysCache(size=1), RotatingKVCache(max_size=64), KVCache()]),
            ("switch_router", lambda: [KVCache(), _RouterCache(), KVCache()]),
            ("vision_mrope", lambda: [KVCache(), KVCache()]),
            ("inkling2_flag", _inkling_caches),
            ("no_make_cache", None),
        ]

        for arch_name, maker in arch_makers:
            pool = PagePool(num_layers=2, page_size=128, budget_bytes=1 << 24)
            try:
                m = _SynthModel(maker=maker, n_layers=2)
                caches = make_prompt_cache(m, kv_pool=pool)
                paged = [c for c in caches if isinstance(c, PagedKVCache)]
                assert len(paged) >= 1, arch_name
                if arch_name == "inkling2_flag":
                    assert getattr(paged[0], "kv_quant_unsupported", False) is True
                k, v = _rand_kv(12, heads=2, dim=16, seed=1900)
                for pc in paged:
                    rk, rv = pc.update_and_fetch(k, v)
                    mx.eval(rk, rv)
                    assert mx.array_equal(rk, k)
                    assert mx.array_equal(rv, v)
                release_prompt_cache(caches)
                pool.drain()
                assert pool.live_page_count() == 0
                assert pool.pool_unclosed_leases == 0
            finally:
                pool.close()

        # Top-level MLA latent (kimi_k3 / deepseek_v3: 1 head, K width != V width) refuses cleanly.
        mla_pool = PagePool(num_layers=1, page_size=128, budget_bytes=1 << 24)
        try:
            mla_caches = mla_pool.wrap_prompt_cache([KVCache()])
            assert isinstance(mla_caches[0], PagedKVCache)
            k_mla = mx.ones((1, 1, 8, 576), dtype=mx.float16)
            v_mla = mx.ones((1, 1, 8, 512), dtype=mx.float16)
            rk, rv = mla_caches[0].update_and_fetch(k_mla, v_mla)
            mx.eval(rk, rv)
            assert mla_pool.pool_bind_refusals == 1
            assert mla_caches[0].is_paged is True
            assert mla_caches[0]._dense_fallback is True
            assert mla_caches[0].is_active_paged is False
            assert mx.array_equal(rk, k_mla) and mx.array_equal(rv, v_mla)
            # Subsequent wrap leaves the refused layer as plain KVCache.
            next_caches = mla_pool.wrap_prompt_cache([KVCache()])
            assert type(next_caches[0]) is KVCache
            release_prompt_cache(mla_caches)
            mla_pool.drain()
        finally:
            mla_pool.close()

    def test_draft_loop_commit_contract_zero_rollback_moves(self):
        """Verify B=1 rollback + commit_prompt_cache produces 0 rollback moves across
        MTP, DFlash, DFlash 2, Tree-DFlash 2, and gemma-4 assistant patterns."""
        pool = _make_pool(n_layers=2, page_size=128, budget_pages=16)
        try:
            c = _wrap_stack(pool, 2)
            # Prefill 120 tokens
            k0, v0 = _rand_kv(120, seed=2001)
            for li in range(2):
                c[li].update_and_fetch(k0, v0)
            mx.eval(*(a for x in c for a in x.pool_eval_arrays()))

            # Simulate 5 rejecting speculative rounds crossing the 128 boundary.
            for rnd in range(5):
                bs = 8
                accepted = rnd % 3  # always rejects >= 5 drafts
                k_ver, v_ver = _rand_kv(bs, seed=2010 + rnd)
                for li in range(2):
                    pk, pv = c[li].update_and_fetch(k_ver, v_ver)
                    mx.eval(pk, pv)
                # Target rollback trims rejected drafts, then commit_prompt_cache.
                rejected = bs - (accepted + 1)
                for li in range(2):
                    c[li].trim(rejected)
                commit_prompt_cache(c)

            assert pool.pool_rollback_moves == 0
            assert has_paged_layers(c)
            release_prompt_cache(c)
            pool.drain()
            assert pool.live_page_count() == 0
            assert pool.pool_unclosed_leases == 0
        finally:
            pool.close()

    def test_split_row_scatter_gather_parity(self):
        # Headroom allows only 1 page per extent -> a 2-page row splits across 2 extents.
        streams = _make_streams(2, heads=2, dim=16)
        bpp = 2 * 2 * 2 * 128 * 16 * 2
        pool = PagePool(
            num_layers=2,
            page_size=128,
            budget_bytes=8 * bpp,
            layer_streams=streams,
            headroom_fn=lambda: bpp,  # 1 page per extent
        )
        try:
            paged = _wrap_stack(pool, 2)
            dense = [KVCache() for _ in range(2)]
            for step, n in enumerate((80, 90, 40)):
                for li in range(2):
                    k, v = _rand_kv(n, seed=2100 + step * 10 + li)
                    pk, pv = paged[li].update_and_fetch(k, v)
                    dk, dv = dense[li].update_and_fetch(k, v)
                    mx.eval(pk, pv, dk, dv)
                    assert mx.array_equal(pk, dk)
                    assert mx.array_equal(pv, dv)
            assert paged[0].lease.single_run is False
            assert pool.pool_gathers > 0
            # Trim + commit on split row works cleanly too.
            for li in range(2):
                paged[li].trim(30)
                dense[li].trim(30)
            commit_prompt_cache(paged)
            for li in range(2):
                k, v = _rand_kv(20, seed=2150 + li)
                pk, pv = paged[li].update_and_fetch(k, v)
                dk, dv = dense[li].update_and_fetch(k, v)
                mx.eval(pk, pv, dk, dv)
                assert mx.array_equal(pk, dk)
                assert mx.array_equal(pv, dv)
            assert pool.pool_rollback_moves == 0
            release_prompt_cache(paged)
            pool.drain()
            assert pool.live_page_count() == 0
        finally:
            pool.close()

    def test_multiturn_tip_adoption_and_superseded_dedup(self):
        pool = _make_pool(n_layers=1, page_size=128, budget_pages=32)
        try:
            sys_toks = list(range(1, 257))  # 2 full pages shared system prompt
            k_sys, v_sys = _rand_kv(256, seed=2201)
            sys_hashes = tuple(h for _, h in block_chain(sys_toks, 0, 2, 128))
            root_h = sys_hashes[0]

            # Chat A registers canonical system prompt pages.
            ca = _wrap_stack(pool, 1)
            ca[0].update_and_fetch(k_sys, v_sys)
            mx.eval(*ca[0].pool_eval_arrays())
            spa = pool.capture_span(
                ca[0].lease, 256, retire=True,
                salted_page_hashes=sys_hashes, chain_root_hash=root_h,
            )
            release_prompt_cache(ca)

            # Chat B Turn 1 stores its own 1-run tip.
            cb1 = _wrap_stack(pool, 1)
            k_b1, v_b1 = _rand_kv(30, seed=2202)
            cb1[0].update_and_fetch(k_sys, v_sys)
            cb1[0].update_and_fetch(k_b1, v_b1)
            mx.eval(*cb1[0].pool_eval_arrays())
            b1_toks = sys_toks + list(range(500, 530))
            b1_hashes = tuple(h for _, h in block_chain(b1_toks, 0, 2, 128))
            spb1 = pool.capture_span(
                cb1[0].lease, 286, retire=True,
                salted_page_hashes=b1_hashes,
            )
            # Both Chat A and Chat B keep their own 1-run tips while RAM is free!
            assert spa.is_contiguous()
            assert spb1.is_contiguous()
            assert spb1.pages[:2] != spa.pages[:2]
            b1_pages = list(spb1.pages)
            release_prompt_cache(cb1)

            # Chat B Turn 2 adopts Turn 1 in place with zero copy!
            cb2 = _wrap_stack(pool, 1)
            cb2[0].set_pending_span(spb1, 286)
            k_b2, v_b2 = _rand_kv(40, seed=2203)
            cb2[0].update_and_fetch(k_b2, v_b2)
            mx.eval(*cb2[0].pool_eval_arrays())
            assert cb2[0].lease.pages[: len(b1_pages)] == b1_pages

            # Retiring Turn 2 supersedes Turn 1 (via lease.adopted_from) and
            # dedups Turn 1 onto Chat A while keeping Turn 2's tip 1-run!
            b2_toks = b1_toks + list(range(600, 640))
            b2_hashes = tuple(h for _, h in block_chain(b2_toks, 0, 2, 128))
            spb2 = pool.capture_span(
                cb2[0].lease, 326, retire=True,
                salted_page_hashes=b2_hashes,
            )
            assert spb2.is_contiguous()
            assert spb1.pages[:2] == spa.pages[:2]  # superseded Turn 1 deduped!
            assert spb2.pages[:2] == b1_pages[:2]   # Turn 2 tip stayed 1-run!

            release_prompt_cache(cb2)
            spa.release()
            spb1.release()
            spb2.release()
            pool.drain()
            assert pool.live_page_count() == 0
        finally:
            pool.close()

    def test_project_admission_and_cover_shortfall_credit_kv_pool(self, monkeypatch):
        from gmlx.memory import policy as _pol

        pool = _make_pool(n_layers=2, page_size=128, budget_pages=16)
        mgr = GmlxAPCManager(num_blocks=16, block_size=128)
        mgr.kv_pool = pool
        pool.register_evict_callback(lambda want: mgr.evict_bytes(want))
        try:
            # Put idle cached pages + soft tail in pool so reclaimable_room_bytes > 0.
            c = _wrap_stack(pool, 2)
            k, v = _rand_kv(128, seed=2301)
            for li in range(2):
                c[li].update_and_fetch(k, v)
            mx.eval(*(a for x in c for a in x.pool_eval_arrays()))
            assert mgr.store_exact_cache(list(range(1, 129)), c)
            release_prompt_cache(c)
            room = pool.reclaimable_room_bytes()
            assert room > 0

            # cover_admission_shortfall counts pool_avail and evicts kv_pool when needed.
            gen = types.SimpleNamespace(kv_pool=pool, apc_manager=None, model=None)
            monkeypatch.setattr(_pol._ceiling, "cap_applies", lambda: False)
            monkeypatch.setattr(_pol._reclaim, "peer_pending_bytes", lambda: 0)
            monkeypatch.setattr(_pol._reclaim, "peer_reclaimable_bytes", lambda: 0)
            monkeypatch.setattr(_pol._reclaim, "snapshot_store", lambda: None)
            monkeypatch.setattr(_pol._reclaim, "spec_prefix_of", lambda g: None)
            monkeypatch.setattr(_pol._reclaim, "reclaimables", lambda kind=None: [])
            monkeypatch.setattr(_pol._reclaim, "run_step_d", lambda want: (0, 0))
            monkeypatch.setattr(_pol._reclaim, "_maybe_register_apc", lambda g: None)
            progressed, waiting = _pol.cover_admission_shortfall(gen, room // 2)
            assert progressed is True
            assert waiting is False
            assert pool.slab_bytes() == 0
        finally:
            pool.close()

    def test_ckpt_disk_skeleton_with_paged_span_and_audit(self, tmp_path: Path, monkeypatch):
        monkeypatch.setenv("GMLX_KV_PAGED_AUDIT", "1")
        pool = _make_pool(n_layers=2, page_size=128, budget_pages=16)
        disk = _apc.DiskBlockStore(tmp_path / "ckpt_disk", namespace="ckptm2", num_workers=1)
        mgr = GmlxAPCManager(num_blocks=16, block_size=128, disk=disk)
        mgr._disk_min_free_ram_bytes = 0
        mgr.kv_pool = pool
        try:
            kv = _wrap_stack(pool, 2)
            arr = ArraysCache(size=1)
            arr.cache[0] = mx.full((1, 4), 3.0, dtype=mx.float16)
            mx.eval(arr.cache[0])
            stack = [kv[0], arr, kv[1]]
            k, v = _rand_kv(256, seed=2401)
            kv[0].update_and_fetch(k, v)
            kv[1].update_and_fetch(k, v)
            mx.eval(*(a for x in kv for a in x.pool_eval_arrays()))
            toks = list(range(1, 257))
            stored = ckpt_store(mgr, toks, stack, skeleton_disk=True, kind="retire")
            assert stored == 256
            release_prompt_cache(stack)
            disk.flush()
            assert len(disk._index) >= 2
            mgr.clear()
            pool.drain()
            assert pool.live_page_count() == 0
        finally:
            disk.close()
            pool.close()

    def test_mqa_single_head_and_full_extent_copyout_survive_audit_drain(self, monkeypatch):
        """Regression #3: heads==1 MQA and full-extent views are row-contiguous;
        copy-outs must force an owned buffer and survive audit NaN-fill drain."""
        monkeypatch.setenv("GMLX_KV_PAGED_AUDIT", "1")
        pool = _make_pool(n_layers=1, page_size=128, budget_pages=8, heads=1, dim=16)
        try:
            c = _wrap_stack(pool, 1)
            k, v = _rand_kv(128, heads=1, dim=16, seed=2501)
            pk, pv = c[0].update_and_fetch(k, v)
            mx.eval(pk, pv)

            # _row_view, extract, deepcopy, from_state, and span materialize all detach.
            rv = c[0]._row_view(0)
            fs = PagedKVCache.from_state((c[0].keys, c[0].values), None)
            span = pool.capture_span(c[0].lease, 128, retire=True)
            assert span is not None
            mk, mv, mlen = span.materialize_layer(0)
            span.release()
            release_prompt_cache(c)
            pool.drain()

            mx.eval(rv.keys, rv.values, fs.keys, fs.values, mk, mv)
            assert not bool(mx.any(mx.isnan(rv.keys)).item())
            assert not bool(mx.any(mx.isnan(fs.keys)).item())
            assert not bool(mx.any(mx.isnan(mk)).item())
            assert mx.array_equal(rv.keys, k)
            assert mx.array_equal(fs.keys, k)
            assert mlen == 128 and mx.array_equal(mk, k)
        finally:
            pool.close()

    def test_pending_blocks_multilayer_pin_survives_apc_eviction_and_drain(self, monkeypatch):
        """Regression #1: set_pending_blocks across n_layers>=2 keeps block handles
        pinned even if APC blocks are released/cleared and drained before first touch."""
        monkeypatch.setenv("GMLX_KV_PAGED_AUDIT", "1")
        pool = _make_pool(n_layers=3, page_size=256, budget_pages=16)
        mgr = GmlxAPCManager(num_blocks=16, block_size=128)
        mgr.kv_pool = pool
        try:
            c = _wrap_stack(pool, 3)
            k, v = _rand_kv(256, seed=2601)
            for li in range(3):
                c[li].update_and_fetch(k, v)
            mx.eval(*(a for x in c for a in x.pool_eval_arrays()))
            toks = list(range(1, 257))
            blocks = _apc.harvest_blocks_from_batch_cache(mgr, c, toks)
            warm = _apc.make_warm_kv_cache(blocks, kv_pool=pool)

            # Drop APC blocks, clear manager, release original request, and drain!
            mgr.release(blocks)
            mgr.clear()
            release_prompt_cache(c)
            pool.drain()

            # First touch on warm MUST read intact, non-NaN KV across all 3 layers!
            for li in range(3):
                wk, wv = warm[li].keys, warm[li].values
                mx.eval(wk, wv)
                assert not bool(mx.any(mx.isnan(wk)).item())
                assert mx.array_equal(wk, k)
                assert mx.array_equal(wv, v)
            release_prompt_cache(warm)
            pool.drain()
            assert pool.live_page_count() == 0
        finally:
            pool.close()

    def test_trim_commit_below_shared_bound_and_multilayer_restore_dense_kv(self, monkeypatch):
        """Regression #2: appending below shared_bound after trim+commit copies on write
        without corrupting APC span; multi-layer restore_dense_kv under audit preserves layer 0."""
        monkeypatch.setenv("GMLX_KV_PAGED_AUDIT", "1")
        pool = _make_pool(n_layers=2, page_size=128, budget_pages=16)
        try:
            # Turn 1 writes 64 tokens and retires span (shared_bound = 64).
            t1 = _wrap_stack(pool, 2)
            k1, v1 = _rand_kv(64, seed=2701)
            for li in range(2):
                t1[li].update_and_fetch(k1, v1)
            mx.eval(*(a for x in t1 for a in x.pool_eval_arrays()))
            span1 = pool.capture_span(t1[0].lease, 64, retire=True)
            assert span1 is not None
            release_prompt_cache(t1)

            # Turn 2 adopts at 64, trims to 32 (below shared_bound=64!), commits, and appends!
            t2 = _wrap_stack(pool, 2)
            for li in range(2):
                t2[li].set_pending_span(span1, 64)
            # Admit first, then trim below shared_bound.
            k_ext, v_ext = _rand_kv(8, seed=2702)
            for li in range(2):
                t2[li].update_and_fetch(k_ext, v_ext)
            mx.eval(*(a for x in t2 for a in x.pool_eval_arrays()))
            for li in range(2):
                t2[li].trim(40)  # offset -> 32 < shared_bound 64
            commit_prompt_cache(t2)
            k_new, v_new = _rand_kv(16, seed=2703)
            for li in range(2):
                pk, pv = t2[li].update_and_fetch(k_new, v_new)
                mx.eval(pk, pv)
                assert mx.array_equal(pk, mx.concatenate([k1[..., :32, :], k_new], axis=2))
            # Shared span1 must be 100% uncorrupted!
            mk, mv, mlen = span1.materialize_layer(0)
            mx.eval(mk, mv)
            assert mlen == 64 and mx.array_equal(mk, k1) and mx.array_equal(mv, v1)

            # Multi-layer restore_dense_kv on a populated cache under audit preserves all layers!
            k_r0, v_r0 = _rand_kv(24, seed=2710)
            k_r1, v_r1 = _rand_kv(24, seed=2711)
            t2[0].restore_dense_kv(k_r0, v_r0, 24)
            t2[1].restore_dense_kv(k_r1, v_r1, 24)
            mx.eval(*(a for x in t2 for a in x.pool_eval_arrays()))
            assert not bool(mx.any(mx.isnan(t2[0].keys)).item())
            assert mx.array_equal(t2[0].keys, k_r0)
            assert mx.array_equal(t2[1].keys, k_r1)

            release_prompt_cache(t2)
            span1.release()
            pool.drain()
            assert pool.live_page_count() == 0
        finally:
            pool.close()

    def test_dropped_verify_cursor_restore_does_not_leak_slab_deps(self):
        """Regression #4 & #5: restoring cursor drops unevaluated verify graph from
        pool._last_write_deps; two live rows sharing an extent keep independent deps."""
        from gmlx.spec.speculative import _cache_restore, _cache_snapshot

        pool = _make_pool(n_layers=1, page_size=128, budget_pages=16)
        try:
            ext = pool._allocate_extent(8)
            assert ext is not None
            r1 = _wrap_stack(pool, 1)
            r2 = _wrap_stack(pool, 1)
            k1, v1 = _rand_kv(16, seed=2801)
            k2, v2 = _rand_kv(16, seed=2802)
            pk1, pv1 = r1[0].update_and_fetch(k1, v1)
            mx.eval(pk1, pv1)

            # Build a droppable verify on r1, then restore cursor without evaluating!
            k_drop, v_drop = _rand_kv(8, seed=2803)
            with paged_no_grow(r1):
                snap = _cache_snapshot(r1)
                assert snap is not None
                _dk, _dv = r1[0].update_and_fetch(k_drop, v_drop)
                del _dk, _dv
                _cache_restore(snap)

            # Trigger slab_for_read (move/gather) -> must NOT execute dropped verify!
            r1[0].pool.ensure_capacity(r1[0].lease, r1[0].lease.capacity_rows + 128)
            assert r1[0].offset == 16
            assert mx.array_equal(r1[0].keys, k1)

            # Interleaved lazy writes from r1 and r2 sharing an extent keep both deps!
            k1b, v1b = _rand_kv(10, seed=2804)
            r1[0].update_and_fetch(k1b, v1b)  # lazy!
            r2[0].update_and_fetch(k2, v2)    # lazy on same extent!
            # Move r1 without intermediate eval -> must see r1's lazy write too!
            r1[0].pool.ensure_capacity(r1[0].lease, r1[0].lease.capacity_rows + 128)
            mx.eval(r1[0].keys, r2[0].keys)
            assert mx.array_equal(r1[0].keys, mx.concatenate([k1, k1b], axis=2))
            assert mx.array_equal(r2[0].keys, k2)

            release_prompt_cache(r1)
            release_prompt_cache(r2)
            pool.drain()
            assert pool.live_page_count() == 0
        finally:
            pool.close()

    def test_hybrid_rotating_plus_paged_ckpt_and_unaligned_disk_skeleton(self, tmp_path: Path):
        """Regression #9: hybrid RotatingKVCache + PagedKVCache ckpt_store keeps
        orig_b_full for rotating windows and writes unaligned KV tails to disk."""
        pool = _make_pool(n_layers=1, page_size=256, budget_pages=16)
        disk = _apc.DiskBlockStore(tmp_path / "hyb_disk", namespace="hybm2", num_workers=1)
        mgr = GmlxAPCManager(num_blocks=16, block_size=128, disk=disk)
        mgr._disk_min_free_ram_bytes = 0
        mgr.kv_pool = pool
        try:
            kv = _wrap_stack(pool, 1)
            rot = RotatingKVCache(max_size=256, keep=0)
            k_full, v_full = _rand_kv(150, seed=2901)  # pre-wrap (< 256) and unaligned (> 128)
            kv[0].update_and_fetch(k_full, v_full)
            rot.update_and_fetch(k_full, v_full)
            mx.eval(*kv[0].pool_eval_arrays(), rot.keys, rot.values)
            stack = [rot, kv[0]]
            toks = list(range(1, 151))
            stored = ckpt_store(mgr, toks, stack, skeleton_disk=True, kind="retire")
            assert stored == 150
            rec = next(iter(mgr._kq_ckpt_records.values()))
            assert rec.kv_span is not None
            # Rotating pre-wrap window shared its 128-token full block (not cloned whole)!
            assert len(rec.bounded_blocks) == 1
            assert rec.rot_tails is not None and rec.rot_tails[0].offset == 22

            release_prompt_cache(stack)
            warm, matched = ckpt_lookup(mgr, toks + [999])
            assert matched == 150 and warm is not None
            assert isinstance(warm[0], RotatingKVCache) and isinstance(warm[1], PagedKVCache)
            assert mx.array_equal(warm[1].keys, k_full)
            release_prompt_cache(warm)
            disk.flush()
            mgr.clear()
            pool.drain()
            assert pool.live_page_count() == 0
        finally:
            disk.close()
            pool.close()

    def test_mid_prefill_exact_store_preserves_live_abort_reset_and_commit_spec_round(self):
        """Regression #8 & #13: mid-prefill store_exact_cache (retire=False) keeps
        unretired abort reset intact; commit_speculative_round commits paged targets."""
        from gmlx._vendor.mlx_vlm.speculative.cache_state import commit_speculative_round

        pool = _make_pool(n_layers=1, page_size=128, budget_pages=16)
        mgr = GmlxAPCManager(num_blocks=16, block_size=128)
        mgr.kv_pool = pool
        try:
            c = _wrap_stack(pool, 1)
            k1, v1 = _rand_kv(64, seed=3001)
            c[0].update_and_fetch(k1, v1)
            mx.eval(*c[0].pool_eval_arrays())
            # Mid-prefill checkpoint (retire=False default): must NOT mark lease.retired.
            assert mgr.store_exact_cache(list(range(1, 65)), c)
            assert c[0].lease.retired is False
            # Continue appending past checkpoint, then abort unretired.
            k2, v2 = _rand_kv(20, seed=3002)
            c[0].update_and_fetch(k2, v2)
            mx.eval(*c[0].pool_eval_arrays())
            pid = c[0].lease.pages[0]
            release_prompt_cache(c)
            ext, slot = pool._ext_slot(pid)
            assert ext.fill_mark[slot] == 64  # reset cleanly to shared_bound!

            # commit_speculative_round (used by non-MTP dflash) commits paged targets.
            c2 = _wrap_stack(pool, 1)
            c2[0].update_and_fetch(k1, v1)
            mx.eval(*c2[0].pool_eval_arrays())
            fake_model = types.SimpleNamespace(
                rollback_speculative_cache=lambda caches, st, acc, bs: [
                    x.trim(bs - (int(acc) + 1)) for x in caches
                ]
            )
            commit_speculative_round(fake_model, c2, None, accepted=2, block_size=8)
            assert c2[0].offset == 59
            assert c2[0].lease.trimmed is False  # committed!
            c2[0].update_and_fetch(k2, v2)
            mx.eval(*c2[0].pool_eval_arrays())
            assert pool.pool_rollback_moves == 0

            release_prompt_cache(c2)
            mgr.clear()
            pool.drain()
            assert pool.live_page_count() == 0
        finally:
            pool.close()

    def test_aborted_lazy_append_drops_deps_and_ckpt_decline_releases_span(self):
        """Regression r2 #1 & #2: unretired release removes aborted lease from
        _last_write_deps so drain() does not eval aborted graphs; ckpt_store
        early decline after capture_span releases kv_span without leaking pages."""
        pool = _make_pool(n_layers=1, page_size=128, budget_pages=16)
        mgr = GmlxAPCManager(num_blocks=16, block_size=128)
        mgr.kv_pool = pool
        try:
            # 1. Aborted lazy append clears _last_write_deps before drain.
            c = _wrap_stack(pool, 1)
            k, v = _rand_kv(16, seed=3101)
            c[0].update_and_fetch(k, v)  # lazy, never evaluated
            assert len(pool._last_write_deps) == 1
            release_prompt_cache(c)
            assert len(pool._last_write_deps) == 0
            pool.drain()
            assert pool.live_page_count() == 0

            # 2. ckpt_store decline after capture_span (unclonable state) releases kv_span.
            class _BadState(ArraysCache):
                pass

            c2 = _wrap_stack(pool, 1)
            c2[0].update_and_fetch(k, v)
            mx.eval(*c2[0].pool_eval_arrays())
            # Trigger rotating canon decline after capture_span: RotatingKVCache with bad offset/empty keys.
            bad_rot = RotatingKVCache(max_size=128, keep=0)
            bad_rot.offset = 16
            # keys/values stay None -> rotating_canonical_window returns None -> early return 0!
            stored = ckpt_store(mgr, list(range(1, 17)), [c2[0], bad_rot], skeleton_disk=False)
            assert stored == 0
            release_prompt_cache(c2)
            pool.drain()
            assert pool.live_page_count() == 0
        finally:
            pool.close()


# ---------------------------------------------------------------------------
# 6. External review regression tests (correctness, serve block tier, locks)
# ---------------------------------------------------------------------------


@_NEEDS_KQ_POOL
class TestReviewRegressionFixes:
    def test_stale_page_hash_index_not_resurrected_after_extent_drop_or_compaction(self):
        """Regression: monotonic pool generation, quarantine hash cleanup, and
        generation-checked compaction rebind prevent dedup from swapping in
        another chat's pages."""
        pool = _make_pool(n_layers=1, page_size=128, budget_pages=8)
        try:
            # --- Case A: dropped extent ID reuse must not resurrect stale hash ---
            c_a = _wrap_stack(pool, 1)
            ka, va = _rand_kv(128, seed=4101)
            c_a[0].update_and_fetch(ka, va)
            mx.eval(*c_a[0].pool_eval_arrays())
            sp_a = pool.capture_span(
                c_a[0].lease, 128, retire=True, salted_page_hashes=(777001,)
            )
            assert sp_a is not None
            eid_a = sp_a.pages[0] >> 20
            release_prompt_cache(c_a)
            # Evict Chat A and drop extent 0 completely.
            sp_a.release()
            pool.drain()
            assert pool.drop_empty_extents() > 0
            assert pool.slab_bytes() == 0

            # Chat B allocates a fresh extent reusing extent_id == eid_a with
            # DIFFERENT values B != A.
            c_b = _wrap_stack(pool, 1)
            kb, vb = _rand_kv(128, seed=4102)
            c_b[0].update_and_fetch(kb, vb)
            mx.eval(*c_b[0].pool_eval_arrays())
            sp_b = pool.capture_span(
                c_b[0].lease, 128, retire=True, salted_page_hashes=(777002,)
            )
            assert sp_b is not None
            assert (sp_b.pages[0] >> 20) == eid_a
            release_prompt_cache(c_b)

            # Even if a stale entry with old gen=0 were present for H_A -> eid_a/slot0,
            # Chat B's generation is strictly newer, so returning Chat A must NOT dedup
            # onto Chat B's page.
            pool.page_hash_index[(777001, pool.layout_sig)] = (sp_b.pages[0], 0)
            c_a2 = _wrap_stack(pool, 1)
            c_a2[0].update_and_fetch(ka, va)
            mx.eval(*c_a2[0].pool_eval_arrays())
            sp_a2 = pool.capture_span(
                c_a2[0].lease, 128, retire=True, salted_page_hashes=(777001,)
            )
            assert sp_a2 is not None
            release_prompt_cache(c_a2)
            pool.dedup_span(sp_a2)
            assert sp_a2.pages[0] != sp_b.pages[0]
            ra_k, ra_v, _ = sp_a2.materialize_layer(0)
            mx.eval(ra_k, ra_v)
            assert mx.array_equal(ra_k, ka)
            assert mx.array_equal(ra_v, va)
            sp_a2.release()
            sp_b.release()
            pool.drain()
            pool.drop_empty_extents()

            # --- Case B: compact_idle must drop stale hash entries instead of rebinding ---
            # Allocate two 1-page extents so extent 1 compacts into extent 0.
            bpp = pool.bytes_per_page
            pool2 = _make_pool(
                n_layers=1, page_size=128, budget_pages=8, headroom_fn=lambda: bpp
            )
            try:
                c0 = _wrap_stack(pool2, 1)
                c0[0].set_admission_hint(128, 0)
                k0, v0 = _rand_kv(128, seed=4103)
                c0[0].update_and_fetch(k0, v0)
                mx.eval(*c0[0].pool_eval_arrays())
                c1 = _wrap_stack(pool2, 1)
                c1[0].set_admission_hint(128, 0)
                k1, v1 = _rand_kv(128, seed=4104)
                c1[0].update_and_fetch(k1, v1)
                mx.eval(*c1[0].pool_eval_arrays())
                sp1 = pool2.capture_span(
                    c1[0].lease, 128, retire=True, salted_page_hashes=(888002,)
                )
                assert sp1 is not None
                src_pid = sp1.pages[0]
                src_gen = pool2.page_generation(src_pid)
                # Inject a stale entry pointing at src_pid with an older generation.
                stale_key = (888001, pool2.layout_sig)
                pool2.page_hash_index[stale_key] = (src_pid, src_gen - 1)
                release_prompt_cache(c0)
                release_prompt_cache(c1)
                pool2.drain()
                moved = pool2.compact_idle()
                assert moved >= 1
                # Stale entry MUST be dropped (not rebound to the moved page!).
                assert stale_key not in pool2.page_hash_index
                # Live entry for Chat B MUST be rebound to sp1's new page + gen.
                live_entry = pool2.page_hash_index.get((888002, pool2.layout_sig))
                assert live_entry == (sp1.pages[0], pool2.page_generation(sp1.pages[0]))
                sp1.release()
                pool2.drain()
                assert pool2.live_page_count() == 0
            finally:
                pool2.close()

            # --- Case C: duplicate cpid within one span preserves exact refcount ---
            c_dup = _wrap_stack(pool, 1)
            k_one, v_one = _rand_kv(128, seed=4105)
            k_two = mx.concatenate([k_one, k_one], axis=2)
            v_two = mx.concatenate([v_one, v_one], axis=2)
            c_dup[0].update_and_fetch(k_two, v_two)
            mx.eval(*c_dup[0].pool_eval_arrays())
            sp_dup = pool.capture_span(
                c_dup[0].lease,
                256,
                retire=True,
                salted_page_hashes=(999001, 999001),
            )
            assert sp_dup is not None
            release_prompt_cache(c_dup)
            pool.dedup_span(sp_dup)
            assert sp_dup.pages[0] == sp_dup.pages[1]
            cpid = sp_dup.pages[0]
            ext, slot = pool._ext_slot(cpid)
            assert ext.refcount[slot] == 2
            sp_dup.release()
            pool.drain()
            assert pool.live_page_count() == 0
        finally:
            pool.close()

    def test_served_block_tier_batch_generator_with_lone_harvest_patch(self, monkeypatch):
        """Regression: BatchGenerator (batch_idx=0) with install_apc_lone_harvest()
        stores zero-copy PagedBlockHandles instead of dense copies, and restores
        them cleanly through _kq_lone_warm_cache."""
        from gmlx._vendor.mlx_vlm.generate.ar import BatchGenerator
        from gmlx.serve.patches.apc import install_apc_lone_harvest

        # Preserve module globals so other tests in the same xdist worker see stock apc.
        monkeypatch.setattr(
            _apc, "harvest_blocks_from_batch_cache", _apc.harvest_blocks_from_batch_cache
        )
        monkeypatch.setattr(
            _apc, "_kq_lone_harvest", getattr(_apc, "_kq_lone_harvest", False), raising=False
        )
        install_apc_lone_harvest()

        pool = _make_pool(n_layers=2, page_size=128, budget_pages=16, heads=2, dim=16)
        mgr = GmlxAPCManager(num_blocks=16, block_size=128)
        mgr.kv_pool = pool

        class _TinyModel:
            def __init__(self):
                self.vocab = 64
                self.language_model = self

            def make_cache(self):
                return [KVCache(), KVCache()]

            def get_input_embeddings(self, input_ids, **kwargs):
                seq = int(input_ids.shape[1])
                b = int(input_ids.shape[0])
                toks_f = input_ids.astype(mx.float16).reshape(b, seq, 1)
                emb = mx.broadcast_to(toks_f, (b, seq, 16))
                return types.SimpleNamespace(inputs_embeds=emb)

            def __call__(self, inputs=None, inputs_embeds=None, cache=None, **kwargs):
                if inputs_embeds is not None:
                    b, seq = int(inputs_embeds.shape[0]), int(inputs_embeds.shape[1])
                    toks_f = inputs_embeds[:, :, :1].reshape(b, 1, seq, 1)
                else:
                    b, seq = int(inputs.shape[0]), int(inputs.shape[1])
                    toks_f = inputs.astype(mx.float16).reshape(b, 1, seq, 1)
                off = int(cache[0].offset) if cache else 0
                base = (mx.arange(seq, dtype=mx.float16) + mx.array(off, dtype=mx.float16)).reshape(1, 1, seq, 1)
                k = mx.broadcast_to(toks_f + base * mx.array(0.01, dtype=mx.float16), (b, 2, seq, 16))
                v = mx.broadcast_to(toks_f * mx.array(0.5, dtype=mx.float16) - base * mx.array(0.01, dtype=mx.float16), (b, 2, seq, 16))
                for c in cache:
                    c.update_and_fetch(k, v)
                logits = mx.zeros((b, seq, self.vocab), dtype=mx.float32)
                return types.SimpleNamespace(logits=logits)

        model = _TinyModel()

        class _StopCriteria:
            def __init__(self):
                self.stop_id_sequences: list = []
                self.eos_token_ids = {999}

            def add_eos_token_ids(self, ids):
                self.eos_token_ids.update(ids or ())

            def __call__(self, tok):
                return tok in self.eos_token_ids

        sc = _StopCriteria()
        proc = types.SimpleNamespace(
            tokenizer=types.SimpleNamespace(
                eos_token_ids={999},
                stopping_criteria=sc,
            )
        )
        gen = BatchGenerator(
            model,
            proc,
            stop_tokens={999},
            apc_manager=mgr,
            kv_pool=pool,
        )
        try:
            prompt = list(range(1, 260))  # 2 full 128-token blocks + 3 tail tokens
            p_emb = model.get_input_embeddings(mx.array([prompt], dtype=mx.int32)).inputs_embeds
            gen.insert([prompt], [1], prompt_kwargs=[{"inputs_embeds": p_emb}])
            for _ in range(4):
                _, gen_resps = gen.next()
                if gen_resps:
                    break

            # Block tier MUST hold zero-copy PagedBlockHandles, NOT dense KVBlockHandles!
            assert len(mgr.hash_table) == 2
            for blk in mgr.hash_table.values():
                h = blk.kv_handle()
                assert getattr(h, "is_paged", False) is True
                assert h.pool is pool
                assert h.buffers() == 0

            # Lookup with BatchGenerator's own extra_hash and warm-restore via _kq_lone_warm_cache.
            eh = gen._apc_extra_hash({"inputs_embeds": p_emb})
            matched, n_tok = mgr.lookup_prefix(prompt, extra_hash=eh)
            assert n_tok == 256
            assert len(matched) == 2

            warm = gen._kq_lone_warm_cache([{"matched_blocks": matched, "prefix_len": n_tok}])
            assert warm is not None
            assert all(isinstance(c, PagedKVCache) for c in warm)
            assert warm[0].offset == 256
            wk0, wv0 = warm[0].keys, warm[0].values
            mx.eval(wk0, wv0)
            exp_toks = mx.array(prompt[:256], dtype=mx.float16).reshape(1, 1, 256, 1)
            exp_base = mx.arange(256, dtype=mx.float16).reshape(1, 1, 256, 1)
            assert mx.allclose(wk0, mx.broadcast_to(exp_toks + exp_base * mx.array(0.01, dtype=mx.float16), (1, 2, 256, 16)))
            assert mx.allclose(wv0, mx.broadcast_to(exp_toks * mx.array(0.5, dtype=mx.float16) - exp_base * mx.array(0.01, dtype=mx.float16), (1, 2, 256, 16)))
            release_prompt_cache(warm)
            mgr.release(matched)

            # Second request through BatchGenerator itself hits those paged blocks.
            hits_before = mgr.stats.hits
            gen.insert([prompt], [1], prompt_kwargs=[{"inputs_embeds": p_emb}])
            for _ in range(4):
                _, gen_resps2 = gen.next()
                if gen_resps2:
                    break
            assert mgr.stats.hits == hits_before + 1
            assert mgr.stats.matched_tokens >= 256
        finally:
            gen.close()
            mgr.clear()
            pool.close()

    def test_admit_from_blocks_survives_compaction_and_mixed_paged_dense_matches(self):
        """Regression: _admit_from_blocks reads live compacted block page_ids
        after shortfall compaction; mixed paged+dense matches work cleanly in
        join_blocks and make_warm_kv_cache; store_paged_kv_blocks enforces
        MediaSalt _chain_held."""
        from gmlx.cache.apc_blocks import join_blocks
        from gmlx.cache.apc_manager import MediaSalt

        bpp = 2 * 2 * 2 * 128 * 16 * 2
        pool = _make_pool(
            n_layers=2, page_size=128, budget_pages=8, headroom_fn=lambda: bpp
        )
        mgr = GmlxAPCManager(num_blocks=16, block_size=128)
        mgr.kv_pool = pool
        pool.register_evict_callback(lambda want: mgr.evict_bytes(want))
        try:
            # --- Case A: compaction during _admit_from_blocks ---
            # Extent 0 (3 pages): evictable exact entry at slot 0; Extent 1 (3 pages):
            # cached block at slot 0 (pid = 1<<20). Then lower headroom to 0 so
            # _admit_from_blocks runs Step 5 eviction of c_evict + compact_idle()
            # moving the block's page from extent 1 -> extent 0 before scatter-copy!
            pool._headroom_fn = lambda: 6 * bpp
            c_evict = _wrap_stack(pool, 2)
            c_evict[0].set_admission_hint(128, 0)
            kf, vf = _rand_kv(128, seed=4201)
            for li in range(2):
                c_evict[li].update_and_fetch(kf, vf)
            mx.eval(*(a for x in c_evict for a in x.pool_eval_arrays()))
            assert mgr.store_exact_cache(list(range(9000, 9128)), c_evict)

            c_blk = _wrap_stack(pool, 2)
            c_blk[0].set_admission_hint(128, 0)
            kb, vb = _rand_kv(128, seed=4202)
            for li in range(2):
                c_blk[li].update_and_fetch(kb, vb)
            mx.eval(*(a for x in c_blk for a in x.pool_eval_arrays()))
            toks_b = list(range(10, 138))
            blks = mgr.store_paged_kv_blocks(toks_b, c_blk)
            assert len(blks) == 1
            orig_blk_pid = blks[0].kv_handle().page_id
            assert (orig_blk_pid >> 20) >= 1  # sits in extent >= 1 above c_evict
            mgr.release(blks)
            release_prompt_cache(c_blk)
            release_prompt_cache(c_evict)
            pool.drain()
            pool._headroom_fn = lambda: 0

            matched, mlen = mgr.lookup_prefix(toks_b)
            assert mlen == 128
            warm = _apc.make_warm_kv_cache(matched, kv_pool=pool)
            assert isinstance(warm[0], PagedKVCache)
            comp_before = pool.pool_compaction_moves
            # Need 512 tokens (4 pages > 3-page extent 1) -> forces copy path
            # in _admit_from_blocks, which runs Step 5 evicting c_evict in
            # extent 0 and compacting the block from extent 1 -> extent 0!
            k_suf, v_suf = _rand_kv(384, seed=4203)
            for li in range(2):
                rk, rv = warm[li].update_and_fetch(k_suf, v_suf)
                mx.eval(rk, rv)
                assert mx.array_equal(rk[..., :128, :], kb)
                assert mx.array_equal(rv[..., :128, :], vb)
                assert mx.array_equal(rk[..., 128:512, :], k_suf)
                assert mx.array_equal(rv[..., 128:512, :], v_suf)
            assert pool.pool_compaction_moves > comp_before
            assert matched[0].kv_handle().page_id != orig_blk_pid
            release_prompt_cache(warm)
            mgr.release(matched)
            pool._headroom_fn = lambda: bpp

            # --- Case B: mixed paged + dense blocks in join_blocks & make_warm_kv_cache ---
            mgr2 = GmlxAPCManager(num_blocks=16, block_size=128)
            mgr2.kv_pool = pool
            toks2 = list(range(500, 756))  # 2 blocks of 128
            k_b0, v_b0 = _rand_kv(128, seed=4204)
            k_b1, v_b1 = _rand_kv(128, seed=4205)
            # Store block 0 as dense KVBlockHandle.
            dense_blks = mgr2.store_kv_blocks(toks2[:128], [k_b0, k_b0], [v_b0, v_b0])
            assert len(dense_blks) == 1
            assert not getattr(dense_blks[0].kv_handle(), "is_paged", False)
            mgr2.release(dense_blks)
            # Store block 1 as PagedBlockHandle (skip first 128 tokens).
            c_p = _wrap_stack(pool, 2)
            for li in range(2):
                c_p[li].update_and_fetch(mx.concatenate([k_b0, k_b1], axis=2), mx.concatenate([v_b0, v_b1], axis=2))
            mx.eval(*(a for x in c_p for a in x.pool_eval_arrays()))
            paged_blks = mgr2.store_paged_kv_blocks(toks2, c_p, skip_first_n_tokens=128)
            assert len(paged_blks) == 1
            assert getattr(paged_blks[0].kv_handle(), "is_paged", False)
            mgr2.release(paged_blks)
            release_prompt_cache(c_p)

            mixed, mixed_len = mgr2.lookup_prefix(toks2)
            assert mixed_len == 256 and len(mixed) == 2
            # Both orders (dense+paged and paged+dense) must join cleanly.
            joined = join_blocks(mixed)
            assert len(joined) == 2
            mx.eval(joined[0][0], joined[0][1])
            assert mx.array_equal(joined[0][0], mx.concatenate([k_b0, k_b1], axis=2))
            assert mx.array_equal(joined[0][1], mx.concatenate([v_b0, v_b1], axis=2))
            joined_rev = join_blocks([mixed[1], mixed[0]])
            mx.eval(joined_rev[0][0], joined_rev[0][1])
            assert mx.array_equal(joined_rev[0][0], mx.concatenate([k_b1, k_b0], axis=2))
            # make_warm_kv_cache on mixed match falls back to dense join cleanly.
            warm_mix = _apc.make_warm_kv_cache(mixed, kv_pool=pool)
            assert len(warm_mix) == 2 and warm_mix[0].offset == 256
            mx.eval(warm_mix[0].keys, warm_mix[0].values)
            assert mx.array_equal(warm_mix[0].keys[..., :256, :], mx.concatenate([k_b0, k_b1], axis=2))
            mgr2.release(mixed)
            mgr2.clear()

            # --- Case C: MediaSalt _chain_held guard in store_paged_kv_blocks ---
            mgr3 = GmlxAPCManager(num_blocks=16, block_size=128)
            mgr3.kv_pool = pool
            msalt = MediaSalt(0, ((10, 12345),))
            c_ms = _wrap_stack(pool, 2)
            for li in range(2):
                c_ms[li].update_and_fetch(mx.concatenate([k_b0, k_b1], axis=2), mx.concatenate([v_b0, v_b1], axis=2))
            mx.eval(*(a for x in c_ms for a in x.pool_eval_arrays()))
            # Ask to skip first 128 tokens when block 0 is NOT held -> must store both blocks!
            ms_blks = mgr3.store_paged_kv_blocks(
                toks2, c_ms, extra_hash=msalt, skip_first_n_tokens=128
            )
            assert len(ms_blks) == 2
            mgr3.release(ms_blks)
            release_prompt_cache(c_ms)
            mgr3.clear()
        finally:
            mgr.clear()
            pool.close()

    def test_vlm_nested_text_config_and_max_pages_per_row_error(self):
        """Regression: build_page_pool_for_model reads nested text_config /
        language_model.args (no 32k clamp on Qwen3.5/Gemma-4 VLMs), and
        exceeding max_pages_per_row raises ValueError instead of silent clamp."""
        # VLM with dict text_config.
        vlm1 = types.SimpleNamespace(
            config=types.SimpleNamespace(
                model_type="qwen3_5_vl",
                text_config={"max_position_embeddings": 262144},
            ),
            language_model=types.SimpleNamespace(
                make_cache=lambda: [KVCache(), KVCache()]
            ),
        )
        p1 = build_page_pool_for_model(vlm1, env={"GMLX_KV_PAGED": "dense"})
        assert p1 is not None
        try:
            assert p1.context_length == 262144
            assert p1.num_layers == 2
        finally:
            p1.close()

        # VLM with language_model.args.
        vlm2 = types.SimpleNamespace(
            config=types.SimpleNamespace(model_type="gemma4_vlm"),
            language_model=types.SimpleNamespace(
                args=types.SimpleNamespace(max_position_embeddings=131072),
                make_cache=lambda: [KVCache()],
            ),
        )
        p2 = build_page_pool_for_model(vlm2, env={"GMLX_KV_PAGED": "dense"})
        assert p2 is not None
        try:
            assert p2.context_length == 131072
            assert p2.num_layers == 1
        finally:
            p2.close()

        # Exceeding max_pages_per_row raises ValueError on direct ensure_capacity
        # (no silent clamping) while PagedKVCache.update_and_fetch falls back
        # cleanly to dense KVCache preserving all rows.
        small = _make_pool(n_layers=1, page_size=128, context_length=256, budget_pages=8)
        try:
            c = _wrap_stack(small, 1)
            k, v = _rand_kv(256, seed=4301)
            c[0].update_and_fetch(k, v)
            mx.eval(*c[0].pool_eval_arrays())
            with pytest.raises(ValueError, match="exceeds PagePool context_length"):
                small.ensure_capacity(c[0].lease, 257)
            k1, v1 = _rand_kv(1, seed=4302)
            out_k, out_v = c[0].update_and_fetch(k1, v1)
            mx.eval(out_k, out_v)
            assert c[0]._dense_fallback is True
            assert c[0].offset == 257
            assert mx.array_equal(out_k, mx.concatenate([k, k1], axis=2))
            assert mx.array_equal(out_v, mx.concatenate([v, v1], axis=2))
            release_prompt_cache(c)
        finally:
            small.close()

    def test_zero_headroom_long_prompt_dense_fallback_and_tick_guard_mark(self):
        """Regression: under zero estimated headroom, prompts longer than 16
        pages allocate a right-sized extent (not 16 1-page extents), a second
        chat works after headroom recovers, genuine 16-extent exhaustion raises
        PagePoolOutOfMemoryError recognized by tick_guard.is_memory_error, and
        PagedKVCache falls back cleanly to dense KVCache without refusing layers."""
        from gmlx.cache.page_pool import PagePoolOutOfMemoryError
        from gmlx.serve.tick_guard import is_allocator_refusal, is_memory_error

        # 1. 2,560-token prompt (20 pages at P=128 > 16 extents) with zero headroom,
        #    continued decode, then second chat after headroom recovers!
        headroom_box = [0]
        pool = _make_pool(
            n_layers=2,
            page_size=128,
            context_length=8192,
            budget_pages=32,
            headroom_fn=lambda: headroom_box[0],
        )
        try:
            c1 = _wrap_stack(pool, 2)
            c1[0].set_admission_hint(2560, 256)
            k1, v1 = _rand_kv(2560, seed=4401)
            for li in range(2):
                rk, rv = c1[li].update_and_fetch(k1, v1)
                mx.eval(rk, rv)
                assert mx.array_equal(rk, k1)
                assert mx.array_equal(rv, v1)
            # Continued decode past 2,560 tokens still works under zero headroom.
            k_dec, v_dec = _rand_kv(128, seed=4402)
            for li in range(2):
                rk, rv = c1[li].update_and_fetch(k_dec, v_dec)
                mx.eval(rk, rv)
                assert rk.shape[2] == 2688

            # Headroom recovers while first chat is still open -> second chat works!
            headroom_box[0] = 32 * pool.bytes_per_page
            c2 = _wrap_stack(pool, 2)
            c2[0].set_admission_hint(256, 0)
            k2, v2 = _rand_kv(256, seed=4403)
            for li in range(2):
                rk2, rv2 = c2[li].update_and_fetch(k2, v2)
                mx.eval(rk2, rv2)
                assert mx.array_equal(rk2, k2)
            release_prompt_cache(c2)
            release_prompt_cache(c1)
        finally:
            pool.close()

        # 2. Genuine 16-extent exhaustion: direct admit_lease raises
        #    PagePoolOutOfMemoryError (recognized by tick_guard.is_memory_error),
        #    while PagedKVCache falls back cleanly to dense KVCache for the 17th
        #    chat AND for a mid-growth row without permanently refusing layers!
        bpp = 2 * 2 * 2 * 128 * 16 * 2
        pool2 = _make_pool(
            n_layers=2,
            page_size=128,
            context_length=4096,
            budget_pages=32,
            headroom_fn=lambda: bpp,
        )
        held = []
        try:
            # Fill all 16 extent slots with 16 live 1-page extents.
            for idx in range(16):
                ext = pool2._allocate_extent(1, allow_floor=False)
                assert ext is not None
                ci = _wrap_stack(pool2, 2)
                # Bind lease directly to that 1-page extent so all 16 slots are live.
                pids = pool2._claim_run(ext.extent_id, 0, 1)
                pool2._bind_lease_pages(ci[0].lease, pids, True, offset=0, committed=0)
                ks, vs = _rand_kv(64, seed=4410 + idx)
                for li in range(2):
                    ci[li].update_and_fetch(ks, vs)
                mx.eval(*(a for x in ci for a in x.pool_eval_arrays()))
                held.append(ci)

            # Direct admit_lease raises PagePoolOutOfMemoryError recognized by tick_guard.
            extra_direct = _wrap_stack(pool2, 2)
            with pytest.raises(PagePoolOutOfMemoryError) as exc_info:
                pool2.admit_lease(extra_direct[0].lease, 128)
            assert is_memory_error(exc_info.value) is True
            assert is_allocator_refusal(exc_info.value) is True
            release_prompt_cache(extra_direct)

            # 17th chat through PagedKVCache falls back cleanly to dense KVCache!
            c17 = _wrap_stack(pool2, 2)
            k17, v17 = _rand_kv(64, seed=4490)
            for li in range(2):
                rk, rv = c17[li].update_and_fetch(k17, v17)
                mx.eval(rk, rv)
                assert mx.array_equal(rk, k17)
                assert mx.array_equal(rv, v17)
                assert c17[li]._dense_fallback is True
            # Layer was NOT permanently refused on the pool!
            assert not pool2.is_layer_refused(0)
            assert not pool2.is_layer_refused(1)
            release_prompt_cache(c17)

            # Existing live row growing past 1 page while all 16 extents are full
            # also falls back cleanly to dense KVCache preserving its [0, 64) rows!
            grow_c = held[0]
            k_orig0 = mx.contiguous(grow_c[0].keys)
            v_orig0 = mx.contiguous(grow_c[0].values)
            mx.eval(k_orig0, v_orig0)
            k_more, v_more = _rand_kv(128, seed=4491)
            for li in range(2):
                rk, rv = grow_c[li].update_and_fetch(k_more, v_more)
                mx.eval(rk, rv)
                assert rk.shape[2] == 192
                assert grow_c[li]._dense_fallback is True
            assert mx.array_equal(grow_c[0].keys[..., :64, :], k_orig0)
            assert mx.array_equal(grow_c[0].values[..., :64, :], v_orig0)
            assert mx.array_equal(grow_c[0].keys[..., 64:192, :], k_more)

            # Re-fill freed slot 0 so all 16 extents are full again, then verify
            # prepare_paged_capacity() and _read_kv_pair() on a pending span both
            # fall back cleanly to dense KVCache instead of raising!
            pool2.drain()
            pool2.drop_empty_extents()
            ext_refill = pool2._allocate_extent(1, allow_floor=False)
            assert ext_refill is not None
            refill_c = _wrap_stack(pool2, 2)
            rpids = pool2._claim_run(ext_refill.extent_id, 0, 1)
            pool2._bind_lease_pages(refill_c[0].lease, rpids, True, offset=0, committed=0)
            for li in range(2):
                refill_c[li].update_and_fetch(k17, v17)
            mx.eval(*(a for x in refill_c for a in x.pool_eval_arrays()))
            held.append(refill_c)

            # prepare_paged_capacity on held[1] (offset=64, cap=128) needing +128 rows.
            prep_c = held[1]
            prepare_paged_capacity(prep_c, 128)
            assert prep_c[0]._dense_fallback is True
            assert prep_c[0].offset == 64

            # Re-fill slot 1 again, then test _read_kv_pair on a pending span hit.
            pool2.drain()
            pool2.drop_empty_extents()
            ext_refill2 = pool2._allocate_extent(1, allow_floor=False)
            assert ext_refill2 is not None
            refill_c2 = _wrap_stack(pool2, 2)
            rpids2 = pool2._claim_run(ext_refill2.extent_id, 0, 1)
            pool2._bind_lease_pages(refill_c2[0].lease, rpids2, True, offset=0, committed=0)
            for li in range(2):
                refill_c2[li].update_and_fetch(k17, v17)
            mx.eval(*(a for x in refill_c2 for a in x.pool_eval_arrays()))
            held.append(refill_c2)

            sp_warm = pool2.capture_span(refill_c2[0].lease, 64, retire=False)
            assert sp_warm is not None
            warm_read = _wrap_stack(pool2, 2)
            for li in range(2):
                warm_read[li].set_pending_span(sp_warm, 64)
            # All 16 extents are full and refill_c2 still owns its page (can't adopt),
            # so reading warm_read[0].keys triggers dense fallback cleanly!
            wk = warm_read[0].keys
            assert wk is not None and wk.shape[2] == 64
            assert warm_read[0]._dense_fallback is True
            mx.eval(wk)
            assert mx.array_equal(wk, k17)
            release_prompt_cache(warm_read)
            sp_warm.release()
        finally:
            for ci in held:
                release_prompt_cache(ci)
            pool2.close()

    def test_cross_thread_eviction_and_step_d_order(self):
        """Regression: off-thread eviction never calls Metal drain/compact (no
        'There is no Stream' error and stays registered), and run_step_d reclaims
        retired soft tails / dedup BEFORE evicting any APC/L0 entry."""
        from gmlx.memory import reclaim as _reclaim

        pool = _make_pool(n_layers=1, page_size=128, budget_pages=16)
        mgr = GmlxAPCManager(num_blocks=16, block_size=128)
        mgr.kv_pool = pool
        pool.register_evict_callback(lambda want: mgr.evict_bytes(want))
        reg_name = pool.register_governor()
        try:
            # --- Case A: off-thread eviction with pending lazy write ---
            c = _wrap_stack(pool, 1)
            k, v = _rand_kv(128, seed=4501)
            c[0].update_and_fetch(k, v)  # intentionally lazy -> _last_write_deps non-empty!
            assert len(pool._last_write_deps) == 1
            errors: list[BaseException] = []

            def _worker():
                try:
                    pool.evict_bytes(pool.slab_bytes())
                    pool.governor_evict(1.0)
                    _reclaim.run_step_d(pool.slab_bytes())
                except BaseException as exc:  # pragma: no cover
                    errors.append(exc)

            t = threading.Thread(target=_worker)
            t.start()
            t.join()
            assert not errors
            # Pool must remain registered in reclaim!
            assert any(n == reg_name for n, _, _, _ in _reclaim.reclaimables("kvpool"))
            mx.eval(*c[0].pool_eval_arrays())
            release_prompt_cache(c)
            pool.drain()
            assert pool.live_page_count() == 0
        finally:
            mgr.clear()
            pool.close()

        # --- Case B: run_step_d reclaims retired soft tails + compacts BEFORE evicting APC ---
        bpp = 1 * 2 * 2 * 128 * 16 * 2
        pool2 = _make_pool(
            n_layers=1, page_size=128, budget_pages=16, headroom_fn=lambda: 3 * bpp
        )
        mgr2 = GmlxAPCManager(num_blocks=16, block_size=128)
        mgr2.kv_pool = pool2
        pool2.register_evict_callback(lambda want: mgr2.evict_bytes(want))
        pool2.register_governor()
        apc_reg = f"apc:{id(mgr2)}"
        _reclaim._register_weak(_reclaim._APC_REFS, apc_reg, mgr2)
        try:
            # Extent 0 (3 pages): 1 data page + 2 soft-tail pages (all 3 occupied).
            c1 = _wrap_stack(pool2, 1)
            c1[0].set_admission_hint(128, 128)
            k1, v1 = _rand_kv(128, seed=4502)
            c1[0].update_and_fetch(k1, v1)
            mx.eval(*c1[0].pool_eval_arrays())
            assert mgr2._store_exact_paged(
                list(range(1, 129)), c1, extra_hash=0, salt=0, retire=True
            )
            release_prompt_cache(c1)
            assert len(pool2._retired_soft_tails) == 1

            # Extent 1 (3 pages): second idle exact entry (headroom allows Step 2
            # extent allocation so c1's retired soft tail stays intact until run_step_d).
            c2 = _wrap_stack(pool2, 1)
            c2[0].set_admission_hint(128, 0)
            k2, v2 = _rand_kv(128, seed=4503)
            c2[0].update_and_fetch(k2, v2)
            mx.eval(*c2[0].pool_eval_arrays())
            assert mgr2._store_exact_paged(
                list(range(500, 628)), c2, extra_hash=0, salt=0, retire=False
            )
            release_prompt_cache(c2)
            pool2.drain()
            assert len(pool2._retired_soft_tails) == 1
            assert pool2.drop_empty_extents() == 0

            freed, _ = _reclaim.run_step_d(bpp)
            assert freed >= bpp
            assert len(pool2._retired_soft_tails) == 0
            assert pool2.pool_compaction_moves >= 1
            # NEITHER exact-tier APC entry was evicted!
            assert len(mgr2._exact_cache) == 2
        finally:
            _reclaim.unregister_cache(apc_reg)
            _reclaim._APC_REFS.pop(apc_reg, None)
            mgr2.clear()
            pool2.close()

    def test_admission_pricing_shared_checkpoint_and_os_reclaimable_bytes(self):
        """Regression: admit_bytes prices full dense per-token rate even when
        all pages are shared with a checkpoint, and os_reclaimable_bytes /
        os_evictable_bytes return 0 for free slots trapped inside live extents."""
        pool = _make_pool(n_layers=2, page_size=128, context_length=4096, budget_pages=32)
        mgr = GmlxAPCManager(num_blocks=32, block_size=128)
        mgr.kv_pool = pool
        try:
            # 16-page (2048-token) row sharing all 16 pages with a checkpoint.
            c = _wrap_stack(pool, 2)
            k, v = _rand_kv(2048, seed=4601)
            for li in range(2):
                c[li].update_and_fetch(k, v)
            mx.eval(*(a for x in c for a in x.pool_eval_arrays()))
            rate_before, depth_before, _ = c[0].admit_bytes()
            assert depth_before == 2048
            assert mgr.store_exact_cache(list(range(1, 2049)), c)
            rate_after, depth_after, _ = c[0].admit_bytes()
            assert depth_after == 2048
            assert rate_after == pytest.approx(rate_before)
            release_prompt_cache(c)
            mgr.clear()
            pool.drain()
            pool.drop_empty_extents()

            # Allocate an 8-page extent with 1 live row occupying 1 page (7 free
            # slots trapped inside that live extent).
            ext0 = pool._allocate_extent(8)
            assert ext0 is not None and ext0.num_pages >= 8
            live = _wrap_stack(pool, 2)
            live[0].set_admission_hint(128, 0)
            ks, vs = _rand_kv(128, seed=4602)
            for li in range(2):
                live[li].update_and_fetch(ks, vs)
            mx.eval(*(a for x in live for a in x.pool_eval_arrays()))
            assert pool.free_page_count() >= 5
            assert pool.reclaimable_room_bytes() > 0
            # Free pages inside a live extent CANNOT be returned to the OS!
            assert pool.os_reclaimable_bytes() == 0
            assert pool.os_evictable_bytes() == 0

            # A second completely empty extent IS droppable back to the OS.
            ext1 = pool._allocate_extent(2)
            assert ext1 is not None
            assert pool.os_reclaimable_bytes() == ext1.total_bytes
            assert pool.os_evictable_bytes() == ext1.total_bytes
            release_prompt_cache(live)
        finally:
            pool.close()

    def test_o1_decode_append_no_full_page_walk(self):
        """Regression: note_layer_appended touches only the page(s) covering
        [prev_offset, new_offset) rather than walking all pages of the lease."""
        pool = _make_pool(n_layers=1, page_size=128, context_length=8192, budget_pages=64)
        try:
            c = _wrap_stack(pool, 1)
            k0, v0 = _rand_kv(2048, seed=4701)  # 16 full pages
            c[0].update_and_fetch(k0, v0)
            mx.eval(*c[0].pool_eval_arrays())
            lease = c[0].lease
            # Spy on _ext_slot calls during a single-token append on page 16.
            calls = []
            orig_ext_slot = pool._ext_slot

            def _counting_ext_slot(pid):
                calls.append(pid)
                return orig_ext_slot(pid)

            pool._ext_slot = _counting_ext_slot  # type: ignore[method-assign]
            try:
                k1, v1 = _rand_kv(1, seed=4702)
                c[0].update_and_fetch(k1, v1)
            finally:
                pool._ext_slot = orig_ext_slot  # type: ignore[method-assign]
            # Must touch only page 16 (O(1)), not all 17 pages!
            assert len(calls) <= 2
            assert all(pid == lease.pages[16] for pid in calls)
            mx.eval(*c[0].pool_eval_arrays())
            release_prompt_cache(c)
        finally:
            pool.close()

    def test_failed_retire_unretires_committed_cow_and_ab_ba_lock_order(self):
        """Regression: failed retire=True store clears lease.retired; committed
        shared CoW does not increment pool_rollback_moves; concurrent
        admit/evict across pool._lock and apc_manager.lock does not deadlock;
        restore_disk_layers_to_paged cleans up on error."""
        pool = _make_pool(n_layers=1, page_size=128, budget_pages=16)
        mgr = GmlxAPCManager(num_blocks=16, block_size=128)
        mgr.kv_pool = pool
        try:
            # --- Case A: failed retire=True exact store restores lease.retired = False ---
            class _Uncloneable:
                pass

            c = _wrap_stack(pool, 1)
            k, v = _rand_kv(64, seed=4801)
            c[0].update_and_fetch(k, v)
            mx.eval(*c[0].pool_eval_arrays())
            assert not mgr._store_exact_paged(
                list(range(1, 65)), [c[0], _Uncloneable()], extra_hash=0, salt=0, retire=True
            )
            assert c[0].lease.retired is False
            release_prompt_cache(c)
            pool.drain()
            assert pool.live_page_count() == 0

            # --- Case B: committed trim + shared CoW does not bump pool_rollback_moves ---
            c2 = _wrap_stack(pool, 1)
            c2[0].update_and_fetch(k, v)
            mx.eval(*c2[0].pool_eval_arrays())
            sp = pool.capture_span(c2[0].lease, 64, retire=False)
            assert sp is not None
            c2[0].trim(32)
            commit_prompt_cache(c2)
            assert c2[0].lease.trimmed is False
            moves_before = pool.pool_moves
            rb_before = pool.pool_rollback_moves
            k2, v2 = _rand_kv(32, seed=4802)
            c2[0].update_and_fetch(k2, v2)
            mx.eval(*c2[0].pool_eval_arrays())
            assert pool.pool_moves == moves_before + 1
            assert pool.pool_rollback_moves == rb_before  # CoW, not missed-commit rollback!
            sp.release()
            release_prompt_cache(c2)
            pool.drain()

            # --- Case C: AB/BA lock-order stress (pool shortfall vs apc_manager.evict_bytes) ---
            bpp = pool.bytes_per_page
            pool_s = _make_pool(
                n_layers=1, page_size=128, budget_pages=4, headroom_fn=lambda: bpp
            )
            mgr_s = GmlxAPCManager(num_blocks=8, block_size=128)
            mgr_s.kv_pool = pool_s
            pool_s.register_evict_callback(lambda want: mgr_s.evict_bytes(want))
            stop = threading.Event()
            worker_errs: list[BaseException] = []

            def _evict_loop():
                try:
                    while not stop.is_set():
                        mgr_s.evict_bytes(bpp)
                        pool_s.evict_bytes(bpp)
                except BaseException as exc:  # pragma: no cover
                    worker_errs.append(exc)

            th = threading.Thread(target=_evict_loop)
            th.start()
            try:
                for step in range(20):
                    cs = _wrap_stack(pool_s, 1)
                    cs[0].set_admission_hint(128, 0)
                    ks, vs = _rand_kv(128, seed=4810 + step)
                    cs[0].update_and_fetch(ks, vs)
                    mx.eval(*cs[0].pool_eval_arrays())
                    mgr_s.store_exact_cache(list(range(step * 200, step * 200 + 128)), cs)
                    release_prompt_cache(cs)
            finally:
                stop.set()
                th.join()
                mgr_s.clear()
                pool_s.close()
            assert not worker_errs

            # --- Case D: restore_disk_layers_to_paged cleans up on mid-restore error ---
            pool_d = _make_pool(n_layers=2, page_size=128, budget_pages=8)
            try:
                # Force an explicit error mid-restore on layer 1.
                orig_uaf = PagedKVCache.update_and_fetch
                call_n = [0]

                def _fail_second(self, kk, vv):
                    call_n[0] += 1
                    if call_n[0] == 2:
                        raise RuntimeError("simulated disk restore error")
                    return orig_uaf(self, kk, vv)

                PagedKVCache.update_and_fetch = _fail_second  # type: ignore[method-assign]
                try:
                    with pytest.raises(RuntimeError, match="simulated disk restore error"):
                        restore_disk_layers_to_paged(pool_d, [k, k], [v, v], 64)
                finally:
                    PagedKVCache.update_and_fetch = orig_uaf  # type: ignore[method-assign]
                pool_d.drain()
                assert pool_d.live_page_count() == 0
            finally:
                pool_d.close()
        finally:
            mgr.clear()
            pool.close()

    def test_paged_cache_not_batch_shaped_exact_and_coordinator_zero_copy(self):
        """Regression: PagedKVCache must NOT be classified as batch-shaped by
        _prompt_cache_is_batch_shaped or snapshot.extracts_rows, so exact/disk
        warm hits stay PagedKVCache in _kq_lone_warm_cache and APCCoordinator
        stores zero-copy LayerPageSpans instead of dense KVCache copies."""
        from gmlx._vendor.mlx_vlm.generate.ar import BatchGenerator
        from gmlx.cache.page_pool import LayerPageSpan
        from gmlx.cache.snapshot import extracts_rows

        pool = _make_pool(n_layers=2, page_size=128, budget_pages=16, heads=2, dim=16)
        mgr = GmlxAPCManager(num_blocks=16, block_size=128)
        mgr.kv_pool = pool
        try:
            c = _wrap_stack(pool, 2)
            k, v = _rand_kv(128, seed=4901)
            for li in range(2):
                c[li].update_and_fetch(k, v)
            mx.eval(*(a for x in c for a in x.pool_eval_arrays()))

            assert _apc._prompt_cache_is_batch_shaped(c) is False
            assert extracts_rows(c[0]) is False

            # APCCoordinator.store_checkpoint must store LayerPageSpans (zero copy)
            # on a hybrid checkpoint-mode model (PagedKVCache + ArraysCache).
            arr = ArraysCache(size=1)
            arr.cache[0] = mx.full((1, 4), 1.5, dtype=mx.float16)
            mx.eval(arr.cache[0])
            hybrid_stack = [c[0], arr, c[1]]
            model = types.SimpleNamespace(
                make_cache=lambda: [KVCache(), ArraysCache(size=1), KVCache()],
                language_model=None,
            )
            coord = _apc.APCCoordinator(mgr, model)
            assert coord.is_checkpoint is True
            toks = list(range(1, 129))
            assert coord.store_checkpoint(toks, hybrid_stack, batch_idx=0) is True
            assert len(mgr._exact_cache) == 1
            entry = next(iter(mgr._exact_cache.values()))
            assert isinstance(entry.prompt_cache[0], LayerPageSpan)
            assert isinstance(entry.prompt_cache[2], LayerPageSpan)

            # _kq_lone_warm_cache must accept BOTH exact-tier and disk-tier paged hits!
            sc = types.SimpleNamespace(
                add_eos_token_ids=lambda s: None,
                stop_id_sequences=[],
                eos_token_ids={999},
            )
            proc = types.SimpleNamespace(
                tokenizer=types.SimpleNamespace(eos_token_ids={999}, stopping_criteria=sc)
            )
            gen = BatchGenerator(model, proc, stop_tokens={999}, apc_manager=mgr, kv_pool=pool)
            try:
                warm_exact, mlen = mgr.lookup_exact_cache(toks + [999])
                assert warm_exact is not None and mlen == 128
                lone_exact = gen._kq_lone_warm_cache([{"warm_cache": warm_exact, "prefix_len": mlen}])
                assert lone_exact is not None
                assert isinstance(lone_exact[0], PagedKVCache)
                assert isinstance(lone_exact[1], ArraysCache)
                assert isinstance(lone_exact[2], PagedKVCache)
                release_prompt_cache(lone_exact)

                warm_disk = _apc.make_warm_kv_cache_from_layers([k, k], [v, v], 128, kv_pool=pool)
                lone_disk = gen._kq_lone_warm_cache([{"warm_cache": warm_disk, "prefix_len": 128}])
                assert lone_disk is not None
                assert all(isinstance(x, PagedKVCache) for x in lone_disk)
                release_prompt_cache(lone_disk)
            finally:
                gen.close()
            release_prompt_cache(c)
        finally:
            mgr.clear()
            pool.close()

    def test_reclaimable_bytes_and_cover_shortfall_exclude_paged_in_live_extent(
        self, monkeypatch
    ):
        """Regression: GmlxAPCManager.reclaimable_bytes() excludes paged handles
        and spans when kv_pool is attached, so cover_admission_shortfall does
        not evict idle paged entries trapped inside a live extent for 0 OS bytes."""
        from gmlx.memory import policy as _pol

        pool = _make_pool(n_layers=1, page_size=128, budget_pages=16)
        mgr = GmlxAPCManager(num_blocks=16, block_size=128)
        mgr.kv_pool = pool
        pool.register_evict_callback(lambda want: mgr.evict_bytes(want))
        try:
            ext0 = pool._allocate_extent(8)
            assert ext0 is not None and ext0.num_pages >= 8

            # Live row in extent 0 + idle paged APC exact entry in SAME extent 0.
            live = _wrap_stack(pool, 1)
            live[0].set_admission_hint(128, 0)
            k0, v0 = _rand_kv(128, seed=4910)
            live[0].update_and_fetch(k0, v0)
            mx.eval(*live[0].pool_eval_arrays())

            idle = _wrap_stack(pool, 1)
            idle[0].set_admission_hint(128, 0)
            k1, v1 = _rand_kv(128, seed=4911)
            idle[0].update_and_fetch(k1, v1)
            mx.eval(*idle[0].pool_eval_arrays())
            assert mgr.store_exact_cache(list(range(1, 129)), idle)
            release_prompt_cache(idle)
            pool.drain()

            # Both live row and idle exact entry live in extent 0 -> 0 OS bytes reclaimable!
            assert mgr.reclaimable_bytes() == 0
            assert pool.os_reclaimable_bytes() == 0
            assert pool.os_evictable_bytes() == 0

            gen = types.SimpleNamespace(kv_pool=pool, apc_manager=mgr, model=None)
            monkeypatch.setattr(_pol._ceiling, "cap_applies", lambda: False)
            monkeypatch.setattr(_pol._reclaim, "peer_pending_bytes", lambda: 0)
            monkeypatch.setattr(_pol._reclaim, "peer_reclaimable_bytes", lambda: 0)
            monkeypatch.setattr(_pol._reclaim, "snapshot_store", lambda: None)
            monkeypatch.setattr(_pol._reclaim, "spec_prefix_of", lambda g: None)
            monkeypatch.setattr(_pol._reclaim, "reclaimables", lambda kind=None: [])
            monkeypatch.setattr(mx, "get_cache_memory", lambda: 0)

            progressed, waiting = _pol.cover_admission_shortfall(gen, pool.bytes_per_page)
            assert progressed is False
            assert waiting is False
            # Cached exact entry was NOT pointlessly evicted!
            assert len(mgr._exact_cache) == 1
            release_prompt_cache(live)
        finally:
            mgr.clear()
            pool.close()

    def test_failed_retire_ckpt_store_unretires_and_replay_stands_in_layer_indices(
        self, tmp_path: Path
    ):
        """Regression: failed ckpt_store(..., kind='retire') restores
        lease.retired = False; ckpt_replay_stands_in pins kv_span under
        manager.lock and respects non-contiguous layer_indices."""
        from gmlx.cache.snapshot import ckpt_replay_stands_in

        pool = _make_pool(n_layers=4, page_size=128, budget_pages=16)
        disk = _apc.DiskBlockStore(tmp_path / "standin_disk", namespace="s1", num_workers=1)
        mgr = GmlxAPCManager(num_blocks=16, block_size=128, disk=disk)
        mgr.kv_pool = pool
        try:
            # 1. Failed retire ckpt_store restores lease.retired = False.
            c = _wrap_stack(pool, 1)
            k, v = _rand_kv(16, seed=4920)
            c[0].update_and_fetch(k, v)
            mx.eval(*c[0].pool_eval_arrays())
            bad_rot = RotatingKVCache(max_size=128, keep=0)
            bad_rot.offset = 16  # keys=None triggers decline after capture_span
            assert (
                ckpt_store(
                    mgr,
                    list(range(1, 17)),
                    [c[0], bad_rot],
                    kind="retire",
                    skeleton_disk=False,
                )
                == 0
            )
            assert c[0].lease.retired is False
            release_prompt_cache(c)

            # 2. ckpt_replay_stands_in with paged kv_span & non-zero layer_indices (1, 3).
            lease = pool.create_lease()
            pc1 = PagedKVCache.create(pool, lease, 1)
            pc3 = PagedKVCache.create(pool, lease, 3)
            arr = ArraysCache(size=1)
            arr.cache[0] = mx.full((1, 4), 2.0, dtype=mx.float16)
            mx.eval(arr.cache[0])
            k140, v140 = _rand_kv(140, seed=4921)
            pc1.update_and_fetch(k140, v140)
            pc3.update_and_fetch(k140 * mx.array(2.0, dtype=mx.float16), v140)
            mx.eval(*(a for x in (pc1, pc3) for a in x.pool_eval_arrays()))
            stack = [arr, pc1, pc3]
            toks = list(range(1, 141))
            assert ckpt_store(mgr, toks, stack, kind="replay", skeleton_disk=False) == 140
            # Verify stored kv_span recorded layer_indices == (1, 3).
            rec = next(iter(mgr._kq_ckpt_records.values()))
            assert rec.kv_span is not None
            assert rec.kv_span.layer_indices == (1, 3)
            # Promote replay (at p=140 = len(prompt)-1) to boundary and write
            # disk skeleton with tail (140 - 128 = 12).
            assert ckpt_replay_stands_in(mgr, toks + [999], prompt_cache=stack) is True
            assert rec.kind in ("boundary", "anchor")
            release_prompt_cache(stack)
        finally:
            disk.close()
            mgr.clear()
            pool.close()

    def test_idle_engine_cross_thread_run_step_d_pending_and_flush(self):
        """Regression: run_step_d from another thread (busy model B) against an
        idle model A's PagePool reports pending bytes > 0, and model A's idle
        engine thread flushes and drops the emptied extents back to the OS."""
        from gmlx.memory import reclaim as _reclaim

        pool = _make_pool(n_layers=1, page_size=128, budget_pages=16)
        mgr = GmlxAPCManager(num_blocks=16, block_size=128)
        mgr.kv_pool = pool
        pool.register_evict_callback(lambda want: mgr.evict_bytes(want))
        pool.register_governor()
        apc_reg = f"apc:{id(mgr)}"
        _reclaim._register_weak(_reclaim._APC_REFS, apc_reg, mgr)

        ready = threading.Event()
        evicted_event = threading.Event()
        flushed_event = threading.Event()
        stop_engine = threading.Event()
        engine_errs: list[BaseException] = []
        before_slabs_box = [0]

        def _idle_engine_thread():
            """Simulates model A's engine thread: stores two separate extents
            across two APC tiers (block in ext0, ckpt in ext1), then sits in
            its idle wakeup loop flushing pending evicts."""
            try:
                ext0 = pool._allocate_extent(2)
                ext1 = pool._allocate_extent(3)
                assert ext0 is not None and ext1 is not None
                c_blk = _wrap_stack(pool, 1)
                bp = pool._claim_run(ext0.extent_id, 0, 1)
                pool._bind_lease_pages(c_blk[0].lease, bp, True, offset=0, committed=0)
                k0, v0 = _rand_kv(128, seed=4950)
                c_blk[0].update_and_fetch(k0, v0)
                mx.eval(*c_blk[0].pool_eval_arrays())
                blks = mgr.store_paged_kv_blocks(list(range(1, 129)), c_blk)
                assert len(blks) == 1
                mgr.release(blks)
                release_prompt_cache(c_blk)

                c_ck = _wrap_stack(pool, 1)
                cp = pool._claim_run(ext1.extent_id, 0, 1)
                pool._bind_lease_pages(c_ck[0].lease, cp, True, offset=0, committed=0)
                k1, v1 = _rand_kv(128, seed=4951)
                c_ck[0].update_and_fetch(k1, v1)
                mx.eval(*c_ck[0].pool_eval_arrays())
                arr = ArraysCache(size=1)
                arr.cache[0] = mx.zeros((1, 4), dtype=mx.float16)
                mx.eval(arr.cache[0])
                assert ckpt_store(mgr, list(range(500, 628)), [c_ck[0], arr], skeleton_disk=False) == 128
                release_prompt_cache(c_ck)

                pool.drain()
                before_slabs_box[0] = pool.slab_bytes()
                ready.set()
                # Idle wakeup loop mirroring ResponseGenerator._run_engine.
                while not stop_engine.is_set():
                    evicted_event.wait(timeout=0.05)
                    if pool.has_pending_evict():
                        pool.flush_pending_evict()
                        flushed_event.set()
                        break
            except BaseException as exc:  # pragma: no cover
                engine_errs.append(exc)
                ready.set()

        t = threading.Thread(target=_idle_engine_thread)
        t.start()
        try:
            assert ready.wait(timeout=5.0)
            assert not engine_errs
            before_slabs = before_slabs_box[0]
            assert before_slabs == 5 * pool.bytes_per_page

            # Model B's thread runs run_step_d(ext0 + ext1): must NOT double-count
            # ext0 across inter-tier flushes, must reach ckpt tier to unpin ext1 too,
            # and must report pending == before_slabs (exact sum of both extents)!
            freed, pending = _reclaim.run_step_d(before_slabs)
            assert freed == 8  # arr.cache[0] non-paged bytes (4 * float16)
            assert pending == before_slabs
            assert len(mgr._kq_ckpt_records) == 0
            assert pool.has_pending_evict() is True

            # Signal idle engine wakeup and verify slabs drop all the way to 0!
            evicted_event.set()
            assert flushed_event.wait(timeout=5.0)
            assert pool.slab_bytes() == 0
            assert pool.has_pending_evict() is False
        finally:
            stop_engine.set()
            evicted_event.set()
            t.join(timeout=5.0)
            _reclaim.unregister_cache(apc_reg)
            _reclaim._APC_REFS.pop(apc_reg, None)
            mgr.clear()
            pool.close()
        assert not engine_errs

    def test_apc_evict_excludes_paged_bytes_so_step_d_reaches_droppable_extent(self):
        """Regression: GmlxAPCManager.evict_* returns only non-paged OS bytes
        when kv_pool is attached, so run_step_d and PagePool.evict_bytes do not
        stop early on trapped paged entries in a live extent and actually drop
        idle extents."""
        from gmlx.memory import reclaim as _reclaim

        bpp = 1 * 2 * 2 * 128 * 16 * 2
        pool = _make_pool(
            n_layers=1, page_size=128, budget_pages=16, headroom_fn=lambda: 4 * bpp
        )
        mgr = GmlxAPCManager(num_blocks=16, block_size=128)
        mgr.kv_pool = pool
        pool.register_evict_callback(lambda want: mgr.evict_bytes(want))
        pool.register_governor()
        apc_reg = f"apc:{id(mgr)}"
        _reclaim._register_weak(_reclaim._APC_REFS, apc_reg, mgr)
        try:
            # Extent 0 (4 pages): 1 live row + 1 idle paged exact entry (trapped!).
            ext0 = pool._allocate_extent(4)
            assert ext0 is not None
            live = _wrap_stack(pool, 1)
            live[0].set_admission_hint(128, 0)
            k0, v0 = _rand_kv(128, seed=4960)
            live[0].update_and_fetch(k0, v0)
            mx.eval(*live[0].pool_eval_arrays())

            trapped = _wrap_stack(pool, 1)
            trapped[0].set_admission_hint(128, 0)
            # Pin trapped in extent 0 slot 3 (same live extent as live row).
            tpids = pool._claim_run(ext0.extent_id, 3, 1)
            pool._bind_lease_pages(trapped[0].lease, tpids, True, offset=0, committed=0)
            k1, v1 = _rand_kv(128, seed=4961)
            trapped[0].update_and_fetch(k1, v1)
            mx.eval(*trapped[0].pool_eval_arrays())
            assert mgr.store_exact_cache(list(range(1, 129)), trapped)
            release_prompt_cache(trapped)

            # Extent 1 (2 pages): idle paged exact entry (no live rows -> droppable!).
            ext1 = pool._allocate_extent(2)
            assert ext1 is not None and ext1.extent_id != ext0.extent_id
            idle2 = _wrap_stack(pool, 1)
            ipids = pool._claim_run(ext1.extent_id, 0, 1)
            pool._bind_lease_pages(idle2[0].lease, ipids, True, offset=0, committed=0)
            k2, v2 = _rand_kv(128, seed=4962)
            idle2[0].update_and_fetch(k2, v2)
            mx.eval(*idle2[0].pool_eval_arrays())
            assert mgr.store_exact_cache(list(range(500, 628)), idle2)
            release_prompt_cache(idle2)
            pool.drain()

            # Evicting trapped exact entry returns 0 non-paged OS bytes, so
            # run_step_d does NOT stop early and reaches kvpool to drop ext1!
            ext1_bytes = ext1.total_bytes
            freed, pending = _reclaim.run_step_d(ext1_bytes)
            assert freed == ext1_bytes
            assert pending == 0
            assert pool._extents[ext1.extent_id] is None
            assert pool._extents[ext0.extent_id] is not None

            # Verify coldest-first order: evicting idle paged blocks in ext2
            # flushes & drops ext2 WITHOUT evicting a warmer exact entry in ext0!
            assert mgr.store_exact_cache(list(range(700, 828)), live)
            ext2 = pool._allocate_extent(2)
            assert ext2 is not None
            blk_src = _wrap_stack(pool, 1)
            bpids = pool._claim_run(ext2.extent_id, 0, 1)
            pool._bind_lease_pages(blk_src[0].lease, bpids, True, offset=0, committed=0)
            k3, v3 = _rand_kv(128, seed=4963)
            blk_src[0].update_and_fetch(k3, v3)
            mx.eval(*blk_src[0].pool_eval_arrays())
            stored_blks = mgr.store_paged_kv_blocks(list(range(900, 1028)), blk_src)
            assert len(stored_blks) == 1
            mgr.release(stored_blks)
            release_prompt_cache(blk_src)
            pool.drain()

            freed2, _ = _reclaim.run_step_d(ext2.total_bytes)
            assert freed2 == ext2.total_bytes
            assert pool._extents[ext2.extent_id] is None
            # Warmer exact entry was SPARED because flushing after block tier met want!
            assert len(mgr._exact_cache) == 1

            # Verify SpecPrefixCache.evict_bytes returns ONLY non-paged hidden bytes
            # (excluding paged LayerPageSpan bytes).
            spec_c = SpecPrefixCache(max_entries=4)
            hid = mx.zeros((1, 4), dtype=mx.float16)
            mx.eval(hid)
            spec_c.store(mx.array(list(range(1, 129)), dtype=mx.int32), [live[0]], hid)
            assert spec_c.evict_bytes(bpp) == hid.nbytes

            # Verify _estimate_pending_drop_bytes_locked is strictly downward-only:
            # non-live ext0 (1 live idle page) + higher live ext1 (free slots) -> 0!
            pool_dn = _make_pool(n_layers=1, page_size=128, budget_pages=16, headroom_fn=lambda: 4 * bpp)
            try:
                e_low = pool_dn._allocate_extent(2)
                e_hi = pool_dn._allocate_extent(4)
                assert e_low is not None and e_hi is not None
                c_low = _wrap_stack(pool_dn, 1)
                lp = pool_dn._claim_run(e_low.extent_id, 0, 1)
                pool_dn._bind_lease_pages(c_low[0].lease, lp, True, offset=0, committed=0)
                c_low[0].update_and_fetch(k0, v0)
                mx.eval(*c_low[0].pool_eval_arrays())
                sp_low = pool_dn.capture_span(c_low[0].lease, 128, retire=False)
                assert sp_low is not None
                release_prompt_cache(c_low)
                c_hi = _wrap_stack(pool_dn, 1)
                hp = pool_dn._claim_run(e_hi.extent_id, 0, 1)
                pool_dn._bind_lease_pages(c_hi[0].lease, hp, True, offset=0, committed=0)
                c_hi[0].update_and_fetch(k0, v0)
                mx.eval(*c_hi[0].pool_eval_arrays())
                pool_dn.drain()
                # e_low has 1 live idle page and no lower extent -> cannot move UP to e_hi!
                with pool_dn._lock:
                    assert pool_dn._estimate_pending_drop_bytes_locked() == 0
                sp_low.release()
                release_prompt_cache(c_hi)
                pool_dn.drain()
                pool_dn.drop_empty_extents()

                # Larger empty lower extent (4 pages) + smaller higher non-live extent
                # (2 pages, 1 live idle): compact_idle moves higher page DOWN into
                # lower 4-page extent and drops the 2-page upper extent (NOT 4 pages!).
                e_big_low = pool_dn._allocate_extent(4)
                e_small_hi = pool_dn._allocate_extent(2)
                assert e_big_low is not None and e_small_hi is not None
                c_sm = _wrap_stack(pool_dn, 1)
                smp = pool_dn._claim_run(e_small_hi.extent_id, 0, 1)
                pool_dn._bind_lease_pages(c_sm[0].lease, smp, True, offset=0, committed=0)
                c_sm[0].update_and_fetch(k0, v0)
                mx.eval(*c_sm[0].pool_eval_arrays())
                sp_sm = pool_dn.capture_span(c_sm[0].lease, 128, retire=False)
                assert sp_sm is not None
                release_prompt_cache(c_sm)
                pool_dn.drain()
                with pool_dn._lock:
                    assert pool_dn._estimate_pending_drop_bytes_locked() == e_small_hi.total_bytes
                sp_sm.release()
            finally:
                pool_dn.close()
            release_prompt_cache(live)
        finally:
            _reclaim.unregister_cache(apc_reg)
            _reclaim._APC_REFS.pop(apc_reg, None)
            mgr.clear()
            pool.close()

    def test_live_extent_trapped_cache_untouched_by_evict_bytes_and_step_d(self):
        """Regression: when one live row and several cached chats share the same
        extent (os_evictable_bytes == 0), a 1-page evict_bytes or run_step_d
        request leaves every cached block untouched and frees 0 bytes; and
        compact_idle never moves cached pages out of a live extent into an
        empty lower extent about to be dropped."""
        from gmlx.memory import reclaim as _reclaim

        bpp = 1 * 2 * 2 * 128 * 16 * 2
        pool = _make_pool(
            n_layers=1, page_size=128, budget_pages=32, headroom_fn=lambda: 16 * bpp
        )
        mgr = GmlxAPCManager(num_blocks=32, block_size=128)
        mgr.kv_pool = pool
        pool.register_evict_callback(lambda want: mgr.evict_bytes(want))
        pool.register_governor()
        apc_reg = f"apc:{id(mgr)}"
        _reclaim._register_weak(_reclaim._APC_REFS, apc_reg, mgr)
        try:
            ext0 = pool._allocate_extent(12)
            assert ext0 is not None
            # Slot 0: one live chat still generating.
            live = _wrap_stack(pool, 1)
            lpids = pool._claim_run(ext0.extent_id, 0, 1)
            pool._bind_lease_pages(live[0].lease, lpids, True, offset=0, committed=0)
            kl, vl = _rand_kv(128, seed=4970)
            live[0].update_and_fetch(kl, vl)
            mx.eval(*live[0].pool_eval_arrays())

            # Slots 1..10: 10 cached chats stored as paged blocks in SAME live extent.
            for idx in range(1, 11):
                ci = _wrap_stack(pool, 1)
                cpids = pool._claim_run(ext0.extent_id, idx, 1)
                pool._bind_lease_pages(ci[0].lease, cpids, True, offset=0, committed=0)
                ki, vi = _rand_kv(128, seed=4970 + idx)
                ci[0].update_and_fetch(ki, vi)
                mx.eval(*ci[0].pool_eval_arrays())
                blks = mgr.store_paged_kv_blocks(
                    list(range(idx * 200, idx * 200 + 128)), ci
                )
                assert len(blks) == 1
                mgr.release(blks)
                release_prompt_cache(ci)
            pool.drain()
            assert len(mgr.hash_table) == 10
            assert pool.os_evictable_bytes() == 0

            # 1-page request via evict_bytes and run_step_d (both on-thread and
            # off-thread) MUST leave all 10 cached blocks untouched!
            assert pool.evict_bytes(bpp) == 0
            assert len(mgr.hash_table) == 10
            freed, pending = _reclaim.run_step_d(bpp)
            assert freed == 0 and pending == 0
            assert len(mgr.hash_table) == 10

            off_res: list[tuple[int, int]] = []

            def _off_worker():
                off_res.append(pool.evict_bytes_result(bpp))
                off_res.append(_reclaim.run_step_d(bpp))

            t = threading.Thread(target=_off_worker)
            t.start()
            t.join()
            assert off_res == [(0, 0), (0, 0)]
            assert len(mgr.hash_table) == 10

            # compact_idle must NOT move cached pages out of a live upper extent
            # into an empty lower extent about to be dropped!
            pool2 = _make_pool(
                n_layers=1, page_size=128, budget_pages=16, headroom_fn=lambda: 8 * bpp
            )
            try:
                e_empty = pool2._allocate_extent(2)
                e_live = pool2._allocate_extent(4)
                assert e_empty is not None and e_live is not None
                c_l = _wrap_stack(pool2, 1)
                lp2 = pool2._claim_run(e_live.extent_id, 0, 1)
                pool2._bind_lease_pages(c_l[0].lease, lp2, True, offset=0, committed=0)
                c_l[0].update_and_fetch(kl, vl)
                mx.eval(*c_l[0].pool_eval_arrays())
                c_idle = _wrap_stack(pool2, 1)
                ip2 = pool2._claim_run(e_live.extent_id, 1, 1)
                pool2._bind_lease_pages(c_idle[0].lease, ip2, True, offset=0, committed=0)
                c_idle[0].update_and_fetch(kl, vl)
                mx.eval(*c_idle[0].pool_eval_arrays())
                sp_trapped = pool2.capture_span(c_idle[0].lease, 128, retire=False)
                assert sp_trapped is not None
                release_prompt_cache(c_idle)
                pool2.drain()

                with pool2._lock:
                    est = pool2._estimate_pending_drop_bytes_locked()
                assert est == e_empty.total_bytes
                assert pool2.compact_idle() == 0
                assert pool2.drop_empty_extents() == e_empty.total_bytes
                assert pool2._extents[e_empty.extent_id] is None
                sp_trapped.release()
                release_prompt_cache(c_l)
            finally:
                pool2.close()
            release_prompt_cache(live)
        finally:
            _reclaim.unregister_cache(apc_reg)
            _reclaim._APC_REFS.pop(apc_reg, None)
            mgr.clear()
            pool.close()


@_NEEDS_KQ_POOL
def test_extent_size_restarts_when_the_pool_empties():
    """A pool that emptied sizes its next extent like a new pool, and a pool
    that still holds extents keeps growing along the schedule."""
    pool = _make_pool(n_layers=1, page_size=128, budget_pages=1024)
    try:
        sched = pool.extent_schedule()
        assert sched[0] < sched[4]
        for _ in range(6):
            ext = pool._allocate_extent(1)
            assert ext is not None
            assert ext.num_pages == sched[0]
            assert pool.drop_empty_extents() > 0
        sizes = [pool._allocate_extent(1).num_pages for _ in range(5)]  # type: ignore[union-attr]
        assert sizes == sched[:5]
    finally:
        pool.close()
