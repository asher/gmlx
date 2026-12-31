"""Paged sliding-window KV pool tests: PagedWindowKVCache and
PagedBatchWindowKVCache, unified 0.65 free-RAM budget peer group, commit-gated
front-page eviction, O(1) speculative trim/trim_rows, pool SDPA window routing
(with and without sinks), window_sdpa prefill parity, multi-pool prompt-cache
tiers (exact, ckpt, decode_ckpt_tick, L0, disk), and tiny_families parity.
"""

from __future__ import annotations

import logging
import types
from pathlib import Path

import mlx.core as mx
import mlx_kquant as kq
import pytest

from gmlx.cache.kv_cache import (
    ArraysCache,
    BatchRotatingKVCache,
    BufferedRotatingKVCache,
    KVCache,
    RotatingKVCache,
    make_prompt_cache,
    release_prompt_cache,
)
from gmlx.cache.page_pool import (
    PagePool,
    PagePoolOutOfMemoryError,
    iter_pools,
    paged_any_enabled,
    paged_dense_enabled,
    paged_kv_modes,
    paged_window_enabled,
)
from gmlx.cache.paged_kv import (
    PagedBatchKVCache,
    PagedBatchWindowKVCache,
    PagedKVCache,
    PagedWindowKVCache,
    build_page_pool_for_model,
    commit_prompt_cache,
    ingest_dense_stack_for_paged_batch,
    kq_has_paged_batch_ops,
    kq_has_paged_pool_ops,
    mark_explicit_commit,
    paged_no_grow,
)
from gmlx.cache.paged_sdpa import (
    PagedKVView,
    is_registered_paged_mask,
    paged_attention,
)

pytestmark = pytest.mark.skipif(
    not kq_has_paged_pool_ops(),
    reason="requires mlx-kquant with paged KV pool ops",
)


def _need_batch_ops():
    if not kq_has_paged_batch_ops():
        pytest.skip("requires mlx-kquant with batched pool SDPA ops")


def _make_dense_pool(
    num_layers: int = 1,
    page_size: int = 128,
    context_length: int = 2048,
    budget_bytes: int = 16 * 1024 * 1024,
    supports_paged_view: bool = True,
) -> PagePool:
    return PagePool(
        num_layers=num_layers,
        page_size=page_size,
        context_length=context_length,
        budget_bytes=budget_bytes,
        pool_kind="dense",
        supports_paged_view=supports_paged_view,
    )


def _make_win_pool(
    num_layers: int = 1,
    page_size: int = 128,
    context_length: int = 2048,
    budget_bytes: int = 16 * 1024 * 1024,
    supports_paged_view: bool = True,
) -> PagePool:
    return PagePool(
        num_layers=num_layers,
        page_size=page_size,
        context_length=context_length,
        budget_bytes=budget_bytes,
        pool_kind="window",
        supports_paged_view=supports_paged_view,
    )


def _rand_kv(b: int, h: int, t: int, d: int, seed: int, dtype=mx.float16):
    mx.random.seed(seed)
    k = mx.random.normal((b, h, t, d)).astype(dtype)
    v = mx.random.normal((b, h, t, d)).astype(dtype)
    mx.eval(k, v)
    return k, v


def _max_abs_diff(a: mx.array, b: mx.array) -> float:
    mx.eval(a, b)
    return float(mx.max(mx.abs(a.astype(mx.float32) - b.astype(mx.float32))).item())


class TestPagedWindowModesAndBudget:
    def test_paged_kv_modes_window_and_all(self):
        assert paged_kv_modes({"GMLX_KV_PAGED": ""}) == frozenset()
        assert paged_kv_modes({"GMLX_KV_PAGED": "off"}) == frozenset()
        assert paged_kv_modes({"GMLX_KV_PAGED": "1"}) == frozenset(("dense",))
        assert paged_dense_enabled({"GMLX_KV_PAGED": "dense"}) is True
        assert paged_window_enabled({"GMLX_KV_PAGED": "dense"}) is False
        assert paged_dense_enabled({"GMLX_KV_PAGED": "window"}) is False
        assert paged_window_enabled({"GMLX_KV_PAGED": "window"}) is True
        assert paged_kv_modes({"GMLX_KV_PAGED": "all"}) == frozenset(
            ("dense", "window", "kv8", "kvarn", "latent", "qsa")
        )
        assert paged_dense_enabled({"GMLX_KV_PAGED": "all"}) is True
        assert paged_window_enabled({"GMLX_KV_PAGED": "all"}) is True
        assert paged_any_enabled({"GMLX_KV_PAGED": "window"}) is True
        assert paged_any_enabled({"GMLX_KV_PAGED": "off"}) is False

    def test_build_page_pool_modes_and_guards(self, caplog):
        from tests.cluster import tiny_families as tf

        g4 = tf.build("gemma4_text")
        try:
            # dense only: window_pool is None, rotating layers stay dense.
            p_dense = build_page_pool_for_model(
                g4, env={"GMLX_KV_PAGED": "dense"}, context_length=1024
            )
            assert p_dense is not None
            try:
                assert p_dense.pool_kind == "dense"
                assert p_dense.window_pool is None
                assert iter_pools(p_dense) == (p_dense,)
                c_dense = make_prompt_cache(g4, kv_pool=p_dense)
                assert any(isinstance(c, PagedKVCache) for c in c_dense)
                assert not any(isinstance(c, PagedWindowKVCache) for c in c_dense)
                assert any(type(c) is RotatingKVCache for c in c_dense)
                release_prompt_cache(c_dense)
            finally:
                p_dense.close()

            # window only: returns window pool directly, full-attn stays dense.
            p_win = build_page_pool_for_model(
                g4, env={"GMLX_KV_PAGED": "window"}, context_length=1024
            )
            assert p_win is not None
            try:
                assert p_win.pool_kind == "window"
                assert p_win.page_size == 128
                assert p_win.window_pool is None
                assert iter_pools(p_win) == (p_win,)
                c_win = make_prompt_cache(g4, kv_pool=p_win)
                assert any(type(c) is KVCache for c in c_win)
                assert any(isinstance(c, PagedWindowKVCache) for c in c_win)
                release_prompt_cache(c_win)
            finally:
                p_win.close()

            # all: dense + attached window_pool sharing one budget peer group.
            p_all = build_page_pool_for_model(
                g4, env={"GMLX_KV_PAGED": "all"}, context_length=1024
            )
            assert p_all is not None
            try:
                assert p_all.pool_kind == "dense"
                assert p_all.window_pool is not None
                assert p_all.window_pool.pool_kind == "window"
                assert p_all.window_pool.page_size == 128
                assert p_all.budget_peers() == (p_all, p_all.window_pool)
                assert p_all.window_pool.budget_peers() == (p_all, p_all.window_pool)
                assert iter_pools(p_all) == (p_all, p_all.window_pool)
                c_all = make_prompt_cache(g4, kv_pool=p_all)
                assert any(isinstance(c, PagedKVCache) for c in c_all)
                assert any(isinstance(c, PagedWindowKVCache) for c in c_all)
                release_prompt_cache(c_all)
            finally:
                p_all.close()

            # kv_quant_active disables all pools.
            assert (
                build_page_pool_for_model(
                    g4,
                    env={"GMLX_KV_PAGED": "all"},
                    context_length=1024,
                    kv_quant_active=True,
                )
                is None
            )
        finally:
            del g4

        # keep > 0 RotatingKVCache stays dense with INFO log.
        class _KeepModel:
            def make_cache(self):
                return [RotatingKVCache(max_size=256, keep=4)]

        with caplog.at_level(logging.INFO, logger="gmlx.cache.paged_kv"):
            p_keep = build_page_pool_for_model(
                _KeepModel(), env={"GMLX_KV_PAGED": "window"}, context_length=1024
            )
        assert p_keep is None
        assert any("keep > 0" in r.message for r in caplog.records)

        # reads_paged_kv=False (inkling2) skips window pool with INFO log.
        class _NoPagedAttn:
            reads_paged_kv = False

        class _InklingStub:
            def __init__(self):
                self.layers = [types.SimpleNamespace(self_attn=_NoPagedAttn())]

            def make_cache(self):
                return [RotatingKVCache(max_size=256, keep=0)]

        caplog.clear()
        with caplog.at_level(logging.INFO, logger="gmlx.cache.paged_kv"):
            p_ink = build_page_pool_for_model(
                _InklingStub(), env={"GMLX_KV_PAGED": "window"}, context_length=1024
            )
        assert p_ink is None
        assert any("reads_paged_kv=False" in r.message for r in caplog.records)

        # MLA model skips dense/window pools when latent mode is not enabled.
        mla = tf.build("deepseek_v3")
        assert (
            build_page_pool_for_model(
                mla, env={"GMLX_KV_PAGED": "dense,window"}, context_length=1024
            )
            is None
        )

    def test_unified_budget_peer_group_and_multi_pool_hooks(self):
        """Combined idle bytes across dense + window peer pools enforce one
        unified budget and trigger eviction when their sum exceeds it."""
        streams = [[kq.KVStream(2, 64, 1, mx.float16), kq.KVStream(2, 64, 1, mx.float16)]]
        bpp = 2 * 2 * 128 * 64 * 2  # 65536 bytes per 128-token page
        # Start with generous budget so both pools allocate 2 idle pages each,
        # then tighten the shared budget to 3*bpp (modeling RAM pressure) so
        # each pool individually fits (2*bpp <= 3*bpp) while combined (4*bpp)
        # exceeds the unified budget.
        alloc_budget = 16 * bpp
        budget = 3 * bpp
        p_dense = PagePool(
            num_layers=1,
            page_size=128,
            context_length=1024,
            budget_bytes=alloc_budget,
            layer_streams=streams,
            pool_kind="dense",
        )
        p_win = PagePool(
            num_layers=1,
            page_size=128,
            context_length=1024,
            budget_bytes=alloc_budget,
            layer_streams=streams,
            pool_kind="window",
        )
        p_dense.window_pool = p_win
        p_dense.attach_budget_peer(p_win)

        spans_dense = []
        spans_win = []
        p_dense.register_evict_callback(
            lambda want: (spans_dense.pop(0).release() or 0) if spans_dense else 0
        )
        p_win.register_evict_callback(
            lambda want: (spans_win.pop(0).release() or 0) if spans_win else 0
        )

        try:
            for i in range(2):
                ld = p_dense.create_lease()
                cd = PagedKVCache.create(p_dense, ld, 0)
                k, v = _rand_kv(1, 2, 128, 64, seed=10 + i)
                cd.update_and_fetch(k, v)
                mx.eval(*cd.pool_eval_arrays())
                sp = p_dense.capture_span(ld, 128, retire=True)
                assert sp is not None
                spans_dense.append(sp)
                cd.release()

                lw = p_win.create_lease(window_size=256)
                cw = PagedWindowKVCache.create(p_win, lw, 0, max_size=256)
                k2, v2 = _rand_kv(1, 2, 128, 64, seed=20 + i)
                cw.update_and_fetch(k2, v2)
                mx.eval(*cw.pool_eval_arrays())
                spw = p_win.capture_span(lw, 128, retire=True)
                assert spw is not None
                spans_win.append(spw)
                cw.release()

            p_dense.reclaim_retired_soft_tails()
            p_win.reclaim_retired_soft_tails()
            p_dense.drain()
            p_win.drain()
            p_dense._budget_bytes_override = budget
            p_win._budget_bytes_override = budget
            assert p_dense.pool_bytes() == 2 * bpp <= budget
            assert p_win.pool_bytes() == 2 * bpp <= budget
            assert p_dense.combined_pool_bytes() == 4 * bpp
            freed = p_dense.enforce_idle_budget()
            assert freed >= bpp
            assert p_dense.combined_pool_bytes() <= budget
        finally:
            for sp in spans_dense:
                sp.release()
            for sp in spans_win:
                sp.release()
            p_dense.close()
            assert p_win._closed is True


class TestM4WindowCacheInvariants:
    @pytest.mark.parametrize("window_size", [128, 256, 513])
    def test_single_run_prefill_and_decode_wrap_parity(self, window_size: int):
        """PagedWindowKVCache matches RotatingKVCache across chunked prefill
        and long decode spanning multiple page evictions, keeping live pages
        bounded."""
        pool = _make_win_pool(num_layers=1, page_size=128, context_length=4096)
        lease = pool.create_lease(window_size=window_size)
        pc = PagedWindowKVCache.create(pool, lease, 0, max_size=window_size)
        ref = RotatingKVCache(max_size=window_size, keep=0)
        try:
            scale = 64**-0.5
            # Prefill in chunks then decode past 2 full wraps.
            chunks = [96, 160, 128] + [1] * (window_size + 260)
            seed = 100
            for step_idx, n in enumerate(chunks):
                k, v = _rand_kv(1, 2, n, 64, seed=seed)
                q, _ = _rand_kv(1, 4, n, 64, seed=seed + 10000)
                seed += 1
                m_p = pc.make_mask(n, window_size=window_size)
                m_r = ref.make_mask(n, window_size=window_size)
                kp, vp = pc.update_and_fetch(k, v)
                kr, vr = ref.update_and_fetch(k, v)
                # Check attention output on chunk steps and periodic decode steps.
                if n > 1 or step_idx % 37 == 0 or step_idx == len(chunks) - 1:
                    out_p = mx.fast.scaled_dot_product_attention(
                        q, kp, vp, scale=scale, mask=m_p
                    )
                    out_r = mx.fast.scaled_dot_product_attention(
                        q, kr, vr, scale=scale, mask=m_r
                    )
                    assert _max_abs_diff(out_p, out_r) < 1e-3, (
                        f"W={window_size} step={step_idx} n={n} off={pc.offset}"
                    )
                assert pc.offset == ref.offset
                assert pc.size() == ref.size()

            # Front pages must have been evicted and live pages stayed bounded.
            assert lease.dropped_pages >= 2
            pool.drain()
            max_expected_pages = (window_size + 127) // 128 + 6
            assert pool.live_page_count() <= max_expected_pages

            # Canonical state properties match temporal order.
            rk = ref._temporal_order(ref.keys)
            rv = ref._temporal_order(ref.values)
            assert _max_abs_diff(pc.keys, rk) == 0.0
            assert _max_abs_diff(pc.values, rv) == 0.0
        finally:
            pc.release()
            pool.drain()
            assert pool.live_page_count() == 0
            assert pool.pool_unclosed_leases == 0
            pool.close()

    def test_raising_setters_and_constructors(self):
        pool = _make_win_pool()
        lease = pool.create_lease(window_size=128)
        pc = PagedWindowKVCache.create(pool, lease, 0, max_size=128)
        try:
            with pytest.raises(TypeError):
                pc.offset = 5
            with pytest.raises(TypeError):
                pc._idx = 5
            with pytest.raises(TypeError):
                pc.keys = mx.zeros((1, 2, 4, 64), dtype=mx.float16)
            with pytest.raises(TypeError):
                pc.values = mx.zeros((1, 2, 4, 64), dtype=mx.float16)
            with pytest.raises(TypeError):
                pc.state = (None, None)
            with pytest.raises(TypeError):
                pc.meta_state = ("0", "128", "0", "0")
            with pytest.raises(ValueError):
                PagedWindowKVCache.create(pool, lease, 0, max_size=128, keep=4)

            # Generic type(c)(max_size=...) returns a dense RotatingKVCache.
            generic = type(pc)(max_size=128, keep=0)
            assert type(generic) is RotatingKVCache
            assert generic.max_size == 128
        finally:
            pc.release()
            pool.close()

    def test_speculative_explicit_commit_trim_and_audit_nan_fill(self, monkeypatch):
        """With explicit_commit=True, front pages stay intact across verify
        appends past W+P so O(1) trim() preserves the entire window; commit()
        then evicts the expired front page and NaN-fills both rolled-back rows
        and evicted pages under GMLX_KV_PAGED_AUDIT=1."""
        monkeypatch.setenv("GMLX_KV_PAGED_AUDIT", "1")
        pool = _make_win_pool(num_layers=1, page_size=128, context_length=2048)
        lease = pool.create_lease(window_size=256)
        pc = PagedWindowKVCache.create(pool, lease, 0, max_size=256)
        mark_explicit_commit([pc], True)
        try:
            # Prefill 384 tokens (W=256, P=128 -> 384 - 128 == 256).
            k0, v0 = _rand_kv(1, 2, 384, 64, seed=1)
            pc.update_and_fetch(k0, v0)
            mx.eval(*pc.pool_eval_arrays())
            # Explicit commit has not run yet: page 0 is still intact!
            assert lease.dropped_pages == 0
            first_pid = lease.pages[0]

            # Commit advances committed=384 -> drops page 0 ([0, 128)).
            pc.commit()
            assert lease.dropped_pages == 1
            assert lease.start_pos == 128
            assert pc.local_len == 256
            # Under GMLX_KV_PAGED_AUDIT=1, evicted front page was NaN-filled.
            eid, slot = first_pid >> 20, first_pid & ((1 << 20) - 1)
            ext = pool._extents[eid]
            assert ext is not None
            vk_ev = kq.kv_pool_view(
                ext.slabs[0],
                ext.num_pages,
                pool.page_size,
                pool.layer_streams(0)[0],
                ext.region_offsets[0][0],
                slot * pool.page_size,
                pool.page_size,
            )
            mx.eval(vk_ev)
            assert bool(mx.all(mx.isnan(vk_ev)).item())

            # Speculative verify appends 8 tokens -> offset=392, local_len=264.
            k_ver, v_ver = _rand_kv(1, 2, 8, 64, seed=2)
            pc.update_and_fetch(k_ver, v_ver)
            mx.eval(*pc.pool_eval_arrays())
            assert lease.dropped_pages == 1
            assert pc._can_trim(7) is True
            assert pc._can_trim(8) is True
            assert pc._can_trim(9) is False
            # Reject 7 of 8 verify tokens in O(1) with zero _mtp_undo stash.
            assert pc._mtp_undo is None
            assert pc.trim(7) == 7
            assert pc.offset == 385
            assert pc.local_len == 257

            # Commit NaN-fills rolled-back rows [257, 264) in place.
            pc.commit()
            assert pool.pool_rollback_moves == 0
            from gmlx.cache.page_pool import decode_page_id as _decode_pid

            tail_eid, tail_slot = _decode_pid(lease.pages[2])
            tail_ext = pool._extents[tail_eid]
            assert tail_ext is not None
            vk_rb = kq.kv_pool_view(
                tail_ext.slabs[0],
                tail_ext.num_pages,
                pool.page_size,
                pool.layer_streams(0)[0],
                tail_ext.region_offsets[0][0],
                tail_slot * pool.page_size + 1,
                7,
            )
            mx.eval(vk_rb)
            assert bool(mx.all(mx.isnan(vk_rb)).item())
            # Verify live canonical window matches [129, 385): last 255 of k0 + first 1 of k_ver.
            expected_k = mx.concatenate([k0[:, :, 129:384, :], k_ver[:, :, :1, :]], axis=2)
            assert _max_abs_diff(pc.keys, expected_k) == 0.0

            # paged_no_grow forbids pool growth while allowing in-capacity appends.
            with paged_no_grow([pc]):
                k1, v1 = _rand_kv(1, 2, 2, 64, seed=3)
                snap = pc.snapshot_cursor()
                pc.update_and_fetch(k1, v1)
                pc.restore_cursor(snap)
            assert pc.offset == 385
            assert _max_abs_diff(pc.keys, expected_k) == 0.0
        finally:
            pc.release()
            pool.drain()
            assert pool.live_page_count() == 0
            pool.close()

    def test_split_row_window_parity_and_oom_dense_fallback(self):
        """Fragmented split-row PagedWindowKVCache matches dense RotatingKVCache
        through PagedKVView and scatter/gather; exhausted pool falls back cleanly."""
        _need_batch_ops()
        pool = _make_win_pool(num_layers=1, page_size=128, context_length=2048)
        lease = pool.create_lease(window_size=256)
        pc = PagedWindowKVCache.create(pool, lease, 0, max_size=256)
        ref = RotatingKVCache(max_size=256, keep=0)
        try:
            # Warm 1 page, then force split-row mode by disabling single_run.
            k0, v0 = _rand_kv(1, 2, 200, 64, seed=50)
            pc.update_and_fetch(k0, v0)
            ref.update_and_fetch(k0, v0)
            mx.eval(*pc.pool_eval_arrays())
            lease.single_run = False
            lease.extent_id = -1

            scale = 64**-0.5
            for step in range(200):
                k, v = _rand_kv(1, 2, 1, 64, seed=200 + step)
                q, _ = _rand_kv(1, 4, 1, 64, seed=500 + step)
                kp, vp = pc.update_and_fetch(k, v)
                kr, vr = ref.update_and_fetch(k, v)
                assert isinstance(kp, PagedKVView)
                if step % 30 == 0 or step == 199:
                    out_p = paged_attention(q, kp.cache, scale, mask=None)
                    out_r = mx.fast.scaled_dot_product_attention(
                        q, kr, vr, scale=scale
                    )
                    assert _max_abs_diff(out_p, out_r) < 1e-3
            assert lease.dropped_pages >= 1
        finally:
            pc.release()
            pool.drain()
            pool.close()

        # OOM dense fallback: force _allocate_extent to fail cleanly.
        tiny_pool = _make_win_pool(num_layers=1, page_size=128, context_length=512)
        tiny_pool._allocate_extent = lambda *a, **kw: None  # type: ignore[assignment]
        lease2 = tiny_pool.create_lease(window_size=256)
        pc2 = PagedWindowKVCache.create(tiny_pool, lease2, 0, max_size=256)
        ref2 = RotatingKVCache(max_size=256, keep=0)
        try:
            k, v = _rand_kv(1, 2, 300, 64, seed=77)
            kp, vp = pc2.update_and_fetch(k, v)
            kr, vr = ref2.update_and_fetch(k, v)
            assert pc2._dense_fallback is True
            assert _max_abs_diff(kp, kr) == 0.0
            assert _max_abs_diff(vp, vr) == 0.0
        finally:
            pc2.release()
            tiny_pool.close()


class TestM4BatchWindowAndAttention:
    @pytest.mark.parametrize("use_sinks", [False, True])
    def test_batch_window_mixed_depth_and_sinks_parity(self, use_sinks: bool):
        """PagedBatchWindowKVCache B=3 mixed-depth pre-wrap + post-wrap rows
        match BatchRotatingKVCache with and without attention sinks."""
        _need_batch_ops()
        pool = _make_win_pool(num_layers=1, page_size=128, context_length=2048)
        w = 256
        left_pad = [200, 50, 0]  # lengths 100, 250, 300 in 300-col cold prefill
        leases = [pool.create_lease(window_size=w) for _ in left_pad]
        rows = [PagedWindowKVCache.create(pool, ls, 0, max_size=w) for ls in leases]
        bc = PagedBatchWindowKVCache(pool, 0, rows, w, left_padding=left_pad)
        ref = BatchRotatingKVCache(w, list(left_pad))
        sinks = mx.array([0.2, -0.1, 0.3, -0.2], dtype=mx.float16) if use_sinks else None
        scale = 64**-0.5
        try:
            # Cold left-padded prefill in 2 chunks (150 + 150).
            for ci in range(2):
                k, v = _rand_kv(3, 2, 150, 64, seed=300 + ci)
                q, _ = _rand_kv(3, 4, 150, 64, seed=400 + ci)
                m_p = bc.make_mask(150, window_size=w)
                assert isinstance(m_p, mx.array) and is_registered_paged_mask(m_p)
                m_r = ref.make_mask(150, window_size=w)
                kp, vp = bc.update_and_fetch(k, v)
                kr, vr = ref.update_and_fetch(k, v)
                assert isinstance(kp, PagedKVView)
                out_p = paged_attention(q, kp.cache, scale, mask=m_p, sinks=sinks)
                out_r = mx.fast.scaled_dot_product_attention(
                    q, kr, vr, scale=scale, mask=m_r, sinks=sinks
                )
                # Compare real (non-left-padded) columns for every row.
                for bi, pad in enumerate(left_pad):
                    col0 = max(0, pad - ci * 150)
                    if col0 < 150:
                        assert (
                            _max_abs_diff(
                                out_p[bi : bi + 1, :, col0:, :],
                                out_r[bi : bi + 1, :, col0:, :],
                            )
                            < 2e-3
                        )

            # Decode 220 steps (row 0 crosses wrap, rows 1-2 cross multiple page evictions).
            for step in range(220):
                k, v = _rand_kv(3, 2, 1, 64, seed=600 + step)
                q, _ = _rand_kv(3, 4, 1, 64, seed=900 + step)
                m_p = bc.make_mask(1, window_size=w)
                m_r = ref.make_mask(1, window_size=w)
                kp, vp = bc.update_and_fetch(k, v)
                kr, vr = ref.update_and_fetch(k, v)
                assert isinstance(kp, PagedKVView)
                if step in (0, 10, 80, 155, 219):
                    out_p = paged_attention(q, kp.cache, scale, mask=m_p, sinks=sinks)
                    out_r = mx.fast.scaled_dot_product_attention(
                        q, kr, vr, scale=scale, mask=m_r, sinks=sinks
                    )
                    assert _max_abs_diff(out_p, out_r) < 2e-3, (
                        f"sinks={use_sinks} step={step}"
                    )

            # Also verify wider q_len=4 verify fold post-wrap.
            k4, v4 = _rand_kv(3, 2, 4, 64, seed=1234)
            q4, _ = _rand_kv(3, 4, 4, 64, seed=1235)
            m_p4 = bc.make_mask(4, window_size=w)
            m_r4 = ref.make_mask(4, window_size=w)
            kp4, vp4 = bc.update_and_fetch(k4, v4)
            kr4, vr4 = ref.update_and_fetch(k4, v4)
            out_p4 = paged_attention(q4, kp4.cache, scale, mask=m_p4, sinks=sinks)
            out_r4 = mx.fast.scaled_dot_product_attention(
                q4, kr4, vr4, scale=scale, mask=m_r4, sinks=sinks
            )
            assert _max_abs_diff(out_p4, out_r4) < 2e-3
            assert rows[2].lease.dropped_pages >= 2
        finally:
            bc.release()
            pool.drain()
            assert pool.live_page_count() == 0
            pool.close()

    def test_ragged_trim_rows_and_right_pad_finalize(self):
        """Ragged speculative trim_rows works in O(1) across page boundaries
        without _mtp_undo; right-padded prepare/finalize never evicts real tokens."""
        _need_batch_ops()
        pool = _make_win_pool(num_layers=1, page_size=128, context_length=2048)
        w = 256
        leases = [pool.create_lease(window_size=w) for _ in range(3)]
        rows = [PagedWindowKVCache.create(pool, ls, 0, max_size=w) for ls in leases]
        bc = PagedBatchWindowKVCache(pool, 0, rows, w, left_padding=[0, 0, 0])
        mark_explicit_commit([bc], True)
        try:
            # Prefill 384 tokens and commit -> dropped_pages == 1 on all 3 rows.
            k0, v0 = _rand_kv(3, 2, 384, 64, seed=41)
            bc.update_and_fetch(k0, v0)
            bc.commit()
            assert all(r.lease.dropped_pages == 1 for r in rows)

            # Verify block of 6 tokens, then ragged rollback [4, 0, 2].
            kv, vv = _rand_kv(3, 2, 6, 64, seed=42)
            bc.update_and_fetch(kv, vv)
            assert bc._mtp_undo is None
            assert bc._can_trim_rows([4, 0, 2]) is True
            assert bc._can_trim_rows([7, 0, 0]) is False
            assert bc.trim_rows([4, 0, 2]) == [4, 0, 2]
            assert [r.offset for r in rows] == [386, 390, 388]
            bc.commit()

            # Check canonical keys on each row match expected exact slice.
            for bi, kept in enumerate((2, 6, 4)):
                exp_k = mx.concatenate(
                    [k0[bi : bi + 1, :, 384 - (w - kept) : 384, :], kv[bi : bi + 1, :, :kept, :]],
                    axis=2,
                )
                assert _max_abs_diff(rows[bi].keys, exp_k) == 0.0

            # Filter drops row 1 and releases its lease immediately.
            bc.filter([0, 2])
            assert bc.batch_size == 2
            assert leases[1].released is True
            assert [r.offset for r in bc.rows] == [386, 388]
        finally:
            bc.release()
            pool.drain()
            assert pool.live_page_count() == 0

        # Right-padded mixed prefill: row 0 has 20 real tokens + 580 right-pad
        # tokens across chunks while row 1 has 600 real tokens. finalize() must
        # preserve row 0's 20 real tokens without front-evicting them.
        l2 = [pool.create_lease(window_size=w) for _ in range(2)]
        r2 = [PagedWindowKVCache.create(pool, ls, 0, max_size=w) for ls in l2]
        bc2 = PagedBatchWindowKVCache(pool, 0, r2, w, left_padding=[0, 0])
        try:
            bc2.prepare(lengths=[20, 600], right_padding=[580, 0])
            real_k0 = None
            for ci in range(3):
                kc, vc = _rand_kv(2, 2, 200, 64, seed=70 + ci)
                if ci == 0:
                    real_k0 = kc[0:1, :, :20, :]
                bc2.update_and_fetch(kc, vc)
            bc2.finalize()
            assert r2[0].offset == 20
            assert r2[0].lease.dropped_pages == 0
            assert r2[1].offset == 600
            assert _max_abs_diff(r2[0].keys, real_k0) == 0.0
        finally:
            bc2.release()
            pool.drain()
            assert pool.live_page_count() == 0
            pool.close()

    def test_window_sdpa_prefill_parity(self):
        """window_sdpa.claim runs kq.sdpa_prefill_window on single-run
        PagedWindowKVCache and B==1 unpadded PagedBatchWindowKVCache prefill
        chunks (GPU) and matches RotatingKVCache."""
        from gmlx.cache import window_sdpa

        pool = _make_win_pool(num_layers=1, page_size=128, context_length=2048)
        w = 256
        lease = pool.create_lease(window_size=w)
        pc = PagedWindowKVCache.create(pool, lease, 0, max_size=w)
        ref = RotatingKVCache(max_size=w, keep=0)
        scale = 64**-0.5
        try:
            assert window_sdpa._cache_in_order(pc) is True
            for ci in range(3):
                k, v = _rand_kv(1, 2, 128, 64, seed=800 + ci)
                q, _ = _rand_kv(1, 4, 128, 64, seed=850 + ci)
                m_p = pc.make_mask(128, window_size=w)
                m_r = ref.make_mask(128, window_size=w)
                kp, vp = pc.update_and_fetch(k, v)
                kr, vr = ref.update_and_fetch(k, v)
                out_claim = window_sdpa.claim(q, kp, vp, pc, scale, w)
                out_ref = mx.fast.scaled_dot_product_attention(
                    q, kr, vr, scale=scale, mask=m_r
                )
                if window_sdpa._kq_window_kernel() is not None and mx.default_device().type == mx.DeviceType.gpu:
                    assert out_claim is not None
                    assert _max_abs_diff(out_claim, out_ref) < 2e-3
                else:
                    out_p = mx.fast.scaled_dot_product_attention(
                        q, kp, vp, scale=scale, mask=m_p
                    )
                    assert _max_abs_diff(out_p, out_ref) < 2e-3
        finally:
            pc.release()
            pool.drain()
            pool.close()

    def test_ingest_hybrid_dense_stack_into_paged_batch(self):
        """ingest_dense_stack_for_paged_batch converts both KVCache and
        RotatingKVCache (including wrapped offsets) into separate dense and
        window pools without copying the live paged batch to dense."""
        _need_batch_ops()
        p_dense = PagePool(
            num_layers=1,
            page_size=128,
            context_length=2048,
            budget_bytes=16 * 1024 * 1024,
            pool_kind="dense",
        )
        p_win = _make_win_pool(num_layers=1, page_size=128, context_length=2048)
        w = 256
        try:
            ld = p_dense.create_lease()
            lw = p_win.create_lease(window_size=w)
            live_k = PagedKVCache.create(p_dense, ld, 0)
            live_w = PagedWindowKVCache.create(p_win, lw, 0, max_size=w)
            k0, v0 = _rand_kv(1, 2, 180, 64, seed=11)
            live_k.update_and_fetch(k0, v0)
            live_w.update_and_fetch(k0, v0)
            live_batch = [
                PagedBatchKVCache.merge([live_k]),
                PagedBatchWindowKVCache.merge([live_w]),
            ]

            # Build a dense hybrid row whose RotatingKVCache has wrapped (offset=350, W=256).
            dk = KVCache()
            dw = RotatingKVCache(max_size=w, keep=0)
            k1, v1 = _rand_kv(1, 2, 350, 64, seed=12)
            dk.update_and_fetch(k1, v1)
            dw.update_and_fetch(k1, v1)

            ingested = None
            ingested = ingest_dense_stack_for_paged_batch(live_batch, [dk, dw])
            assert ingested is not None
            assert isinstance(ingested[0], PagedBatchKVCache)
            assert isinstance(ingested[1], PagedBatchWindowKVCache)
            assert ingested[1].rows[0].offset == 350
            assert _max_abs_diff(
                ingested[1].rows[0].keys,
                dw._temporal_order(dw.keys)[:, :, -w:, :],
            ) == 0.0

            live_batch[0].extend(ingested[0])
            live_batch[1].extend(ingested[1])
            assert live_batch[0].batch_size == 2
            assert live_batch[1].batch_size == 2
            assert live_batch[1].rows[1].offset == 350
        finally:
            release_prompt_cache(live_batch)
            if ingested is not None:
                release_prompt_cache(ingested)
            p_dense.drain()
            p_win.drain()
            assert p_dense.live_page_count() == 0
            assert p_win.live_page_count() == 0
            p_dense.close()
            p_win.close()


class TestM4PromptCachingTiers:
    def _make_hybrid_pools_and_mgr(self, tmp_path: Path | None = None):
        from gmlx._vendor.mlx_vlm import apc as _apc
        from gmlx.cache.apc_manager import GmlxAPCManager

        p_dense = PagePool(
            num_layers=1,
            page_size=128,
            context_length=2048,
            budget_bytes=32 * 1024 * 1024,
            pool_kind="dense",
        )
        p_win = _make_win_pool(num_layers=1, page_size=128, context_length=2048)
        p_dense.window_pool = p_win
        p_dense.attach_budget_peer(p_win)
        disk = (
            _apc.DiskBlockStore(tmp_path / "disk", namespace="m4test", num_workers=1)
            if tmp_path is not None
            else None
        )
        mgr = GmlxAPCManager(
            num_blocks=64,
            block_size=16,
            disk=disk,
        )
        mgr._exact_cache_max = 8
        mgr.exact_cache_min_tokens = 16
        mgr._disk_min_free_ram_bytes = 0
        mgr.kv_pool = p_dense
        return p_dense, p_win, mgr

    def test_exact_tier_hybrid_dense_plus_window_and_trimmable_gate(self, tmp_path):
        """Multi-pool exact tier stores both dense and window PageSpans zero-copy,
        enforces trimmable=False post-wrap, reports window_kv_pool in stats, and
        cleans up cleanly on clear()."""
        p_dense, p_win, mgr = self._make_hybrid_pools_and_mgr(tmp_path)
        w = 256
        try:
            # Post-wrap hybrid stack (offset=320 > W=256).
            ld = p_dense.create_lease()
            lw = p_win.create_lease(window_size=w)
            ck = PagedKVCache.create(p_dense, ld, 0)
            cw = PagedWindowKVCache.create(p_win, lw, 0, max_size=w)
            k, v = _rand_kv(1, 2, 320, 64, seed=55)
            ck.update_and_fetch(k, v)
            cw.update_and_fetch(k, v)
            mx.eval(*ck.pool_eval_arrays(), *cw.pool_eval_arrays())

            ids = list(range(1000, 1320))
            assert mgr.store_exact_cache(ids, [ck, cw], retire=True) is True
            release_prompt_cache([ck, cw])

            snap = mgr.stats_snapshot()
            assert "kv_pool" in snap and "window_kv_pool" in snap
            assert snap["window_kv_pool"]["page_size"] == 128

            # Shorter divergent query must not trim a wrapped window entry.
            warm_miss, ml_miss = mgr.lookup_exact_cache(ids[:200] + [9999])
            assert warm_miss is None and ml_miss == 0

            # Exact prefix continuation hits zero-copy!
            warm, ml = mgr.lookup_exact_cache(ids + [2000])
            assert warm is not None and ml == 320
            assert isinstance(warm[0], PagedKVCache)
            assert isinstance(warm[1], PagedWindowKVCache)
            assert _max_abs_diff(warm[0].keys, k) == 0.0
            assert _max_abs_diff(warm[1].keys, k[:, :, 320 - w :, :]) == 0.0
            release_prompt_cache(warm)

            mgr.clear()
            p_dense.drain()
            p_win.drain()
            assert p_dense.live_page_count() == 0
            assert p_win.live_page_count() == 0
        finally:
            mgr.close()
            p_dense.close()

    def test_ckpt_tier_rot_span_disk_and_decode_ckpt_tick(self, tmp_path):
        """Checkpoint tier stores paged window layers zero-copy as rec.rot_span
        (with disk persistence on retire), decode_ckpt_tick captures zero-copy
        LayerPageSpans without double-counting governor_bytes, and eviction
        leaves zero leaked pages."""
        from gmlx.cache.snapshot import (
            _ckpt_disk_lookup,
            _ckpt_records,
            _snap_assemble,
            ckpt_layout,
            ckpt_lookup,
            ckpt_store,
            decode_ckpt_tick,
            evict_snapshot_rings_bytes,
            snapshot_ring_bytes,
        )

        p_dense, p_win, mgr = self._make_hybrid_pools_and_mgr(tmp_path)
        w = 256
        try:
            ld = p_dense.create_lease()
            lw = p_win.create_lease(window_size=w)
            ck = PagedKVCache.create(p_dense, ld, 0)
            cw = PagedWindowKVCache.create(p_win, lw, 0, max_size=w)
            arr = ArraysCache(size=1)
            arr[0] = mx.ones((1, 4), dtype=mx.float16)
            mx.eval(arr[0])

            # Off-grid wrapped length p=333 (W=256, bs=16).
            p = 333
            k, v = _rand_kv(1, 2, p, 64, seed=61)
            ck.update_and_fetch(k, v)
            cw.update_and_fetch(k, v)
            mx.eval(*ck.pool_eval_arrays(), *cw.pool_eval_arrays())
            cw.commit()

            stack = [ck, cw, arr]
            layout = ckpt_layout(stack, block_size=16)
            assert layout == ["kv", f"rot:{w}:0", "arr"]
            ids = list(range(500, 500 + p))

            stored = ckpt_store(
                mgr, ids, stack, skeleton_disk=True, kind="retire"
            )
            assert stored == p

            idx = _ckpt_records(mgr)
            rec = next(iter(idx.values()))
            assert rec.kv_span is not None
            assert rec.rot_span is not None
            assert rec.bounded_blocks == []
            assert rec.rot_tails is None

            # governor_bytes and reclaimable_bytes must exclude both kv_span and rot_span.
            span_bytes = rec.kv_span.nbytes + rec.rot_span.nbytes
            assert mgr.governor_bytes() < span_bytes
            assert mgr.reclaimable_bytes() < span_bytes

            # Memory lookup restores both PagedKVCache and PagedWindowKVCache zero-copy.
            warm, ml = ckpt_lookup(mgr, ids + [999], layout=tuple(layout))
            assert warm is not None and ml == p
            assert isinstance(warm[0], PagedKVCache)
            assert isinstance(warm[1], PagedWindowKVCache)
            assert _max_abs_diff(warm[0].keys, k) == 0.0
            assert _max_abs_diff(warm[1].keys, k[:, :, p - w :, :]) == 0.0
            release_prompt_cache(warm)

            # Decode snapshot ring captures zero-copy LayerPageSpan for paged window.
            stash = {
                "snap_ok": True,
                "snap_next": p,
                "snap_grid": 1,
                "full_ids": ids[:-4],
                "render_ctx": None,
                "layout": layout,
            }
            # Exercise decode_ckpt_tick directly with a minimal render stub.
            import gmlx.cache.retire_key as _rk

            orig_lcp = _rk.next_turn_lcp
            try:
                _rk.next_turn_lcp = lambda *a, **kw: p + 100
                stash["render_ctx"] = object()
                decode_ckpt_tick(stash, stack, ids[-4:], row=None)
            finally:
                _rk.next_turn_lcp = orig_lcp

            snaps = stash.get("snaps")
            assert snaps and len(snaps) == 1
            snap_p, snap_states = snaps[0]
            assert snap_p == p
            from gmlx.cache.page_pool import LayerPageSpan

            assert isinstance(snap_states[0], LayerPageSpan)
            # Paged window span is excluded from snapshot_ring_bytes().
            assert snapshot_ring_bytes() == arr[0].nbytes

            # _snap_assemble rebuilds a zero-copy PagedWindowKVCache from LayerPageSpan.
            assembled = _snap_assemble(stack, snap_states, p)
            assert assembled is not None
            assert isinstance(assembled[1], PagedWindowKVCache)
            assert _max_abs_diff(assembled[1].keys, k[:, :, p - w :, :]) == 0.0
            release_prompt_cache(assembled)

            # Evicting snapshot ring releases its LayerPageSpan cleanly.
            evict_snapshot_rings_bytes(1 << 30)
            assert len(snaps) == 0

            # Flush disk writer and verify restart-repair disk lookup on aligned p=320.
            release_prompt_cache(stack)
            if mgr.disk is not None:
                mgr.disk.flush()
            # Drop memory records and check disk restore for an aligned retire store.
            ld2 = p_dense.create_lease()
            lw2 = p_win.create_lease(window_size=w)
            ck2 = PagedKVCache.create(p_dense, ld2, 0)
            cw2 = PagedWindowKVCache.create(p_win, lw2, 0, max_size=w)
            k2, v2 = _rand_kv(1, 2, 320, 64, seed=62)
            ck2.update_and_fetch(k2, v2)
            cw2.update_and_fetch(k2, v2)
            mx.eval(*ck2.pool_eval_arrays(), *cw2.pool_eval_arrays())
            cw2.commit()
            ids2 = list(range(2000, 2320))
            assert (
                ckpt_store(
                    mgr, ids2, [ck2, cw2, arr], skeleton_disk=True, kind="retire"
                )
                == 320
            )
            release_prompt_cache([ck2, cw2])
            if mgr.disk is not None:
                mgr.disk.flush()
            mgr.clear()
            p_dense.drain()
            p_win.drain()
            assert p_dense.live_page_count() == 0
            assert p_win.live_page_count() == 0

            warm_d, ml_d = _ckpt_disk_lookup(
                mgr, ids2 + [9999], extra_hash=0, min_prefix_tokens=0, layout=tuple(layout)
            )
            assert warm_d is not None and ml_d == 320
            assert _max_abs_diff(warm_d[0].keys, k2) == 0.0
            assert _max_abs_diff(
                warm_d[1]._temporal_order(warm_d[1].keys), k2[:, :, 320 - w :, :]
            ) == 0.0
        finally:
            mgr.close()
            p_dense.close()

    def test_l0_spec_prefix_cache_window_span_and_dense_restore(self):
        """L0 SpecPrefixCache captures and restores zero-copy LayerPageSpans
        for PagedWindowKVCache, and restores dense wrapped snapshots cleanly."""
        from gmlx.cache.prefix_cache import SpecPrefixCache

        p_win = _make_win_pool(num_layers=2, page_size=128, context_length=2048)
        w = 256
        l0 = SpecPrefixCache(max_entries=4, max_bytes=32 * 1024 * 1024)
        try:
            lease = p_win.create_lease(window_size=w)
            caches = [
                PagedWindowKVCache.create(p_win, lease, li, max_size=w)
                for li in range(2)
            ]
            k0, v0 = _rand_kv(1, 2, 340, 64, seed=81)
            k1, v1 = _rand_kv(1, 2, 340, 64, seed=82)
            caches[0].update_and_fetch(k0, v0)
            caches[1].update_and_fetch(k1, v1)
            mx.eval(*caches[0].pool_eval_arrays(), *caches[1].pool_eval_arrays())
            commit_prompt_cache(caches)

            tokens = mx.array([list(range(10, 350))], dtype=mx.int32)
            hidden = mx.ones((1, 340, 8), dtype=mx.float16)
            l0.store(tokens, caches, hidden)
            release_prompt_cache(caches)

            # Zero-copy L0 restore into fresh PagedWindowKVCache stack.
            lease2 = p_win.create_lease(window_size=w)
            dst = [
                PagedWindowKVCache.create(p_win, lease2, li, max_size=w)
                for li in range(2)
            ]
            query = mx.array([list(range(10, 350)) + [999]], dtype=mx.int32)
            hit = l0.lookup(query, pin=True)
            assert hit is not None
            n_hit, entry = hit
            assert n_hit == 340
            try:
                l0.restore(entry, dst)
            finally:
                entry.unpin()
            assert dst[0].offset == 340 and dst[1].offset == 340
            assert _max_abs_diff(dst[0].keys, k0[:, :, 340 - w :, :]) == 0.0
            assert _max_abs_diff(dst[1].keys, k1[:, :, 340 - w :, :]) == 0.0
            release_prompt_cache(dst)
            l0.clear()

            # Dense wrapped L0 entry restored into PagedWindowKVCache via restore_dense_kv
            # at a non-page-aligned wrapped offset (offset=370, W=256, P=128).
            dense_src = [RotatingKVCache(max_size=w, keep=0) for _ in range(2)]
            kd0, vd0 = _rand_kv(1, 2, 370, 64, seed=83)
            kd1, vd1 = _rand_kv(1, 2, 370, 64, seed=84)
            dense_src[0].update_and_fetch(kd0, vd0)
            dense_src[1].update_and_fetch(kd1, vd1)
            tokens2 = mx.array([list(range(100, 470))], dtype=mx.int32)
            hidden2 = mx.ones((1, 370, 8), dtype=mx.float16)
            l0.store(tokens2, dense_src, hidden2)

            lease3 = p_win.create_lease(window_size=w)
            dst3 = [
                PagedWindowKVCache.create(p_win, lease3, li, max_size=w)
                for li in range(2)
            ]
            query2 = mx.array([list(range(100, 470)) + [888]], dtype=mx.int32)
            hit2 = l0.lookup(query2, pin=True)
            assert hit2 is not None
            n_hit2, entry2 = hit2
            assert n_hit2 == 370
            try:
                l0.restore(entry2, dst3)
            finally:
                entry2.unpin()
            assert dst3[0].offset == 370 and dst3[1].offset == 370
            assert _max_abs_diff(dst3[0].keys, kd0[:, :, 370 - w :, :]) == 0.0
            assert _max_abs_diff(dst3[1].keys, kd1[:, :, 370 - w :, :]) == 0.0
            # Continue decoding 4 tokens and verify parity against dense_src.
            kn, vn = _rand_kv(1, 2, 4, 64, seed=85)
            dst3[0].update_and_fetch(kn, vn)
            dense_src[0].update_and_fetch(kn, vn)
            assert _max_abs_diff(
                dst3[0].keys,
                dense_src[0]._temporal_order(dense_src[0].keys)[:, :, -w:, :],
            ) == 0.0
            release_prompt_cache(dst3)
            l0.clear()
            p_win.drain()
            assert p_win.live_page_count() == 0
        finally:
            l0.clear()
            p_win.close()


class TestM4ModelFamiliesAndSpec:
    @pytest.mark.parametrize(
        "family",
        [
            "gemma4_text",
            "gpt_oss",
            "gemma3_text",
            "lfm3",
            "llama",
            "ministral3",
            "gemma2",
            "deepseek_v4",
            "hy_v4_flash",
            "deepseek_v41",
        ],
    )
    def test_tiny_sliding_families_batch_generator_parity(self, family: str):
        """Every sliding-window tiny family matches dense BatchGenerator output
        at B=1 and B=2 under GMLX_KV_PAGED=all with zero leaked pages."""
        _need_batch_ops()
        from gmlx._vendor.mlx_vlm.generate.ar import BatchGenerator
        from gmlx.models.vlm_text_only import (
            Model as TextOnlyModel,
            _AttrDict,
            _ensure_inner_config,
            _ensure_text_embedding_probe,
        )
        from tests.cluster import tiny_families as tf

        raw = tf.build(family)
        cfg_dict = tf.CONFIGS[family]
        model = TextOnlyModel(raw, config=dict(cfg_dict))
        _ensure_inner_config(model, _AttrDict(dict(cfg_dict)))
        _ensure_text_embedding_probe(model, raw)
        if family in ("deepseek_v4", "hy_v4_flash", "deepseek_v41"):
            # MLA families skip PagePool under dense,window without latent,
            # and build a paged latent pool under GMLX_KV_PAGED=all (M6).
            assert (
                build_page_pool_for_model(
                    model, env={"GMLX_KV_PAGED": "dense,window"}, context_length=512
                )
                is None
            )
        pool = build_page_pool_for_model(
            model, env={"GMLX_KV_PAGED": "all"}, context_length=512
        )
        assert pool is not None

        class _StopCrit:
            def __call__(self, tok):
                return int(tok) == 63

            def add_eos_token_ids(self, ids):
                pass

        proc = types.SimpleNamespace(
            tokenizer=types.SimpleNamespace(
                eos_token_ids={63}, stopping_criteria=_StopCrit()
            )
        )

        def _embed(ids):
            arr = mx.array([ids], dtype=mx.int32)
            res = model.get_input_embeddings(arr)
            return res.inputs_embeds if hasattr(res, "inputs_embeds") else res

        prompts = [
            [1, 5, 9, 13, 17, 21, 25, 29, 3, 7, 11, 15],
            [2, 6, 10, 14, 18, 22, 26, 30],
        ]
        greedy = lambda logits: mx.argmax(logits, axis=-1)

        def _run(use_pool, batch_prompts):
            pkw = [{"inputs_embeds": _embed(p)} for p in batch_prompts]
            gen = BatchGenerator(
                model,
                proc,
                max_tokens=6,
                stop_tokens={63},
                sampler=greedy,
                prefill_step_size=6,
                kv_pool=use_pool,
            )
            try:
                uids = gen.insert(
                    batch_prompts,
                    max_tokens=[6] * len(batch_prompts),
                    prompt_kwargs=pkw,
                )
                out = {u: [] for u in uids}
                for _ in range(32):
                    _pr, gr = gen.next()
                    if not _pr and not gr:
                        break
                    for r in gr:
                        out[r.uid].append(int(r.token))
                return [out[u] for u in uids]
            finally:
                gen.close()

        try:
            # B=1 parity
            ref1 = _run(None, [prompts[0]])
            got1 = _run(pool, [prompts[0]])
            assert got1 == ref1, f"{family} B=1 mismatch: {got1} != {ref1}"

            # B=2 parity (deepseek_v4 and hy_v4_flash refuse B>1 prompt batches even on dense)
            if family not in ("deepseek_v4", "hy_v4_flash"):
                ref2 = _run(None, prompts)
                got2 = _run(pool, prompts)
                assert got2 == ref2, f"{family} B=2 mismatch: {got2} != {ref2}"

            for p in iter_pools(pool):
                p.drain()
                assert p.live_page_count() == 0, f"{family} leaked pages in {p.name}"
                assert p.pool_unclosed_leases == 0, f"{family} leaked leases in {p.name}"
        finally:
            pool.close()

    @pytest.mark.parametrize(
        "family",
        ["flint", "flint_w513", "ricursive", "beam", "muse_spark", "muse_glimmer"],
    )
    def test_owned_sliding_models_b1_and_b2_parity(self, family: str):
        """Owned hybrid sliding models (Flint incl. non-page-multiple W=513,
        Ripple/ricursive, Beam, Muse Spark, Muse Glimmer) match dense logits at
        B=1 and B=2 under GMLX_KV_PAGED=all with zero leaked pages."""
        _need_batch_ops()
        from gmlx._vendor.mlx_vlm.generate.ar import _make_cache

        mx.random.seed(707)
        if family in ("flint", "flint_w513"):
            from gmlx.models.flint.model import Model, ModelArgs

            win = 513 if family == "flint_w513" else 6
            args = ModelArgs(
                model_type="flint",
                hidden_size=64,
                num_hidden_layers=4,
                intermediate_size=96,
                num_attention_heads=4,
                num_key_value_heads=2,
                head_dim=64,
                vocab_size=48,
                layer_types=[
                    "full_attention",
                    "sliding_attention",
                    "sliding_attention",
                    "full_attention",
                ],
                num_experts=4,
                num_experts_per_tok=4,
                moe_intermediate_size=24,
                shared_expert_intermediate_size=48,
                first_k_dense_replace=1,
                router_bias=False,
                sliding_window=win,
                rms_norm_eps=1e-6,
                rope_theta=10000.0,
                rope_parameters={"rope_theta": 10000.0, "rope_type": "default"},
                max_position_embeddings=2048,
                routed_scaling_factor=0.0,
                norm_topk_prob=True,
            )
            model = Model(args)
        elif family == "ricursive":
            from gmlx.models.ricursive.model import Model, ModelArgs

            args = ModelArgs(
                model_type="ricursive",
                hidden_size=64,
                num_hidden_layers=4,
                intermediate_size=96,
                num_attention_heads=4,
                num_key_value_heads=2,
                head_dim=64,
                vocab_size=48,
                layer_types=[
                    "sliding_attention",
                    "sliding_attention",
                    "full_attention",
                    "sliding_attention",
                ],
                sliding_window=6,
                rms_norm_eps=1e-6,
                rope_theta=10000.0,
                rope_parameters={"rope_theta": 10000.0, "rope_type": "default"},
                max_position_embeddings=512,
                embedding_scale=1.5,
                swiglu_limits=[0.0, 1.5, 0.0, 2.0],
                use_gated_attention=True,
                use_valres=True,
            )
            model = Model(args)
        elif family == "beam":
            from gmlx.models.beam.model import Model, ModelArgs

            args = ModelArgs(
                model_type="beam",
                hidden_size=64,
                num_hidden_layers=4,
                intermediate_size=96,
                num_attention_heads=4,
                num_key_value_heads=2,
                head_dim=64,
                vocab_size=48,
                layer_types=[
                    "sliding_attention",
                    "sliding_attention",
                    "full_attention",
                    "sliding_attention",
                ],
                num_experts=4,
                num_experts_per_tok=4,
                moe_intermediate_size=24,
                first_k_dense_replace=1,
                n_group=2,
                topk_group=2,
                sliding_window=6,
                rms_norm_eps=1e-6,
                rope_theta=10000.0,
                rope_parameters={"rope_theta": 10000.0, "rope_type": "default"},
                max_position_embeddings=512,
                attn_temperature_scale=0.5,
                attn_temperature_length=2,
                routed_scaling_factor=1.0,
                norm_topk_prob=True,
                final_logit_softcapping=30.0,
            )
            model = Model(args)
        elif family == "muse_spark":
            from gmlx.models.muse_spark.model import Model, ModelArgs

            args = ModelArgs(
                model_type="muse_spark",
                hidden_size=64,
                num_hidden_layers=4,
                num_attention_heads=4,
                num_key_value_heads=2,
                head_dim=64,
                vocab_size=48,
                layer_types=[
                    "sliding_attention",
                    "full_attention",
                    "sliding_attention",
                    "sliding_attention",
                ],
                num_experts=4,
                num_experts_per_tok=4,
                moe_intermediate_size=24,
                moe_latent_size=32,
                sliding_window=6,
                rms_norm_eps=1e-5,
                post_norm_eps=1e-8,
                rope_theta=500000.0,
                rope_parameters={"rope_theta": 500000.0, "rope_type": "default"},
                max_position_embeddings=512,
                output_multiplier=0.25,
                final_logit_softcapping=20.0,
                routed_scaling_factor=1.0,
                norm_topk_prob=True,
            )
            model = Model(args)
        else:
            from gmlx.models.muse_glimmer.model import Model, ModelArgs

            args = ModelArgs(
                model_type="muse_glimmer",
                hidden_size=64,
                intermediate_size=96,
                num_hidden_layers=4,
                num_attention_heads=4,
                num_key_value_heads=2,
                head_dim=64,
                vocab_size=48,
                layer_types=[
                    "sliding_attention",
                    "full_attention",
                    "sliding_attention",
                    "sliding_attention",
                ],
                sliding_window=6,
            )
            model = Model(args)

        model.set_dtype(mx.float16 if mx.default_device().type == mx.DeviceType.gpu else mx.float32)
        mx.eval(model.parameters())
        pool = build_page_pool_for_model(
            model, env={"GMLX_KV_PAGED": "all"}, context_length=1024
        )
        assert pool is not None and pool.window_pool is not None
        try:
            # B=1 prefill past window + 4 decode steps (for flint_w513, prefill
            # past 513 + 3 decode steps to prove non-page-multiple wrap parity).
            p_len = 540 if family == "flint_w513" else 14
            prompt = mx.array([[((i * 7 + 1) % 45) + 1 for i in range(p_len)]], dtype=mx.int32)
            c_p = make_prompt_cache(model, kv_pool=pool)
            c_d = make_prompt_cache(model)
            assert any(isinstance(c, PagedWindowKVCache) for c in c_p)
            assert any(isinstance(c, PagedKVCache) for c in c_p)

            step_sz = 180 if family == "flint_w513" else 5
            for s in range(0, p_len, step_sz):
                chunk = prompt[:, s : s + step_sz]
                lp = model(chunk, cache=c_p)
                ld = model(chunk, cache=c_d)
                assert _max_abs_diff(lp, ld) < 2e-2
            for t in range(3):
                tok = mx.array([[(t * 5 + 3) % 45 + 1]], dtype=mx.int32)
                lp = model(tok, cache=c_p)
                ld = model(tok, cache=c_d)
                assert _max_abs_diff(lp, ld) < 2e-2
            release_prompt_cache(c_p)

            # B=2 prefill past window + 3 decode steps.
            if family != "flint_w513":
                bc_p = _make_cache(model, [0, 2], kv_pool=pool)
                bc_d = _make_cache(model, [0, 2])
                assert any(isinstance(c, PagedBatchWindowKVCache) for c in bc_p)
                p2 = mx.array(
                    [
                        [((i * 3 + 1) % 45) + 1 for i in range(12)],
                        [0, 0] + [((i * 5 + 2) % 45) + 1 for i in range(10)],
                    ],
                    dtype=mx.int32,
                )
                lp2 = model(p2, cache=bc_p)
                ld2 = model(p2, cache=bc_d)
                assert _max_abs_diff(lp2[:, -1:, :], ld2[:, -1:, :]) < 2e-2
                for t in range(3):
                    tok2 = mx.array([[(t + 4) % 45 + 1], [(t + 9) % 45 + 1]], dtype=mx.int32)
                    lp2 = model(tok2, cache=bc_p)
                    ld2 = model(tok2, cache=bc_d)
                    assert _max_abs_diff(lp2, ld2) < 2e-2
                release_prompt_cache(bc_p)

            for p in iter_pools(pool):
                p.drain()
                assert p.live_page_count() == 0, f"{family} leaked pages in {p.name}"
                assert p.pool_unclosed_leases == 0, f"{family} leaked leases in {p.name}"
        finally:
            pool.close()

    def test_batch_window_dense_fallback_past_wrap_verify(self):
        """When every row of a PagedBatchWindowKVCache falls back to dense
        past wrap, q_len > 1 verify steps still match dense RotatingKVCache."""
        _need_batch_ops()
        from gmlx.cache.paged_sdpa import PagedKVView, paged_attention

        w = 8
        pool = _make_win_pool(num_layers=1, page_size=128, context_length=512)
        try:
            leases = [pool.create_lease(window_size=w) for _ in range(2)]
            rows = [PagedWindowKVCache.create(pool, ls, 0, max_size=w) for ls in leases]
            batch = PagedBatchWindowKVCache(pool, 0, rows, max_size=w)
            refs = [RotatingKVCache(max_size=w, keep=0) for _ in range(2)]

            # Prefill past window, then force both rows into dense fallback.
            k0, v0 = _rand_kv(2, 2, 12, 64, seed=401)
            batch.update_and_fetch(k0, v0)
            for b in range(2):
                refs[b].update_and_fetch(k0[b : b + 1], v0[b : b + 1])
            for r in rows:
                r._switch_lease_to_dense()

            # Verify step (q_len=4) past wrap on all-dense-fallback batch.
            k1, v1 = _rand_kv(2, 2, 4, 64, seed=402)
            q1, _ = _rand_kv(2, 4, 4, 64, seed=403)
            mask = batch.make_mask(4, window_size=w)
            kv_p = batch.update_and_fetch(k1, v1)
            assert isinstance(kv_p[0], PagedKVView)
            out_p = paged_attention(q1, kv_p[0].cache, scale=64**-0.5, mask=mask, window=w)

            out_refs = []
            for b in range(2):
                rm = refs[b].make_mask(4, window_size=w)
                rk, rv = refs[b].update_and_fetch(k1[b : b + 1], v1[b : b + 1])
                out_refs.append(
                    mx.fast.scaled_dot_product_attention(
                        q1[b : b + 1], rk, rv, scale=64**-0.5, mask=rm
                    )
                )
            out_ref = mx.concatenate(out_refs, axis=0)
            assert _max_abs_diff(out_p, out_ref) < 2e-3
            release_prompt_cache([batch])
            pool.drain()
            assert pool.live_page_count() == 0
        finally:
            pool.close()

    def test_gemma4_shared_kv_spec_buffer_and_rollback_b1_and_b2(self):
        """Gemma-4 _buffer_mtp_target_cache leaves PagedWindowKVCache intact
        with explicit_commit=True, _mtp_shared_kv_from_prompt_cache reads exact
        temporal KV, Gemma4AssistantDraftModel matches dense logits, and
        rollback_speculative_cache + commit_prompt_cache match dense caches at
        both B=1 and B=2."""
        _need_batch_ops()
        from gmlx._vendor.mlx_vlm.models.gemma4.config import TextConfig
        from gmlx._vendor.mlx_vlm.speculative.drafters.gemma4_assistant.config import (
            Gemma4AssistantConfig,
        )
        from gmlx._vendor.mlx_vlm.speculative.drafters.gemma4_assistant.gemma4_assistant import (
            Gemma4AssistantDraftModel,
        )
        from gmlx.models.gemma4.language import LanguageModel as Gemma4LM
        from gmlx.spec.helpers import (
            _buffer_mtp_target_cache,
            _mtp_shared_kv_from_prompt_cache,
        )

        mx.random.seed(909)
        w = 8
        cfg = TextConfig(
            model_type="gemma4_text",
            hidden_size=64,
            num_hidden_layers=6,
            intermediate_size=128,
            num_attention_heads=4,
            head_dim=64,
            global_head_dim=64,
            num_key_value_heads=2,
            num_global_key_value_heads=2,
            vocab_size=64,
            sliding_window=w,
            sliding_window_pattern=3,
            num_kv_shared_layers=2,
            layer_types=[
                "sliding_attention",
                "sliding_attention",
                "full_attention",
                "sliding_attention",
                "sliding_attention",
                "full_attention",
            ],
            rope_parameters={
                "sliding_attention": {"rope_theta": 10000.0, "rope_type": "default"},
                "full_attention": {"rope_theta": 10000.0, "rope_type": "default"},
            },
        )
        lm = Gemma4LM(cfg)
        # Gemma 4 attends at scale=1.0 on normed queries; shrink q_norm gain
        # slightly so random-weight fp16 attention does not amplify 1-ULP diffs.
        for layer in lm.model.layers:
            layer.self_attn.q_norm.weight = mx.full(
                layer.self_attn.q_norm.weight.shape, 0.25
            )
        lm.set_dtype(mx.float16)
        mx.eval(lm.parameters())

        d_tcfg = TextConfig(
            model_type="gemma4_text",
            hidden_size=64,
            num_hidden_layers=2,
            intermediate_size=128,
            num_attention_heads=4,
            head_dim=64,
            global_head_dim=64,
            num_key_value_heads=2,
            num_global_key_value_heads=2,
            vocab_size=64,
            sliding_window=w,
            layer_types=["sliding_attention", "full_attention"],
            rope_parameters={
                "sliding_attention": {"rope_theta": 10000.0, "rope_type": "default"},
                "full_attention": {"rope_theta": 10000.0, "rope_type": "default"},
            },
        )
        drafter = Gemma4AssistantDraftModel(
            Gemma4AssistantConfig(
                backbone_hidden_size=64,
                text_config=d_tcfg,
                tie_word_embeddings=True,
            )
        )
        for layer in drafter.model.layers:
            layer.self_attn.q_norm.weight = mx.full(
                layer.self_attn.q_norm.weight.shape, 0.25
            )
        drafter.set_dtype(mx.float16)
        mx.eval(drafter.parameters())
        drafter.bind(lm)

        pool = build_page_pool_for_model(
            lm, env={"GMLX_KV_PAGED": "all"}, context_length=512
        )
        assert pool is not None and pool.window_pool is not None
        draft_stub = types.SimpleNamespace(config=types.SimpleNamespace(block_size=4))

        try:
            # B=1: _buffer_mtp_target_cache preserves PagedWindowKVCache while
            # keeping explicit_commit=False during prefill so prefill chunks
            # slide front pages cleanly; decode loops arm explicit_commit=True.
            c_paged = make_prompt_cache(lm, kv_pool=pool)
            c_dense = make_prompt_cache(lm)
            _buffer_mtp_target_cache(c_paged, draft_stub, 4)
            _buffer_mtp_target_cache(c_dense, draft_stub, 4)
            assert any(isinstance(c, PagedWindowKVCache) for c in c_paged)
            assert not any(isinstance(c, BufferedRotatingKVCache) for c in c_paged)
            assert all(
                c.lease.explicit_commit is False
                for c in c_paged
                if isinstance(c, PagedWindowKVCache)
            )

            # Prefill prompt past tiny sliding window, then arm explicit_commit
            # for speculative decode verification + rollback.
            prompt = mx.array([[1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12]], dtype=mx.int32)
            out_p0 = lm(prompt, cache=c_paged, return_shared_kv=True)
            out_d0 = lm(prompt, cache=c_dense, return_shared_kv=True)
            assert _max_abs_diff(out_p0.logits, out_d0.logits) < 1e-2
            mark_explicit_commit(c_paged, True)
            commit_prompt_cache(c_paged)

            ver = mx.array([[13, 14, 15, 16]], dtype=mx.int32)
            out_pv = lm(ver, cache=c_paged, return_shared_kv=True)
            out_dv = lm(ver, cache=c_dense, return_shared_kv=True)
            assert _max_abs_diff(out_pv.logits, out_dv.logits) < 1e-2

            lm.rollback_speculative_cache(c_paged, None, accepted=1, block_size=4)
            lm.rollback_speculative_cache(c_dense, None, accepted=1, block_size=4)
            skv_p = _mtp_shared_kv_from_prompt_cache(lm, c_paged)
            skv_d = _mtp_shared_kv_from_prompt_cache(lm, c_dense)
            assert set(skv_p.keys()) == set(skv_d.keys())
            assert _max_abs_diff(skv_p["full_attention"][0], skv_d["full_attention"][0]) < 1e-4
            assert _max_abs_diff(skv_p["full_attention"][1], skv_d["full_attention"][1]) < 1e-4
            # PagedWindowKVCache returns canonical W rows while BufferedRotatingKVCache
            # retains rollback slack; the trailing W rows match exactly and the
            # drafter masks distances >= W identically on both.
            assert skv_p["sliding_attention"][0].shape[2] == w
            assert _max_abs_diff(
                skv_p["sliding_attention"][0],
                skv_d["sliding_attention"][0][..., -w:, :],
            ) < 1e-4
            assert _max_abs_diff(
                skv_p["sliding_attention"][1],
                skv_d["sliding_attention"][1][..., -w:, :],
            ) < 1e-4

            d_emb = mx.random.normal((1, 1, 128)).astype(mx.float16)
            d_pos = mx.array([[14]], dtype=mx.int32)
            drafter.set_shared_kv(skv_p, kv_offset=14)
            _, dlog_p = drafter(d_emb, skv_p, d_pos)
            drafter.set_shared_kv(skv_d, kv_offset=14)
            _, dlog_d = drafter(d_emb, skv_d, d_pos)
            assert _max_abs_diff(dlog_p, dlog_d) < 1e-2
            drafter.release_shared_kv()
            commit_prompt_cache(c_paged)

            # Next step after rollback matches dense.
            nxt = mx.array([[17]], dtype=mx.int32)
            out_pn = lm(nxt, cache=c_paged)
            out_dn = lm(nxt, cache=c_dense)
            assert _max_abs_diff(out_pn.logits, out_dn.logits) < 1e-2
            release_prompt_cache(c_paged)

            # B=2 uniform verify + rollback + shared_kv readback + drafter parity.
            from gmlx._vendor.mlx_vlm.generate.ar import _make_cache

            bc_paged = _make_cache(lm, [0, 0], kv_pool=pool)
            bc_dense = _make_cache(lm, [0, 0])
            assert any(isinstance(c, PagedBatchWindowKVCache) for c in bc_paged)
            mark_explicit_commit(bc_paged, True)

            p2 = mx.array(
                [
                    [1, 2, 3, 4, 5, 6, 7, 8, 9, 10],
                    [2, 4, 6, 8, 10, 12, 14, 16, 18, 20],
                ],
                dtype=mx.int32,
            )
            op2 = lm(p2, cache=bc_paged, return_shared_kv=True)
            od2 = lm(p2, cache=bc_dense, return_shared_kv=True)
            assert _max_abs_diff(op2.logits, od2.logits) < 3e-2
            assert mx.array_equal(
                mx.argmax(op2.logits, axis=-1), mx.argmax(od2.logits, axis=-1)
            ).item()
            commit_prompt_cache(bc_paged)

            v2 = mx.array([[11, 12, 13, 14], [21, 22, 23, 24]], dtype=mx.int32)
            opv2 = lm(v2, cache=bc_paged, return_shared_kv=True)
            odv2 = lm(v2, cache=bc_dense, return_shared_kv=True)
            assert _max_abs_diff(opv2.logits, odv2.logits) < 3e-2
            assert mx.array_equal(
                mx.argmax(opv2.logits, axis=-1), mx.argmax(odv2.logits, axis=-1)
            ).item()

            # Arm undo only on dense batch rotating caches for rollback parity.
            from gmlx.cache.kv_cache import set_undo_armed

            bc_dense_clean = _make_cache(lm, [0, 0])
            lm(p2, cache=bc_dense_clean)
            set_undo_armed(True, max_width=8)
            try:
                lm(v2, cache=bc_dense_clean)
            finally:
                set_undo_armed(False)

            lm.rollback_speculative_cache(bc_paged, None, accepted=[1, 1], block_size=4)
            lm.rollback_speculative_cache(bc_dense_clean, None, accepted=[1, 1], block_size=4)
            bskv_p = _mtp_shared_kv_from_prompt_cache(lm, bc_paged)
            bskv_d = _mtp_shared_kv_from_prompt_cache(lm, bc_dense_clean)
            assert set(bskv_p.keys()) == set(bskv_d.keys())
            assert _max_abs_diff(bskv_p["full_attention"][0], bskv_d["full_attention"][0]) < 1e-2
            assert _max_abs_diff(bskv_p["full_attention"][1], bskv_d["full_attention"][1]) < 1e-2
            assert bskv_p["sliding_attention"][0].shape[2] == w
            assert _max_abs_diff(
                bskv_p["sliding_attention"][0],
                bskv_d["sliding_attention"][0][..., -w:, :],
            ) < 1e-2
            assert _max_abs_diff(
                bskv_p["sliding_attention"][1],
                bskv_d["sliding_attention"][1][..., -w:, :],
            ) < 1e-2

            d_emb2 = mx.random.normal((2, 1, 128)).astype(mx.float16)
            d_pos2 = mx.array([[12], [12]], dtype=mx.int32)
            drafter.set_shared_kv(bskv_p, kv_offset=12, kv_valid_len=mx.array([12, 12]))
            _, dlog_p2 = drafter(d_emb2, bskv_p, d_pos2)
            drafter.set_shared_kv(bskv_d, kv_offset=12, kv_valid_len=mx.array([12, 12]))
            _, dlog_d2 = drafter(d_emb2, bskv_d, d_pos2)
            assert _max_abs_diff(dlog_p2, dlog_d2) < 2e-2
            assert mx.array_equal(
                mx.argmax(dlog_p2, axis=-1), mx.argmax(dlog_d2, axis=-1)
            ).item()
            drafter.release_shared_kv()
            commit_prompt_cache(bc_paged)

            n2 = mx.array([[15], [25]], dtype=mx.int32)
            opn2 = lm(n2, cache=bc_paged)
            odn2 = lm(n2, cache=bc_dense_clean)
            assert _max_abs_diff(opn2.logits, odn2.logits) < 1e-2
            release_prompt_cache(bc_paged)

            for p in iter_pools(pool):
                p.drain()
                assert p.live_page_count() == 0
                assert p.pool_unclosed_leases == 0
        finally:
            pool.close()


class TestPagedWindowServeAndCheckpointRegressions:
    def test_custom_mask_trailing_slice_and_bidirectional_vision_past_window(self):
        """Gemma-4 batched keep_last past 2*W (trailing key columns) and VLM
        bidirectional vision overlay past W (upper-triangular vision bits)
        match dense attention with zero NaNs."""
        _need_batch_ops()
        from gmlx._vendor.mlx_vlm.models.gemma4.config import TextConfig
        from gmlx._vendor.mlx_vlm.generate.ar import _make_cache
        from gmlx.models.gemma4.language import LanguageModel as Gemma4LM

        mx.random.seed(1401)
        w = 16
        cfg = TextConfig(
            model_type="gemma4_text",
            hidden_size=64,
            num_hidden_layers=4,
            intermediate_size=128,
            num_attention_heads=4,
            head_dim=64,
            global_head_dim=64,
            num_key_value_heads=2,
            num_global_key_value_heads=2,
            vocab_size=64,
            sliding_window=w,
            sliding_window_pattern=2,
            num_kv_shared_layers=0,
            layer_types=[
                "sliding_attention",
                "full_attention",
                "sliding_attention",
                "full_attention",
            ],
            rope_parameters={
                "sliding_attention": {"rope_theta": 10000.0, "rope_type": "default"},
                "full_attention": {"rope_theta": 10000.0, "rope_type": "default"},
            },
            use_bidirectional_attention="vision",
        )
        lm = Gemma4LM(cfg)
        for layer in lm.model.layers:
            layer.self_attn.q_norm.weight = mx.full(
                layer.self_attn.q_norm.weight.shape, 0.25
            )
        lm.set_dtype(mx.float16)
        mx.eval(lm.parameters())
        pool = build_page_pool_for_model(
            lm, env={"GMLX_KV_PAGED": "all"}, context_length=512
        )
        assert pool is not None and pool.window_pool is not None
        try:
            # 1) Batched keep_last=1 past 2*W (= 32): prefill 40 tokens in two
            # 20-token chunks, calling keep_last=1 on the final chunk.
            bc_p = _make_cache(lm, [0, 0], kv_pool=pool)
            bc_d = _make_cache(lm, [0, 0])
            c1 = mx.array(
                [
                    [((i * 3 + 1) % 60) + 1 for i in range(20)],
                    [((i * 5 + 2) % 60) + 1 for i in range(20)],
                ],
                dtype=mx.int32,
            )
            c2 = mx.array(
                [
                    [((i * 7 + 3) % 60) + 1 for i in range(20)],
                    [((i * 11 + 4) % 60) + 1 for i in range(20)],
                ],
                dtype=mx.int32,
            )
            lm(c1, cache=bc_p)
            lm(c1, cache=bc_d)
            out_p = lm(c2, cache=bc_p, keep_last=1)
            out_d = lm(c2, cache=bc_d, keep_last=1)
            mx.eval(out_p.logits, out_d.logits)
            assert not bool(mx.any(mx.isnan(out_p.logits)).item())
            assert _max_abs_diff(out_p.logits, out_d.logits) < 3e-2
            assert mx.array_equal(
                mx.argmax(out_p.logits, axis=-1),
                mx.argmax(out_d.logits, axis=-1),
            ).item()
            release_prompt_cache(bc_p)

            # 2) Bidirectional vision block overlay inside a chunk with row_len > W.
            vb_p = _make_cache(lm, [0, 0], kv_pool=pool)
            vb_d = _make_cache(lm, [0, 0])
            # 24-token chunk (> W=16) with an 8-token vision span [12..19].
            v_ids = mx.array(
                [
                    [((i * 3 + 5) % 60) + 1 for i in range(24)],
                    [((i * 7 + 9) % 60) + 1 for i in range(24)],
                ],
                dtype=mx.int32,
            )
            mm_types = mx.array(
                [[0] * 12 + [1] * 8 + [0] * 4] * 2, dtype=mx.int32
            )
            vp = lm(v_ids, cache=vb_p, mm_token_type_ids=mm_types)
            vd = lm(v_ids, cache=vb_d, mm_token_type_ids=mm_types)
            mx.eval(vp.logits, vd.logits)
            assert not bool(mx.any(mx.isnan(vp.logits)).item())
            assert _max_abs_diff(vp.logits, vd.logits) < 3e-2
            release_prompt_cache(vb_p)

            for p in iter_pools(pool):
                p.drain()
                assert p.live_page_count() == 0
                assert p.pool_unclosed_leases == 0
        finally:
            pool.close()

    def test_ckpt_disk_lookup_heterogeneous_dims_and_window_only_no_leaks(
        self, tmp_path: Path
    ):
        """_ckpt_disk_lookup restores both dense and window chains with
        dense_only=True: no cross-pool corruption on heterogeneous head dims,
        no window-pool corruption in window-only mode, and zero leaked leases."""
        from gmlx._vendor.mlx_vlm.apc import DiskBlockStore
        from gmlx.cache.apc_manager import GmlxAPCManager
        from gmlx.cache.snapshot import (
            _ckpt_disk_lookup,
            ckpt_store,
        )

        # Hybrid: dense layer has head_dim=128, window layer has head_dim=64.
        p_dense = PagePool(
            num_layers=1,
            page_size=128,
            context_length=1024,
            budget_bytes=16 * 1024 * 1024,
            pool_kind="dense",
        )
        p_win = _make_win_pool(num_layers=1, page_size=128, context_length=1024)
        p_dense.attach_budget_peer(p_win)
        p_dense.window_pool = p_win
        disk = DiskBlockStore(
            tmp_path / "disk_het", namespace="m4het", num_workers=1
        )
        mgr = GmlxAPCManager(num_blocks=64, block_size=16, disk=disk)
        mgr.exact_cache_min_tokens = 16
        mgr._disk_min_free_ram_bytes = 0
        mgr.kv_pool = p_dense
        try:
            bs = 16
            w = 256
            p_len = 384
            ids = list(range(1000, 1000 + p_len))
            l_d = p_dense.create_lease()
            l_w = p_win.create_lease(window_size=w)
            pc_d = PagedKVCache.create(p_dense, l_d, 0)
            pc_w = PagedWindowKVCache.create(p_win, l_w, 0, max_size=w)
            kd, vd = _rand_kv(1, 2, p_len, 128, seed=1410)
            kw, vw = _rand_kv(1, 2, p_len, 64, seed=1411)
            pc_d.update_and_fetch(kd, vd)
            pc_w.update_and_fetch(kw, vw)
            commit_prompt_cache([pc_d, pc_w])

            stored = ckpt_store(
                mgr,
                ids,
                [pc_d, pc_w],
                kind="retire",
                skeleton_disk=True,
            )
            assert stored == p_len
            disk.flush()
            release_prompt_cache([pc_d, pc_w])
            mgr.clear()
            for p in (p_dense, p_win):
                p.drain()
                assert p.live_page_count() == 0
                assert p.pool_unclosed_leases == 0

            warm, matched = _ckpt_disk_lookup(
                mgr,
                ids + [9999],
                extra_hash=0,
                min_prefix_tokens=16,
                layout=("kv", f"rot:{w}:0"),
            )
            assert matched == p_len and warm is not None and len(warm) == 2
            assert isinstance(warm[0], PagedKVCache)
            assert isinstance(warm[1], PagedWindowKVCache)
            assert _max_abs_diff(warm[0].keys[..., :p_len, :], kd) == 0.0
            assert _max_abs_diff(warm[1].keys, kw[:, :, p_len - w :, :]) == 0.0
            release_prompt_cache(warm)
            assert p_dense.num_layers == 1
            for p in (p_dense, p_win):
                p.drain()
                assert p.live_page_count() == 0
                assert p.pool_unclosed_leases == 0

            # Also verify window-only mode (manager.kv_pool is window_pool).
            disk2 = DiskBlockStore(
                tmp_path / "disk_winonly", namespace="m4winonly", num_workers=1
            )
            mgr2 = GmlxAPCManager(num_blocks=64, block_size=bs, disk=disk2)
            mgr2.exact_cache_min_tokens = 16
            mgr2._disk_min_free_ram_bytes = 0
            mgr2.kv_pool = p_win
            try:
                kc = KVCache()
                kc.update_and_fetch(kd, vd)
                l_w2 = p_win.create_lease(window_size=w)
                pc_w2 = PagedWindowKVCache.create(p_win, l_w2, 0, max_size=w)
                pc_w2.update_and_fetch(kw, vw)
                commit_prompt_cache([pc_w2])
                assert (
                    ckpt_store(
                        mgr2,
                        ids,
                        [kc, pc_w2],
                        kind="retire",
                        skeleton_disk=True,
                    )
                    == p_len
                )
                disk2.flush()
                release_prompt_cache([pc_w2])
                mgr2.clear()
                p_win.drain()
                warm2, m2 = _ckpt_disk_lookup(
                    mgr2,
                    ids + [9999],
                    extra_hash=0,
                    min_prefix_tokens=16,
                    layout=("kv", f"rot:{w}:0"),
                )
                assert m2 == p_len and warm2 is not None and len(warm2) == 2
                assert type(warm2[0]) is KVCache
                assert isinstance(warm2[1], PagedWindowKVCache)
                assert _max_abs_diff(warm2[0].keys[..., :p_len, :], kd) == 0.0
                assert _max_abs_diff(warm2[1].keys, kw[:, :, p_len - w :, :]) == 0.0
                release_prompt_cache(warm2)
                p_win.drain()
                assert p_win.live_page_count() == 0
                assert p_win.pool_unclosed_leases == 0
            finally:
                disk2.close()
        finally:
            disk.close()
            p_dense.close()

    def test_spec_prefill_slides_front_pages_and_100pct_accept_audit_no_nan(
        self, monkeypatch
    ):
        """Speculative prefill keeps explicit_commit=False so chunked prefill
        past win_ctx slides front pages without crashing; _owned_decode_rounds
        arms explicit_commit=True, commits on 100% accept before re-reading
        shared_kv under GMLX_KV_PAGED_AUDIT=1, and restores explicit_commit=False
        on exit."""
        from gmlx._vendor.mlx_vlm.models.gemma4.config import TextConfig
        from gmlx._vendor.mlx_vlm.speculative.drafters.gemma4_assistant.config import (
            Gemma4AssistantConfig,
        )
        from gmlx._vendor.mlx_vlm.speculative.drafters.gemma4_assistant.gemma4_assistant import (
            Gemma4AssistantDraftModel,
        )
        from gmlx.models.gemma4.language import LanguageModel as Gemma4LM
        from gmlx.spec import speculative as _spec

        monkeypatch.setenv("GMLX_KV_PAGED_AUDIT", "1")
        mx.random.seed(1420)
        w = 256
        cfg = TextConfig(
            model_type="gemma4_text",
            hidden_size=64,
            num_hidden_layers=2,
            intermediate_size=128,
            num_attention_heads=4,
            head_dim=64,
            global_head_dim=64,
            num_key_value_heads=2,
            num_global_key_value_heads=2,
            vocab_size=64,
            sliding_window=w,
            sliding_window_pattern=2,
            num_kv_shared_layers=0,
            layer_types=["sliding_attention", "full_attention"],
            rope_parameters={
                "sliding_attention": {"rope_theta": 10000.0, "rope_type": "default"},
                "full_attention": {"rope_theta": 10000.0, "rope_type": "default"},
            },
        )
        lm = Gemma4LM(cfg)
        for layer in lm.model.layers:
            layer.self_attn.q_norm.weight = mx.full(
                layer.self_attn.q_norm.weight.shape, 0.25
            )
        lm.set_dtype(mx.float16)
        mx.eval(lm.parameters())

        # Small window pool context_length=512 (4 pages): a 640-token chunked
        # prefill must slide front pages (would crash with ValueError if
        # explicit_commit were armed before prefill).
        p_dense = PagePool(
            num_layers=1,
            page_size=128,
            context_length=1024,
            budget_bytes=16 * 1024 * 1024,
            pool_kind="dense",
        )
        p_win = _make_win_pool(num_layers=1, page_size=128, context_length=512)
        p_dense.attach_budget_peer(p_win)
        p_dense.window_pool = p_win

        d_tcfg = TextConfig(
            model_type="gemma4_text",
            hidden_size=64,
            num_hidden_layers=2,
            intermediate_size=128,
            num_attention_heads=4,
            head_dim=64,
            global_head_dim=64,
            num_key_value_heads=2,
            num_global_key_value_heads=2,
            vocab_size=64,
            sliding_window=w,
            layer_types=["sliding_attention", "full_attention"],
            rope_parameters={
                "sliding_attention": {"rope_theta": 10000.0, "rope_type": "default"},
                "full_attention": {"rope_theta": 10000.0, "rope_type": "default"},
            },
        )
        drafter = Gemma4AssistantDraftModel(
            Gemma4AssistantConfig(
                backbone_hidden_size=64,
                text_config=d_tcfg,
                tie_word_embeddings=True,
            )
        )
        drafter.set_dtype(mx.float16)
        mx.eval(drafter.parameters())
        drafter.bind(lm)

        try:
            cache = make_prompt_cache(lm, kv_pool=p_dense)
            assert isinstance(cache[0], PagedWindowKVCache)
            assert cache[0].lease.explicit_commit is False
            # Prefill 636 tokens (> context_length=512, just 4 tokens shy of
            # the next page eviction boundary 640 = 256 + 3*128).
            prefill_ids = mx.array(
                [[((i * 7 + 1) % 60) + 1 for i in range(636)]], dtype=mx.int32
            )
            last_out = None
            for s in range(0, 636, 128):
                last_out = lm(
                    prefill_ids[:, s : s + 128],
                    cache=cache,
                    return_hidden=True,
                    return_shared_kv=True,
                )
            assert last_out is not None
            assert cache[0].lease.dropped_pages >= 2
            assert cache[0].local_len < 512

            # Force 100%-accept draft tokens across the eviction boundary
            # (636 -> 640 -> 644) by wrapping draft_block to return target's
            # own greedy next tokens!
            seen_explicit: list[bool] = []
            seen_shared_nan: list[bool] = []
            orig_draft = drafter.draft_block

            def _perfect_draft(last_bonus, hidden, dcache, block_size, sampler, *a, **kw):
                del dcache, sampler, a, kw
                seen_explicit.append(bool(cache[0].lease.explicit_commit))
                if drafter._shared_kv is not None:
                    for kv_pair in drafter._shared_kv.values():
                        for arr in kv_pair:
                            mx.eval(arr)
                            seen_shared_nan.append(bool(mx.any(mx.isnan(arr)).item()))
                # Run drafter forward to verify NaN-free drafter logits too.
                _, _ = drafter(
                    mx.zeros((1, 1, 128), dtype=mx.float16),
                    drafter._shared_kv,
                    mx.array([[drafter._kv_offset]], dtype=mx.int32),
                )
                return mx.full((1, block_size - 1), int(last_bonus), dtype=mx.int32)

            monkeypatch.setattr(drafter, "draft_block", _perfect_draft)
            # Also force target verify logits to always prefer the drafted token
            # so rejected == 0 (100% accept!) crosses the page eviction boundary.
            orig_logits_from_hidden = lm.speculative_logits_from_hidden

            def _accept_all_logits(h):
                raw = orig_logits_from_hidden(h)
                mx.eval(raw)
                assert not bool(mx.any(mx.isnan(raw)).item())
                out = mx.full(raw.shape, -10.0, dtype=mx.float32)
                out[:, :, 5] = 10.0
                return out

            monkeypatch.setattr(lm, "speculative_logits_from_hidden", _accept_all_logits)
            monkeypatch.setattr(
                lm,
                "speculative_argmax_from_hidden",
                lambda h: mx.argmax(_accept_all_logits(h), axis=-1),
            )

            gen = _spec._owned_decode_rounds(
                lm,
                drafter,
                lm,
                cache,
                hidden=last_out.hidden_states[-1][:, -1:, :],
                b=5,
                shared_kv=last_out.shared_kv_states,
                seed_tokens=None,
                emitted=1,
                max_tokens=16,
                sampler=None,
                draft_block_size=4,
            )
            toks = list(gen)
            assert len(toks) >= 12
            assert seen_explicit and all(seen_explicit)
            assert seen_shared_nan and not any(seen_shared_nan)
            assert cache[0].lease.explicit_commit is False
            assert cache[0].lease.dropped_pages >= 3
            release_prompt_cache(cache)
            for p in (p_dense, p_win):
                p.drain()
                assert p.live_page_count() == 0
                assert p.pool_unclosed_leases == 0
            monkeypatch.setattr(drafter, "draft_block", orig_draft)
        finally:
            p_dense.close()

    def test_truncated_capture_span_guard_and_offgrid_prewrap_ckpt_no_skeleton(
        self, tmp_path: Path
    ):
        """capture_span rejects truncated lengths b < start_pos + window_size
        (admitted and unadmitted); pre-wrap off-grid all_paged_rot ckpt_store
        does not write an unrestorable disk skeleton."""
        from gmlx._vendor.mlx_vlm.apc import DiskBlockStore
        from gmlx.cache.apc_manager import GmlxAPCManager
        from gmlx.cache.snapshot import ckpt_store

        p_win = _make_win_pool(num_layers=1, page_size=128, context_length=1024)
        disk = DiskBlockStore(
            tmp_path / "disk_offgrid", namespace="m4offgrid", num_workers=1
        )
        mgr = GmlxAPCManager(num_blocks=32, block_size=16, disk=disk)
        mgr.exact_cache_min_tokens = 16
        mgr._disk_min_free_ram_bytes = 0
        mgr.kv_pool = p_win
        try:
            w = 256
            lease = p_win.create_lease(window_size=w)
            pc = PagedWindowKVCache.create(p_win, lease, 0, max_size=w)
            k, v = _rand_kv(1, 2, 420, 64, seed=1430)
            pc.update_and_fetch(k, v)
            commit_prompt_cache([pc])
            assert lease.start_pos == 128
            # b = 300 < start_pos (128) + W (256) = 384 -> must return None!
            assert p_win.capture_span(lease, 300) is None
            # b = 384 == start_pos + W -> succeeds!
            sp = p_win.capture_span(lease, 384)
            assert sp is not None
            # Unadmitted lease carrying pending_span also enforces the guard.
            l_un = p_win.create_lease(window_size=w)
            l_un.pending_span = sp
            l_un.pending_len = 384
            assert p_win.capture_span(l_un, 300) is None
            l_un.pending_span = None
            l_un.pending_len = 0
            sp.release()
            release_prompt_cache([pc])

            # Pre-wrap off-grid (p=180 < W=256, 180 % 128 != 0) must not persist
            # an unrestorable disk skeleton.
            l2 = p_win.create_lease(window_size=w)
            pc2 = PagedWindowKVCache.create(p_win, l2, 0, max_size=w)
            k2, v2 = _rand_kv(1, 2, 180, 64, seed=1431)
            pc2.update_and_fetch(k2, v2)
            commit_prompt_cache([pc2])
            ids = list(range(10, 190))
            assert (
                ckpt_store(
                    mgr,
                    ids,
                    [pc2],
                    kind="retire",
                    skeleton_disk=True,
                )
                == 180
            )
            disk.flush()
            skel_files = list((tmp_path / "disk_offgrid").rglob("*ckpt*"))
            assert skel_files == []
            release_prompt_cache([pc2])
            mgr.clear()
            p_win.drain()
            assert p_win.live_page_count() == 0
        finally:
            disk.close()
            p_win.close()

    def test_decode_ckpt_tick_filtered_b1_batch_and_eval_error_cleanup(
        self, monkeypatch
    ):
        """decode_ckpt_tick handles row=None on a 1-row PagedBatchWindowKVCache
        and releases captured LayerPageSpans if guard.eval raises."""
        from gmlx.cache import retire_key as _rk
        from gmlx.cache.snapshot import decode_ckpt_tick, evict_snapshot_rings

        monkeypatch.setenv("GMLX_APC_DECODE_CKPT", "1")
        monkeypatch.setattr(_rk, "next_turn_lcp", lambda *a, **kw: 512)
        p_win = _make_win_pool(num_layers=1, page_size=128, context_length=1024)
        try:
            w = 256
            lease = p_win.create_lease(window_size=w)
            row0 = PagedWindowKVCache.create(p_win, lease, 0, max_size=w)
            bc = PagedBatchWindowKVCache(p_win, 0, [row0], w)
            k, v = _rand_kv(1, 2, 300, 64, seed=1440)
            bc.update_and_fetch(k, v)
            commit_prompt_cache([bc])

            stash: dict = {
                "snap_next": 128,
                "snap_ok": True,
                "snap_grid": 128,
                "render_ctx": object(),
                "full_ids": list(range(250)),
            }
            decode_ckpt_tick(stash, [bc], list(range(250, 300)), row=None)
            assert stash["snap_ok"] is True
            assert len(stash.get("snaps", [])) == 1
            # evict_snapshot_rings(0.5) drops paged-only size==0 snaps too.
            evict_snapshot_rings(0.5)
            assert len(stash.get("snaps", [])) == 0

            # Failure during guard.eval must release already-captured spans.
            arr_c = ArraysCache(1)
            arr_c[0] = mx.zeros((1, 4), dtype=mx.float16)
            from gmlx.eval_guard import guard

            def _boom(*a, **kw):
                raise RuntimeError("injected eval failure")

            monkeypatch.setattr(guard, "eval", _boom)
            stash2: dict = {
                "snap_next": 128,
                "snap_ok": True,
                "snap_grid": 128,
                "render_ctx": object(),
                "full_ids": list(range(250)),
            }
            decode_ckpt_tick(
                stash2, [bc, arr_c], list(range(250, 300)), row=None
            )
            assert stash2["snap_ok"] is False
            release_prompt_cache([bc])
            p_win.drain()
            assert p_win.live_page_count() == 0
            assert p_win.pool_unclosed_leases == 0
        finally:
            p_win.close()

    def test_batch_window_admit_bytes_trim_filter_mask_restore_ingest_and_peers(
        self,
    ):
        """Covers admit_bytes unit contract, atomic trim(n) refusal, filter()
        _valid_ends, bounded make_mask at long context, restore_dense_kv
        valid_start_pos trim floor, ingest_dense_stack_for_paged_batch on
        populated BatchRotatingKVCache & dense-fallback rows, FixedRows pricing
        exclusion, and peer-pool enforce_idle_budget cross-peer draining."""
        _need_batch_ops()
        from gmlx.cache.paged_kv import ingest_dense_stack_for_paged_batch
        from gmlx.memory.policy import update_kv_rates

        p_win = _make_win_pool(num_layers=1, page_size=128, context_length=2048)
        try:
            w = 256
            leases = [p_win.create_lease(window_size=w) for _ in range(2)]
            rows = [
                PagedWindowKVCache.create(p_win, ls, 0, max_size=w)
                for ls in leases
            ]
            bc = PagedBatchWindowKVCache(p_win, 0, rows, w)
            k, v = _rand_kv(2, 2, 300, 64, seed=1450)
            bc.update_and_fetch(k, v)
            commit_prompt_cache([bc])

            # 1) admit_bytes unit contract: (summed_per_token, max_depth, 0.0).
            pt, depth, rb = bc.admit_bytes()
            assert depth == w
            assert rb == 0.0
            single_rate = rows[0].nbytes / rows[0].size()
            assert abs(pt - 2.0 * single_rate) < 1e-3
            fake_gen = types.SimpleNamespace(
                _generation_batch=types.SimpleNamespace(
                    prompt_cache=[bc], uids=[1, 2], _finished=[False, False]
                )
            )
            update_kv_rates(fake_gen)
            assert fake_gen._kq_admit_live_depth == w
            assert fake_gen._kq_admit_live_bytes > 0
            rate_entry = fake_gen._kq_admit_kv_rates["PagedWindowKVCache"]
            assert abs(rate_entry["rate"] - single_rate) < 1e-3
            assert rate_entry["window"] == w

            # 2) Atomic trim(n) refusal when any row hits its trim floor.
            # Advance row 0 to 384 (start_pos=128, local_len=256 -> 0 trimmable).
            k_ext, v_ext = _rand_kv(1, 2, 84, 64, seed=1451)
            rows[0].update_and_fetch(k_ext, v_ext)
            rows[0].commit()
            assert rows[0].start_pos == 128 and rows[0].local_len == 256
            object.__setattr__(bc, "_idx", 384)
            bc._set_pads([0, 84])
            bc._rebind_offset()
            assert bc.trim(10) == 0
            assert bc._idx == 384
            assert list(bc._pads) == [0, 84]

            # 3) Bounded make_mask width at deep context (never allocates O(_idx)).
            object.__setattr__(bc, "_idx", 100_000)
            bc._set_pads([0, 50_000])
            bc._rebind_offset()
            m_dec = bc.make_mask(1)
            assert m_dec is None
            m_ver = bc.make_mask(4)
            assert isinstance(m_ver, mx.array) and int(m_ver.shape[-1]) == w - 1 + 4

            # 4) filter() keeps _valid_ends aligned with surviving rows.
            object.__setattr__(bc, "_valid_ends", [100, 200])
            bc.filter([1])
            assert bc._valid_ends == [200]
            release_prompt_cache([bc])

            # 5) restore_dense_kv valid_start_pos prevents trimming into zero-pad.
            l_res = p_win.create_lease(window_size=w)
            rc = PagedWindowKVCache.create(p_win, l_res, 0, max_size=w)
            kr, vr = _rand_kv(1, 2, w, 64, seed=1452)
            rc.restore_dense_kv(kr, vr, offset=300)
            assert l_res.valid_start_pos == 44
            assert rc.is_trimmable() is False
            assert rc._can_trim(1) is False
            assert rc.trim(10) == 0
            release_prompt_cache([rc])

            # 6) ingest_dense_stack_for_paged_batch on populated BatchRotatingKVCache
            # with rotated negative left_padding + dense-fallback single row.
            l_tgt = p_win.create_lease(window_size=w)
            tgt_b = PagedBatchWindowKVCache(
                p_win, 0, [PagedWindowKVCache.create(p_win, l_tgt, 0, w)], w
            )
            src_d = BatchRotatingKVCache(w, [0, 100])
            k_s, v_s = _rand_kv(2, 2, 300, 64, seed=1453)
            src_d.update_and_fetch(k_s, v_s)
            ing = ingest_dense_stack_for_paged_batch([tgt_b], [src_d])
            assert ing is not None and isinstance(ing[0], PagedBatchWindowKVCache)
            assert list(ing[0]._pads) == [0, 100]
            release_prompt_cache(ing)
            release_prompt_cache([tgt_b])

            # 7) FixedRows recurrent cost does not inflate window_per_tok.
            from gmlx.serve.mem_preflight import FixedRows

            class _RecWinModel:
                def __init__(self):
                    self.config = types.SimpleNamespace(
                        model_type="fake_rec_win", max_position_embeddings=2048
                    )
                    self.layers = []

                def make_cache(self):
                    return [ArraysCache(1), RotatingKVCache(max_size=256, keep=0)]

            from gmlx.cache import paged_kv as _pkv

            m_rw = _RecWinModel()
            orig_bc = None
            import gmlx.serve.mem_preflight as _mp

            orig_bc = _mp.block_costs
            _mp.block_costs = lambda _m: [(FixedRows(1), 10_000_000), (256, 2048)]
            wp = None
            try:
                wp = _pkv.build_page_pool_for_model(
                    m_rw, env={"GMLX_KV_PAGED": "window"}, context_length=2048
                )
                assert wp is not None
                assert wp.boot_per_token_bytes == 2048.0
            finally:
                if wp is not None:
                    wp.close()
                _mp.block_costs = orig_bc

            # 8) Unified peer-pool enforce_idle_budget drains sibling pool after
            # cross-pool eviction callback releases hybrid entry.
            p_d2 = PagePool(
                num_layers=1,
                page_size=128,
                context_length=512,
                budget_bytes=16 * 1024 * 1024,
                pool_kind="dense",
            )
            p_w2 = _make_win_pool(num_layers=1, page_size=128, context_length=512)
            p_d2.attach_budget_peer(p_w2)
            try:
                ld2 = p_d2.create_lease()
                lw2 = p_w2.create_lease(window_size=256)
                cd2 = PagedKVCache.create(p_d2, ld2, 0)
                cw2 = PagedWindowKVCache.create(p_w2, lw2, 0, max_size=256)
                k1, v1 = _rand_kv(1, 2, 128, 64, seed=1454)
                cd2.update_and_fetch(k1, v1)
                cw2.update_and_fetch(k1, v1)
                sp_d = p_d2.capture_span(ld2, 128, retire=True)
                sp_w = p_w2.capture_span(lw2, 128, retire=True)
                assert sp_d is not None and sp_w is not None
                release_prompt_cache([cd2, cw2])
                held = [sp_d, sp_w]

                def _evict_hybrid(_want: int) -> int:
                    if not held:
                        return 0
                    a, b_sp = held.pop(0), held.pop(0)
                    a.release()
                    b_sp.release()
                    return a.nbytes + b_sp.nbytes

                p_d2.register_evict_callback(_evict_hybrid)
                p_w2._budget_bytes_override = None
                p_d2._budget_bytes_override = 0
                assert p_w2._headroom_bytes() == 0
                freed = p_d2.enforce_idle_budget()
                assert freed > 0
                assert p_d2.slab_bytes() == 0
                assert p_w2.slab_bytes() == 0
            finally:
                p_w2.close()
                p_d2.close()

            p_win.drain()
            assert p_win.live_page_count() == 0
            assert p_win.pool_unclosed_leases == 0
        finally:
            p_win.close()

    def test_ckpt_batched_finish_and_trimmed_reply_stay_paged(
        self, tmp_path: Path, monkeypatch
    ):
        """3 chats finishing in one batch on a checkpoint-mode hybrid model
        (W=128 divisible by 16) store kv_span + rot_span and stay paged on
        turns 2+; trimmed replies via _snap_assemble keep full-attention layers
        paged with kv_span + rot_span and zero leaks."""
        _need_batch_ops()
        from gmlx._vendor.mlx_vlm.generate.ar import (
            BatchGenerator,
            GenerationBatch,
            PromptProcessingBatch,
        )
        from gmlx._vendor.mlx_vlm.models.gemma4.config import TextConfig
        from gmlx.cache import retire_key as _rk
        from gmlx.cache.apc_manager import GmlxAPCManager
        from gmlx.cache.snapshot import (
            _ckpt_records,
            _ckpt_retirement,
            _snap_assemble,
            ckpt_lookup,
            decode_ckpt_tick,
        )
        from gmlx.models.gemma4.language import LanguageModel as Gemma4LM
        from gmlx.models.vlm_text_only import _AttrDict
        from gmlx._vendor.mlx_vlm import apc as _apc
        from gmlx.serve.patches.apc import install_apc_lone_harvest
        from gmlx.spec import mtp_prefill as _mtp_pf
        from gmlx.spec.engine import _FULL_PREFILL_FLAG
        from gmlx.spec.mtp_prefill import install_full_prompt_mtp_prefill

        # Preserve stock apc and BatchGenerator/GenerationBatch globals so later
        # tests in the same process are unaffected.
        monkeypatch.setattr(
            _apc,
            "harvest_blocks_from_batch_cache",
            _apc.harvest_blocks_from_batch_cache,
        )
        monkeypatch.setattr(
            _apc,
            "_kq_lone_harvest",
            getattr(_apc, "_kq_lone_harvest", False),
            raising=False,
        )
        monkeypatch.setattr(
            _apc,
            "_kq_qsa_apc",
            getattr(_apc, "_kq_qsa_apc", False),
            raising=False,
        )
        for attr in ("save_exact_cache", "load_exact_cache", "save_layer_major_blocks"):
            if hasattr(_apc.DiskBlockStore, attr):
                monkeypatch.setattr(
                    _apc.DiskBlockStore, attr, getattr(_apc.DiskBlockStore, attr)
                )
        if hasattr(_mtp_pf, "_L1_BOUND") and isinstance(_mtp_pf._L1_BOUND, list):
            monkeypatch.setattr(_mtp_pf, "_L1_BOUND", list(_mtp_pf._L1_BOUND))
        for cls, names in (
            (BatchGenerator, ("__init__", "_apc_pick_for", "next", "insert", "_next")),
            (GenerationBatch, ("_step", "filter", "extend")),
            (
                PromptProcessingBatch,
                (
                    "__init__",
                    "prompt_step",
                    "generate",
                    "_store_apc_exact_checkpoints",
                    "prompt_progress",
                ),
            ),
        ):
            for attr in names:
                if hasattr(cls, attr):
                    monkeypatch.setattr(cls, attr, getattr(cls, attr))
        monkeypatch.setattr(
            PromptProcessingBatch,
            _FULL_PREFILL_FLAG,
            getattr(PromptProcessingBatch, _FULL_PREFILL_FLAG, False),
            raising=False,
        )
        install_apc_lone_harvest()
        install_full_prompt_mtp_prefill()
        mx.random.seed(1501)
        w = 128
        cfg = TextConfig(
            model_type="gemma4_text",
            hidden_size=64,
            num_hidden_layers=2,
            intermediate_size=128,
            num_attention_heads=4,
            head_dim=64,
            global_head_dim=64,
            num_key_value_heads=2,
            num_global_key_value_heads=2,
            vocab_size=64,
            sliding_window=w,
            sliding_window_pattern=2,
            num_kv_shared_layers=0,
            layer_types=["sliding_attention", "full_attention"],
            rope_parameters={
                "sliding_attention": {"rope_theta": 10000.0, "rope_type": "default"},
                "full_attention": {"rope_theta": 10000.0, "rope_type": "default"},
            },
        )
        raw = Gemma4LM(cfg)
        for layer in raw.model.layers:
            layer.self_attn.q_norm.weight = mx.full(
                layer.self_attn.q_norm.weight.shape, 0.25
            )
        raw.set_dtype(mx.float16)
        mx.eval(raw.parameters())
        cfg_d = {
            "model_type": "gemma4_text",
            "hidden_size": 64,
            "vocab_size": 64,
            "sliding_window": w,
            "max_position_embeddings": 1024,
        }
        class _Gemma4VLM:
            def __init__(self, lm, cfg_obj):
                self.language_model = lm
                self.config = cfg_obj

            def get_input_embeddings(self, input_ids, **kw):
                return self.language_model.model.embed_tokens(input_ids)

            def make_cache(self):
                return self.language_model.make_cache()

            def __call__(self, inputs, cache=None, **kw):
                return self.language_model(inputs, cache=cache, **kw)

        model = _Gemma4VLM(raw, _AttrDict(dict(cfg_d)))
        mgr = GmlxAPCManager(num_blocks=128, block_size=16)
        mgr.exact_cache_min_tokens = 16
        pool = build_page_pool_for_model(
            model, apc_manager=mgr, env={"GMLX_KV_PAGED": "all"}, context_length=1024
        )
        assert pool is not None and pool.window_pool is not None

        class _StopCrit:
            def __call__(self, tok):
                return int(tok) == 63

            def add_eos_token_ids(self, ids):
                pass

        proc = types.SimpleNamespace(
            tokenizer=types.SimpleNamespace(
                eos_token_ids={63}, stopping_criteria=_StopCrit()
            )
        )

        def _embed(ids):
            arr = mx.array([ids], dtype=mx.int32)
            res = model.get_input_embeddings(arr)
            return res.inputs_embeds if hasattr(res, "inputs_embeds") else res

        def _pkw(ids):
            return {"inputs_embeds": _embed(ids), "_apc_semantic_hash": 0}

        def _step_done(g) -> bool:
            return (
                g._prompt_batch is None
                and not g._generation_batch.uids
                and not g.unprocessed_prompts
            )

        greedy = lambda logits: mx.argmax(logits, axis=-1)
        try:
            # Turn 1: 3 chats finish together in one batch under ckpt mode.
            shared = [((i * 5 + 1) % 58) + 1 for i in range(48)]
            p1s = [
                shared + [10 + j, 20 + j, 30 + j, 40 + j] for j in range(3)
            ]
            gen = BatchGenerator(
                model,
                proc,
                max_tokens=4,
                stop_tokens={63},
                sampler=greedy,
                prefill_step_size=32,
                apc_manager=mgr,
                kv_pool=pool,
            )
            try:
                uids = gen.insert(
                    p1s,
                    max_tokens=[4, 4, 4],
                    prompt_kwargs=[_pkw(p) for p in p1s],
                )
                out1 = {u: [] for u in uids}
                for _ in range(64):
                    _pr, gr = gen.next()
                    for r in gr:
                        out1[r.uid].append(int(r.token))
                    if not _pr and not gr and _step_done(gen):
                        break
            finally:
                gen.close()

            assert all(len(out1[u]) > 0 for u in uids)
            recs = list(_ckpt_records(mgr).values())
            assert recs, "expected checkpoint records from batched retirement"
            assert any(
                r.p >= len(p1s[0])
                and r.kv_span is not None
                and r.rot_span is not None
                for r in recs
            ), f"expected retired ckpt record with spans, got {[(r.p, r.kind, r.kv_span is not None, r.rot_span is not None) for r in recs]}"

            # Turn 2: solo chat continuing chat 0 must restore paged (not dense!)
            # both via ckpt_lookup and through a real Turn 2 BatchGenerator run.
            turn2_prompt = p1s[0] + out1[uids[0]] + [7, 8, 9]
            warm, ml = ckpt_lookup(
                mgr, turn2_prompt, layout=(f"rot:{w}:0", "kv")
            )
            assert warm is not None and ml >= len(p1s[0])
            assert isinstance(warm[0], PagedWindowKVCache)
            assert isinstance(warm[1], PagedKVCache)
            release_prompt_cache(warm)

            seen_t2_caches: list[tuple[type, type]] = []
            gen2 = BatchGenerator(
                model,
                proc,
                max_tokens=4,
                stop_tokens={63},
                sampler=greedy,
                prefill_step_size=32,
                apc_manager=mgr,
                kv_pool=pool,
            )
            try:
                gen2.insert(
                    [turn2_prompt],
                    max_tokens=[4],
                    prompt_kwargs=[_pkw(turn2_prompt)],
                )
                for _ in range(64):
                    _pr, gr = gen2.next()
                    gb = gen2._generation_batch
                    if gb is not None and gb.uids and gb.prompt_cache:
                        pc = gb.prompt_cache
                        seen_t2_caches.append((type(pc[0]), type(pc[1])))
                    if not _pr and not gr and _step_done(gen2):
                        break
            finally:
                gen2.close()
            assert seen_t2_caches, "expected Turn 2 decode steps"
            assert all(
                issubclass(t0, (PagedWindowKVCache, PagedBatchWindowKVCache))
                and issubclass(t1, (PagedKVCache, PagedBatchKVCache))
                for t0, t1 in seen_t2_caches
            ), f"Turn 2 fell back to dense: {seen_t2_caches}"
            recs2 = list(_ckpt_records(mgr).values())
            assert recs2 and all(
                r.kv_span is not None and r.rot_span is not None for r in recs2
            )

            # Trimmed reply via decode_ckpt_tick -> _snap_assemble -> _ckpt_retirement:
            # full-attention layers must stay PagedKVCache (zero-copy kv_span).
            monkeypatch.setenv("GMLX_APC_DECODE_CKPT", "1")
            monkeypatch.setattr(_rk, "next_turn_lcp", lambda *a, **kw: 200)
            c_live = make_prompt_cache(raw, kv_pool=pool)
            assert isinstance(c_live[0], PagedWindowKVCache)
            assert isinstance(c_live[1], PagedKVCache)
            seq_full = [((i * 3 + 2) % 58) + 1 for i in range(180)]
            raw(mx.array([seq_full[:160]], dtype=mx.int32), cache=c_live)
            commit_prompt_cache(c_live)
            stash: dict = {
                "snap_next": 128,
                "snap_ok": True,
                "snap_grid": 16,
                "render_ctx": object(),
                "full_ids": seq_full[:150],
            }
            decode_ckpt_tick(stash, c_live, seq_full[150:160], row=None)
            assert stash["snap_ok"] is True and len(stash.get("snaps", [])) == 1
            raw(mx.array([seq_full[160:180]], dtype=mx.int32), cache=c_live)
            commit_prompt_cache(c_live)
            snap0 = stash["snaps"][0]
            assembled = _snap_assemble(c_live, snap0[1], snap0[0])
            assert assembled is not None
            assert isinstance(assembled[0], PagedWindowKVCache)
            assert isinstance(assembled[1], PagedKVCache)
            release_prompt_cache(assembled)

            mgr.clear()
            stored_trim = _ckpt_retirement(
                mgr,
                seq_full,
                c_live,
                extra_hash=0,
                max_len=165,
                decode_snaps=stash["snaps"],
                layout=(f"rot:{w}:0", "kv"),
            )
            assert stored_trim == 160
            trim_recs = list(_ckpt_records(mgr).values())
            assert len(trim_recs) == 1
            assert trim_recs[0].kv_span is not None
            assert trim_recs[0].rot_span is not None
            for _s in list(stash["snaps"]):
                _s.release()
            stash["snaps"].clear()
            release_prompt_cache(c_live)
            mgr.clear()
            for p in iter_pools(pool):
                p.drain()
                assert p.live_page_count() == 0
                assert p.pool_unclosed_leases == 0
        finally:
            mgr.clear()
            pool.close()

    def test_huge_prefill_step_past_window_table_falls_back_dense(self):
        """A single prefill chunk wider than window_pool's page-table limit
        falls back cleanly to dense RotatingKVCache instead of raising
        ValueError (both B=1 and B=2)."""
        _need_batch_ops()
        from gmlx.cache.paged_sdpa import paged_attention

        w = 128
        pool = _make_win_pool(num_layers=1, page_size=128, context_length=256)
        try:
            # B=1: chunk of 400 tokens > max_pages_per_row * 128 (= 256).
            lease = pool.create_lease(window_size=w)
            pw = PagedWindowKVCache.create(pool, lease, 0, max_size=w)
            ref = RotatingKVCache(max_size=w, keep=0)
            k, v = _rand_kv(1, 2, 400, 64, seed=1510)
            kp, vp = pw.update_and_fetch(k, v)
            kd, vd = ref.update_and_fetch(k, v)
            assert pw._dense_fallback is True
            assert _max_abs_diff(kp, kd) == 0.0
            assert _max_abs_diff(vp, vd) == 0.0
            release_prompt_cache([pw])

            # B=2: chunk of 400 tokens > 256 on batch window cache.
            leases = [pool.create_lease(window_size=w) for _ in range(2)]
            rows = [
                PagedWindowKVCache.create(pool, ls, 0, max_size=w)
                for ls in leases
            ]
            bc = PagedBatchWindowKVCache(pool, 0, rows, w)
            refs = [RotatingKVCache(max_size=w, keep=0) for _ in range(2)]
            k2, v2 = _rand_kv(2, 2, 400, 64, seed=1511)
            q2, _ = _rand_kv(2, 4, 400, 64, seed=1512)
            mask = bc.make_mask(400, window_size=w)
            kv_p = bc.update_and_fetch(k2, v2)
            assert all(r._dense_fallback for r in rows)
            out_p = paged_attention(q2, kv_p[0].cache, 64**-0.5, mask=mask, window=w)
            out_ds = []
            for bi in range(2):
                rm = refs[bi].make_mask(400, window_size=w)
                rk, rv = refs[bi].update_and_fetch(k2[bi : bi + 1], v2[bi : bi + 1])
                out_ds.append(
                    mx.fast.scaled_dot_product_attention(
                        q2[bi : bi + 1], rk, rv, scale=64**-0.5, mask=rm
                    )
                )
            assert _max_abs_diff(out_p, mx.concatenate(out_ds, axis=0)) < 2e-3
            release_prompt_cache([bc])
            pool.drain()
            assert pool.live_page_count() == 0
            assert pool.pool_unclosed_leases == 0
        finally:
            pool.close()

    def test_hybrid_pool_scoped_eviction_preserves_trapped_peer_cache(self):
        """On hybrid dense+window pools, when one pool's cached entries are
        trapped in a live extent (os_evictable_bytes == 0) while the peer pool
        has an evictable idle extent, both enforce_idle_budget/evict_bytes and
        run_step_d preserve the trapped pool's cached entries while dropping
        the evictable peer's extent. Also checks evict_snapshot_rings_bytes on
        paged-only size==0 snaps."""
        from gmlx.cache.apc_manager import GmlxAPCManager
        from gmlx.cache.snapshot import (
            _Snap,
            _SnapRing,
            _RING_LOCK,
            _RINGS,
            _RING_SEQ,
            evict_snapshot_rings_bytes,
        )
        from gmlx.memory import reclaim as _reclaim

        p_dense = PagePool(
            num_layers=1,
            page_size=128,
            context_length=1024,
            budget_bytes=256 * 1024 * 1024,
            pool_kind="dense",
        )
        p_win = PagePool(
            num_layers=1,
            page_size=128,
            context_length=1024,
            budget_bytes=256 * 1024 * 1024,
            pool_kind="window",
        )
        p_dense.window_pool = p_win
        p_dense.attach_budget_peer(p_win)
        mgr = GmlxAPCManager(num_blocks=64, block_size=128)
        mgr.exact_cache_min_tokens = 16
        mgr.kv_pool = p_dense
        for p in (p_dense, p_win):
            p.register_evict_callback(
                lambda want, _m=mgr, _pid=id(p): int(
                    _m.evict_bytes(want, evictable_pools={_pid}) or 0
                )
            )
        try:
            # Dense extent 0: 1 live row + 1 retired block trapped in SAME extent.
            l_live = p_dense.create_lease()
            l_live.set_admission_hint(128, 0)
            c_live = PagedKVCache.create(p_dense, l_live, 0)
            k0, v0 = _rand_kv(1, 2, 128, 64, seed=1520)
            c_live.update_and_fetch(k0, v0)
            l_cached = p_dense.create_lease()
            l_cached.set_admission_hint(128, 0)
            c_cached = PagedKVCache.create(p_dense, l_cached, 0)
            k1, v1 = _rand_kv(1, 2, 128, 64, seed=1521)
            c_cached.update_and_fetch(k1, v1)
            _blks = mgr.store_paged_kv_blocks(list(range(128)), [c_cached])
            assert len(_blks) == 1
            mgr.release(_blks)
            release_prompt_cache([c_cached])
            p_dense.drain()
            assert p_dense.os_evictable_bytes() == 0
            assert len(mgr.hash_table) == 1

            # Window extent 0: idle exact span (no live rows -> os_evictable > 0).
            l_w = p_win.create_lease(window_size=256)
            l_w.set_admission_hint(128, 0)
            c_w = PagedWindowKVCache.create(p_win, l_w, 0, max_size=256)
            c_w.update_and_fetch(k1, v1)
            assert mgr.store_exact_cache(list(range(200, 328)), [c_w], retire=True)
            release_prompt_cache([c_w])
            p_win.drain()
            assert p_win.os_evictable_bytes() > 0

            # 1) Pool-scoped window_pool.evict_bytes drops window extent without
            # wiping dense_pool's trapped cached block!
            freed_w = p_win.evict_bytes(p_win.bytes_per_page)
            assert freed_w > 0
            assert p_win.slab_bytes() == 0
            assert len(mgr.hash_table) == 1, "trapped dense block was wiped!"

            # 2) enforce_idle_budget() when combined slabs exceed budget also
            # drops evictable window extent without wiping trapped dense block.
            l_w_b = p_win.create_lease(window_size=256)
            l_w_b.set_admission_hint(128, 0)
            c_w_b = PagedWindowKVCache.create(p_win, l_w_b, 0, max_size=256)
            c_w_b.update_and_fetch(k1, v1)
            assert mgr.store_exact_cache(list(range(300, 428)), [c_w_b], retire=True)
            release_prompt_cache([c_w_b])
            p_win.drain()
            assert p_win.os_evictable_bytes() > 0
            orig_budget = p_dense._budget_bytes_override
            p_dense._budget_bytes_override = p_dense.pool_bytes()
            p_win._budget_bytes_override = p_dense.pool_bytes()
            try:
                freed_b = p_win.enforce_idle_budget()
                assert freed_b > 0
                assert p_win.slab_bytes() == 0
                assert len(mgr.hash_table) == 1, "enforce_idle_budget wiped trapped dense block!"
            finally:
                p_dense._budget_bytes_override = orig_budget
                p_win._budget_bytes_override = orig_budget

            # 3) _evict_apc_tier preserves trapped dense block while evicting
            # evictable window exact entry, AND reverse (trapped window exact
            # entry preserved while evictable dense block drops).
            l_w2 = p_win.create_lease(window_size=256)
            l_w2.set_admission_hint(128, 0)
            c_w2 = PagedWindowKVCache.create(p_win, l_w2, 0, max_size=256)
            c_w2.update_and_fetch(k1, v1)
            assert mgr.store_exact_cache(list(range(400, 528)), [c_w2], retire=True)
            release_prompt_cache([c_w2])
            p_win.drain()
            assert p_win.os_evictable_bytes() > 0
            _reclaim._maybe_register_apc(types.SimpleNamespace(apc_manager=mgr))
            try:
                _reclaim._evict_apc_tier("evict_idle_blocks_bytes", 1024 * 1024)
                assert len(mgr.hash_table) == 1, "trapped dense block wiped by _evict_apc_tier!"
                _reclaim._evict_apc_tier("evict_exact_bytes", 1024 * 1024)
                p_win.drain()
                p_win.drop_empty_extents()
                assert p_win.slab_bytes() == 0
                assert len(mgr.hash_table) == 1

                # Reverse direction: release dense live row -> dense is now
                # evictable; put a live + cached exact entry in window ext 0 ->
                # window is trapped (os_evictable == 0).
                release_prompt_cache([c_live])
                p_dense.drain()
                assert p_dense.os_evictable_bytes() > 0
                l_wlive = p_win.create_lease(window_size=256)
                l_wlive.set_admission_hint(128, 0)
                c_wlive = PagedWindowKVCache.create(p_win, l_wlive, 0, max_size=256)
                c_wlive.update_and_fetch(k0, v0)
                l_wcache = p_win.create_lease(window_size=256)
                l_wcache.set_admission_hint(128, 0)
                c_wcache = PagedWindowKVCache.create(p_win, l_wcache, 0, max_size=256)
                c_wcache.update_and_fetch(k1, v1)
                assert mgr.store_exact_cache(list(range(600, 728)), [c_wcache], retire=True)
                release_prompt_cache([c_wcache])
                p_win.drain()
                assert p_win.os_evictable_bytes() == 0
                assert len(mgr._exact_cache) == 1
                _reclaim._evict_apc_tier("evict_exact_bytes", 1024 * 1024)
                assert len(mgr._exact_cache) == 1, "trapped window exact entry wiped!"
                _reclaim._evict_apc_tier("evict_idle_blocks_bytes", 1024 * 1024)
                p_dense.drain()
                p_dense.drop_empty_extents()
                assert p_dense.slab_bytes() == 0
                assert len(mgr._exact_cache) == 1
                release_prompt_cache([c_wlive])
            finally:
                _reclaim.unregister_apc(mgr)

            # 4) evict_snapshot_rings_bytes:
            #    (a) trapped paged-only snaps (os_evictable == 0) are preserved;
            #    (b) leading paged-only snaps never starve younger dense (size > 0) snaps;
            #    (c) evictable paged-only snaps stop once rem is covered (not wiping all).
            l_s = p_win.create_lease(window_size=256)
            l_s.set_admission_hint(128, 0)
            c_s = PagedWindowKVCache.create(p_win, l_s, 0, max_size=256)
            c_s.update_and_fetch(k1, v1)
            from gmlx.cache.page_pool import LayerPageSpan

            sp1 = p_win.capture_span(l_s, 128, retire=False, holder_refs=1)
            sp2 = p_win.capture_span(l_s, 128, retire=False, holder_refs=1)
            assert sp1 is not None and sp2 is not None
            ring = _SnapRing()
            s1 = _Snap((128, [LayerPageSpan(sp1, 0)]))
            s1.seq, s1.size, s1._released = next(_RING_SEQ), 0, False
            s2 = _Snap((128, [LayerPageSpan(sp2, 0)]))
            s2.seq, s2.size, s2._released = next(_RING_SEQ), 0, False
            s_dense = _Snap((128, []))
            s_dense.seq, s_dense.size, s_dense._released = next(_RING_SEQ), 4096, False
            ring.extend([s1, s2, s_dense])
            rk = next(_RING_SEQ)
            with _RING_LOCK:
                _RINGS[rk] = ring
            try:
                # While c_s is live, p_win is trapped -> dense snap evicted first,
                # trapped paged snaps preserved.
                assert p_win.os_evictable_bytes() == 0
                got_d = evict_snapshot_rings_bytes(4096)
                assert got_d == 4096
                assert len(ring) == 2 and s_dense not in ring
                # Another call with only trapped paged snaps left drops nothing!
                assert evict_snapshot_rings_bytes(1) == 0
                assert len(ring) == 2
                # Release c_s so p_win becomes evictable -> tiny want drops 1 snap, not both.
                release_prompt_cache([c_s])
                p_win.drain()
                assert p_win.os_evictable_bytes() > 0
                evict_snapshot_rings_bytes(1)
                assert len(ring) == 1, "tiny want wiped all size==0 paged snaps!"
            finally:
                with _RING_LOCK:
                    _RINGS.pop(rk, None)
                for s in list(ring):
                    s.release()
                ring.clear()
            mgr.clear()
            for p in (p_dense, p_win):
                p.drain()
                assert p.live_page_count() == 0
                assert p.pool_unclosed_leases == 0
        finally:
            p_dense.close()

    def test_gemma4_b2_mixed_depth_and_injection_shared_kv_via_owned_rounds_batch(
        self, monkeypatch
    ):
        """_owned_decode_rounds_batch with Gemma-4 + Gemma4AssistantDraftModel
        at B=2 mixed depths (Row 0 > W, Row 1 < W) handles PagedKVView prefill
        shared_kv without TypeError, never zeroes or mis-rolls Row 1's
        sliding-window drafter KV, and handles PagedKVView in
        _merge_injected_shared_kv."""
        _need_batch_ops()
        from gmlx._vendor.mlx_vlm.generate.ar import _make_cache
        from gmlx._vendor.mlx_vlm.models.gemma4.config import TextConfig
        from gmlx._vendor.mlx_vlm.speculative.drafters.gemma4_assistant.config import (
            Gemma4AssistantConfig,
        )
        from gmlx._vendor.mlx_vlm.speculative.drafters.gemma4_assistant.gemma4_assistant import (
            Gemma4AssistantDraftModel,
        )
        from gmlx.models.gemma4.language import LanguageModel as Gemma4LM
        from gmlx.spec import speculative as _spec

        mx.random.seed(1530)
        w = 16
        cfg = TextConfig(
            model_type="gemma4_text",
            hidden_size=64,
            num_hidden_layers=2,
            intermediate_size=128,
            num_attention_heads=4,
            head_dim=64,
            global_head_dim=64,
            num_key_value_heads=2,
            num_global_key_value_heads=2,
            vocab_size=64,
            sliding_window=w,
            sliding_window_pattern=2,
            num_kv_shared_layers=0,
            layer_types=["sliding_attention", "full_attention"],
            rope_parameters={
                "sliding_attention": {"rope_theta": 10000.0, "rope_type": "default"},
                "full_attention": {"rope_theta": 10000.0, "rope_type": "default"},
            },
        )
        lm = Gemma4LM(cfg)
        for layer in lm.model.layers:
            layer.self_attn.q_norm.weight = mx.full(
                layer.self_attn.q_norm.weight.shape, 0.25
            )
        lm.set_dtype(mx.float16)
        mx.eval(lm.parameters())

        d_tcfg = TextConfig(
            model_type="gemma4_text",
            hidden_size=64,
            num_hidden_layers=2,
            intermediate_size=128,
            num_attention_heads=4,
            head_dim=64,
            global_head_dim=64,
            num_key_value_heads=2,
            num_global_key_value_heads=2,
            vocab_size=64,
            sliding_window=w,
            layer_types=["sliding_attention", "full_attention"],
            rope_parameters={
                "sliding_attention": {"rope_theta": 10000.0, "rope_type": "default"},
                "full_attention": {"rope_theta": 10000.0, "rope_type": "default"},
            },
        )
        drafter = Gemma4AssistantDraftModel(
            Gemma4AssistantConfig(
                backbone_hidden_size=64,
                text_config=d_tcfg,
                tie_word_embeddings=True,
            )
        )
        for layer in drafter.model.layers:
            layer.self_attn.q_norm.weight = mx.full(
                layer.self_attn.q_norm.weight.shape, 0.25
            )
        drafter.set_dtype(mx.float16)
        mx.eval(drafter.parameters())
        drafter.bind(lm)

        pool = build_page_pool_for_model(
            lm, env={"GMLX_KV_PAGED": "all"}, context_length=512
        )
        assert pool is not None and pool.window_pool is not None
        try:
            # Row 0: 24 tokens (> W=16); Row 1: 10 tokens (< W=16), left_padding=[0, 14].
            row0_ids = [((i * 3 + 1) % 58) + 1 for i in range(24)]
            row1_ids = [((i * 5 + 2) % 58) + 1 for i in range(10)]
            batch_ids = mx.array([row0_ids, [0] * 14 + row1_ids], dtype=mx.int32)

            # Solo reference for Row 1's sliding-window K/V.
            c_ref1 = make_prompt_cache(lm)
            out_ref1 = lm(
                mx.array([row1_ids], dtype=mx.int32),
                cache=c_ref1,
                return_hidden=True,
                return_shared_kv=True,
            )
            k_ref1_swa = out_ref1.shared_kv_states["sliding_attention"][0]
            k_ref1_full = out_ref1.shared_kv_states["full_attention"][0]

            bc = _make_cache(lm, [0, 14], kv_pool=pool)
            assert isinstance(bc[0], PagedBatchWindowKVCache)
            assert isinstance(bc[1], PagedBatchKVCache)
            out_b = lm(
                batch_ids, cache=bc, return_hidden=True, return_shared_kv=True
            )
            # Gemma4TextModel.__call__ materializes PagedKVView into real mx.arrays
            # for every return_shared_kv=True caller.
            assert not isinstance(
                out_b.shared_kv_states["sliding_attention"][0], PagedKVView
            )
            assert isinstance(
                out_b.shared_kv_states["sliding_attention"][0], mx.array
            )

            # Verify drafter receives prefix-aligned non-zero Row 1 sliding KV
            # matching solo Row 1 exactly at both loop entry AND after rounds.
            seen_swa_diffs: list[float] = []
            seen_full_diffs: list[float] = []
            draft_calls = 0
            orig_draft = drafter.draft_block

            def _check_draft(last_bonus, hidden, dcache, block_size, sampler, *a, **kw):
                nonlocal draft_calls
                draft_calls += 1
                skv = drafter._shared_kv
                assert skv is not None
                for pair in skv.values():
                    assert not isinstance(pair[0], PagedKVView)
                # Both entry (call 1) and post-verify rounds (call 2+) must keep
                # Row 1's first 10 tokens intact at [0:10] while Row 1 < W.
                k_r1_swa = skv["sliding_attention"][0][1:2, :, :10, :]
                k_r1_full = skv["full_attention"][0][1:2, :, :10, :]
                seen_swa_diffs.append(_max_abs_diff(k_r1_swa, k_ref1_swa))
                seen_full_diffs.append(_max_abs_diff(k_r1_full, k_ref1_full))
                return orig_draft(
                    last_bonus, hidden, dcache, block_size, sampler, *a, **kw
                )

            monkeypatch.setattr(drafter, "draft_block", _check_draft)
            gen = _spec._owned_decode_rounds_batch(
                lm,
                drafter,
                lm,
                bc,
                hidden=out_b.hidden_states[-1][:, -1:, :],
                b=[5, 7],
                shared_kv=out_b.shared_kv_states,
                seed_tokens=None,
                emitted=[1, 1],
                max_tokens=5,
                sampler=None,
                draft_block_size=3,
            )
            steps = list(gen)
            assert steps and draft_calls >= 2
            assert all(d < 1e-2 for d in seen_swa_diffs), f"swa diffs={seen_swa_diffs}"
            assert all(d < 1e-2 for d in seen_full_diffs), f"full diffs={seen_full_diffs}"

            # Also verify _merge_injected_shared_kv handles PagedKVView cleanly.
            skv_base = {
                "sliding_attention": (
                    mx.zeros((1, 2, 16, 64), dtype=mx.float16),
                    mx.zeros((1, 2, 16, 64), dtype=mx.float16),
                )
            }
            drafter._shared_kv = None
            _spec._merge_injected_shared_kv(
                drafter,
                skv_base,
                {"sliding_attention": (PagedKVView(bc[0], "k"), PagedKVView(bc[0], "v"))},
                1,
                2,
            )
            assert skv_base["sliding_attention"][0].shape[0] == 3
            assert not isinstance(skv_base["sliding_attention"][0], PagedKVView)

            release_prompt_cache(bc)
            for p in iter_pools(pool):
                p.drain()
                assert p.live_page_count() == 0
                assert p.pool_unclosed_leases == 0
        finally:
            pool.close()

    def test_pagespan_valid_start_pos_peer_owner_and_muse_no_materialize(
        self, monkeypatch
    ):
        """Checks PageSpan valid_start_pos across capture and restore, peer
        _owner_thread_id propagation, MuseGlimmer _skip_mask without
        materializing paged caches, and fill_mark reset on skipped leading pages."""
        import threading

        _need_batch_ops()
        from gmlx.cache.page_pool import decode_page_id
        from gmlx.models.muse_glimmer.model import (
            Model as MuseGlimmer,
            ModelArgs as MGArgs,
            _cache_claims_fa_verify_pre,
        )

        p_dense = PagePool(
            num_layers=1,
            page_size=128,
            context_length=1024,
            budget_bytes=16 * 1024 * 1024,
            pool_kind="dense",
        )
        p_win = _make_win_pool(num_layers=1, page_size=128, context_length=1024)
        p_dense.window_pool = p_win
        p_dense.attach_budget_peer(p_win)
        try:
            # 1) PageSpan valid_start_pos propagation and truncated capture guard.
            w = 256
            l1 = p_win.create_lease(window_size=w)
            c1 = PagedWindowKVCache.create(p_win, l1, 0, max_size=w)
            k0, v0 = _rand_kv(1, 2, w, 64, seed=1540)
            c1.restore_dense_kv(k0, v0, offset=370)
            assert l1.start_pos == 0 and l1.valid_start_pos == 114
            # Advance 10 tokens to offset=380.
            k10, v10 = _rand_kv(1, 2, 10, 64, seed=1541)
            c1.update_and_fetch(k10, v10)
            c1.commit()
            # Truncated capture b=360 < 114 + 256 = 370 must be rejected!
            assert p_win.capture_span(l1, 360) is None
            # Full capture b=380 succeeds and carries valid_start_pos=114!
            sp = p_win.capture_span(l1, 380, retire=False)
            assert sp is not None and sp.valid_start_pos == 114
            # Restoring sp onto a fresh lease preserves trim floor valid_start_pos=114.
            l2 = p_win.create_lease(window_size=w)
            c2 = PagedWindowKVCache.create(p_win, l2, 0, max_size=w)
            c2.set_pending_span(sp, 380)
            assert l2.valid_start_pos == 114
            assert c2._can_trim(10) is True
            assert c2._can_trim(11) is False
            sp.release()
            # Also verify _lookup_exact_paged refuses trimming when valid_start_pos > 0.
            from gmlx.cache.apc_manager import GmlxAPCManager

            mgr_vsp = GmlxAPCManager(num_blocks=16, block_size=128)
            mgr_vsp.exact_cache_min_tokens = 16
            mgr_vsp.kv_pool = p_win
            toks_380 = [(i % 50) + 1 for i in range(380)]
            assert mgr_vsp.store_exact_cache(toks_380, [c1], retire=False)
            # Shorter query (would need trim from 380 -> 372) must miss!
            w_trim, ml_trim = mgr_vsp.lookup_exact_cache(toks_380[:372] + [60])
            assert w_trim is None and ml_trim == 0
            # Longer query (exact full span 380, no trim) succeeds!
            w_full, ml_full = mgr_vsp.lookup_exact_cache(toks_380 + [60])
            assert w_full is not None and ml_full == 380
            release_prompt_cache(w_full)
            mgr_vsp.clear()
            release_prompt_cache([c1, c2])

            # 2) Peer _owner_thread_id propagation: p_win is bound on this thread
            # now, so p_dense must ALSO report _is_off_owner_thread() == True
            # from a worker thread even though p_dense never allocated a page!
            off_results: list[bool] = []

            def _worker():
                off_results.append(p_dense._is_off_owner_thread())
                off_results.append(p_win._is_off_owner_thread())

            t = threading.Thread(target=_worker)
            t.start()
            t.join()
            assert off_results == [True, True]

            # 3) _capture_span_locked(..., retire=True) with skip_pages > 0 resets
            # fill_mark on skipped leading pages so prior partial page stays adoptable.
            l_a = p_win.create_lease(window_size=w)
            c_a = PagedWindowKVCache.create(p_win, l_a, 0, max_size=w)
            ka, va = _rand_kv(1, 2, 80, 64, seed=1542)
            c_a.update_and_fetch(ka, va)
            sp_a = p_win.capture_span(l_a, 80, retire=True)
            assert sp_a is not None
            release_prompt_cache([c_a])
            l_b = p_win.create_lease(window_size=w)
            c_b = PagedWindowKVCache.create(p_win, l_b, 0, max_size=w)
            c_b.set_pending_span(sp_a, 80)
            kb, vb = _rand_kv(1, 2, 320, 64, seed=1543)
            c_b.update_and_fetch(kb, vb)
            # offset=400 >= W+P=384, skip_pages=1 on retire capture.
            sp_b = p_win.capture_span(l_b, 400, retire=True)
            assert sp_b is not None
            pid0 = sp_a.pages[0]
            e0, s0 = decode_page_id(pid0)
            ext0 = p_win._extents[e0]
            assert ext0 is not None
            assert ext0.fill_mark[s0] == ext0.shared_bound[s0] == 80
            sp_a.release()
            sp_b.release()
            release_prompt_cache([c_b])

            # 4) MuseGlimmerModel._skip_mask & _cache_claims_fa_verify_pre never
            # call _materialize_padded_kv on paged batch caches.
            mg_args = MGArgs(
                model_type="muse_glimmer",
                hidden_size=64,
                intermediate_size=96,
                num_hidden_layers=2,
                num_attention_heads=4,
                num_key_value_heads=2,
                head_dim=64,
                vocab_size=48,
                layer_types=["sliding_attention", "full_attention"],
                sliding_window=128,
            )
            mg = MuseGlimmer(mg_args)
            mg.set_dtype(mx.float16)
            mx.eval(mg.parameters())
            mg_pool = build_page_pool_for_model(
                mg, env={"GMLX_KV_PAGED": "all"}, context_length=512
            )
            assert mg_pool is not None and mg_pool.window_pool is not None
            try:
                from gmlx._vendor.mlx_vlm.generate.ar import _make_cache

                bc_mg = _make_cache(mg, [0, 0], kv_pool=mg_pool)
                assert isinstance(bc_mg[0], PagedBatchWindowKVCache)
                assert isinstance(bc_mg[1], PagedBatchKVCache)

                def _forbid_mat(*a, **kw):
                    raise AssertionError("_materialize_padded_kv must not run!")

                monkeypatch.setattr(bc_mg[0], "_materialize_padded_kv", _forbid_mat)
                monkeypatch.setattr(bc_mg[1], "_materialize_padded_kv", _forbid_mat)
                assert _cache_claims_fa_verify_pre(
                    bc_mg[0], 2, 1, mx.float16, 4, 2, 64, 128
                ) is False
                assert _cache_claims_fa_verify_pre(
                    bc_mg[1], 2, 1, mx.float16, 4, 2, 64, None
                ) is False
                h_fake = mx.zeros((2, 64, 64), dtype=mx.float16)
                mg.model._skip_mask(bc_mg, True, h_fake)
                mg.model._skip_mask(bc_mg, False, h_fake)
                release_prompt_cache(bc_mg)
                for p in iter_pools(mg_pool):
                    p.drain()
                    assert p.live_page_count() == 0
                    assert p.pool_unclosed_leases == 0
            finally:
                mg_pool.close()

            for p in (p_dense, p_win):
                p.drain()
                assert p.live_page_count() == 0
                assert p.pool_unclosed_leases == 0
        finally:
            p_dense.close()

    def test_dense_fallback_clamp_scoped_evict_disk_oom_and_detach(
        self, monkeypatch
    ):
        """Verifies dense-fallback materialization clamping, per-pool scoped
        eviction with include_non_paged=False, disk restore OOM handling, and
        detached shared_kv views under audit NaN-fill."""
        _need_batch_ops()
        from gmlx.cache.apc_manager import GmlxAPCManager
        from gmlx.cache.page_pool import PagePoolOutOfMemoryError
        from gmlx.cache.paged_kv import (
            PagedBatchKVCache,
            restore_disk_layers_to_paged,
        )
        from gmlx.cache.snapshot import _ckpt_records, ckpt_store
        from gmlx.memory import policy as _policy
        from gmlx.spec import speculative as _spec

        # 1a) PagedBatchKVCache._materialize_padded_kv(left_align=True) clamps
        # _dense_fallback row to r.offset (never leaking stale capacity past offset).
        p_d = PagePool(
            num_layers=1,
            page_size=128,
            context_length=512,
            budget_bytes=256 * 1024 * 1024,
            pool_kind="dense",
        )
        try:
            l0, l1 = p_d.create_lease(), p_d.create_lease()
            r0 = PagedKVCache.create(p_d, l0, 0)
            r1 = PagedKVCache.create(p_d, l1, 0)
            k_full, v_full = _rand_kv(1, 2, 20, 64, seed=1600)
            r0.update_and_fetch(k_full, v_full)
            # Row 1 falls back to dense, gets 20 non-zero tokens, then trims to 8.
            r1._switch_lease_to_dense()
            r1.update_and_fetch(
                mx.full((1, 2, 20, 64), 3.0, dtype=mx.float16),
                mx.full((1, 2, 20, 64), 3.0, dtype=mx.float16),
            )
            r1.trim(12)
            assert r1._dense_fallback and r1.offset == 8
            assert int(r1._dense.keys.shape[2]) >= 20
            bc_d = PagedBatchKVCache(p_d, 0, [r0, r1], left_padding=[0, 12])
            km, vm = bc_d._materialize_padded_kv(left_align=True)
            assert km is not None and vm is not None
            assert km.shape[2] == 20
            assert float(mx.max(mx.abs(km[1:2, :, 8:, :])).item()) == 0.0
            assert float(mx.min(km[1:2, :, :8, :]).item()) == 3.0
            release_prompt_cache([bc_d])
            p_d.drain()
            assert p_d.live_page_count() == 0
        finally:
            p_d.close()

        # 1b) PagedBatchWindowKVCache._materialize_padded_kv(left_align=True)
        # caps _dense_fallback row after _update_concat (q_len > 1) to max_size.
        w = 16
        p_w = PagePool(
            num_layers=1,
            page_size=128,
            context_length=512,
            budget_bytes=256 * 1024 * 1024,
            pool_kind="window",
        )
        try:
            lw0, lw1 = p_w.create_lease(window_size=w), p_w.create_lease(window_size=w)
            rw0 = PagedWindowKVCache.create(p_w, lw0, 0, max_size=w)
            rw1 = PagedWindowKVCache.create(p_w, lw1, 0, max_size=w)
            k20, v20 = _rand_kv(1, 2, 20, 64, seed=1601)
            rw0.update_and_fetch(k20, v20)
            rw1._switch_lease_to_dense()
            rw1.update_and_fetch(k20[:, :, :15, :], v20[:, :, :15, :])
            # Multi-token verify on dense RotatingKVCache produces temporal length 15+4=19 > W=16!
            k4, v4 = _rand_kv(1, 2, 4, 64, seed=1602)
            rw1.update_and_fetch(k4, v4)
            assert int(rw1._dense._temporal_order(rw1._dense.keys).shape[2]) > w
            bc_w = PagedBatchWindowKVCache(p_w, 0, [rw0, rw1], w)
            kmw, vmw = bc_w._materialize_padded_kv(left_align=True)
            assert kmw is not None and vmw is not None
            assert kmw.shape[2] == w
            # Row 0 must have zero trailing padding (exact match with its own window KV).
            rk0, _ = rw0._read_window_kv()
            assert rk0 is not None and _max_abs_diff(kmw[0:1], rk0) == 0.0
            release_prompt_cache([bc_w])
            p_w.drain()
            assert p_w.live_page_count() == 0
        finally:
            p_w.close()

        # 2) include_non_paged=False on window_pool callback + direct policy callers.
        p_win2 = PagePool(
            num_layers=1,
            page_size=128,
            context_length=1024,
            budget_bytes=256 * 1024 * 1024,
            pool_kind="window",
        )
        mgr = GmlxAPCManager(num_blocks=32, block_size=128)
        mgr.exact_cache_min_tokens = 16
        mgr.kv_pool = p_win2
        p_win2.register_evict_callback(
            lambda want, _m=mgr, _pid=id(p_win2): int(
                _m.evict_bytes(
                    want, evictable_pools={_pid}, include_non_paged=False
                )
                or 0
            )
        )
        try:
            # Store a dense non-paged block in mgr.pool (idle) + paged rot_span in ckpt!
            kd, vd = _rand_kv(1, 2, 128, 64, seed=1603)
            dense_blks = mgr.store_kv_blocks(list(range(128)), [kd], [vd])
            assert len(dense_blks) == 1
            mgr.release(dense_blks)
            lw = p_win2.create_lease(window_size=128)
            lw.set_admission_hint(128, 0)
            cw = PagedWindowKVCache.create(p_win2, lw, 0, max_size=128)
            cw.update_and_fetch(kd, vd)
            kc_dense = KVCache()
            kc_dense.update_and_fetch(kd, vd)
            assert ckpt_store(
                mgr,
                list(range(200, 328)),
                [cw, kc_dense],
                kind="retire",
            )
            release_prompt_cache([cw])
            p_win2.drain()
            assert len(mgr.hash_table) >= 1
            assert len(_ckpt_records(mgr)) == 1
            assert p_win2.os_evictable_bytes() > 0

            # window_pool.evict_bytes must evict the ckpt record holding rot_span
            # and drop the window extent without wiping the unrelated dense block!
            freed = p_win2.evict_bytes(p_win2.bytes_per_page)
            assert freed > 0
            assert p_win2.slab_bytes() == 0
            assert len(_ckpt_records(mgr)) == 0
            assert len(mgr.hash_table) >= 1, "window callback wiped unrelated dense block!"

            # Now trap a window exact entry in a live extent -> cover_admission_shortfall
            # and _make_room / check_cache_copy must not wipe trapped window exact entry!
            lw_live = p_win2.create_lease(window_size=128)
            lw_live.set_admission_hint(128, 0)
            cw_live = PagedWindowKVCache.create(p_win2, lw_live, 0, max_size=128)
            cw_live.update_and_fetch(kd, vd)
            lw_trap = p_win2.create_lease(window_size=128)
            lw_trap.set_admission_hint(128, 0)
            cw_trap = PagedWindowKVCache.create(p_win2, lw_trap, 0, max_size=128)
            cw_trap.update_and_fetch(kd, vd)
            assert mgr.store_exact_cache(list(range(500, 628)), [cw_trap], retire=True)
            release_prompt_cache([cw_trap])
            p_win2.drain()
            assert p_win2.os_evictable_bytes() == 0
            assert len(mgr._exact_cache) == 1
            gen_stub = types.SimpleNamespace(apc_manager=mgr)
            # short=32 KiB <= dense block (64 KiB) so shortfall enters step d,
            # while slack=1 MiB leaves left > 0 to hit direct apc_mgr.evict_bytes!
            _policy.cover_admission_shortfall(
                gen_stub, 32 * 1024, slack_bytes=1024 * 1024
            )
            assert len(mgr._exact_cache) == 1, "cover_admission_shortfall wiped trapped paged exact entry!"
            # check_cache_copy with include_paged=False also preserves trapped paged entry!
            _policy.check_cache_copy(
                0,
                mgr,
                reserve_bytes=2048,
                headroom_fn=lambda: 0,
            )
            assert len(mgr._exact_cache) == 1, "check_cache_copy wiped trapped paged exact entry!"
            release_prompt_cache([cw_live])
            mgr.clear()
            p_win2.drain()
            assert p_win2.live_page_count() == 0
            assert p_win2.pool_unclosed_leases == 0
        finally:
            p_win2.close()

        # 3) restore_disk_layers_to_paged validates lengths & raises OOM on _dense_fallback.
        p_d3 = PagePool(
            num_layers=1,
            page_size=128,
            context_length=512,
            budget_bytes=256 * 1024 * 1024,
            pool_kind="dense",
        )
        try:
            k64, v64 = _rand_kv(1, 2, 64, 64, seed=1604)
            with pytest.raises(ValueError, match="length mismatch"):
                restore_disk_layers_to_paged(p_d3, [k64], [v64], prefix_len=128)
            # Simulate OOM inside admit_lease -> update_and_fetch switches to _dense_fallback
            # -> restore_disk_layers_to_paged raises PagePoolOutOfMemoryError cleanly!
            monkeypatch.setattr(
                p_d3,
                "admit_lease",
                lambda *a, **kw: (_ for _ in ()).throw(
                    PagePoolOutOfMemoryError("forced oom")
                ),
            )
            with pytest.raises(PagePoolOutOfMemoryError):
                restore_disk_layers_to_paged(p_d3, [k64], [v64], prefix_len=64)
            p_d3.drain()
            assert p_d3.live_page_count() == 0
            assert p_d3.pool_unclosed_leases == 0
        finally:
            p_d3.close()

        # 4) _materialize_shared_kv(..., detach=True) detaches B=1 slab views
        # so audit NaN-fill after release leaves detached arrays intact.
        monkeypatch.setenv("GMLX_KV_PAGED_AUDIT", "1")
        p_aud = PagePool(
            num_layers=1,
            page_size=128,
            context_length=512,
            budget_bytes=256 * 1024 * 1024,
            pool_kind="dense",
        )
        try:
            la = p_aud.create_lease()
            ca = PagedKVCache.create(p_aud, la, 0)
            ka, va = _rand_kv(1, 2, 32, 64, seed=1605)
            ca.update_and_fetch(ka, va)
            ca.commit()
            raw_skv = {"full_attention": ca.state}
            detached = _spec._materialize_shared_kv(raw_skv, detach=True)
            release_prompt_cache([ca])
            p_aud.drain()  # audit=True fills freed slab pages with NaN!
            kd_out, vd_out = detached["full_attention"]
            mx.eval(kd_out, vd_out)
            assert not bool(mx.any(mx.isnan(kd_out)).item())
            assert not bool(mx.any(mx.isnan(vd_out)).item())
            assert _max_abs_diff(kd_out, ka) == 0.0
            assert _max_abs_diff(vd_out, va) == 0.0
            assert p_aud.live_page_count() == 0
            assert p_aud.pool_unclosed_leases == 0
        finally:
            p_aud.close()

    def test_memory_reclaim_dense_pins_shared_evict_alloc_row_and_disk_cleanup(
        self, tmp_path: Path, monkeypatch
    ):
        """Verifies dense-block-pinning ckpt release under include_paged=False,
        multi-holder eviction looping, _alloc_table_row mechanical drain,
        idle-budget reclaim when trapped, and disk-lookup cleanup on miss."""
        import threading

        _need_batch_ops()
        from gmlx._vendor.mlx_vlm import apc as _apc
        from gmlx.cache.apc_manager import GmlxAPCManager
        from gmlx.cache.page_pool import PagePoolOutOfMemoryError
        from gmlx.cache.snapshot import (
            _ckpt_disk_lookup,
            _ckpt_records,
            ckpt_store,
        )

        # 1a) GMLX_KV_PAGED=dense mode: paged full layer (trapped by live row) +
        # dense RotatingKVCache (pinned in bounded_blocks, own_c == 0).
        p_dense = PagePool(
            num_layers=1,
            page_size=128,
            context_length=1024,
            budget_bytes=256 * 1024 * 1024,
            pool_kind="dense",
        )
        mgr_d = GmlxAPCManager(num_blocks=64, block_size=128)
        mgr_d.kv_pool = p_dense
        try:
            k1, v1 = _rand_kv(1, 2, 128, 64, seed=1700)
            # Live row traps extent 0 so p_dense.os_evictable_bytes() == 0.
            ll = p_dense.create_lease()
            ll.set_admission_hint(128, 0)
            cl = PagedKVCache.create(p_dense, ll, 0)
            cl.update_and_fetch(k1, v1)
            # Cached ckpt record: block-aligned (128 tok, own_c == 0) with dense rot blocks.
            lc = p_dense.create_lease()
            lc.set_admission_hint(128, 0)
            cc = PagedKVCache.create(p_dense, lc, 0)
            cc.update_and_fetch(k1, v1)
            rc = RotatingKVCache(max_size=128, keep=0)
            rc.update_and_fetch(k1, v1)
            assert ckpt_store(mgr_d, list(range(10, 138)), [rc, cc], kind="retire")
            release_prompt_cache([cc])
            p_dense.drain()
            assert p_dense.os_evictable_bytes() == 0
            rec_before = mgr_d.reclaimable_bytes()
            assert rec_before > 0
            freed = mgr_d.evict_ckpt_bytes(rec_before, include_paged=False)
            assert freed >= rec_before
            assert mgr_d.reclaimable_bytes() == 0
            assert len(_ckpt_records(mgr_d)) == 0
            release_prompt_cache([cl])
            mgr_d.clear()
            p_dense.drain()
            assert p_dense.live_page_count() == 0
        finally:
            p_dense.close()

        # 1b) GMLX_KV_PAGED=window mode: paged window layer (trapped by live row) +
        # dense KVCache (pinned in main_blocks, own_c == 0).
        p_win = PagePool(
            num_layers=1,
            page_size=128,
            context_length=1024,
            budget_bytes=256 * 1024 * 1024,
            pool_kind="window",
        )
        mgr_w = GmlxAPCManager(num_blocks=64, block_size=128)
        mgr_w.kv_pool = p_win
        try:
            k1, v1 = _rand_kv(1, 2, 128, 64, seed=1701)
            lw_l = p_win.create_lease(window_size=128)
            lw_l.set_admission_hint(128, 0)
            cw_l = PagedWindowKVCache.create(p_win, lw_l, 0, max_size=128)
            cw_l.update_and_fetch(k1, v1)
            lw_c = p_win.create_lease(window_size=128)
            lw_c.set_admission_hint(128, 0)
            cw_c = PagedWindowKVCache.create(p_win, lw_c, 0, max_size=128)
            cw_c.update_and_fetch(k1, v1)
            kc = KVCache()
            kc.update_and_fetch(k1, v1)
            assert ckpt_store(mgr_w, list(range(20, 148)), [cw_c, kc], kind="retire")
            release_prompt_cache([cw_c])
            p_win.drain()
            assert p_win.os_evictable_bytes() == 0
            rec_before = mgr_w.reclaimable_bytes()
            assert rec_before > 0
            freed = mgr_w.evict_ckpt_bytes(rec_before, include_paged=False)
            assert freed >= rec_before
            assert mgr_w.reclaimable_bytes() == 0
            assert len(_ckpt_records(mgr_w)) == 0
            release_prompt_cache([cw_l])
            mgr_w.clear()
            p_win.drain()
            assert p_win.live_page_count() == 0
        finally:
            p_win.close()

        # 2) Shared-page multi-holder eviction + enforce_idle_budget Step 3b +
        # off-thread drop_empty_extents guard + _alloc_table_row no mid-tx flush.
        p_sh = PagePool(
            num_layers=1,
            page_size=128,
            context_length=512,
            max_rows=2,
            budget_bytes=256 * 1024 * 1024,
            pool_kind="dense",
        )
        mgr_sh = GmlxAPCManager(num_blocks=32, block_size=128)
        mgr_sh.exact_cache_min_tokens = 16
        mgr_sh.kv_pool = p_sh
        p_sh.register_evict_callback(
            lambda want, _m=mgr_sh, _pid=id(p_sh): int(
                _m.evict_bytes(want, evictable_pools={_pid}, include_non_paged=False)
                or 0
            )
        )
        try:
            k1, v1 = _rand_kv(1, 2, 128, 64, seed=1702)
            l1 = p_sh.create_lease()
            l1.set_admission_hint(128, 0)
            c1 = PagedKVCache.create(p_sh, l1, 0)
            c1.update_and_fetch(k1, v1)
            # Two exact entries pinning the SAME physical page (refcount == 2)!
            assert mgr_sh.store_exact_cache(list(range(1, 129)), [c1], retire=False)
            assert mgr_sh.store_exact_cache(list(range(101, 229)), [c1], retire=True)
            release_prompt_cache([c1])
            p_sh.drain()
            assert p_sh.slab_bytes() > 0
            # Single evict_bytes call must drop BOTH holders and free the extent!
            freed_sh = p_sh.evict_bytes(p_sh.bytes_per_page)
            assert freed_sh > 0
            assert p_sh.slab_bytes() == 0

            # enforce_idle_budget Step 3b: trapped live extent with 2 idle pages
            # above budget reclaims idle pages down to <= budget!
            l_live = p_sh.create_lease()
            l_live.set_admission_hint(128, 0)
            c_live = PagedKVCache.create(p_sh, l_live, 0)
            c_live.update_and_fetch(k1, v1)
            for idx_e in range(2):
                li_e = p_sh.create_lease()
                li_e.set_admission_hint(128, 0)
                ci_e = PagedKVCache.create(p_sh, li_e, 0)
                ci_e.update_and_fetch(k1, v1)
                assert mgr_sh.store_exact_cache(
                    list(range(300 + idx_e * 200, 428 + idx_e * 200)),
                    [ci_e],
                    retire=False,
                )
                release_prompt_cache([ci_e])
            p_sh.drain()
            assert p_sh.os_evictable_bytes() == 0
            assert p_sh.pool_bytes() == 2 * p_sh.bytes_per_page
            orig_ov = p_sh._budget_bytes_override
            p_sh._budget_bytes_override = p_sh.bytes_per_page
            try:
                freed_idle = p_sh.enforce_idle_budget()
                assert freed_idle >= p_sh.bytes_per_page
                assert p_sh.pool_bytes() <= p_sh.bytes_per_page
            finally:
                p_sh._budget_bytes_override = orig_ov

            # Off-thread enforce_idle_budget defers to owner-thread flush_pending_evict!
            li_e3 = p_sh.create_lease()
            li_e3.set_admission_hint(128, 0)
            ci_e3 = PagedKVCache.create(p_sh, li_e3, 0)
            ci_e3.update_and_fetch(k1, v1)
            assert mgr_sh.store_exact_cache(list(range(900, 1028)), [ci_e3], retire=False)
            release_prompt_cache([ci_e3])
            p_sh.drain()
            p_sh._budget_bytes_override = p_sh.bytes_per_page
            try:
                assert p_sh.pool_bytes() > p_sh.bytes_per_page
                off_ib: list[int] = []

                def _off_ib():
                    off_ib.append(p_sh.enforce_idle_budget())

                t_ib = threading.Thread(target=_off_ib)
                t_ib.start()
                t_ib.join()
                assert off_ib == [0]
                assert p_sh.has_pending_evict() is True
                p_sh.flush_pending_evict()
                assert p_sh.pool_bytes() <= p_sh.bytes_per_page
            finally:
                p_sh._budget_bytes_override = orig_ov

            # SpecPrefixCache trapped-pool preservation via run_step_d and _get_spec_prefix_cache!
            from gmlx.memory import reclaim as _reclaim
            from gmlx.spec.engine import _get_spec_prefix_cache

            model_stub = types.SimpleNamespace(_kq_kv_pool=p_sh)
            p_sh.register_governor()
            sc = _get_spec_prefix_cache(model_stub)
            assert sc is not None
            try:
                li_sc = p_sh.create_lease()
                li_sc.set_admission_hint(128, 0)
                ci_sc = PagedKVCache.create(p_sh, li_sc, 0)
                ci_sc.update_and_fetch(k1, v1)
                sc.store(
                    mx.array([list(range(1100, 1228))], dtype=mx.int32),
                    [ci_sc],
                    hidden=mx.zeros((0,), dtype=mx.float16),
                )
                release_prompt_cache([ci_sc])
                p_sh.drain()
                assert p_sh.os_evictable_bytes() == 0
                assert len(sc._entries) == 1
                # Trapped pool: _evict_spec_prefix_tier preserves paged-only L0 entry.
                _reclaim._evict_spec_prefix_tier(1024 * 1024)
                assert len(sc._entries) == 1, "run_step_d wiped trapped SpecPrefixCache entry!"
                # Unrelated pool callback (include_non_paged=False) preserves entry.
                sc.evict_bytes(
                    1024 * 1024,
                    evictable_pools={id(p_sh) + 1},
                    include_non_paged=False,
                )
                assert len(sc._entries) == 1
                # Matching pool callback DOES unpack _SPAN_TAG tuple and evicts entry!
                sc.evict_bytes(
                    p_sh.bytes_per_page,
                    evictable_pools={id(p_sh)},
                    include_non_paged=False,
                )
                assert len(sc._entries) == 0
            finally:
                sc.clear()
                _reclaim.unregister_spec_prefix(sc)
                p_sh.unregister_governor()

            # Off-thread drop_empty_extents returns 0 without dropping slabs.
            off_drop: list[int] = []

            def _off_drop():
                off_drop.append(p_sh.drop_empty_extents())

            t_d = threading.Thread(target=_off_drop)
            t_d.start()
            t_d.join()
            assert off_drop == [0]

            # _alloc_table_row calls _drain_locked and never triggers flush_pending_evict!
            flush_called: list[bool] = []
            monkeypatch.setattr(
                p_sh,
                "_flush_pending_evict_if_owner",
                lambda: flush_called.append(True),
            )
            with p_sh._lock:
                # Drain free_rows (max_rows=2, l_live uses 1; borrow the other and quarantine it).
                extra_row = p_sh._free_rows.popleft()
                p_sh._quarantine_rows.append((p_sh._epoch, extra_row))
                p_sh._pending_evict_flush = True
                got_row = p_sh._alloc_table_row()
                assert got_row == extra_row
                p_sh._free_rows.append(got_row)
                p_sh._pending_evict_flush = False
            assert flush_called == [], "_alloc_table_row ran flush_pending_evict mid-tx!"

            release_prompt_cache([c_live])
            mgr_sh.clear()
            p_sh.drain()
            assert p_sh.live_page_count() == 0
            assert p_sh.pool_unclosed_leases == 0
        finally:
            p_sh.close()

        # 3) make_warm_kv_cache_from_layers dense fallback on pool OOM, and
        # _ckpt_disk_lookup releasing pinned blocks on window miss.
        p_oom = PagePool(
            num_layers=1,
            page_size=128,
            context_length=512,
            budget_bytes=256 * 1024 * 1024,
            pool_kind="dense",
        )
        try:
            monkeypatch.setattr(
                p_oom,
                "admit_lease",
                lambda *a, **kw: (_ for _ in ()).throw(
                    PagePoolOutOfMemoryError("forced disk restore oom")
                ),
            )
            kd, vd = _rand_kv(1, 2, 128, 64, seed=1703)
            warm_dense = _apc.make_warm_kv_cache_from_layers(
                [kd], [vd], 128, kv_pool=p_oom
            )
            assert len(warm_dense) == 1
            assert type(warm_dense[0]) is KVCache
            assert warm_dense[0].offset == 128
            assert _max_abs_diff(warm_dense[0].keys[..., :128, :], kd) == 0.0
            p_oom.drain()
            assert p_oom.live_page_count() == 0
            assert p_oom.pool_unclosed_leases == 0
        finally:
            p_oom.close()

        disk = _apc.DiskBlockStore(
            tmp_path / "ckpt_leak_disk", namespace="leakcheck", num_workers=1
        )
        mgr_dk = GmlxAPCManager(num_blocks=32, block_size=128, disk=disk)
        mgr_dk._disk_min_free_ram_bytes = 0
        try:
            kd, vd = _rand_kv(1, 2, 128, 64, seed=1704)
            ids_256 = list(range(1, 257))
            # Store main chain in RAM (blocks pinned during _ckpt_disk_lookup)
            # and a disk skeleton referencing a rotating window chain that is not
            # on RAM or disk -> _ckpt_disk_lookup hits early return None, 0!
            blks = mgr_dk.store_kv_blocks(ids_256[:128], [kd], [vd])
            assert len(blks) == 1
            mgr_dk.release(blks)
            assert blks[0].ref_cnt == 0
            skel_rot = RotatingKVCache(max_size=128, keep=0)
            skel_rot.offset = 128
            skel_kv = KVCache()
            skel_kv.offset = 0
            from gmlx.cache.snapshot import _skeleton_salt

            tags = ("rot:128:0", "kv")
            salt_sk = _skeleton_salt(0, tags, 128)
            sk_key = _apc._sequence_hash(tuple(ids_256[:128]), salt_sk, 128)
            assert disk.save_exact_cache(
                sk_key, tuple(ids_256[:128]), salt_sk, [skel_rot, skel_kv]
            )
            disk.flush()
            w_miss, p_miss = _ckpt_disk_lookup(
                mgr_dk, ids_256, extra_hash=0, min_prefix_tokens=0, layout=tags
            )
            assert w_miss is None and p_miss == 0
            assert blks[0].ref_cnt == 0, "early return None, 0 leaked main block ref_cnt!"
            mgr_dk.clear()
        finally:
            disk.close()

    def test_gemma4_shared_kv_sink_partial_restore_guards_and_batch_edges(
        self, monkeypatch
    ):
        """Verifies Gemma-4 shared_kv_sink unwrapping and audit detach,
        non-canonical restore_dense_kv clipping, pool host guards, and batch
        filter/ingest/retirement edge cases."""
        _need_batch_ops()
        from gmlx._vendor.mlx_vlm.generate.ar import _make_cache
        from gmlx._vendor.mlx_vlm.models.gemma4.config import TextConfig
        from gmlx.cache.apc_manager import GmlxAPCManager
        from gmlx.cache.kv_cache import BatchRotatingKVCache
        from gmlx.cache.paged_kv import (
            PagedBatchKVCache,
            ingest_dense_stack_for_paged_batch,
            mark_explicit_commit,
        )
        from gmlx.cache.paged_sdpa import PagedKVView, paged_attention
        from gmlx.cache.snapshot import retirement_store
        from gmlx.models.gemma4.language import LanguageModel as Gemma4LM
        from gmlx.spec.helpers import (
            _mtp_verify_without_logits,
            _slice_shared_kv_after_reject,
        )

        # 1) Gemma-4 2B/4B (4 layers, 2 KV-shared layers -> len(prompt_cache) == 2 < 4).
        monkeypatch.setenv("GMLX_KV_PAGED_AUDIT", "1")
        mx.random.seed(1710)
        cfg_sh = TextConfig(
            model_type="gemma4_text",
            hidden_size=64,
            num_hidden_layers=4,
            intermediate_size=128,
            num_attention_heads=4,
            head_dim=64,
            global_head_dim=64,
            num_key_value_heads=2,
            num_global_key_value_heads=2,
            vocab_size=64,
            sliding_window=16,
            sliding_window_pattern=2,
            num_kv_shared_layers=2,
            layer_types=[
                "sliding_attention",
                "full_attention",
                "sliding_attention",
                "full_attention",
            ],
            rope_parameters={
                "sliding_attention": {"rope_theta": 10000.0, "rope_type": "default"},
                "full_attention": {"rope_theta": 10000.0, "rope_type": "default"},
            },
        )
        lm_sh = Gemma4LM(cfg_sh)
        for layer in lm_sh.model.layers:
            layer.self_attn.q_norm.weight = mx.full(
                layer.self_attn.q_norm.weight.shape, 0.25
            )
        lm_sh.set_dtype(mx.float16)
        mx.eval(lm_sh.parameters())
        pool_sh = build_page_pool_for_model(
            lm_sh, env={"GMLX_KV_PAGED": "all"}, context_length=512
        )
        assert pool_sh is not None and pool_sh.window_pool is not None
        try:
            # 1a) Batched verify: shared_kv_sink unwraps PagedKVView cleanly!
            bc_sh = _make_cache(lm_sh, [0, 0], kv_pool=pool_sh)
            assert len(bc_sh) == 2
            assert isinstance(bc_sh[0], PagedBatchWindowKVCache)
            assert isinstance(bc_sh[1], PagedBatchKVCache)
            toks_b2 = mx.array([[1, 2, 3, 4], [5, 6, 7, 8]], dtype=mx.int32)
            vres = _mtp_verify_without_logits(lm_sh, toks_b2, bc_sh)
            assert vres is not None and vres.shared_kv_states
            for pair in vres.shared_kv_states.values():
                assert not isinstance(pair[0], PagedKVView)
                assert not isinstance(pair[1], PagedKVView)
            # _slice_shared_kv_after_reject unwraps PagedKVView directly too!
            sliced = _slice_shared_kv_after_reject(
                {"sliding_attention": (PagedKVView(bc_sh[0], "k"), PagedKVView(bc_sh[0], "v"))},
                rejected=1,
            )
            assert not isinstance(sliced["sliding_attention"][0], PagedKVView)
            assert int(sliced["sliding_attention"][0].shape[2]) == 3
            release_prompt_cache(bc_sh)

            # 1b) Single-run verify under audit=1: shared_kv_sink detaches slab
            # views so releasing + draining (NaN-filling) leaves them NaN-free!
            c_b1 = make_prompt_cache(lm_sh, kv_pool=pool_sh)
            assert len(c_b1) == 2
            vres1 = _mtp_verify_without_logits(
                lm_sh, mx.array([[1, 2, 3, 4]], dtype=mx.int32), c_b1
            )
            assert vres1 is not None and vres1.shared_kv_states
            release_prompt_cache(c_b1)
            for p in iter_pools(pool_sh):
                p.drain()  # audit=1 fills freed slabs with NaN!
            for k_arr, v_arr in vres1.shared_kv_states.values():
                mx.eval(k_arr, v_arr)
                assert not bool(mx.any(mx.isnan(k_arr)).item())
                assert not bool(mx.any(mx.isnan(v_arr)).item())
            for p in iter_pools(pool_sh):
                assert p.live_page_count() == 0
                assert p.pool_unclosed_leases == 0
        finally:
            pool_sh.close()

        # 2) Non-canonical partial restore (L < min(offset, W), pad_left > 0)
        # clips [start_pos, valid_start_pos) on update_and_fetch, _read_window_kv,
        # and paged_attention so zero-pad rows are never exposed or attended!
        p_pr = _make_win_pool(num_layers=1, page_size=128, context_length=1024)
        try:
            l_pr = p_pr.create_lease(window_size=513)
            c_pr = PagedWindowKVCache.create(p_pr, l_pr, 0, max_size=513)
            k200, v200 = _rand_kv(1, 2, 200, 64, seed=1711)
            c_pr.restore_dense_kv(k200, v200, offset=1000)
            assert c_pr._dense_fallback is False
            assert l_pr.start_pos == 768 and l_pr.valid_start_pos == 800
            assert c_pr.offset == 1000
            assert int(c_pr.keys.shape[2]) == 200
            k1, v1 = _rand_kv(1, 2, 1, 64, seed=1712)
            kp, vp = c_pr.update_and_fetch(k1, v1)
            assert int(kp.shape[2]) == 201  # zero fabricated pad rows!
            k_ref = mx.concatenate([k200, k1], axis=2)
            v_ref = mx.concatenate([v200, v1], axis=2)
            assert _max_abs_diff(kp, k_ref) == 0.0
            assert _max_abs_diff(vp, v_ref) == 0.0
            # Verify paged_attention also masks/clips [768, 800) completely for
            # both q_len == 1 AND q_len > 1 (even when offset - valid_start_pos >= W)!
            q1, _ = _rand_kv(1, 4, 1, 64, seed=1719)
            out_pa = paged_attention(q1, c_pr, 64**-0.5, mask=None, window=513)
            out_ref = mx.fast.scaled_dot_product_attention(
                q1, k_ref, v_ref, scale=64**-0.5, mask=None
            )
            assert _max_abs_diff(out_pa, out_ref) < 2e-3
            # Check make_mask width matches update_and_fetch ret_len on chunk append!
            m_chunk = c_pr.make_mask(16, window_size=513, return_array=True)
            k16, v16 = _rand_kv(1, 2, 16, 64, seed=1720)
            kp16, vp16 = c_pr.update_and_fetch(k16, v16)
            assert int(m_chunk.shape[-1]) == int(kp16.shape[2]) == 217
            q16, _ = _rand_kv(1, 4, 16, 64, seed=1721)
            out_m16 = mx.fast.scaled_dot_product_attention(
                q16, kp16, vp16, scale=64**-0.5, mask=m_chunk
            )
            mx.eval(out_m16)
            assert out_m16.shape == (1, 4, 16, 64)
            # Non-canonical q_len > 1 crossing offset - valid_start_pos >= W:
            # query 0 still reaches back into pad_left unless has_unmasked_pad catches it!
            l_pr2 = p_pr.create_lease(window_size=512)
            c_pr2 = PagedWindowKVCache.create(p_pr, l_pr2, 0, max_size=512)
            k462, v462 = _rand_kv(1, 2, 462, 64, seed=1722)
            c_pr2.restore_dense_kv(k462, v462, offset=650)
            assert l_pr2.start_pos == 128 and l_pr2.valid_start_pos == 188
            k64, v64 = _rand_kv(1, 2, 64, 64, seed=1723)
            c_pr2.update_and_fetch(k64, v64)
            q64, _ = _rand_kv(1, 4, 64, 64, seed=1724)
            out_pa64 = paged_attention(q64, c_pr2, 64**-0.5, mask="causal", window=512)
            k_ref64 = mx.concatenate([k462, k64], axis=2)
            v_ref64 = mx.concatenate([v462, v64], axis=2)
            from gmlx.cache.kv_cache import create_causal_mask

            m_ref64 = create_causal_mask(64, offset=462, window_size=512)
            out_ref64 = mx.fast.scaled_dot_product_attention(
                q64, k_ref64, v_ref64, scale=64**-0.5, mask=m_ref64
            )
            assert _max_abs_diff(out_pa64, out_ref64) < 2e-3
            release_prompt_cache([c_pr, c_pr2])
            p_pr.drain()
            assert p_pr.live_page_count() == 0
        finally:
            p_pr.close()

        # 3) Host guards on append_leases_layer, make_sdpa_pool_ref,
        # pop_window_front_pages, and trim_lease.
        p_g = _make_win_pool(num_layers=1, page_size=128, context_length=512)
        try:
            lg = p_g.create_lease(window_size=128)
            cg = PagedWindowKVCache.create(p_g, lg, 0, max_size=128)
            k20, v20 = _rand_kv(1, 2, 20, 64, seed=1713)
            cg.update_and_fetch(k20, v20)
            with pytest.raises(ValueError, match="prev_offsets length"):
                p_g.append_leases_layer([lg], 0, [k20, v20], [0, 0])
            with pytest.raises(ValueError, match="exceeds lease capacity"):
                p_g.append_leases_layer([lg], 0, [k20, v20], [-1])
            with pytest.raises(ValueError, match="exceeds lease capacity"):
                p_g.append_leases_layer([lg], 0, [k20, v20], [lg.capacity_rows])
            with pytest.raises(ValueError, match="out of bounds"):
                p_g.make_sdpa_pool_ref([lg], 0, [-1])
            with pytest.raises(ValueError, match="out of bounds"):
                p_g.make_sdpa_pool_ref([lg], 0, [lg.capacity_rows + 1])
            # explicit_commit blocks implicit pop_window_front_pages.
            k260, v260 = _rand_kv(1, 2, 260, 64, seed=1714)
            mark_explicit_commit([cg], True)
            cg.update_and_fetch(k260, v260)
            assert p_g.pop_window_front_pages(lg) == 0
            # trim_lease respects valid_start_pos + window_size floor.
            lg.valid_start_pos = 140
            assert p_g.trim_lease(lg, 200) == 280 - (140 + 128)
            assert lg.offset == 140 + 128
            release_prompt_cache([cg])
            p_g.drain()
            assert p_g.live_page_count() == 0
        finally:
            p_g.close()

        # 4) Mixed paged + dense-fallback truncation on exact retirement,
        # cold BatchRotatingKVCache ingest, filter keeping cold row (_idx >= 0),
        # and dense-fallback > W + W-bounded 4D custom mask.
        p_e = PagePool(
            num_layers=2,
            page_size=128,
            context_length=512,
            budget_bytes=256 * 1024 * 1024,
            pool_kind="dense",
        )
        p_ew = _make_win_pool(num_layers=1, page_size=128, context_length=512)
        mgr_e = GmlxAPCManager(num_blocks=32, block_size=128)
        mgr_e.exact_cache_min_tokens = 4
        mgr_e.kv_pool = p_e
        try:
            # 4a) Mixed paged + dense-fallback plain KV truncated to max_len=24.
            l_m0, l_m1 = p_e.create_lease(), p_e.create_lease()
            c0 = PagedKVCache.create(p_e, l_m0, 0)
            c1 = PagedKVCache.create(p_e, l_m1, 1)
            k40, v40 = _rand_kv(1, 2, 40, 64, seed=1715)
            c0.update_and_fetch(k40, v40)
            c1._switch_lease_to_dense()
            c1.update_and_fetch(k40, v40)
            assert not c0._dense_fallback and c1._dense_fallback
            stored_n = retirement_store(
                mgr_e,
                "exact",
                list(range(1, 41)),
                [c0, c1],
                max_len=24,
            )
            assert stored_n == 24
            warm_e, ml_e = mgr_e.lookup_exact_cache(list(range(1, 25)) + [99])
            assert warm_e is not None and ml_e == 24
            assert int(warm_e[0].offset) == 24
            assert int(warm_e[1].offset) == 24
            release_prompt_cache(warm_e)
            release_prompt_cache([c0, c1])
            mgr_e.clear()

            # 4b) ingest_dense_stack_for_paged_batch on cold empty BatchRotatingKVCache
            # AND mixed populated + empty (offset=0, left_padding=20) BatchRotatingKVCache!
            lw_a = p_ew.create_lease(window_size=16)
            cw_a = PagedWindowKVCache.create(p_ew, lw_a, 0, max_size=16)
            bc_live = PagedBatchWindowKVCache(p_ew, 0, [cw_a], 16)
            cold_rot = BatchRotatingKVCache(16, [0, 4])
            assert cold_rot.keys is None
            ing = ingest_dense_stack_for_paged_batch([bc_live], [cold_rot])
            assert ing is not None and isinstance(ing[0], PagedBatchWindowKVCache)
            assert ing[0]._query_left_pad == [0, 4]
            release_prompt_cache(ing)
            r_pop = RotatingKVCache(max_size=16, keep=0)
            k10, v10 = _rand_kv(1, 2, 10, 64, seed=1725)
            r_pop.update_and_fetch(k10, v10)
            r_empty = RotatingKVCache(max_size=16, keep=0)
            mix_rot = BatchRotatingKVCache.merge([r_pop, r_empty])
            ing_mix = ingest_dense_stack_for_paged_batch([bc_live], [mix_rot])
            assert ing_mix is not None and isinstance(ing_mix[0], PagedBatchWindowKVCache)
            assert ing_mix[0]._query_left_pad == [0, 0]
            assert [int(x) for x in ing_mix[0].offset.tolist()] == [10, 0]
            release_prompt_cache(ing_mix)
            release_prompt_cache([bc_live])

            # 4c) PagedBatchKVCache.filter keeping a cold row resets _idx == 0 (never < 0 or stale > 0).
            l_act, l_cold = p_e.create_lease(), p_e.create_lease()
            r_act = PagedKVCache.create(p_e, l_act, 0)
            r_cold = PagedKVCache.create(p_e, l_cold, 0)
            r_act.update_and_fetch(k40, v40)
            bc_f = PagedBatchKVCache(p_e, 0, [r_act, r_cold], left_padding=[0, 45])
            object.__setattr__(bc_f, "_query_left_pad", [0, 5])
            bc_f.filter([1])
            assert bc_f._idx == 0 and bc_f.empty() is True
            release_prompt_cache([bc_f])

            # 4d) Dense-fallback RotatingKVCache (> W) + W-bounded 4D custom mask.
            lw_m = p_ew.create_lease(window_size=16)
            cw_m = PagedWindowKVCache.create(p_ew, lw_m, 0, max_size=16)
            cw_m._switch_lease_to_dense()
            k15, v15 = _rand_kv(1, 2, 15, 64, seed=1716)
            k4, v4 = _rand_kv(1, 2, 4, 64, seed=1717)
            cw_m.update_and_fetch(k15, v15)
            cw_m.update_and_fetch(k4, v4)
            assert int(cw_m._dense.keys.shape[2]) > 16
            bc_m = PagedBatchWindowKVCache(p_ew, 0, [cw_m], 16)
            q4, _ = _rand_kv(1, 4, 4, 64, seed=1718)
            w_mask = mx.ones((1, 1, 4, 16), dtype=mx.bool_)
            out_m = paged_attention(q4, bc_m, 64**-0.5, mask=w_mask, window=16)
            mx.eval(out_m)
            assert out_m.shape == (1, 4, 4, 64)
            assert not bool(mx.any(mx.isnan(out_m)).item())
            release_prompt_cache([bc_m])

            for p in (p_e, p_ew):
                p.drain()
                assert p.live_page_count() == 0
                assert p.pool_unclosed_leases == 0
        finally:
            p_e.close()
            p_ew.close()

    def test_cold_filter_gemma4_shared_kv_verify_cost_and_hybrid_round2(
        self, monkeypatch
    ):
        """Verifies cold-row filter padding, Gemma-4 shared_kv materialization,
        reverse layer lookup, zero-copy verify cost, dense hybrid round-2
        alignment, and budget peer / shape guards."""
        _need_batch_ops()
        from types import SimpleNamespace

        from gmlx._vendor.mlx_vlm.speculative.drafters.gemma4_assistant.masks import (
            normalize_batched_shared_kv_states,
        )
        from gmlx.cache import page_pool as _pp_mod
        from gmlx.cache.kv_cache import BatchKVCache, BatchRotatingKVCache
        from gmlx.cache.page_pool import PagePool
        from gmlx.cache.paged_kv import (
            PagedBatchKVCache,
            PagedBatchWindowKVCache,
            PagedKVCache,
            PagedWindowKVCache,
            commit_prompt_cache,
        )
        from gmlx.cache.paged_sdpa import PagedKVView
        from gmlx.models.gemma4.language import (
            LanguageModel as Gemma4LM,
            TextConfig as Gemma4TextConfig,
        )
        from gmlx.spec.helpers import (
            _mtp_shared_kv_from_prompt_cache,
            _mtp_verify_target,
            _slice_shared_kv_after_reject,
            _unwrap_shared_kv_pair,
        )
        from gmlx.spec.speculative import owned_server_rounds_batch

        # 1) Cold-row filter preserving _query_left_pad for 1 and 2 cold rows.
        p_cf = PagePool(
            num_layers=1,
            page_size=128,
            context_length=512,
            budget_bytes=16 * 1024 * 1024,
            supports_paged_view=True,
        )
        try:
            k40, v40 = _rand_kv(1, 2, 40, 64, seed=1801)
            k10, v10 = _rand_kv(2, 2, 10, 64, seed=1802)
            # Single cold row [5] after dropping active row (offset=40).
            r_act = PagedKVCache.create(p_cf, p_cf.create_lease(), 0)
            r_c1 = PagedKVCache.create(p_cf, p_cf.create_lease(), 0)
            r_act.update_and_fetch(k40, v40)
            bc1 = PagedBatchKVCache(p_cf, 0, [r_act, r_c1], left_padding=[0, 45])
            object.__setattr__(bc1, "_query_left_pad", [0, 5])
            bc1.filter([1])
            assert bc1._idx == 0
            assert bc1._query_left_pad == [5]
            assert [int(x) for x in bc1.left_padding.tolist()] == [5]
            assert [int(x) for x in bc1.offset.tolist()] == [-5]
            bc1.update_and_fetch(k10[:1], v10[:1])
            assert int(bc1.rows[0].offset) == 5
            assert bc1._idx == 10
            assert [int(x) for x in bc1.left_padding.tolist()] == [5]
            assert [int(x) for x in bc1.offset.tolist()] == [5]
            got_k1 = bc1.rows[0].keys
            assert got_k1 is not None
            mx.eval(got_k1)
            assert mx.allclose(got_k1, k10[:1, :, 5:, :], atol=1e-3, rtol=1e-3)
            release_prompt_cache([bc1])

            # Two cold rows [5, 8] after dropping active row (offset=40).
            r_act2 = PagedKVCache.create(p_cf, p_cf.create_lease(), 0)
            r_c2a = PagedKVCache.create(p_cf, p_cf.create_lease(), 0)
            r_c2b = PagedKVCache.create(p_cf, p_cf.create_lease(), 0)
            r_act2.update_and_fetch(k40, v40)
            bc2 = PagedBatchKVCache(
                p_cf, 0, [r_act2, r_c2a, r_c2b], left_padding=[0, 45, 48]
            )
            object.__setattr__(bc2, "_query_left_pad", [0, 5, 8])
            bc2.filter([1, 2])
            assert bc2._idx == 0
            assert bc2._query_left_pad == [5, 8]
            assert [int(x) for x in bc2.left_padding.tolist()] == [5, 8]
            assert [int(x) for x in bc2.offset.tolist()] == [-5, -8]
            bc2.update_and_fetch(k10, v10)
            assert [int(r.offset) for r in bc2.rows] == [5, 2]
            assert bc2._idx == 10
            assert [int(x) for x in bc2.offset.tolist()] == [5, 2]
            rk_a, rk_b = bc2.rows[0].keys, bc2.rows[1].keys
            assert rk_a is not None and rk_b is not None
            mx.eval(rk_a, rk_b)
            assert mx.allclose(rk_a, k10[0:1, :, 5:, :], atol=1e-3, rtol=1e-3)
            assert mx.allclose(rk_b, k10[1:2, :, 8:, :], atol=1e-3, rtol=1e-3)
            release_prompt_cache([bc2])
            p_cf.drain()
            assert p_cf.live_page_count() == 0
        finally:
            p_cf.close()

        # 2, 3, 4) Gemma4 return_shared_kv unwraps PagedKVView, reverse walk
        # reads only winning 2 layers, and need_shared_kv=False skips copies.
        cfg = Gemma4TextConfig(
            model_type="gemma4_text",
            hidden_size=128,
            num_hidden_layers=8,
            intermediate_size=256,
            num_attention_heads=2,
            num_key_value_heads=2,
            num_global_key_value_heads=2,
            head_dim=64,
            global_head_dim=64,
            vocab_size=64,
            sliding_window=16,
            layer_types=[
                "sliding_attention",
                "sliding_attention",
                "full_attention",
                "sliding_attention",
                "sliding_attention",
                "full_attention",
                "sliding_attention",
                "full_attention",
            ],
            num_kv_shared_layers=2,
            hidden_size_per_layer_input=0,
            rope_parameters={
                "sliding_attention": {"rope_theta": 10000.0, "rope_type": "default"},
                "full_attention": {"rope_theta": 10000.0, "rope_type": "default"},
            },
        )
        lm = Gemma4LM(cfg)
        lm.set_dtype(mx.float16)
        mx.eval(lm.parameters())

        pool_g = build_page_pool_for_model(
            lm,
            env={"GMLX_KV_PAGED": "all"},
            context_length=512,
        )
        assert pool_g is not None and pool_g.window_pool is not None
        try:
            # 2a) return_shared_kv=True on B=2 PagedBatch + PagedBatchWindow.
            rows_b = [
                make_prompt_cache(lm, kv_pool=pool_g),
                make_prompt_cache(lm, kv_pool=pool_g),
            ]
            # Merge into B=2 paged batch (6 cache layers for E2B/E4B shared-KV).
            batch_c = [
                type(rows_b[0][li]).merge([rows_b[0][li], rows_b[1][li]])
                for li in range(len(rows_b[0]))
            ]
            assert len(batch_c) == 6
            assert isinstance(batch_c[0], PagedBatchWindowKVCache)
            assert isinstance(batch_c[2], PagedBatchKVCache)
            inp_b = mx.array([[1, 2, 3, 4], [5, 6, 7, 8]], dtype=mx.int32)
            out_b = lm(inp_b, cache=batch_c, return_shared_kv=True)
            assert out_b.shared_kv_states is not None
            assert set(out_b.shared_kv_states.keys()) == {
                "sliding_attention",
                "full_attention",
            }
            for lt, (sk, sv) in out_b.shared_kv_states.items():
                assert not isinstance(sk, PagedKVView) and not hasattr(sk, "materialize")
                assert not isinstance(sv, PagedKVView) and not hasattr(sv, "materialize")
                mx.eval(sk, sv)
                assert sk.shape[0] == 2 and sk.shape[2] == 4
                # Indexing must succeed (raw PagedKVView raises RuntimeError).
                _ = sk[..., :2, :]
            commit_prompt_cache(batch_c)

            # 3) _mtp_shared_kv_from_prompt_cache reverse walk touches only 2 layers.
            mat_calls: list[int] = []
            for li, c in enumerate(batch_c):
                orig_mat = c._materialize_padded_kv

                def _spy(
                    *args, _li=li, _orig=orig_mat, **kwargs
                ):
                    mat_calls.append(_li)
                    return _orig(*args, **kwargs)

                object.__setattr__(c, "_materialize_padded_kv", _spy)
            reread = _mtp_shared_kv_from_prompt_cache(
                lm, batch_c, prefix_align_paged_batch=True
            )
            assert set(reread.keys()) == {"sliding_attention", "full_attention"}
            assert sorted(mat_calls) == [4, 5], f"expected only layers [4, 5], got {mat_calls}"

            # 4) _mtp_verify_target(..., need_shared_kv=False) does 0 copies /
            # 0 materializations on both B=2 and B=1 paged E2B/E4B.
            mat_calls.clear()
            owned_copy_calls = [0]
            orig_oc = _pp_mod.owned_copy

            def _spy_oc(arr):
                owned_copy_calls[0] += 1
                return orig_oc(arr)

            monkeypatch.setattr(_pp_mod, "owned_copy", _spy_oc)
            v_in = mx.array([[9, 10], [11, 12]], dtype=mx.int32)
            vres = _mtp_verify_target(
                lm,
                v_in,
                batch_c,
                lambda x: mx.argmax(x, axis=-1),
                sample_target_tokens=True,
                need_shared_kv=False,
            )
            mx.eval(vres.hidden)
            assert vres.shared_kv_states == {}
            assert mat_calls == [], f"unexpected verify materializations: {mat_calls}"
            assert owned_copy_calls[0] == 0

            # Also verify B=1 single-run paged E2B/E4B skips owned_copy on verify.
            c_b1 = make_prompt_cache(lm, kv_pool=pool_g)
            lm(mx.array([[1, 2, 3, 4]], dtype=mx.int32), cache=c_b1)
            owned_copy_calls[0] = 0
            vres1 = _mtp_verify_target(
                lm,
                mx.array([[5, 6]], dtype=mx.int32),
                c_b1,
                lambda x: mx.argmax(x, axis=-1),
                sample_target_tokens=True,
                need_shared_kv=False,
            )
            mx.eval(vres1.hidden)
            assert vres1.shared_kv_states == {}
            assert owned_copy_calls[0] == 0
            release_prompt_cache(c_b1)
            release_prompt_cache(batch_c)
            for p in (pool_g, pool_g.window_pool):
                p.drain()
                assert p.live_page_count() == 0
        finally:
            pool_g.window_pool.close()
            pool_g.close()

        # 5) Dense hybrid Gemma-4 batch (prompts 200 and 40, window 16) keeps
        # shorter row's full-attention K/V unpadded across rounds 2 and 3.
        seen_drafter_calls: list[dict] = []

        class _SpyGemmaDrafter:
            uses_shared_kv = True
            requires_uniform_batch_acceptance = True
            prefer_requested_block_size = True
            block_size = 2
            config = SimpleNamespace(block_size=2)

            def __init__(self):
                self.accept_lens: list[float] = []
                self.speculative_rounds = 0
                self.speculative_accepted = 0.0
                self.speculative_drafted = 0

            def reset(self, *args, **kwargs):
                pass

            def set_shared_kv(
                self, shared_kv, kv_offset, *, position=None, kv_valid_len=None,
                left_padding=None,
            ):
                fk, _ = shared_kv["full_attention"]
                mx.eval(fk)
                pos_l = (
                    [int(x) for x in position.tolist()]
                    if isinstance(position, mx.array)
                    else [int(position)]
                )
                seen_drafter_calls.append(
                    {
                        "pos": pos_l,
                        "lp": left_padding,
                        "row1_k": mx.array(fk[1]),
                    }
                )

            def draft_block(
                self, bonus, hidden, prompt_cache, bs, sampler, token_dtype=mx.int32, *a, **kw
            ):
                b_n = int(bonus.shape[0])
                return mx.ones((b_n, max(1, int(bs) - 1)), dtype=token_dtype)

            def filter_batch(self, keep):
                pass

        # Build dense hybrid batch cache: 200 tokens on row 0, 40 on row 1.
        dense_c = []
        for lt in cfg.layer_types[: lm.model.first_kv_shared_layer_idx]:
            if lt == "full_attention":
                dense_c.append(BatchKVCache([0, 160]))
            else:
                dense_c.append(BatchRotatingKVCache(16, [0, 160]))
        p_long = [int(i % 50 + 1) for i in range(200)]
        p_short = [int((i * 3 + 7) % 50 + 1) for i in range(40)]
        p_batch = mx.array([p_long, [0] * 160 + p_short], dtype=mx.int32)
        out_p = lm(p_batch, cache=dense_c, return_hidden=True, return_shared_kv=True)
        mx.eval(out_p.logits)
        batch_r1_ref = mx.array(dense_c[5].keys[1, :, 160:200, :])
        # Reference solo forward for row 1 so we know its exact real full-attn KV.
        solo_c = lm.make_cache()
        lm(mx.array([p_short], dtype=mx.int32), cache=solo_c)
        ref_full_k = solo_c[5].keys[0, :, :40, :]  # shape [H, 40, D]
        mx.eval(batch_r1_ref, ref_full_k)

        drafter_spy = _SpyGemmaDrafter()
        wrapper = SimpleNamespace(language_model=lm)
        first_b = mx.argmax(out_p.logits[:, -1, :], axis=-1)
        gen_rounds = owned_server_rounds_batch(
            wrapper,
            drafter_spy,
            dense_c,
            out_p.hidden_states[-1][:, -1:, :],
            first_bonus=first_b,
            max_tokens=4,
            sampler=None,
            shared_kv_states=out_p.shared_kv_states,
            prompt_tokens=p_batch,
        )
        for _ in range(4):
            try:
                next(gen_rounds)
            except StopIteration:
                break
        gen_rounds.close()
        assert len(seen_drafter_calls) >= 3
        for r_idx, call in enumerate(seen_drafter_calls):
            assert call["lp"] is None
            # Row 1 position starts at 39 (kv_valid_len - 1 for 40 tokens) and grows.
            assert call["pos"][1] >= 39
            # Row 1's first 40 full-attention K positions must match row 1's
            # real unpadded prefill K (exact match to batch prefill and close
            # to solo prefill, never left-padding zeros on round 2+).
            got_r1_40 = call["row1_k"][:, :40, :]
            mx.eval(got_r1_40)
            assert bool(mx.array_equal(got_r1_40, batch_r1_ref).item()), (
                f"round {r_idx}: shorter row full-attn K mismatch (left-pad leak)"
            )
            assert bool(mx.allclose(got_r1_40, ref_full_k, atol=5e-2, rtol=5e-2).item())

        # 6) _unwrap_shared_kv_pair right-aligned slicing on mixed-depth B=2.
        p_uw = PagePool(
            num_layers=1,
            page_size=128,
            context_length=512,
            budget_bytes=16 * 1024 * 1024,
            supports_paged_view=True,
        )
        try:
            r0 = PagedKVCache.create(p_uw, p_uw.create_lease(), 0)
            r1 = PagedKVCache.create(p_uw, p_uw.create_lease(), 0)
            # Tag each token position t with scalar value (t + 1) so any off-by-one
            # or double-roll is immediately obvious.
            k23 = mx.broadcast_to(
                mx.arange(1, 24, dtype=mx.float16)[None, None, :, None],
                (1, 2, 23, 64),
            )
            k13 = mx.broadcast_to(
                mx.arange(101, 114, dtype=mx.float16)[None, None, :, None],
                (1, 2, 13, 64),
            )
            r0.update_and_fetch(k23, k23)
            r1.update_and_fetch(k13, k13)
            bc_uw = PagedBatchKVCache.merge([r0, r1])
            view_pair = (PagedKVView(bc_uw, "k"), PagedKVView(bc_uw, "v"))
            uk, uv = _unwrap_shared_kv_pair(view_pair)
            mx.eval(uk, uv)
            # Right-aligned: row 1 sits at [10:23] with left_padding=10.
            assert float(uk[1, 0, 0, 0].item()) == 0.0
            assert float(uk[1, 0, 10, 0].item()) == 101.0
            assert float(uk[1, 0, 22, 0].item()) == 113.0
            sliced = _slice_shared_kv_after_reject(
                {"full_attention": view_pair},
                rejected=2,
                already_rolled_back=False,
            )
            sk_s, _ = sliced["full_attention"]
            mx.eval(sk_s)
            assert sk_s.shape[2] == 21
            # Both rows lost their 2 trailing rejected tokens (22,23 and 112,113).
            assert float(sk_s[0, 0, 20, 0].item()) == 21.0
            assert float(sk_s[1, 0, 20, 0].item()) == 111.0
            # Normalizing once with left_padding=[0, 10] aligns row 1 cleanly to [0:11].
            normed = normalize_batched_shared_kv_states(
                sliced,
                kv_valid_len=mx.array([21, 11], dtype=mx.int32),
                left_padding=bc_uw.left_padding,
            )
            nk, _ = normed["full_attention"]
            mx.eval(nk)
            assert float(nk[1, 0, 0, 0].item()) == 101.0
            assert float(nk[1, 0, 10, 0].item()) == 111.0
            assert float(nk[1, 0, 11, 0].item()) == 0.0
            release_prompt_cache([bc_uw])
            p_uw.drain()
            assert p_uw.live_page_count() == 0
        finally:
            p_uw.close()

        # 7) Edge guards: attach_budget_peer override reconciliation, keep != 0
        # rejection in prefix_cache_restore, and post-wrap PagedKVView.shape.
        pa = PagePool(
            num_layers=1,
            page_size=128,
            context_length=512,
            budget_bytes=16 * 1024 * 1024,
            supports_paged_view=True,
        )
        pb = PagePool(
            num_layers=1,
            page_size=128,
            context_length=512,
            budget_bytes=16 * 1024 * 1024,
            supports_paged_view=True,
        )
        try:
            pa._budget_bytes_override = 16 * 1024 * 1024
            pb._budget_bytes_override = 8 * 1024 * 1024
            pa.attach_budget_peer(pb)
            assert pa._budget_bytes_override == 8 * 1024 * 1024
            assert pb._budget_bytes_override == 8 * 1024 * 1024
        finally:
            pa.close()
            pb.close()

        pw = _make_win_pool(num_layers=1, page_size=128, context_length=512)
        try:
            cw = PagedWindowKVCache.create(pw, pw.create_lease(window_size=16), 0, max_size=16)
            k_snap, v_snap = _rand_kv(1, 2, 16, 64, seed=1809)
            with pytest.raises(ValueError, match="keep=2"):
                cw.prefix_cache_restore(
                    {"state": (k_snap, v_snap), "meta_state": (2, 16, 20, 4)}
                )
            # Post-wrap verify width n=4 on window cache: update_and_fetch sets
            # _last_step_len natively so shape[2] == min(offset, w + 4 - 1) == 19.
            k20, v20 = _rand_kv(1, 2, 20, 64, seed=1810)
            k4, v4 = _rand_kv(1, 2, 4, 64, seed=1811)
            cw.update_and_fetch(k20, v20)
            cw.update_and_fetch(k4, v4)
            vw = PagedKVView(cw, "k")
            assert vw.shape == (1, 2, 19, 64)
            release_prompt_cache([cw])
            pw.drain()
            assert pw.live_page_count() == 0
        finally:
            pw.close()

        # 8) All-cold PagedBatch chunk with return_shared_kv=True must not pass
        # (None, None) to mx.async_eval, and mid-verify OOM fallback in
        # owned_server_rounds_batch still re-reads valid shared_kv.
        pool_e8 = build_page_pool_for_model(
            lm, env={"GMLX_KV_PAGED": "all"}, context_length=512
        )
        assert pool_e8 is not None and pool_e8.window_pool is not None
        try:
            cold_rows = [make_prompt_cache(lm, kv_pool=pool_e8)]
            cold_bc = [
                PagedBatchWindowKVCache(pool_e8.window_pool, c.layer_idx, [c], 16, left_padding=[5])
                if isinstance(c, PagedWindowKVCache)
                else PagedBatchKVCache(pool_e8, c.layer_idx, [c], left_padding=[5])
                for c in cold_rows[0]
            ]
            out_cold = lm(
                mx.array([[0, 0, 0]], dtype=mx.int32),
                cache=cold_bc,
                return_shared_kv=True,
            )
            assert out_cold.shared_kv_states == {}
            release_prompt_cache(cold_bc)

            # Mid-verify OOM fallback on B=1 paged cache crossing W=16:
            # verify runs with need_shared_kv=False, cache flips to dense during
            # verify, and round 2 drafter still receives finite valid KV.
            prompt_18 = mx.array([list(range(1, 19))], dtype=mx.int32)
            c_oom = make_prompt_cache(lm, kv_pool=pool_e8)
            bc_oom = [
                type(c).merge([c]) for c in c_oom
            ]
            out_o = lm(
                prompt_18,
                cache=bc_oom,
                return_hidden=True,
                return_shared_kv=True,
            )
            mx.eval(out_o.logits)
            orig_upd0 = bc_oom[0].update_and_fetch
            flipped = [False]

            def _oom_on_verify(k, v):
                out_kv = orig_upd0(k, v)
                if not flipped[0]:
                    flipped[0] = True
                    for layer_c in bc_oom:
                        for row_c in layer_c.rows:
                            if not row_c._dense_fallback:
                                row_c._switch_lease_to_dense()
                return out_kv

            object.__setattr__(bc_oom[0], "update_and_fetch", _oom_on_verify)
            seen_oom: list[dict] = []

            class _OomSpyDrafter(_SpyGemmaDrafter):
                def set_shared_kv(
                    self, shared_kv, kv_offset, *, position=None,
                    kv_valid_len=None, left_padding=None,
                ):
                    assert "full_attention" in shared_kv
                    assert "sliding_attention" in shared_kv
                    for name, pair in shared_kv.items():
                        k_s, v_s = pair
                        mx.eval(k_s, v_s)
                        assert bool(mx.all(mx.isfinite(k_s)).item()), name
                        assert bool(mx.all(mx.isfinite(v_s)).item()), name
                        assert int(k_s.shape[2]) > 0
                    seen_oom.append(dict(shared_kv))

            gen_oom = owned_server_rounds_batch(
                wrapper,
                _OomSpyDrafter(),
                bc_oom,
                out_o.hidden_states[-1][:, -1:, :],
                first_bonus=mx.argmax(out_o.logits[:, -1, :], axis=-1),
                max_tokens=3,
                sampler=None,
                shared_kv_states=out_o.shared_kv_states,
                prompt_tokens=prompt_18,
            )
            for _ in range(3):
                try:
                    next(gen_oom)
                except StopIteration:
                    break
            gen_oom.close()
            assert flipped[0] is True
            assert len(seen_oom) >= 2
            # Sliding shared KV remains capped near W=16 while full KV grows past 18.
            last_full_k, _ = seen_oom[-1]["full_attention"]
            last_slid_k, _ = seen_oom[-1]["sliding_attention"]
            assert int(last_full_k.shape[2]) >= 18
            assert 1 <= int(last_slid_k.shape[2]) <= 18
            release_prompt_cache(bc_oom)
            for p in (pool_e8, pool_e8.window_pool):
                p.drain()
                assert p.live_page_count() == 0
        finally:
            pool_e8.window_pool.close()
            pool_e8.close()


class TestPagedWindowEdgeContractsAndAccounting:
    """End-to-end regressions for paged window contracts, speculative evals,
    pool budget/drain/reclaim accounting, and APC persistence/lease hygiene."""

    def test_window_constructor_fallback_rotation_buffered_rollback_and_right_pad(self):
        """0-arg PagedWindowKVCache returns RotatingKVCache; dense fallback keys
        do not double-rotate; explicit_commit OOM fallback uses
        BufferedRotatingKVCache and rolls back past W; right-padded chunks
        crossing _valid_ends never overwrite valid tokens and finalize tracks
        actual trim return counts."""
        _need_batch_ops()
        from gmlx._vendor.mlx_vlm import apc as _apc
        from gmlx._vendor.mlx_vlm.apc_adapters import (
            Capability,
            apc_block_eligible,
            resolve_capability,
        )
        from gmlx.cache.kv_append import _RING_OWN, release_ring
        from gmlx.cache.kv_cache import BatchRotatingKVCache, BufferedRotatingKVCache
        from gmlx.cache.paged_kv import (
            ingest_dense_stack_for_paged_batch,
            mark_explicit_commit,
        )
        from gmlx.cache.paged_sdpa import PagedKVView, _slice_custom_row_mask
        from gmlx.cache.snapshot import extracts_rows, rotating_canonical_window

        # 1) 0-arg construction returns initialized RotatingKVCache.
        empty_r = PagedWindowKVCache()
        assert type(empty_r) is RotatingKVCache
        assert empty_r.offset == 0 and empty_r.keys is None

        pool = _make_win_pool(num_layers=1, page_size=128, context_length=1024)
        try:
            # 2) Capability & single-row classification guards.
            l0 = pool.create_lease(window_size=64)
            pw = PagedWindowKVCache.create(pool, l0, 0, max_size=64)
            assert resolve_capability(pw) == Capability.WINDOWED
            assert apc_block_eligible(pw) is False
            assert _apc._prompt_cache_is_batch_shaped([KVCache(), pw]) is False
            assert extracts_rows([KVCache(), pw]) is False
            bc_w = PagedBatchWindowKVCache(pool, 0, [pw], 64)
            assert resolve_capability(bc_w) == Capability.WINDOWED
            assert apc_block_eligible(bc_w) is False
            release_prompt_cache([bc_w])

            # 3) explicit_commit OOM fallback uses BufferedRotatingKVCache and
            # rolls back past W without losing tokens or double-rotating keys.
            w = 16
            l1 = pool.create_lease(window_size=w)
            pw1 = PagedWindowKVCache.create(pool, l1, 0, max_size=w)
            mark_explicit_commit([pw1], True)
            k24, v24 = _rand_kv(1, 2, 24, 64, seed=2101)
            pw1.update_and_fetch(k24, v24)
            mx.eval(*pw1.pool_eval_arrays())
            pw1.commit()
            k4, v4 = _rand_kv(1, 2, 4, 64, seed=2102)
            pw1.update_and_fetch(k4, v4)
            pw1._switch_lease_to_dense()
            assert isinstance(pw1._dense, BufferedRotatingKVCache)
            assert pw1.trim(3) == 3
            assert pw1.offset == 25
            # Canonical window after rollback matches tokens [9..25).
            expected_k = mx.concatenate([k24[:, :, 9:24, :], k4[:, :, :1, :]], axis=2)
            canon = rotating_canonical_window(pw1)
            assert canon is not None
            assert _max_abs_diff(canon[0], expected_k) == 0.0
            # BatchRotatingKVCache.merge on dense-fallback PagedWindowKVCache
            # matches expected_k without double rotation.
            merged = BatchRotatingKVCache.merge([pw1])
            merged._temporal_order()
            assert _max_abs_diff(merged.keys[..., -w:, :], expected_k) == 0.0
            # release_ring cleans up _dense entry from _RING_OWN.
            _RING_OWN[pw1._dense] = object()
            release_ring(pw1)
            assert pw1._dense not in _RING_OWN
            release_prompt_cache([pw1])

            # 4) Non-canonical restore_dense_kv: _idx, size(), and PagedKVView.shape
            # subtract valid_start_pos, and _slice_custom_row_mask slices trailing.
            l2 = pool.create_lease(window_size=64)
            pw2 = PagedWindowKVCache.create(pool, l2, 0, max_size=64)
            kp, vp = _rand_kv(1, 2, 20, 64, seed=2103)
            pw2.restore_dense_kv(kp, vp, offset=150)
            assert pw2.size() == 20
            assert pw2._idx == 20
            assert PagedKVView(pw2, "k").shape == (1, 2, 20, 64)
            full_mask = mx.arange(12, dtype=mx.float16).reshape(1, 1, 2, 6)
            sl = _slice_custom_row_mask(full_mask, 0, 0, 2, 4, 4, 2, 6)
            assert sl.shape == (1, 1, 2, 4)
            assert mx.array_equal(sl, full_mask[..., 2:6])
            release_prompt_cache([pw2])

            # 5) Right-padded chunk crossing _valid_ends never overwrites valid
            # window tokens and finalize() keeps row offsets exact.
            w_rp = 16
            ls_rp = [pool.create_lease(window_size=w_rp) for _ in range(2)]
            rs_rp = [PagedWindowKVCache.create(pool, ls, 0, max_size=w_rp) for ls in ls_rp]
            bc_rp = PagedBatchWindowKVCache(pool, 0, rs_rp, w_rp)
            bc_rp.prepare(lengths=[14, 24], right_padding=[10, 0])
            k_rp, v_rp = _rand_kv(2, 2, 24, 64, seed=2104)
            # Chunk 1: 12 tokens (both rows valid), Chunk 2: 12 tokens (row 0 has 2 valid + 10 pad).
            bc_rp.update_and_fetch(k_rp[:, :, :12, :], v_rp[:, :, :12, :])
            bc_rp.update_and_fetch(k_rp[:, :, 12:24, :], v_rp[:, :, 12:24, :])
            bc_rp.finalize()
            assert rs_rp[0].offset == 14 and rs_rp[1].offset == 24
            assert _max_abs_diff(rs_rp[0].keys, k_rp[0:1, :, :14, :]) == 0.0
            assert _max_abs_diff(rs_rp[1].keys, k_rp[1:2, :, 8:24, :]) == 0.0
            # to_dense_batch preserves clean BatchRotatingKVCache attributes.
            dense_b = bc_rp.to_dense_batch()
            assert type(dense_b) is BatchRotatingKVCache
            assert not hasattr(dense_b, "_row_ends")
            assert not hasattr(dense_b, "_right_padding")
            # 6) Mixed warm + cold ingest_dense_stack_for_paged_batch preserves
            # cold row's query left-padding.
            dr = BatchRotatingKVCache(max_size=w_rp, left_padding=[0, 5])
            dr.update_and_fetch(*_rand_kv(2, 2, 10, 64, seed=2105))
            # Simulate warm row 0 (offset=10) + cold row 1 (offset=-3, lp=13).
            dr.offset = mx.array([10, -3], dtype=mx.int32)
            dr.left_padding = mx.array([0, 13], dtype=mx.int32)
            ing = ingest_dense_stack_for_paged_batch([bc_rp], [dr])
            assert ing is not None and isinstance(ing[0], PagedBatchWindowKVCache)
            assert ing[0]._query_left_pad == [0, 3]
            assert ing[0]._pads == [0, 13]
            release_prompt_cache(ing)
            release_prompt_cache([bc_rp])

            pool.drain()
            assert pool.live_page_count() == 0
            assert pool.pool_unclosed_leases == 0
        finally:
            pool.close()

    def test_eval_no_materialize_single_survivor_prepare_commit_and_fast_paths(
        self, monkeypatch
    ):
        """cache_states never invokes @property state on paged caches; drained
        B=1 survivor uses zero-copy state; prepare_paged_capacity admits pending
        spans and falls back on table overflow; committed_offset pops expired
        pages without committing unverified tails; Gemma-4 _kept_masks preserves
        paged mask registration; MuseGlimmer/window_sdpa/prefill_decay handle
        single-run and dense-fallback window caches."""
        _need_batch_ops()
        from gmlx._vendor.mlx_vlm.generate.ar import (
            GenerationBatch,
            SpeculativeGenerationBatch,
        )
        from gmlx._vendor.mlx_vlm.models.diffusion_gemma.language import (
            _cache_state as _dg_cache_state,
        )
        from gmlx._vendor.mlx_vlm.models.gemma4.config import TextConfig as G4Config
        from gmlx._vendor.mlx_vlm.speculative.cache_state import (
            start_speculative_cache,
        )
        from gmlx.cache.paged_kv import (
            PagedBatchKVCache,
            commit_prompt_cache,
            mark_explicit_commit,
            prepare_paged_capacity,
        )
        from gmlx.cache.paged_sdpa import is_registered_paged_mask, register_paged_mask
        from gmlx.cache.window_sdpa import _cache_in_order
        from gmlx.gen.prefill_decay import fused_attention_profile
        from gmlx.models.gemma4.language import Gemma4TextModel
        from gmlx.spec.helpers import _mtp_shared_kv_from_prompt_cache

        p_dense = PagePool(
            num_layers=1,
            page_size=128,
            context_length=256,
            budget_bytes=16 * 1024 * 1024,
            pool_kind="dense",
        )
        p_win = _make_win_pool(num_layers=1, page_size=128, context_length=512)
        try:
            # 1) cache_states never calls _materialize_padded_kv.
            ld = p_dense.create_lease()
            cd = PagedKVCache.create(p_dense, ld, 0)
            lw = p_win.create_lease(window_size=128)
            cw = PagedWindowKVCache.create(p_win, lw, 0, max_size=128)
            k64, v64 = _rand_kv(1, 2, 64, 64, seed=2201)
            cd.update_and_fetch(k64, v64)
            cw.update_and_fetch(k64, v64)
            bc_d = PagedBatchKVCache(p_dense, 0, [cd])
            bc_w = PagedBatchWindowKVCache(p_win, 0, [cw], 128)
            mat_calls = [0]
            orig_d = bc_d._materialize_padded_kv
            orig_w = bc_w._materialize_padded_kv

            def _boom_d(*a, **kw):
                mat_calls[0] += 1
                return orig_d(*a, **kw)

            def _boom_w(*a, **kw):
                mat_calls[0] += 1
                return orig_w(*a, **kw)

            monkeypatch.setattr(bc_d, "_materialize_padded_kv", _boom_d)
            monkeypatch.setattr(bc_w, "_materialize_padded_kv", _boom_w)
            gb = types.SimpleNamespace(prompt_cache=[bc_d, bc_w, cd, cw])
            st1 = GenerationBatch.cache_states(gb)
            st2 = SpeculativeGenerationBatch.cache_states(gb)
            assert st1 and st2 and mat_calls[0] == 0
            assert cd.is_pooled is True and cw.is_pooled is True
            assert len(cd.lazy_arrays()) > 0 and len(cw.lazy_arrays()) > 0

            # 2) Single-survivor _mtp_shared_kv_from_prompt_cache avoids _materialize_padded_kv.
            stub_lm = types.SimpleNamespace(
                model=types.SimpleNamespace(
                    layers=[
                        types.SimpleNamespace(layer_type="full_attention"),
                        types.SimpleNamespace(layer_type="sliding_attention"),
                    ]
                )
            )
            skv = _mtp_shared_kv_from_prompt_cache(stub_lm, [bc_d, bc_w])
            assert "full_attention" in skv and "sliding_attention" in skv
            assert mat_calls[0] == 0

            # 3) diffusion_gemma _cache_state unwraps 4-tuple batch state cleanly.
            st_pair = _dg_cache_state(types.SimpleNamespace(keys=k64, state=(k64, v64, mx.array([64]), mx.array([0]))))
            assert st_pair is not None and len(st_pair) == 2

            # 4) start_speculative_cache skips _RotatingCacheTransaction on paged window caches.
            tx = start_speculative_cache([cw], 4)
            assert not tx._rotating
            tx.abort()

            # 5) prepare_paged_capacity admits pending spans before snapshot_cursor
            # and falls back to dense cleanly on max_pages_per_row overflow.
            sp = p_dense.capture_span(ld, 64, retire=False)
            assert sp is not None
            ld2 = p_dense.create_lease()
            cd2 = PagedKVCache.create(p_dense, ld2, 0)
            cd2.set_pending_span(sp, 64)
            assert not ld2.admitted
            prepare_paged_capacity([cd2], 16)
            assert ld2.admitted is True and cd2.offset == 64
            # Overflow context_length=256 via prepare_paged_capacity -> dense fallback.
            prepare_paged_capacity([cd2], 256)
            assert cd2._dense_fallback is True and cd2.offset == 64
            sp.release()
            release_prompt_cache([cd2])

            # 6) commit_prompt_cache(committed_offset=...) pops expired front
            # window pages without committing the unverified speculative tail.
            mark_explicit_commit([cw], True)
            k200, v200 = _rand_kv(1, 2, 200, 64, seed=2202)
            cw.update_and_fetch(k200, v200)
            # offset=264, commit only up to 256 (leaving 8 tokens speculative).
            commit_prompt_cache([cw], committed_offset=256)
            assert lw.committed == 256
            assert lw.dropped_pages == 1
            assert cw.offset == 264

            # 7) Gemma-4 _kept_masks preserves register_paged_mask on slices.
            g4_cfg = G4Config(
                model_type="gemma4_text",
                hidden_size=32,
                num_hidden_layers=3,
                intermediate_size=64,
                num_attention_heads=2,
                head_dim=16,
                global_head_dim=16,
                num_key_value_heads=1,
                num_global_key_value_heads=1,
                vocab_size=32,
                sliding_window=16,
                sliding_window_pattern=2,
                num_kv_shared_layers=1,
                layer_types=[
                    "sliding_attention",
                    "full_attention",
                    "full_attention",
                ],
            )
            g4_m = Gemma4TextModel(g4_cfg)
            raw_m = mx.zeros((1, 1, 8, 16), dtype=mx.float16)
            register_paged_mask(raw_m)
            kept = g4_m._kept_masks([raw_m, raw_m, raw_m], trim=2, keep_last=2)
            assert kept[2].shape == (1, 1, 2, 16)
            assert is_registered_paged_mask(kept[2]) is True

            # 8) window_sdpa._cache_in_order & prefill_decay.fused_attention_profile
            # keep working after dense fallback on PagedWindowKVCache.
            assert _cache_in_order(cw) is True
            cw._switch_lease_to_dense()
            assert cw._dense_fallback is True
            assert _cache_in_order(cw) is True
            stub_m = types.SimpleNamespace(
                args=types.SimpleNamespace(num_attention_heads=4, head_dim=128)
            )
            if mx.default_device().type == mx.DeviceType.gpu:
                assert fused_attention_profile(stub_m, [cw]) is not None

            release_prompt_cache([bc_d, bc_w])
            p_dense.drain()
            p_win.drain()
            assert p_dense.live_page_count() == 0
            assert p_win.live_page_count() == 0
        finally:
            p_dense.close()
            p_win.close()

    def test_pool_budget_drain_separation_weak_holders_reclaim_and_metrics(
        self, monkeypatch
    ):
        """idle_budget_bytes adds back combined_slab_bytes; enforce_idle_budget
        Step 3a evicts only the excess (never wipes whole extent on 1-page
        overshoot); drain() is mechanical and drain_releases() skips GPU syncs;
        _holders weakref detects leaked mapped leases; trim_lease clamps
        committed; reclaim_non_evicting compacts already-droppable extents;
        cover_admission_shortfall/check_cache_copy/owners_view/admit_bytes
        account accurately."""
        import gc
        import threading

        _need_batch_ops()
        from gmlx.cache.apc_manager import GmlxAPCManager
        from gmlx.cache.page_pool import PagePoolOutOfMemoryError
        from gmlx.memory import owners as _owners
        from gmlx.memory import policy as _policy
        from gmlx.memory import reclaim as _reclaim
        from gmlx.serve.tick_guard import is_memory_error

        # 1) idle_budget_bytes adds back combined_slab_bytes().
        p_bud = PagePool(
            num_layers=1,
            page_size=128,
            context_length=1024,
            pool_kind="dense",
        )
        try:
            l_b = p_bud.create_lease()
            c_b = PagedKVCache.create(p_bud, l_b, 0)
            c_b.update_and_fetch(*_rand_kv(1, 2, 128, 64, seed=2301))
            mx.eval(*c_b.pool_eval_arrays())
            slabs = p_bud.combined_slab_bytes()
            assert slabs > 0
            monkeypatch.setattr(
                "gmlx.memory.ceiling.working_budget_bytes",
                lambda: 100 * 1024 * 1024,
            )
            monkeypatch.setattr(
                "gmlx.cache.apc_manager._cache_room_bytes",
                lambda wb, *, exclude_bytes=0.0: max(
                    0.0, float(wb) - (float(slabs) - float(exclude_bytes))
                ),
            )
            assert p_bud.idle_budget_bytes() == int(100 * 1024 * 1024 * 0.65)
            # When non-pool held weights exceed working_budget_bytes, the
            # clamp happens after excluding slabs -> budget is 0, never
            # a phantom 0.65 * slabs.
            monkeypatch.setattr(
                "gmlx.cache.apc_manager._cache_room_bytes",
                lambda wb, *, exclude_bytes=0.0: max(
                    0.0,
                    float(wb) - (float(wb) + 10 * 1024 * 1024 + float(slabs) - float(exclude_bytes)),
                ),
            )
            assert p_bud.idle_budget_bytes() == 0
            release_prompt_cache([c_b])
            p_bud.drain()
        finally:
            p_bud.close()

        # 2) enforce_idle_budget Step 3a evicts only excess pages on a 1-page
        # overshoot (keeps remaining cached entries intact in the extent!).
        p_ov = PagePool(
            num_layers=1,
            page_size=128,
            context_length=1024,
            budget_bytes=256 * 1024 * 1024,
            pool_kind="dense",
        )
        try:
            spans = []
            for i in range(4):
                ls = p_ov.create_lease()
                cs = PagedKVCache.create(p_ov, ls, 0)
                cs.update_and_fetch(*_rand_kv(1, 2, 128, 64, seed=2310 + i))
                mx.eval(*cs.pool_eval_arrays())
                sp = p_ov.capture_span(ls, 128, retire=True)
                assert sp is not None
                spans.append(sp)
                release_prompt_cache([cs])
            p_ov.reclaim_retired_soft_tails()
            p_ov.drain()
            bpp = p_ov.bytes_per_page
            assert p_ov.pool_bytes() == 4 * bpp
            assert p_ov.os_evictable_bytes() > 0

            def _ev_one(want: int) -> int:
                # Evict oldest spans until at least want idle bytes unpinned.
                dropped = 0
                while spans and dropped < want:
                    s = spans.pop(0)
                    dropped += s.nbytes
                    s.release()
                return 0  # mimics pure-paged APC callback returning 0 OS bytes

            p_ov.register_evict_callback(_ev_one)
            p_ov._budget_bytes_override = 3 * bpp  # 1-page overshoot
            p_ov.enforce_idle_budget()
            assert p_ov.pool_bytes() == 3 * bpp
            assert len(spans) == 3, "Step 3a wiped entire extent on 1-page overshoot!"
            for s in spans:
                s.release()
            p_ov.drain()
            assert p_ov.live_page_count() == 0
        finally:
            p_ov.close()

        # 3) Mechanical drain() + lightweight drain_releases() + off-thread close().
        p_dr = PagePool(
            num_layers=1,
            page_size=128,
            context_length=1024,
            budget_bytes=256 * 1024 * 1024,
            pool_kind="dense",
        )
        try:
            ld = p_dr.create_lease()
            cd = PagedKVCache.create(p_dr, ld, 0)
            cd.update_and_fetch(*_rand_kv(1, 2, 128, 64, seed=2320))
            mx.eval(*cd.pool_eval_arrays())
            sp = p_dr.capture_span(ld, 128, retire=False)
            assert sp is not None
            release_prompt_cache([cd])
            p_dr.flush_pending_evict()
            p_dr.drain()
            assert p_dr.has_pending_evict() is False
            # Off-thread queue_release must not trigger has_pending_evict()
            # and drain_releases() processes it with 0 GPU drains.
            t = threading.Thread(target=sp.release)
            t.start()
            t.join()
            assert p_dr.has_pending_evict() is False
            assert p_dr.has_pending_releases() is True
            before_drains = p_dr.pool_drain_count
            p_dr.drain_releases()
            assert p_dr.pool_drain_count == before_drains
            assert p_dr.has_pending_releases() is False
            # drain() does not call compact_idle or enforce_idle_budget.
            p_dr._pending_idle_budget = True
            comp_calls = [0]
            monkeypatch.setattr(p_dr, "compact_idle", lambda: comp_calls.__setitem__(0, comp_calls[0] + 1) or 0)
            p_dr.drain()
            assert comp_calls[0] == 0
            assert p_dr._pending_idle_budget is True
            p_dr._pending_idle_budget = False
            # Off-thread close() drains and clears callbacks/queues cleanly.
            p_dr.register_evict_callback(lambda _w: 0)
            t_close = threading.Thread(target=p_dr.close)
            t_close.start()
            t_close.join()
            assert p_dr._closed is True
            assert len(p_dr._evict_callbacks) == 0
            assert len(p_dr._release_deque) == 0
        finally:
            p_dr.close()

        # 4) _holders stores weakref for RowLease so leaked mapped lease GC-finalizes.
        p_wk = PagePool(
            num_layers=1,
            page_size=128,
            context_length=1024,
            budget_bytes=256 * 1024 * 1024,
            pool_kind="dense",
        )
        try:
            l_src = p_wk.create_lease()
            c_src = PagedKVCache.create(p_wk, l_src, 0)
            c_src.update_and_fetch(*_rand_kv(1, 2, 128, 64, seed=2330))
            mx.eval(*c_src.pool_eval_arrays())
            sp_src = p_wk.capture_span(l_src, 128, retire=False)
            assert sp_src is not None
            # Keep l_src live so mapped prefix hits cannot adopt and must map.
            l_map = p_wk.create_lease()
            l_map.set_hit_route("branch")
            c_map = PagedKVCache.create(p_wk, l_map, 0)
            c_map.set_pending_span(sp_src, 128)
            c_map.update_and_fetch(*_rand_kv(1, 2, 4, 64, seed=2331))
            mx.eval(*c_map.pool_eval_arrays())
            assert l_map.shared_prefix_pages == 1
            # Drop l_map/c_map without calling release_prompt_cache().
            del c_map, l_map
            gc.collect()
            assert p_wk.pool_unclosed_leases == 1
            p_wk.drain()
            sp_src.release()
            release_prompt_cache([c_src])
            p_wk.drain()
            assert p_wk.live_page_count() == 0
        finally:
            p_wk.close()

        # 5) trim_lease clamps lease.committed; _alloc_table_row raises
        # PagePoolOutOfMemoryError recognized by tick_guard; gather/append guards.
        p_g = PagePool(
            num_layers=1,
            page_size=128,
            context_length=1024,
            max_rows=1,
            budget_bytes=16 * 1024 * 1024,
            pool_kind="window",
        )
        try:
            lw = p_g.create_lease(window_size=128)
            cw = PagedWindowKVCache.create(p_g, lw, 0, max_size=128)
            cw.update_and_fetch(*_rand_kv(1, 2, 200, 64, seed=2340))
            mx.eval(*cw.pool_eval_arrays())
            cw.commit()
            assert lw.committed == 200
            assert p_g.trim_lease(lw, 50) == 50
            assert lw.committed <= lw.offset == 150
            # Table row exhaustion raises PagePoolOutOfMemoryError.
            with pytest.raises(PagePoolOutOfMemoryError) as exc_info:
                with p_g._lock:
                    p_g._alloc_table_row()
            assert is_memory_error(exc_info.value) is True
            # gather_lease_layer bounds guard and append_leases_layer n==0 guard.
            with pytest.raises(ValueError, match="out of bounds"):
                p_g.gather_lease_layer(lw, 0, 0, lw.local_len + 10)
            z = mx.zeros((1, 2, 0, 64), dtype=mx.float16)
            assert p_g.append_leases_layer([lw], 0, [z, z], [0]) == []
            release_prompt_cache([cw])
            p_g.drain()
        finally:
            p_g.close()

        # 6) owners_view includes kv_pool slabs and deduplicated peer budget;
        # PagedBatchWindowKVCache.admit_bytes prices mixed warm+cold accurately;
        # check_cache_copy credits/evicts kv_pool.
        p_m1 = PagePool(
            num_layers=1,
            page_size=128,
            context_length=512,
            budget_bytes=8 * 1024 * 1024,
            pool_kind="dense",
        )
        p_m2 = PagePool(
            num_layers=1,
            page_size=128,
            context_length=512,
            pool_kind="window",
            lock=p_m1._lock,
        )
        p_m1.window_pool = p_m2
        p_m1.attach_budget_peer(p_m2)
        try:
            l1 = p_m1.create_lease()
            c1 = PagedKVCache.create(p_m1, l1, 0)
            c1.update_and_fetch(*_rand_kv(1, 2, 128, 64, seed=2350))
            mx.eval(*c1.pool_eval_arrays())
            row_bytes, room_bytes = _owners._kvpool_row([p_m1, p_m2])
            assert row_bytes == p_m1.slab_bytes() + p_m2.slab_bytes() > 0
            assert room_bytes == 8 * 1024 * 1024  # deduplicated across peer group

            # Mixed warm + cold PagedBatchWindowKVCache.admit_bytes does not halve rate.
            lw_a = p_m2.create_lease(window_size=128)
            lw_b = p_m2.create_lease(window_size=128)
            cw_a = PagedWindowKVCache.create(p_m2, lw_a, 0, max_size=128)
            cw_b = PagedWindowKVCache.create(p_m2, lw_b, 0, max_size=128)
            cw_a.update_and_fetch(*_rand_kv(1, 2, 64, 64, seed=2351))
            mx.eval(*cw_a.pool_eval_arrays())
            bc_mix = PagedBatchWindowKVCache(p_m2, 0, [cw_a, cw_b], 128)
            per_tok_sum, depth, _ = bc_mix.admit_bytes()
            single_rate = cw_a.admit_bytes()[0]
            assert depth == 64
            assert abs(per_tok_sum - 2.0 * single_rate) < 1e-3
            release_prompt_cache([c1, bc_mix])

            # check_cache_copy credits & evicts kv_pool when room is tight.
            mgr_cc = GmlxAPCManager(num_blocks=8, block_size=128)
            mgr_cc.kv_pool = p_m1
            p_m1.register_evict_callback(
                lambda want: mgr_cc.evict_bytes(
                    want, evictable_pools={id(p_m1)}, include_non_paged=False
                )
            )
            l_cc = p_m1.create_lease()
            c_cc = PagedKVCache.create(p_m1, l_cc, 0)
            c_cc.update_and_fetch(*_rand_kv(1, 2, 128, 64, seed=2352))
            mx.eval(*c_cc.pool_eval_arrays())
            assert mgr_cc.store_exact_cache(list(range(1, 129)), [c_cc], retire=True)
            release_prompt_cache([c_cc])
            p_m1.drain()
            assert p_m1.os_evictable_bytes() > 0
            room_box = [0.0]

            def _fake_room(_need=None):
                return float(p_m1.bytes_per_page * 64) if p_m1.slab_bytes() == 0 else room_box[0]

            monkeypatch.setattr(_policy._ceiling, "cap_applies", lambda: True)
            monkeypatch.setattr(_policy._ceiling, "headroom_bytes", lambda: _fake_room())
            monkeypatch.setattr(_reclaim, "_clear_mlx_cache_measured", lambda: 0)
            ok_cc = _policy.check_cache_copy(
                p_m1.bytes_per_page, cache=mgr_cc, headroom_fn=_fake_room
            )
            assert ok_cc is True
            assert p_m1.slab_bytes() == 0
            mgr_cc.clear()
            p_m1.drain()
            p_m2.drain()
        finally:
            p_m1.close()

    def test_apc_mediasalt_disk_exact_depth_hetero_window_snap_ring_and_pin_snaps(
        self, tmp_path: Path
    ):
        """MediaSalt paged ckpt_store round-trips via _ckpt_disk_lookup;
        ckpt_replay_stands_in persists paged arr layouts to disk;
        _store_exact_paged validates span coverage and lookup_exact_cache
        prefers deeper disk hits; heterogeneous per-layer window max_size is
        preserved; _SnapRing releases explicitly and handles concurrent
        eviction; apc_lookup_plan and _pin_snaps leak 0 leases/pins."""
        _need_batch_ops()
        from gmlx._vendor.mlx_vlm import apc as _apc
        from gmlx.cache.apc_manager import GmlxAPCManager, MediaSalt
        from gmlx.cache.kv_cache import ArraysCache
        from gmlx.cache.paged_kv import PagedBatchKVCache
        from gmlx.cache.prefix_cache import _CACHELIST_TAG, _SPAN_TAG, _pin_snaps
        from gmlx.cache.snapshot import (
            _ckpt_disk_lookup,
            _snap_ring,
            ckpt_layout,
            ckpt_replay_stands_in,
            ckpt_store,
            evict_snapshot_rings_bytes,
            release_decode_snaps,
        )

        # 1) MediaSalt paged ckpt_store -> _ckpt_disk_lookup round-trip.
        disk1 = _apc.DiskBlockStore(
            tmp_path / "ms_disk", namespace="mediasalt", num_workers=1
        )
        mgr1 = GmlxAPCManager(num_blocks=32, block_size=128, disk=disk1)
        mgr1._disk_min_free_ram_bytes = 0
        p_ms = PagePool(
            num_layers=1,
            page_size=128,
            context_length=1024,
            budget_bytes=64 * 1024 * 1024,
            pool_kind="dense",
        )
        mgr1.kv_pool = p_ms
        try:
            ls = p_ms.create_lease()
            ck = PagedKVCache.create(p_ms, ls, 0)
            arr = ArraysCache(size=1)
            arr.cache[0] = mx.full((1, 4), 2.5, dtype=mx.float16)
            k256, v256 = _rand_kv(1, 2, 256, 64, seed=2401)
            ck.update_and_fetch(k256, v256)
            mx.eval(*ck.pool_eval_arrays(), arr.cache[0])
            stack = [ck, arr]
            ids = list(range(10, 266))
            # Image span inside [128, 256) so salt_at(128) != salt_at(256).
            msalt = MediaSalt(base=17, spans=((160, 0xABCDEF123456),))
            layout = tuple(ckpt_layout(stack, 128) or ())
            stored = ckpt_store(
                mgr1, ids, stack, extra_hash=msalt, skeleton_disk=True, kind="retire"
            )
            assert stored == 256
            release_prompt_cache(stack)
            disk1.flush()
            mgr1.clear()
            p_ms.drain()
            warm_ms, ml_ms = _ckpt_disk_lookup(
                mgr1, ids + [999], extra_hash=msalt, min_prefix_tokens=0, layout=layout
            )
            assert warm_ms is not None and ml_ms == 256
            assert _max_abs_diff(warm_ms[0].keys, k256) == 0.0
            release_prompt_cache(warm_ms)

            # 2) ckpt_replay_stands_in on paged arr layout writes main blocks +
            # skeleton to disk so post-restart _ckpt_disk_lookup hits!
            ls2 = p_ms.create_lease()
            ck2 = PagedKVCache.create(p_ms, ls2, 0)
            arr2 = ArraysCache(size=1)
            arr2.cache[0] = mx.full((1, 4), 7.5, dtype=mx.float16)
            k256b, v256b = _rand_kv(1, 2, 256, 64, seed=2402)
            ck2.update_and_fetch(k256b, v256b)
            mx.eval(*ck2.pool_eval_arrays(), arr2.cache[0])
            stack2 = [ck2, arr2]
            ids2 = list(range(500, 756))
            assert (
                ckpt_store(
                    mgr1, ids2, stack2, skeleton_disk=False, kind="replay"
                )
                == 256
            )
            assert (
                ckpt_replay_stands_in(mgr1, ids2 + [888], prompt_cache=stack2)
                is True
            )
            release_prompt_cache(stack2)
            disk1.flush()
            mgr1.clear()
            p_ms.drain()
            warm_r, ml_r = _ckpt_disk_lookup(
                mgr1, ids2 + [888], extra_hash=0, min_prefix_tokens=0, layout=layout
            )
            assert warm_r is not None and ml_r == 256
            assert _max_abs_diff(warm_r[0].keys, k256b) == 0.0
            release_prompt_cache(warm_r)
            p_ms.drain()
            assert p_ms.live_page_count() == 0
        finally:
            disk1.close()
            p_ms.close()

        # 3) _store_exact_paged rejects batch & under-covered spans; deeper disk
        # exact hit beats shallow RAM paged hit; apc_lookup_plan releases losers.
        disk2 = _apc.DiskBlockStore(
            tmp_path / "ex_disk", namespace="exdepth", num_workers=1
        )
        mgr2 = GmlxAPCManager(num_blocks=16, block_size=128, disk=disk2)
        mgr2.exact_cache_min_tokens = 16
        mgr2._disk_min_free_ram_bytes = 0
        p_ex = PagePool(
            num_layers=1,
            page_size=128,
            context_length=1024,
            budget_bytes=64 * 1024 * 1024,
            pool_kind="dense",
        )
        mgr2.kv_pool = p_ex
        try:
            # Store deep 256-token dense exact entry on disk, clear RAM.
            ids_deep = list(range(1, 257))
            kd256, vd256 = _rand_kv(1, 2, 256, 64, seed=2410)
            kc_deep = KVCache()
            kc_deep.update_and_fetch(kd256, vd256)
            mx.eval(kc_deep.keys, kc_deep.values)
            assert mgr2.store_exact_cache(ids_deep, [kc_deep]) is True
            disk2.flush()
            mgr2.clear()

            # Store shallow 64-token paged exact entry in RAM only.
            le = p_ex.create_lease()
            ce = PagedKVCache.create(p_ex, le, 0)
            ce.update_and_fetch(kd256[:, :, :64, :], vd256[:, :, :64, :])
            mx.eval(*ce.pool_eval_arrays())
            # Rejects PagedBatchKVCache and rejects under-covered token_ids.
            bc_rej = PagedBatchKVCache(p_ex, 0, [ce])
            assert mgr2.store_exact_cache(ids_deep[:64], [bc_rej]) is False
            assert mgr2.store_exact_cache(ids_deep[:128], [ce]) is False
            saved_disk = mgr2.disk
            mgr2.disk = None
            assert mgr2.store_exact_cache(ids_deep[:64], [ce]) is True
            mgr2.disk = saved_disk
            release_prompt_cache([bc_rej])

            # lookup_exact_cache prefers deeper 256-token disk hit over 64-token RAM paged hit
            # and releases the discarded paged hit cleanly.
            hit_c, hit_len = mgr2.lookup_exact_cache(ids_deep + [999])
            assert hit_c is not None and hit_len == 256
            release_prompt_cache(hit_c)

            # apc_lookup_plan releases discarded exact_cache when suffix_is_text_only is False.
            plan = _apc.apc_lookup_plan(
                mgr2,
                ids_deep[:64] + [777],
                extra_hash=0,
                apc_mode="exact",
                safe_lookup_min=0,
                suffix_is_text_only=lambda _p: False,
                prefix_has_media=lambda _p: False,
            )
            assert plan is None
            mgr2.clear()
            p_ex.drain()
            assert p_ex.live_page_count() == 0
            assert p_ex.pool_unclosed_leases == 0
        finally:
            disk2.close()
            p_ex.close()

        # 4) Heterogeneous per-layer max_size on one window lease + _SnapRing
        # explicit release & concurrent eviction + _pin_snaps rollback.
        p_het = _make_win_pool(num_layers=2, page_size=128, context_length=1024)
        mgr_h = GmlxAPCManager(num_blocks=16, block_size=128)
        mgr_h.exact_cache_min_tokens = 16
        mgr_h.kv_pool = p_het
        try:
            # restore_dense_kv: narrow layer 0 (W=128) first, wide layer 1 (W=256) second.
            lh = p_het.create_lease(window_size=256)
            cw0 = PagedWindowKVCache.create(p_het, lh, 0, max_size=128)
            cw1 = PagedWindowKVCache.create(p_het, lh, 1, max_size=256)
            k0_128, v0_128 = _rand_kv(1, 2, 128, 64, seed=2420)
            k1_256, v1_256 = _rand_kv(1, 2, 256, 64, seed=2421)
            cw0.restore_dense_kv(k0_128, v0_128, offset=256)
            cw1.restore_dense_kv(k1_256, v1_256, offset=256)
            assert _max_abs_diff(cw0.keys, k0_128) == 0.0
            assert _max_abs_diff(cw1.keys, k1_256) == 0.0
            assert mgr_h.store_exact_cache(list(range(1, 257)), [cw0, cw1]) is True
            w_het, n_het = mgr_h.lookup_exact_cache(list(range(1, 258)))
            assert w_het is not None and n_het == 256
            assert w_het[0].max_size == 128 and w_het[1].max_size == 256
            release_prompt_cache(w_het)

            # _SnapRing explicit release + PagePool eviction + _pin_snaps rollback.
            stash = {
                "full_ids": list(range(1, 101)),
                "mode": "ckpt",
                "render_ctx": None,
                "snap_next": 128,
                "snap_grid": 1,
            }
            ring = _snap_ring(stash)
            sp_r = p_het.capture_span(lh, 256, retire=False, holder_refs=1)
            assert sp_r is not None
            from gmlx.cache.page_pool import LayerPageSpan
            from gmlx.cache.snapshot import _RING_LOCK, _RING_SEQ, _Snap

            snap_obj = _Snap((256, [LayerPageSpan(sp_r, 0), LayerPageSpan(sp_r, 1)]))
            snap_obj.seq = next(_RING_SEQ)
            snap_obj.size = 0
            snap_obj._released = False
            sp_r.add_holder_ref()  # 2 holders (layer 0 + layer 1)
            with _RING_LOCK:
                ring.append(snap_obj)
            release_decode_snaps(ring)
            assert [p for p, _ in ring] == [256]
            assert snap_obj.size == 0
            assert sp_r.is_released is True
            release_decode_snaps(ring, clear=True)
            assert len(ring) == 0

            # evict_snapshot_rings_bytes: evictable_pools=None skips trapped
            # pools (os_evictable_bytes == 0), while explicit evictable_pools
            # unpins both paged-only and hybrid snaps for PagePool reclamation.
            sp_ev = p_het.capture_span(lh, 256, retire=False, holder_refs=1)
            assert sp_ev is not None
            snap_ev = _Snap((256, [LayerPageSpan(sp_ev, 0)]))
            snap_ev.seq = next(_RING_SEQ)
            snap_ev.size = 0
            snap_ev._released = False
            with _RING_LOCK:
                ring.append(snap_ev)
            assert (
                evict_snapshot_rings_bytes(
                    p_het.bytes_per_page,
                    include_paged=True,
                    include_non_paged=False,
                    evictable_pools=None,
                )
                == 0
            )
            assert len(ring) == 1
            assert (
                evict_snapshot_rings_bytes(
                    p_het.bytes_per_page,
                    include_paged=True,
                    include_non_paged=False,
                    evictable_pools={id(p_het)},
                )
                == 0
            )
            assert len(ring) == 0
            assert sp_ev.is_released is True

            # Hybrid snap (dense size > 0 + LayerPageSpan) is also evicted when
            # include_non_paged=False and evictable_pools names its pool.
            sp_hyb = p_het.capture_span(lh, 256, retire=False, holder_refs=1)
            assert sp_hyb is not None
            snap_hyb = _Snap((256, [LayerPageSpan(sp_hyb, 0), mx.zeros((4,))]))
            snap_hyb.seq = next(_RING_SEQ)
            snap_hyb.size = 4096
            snap_hyb._released = False
            with _RING_LOCK:
                ring.append(snap_hyb)
            got_hyb = evict_snapshot_rings_bytes(
                p_het.bytes_per_page,
                include_paged=True,
                include_non_paged=False,
                evictable_pools={id(p_het)},
            )
            assert got_hyb == 4096
            assert len(ring) == 0
            assert sp_hyb.is_released is True

            # _pin_snaps unpins inner _CACHELIST_TAG spans if a later sibling fails.
            sp_ok = p_het.capture_span(lh, 256, retire=False, holder_refs=1)
            sp_dead = p_het.capture_span(lh, 256, retire=False, holder_refs=1)
            assert sp_ok is not None and sp_dead is not None
            sp_dead.release()
            assert sp_dead.is_released is True
            assert (
                _pin_snaps(
                    [(_CACHELIST_TAG, [(_SPAN_TAG, sp_ok)]), (_SPAN_TAG, sp_dead)]
                )
                is False
            )
            assert sp_ok._pins == 0
            sp_ok.release()

            release_prompt_cache([cw0, cw1])
            mgr_h.clear()
            p_het.drain()
            assert p_het.live_page_count() == 0
            assert p_het.pool_unclosed_leases == 0
        finally:
            p_het.close()

    def test_paged_window_and_accounting_edge_regressions(self, monkeypatch, tmp_path):
        """Regression checks for right-padded window attention, BufferedRotating
        dense fallback + speculative transaction unwrapping, live_kv non-double-
        counting, project_admission tier credit, mixed warm+cold dense batch
        ingest, heterogeneous window trim/materialize/disk restore, legacy 0.50
        budget exclusion, exact hit stats, and non-MTP batch warm refusal."""
        import types

        _need_batch_ops()
        from gmlx._vendor.mlx_vlm import apc as _apc
        from gmlx._vendor.mlx_vlm.generate.ar import BatchGenerator
        from gmlx._vendor.mlx_vlm.speculative.cache_state import (
            iter_leaf_caches,
            start_speculative_cache,
        )
        from gmlx.cache.apc_manager import GmlxAPCManager
        from gmlx.cache.kv_cache import (
            ArraysCache,
            BatchKVCache,
            BatchRotatingKVCache,
            BufferedRotatingKVCache,
        )
        from gmlx.cache.page_pool import LayerPageSpan
        from gmlx.cache.paged_kv import (
            PagedBatchKVCache,
            ingest_dense_stack_for_paged_batch,
        )
        from gmlx.cache.paged_sdpa import paged_attention
        from gmlx.cache.snapshot import (
            _ckpt_disk_lookup,
            _committed_block_bytes,
            _fit_record_room,
            ckpt_layout,
            ckpt_store,
        )
        from gmlx.memory import policy as _policy
        from gmlx.serve.mem_preflight import FixedRows, StepTokens

        # 1) Right-padded PagedBatchWindowKVCache prefill attention matches
        # dense BatchRotatingKVCache on every valid query column, and
        # prepare(right_padding=...) without lengths does not drop tokens.
        w_sz = 16
        p_rp = _make_win_pool(num_layers=1, page_size=128, context_length=512)
        try:
            l0, l1 = p_rp.create_lease(window_size=w_sz), p_rp.create_lease(window_size=w_sz)
            r0 = PagedWindowKVCache.create(p_rp, l0, 0, max_size=w_sz)
            r1 = PagedWindowKVCache.create(p_rp, l1, 0, max_size=w_sz)
            pb = PagedBatchWindowKVCache(p_rp, 0, [r0, r1], max_size=w_sz)
            db = BatchRotatingKVCache(w_sz, left_padding=[0, 0])
            # Prime both rows past the window wrap (row 0 = 20, row 1 = 20).
            k_p, v_p = _rand_kv(2, 2, 20, 64, seed=2501)
            pb.update_and_fetch(k_p, v_p)
            db.update_and_fetch(k_p, v_p)
            # Ragged right-padded chunk: row 0 takes 6 real + 4 right-pad; row 1 takes 10 real.
            pb.prepare(lengths=[6, 10], right_padding=[4, 0])
            db.prepare(lengths=[6, 10], right_padding=[4, 0])
            k_c, v_c = _rand_kv(2, 2, 10, 64, seed=2502)
            q_c, _ = _rand_kv(2, 4, 10, 64, seed=2503)
            scale = 64.0**-0.5
            pb.update_and_fetch(k_c, v_c)
            dk_c, dv_c = db.update_and_fetch(k_c, v_c)
            out_p = paged_attention(q_c, pb, scale, mask=pb.make_mask(10), window=w_sz)
            out_d = mx.fast.scaled_dot_product_attention(
                q_c, dk_c, dv_c, scale=scale, mask=db.make_mask(10)
            )
            mx.eval(out_p, out_d)
            # Compare valid query columns: row 0 [0:6], row 1 [0:10].
            assert _max_abs_diff(out_p[0, :, :6, :], out_d[0, :, :6, :]) < 2e-2
            assert _max_abs_diff(out_p[1, :, :10, :], out_d[1, :, :10, :]) < 2e-2
            pb.finalize()
            db.finalize()
            assert [int(r.offset) for r in pb.rows] == [26, 30]
            # prepare(right_padding=[2, 0]) without lengths must not freeze _valid_ends.
            pb.prepare(right_padding=[2, 0])
            k_4, v_4 = _rand_kv(2, 2, 4, 64, seed=2504)
            pb.update_and_fetch(k_4, v_4)
            pb.finalize()
            assert [int(r.offset) for r in pb.rows] == [28, 34]
            release_prompt_cache([pb])
            p_rp.drain()
        finally:
            p_rp.close()

        # 2) BufferedRotatingKVCache dense fallback: _row_kv_for_fallback slices
        # [:_idx], snapshot_cursor/restore_cursor preserves start_position,
        # meta_state delegates, pending_span fallback honors valid_start_pos,
        # and iter_leaf_caches/start_speculative_cache unwraps _dense_fallback.
        p_bf = _make_win_pool(num_layers=1, page_size=128, context_length=512)
        try:
            lb = p_bf.create_lease(window_size=16)
            lb.explicit_commit = True
            cb = PagedWindowKVCache.create(p_bf, lb, 0, max_size=16)
            k24, v24 = _rand_kv(1, 2, 24, 64, seed=2510)
            cb.update_and_fetch(k24, v24)
            mx.eval(*cb.pool_eval_arrays())
            dense_b = cb._switch_lease_to_dense()
            assert isinstance(dense_b, BufferedRotatingKVCache)
            assert cb.meta_state == dense_b.meta_state
            # Verify _row_kv_for_fallback / paged_attention matches dense directly (no zero tail!).
            q1, _ = _rand_kv(1, 4, 1, 64, seed=2511)
            scale = 64.0**-0.5
            k_new, v_new = _rand_kv(1, 2, 1, 64, seed=2512)
            rk_d, rv_d = cb.update_and_fetch(k_new, v_new)
            out_pf = paged_attention(q1, cb, scale, mask=None, window=16)
            out_ref = mx.fast.scaled_dot_product_attention(
                q1, rk_d[..., -16:, :], rv_d[..., -16:, :], scale=scale
            )
            mx.eval(out_pf, out_ref)
            assert _max_abs_diff(out_pf, out_ref) < 2e-2
            # snapshot_cursor / restore_cursor preserves start_position across compaction.
            snap_b = cb.snapshot_cursor()
            old_sp = int(dense_b.start_position)
            k80, v80 = _rand_kv(1, 2, 80, 64, seed=2513)
            cb.update_and_fetch(k80, v80)
            assert int(dense_b.start_position) > old_sp
            cb.restore_cursor(snap_b)
            assert int(dense_b.start_position) == old_sp
            # iter_leaf_caches / start_speculative_cache unwraps _dense_fallback.
            assert list(iter_leaf_caches([cb])) == [dense_b]
            tx = start_speculative_cache([cb], 4)
            assert len(tx._rotating) == 1
            k4, v4 = _rand_kv(1, 2, 4, 64, seed=2514)
            cb.update_and_fetch(k4, v4)
            tx.commit(2)
            assert cb.offset == snap_b["offset"] + 2
            release_prompt_cache([cb])
            p_bf.drain()
        finally:
            p_bf.close()

        # 3) _sample_live_kv excludes active paged layers when gen.kv_pool is
        # present, and project_admission caps in_pool_credit by paged tier growth
        # only (never crediting FixedRows/StepTokens or already-live paged bytes).
        p_acct = PagePool(
            num_layers=1,
            page_size=128,
            context_length=1024,
            budget_bytes=32 * 1024 * 1024,
            pool_kind="dense",
        )
        try:
            la = p_acct.create_lease()
            ca = PagedKVCache.create(p_acct, la, 0)
            k128, v128 = _rand_kv(1, 2, 128, 64, seed=2520)
            ca.update_and_fetch(k128, v128)
            mx.eval(*ca.pool_eval_arrays())
            arr_c = ArraysCache(size=1)
            arr_c.cache[0] = mx.zeros((1, 1024), dtype=mx.float32)
            mx.eval(arr_c.cache[0])
            gen_stub = types.SimpleNamespace(
                kv_pool=p_acct,
                _prompt_batch=None,
                _generation_batch=types.SimpleNamespace(
                    uids=[1], prompt_cache=[ca, arr_c]
                ),
            )
            _policy._sample_live_kv(gen_stub, float(ca.nbytes + arr_c.cache[0].nbytes))
            entry = _policy._LIVE_KV.pop(id(gen_stub), None)
            assert entry is not None
            # Only the non-paged ArraysCache (4096 B) is recorded in live_kv.
            assert entry[2] == 4096

            # project_admission tier credit excludes FixedRows/StepTokens and live paged bytes.
            rates_stub = {
                "PagedKVCache": {"rate": 1000.0, "window": None},
                "ConvFixed": {"rate": 1_000_000.0, "window": FixedRows(4)},
                "StepArr": {"rate": 500.0, "window": StepTokens(16)},
            }
            fake_pool = types.SimpleNamespace(
                supports_paged_view=True,
                pool_kind="dense",
                window_pool=None,
                reclaimable_room_bytes=lambda: 10_000_000,
                os_reclaimable_bytes=lambda: 0,
            )
            fake_gen = types.SimpleNamespace(
                kv_pool=fake_pool,
                model=types.SimpleNamespace(),
                prefill_step_size=512,
                _generation_batch=types.SimpleNamespace(uids=[1], prompt_cache=[]),
                _kq_admit_kv_rates=rates_stub,
                _kq_admit_live_bytes=4_100_000.0,
                _kq_admit_rect_live_bytes=4_100_000.0,
                _kq_admit_live_depth=100,
                _kq_admit_spec_shared=0.0,
                _kq_admit_spec_row_const=0.0,
            )
            monkeypatch.setattr(_policy, "batch_rows", lambda _g: 1)
            monkeypatch.setattr(
                "gmlx.memory.ceiling.split_headroom_bytes", lambda: 100_000_000.0
            )
            monkeypatch.setattr(
                "gmlx.gen.prefill_decay.score_transient_bytes",
                lambda *a, **kw: 0.0,
            )
            monkeypatch.setattr(
                _policy, "join_reserve_bytes", lambda *a, **kw: 0.0
            )
            monkeypatch.setattr(
                "gmlx.memory.reclaim.split_admission",
                lambda _m, _kn, _tr, h, **_kw: (h, None),
            )
            proj = _policy.project_admission(fake_gen, [(2, [0] * 50, 50)])
            assert proj is not None
            # Total kv_total = 2*(1000*100 + 4_000_000 + 500*112) = 8_312_000;
            # live = 4_100_000 -> raw kv_new = 4_212_000.
            # Dense tier growth = 2*100_000 - 1*100_000 = 100_000 only!
            # So credit must be 100_000, leaving >= 4_000_000 for ConvFixed+StepArr.
            assert proj[0] >= 4_100_000.0
            release_prompt_cache([ca])
            p_acct.drain()
        finally:
            p_acct.close()

        # 4) ingest_dense_stack_for_paged_batch preserves _idx, _pads, and
        # _query_left_pad on mixed warm + cold left-padded dense BatchKVCache.
        p_ing = PagePool(
            num_layers=1,
            page_size=128,
            context_length=512,
            budget_bytes=32 * 1024 * 1024,
            pool_kind="dense",
        )
        try:
            bc = BatchKVCache([0, 14])
            k_w, v_w = _rand_kv(1, 2, 10, 64, seed=2530)
            bc.keys = mx.zeros((2, 2, 10, 64), dtype=mx.float16)
            bc.values = mx.zeros((2, 2, 10, 64), dtype=mx.float16)
            bc.keys[0:1, :, :10, :] = k_w
            bc.values[0:1, :, :10, :] = v_w
            bc._idx = 10
            bc.offset = mx.array([10, -4], dtype=mx.int32)
            bc.left_padding = mx.array([0, 14], dtype=mx.int32)
            tmpl_l = p_ing.create_lease()
            tmpl_pb = PagedBatchKVCache(
                p_ing, 0, [PagedKVCache.create(p_ing, tmpl_l, 0)]
            )
            ing = ingest_dense_stack_for_paged_batch([tmpl_pb], [bc])
            assert ing is not None and isinstance(ing[0], PagedBatchKVCache)
            pb_in = ing[0]
            assert int(pb_in._idx) == 10
            assert list(pb_in._pads) == [0, 14]
            assert list(pb_in._query_left_pad) == [0, 4]
            assert [int(x) for x in pb_in.offset.tolist()] == [10, -4]
            k_s, v_s = _rand_kv(2, 2, 6, 64, seed=2531)
            pb_in.update_and_fetch(k_s, v_s)
            assert [int(r.offset) for r in pb_in.rows] == [16, 2]
            release_prompt_cache([tmpl_pb])
            release_prompt_cache(ing)
            p_ing.drain()
        finally:
            p_ing.close()

        # 5) Heterogeneous per-layer window: _valid_start_pos trim guard,
        # LayerPageSpan.materialize() max_size clamp, _lookup_exact_paged
        # non-trimmable check, _ckpt_disk_lookup dense fallback, _fit_record_room
        # paged exclusion, exact stats single-count, and non-MTP batch warm refusal.
        p_ht = _make_win_pool(num_layers=2, page_size=128, context_length=1024)
        disk_ht = _apc.DiskBlockStore(
            tmp_path / "ht_disk", namespace="htwin", num_workers=1
        )
        mgr_ht = GmlxAPCManager(num_blocks=32, block_size=128, disk=disk_ht)
        mgr_ht._disk_min_free_ram_bytes = 0
        mgr_ht.exact_cache_min_tokens = 16
        mgr_ht.kv_pool = p_ht
        try:
            l_ht = p_ht.create_lease(window_size=256)
            w0 = PagedWindowKVCache.create(p_ht, l_ht, 0, max_size=128)
            w1 = PagedWindowKVCache.create(p_ht, l_ht, 1, max_size=256)
            k0_a, v0_a = _rand_kv(1, 2, 128, 64, seed=2540)
            k1_a, v1_a = _rand_kv(1, 2, 256, 64, seed=2541)
            w0.restore_dense_kv(k0_a, v0_a, offset=256)
            w1.restore_dense_kv(k1_a, v1_a, offset=256)
            # Narrow layer 0 has _valid_start_pos=128 -> cannot trim below 256!
            assert w0._can_trim(1) is False
            assert w0.trim(1) == 0
            # LayerPageSpan.materialize() returns 128 rows for layer 0, 256 for layer 1.
            sp_ht = p_ht.capture_span(l_ht, 256, retire=False, holder_refs=2)
            assert sp_ht is not None
            lps0 = LayerPageSpan(sp_ht, 0, max_size=128)
            lps1 = LayerPageSpan(sp_ht, 1, max_size=256)
            mk0, _, moff0 = lps0.materialize()
            mk1, _, moff1 = lps1.materialize()
            assert int(mk0.shape[2]) == 128 and moff0 == 256
            assert int(mk1.shape[2]) == 256 and moff1 == 256
            lps0.release()
            lps1.release()
            # _lookup_exact_paged refuses trimming 256-tok entry when layer 0 has max_size=128.
            ids_256 = list(range(1, 257))
            assert mgr_ht.store_exact_cache(ids_256, [w0, w1]) is True
            hits_before = mgr_ht.stats.exact_hits
            miss_trim, n_mt = mgr_ht.lookup_exact_cache(ids_256[:200] + [999])
            assert miss_trim is None and n_mt == 0
            hit_ex, n_he = mgr_ht.lookup_exact_cache(ids_256 + [999])
            assert hit_ex is not None and n_he == 256
            assert mgr_ht.stats.exact_hits == hits_before + 1
            # Per-layer valid_start_pos survives PageSpan capture -> set_pending_span
            # and prevents buffered dense fallback from copying zero-padded [0..128).
            assert hit_ex[0].valid_start_pos == 128
            assert hit_ex[0]._can_trim(1) is False
            hit_ex[0].lease.explicit_commit = True
            dense_ex0 = hit_ex[0]._switch_lease_to_dense()
            assert isinstance(dense_ex0, BufferedRotatingKVCache)
            assert int(dense_ex0.start_position) == 128 and int(dense_ex0._idx) == 128
            release_prompt_cache(hit_ex)
            # Admitted buffered fallback on narrow layer 0 also respects valid_start_pos.
            w0.lease.explicit_commit = True
            dense_ad0 = w0._switch_lease_to_dense()
            assert isinstance(dense_ad0, BufferedRotatingKVCache)
            assert int(dense_ad0.start_position) == 128 and int(dense_ad0._idx) == 128
            release_prompt_cache([w0, w1])

            # Uniform paged window ckpt_store -> _committed_block_bytes /
            # _fit_record_room paged exclusion -> _ckpt_disk_lookup dense fallback.
            l_ck = p_ht.create_lease(window_size=128)
            wc0 = PagedWindowKVCache.create(p_ht, l_ck, 0, max_size=128)
            wc1 = PagedWindowKVCache.create(p_ht, l_ck, 1, max_size=128)
            kc0, vc0 = _rand_kv(1, 2, 256, 64, seed=2542)
            kc1, vc1 = _rand_kv(1, 2, 256, 64, seed=2543)
            wc0.update_and_fetch(kc0, vc0)
            wc1.update_and_fetch(kc1, vc1)
            mx.eval(*wc0.pool_eval_arrays(), *wc1.pool_eval_arrays())
            arr_ht = ArraysCache(size=1)
            arr_ht.cache[0] = mx.ones((1, 4), dtype=mx.float16)
            mx.eval(arr_ht.cache[0])
            stack_ht = [wc0, wc1, arr_ht]
            layout_ht = tuple(ckpt_layout(stack_ht, 128) or ())
            assert (
                ckpt_store(
                    mgr_ht, ids_256, stack_ht, skeleton_disk=True, kind="retire"
                )
                == 256
            )
            disk_ht.flush()
            # _committed_block_bytes and _fit_record_room exclude paged blocks/spans.
            assert _committed_block_bytes(mgr_ht) == 0
            idx_ht = mgr_ht._kq_ckpt_records
            victims_ht, _ = _fit_record_room(mgr_ht, idx_ht, next(iter(idx_ht)))
            assert victims_ht == []
            release_prompt_cache(stack_ht)
            mgr_ht.clear()
            # Force dense fallback in _ckpt_disk_lookup by temporarily detaching kv_pool.
            mgr_ht.kv_pool = None
            warm_hd, ml_hd = _ckpt_disk_lookup(
                mgr_ht, ids_256 + [999], extra_hash=0, min_prefix_tokens=0, layout=layout_ht
            )
            assert warm_hd is not None and ml_hd == 256
            assert int(warm_hd[0].keys.shape[2]) == 128 and warm_hd[0].max_size == 128
            assert int(warm_hd[1].keys.shape[2]) == 128 and warm_hd[1].max_size == 128
            assert _max_abs_diff(warm_hd[0].keys, kc0[..., -128:, :]) == 0.0
            assert _max_abs_diff(warm_hd[1].keys, kc1[..., -128:, :]) == 0.0
            release_prompt_cache(warm_hd)
            # _kq_batch_warm_cache refuses non-MTP drafters.
            fake_bg = types.SimpleNamespace(
                kv_pool=p_ht,
                draft_model=object(),
                draft_kind="eagle3",
                kv_bits=None,
                kv_key_bits=None,
                kv_value_bits=None,
            )
            assert BatchGenerator._kq_batch_warm_cache(fake_bg, [{}, {}], [128, 128]) is None
            # RowLease monotonic negative _holder_key differs across leases.
            la1, la2 = p_ht.create_lease(), p_ht.create_lease()
            assert la1._holder_key < 0 and la2._holder_key < 0
            assert la1._holder_key != la2._holder_key
            la1.release()
            la2.release()
            p_ht.drain()
            assert p_ht.live_page_count() == 0
            assert p_ht.pool_unclosed_leases == 0
        finally:
            disk_ht.close()
            p_ht.close()


class TestPagedWindowFallbackAndAccounting:
    """Targeted regression tests for paged window fallback width, no-grow
    containment, right-padding, mask slicing, idle budget eviction, reclaim
    shortfall accounting, and APC harvest/snapshot races."""

    def test_window_oom_width_make_mask_upgrade_and_no_grow(self):
        """Verify mid-forward OOM fallback width on PagedWindowKVCache,
        1-row PagedBatchWindowKVCache.make_mask over dense-fallback
        BufferedRotatingKVCache, _buffer_mtp_target_cache upgrades on
        prefill-OOM window rows, and paged_no_grow guards."""
        _need_batch_ops()
        from gmlx.cache.kv_cache import BufferedRotatingKVCache, RotatingKVCache
        from gmlx.cache.page_pool import PagePoolOutOfMemoryError
        from gmlx.cache.paged_kv import (
            mark_explicit_commit,
            paged_no_grow,
            prepare_paged_capacity,
        )
        from gmlx.spec.helpers import _buffer_mtp_target_cache

        w = 16
        pool = _make_win_pool(num_layers=1, page_size=128, context_length=512)
        try:
            # 1) Mid-forward OOM during explicit_commit append returns width
            # matching pre-built mask (w - 1 + n) while keeping slack internally.
            lease = pool.create_lease(window_size=w)
            cw = PagedWindowKVCache.create(pool, lease, 0, max_size=w)
            mark_explicit_commit([cw], True)
            k20, v20 = _rand_kv(1, 2, 20, 64, seed=2601)
            cw.update_and_fetch(k20, v20)
            mx.eval(*cw.pool_eval_arrays())
            cw.commit()
            # Pre-build mask for N=1 and N=4 as model forward does before update.
            m1 = cw.make_mask(1)
            assert m1 is None or int(m1.shape[-1]) == w
            orig_ensure = pool.ensure_capacity

            def _oom_ensure(*_a, **_kw):
                raise PagePoolOutOfMemoryError("forced mid-forward OOM")

            pool.ensure_capacity = _oom_ensure  # type: ignore[method-assign]
            try:
                k4, v4 = _rand_kv(1, 2, 4, 64, seed=2602)
                # Force new_off > capacity_rows or shared/rollback path via
                # ensure_capacity trigger on a rollback step.
                cw.trim(1)
                dk, dv = cw.update_and_fetch(k4, v4)
                assert cw._dense_fallback is True
                assert isinstance(cw._dense, BufferedRotatingKVCache)
                assert int(dk.shape[2]) == (w - 1) + 4
                assert int(dv.shape[2]) == (w - 1) + 4
                # Internal slack still allows rolling back 3 rejected draft tokens.
                assert cw.trim(3) == 3
                assert cw.offset == 20
            finally:
                pool.ensure_capacity = orig_ensure  # type: ignore[method-assign]

            # 2) 1-row PagedBatchWindowKVCache over dense-fallback
            # BufferedRotatingKVCache matches window width on both N=1 and N=2
            # (while retaining rollback slack internally).
            bc_fb = PagedBatchWindowKVCache(pool, 0, [cw], w)
            assert cw._dense is not None
            assert int(cw._dense._idx) > w
            assert bc_fb.make_mask(1) is None
            k1_fb, v1_fb = _rand_kv(1, 2, 1, 64, seed=2606)
            dk1_fb, _ = bc_fb.update_and_fetch(k1_fb, v1_fb)
            assert int(dk1_fb.shape[2]) == w
            bm2 = bc_fb.make_mask(2)
            assert bm2 is not None and not isinstance(bm2, str)
            assert int(bm2.shape[-1]) == (w - 1) + 2
            k2_fb, v2_fb = _rand_kv(1, 2, 2, 64, seed=2607)
            dk2_fb, _ = bc_fb.update_and_fetch(k2_fb, v2_fb)
            assert int(dk2_fb.shape[2]) == (w - 1) + 2
            assert bc_fb.trim(2) == 2
            release_prompt_cache([bc_fb])

            # 3) Prefill-OOM plain RotatingKVCache inside PagedBatchWindowKVCache
            # gets upgraded to BufferedRotatingKVCache by _buffer_mtp_target_cache.
            l_pre = pool.create_lease(window_size=w)
            cw_pre = PagedWindowKVCache.create(pool, l_pre, 0, max_size=w)
            k22, v22 = _rand_kv(1, 2, 22, 64, seed=2603)
            cw_pre.update_and_fetch(k22, v22)
            mx.eval(*cw_pre.pool_eval_arrays())
            cw_pre._switch_lease_to_dense()
            assert type(cw_pre._dense) is RotatingKVCache
            bc_pre = PagedBatchWindowKVCache(pool, 0, [cw_pre], w)
            _buffer_mtp_target_cache(
                [bc_pre],
                draft_model=types.SimpleNamespace(
                    config=types.SimpleNamespace(block_size=4)
                ),
                draft_block_size=4,
            )
            assert isinstance(cw_pre._dense, BufferedRotatingKVCache)
            k3, v3 = _rand_kv(1, 2, 3, 64, seed=2604)
            bc_pre.update_and_fetch(k3, v3)
            assert bc_pre.trim(2) == 2
            assert cw_pre.offset == 23
            release_prompt_cache([bc_pre])

            # 3b) Unbounded right_padding (lengths=None) OOM fallback in Fast
            # Path B must preserve existing row history (never pass max_offset=0).
            l_ub0 = pool.create_lease(window_size=w)
            l_ub1 = pool.create_lease(window_size=w)
            cw_ub0 = PagedWindowKVCache.create(pool, l_ub0, 0, max_size=w)
            cw_ub1 = PagedWindowKVCache.create(pool, l_ub1, 0, max_size=w)
            k10_u, v10_u = _rand_kv(1, 2, 10, 64, seed=2608)
            cw_ub0.update_and_fetch(k10_u, v10_u)
            cw_ub1.update_and_fetch(k10_u, v10_u)
            mx.eval(*cw_ub0.pool_eval_arrays(), *cw_ub1.pool_eval_arrays())
            bc_ub = PagedBatchWindowKVCache(pool, 0, [cw_ub0, cw_ub1], w)
            bc_ub.prepare(right_padding=[2, 0])
            # Mark row 0 as needing rollback COW so Fast Path B enters
            # ensure_capacity on a small n=4 step -> triggers _oom_ub.
            l_ub0.trimmed = True
            l_ub0.max_written = 12
            orig_ens2 = pool.ensure_capacity

            def _oom_ub(*_a, **_kw):
                raise PagePoolOutOfMemoryError("forced unbounded rpad OOM")

            pool.ensure_capacity = _oom_ub  # type: ignore[method-assign]
            try:
                k4_u, v4_u = _rand_kv(2, 2, 4, 64, seed=2609)
                bc_ub.update_and_fetch(k4_u, v4_u)
            finally:
                pool.ensure_capacity = orig_ens2  # type: ignore[method-assign]
            assert cw_ub0._dense_fallback is True
            assert cw_ub0.offset == 14
            assert cw_ub0._dense is not None and cw_ub0._dense.keys is not None
            assert _max_abs_diff(cw_ub0._dense.keys[..., :10, :], k10_u) == 0.0
            # Dense fallback memory_profile(token_count) must not raise TypeError.
            mp_w = cw_ub0.memory_profile(16)
            assert mp_w.source_bytes > 0
            release_prompt_cache([bc_ub])

            # 4) paged_no_grow raises on cold admit_lease and max_win_rows overflow
            # without destroying the lease; prepare_paged_capacity admits cold rows.
            l_ng = pool.create_lease(window_size=w)
            cw_ng = PagedWindowKVCache.create(pool, l_ng, 0, max_size=w)
            k2, v2 = _rand_kv(1, 2, 2, 64, seed=2605)
            with paged_no_grow([cw_ng]):
                with pytest.raises(RuntimeError, match="paged_no_grow"):
                    cw_ng.update_and_fetch(k2, v2)
            assert cw_ng._dense_fallback is False
            assert l_ng.admitted is False
            # prepare_paged_capacity admits the cold lease before no_grow.
            prepare_paged_capacity([cw_ng], 4)
            assert l_ng.admitted is True
            assert l_ng.capacity_rows >= 4
            # Exceeding max_win_rows inside paged_no_grow raises RuntimeError too.
            too_big = pool.max_pages_per_row * pool.page_size + 16
            k_big = mx.zeros((1, 2, too_big, 64), dtype=mx.float16)
            with paged_no_grow([cw_ng]):
                with pytest.raises(RuntimeError, match="paged_no_grow"):
                    cw_ng.update_and_fetch(k_big, k_big)
            assert cw_ng._dense_fallback is False
            release_prompt_cache([cw_ng])
            pool.drain()
            assert pool.live_page_count() == 0
            assert pool.pool_unclosed_leases == 0
        finally:
            pool.close()

    def test_batch_kv_right_pad_and_mask_slice_rpad_ordering(self):
        """Verify PagedBatchKVCache.prepare right-pad capping, finalize
        min(_pads) normalization, and _slice_custom_row_mask rpad and decode
        ordering."""
        _need_batch_ops()
        from gmlx.cache.paged_sdpa import _slice_custom_row_mask

        pool = PagePool(
            num_layers=1,
            page_size=128,
            context_length=512,
            budget_bytes=16 * 1024 * 1024,
            pool_kind="dense",
        )
        try:
            r0 = PagedKVCache.create(pool, pool.create_lease(), 0)
            r1 = PagedKVCache.create(pool, pool.create_lease(), 0)
            k_p0, v_p0 = _rand_kv(1, 2, 10, 64, seed=2610)
            k_p1, v_p1 = _rand_kv(1, 2, 4, 64, seed=2611)
            r0.update_and_fetch(k_p0, v_p0)
            r1.update_and_fetch(k_p1, v_p1)
            bc = PagedBatchKVCache(pool, 0, [r0, r1], left_padding=[0, 6])
            bc.prepare(lengths=[4, 8], right_padding=[4, 0])
            # Two chunks of 4: chunk 2 for row 0 is pure right-pad and skipped.
            k_c1, v_c1 = _rand_kv(2, 2, 4, 64, seed=2612)
            k_c2, v_c2 = _rand_kv(2, 2, 4, 64, seed=2613)
            bc.update_and_fetch(k_c1, v_c1)
            assert [int(r.offset) for r in bc.rows] == [14, 8]
            bc.update_and_fetch(k_c2, v_c2)
            assert [int(r.offset) for r in bc.rows] == [14, 12]
            bc.finalize()
            assert [int(r.offset) for r in bc.rows] == [14, 12]
            # min(_pads) was stripped cleanly so at least one row has pad == 0.
            assert min(bc._pads) == 0
            assert int(bc._idx) == max(
                int(r.offset) + p for r, p in zip(bc.rows, bc._pads)
            )
            release_prompt_cache([bc])
            pool.drain()
            assert pool.live_page_count() == 0
        finally:
            pool.close()

        # _slice_custom_row_mask: rpad=2 with k_w=6 and row_len=5 must drop
        # trailing rpad=2 first (leaving 4 columns [0..4]), not skip rpad!
        m_rpad = mx.arange(12, dtype=mx.float16).reshape(1, 1, 2, 6)
        sl_rp = _slice_custom_row_mask(
            m_rpad, 0, 0, 2, 5, 5, 0, 6, rpad=2, is_row_ends_decode=False
        )
        assert sl_rp.shape == (1, 1, 2, 4)
        assert mx.array_equal(sl_rp, m_rpad[..., :4])

        # Multi-query (real_q=2) must not use row_ends decode slicing even if
        # is_row_ends_decode=True, whereas decode (real_q=1) does.
        m_q2 = mx.arange(20, dtype=mx.float16).reshape(1, 1, 2, 10)
        sl_q2 = _slice_custom_row_mask(
            m_q2, 0, 0, 2, 4, 4, 0, 10, rpad=0, is_row_ends_decode=True
        )
        assert sl_q2.shape == (1, 1, 2, 4)
        assert mx.array_equal(sl_q2, m_q2[..., 6:10])
        sl_q1 = _slice_custom_row_mask(
            m_q2[:, :, :1, :], 0, 0, 1, 4, 4, 0, 10, rpad=0, is_row_ends_decode=True
        )
        assert sl_q1.shape == (1, 1, 1, 4)
        assert mx.array_equal(sl_q1, m_q2[:, :, :1, 0:4])

    def test_pool_idle_budget_soft_tails_co_pinned_and_shortfall_pending(self, monkeypatch):
        """Verify _pending_idle_budget marking, Step 1 soft-tail bounds,
        co-pinned callback progression, sibling peer flushing, and step-D
        pending shortfall accounting."""
        _need_batch_ops()
        from gmlx.cache.page_pool import PagePoolOutOfMemoryError
        from gmlx.cache.prefix_cache import SpecPrefixCache
        from gmlx.memory import policy as _policy
        from gmlx.serve.tick_guard import is_memory_error

        # 1) is_memory_error matches PagePoolOutOfMemoryError regardless of text.
        assert is_memory_error(PagePoolOutOfMemoryError("custom pool refusal")) is True

        # 2) _release_lease_now sets _pending_idle_budget, and enforce_idle_budget
        # does not wipe remaining retired soft tails when Step 1 meets budget.
        p_d = PagePool(
            num_layers=1,
            page_size=128,
            context_length=512,
            budget_bytes=4 * 1024 * 1024,
            pool_kind="dense",
        )
        p_w = _make_win_pool(num_layers=1, page_size=128, context_length=512)
        p_d.attach_budget_peer(p_w)
        try:
            ld = p_d.create_lease()
            cd = PagedKVCache.create(p_d, ld, 0)
            k1, v1 = _rand_kv(1, 2, 128, 64, seed=2620)
            cd.update_and_fetch(k1, v1)
            mx.eval(*cd.pool_eval_arrays())
            sp = p_d.capture_span(ld, 128, retire=True)
            assert sp is not None
            p_d._pending_idle_budget = False
            release_prompt_cache([cd])
            assert p_d._pending_idle_budget is True

            # SpecPrefixCache.store marks _pending_idle_budget on span pools.
            l0 = SpecPrefixCache(max_entries=2)
            ld2 = p_d.create_lease()
            cd2 = PagedKVCache.create(p_d, ld2, 0)
            cd2.update_and_fetch(k1, v1)
            mx.eval(*cd2.pool_eval_arrays())
            p_d._pending_idle_budget = False
            l0.store(
                mx.array([[1, 2, 3] + list(range(10, 135))], dtype=mx.int32),
                [cd2],
                mx.zeros((1, 4), dtype=mx.float16),
            )
            assert p_d._pending_idle_budget is True
            release_prompt_cache([cd2])
            l0.clear()
            p_d.drain()
            p_d.drop_empty_extents()

            # Hybrid peer flush in evict_bytes_result with co-pinned L0+L1 spans:
            # cb1 drops the first co-pin (0 pages unpinned, refcount 2 -> 1),
            # cb2 drops the second co-pin (refcount 1 -> 0) on both p_d and p_w,
            # and p_d.evict_bytes_result flushes sibling p_w as well.
            ld_co = p_d.create_lease()
            cd_co = PagedKVCache.create(p_d, ld_co, 0)
            cd_co.update_and_fetch(k1, v1)
            mx.eval(*cd_co.pool_eval_arrays())
            sp_co1 = p_d.capture_span(ld_co, 128, retire=False)
            sp_co2 = p_d.capture_span(ld_co, 128, retire=True)
            assert sp_co1 is not None and sp_co2 is not None
            release_prompt_cache([cd_co])
            sp.release()
            p_d.drain()
            p_d.drop_empty_extents()
            lw = p_w.create_lease(window_size=256)
            cw = PagedWindowKVCache.create(p_w, lw, 0, max_size=256)
            cw.update_and_fetch(k1, v1)
            mx.eval(*cw.pool_eval_arrays())
            sp_w1 = p_w.capture_span(lw, 128, retire=False)
            sp_w2 = p_w.capture_span(lw, 128, retire=True)
            assert sp_w1 is not None and sp_w2 is not None
            release_prompt_cache([cw])
            p_w.drain()
            p_w.drop_empty_extents()
            called_order: list[str] = []

            def _cb_pin_only(_w: int) -> int:
                called_order.append("cb1")
                if not sp_co1._released:
                    sp_co1.release()
                if not sp_w1._released:
                    sp_w1.release()
                return 0

            def _cb_release_spans(_w: int) -> int:
                called_order.append("cb2")
                if not sp_co2._released:
                    sp_co2.release()
                if not sp_w2._released:
                    sp_w2.release()
                return 0

            p_d.register_evict_callback(_cb_pin_only)
            p_d.register_evict_callback(_cb_release_spans)
            slabs_both_before = p_d.slab_bytes() + p_w.slab_bytes()
            freed_co, pend_co = p_d.evict_bytes_result(1024)
            assert called_order == ["cb1", "cb2"]
            assert freed_co == slabs_both_before and pend_co == 0
            assert p_d.live_page_count() == 0
            assert p_w.live_page_count() == 0
        finally:
            p_w.close()
            p_d.close()

        # 3) enforce_idle_budget Step 1 reclaims only enough retired soft tails
        # to meet budget, preserving the second span's soft tail intact.
        p_st = PagePool(
            num_layers=1,
            page_size=128,
            context_length=512,
            budget_bytes=64 * 1024 * 1024,
            pool_kind="dense",
        )
        try:
            k200, v200 = _rand_kv(1, 2, 200, 64, seed=2621)
            lst1 = p_st.create_lease()
            cst1 = PagedKVCache.create(p_st, lst1, 0)
            cst1.update_and_fetch(k200, v200)
            mx.eval(*cst1.pool_eval_arrays())
            sp_st1 = p_st.capture_span(lst1, 200, retire=True)
            assert sp_st1 is not None
            orig_tail1 = list(sp_st1.soft_tail)
            assert len(orig_tail1) > 0
            release_prompt_cache([cst1])

            lst2 = p_st.create_lease()
            cst2 = PagedKVCache.create(p_st, lst2, 0)
            cst2.update_and_fetch(k200, v200)
            mx.eval(*cst2.pool_eval_arrays())
            sp_st2 = p_st.capture_span(lst2, 200, retire=True)
            assert sp_st2 is not None
            orig_tail2 = list(sp_st2.soft_tail)
            assert len(orig_tail2) > 0
            release_prompt_cache([cst2])
            p_st.drain()
            # Budget one page below current pool_bytes() so Step 1 drops only
            # one soft-tail page instead of draining both spans' soft tails.
            cur_pb = p_st.pool_bytes()
            p_st._budget_bytes_override = max(0, cur_pb - p_st.bytes_per_page)
            p_st.enforce_idle_budget()
            assert p_st.pool_bytes() <= p_st._budget_bytes_override
            assert len(sp_st1.soft_tail) + len(sp_st2.soft_tail) == (
                len(orig_tail1) + len(orig_tail2) - 1
            )
            assert list(sp_st2.soft_tail) == orig_tail2
            # has_flushable_work stays False when only _pending_idle_budget is set.
            p_st._pending_idle_budget = True
            assert p_st.has_flushable_work() is False
            # Dense-fallback PagedKVCache.memory_profile(token_count) works too.
            l_mp = p_st.create_lease()
            c_mp = PagedKVCache.create(p_st, l_mp, 0)
            c_mp.set_pending_span(sp_st2, 200)
            from gmlx.cache.snapshot import _layer_has_content

            assert _layer_has_content(c_mp) is True
            c_mp._switch_lease_to_dense()
            assert c_mp.memory_profile(16).source_bytes > 0
            release_prompt_cache([c_mp])
            sp_st1.release()
            sp_st2.release()
            p_st.drain()
            assert p_st.live_page_count() == 0
        finally:
            p_st.close()

        # 4) cover_admission_shortfall: step-D pending_bytes is reported as
        # waiting_async=True / made_progress=False (not inflated freed_d).
        monkeypatch.setattr(_policy, "_mlx_cache_bytes", lambda: 0)
        monkeypatch.setattr("gmlx.memory.reclaim.peer_pending_bytes", lambda: 0)
        monkeypatch.setattr("gmlx.memory.reclaim.peer_reclaimable_bytes", lambda: 0)
        monkeypatch.setattr("gmlx.memory.reclaim.snapshot_store", lambda: None)
        monkeypatch.setattr(
            "gmlx.memory.reclaim.run_step_d",
            lambda _need, **_kw: (0, 2_000_000),
        )
        fake_gen = types.SimpleNamespace(
            _generation_batch=None,
            apc_manager=types.SimpleNamespace(reclaimable_bytes=lambda: 2_000_000),
            kv_pool=None,
            model=None,
        )
        made_prog, waiting_async = _policy.cover_admission_shortfall(
            fake_gen, short_bytes=1_000_000
        )
        assert made_prog is False
        assert waiting_async is True

    def test_apc_harvest_snapshot_race_and_exact_offset_guards(self, monkeypatch):
        """Verify window harvest rejection, diffusion pool refusal, L0 span
        max_size preservation, 6-tuple BufferedRotatingKVCache round-trips,
        exact offset validation, and concurrent _Snap.release() safety."""
        _need_batch_ops()
        from gmlx._vendor.mlx_vlm import apc as _apc
        from gmlx.cache.apc_manager import GmlxAPCManager
        from gmlx.cache.kv_cache import (
            ArraysCache,
            BufferedRotatingKVCache,
            RotatingKVCache,
        )
        from gmlx.cache.paged_kv import build_page_pool_for_model
        from gmlx.cache.snapshot import (
            _Snap,
            _ckpt_retirement,
            ckpt_layout,
        )
        from gmlx.serve.patches.apc import install_apc_lone_harvest

        monkeypatch.setattr(
            _apc,
            "harvest_blocks_from_batch_cache",
            _apc.harvest_blocks_from_batch_cache,
        )
        monkeypatch.setattr(
            _apc,
            "_kq_lone_harvest",
            getattr(_apc, "_kq_lone_harvest", False),
            raising=False,
        )

        # 1) Diffusion model refuses paging upfront.
        class _FakeDiffusion:
            config = types.SimpleNamespace(canvas_length=128)
            language_model = types.SimpleNamespace(generate=lambda *a, **kw: None)

            def make_cache(self):
                return [KVCache()]

        assert (
            build_page_pool_for_model(
                _FakeDiffusion(), env={"GMLX_KV_PAGED": "all"}, context_length=512
            )
            is None
        )

        # 2) Both vendor and patched harvest_blocks_from_batch_cache reject
        # window caches upfront.
        mgr = GmlxAPCManager(num_blocks=16, block_size=128)
        rot = RotatingKVCache(max_size=128, keep=0)
        k128, v128 = _rand_kv(1, 2, 128, 64, seed=2630)
        rot.update_and_fetch(k128, v128)
        assert _apc.harvest_blocks_from_batch_cache(mgr, [rot], list(range(128))) == []
        install_apc_lone_harvest()
        assert _apc.harvest_blocks_from_batch_cache(mgr, [rot], list(range(128))) == []

        pw_pool = _make_win_pool(num_layers=2, page_size=128, context_length=512)
        try:
            lw = pw_pool.create_lease(window_size=128)
            w0 = PagedWindowKVCache.create(pw_pool, lw, 0, max_size=64)
            w1 = PagedWindowKVCache.create(pw_pool, lw, 1, max_size=128)
            w0.update_and_fetch(k128, v128)
            mx.eval(*w0.pool_eval_arrays())
            assert (
                _apc.harvest_blocks_from_batch_cache(
                    mgr, [w0], list(range(128))
                )
                == []
            )
            # capture_l0_span preserves per-layer max_size (64 vs 128).
            l0_sp = w0.capture_l0_span()
            assert l0_sp is not None
            assert l0_sp.max_size == 64
            l0_sp.release()

            # _store_exact_paged rejects per-layer offset mismatch (w0=128, w1=0).
            mgr.exact_cache_min_tokens = 16
            assert mgr.store_exact_cache(list(range(128)), [w0, w1]) is False
            release_prompt_cache([w0, w1])

            # 3) 6-tuple BufferedRotatingKVCache snapshot round-trip.
            buf_r = BufferedRotatingKVCache(max_size=16, keep=0)
            k20, v20 = _rand_kv(1, 2, 20, 64, seed=2631)
            buf_r.update_and_fetch(k20, v20)
            b_state = buf_r.state
            b_meta = buf_r.meta_state
            assert len(b_meta) == 6
            cw_fs = PagedWindowKVCache.from_state(b_state, b_meta)
            assert isinstance(cw_fs, BufferedRotatingKVCache)
            assert cw_fs.offset == 20
            assert _max_abs_diff(cw_fs.keys, k20) == 0.0
            lw2 = pw_pool.create_lease(window_size=16)
            cw_pr = PagedWindowKVCache.create(pw_pool, lw2, 0, max_size=16)
            cw_pr.prefix_cache_restore({"state": b_state, "meta_state": b_meta})
            assert cw_pr.offset == 20
            mk_pr, _ = cw_pr.state
            assert _max_abs_diff(mk_pr, k20[..., -16:, :]) == 0.0
            release_prompt_cache([cw_pr])
            pw_pool.drain()
            assert pw_pool.live_page_count() == 0
        finally:
            pw_pool.close()

        # 4) _ckpt_retirement copies list(states_s) before releasing _RING_LOCK
        # so a concurrent _Snap.release() does not empty the states being stored.
        mgr_r = GmlxAPCManager(num_blocks=32, block_size=128)
        k_r, v_r = _rand_kv(1, 2, 128, 64, seed=2632)
        kc_r = KVCache()
        kc_r.update_and_fetch(k_r, v_r)
        arr_r = ArraysCache(size=1)
        arr_r.cache[0] = mx.ones((1, 4), dtype=mx.float16)
        mx.eval(kc_r.keys, kc_r.values, arr_r.cache[0])
        arr_snap = ArraysCache(size=1)
        arr_snap.cache[0] = mx.ones((1, 4), dtype=mx.float16)
        mx.eval(arr_snap.cache[0])
        snap_obj = _Snap((128, [arr_snap]))
        snap_obj.seq = 1
        snap_obj.size = 8
        snap_obj._released = False
        orig_store = mgr_r.store_kv_blocks

        def _release_snap_mid_store(*args, **kwargs):
            snap_obj.release()
            return orig_store(*args, **kwargs)

        mgr_r.store_kv_blocks = _release_snap_mid_store  # type: ignore[method-assign]
        layout_r = tuple(ckpt_layout([kc_r, arr_r], 128) or ())
        stored_n = _ckpt_retirement(
            mgr_r,
            list(range(1, 141)),
            [kc_r, arr_r],
            extra_hash=0,
            max_len=128,
            decode_snaps=[snap_obj],
            layout=layout_r,
        )
        assert stored_n == 128
        mgr_r.clear()

    def test_full_pool_batch_pad_join_buffer_detach_and_exact_guards(
        self, monkeypatch
    ):
        """Verify full-pool batch dense-fallback mask width, rollback _can_trim
        fast path, _materialize_shared_kv detachment, ragged memory_profile,
        mid-pad ingest_dense_stack, trim_rows min(_pads), SwitchRouterCache
        truncation, and exact overwrite / released-snap guards."""
        _need_batch_ops()
        from gmlx._vendor.mlx_vlm import apc as _apc
        from gmlx.cache.apc_manager import GmlxAPCManager
        from gmlx.cache.kv_cache import (
            BatchKVCache,
            BatchRotatingKVCache,
            BufferedRotatingKVCache,
        )
        from gmlx.cache.paged_kv import ingest_dense_stack_for_paged_batch
        from gmlx.cache.snapshot import _Snap, retirement_store
        from gmlx.models.gemma4.language import (
            LanguageModel as Gemma4LM,
            TextConfig as Gemma4TextConfig,
        )
        from gmlx.models.granite_switch.model import SwitchRouterCache
        from gmlx.spec.ckpt import _batched_ckpt_retire_suppressed
        from gmlx.spec.helpers import _buffer_mtp_target_cache
        from gmlx.spec.speculative import _materialize_shared_kv

        # 1) Full-pool all-dense-fallback PagedBatchWindowKVCache step crossing W:
        # verify both unbound raw-tensor (_pad_step_kv) and bound PagedKVView
        # (paged_attention with _last_step_dense_kv) match reference RotatingKVCache.
        w = 16
        k20, v20 = _rand_kv(2, 2, 20, 64, seed=2701)
        q20, _ = _rand_kv(2, 2, 20, 64, seed=2702)
        k4, v4 = _rand_kv(2, 2, 4, 64, seed=2703)
        q4, _ = _rand_kv(2, 2, 4, 64, seed=2704)

        ref0, ref1 = RotatingKVCache(max_size=w), RotatingKVCache(max_size=w)
        rk20_0, rv20_0 = ref0.update_and_fetch(k20[0:1], v20[0:1])
        rk20_1, rv20_1 = ref1.update_and_fetch(k20[1:2], v20[1:2])
        ref_m20 = ref0.make_mask(20, window_size=w)
        # Reconstruct pre-step mask width via create_causal_mask matching step 20 and 4.
        del ref_m20
        from gmlx.cache.kv_cache import create_causal_mask

        cm20 = create_causal_mask(20, offset=0, window_size=w)
        ref_out20 = mx.concatenate(
            [
                mx.fast.scaled_dot_product_attention(
                    q20[0:1], rk20_0, rv20_0, scale=64.0**-0.5, mask=cm20
                ),
                mx.fast.scaled_dot_product_attention(
                    q20[1:2], rk20_1, rv20_1, scale=64.0**-0.5, mask=cm20
                ),
            ],
            axis=0,
        )
        rk4_0, rv4_0 = ref0.update_and_fetch(k4[0:1], v4[0:1])
        rk4_1, rv4_1 = ref1.update_and_fetch(k4[1:2], v4[1:2])
        cm4 = create_causal_mask(4, offset=w - 1, window_size=w)
        ref_out4 = mx.concatenate(
            [
                mx.fast.scaled_dot_product_attention(
                    q4[0:1], rk4_0, rv4_0, scale=64.0**-0.5, mask=cm4
                ),
                mx.fast.scaled_dot_product_attention(
                    q4[1:2], rk4_1, rv4_1, scale=64.0**-0.5, mask=cm4
                ),
            ],
            axis=0,
        )
        mx.eval(ref_out20, ref_out4)

        # Case A: unbound pool (layer_streams is None) -> raw tensors via _pad_step_kv.
        p_unb = _make_win_pool(num_layers=1, page_size=128, context_length=512)
        try:
            u0 = PagedWindowKVCache.create(p_unb, p_unb.create_lease(window_size=w), 0, w)
            u1 = PagedWindowKVCache.create(p_unb, p_unb.create_lease(window_size=w), 0, w)
            u0._switch_lease_to_dense()
            u1._switch_lease_to_dense()
            bc_unb = PagedBatchWindowKVCache(p_unb, 0, [u0, u1], w)
            m20_u = bc_unb.make_mask(20)
            fk20_u, fv20_u = bc_unb.update_and_fetch(k20, v20)
            assert isinstance(fk20_u, mx.array) and int(fk20_u.shape[2]) == 20
            out20_u = mx.fast.scaled_dot_product_attention(
                q20, fk20_u, fv20_u, scale=64.0**-0.5, mask=m20_u
            )
            m4_u = bc_unb.make_mask(4)
            fk4_u, fv4_u = bc_unb.update_and_fetch(k4, v4)
            assert isinstance(fk4_u, mx.array) and int(fk4_u.shape[2]) == (w - 1) + 4
            out4_u = mx.fast.scaled_dot_product_attention(
                q4, fk4_u, fv4_u, scale=64.0**-0.5, mask=m4_u
            )
            mx.eval(out20_u, out4_u)
            assert _max_abs_diff(out20_u, ref_out20) < 1e-4
            assert _max_abs_diff(out4_u, ref_out4) < 1e-4
            release_prompt_cache([bc_unb])
        finally:
            p_unb.close()

        # Case B: bound pool with admit_lease OOM -> PagedKVView through paged_attention.
        p_full = _make_win_pool(num_layers=1, page_size=128, context_length=512)
        p_full.admit_lease = lambda *_a, **_kw: (_ for _ in ()).throw(  # type: ignore[method-assign]
            PagePoolOutOfMemoryError("full window pool")
        )
        try:
            r0 = PagedWindowKVCache.create(p_full, p_full.create_lease(window_size=w), 0, w)
            r1 = PagedWindowKVCache.create(p_full, p_full.create_lease(window_size=w), 0, w)
            bc_full = PagedBatchWindowKVCache(p_full, 0, [r0, r1], w)
            m20 = bc_full.make_mask(20)
            fk20, fv20 = bc_full.update_and_fetch(k20, v20)
            assert isinstance(fk20, PagedKVView) and isinstance(fv20, PagedKVView)
            out20 = paged_attention(q20, bc_full, 64.0**-0.5, mask=m20)
            m4 = bc_full.make_mask(4)
            fk4, fv4 = bc_full.update_and_fetch(k4, v4)
            assert isinstance(fk4, PagedKVView) and isinstance(fv4, PagedKVView)
            out4 = paged_attention(q4, bc_full, 64.0**-0.5, mask=m4)
            mx.eval(out20, out4)
            assert _max_abs_diff(out20, ref_out20) < 1e-4
            assert _max_abs_diff(out4, ref_out4) < 1e-4
            # Upgrade prefill-OOM rows via _buffer_mtp_target_cache -> rollback works.
            _buffer_mtp_target_cache(
                [bc_full],
                types.SimpleNamespace(config=types.SimpleNamespace(block_size=4)),
                4,
            )
            assert isinstance(r0._dense, BufferedRotatingKVCache)
            assert isinstance(r1._dense, BufferedRotatingKVCache)
            k3, v3 = _rand_kv(2, 2, 3, 64, seed=2705)
            bc_full.update_and_fetch(k3, v3)
            assert bc_full.trim(2) == 2
            release_prompt_cache([bc_full])
        finally:
            p_full.close()

        # 2) Gemma 4 rollback skips .offset.max().item() on caches without _can_trim.
        cfg_g = Gemma4TextConfig(
            model_type="gemma4_text",
            hidden_size=64,
            num_hidden_layers=2,
            num_kv_shared_layers=0,
            intermediate_size=128,
            num_attention_heads=2,
            num_key_value_heads=2,
            num_global_key_value_heads=2,
            head_dim=64,
            global_head_dim=64,
            vocab_size=64,
            sliding_window=16,
            layer_types=["sliding_attention", "full_attention"],
            hidden_size_per_layer_input=0,
            rope_parameters={
                "sliding_attention": {"rope_theta": 10000.0, "rope_type": "default"},
                "full_attention": {"rope_theta": 10000.0, "rope_type": "default"},
            },
        )
        lm_g = Gemma4LM(cfg_g)

        class _NoReadOffsetCache:
            def __init__(self):
                self.trimmed = 0

            @property
            def offset(self):
                raise AssertionError("offset read on cache without _can_trim")

            def trim(self, n):
                self.trimmed += n
                return n

        nc = _NoReadOffsetCache()
        lm_g.rollback_speculative_cache([nc], None, accepted=0, block_size=3)
        assert nc.trimmed == 2

        # 3) _materialize_shared_kv(left_align=True, detach=True) detaches B=1
        # uncopied tensors so source buffer mutation/release cannot alias.
        k_orig = mx.ones((1, 2, 4, 8), dtype=mx.float16)
        v_orig = mx.ones((1, 2, 4, 8), dtype=mx.float16) * 2.0
        mx.eval(k_orig, v_orig)
        det = _materialize_shared_kv(
            {"full_attention": (k_orig, v_orig)},
            left_align=True,
            left_padding=mx.array([0], dtype=mx.int32),
            kv_valid_len=mx.array([4], dtype=mx.int32),
            detach=True,
        )
        dk_d, dv_d = det["full_attention"]
        assert dk_d is not k_orig and dv_d is not v_orig
        assert _max_abs_diff(dk_d, k_orig) == 0.0

        # 4) make_warm_batch_kv_cache_multi submit-before-release + ragged
        # memory_profile + mid-pad all_cold ingest + trim_rows min(_pads).
        monkeypatch.setenv("GMLX_KV_PAGED_AUDIT", "1")
        p_d = PagePool(
            num_layers=1,
            page_size=128,
            context_length=512,
            budget_bytes=16 * 1024 * 1024,
            pool_kind="dense",
        )
        p_w = _make_win_pool(num_layers=1, page_size=128, context_length=512)
        try:
            k64, v64 = _rand_kv(1, 2, 64, 64, seed=2710)
            c_src = PagedKVCache.create(p_d, p_d.create_lease(), 0)
            c_src.update_and_fetch(k64, v64)
            mx.eval(*c_src.pool_eval_arrays())
            picks = [{"warm_cache": [c_src], "prefix_len": 64}, None]
            merged_b, mp_len = _apc.make_warm_batch_kv_cache_multi(picks, num_layers=1)
            assert mp_len == 64
            # Immediately release + audit-fill source slabs before evaluating merged_b.
            release_prompt_cache([c_src])
            p_d.drain()
            assert p_d.live_page_count() == 0
            mx.eval(merged_b[0].keys, merged_b[0].values)
            assert _max_abs_diff(merged_b[0].keys[0:1, :, :64, :], k64) == 0.0

            # Ragged PagedBatchKVCache.memory_profile reports aggregate B-row rate.
            ra = PagedKVCache.create(p_d, p_d.create_lease(), 0)
            rb = PagedKVCache.create(p_d, p_d.create_lease(), 0)
            k200, v200 = _rand_kv(1, 2, 200, 64, seed=2711)
            k20_r, v20_r = _rand_kv(1, 2, 20, 64, seed=2712)
            ra.update_and_fetch(k200, v200)
            rb.update_and_fetch(k20_r, v20_r)
            pb_rag = PagedBatchKVCache.merge([ra, rb])
            mp_rag = pb_rag.memory_profile(200)
            assert abs(mp_rag.bytes_per_token - (pb_rag.nbytes / 220.0) * 2.0) < 1e-3
            release_prompt_cache([pb_rag])

            # Mid-pad all_cold BatchKVCache / BatchRotatingKVCache ingest keeps
            # remaining padding [6, 2], not raw [10, 6].
            cb_d = BatchKVCache([10, 6])
            cb_d._idx = 4
            cb_d.offset = mx.array([-6, -2], dtype=mx.int32)
            tmpl_d = PagedBatchKVCache(
                p_d, 0, [PagedKVCache.create(p_d, p_d.create_lease(), 0)]
            )
            ing_d = ingest_dense_stack_for_paged_batch([tmpl_d], [cb_d])
            assert ing_d is not None
            assert list(ing_d[0]._query_left_pad) == [6, 2]
            release_prompt_cache([tmpl_d])
            release_prompt_cache(ing_d)

            cb_w = BatchRotatingKVCache(16, [10, 6])
            cb_w._idx = 4
            cb_w.offset = mx.array([-6, -2], dtype=mx.int32)
            tmpl_w = PagedBatchWindowKVCache(
                p_w,
                0,
                [PagedWindowKVCache.create(p_w, p_w.create_lease(window_size=16), 0, 16)],
                16,
            )
            ing_w = ingest_dense_stack_for_paged_batch([tmpl_w], [cb_w])
            assert ing_w is not None
            assert list(ing_w[0]._query_left_pad) == [6, 2]
            release_prompt_cache([tmpl_w])
            release_prompt_cache(ing_w)

            # PagedBatchWindowKVCache.trim_rows strips min(_pads) from _pads and _idx.
            wr0 = PagedWindowKVCache.create(p_w, p_w.create_lease(window_size=64), 0, 64)
            wr1 = PagedWindowKVCache.create(p_w, p_w.create_lease(window_size=64), 0, 64)
            k20_t, v20_t = _rand_kv(1, 2, 20, 64, seed=2713)
            wr0.update_and_fetch(k20_t, v20_t)
            wr1.update_and_fetch(k20_t, v20_t)
            pb_tr = PagedBatchWindowKVCache.merge([wr0, wr1])
            pb_tr.trim_rows([2, 0])
            pb_tr.trim_rows([0, 2])
            assert min(pb_tr._pads) == 0
            assert int(pb_tr._idx) == 18
            release_prompt_cache([pb_tr])

            # SwitchRouterCache LCP-truncated exact retirement succeeds under paged KV.
            mgr_sw = GmlxAPCManager(num_blocks=16, block_size=128)
            mgr_sw.exact_cache_min_tokens = 8
            mgr_sw.kv_pool = p_d
            pc_sw = PagedKVCache.create(p_d, p_d.create_lease(), 0)
            rc_sw = SwitchRouterCache()
            k32, v32 = _rand_kv(1, 2, 32, 64, seed=2714)
            pc_sw.update_and_fetch(k32, v32)
            rc_sw.update_and_fetch(k32, v32)
            mx.eval(*pc_sw.pool_eval_arrays(), rc_sw.keys, rc_sw.values)
            stored_sw = retirement_store(
                mgr_sw,
                "exact",
                list(range(1, 33)),
                [pc_sw, rc_sw],
                row=0,
                max_len=16,
            )
            assert stored_sw == 16
            release_prompt_cache([pc_sw])
            mgr_sw.clear()

            # _batched_ckpt_retire_suppressed ignores released snapshots.
            from gmlx.cache import retire_key as _rk

            monkeypatch.setattr(_rk, "next_turn_lcp", lambda *_a, **_kw: 16)
            rel_snap = _Snap((16, []))
            rel_snap._released = True
            c_sup = KVCache()
            c_sup.update_and_fetch(k32, v32)
            mx.eval(c_sup.keys, c_sup.values)
            mgr_sup = GmlxAPCManager(num_blocks=16, block_size=128)
            stash_rel = {
                "mode": "ckpt",
                "manager": mgr_sup,
                "render_ctx": object(),
                "full_ids": list(range(1, 32)),
                "gen": [32],
                "snaps": [rel_snap],
                "extra_hash": 0,
                "layout": ("kv",),
            }
            # Released snap at 16 is ignored so suppression returns True.
            assert _batched_ckpt_retire_suppressed(stash_rel, [c_sup], 0) is True

            # PagedWindowKVCache.from_state submits owned_copy before source release.
            p_wa = PagePool(
                num_layers=1,
                page_size=128,
                context_length=512,
                budget_bytes=16 * 1024 * 1024,
                pool_kind="window",
            )
            try:
                wc_src = PagedWindowKVCache.create(
                    p_wa, p_wa.create_lease(window_size=64), 0, 64
                )
                k40, v40 = _rand_kv(1, 2, 40, 64, seed=2715)
                wc_src.update_and_fetch(k40, v40)
                mx.eval(*wc_src.pool_eval_arrays())
                st_w = wc_src.state
                rot_clone = PagedWindowKVCache.from_state(st_w, wc_src.meta_state)
                release_prompt_cache([wc_src])
                p_wa.drain()
                assert p_wa.live_page_count() == 0
                mx.eval(rot_clone.keys, rot_clone.values)
                assert _max_abs_diff(rot_clone.keys[:, :, :40, :], k40) == 0.0
            finally:
                p_wa.close()

            # _store_kv_blocks_copy_body overwrites an existing paged exact entry
            # and releases its PageSpan without leaking pages.
            mgr_ow = GmlxAPCManager(num_blocks=16, block_size=128)
            mgr_ow.exact_cache_min_tokens = 128
            mgr_ow.exact_cache_guard_tokens = 0
            mgr_ow._layer_major_memory_min_tokens = 128
            mgr_ow.kv_pool = p_d
            k128, v128 = _rand_kv(1, 2, 128, 64, seed=2716)
            pc_ow = PagedKVCache.create(p_d, p_d.create_lease(), 0)
            pc_ow.update_and_fetch(k128, v128)
            mx.eval(*pc_ow.pool_eval_arrays())
            toks128 = list(range(100, 228))
            assert mgr_ow.store_exact_cache(toks128, [pc_ow]) is True
            release_prompt_cache([pc_ow])
            p_d.drain()
            assert p_d.live_page_count() == 1
            mgr_ow.store_kv_blocks(toks128, [k128], [v128])
            p_d.drain()
            assert p_d.live_page_count() == 0
            mgr_ow.clear()

            # diffusion_gemma._cache_state returns temporally ordered K/V on
            # rotated BatchRotatingKVCache buffers.
            from gmlx._vendor.mlx_vlm.models.diffusion_gemma.language import (
                _cache_state as _dg_cache_state,
            )

            br_dg = BatchRotatingKVCache(8, [0, 0])
            k_dg1 = mx.arange(12, dtype=mx.float32).reshape(1, 1, 12, 1)
            k_dg = mx.concatenate([k_dg1, k_dg1 + 100.0], axis=0)
            br_dg.update_and_fetch(k_dg[:, :, :6, :], k_dg[:, :, :6, :])
            for t_i in range(6, 12):
                br_dg.update_and_fetch(
                    k_dg[:, :, t_i : t_i + 1, :], k_dg[:, :, t_i : t_i + 1, :]
                )
            assert br_dg.rotated is True
            dg_st = _dg_cache_state(br_dg)
            assert dg_st is not None
            mx.eval(dg_st[0])
            got0 = [int(x) for x in dg_st[0][0, 0, :, 0].tolist()]
            assert got0 == [4, 5, 6, 7, 8, 9, 10, 11]

            # _buffer_mtp_target_cache(..., paged_fallback_only=True) preserves
            # 1-row BatchRotatingKVCache filterability while still upgrading
            # dense-fallback PagedWindowKVCache rows to BufferedRotatingKVCache.
            br_one = BatchRotatingKVCache(16, [0])
            k8, v8 = _rand_kv(1, 2, 8, 64, seed=2717)
            br_one.update_and_fetch(k8, v8)
            rot_plain = RotatingKVCache(max_size=16)
            rot_plain.update_and_fetch(k8, v8)
            pw_fb = PagedWindowKVCache.create(
                p_w, p_w.create_lease(window_size=16), 0, 16
            )
            pw_fb._switch_lease_to_dense()
            pw_fb.update_and_fetch(k8, v8)
            stack_fb = [br_one, rot_plain, pw_fb]
            _buffer_mtp_target_cache(
                stack_fb,
                types.SimpleNamespace(config=types.SimpleNamespace(block_size=4)),
                4,
                paged_fallback_only=True,
            )
            assert stack_fb[0] is br_one and hasattr(stack_fb[0], "filter")
            assert stack_fb[1] is rot_plain
            assert isinstance(pw_fb._dense, BufferedRotatingKVCache)
            release_prompt_cache([pw_fb])

            # Vendor _mtp_rounds_batch re-reads prefix-aligned shared KV on
            # ragged paged sliding-window batches (left_padding=None) and
            # clears explicit_commit + releases drafter shared KV on exit.
            from gmlx._vendor.mlx_vlm.speculative.mtp import _mtp_rounds_batch

            pw_r0 = PagedWindowKVCache.create(
                p_w, p_w.create_lease(window_size=16), 0, 16
            )
            pw_r1 = PagedWindowKVCache.create(
                p_w, p_w.create_lease(window_size=16), 0, 16
            )
            k30, v30 = _rand_kv(1, 2, 30, 64, seed=2718)
            k20_m, v20_m = _rand_kv(1, 2, 20, 64, seed=2719)
            pw_r0.update_and_fetch(k30, v30)
            pw_r1.update_and_fetch(k20_m, v20_m)
            mx.eval(*pw_r0.pool_eval_arrays(), *pw_r1.pool_eval_arrays())
            pb_mtp = PagedBatchWindowKVCache.merge([pw_r0, pw_r1])
            seen_lp = []
            released_skv = [False]

            class _StubMtpDraft:
                config = types.SimpleNamespace(block_size=2)
                accept_lens = [1]

                def reset(self, *_a, **_kw):
                    pass

                def set_shared_kv(self, skv, **kw):
                    seen_lp.append((dict(skv), kw.get("left_padding")))

                def release_shared_kv(self):
                    released_skv[0] = True

            lm_mtp = types.SimpleNamespace(
                model=types.SimpleNamespace(
                    layers=[types.SimpleNamespace(layer_type="sliding_attention")],
                    first_kv_shared_layer_idx=1,
                )
            )
            # max_tokens=1 exits cleanly right after initial set_shared_kv.
            list(
                _mtp_rounds_batch(
                    lm_mtp,
                    _StubMtpDraft(),
                    [pb_mtp],
                    mx.zeros((2, 1, 8), dtype=mx.float16),
                    {
                        "sliding_attention": (
                            mx.zeros((2, 2, 16, 64)),
                            mx.zeros((2, 2, 16, 64)),
                        )
                    },
                    first_bonus=mx.array([1, 2], dtype=mx.int32),
                    max_tokens=1,
                    sampler=lambda x: mx.argmax(x, axis=-1),
                    draft_block_size=2,
                    token_dtype=mx.int32,
                    eos_token_ids=set(),
                    row_ids=[0, 1],
                )
            )
            assert len(seen_lp) == 1
            assert seen_lp[0][1] is None
            assert released_skv[0] is True
            assert pw_r0.lease.explicit_commit is False
            assert pw_r1.lease.explicit_commit is False
            release_prompt_cache([pb_mtp])

            # stream_generate early exit (0 tokens) with prompt_cache_state
            # closes gen and releases owned paged tracked_cache.
            from gmlx._vendor.mlx_vlm.generate import dispatch as _disp

            pc_disp = PagedKVCache.create(p_d, p_d.create_lease(), 0)
            pc_disp.update_and_fetch(k8, v8)
            mx.eval(*pc_disp.pool_eval_arrays())
            assert p_d.live_page_count() > 0
            gen_closed = [False]

            def _empty_gen_step(*_a, **_kw):
                try:
                    if False:
                        yield (0, None)
                finally:
                    gen_closed[0] = True

            class _StubPromptState:
                cache = None

                def find_prefix_length(self, _ids):
                    return 0

                def update(self, *_a):
                    raise AssertionError("update must not run on 0-token exit")

            stub_tok = types.SimpleNamespace(
                stopping_criteria=lambda _t: False,
                thinking_budget_criteria=None,
            )
            stub_proc = types.SimpleNamespace(
                tokenizer=stub_tok,
                detokenizer=types.SimpleNamespace(
                    reset=lambda: None,
                    add_token=lambda *_a, **_kw: None,
                    finalize=lambda: None,
                    last_segment="",
                ),
            )
            import contextlib

            stub_model = types.SimpleNamespace(
                config=types.SimpleNamespace(model_type="llama"),
                language_model=types.SimpleNamespace(),
            )
            with monkeypatch.context() as mp_d:
                mp_d.setattr(_disp, "wired_limit", lambda *_a, **_kw: contextlib.nullcontext())
                mp_d.setattr(_disp, "generate_step", _empty_gen_step)
                mp_d.setattr(
                    _disp, "make_streaming_detokenizer", lambda _p: stub_proc.detokenizer
                )
                mp_d.setattr(
                    _disp.cache, "make_prompt_cache", lambda *_a, **_kw: [pc_disp]
                )
                out_sg = list(
                    _disp.stream_generate(
                        stub_model,
                        stub_proc,
                        "hi",
                        input_ids=mx.array([[1, 2, 3]]),
                        prompt_cache_state=_StubPromptState(),
                    )
                )
            assert len(out_sg) == 1 and out_sg[0].generation_tokens == 0
            assert gen_closed[0] is True
            p_d.drain()
            assert p_d.live_page_count() == 0

            # 5) Single-row (len(picks) == 1) make_warm_batch_kv_cache_multi
            # detaches single-run paged slab views via owned_copy before release.
            c_one = PagedKVCache.create(p_d, p_d.create_lease(), 0)
            c_one.update_and_fetch(k64, v64)
            mx.eval(*c_one.pool_eval_arrays())
            merged_one, mp_one = _apc.make_warm_batch_kv_cache_multi(
                [{"warm_cache": [c_one], "prefix_len": 64}], num_layers=1
            )
            assert mp_one == 64
            release_prompt_cache([c_one])
            p_d.drain()
            assert p_d.live_page_count() == 0
            mx.eval(merged_one[0].keys, merged_one[0].values)
            assert _max_abs_diff(merged_one[0].keys[0:1, :, :64, :], k64) == 0.0

            # 6) PagedBatchWindowKVCache._pad_step_kv handles take == 0 rows
            # (both all-zero offset and mixed offset > 0 with take == 0).
            p_u2 = _make_win_pool(num_layers=1, page_size=128, context_length=512)
            try:
                z0 = PagedWindowKVCache.create(p_u2, p_u2.create_lease(window_size=16), 0, 16)
                z1 = PagedWindowKVCache.create(p_u2, p_u2.create_lease(window_size=16), 0, 16)
                z0._switch_lease_to_dense()
                z1._switch_lease_to_dense()
                bc_z = PagedBatchWindowKVCache(p_u2, 0, [z0, z1], 16, left_padding=[10, 10])
                k6_z, v6_z = _rand_kv(2, 2, 6, 64, seed=2720)
                m6_z = bc_z.make_mask(6)
                fk6_z, fv6_z = bc_z.update_and_fetch(k6_z, v6_z)
                assert isinstance(fk6_z, mx.array) and int(fk6_z.shape[2]) == 6
                q6_z, _ = _rand_kv(2, 2, 6, 64, seed=2721)
                out6_z = mx.fast.scaled_dot_product_attention(
                    q6_z, fk6_z, fv6_z, scale=64.0**-0.5, mask=m6_z
                )
                mx.eval(out6_z)
                # Next step: row 0 writes 8 tokens, then row 1 stays at take == 0
                # while row 0 has offset > 0 and take == 0 via valid_ends cap.
                bc_z2 = PagedBatchWindowKVCache(p_u2, 0, [
                    PagedWindowKVCache.create(p_u2, p_u2.create_lease(window_size=16), 0, 16),
                    PagedWindowKVCache.create(p_u2, p_u2.create_lease(window_size=16), 0, 16),
                ], 16)
                bc_z2.rows[0]._switch_lease_to_dense()
                bc_z2.rows[1]._switch_lease_to_dense()
                bc_z2.update_and_fetch(k6_z, v6_z)
                bc_z2._valid_ends = [6, 12]
                fk6_m, fv6_m = bc_z2.update_and_fetch(k6_z, v6_z)
                assert isinstance(fk6_m, mx.array) and int(fk6_m.shape[2]) == 12
                mx.eval(fk6_m)
                # Row 0 (take == 0, offset == 6) keeps its prior K instead of zeros.
                assert _max_abs_diff(fk6_m[0:1, :, :6, :], k6_z[0:1]) == 0.0
                release_prompt_cache([bc_z, bc_z2])
            finally:
                p_u2.close()

            # 7) Surviving row after left-padded filter keeps _pads aligned
            # with dense BatchKVCache and does not delegate 1-row make_mask
            # to RotatingKVCache while _pads[0] > 0.
            r_lp0 = PagedWindowKVCache.create(p_w, p_w.create_lease(window_size=16), 0, 16)
            r_lp1 = PagedWindowKVCache.create(p_w, p_w.create_lease(window_size=16), 0, 16)
            bc_lp = PagedBatchWindowKVCache(p_w, 0, [r_lp0, r_lp1], 16, left_padding=[20, 0])
            k12_l, v12_l = _rand_kv(2, 2, 12, 64, seed=2722)
            bc_lp.update_and_fetch(k12_l, v12_l)
            bc_lp.filter([0])
            assert bc_lp._query_left_pad == [8] and bc_lp._pads == [8]
            k24_l, v24_l = _rand_kv(1, 2, 24, 64, seed=2726)
            bc_lp.update_and_fetch(k24_l, v24_l)
            assert bc_lp._query_left_pad == [0] and bc_lp._pads == [8]
            # Past (max_size - 1) + _pads[0] = 23, sub-window mask must stay
            # a 4D batch causal mask matching temporal K/V (not 1D RotatingKVCache).
            m_sub = bc_lp.make_mask(1, window_size=8)
            assert isinstance(m_sub, mx.array) and m_sub.ndim == 4
            release_prompt_cache([bc_lp])

            # 8) Dense-fallback memory_profile and admit_bytes do not inflate
            # bytes_per_token by capacity / offset at short offsets.
            c_df = PagedKVCache.create(p_d, p_d.create_lease(), 0)
            c_df._switch_lease_to_dense()
            k2_d, v2_d = _rand_kv(1, 2, 2, 64, seed=2723)
            c_df.update_and_fetch(k2_d, v2_d)
            bpt_df, depth_df, _ = c_df.admit_bytes()
            assert depth_df == 2
            # 2 heads * 64 dim * 2 bytes * 2 (K+V) = 512 B/tok (not 512 * 128).
            assert abs(bpt_df - 512.0) < 1.0
            pb_df = PagedBatchKVCache(p_d, 0, [c_df])
            assert abs(pb_df.memory_profile(0).bytes_per_token - 512.0) < 1.0
            release_prompt_cache([pb_df])

            # 9) _evict_window_front_pages_locked arms _pending_idle_budget when
            # popped front pages remain pinned by a mid-stream PageSpan.
            l_ev = p_w.create_lease(window_size=128)
            c_ev = PagedWindowKVCache.create(p_w, l_ev, 0, 128)
            k200_w, v200_w = _rand_kv(1, 2, 200, 64, seed=2724)
            c_ev.update_and_fetch(k200_w, v200_w)
            sp_mid = p_w.capture_span(l_ev, 200, retire=False)
            assert sp_mid is not None
            p_w._pending_idle_budget = False
            k128_w, v128_w = _rand_kv(1, 2, 128, 64, seed=2725)
            c_ev.update_and_fetch(k128_w, v128_w)
            # At prev=328, 328 - 128 = 200 >= window_size=128 pops front page 0.
            c_ev.update_and_fetch(k128_w[:, :, :1, :], v128_w[:, :, :1, :])
            assert p_w._pending_idle_budget is True
            sp_mid.release()
            release_prompt_cache([c_ev])

            # 10) PromptCacheState.update releases displaced paged caches,
            # drop_evicted_prefix_entries releases LayerPageSpans, and
            # _trim_append_caches does not invoke PagedBatchKVCache.keys.
            from gmlx._vendor.mlx_vlm.generate.common import PromptCacheState
            from gmlx.cluster.cache import (
                RemoteSegmentCache,
                drop_evicted_prefix_entries,
            )

            pcs = PromptCacheState()
            c_t1 = PagedKVCache.create(p_d, p_d.create_lease(), 0)
            c_t1.update_and_fetch(k8, v8)
            mx.eval(*c_t1.pool_eval_arrays())
            pcs.update([1, 2], [c_t1])
            assert p_d.live_page_count() > 0
            pcs.update([9, 10], [KVCache()])
            p_d.drain()
            assert p_d.live_page_count() == 0

            # drop_evicted_prefix_entries releases LayerPageSpan on remote eviction.
            mgr_cl = GmlxAPCManager(num_blocks=16, block_size=128)
            mgr_cl.exact_cache_min_tokens = 8
            mgr_cl.kv_pool = p_d
            pc_cl = PagedKVCache.create(p_d, p_d.create_lease(), 0)
            pc_cl.update_and_fetch(k32, v32)
            mx.eval(*pc_cl.pool_eval_arrays())
            watched_cl: list = []
            seg_stub = types.SimpleNamespace(
                watch_prefix_cache=lambda m: watched_cl.append(m)
            )
            cloned_rem = RemoteSegmentCache(seg_stub, handle=2)
            cloned_rem._size = 32
            rem_c = RemoteSegmentCache(seg_stub, handle=1)
            rem_c._size = 32
            rem_c.prefix_cache_clone = lambda **_kw: cloned_rem  # type: ignore[method-assign]
            assert mgr_cl.store_exact_cache(list(range(1, 33)), [pc_cl, rem_c]) is True
            assert watched_cl == [mgr_cl]
            release_prompt_cache([pc_cl])
            p_d.drain()
            assert p_d.live_page_count() > 0
            cloned_rem.evicted = True
            assert drop_evicted_prefix_entries(mgr_cl, seg_stub) == 1
            p_d.drain()
            assert p_d.live_page_count() == 0

            # SwitchRouterCache exact lookup works after LCP truncation, while
            # auxiliary-state KVCache subclasses reject truncation.
            mgr_lu = GmlxAPCManager(num_blocks=16, block_size=128)
            mgr_lu.exact_cache_min_tokens = 8
            mgr_lu.kv_pool = p_d
            pc_lu = PagedKVCache.create(p_d, p_d.create_lease(), 0)
            rc_lu = SwitchRouterCache()
            pc_lu.update_and_fetch(k32, v32)
            rc_lu.update_and_fetch(k32, v32)
            mx.eval(*pc_lu.pool_eval_arrays(), rc_lu.keys, rc_lu.values)
            assert retirement_store(
                mgr_lu, "exact", list(range(1, 33)), [pc_lu, rc_lu], row=0, max_len=16
            ) == 16
            hit_caches, hit_len = mgr_lu.lookup_exact_cache(list(range(1, 18)))
            assert hit_caches is not None and hit_len == 16
            release_prompt_cache(hit_caches)
            release_prompt_cache([pc_lu])
            mgr_lu.clear()

            class _AuxStateKV(KVCache):
                def __init__(self):
                    super().__init__()
                    self.extra_state = [1]

            aux_c = _AuxStateKV()
            aux_c.update_and_fetch(k32, v32)
            pc_aux = PagedKVCache.create(p_d, p_d.create_lease(), 0)
            pc_aux.update_and_fetch(k32, v32)
            mx.eval(*pc_aux.pool_eval_arrays(), aux_c.keys, aux_c.values)
            assert (
                mgr_lu.store_exact_cache(list(range(1, 17)), [pc_aux, aux_c])
                is False
            )
            release_prompt_cache([pc_aux])

            # Vendored _trim_append_caches does not invoke PagedBatchKVCache.keys.
            from gmlx._vendor.mlx_vlm.speculative.cache_state import (
                _trim_append_caches,
            )

            c_ta0 = PagedKVCache.create(p_d, p_d.create_lease(), 0)
            c_ta1 = PagedKVCache.create(p_d, p_d.create_lease(), 0)
            c_ta0.update_and_fetch(k8, v8)
            c_ta1.update_and_fetch(k8, v8)
            pb_ta = PagedBatchKVCache.merge([c_ta0, c_ta1])
            pb_ta._materialize_padded_kv = lambda *_a, **_kw: (_ for _ in ()).throw(  # type: ignore[method-assign]
                AssertionError("_materialize_padded_kv called during _trim_append_caches")
            )
            _trim_append_caches([pb_ta], [2, 1], block_size=4)
            release_prompt_cache([pb_ta])

            # stream_generate early GeneratorExit, handed_to_cache_state=True,
            # explicit prompt_cache=None with APC hit, and pre-try priming error
            # all manage ownership cleanly.
            pc_ge = PagedKVCache.create(p_d, p_d.create_lease(), 0)
            pc_ge.update_and_fetch(k8, v8)
            mx.eval(*pc_ge.pool_eval_arrays())

            def _two_tok_gen(*_a, **_kw):
                yield (5, None)
                yield (6, None)

            with monkeypatch.context() as mp_ge:
                mp_ge.setattr(_disp, "wired_limit", lambda *_a, **_kw: contextlib.nullcontext())
                mp_ge.setattr(_disp, "generate_step", _two_tok_gen)
                mp_ge.setattr(
                    _disp, "make_streaming_detokenizer", lambda _p: stub_proc.detokenizer
                )
                mp_ge.setattr(
                    _disp.cache, "make_prompt_cache", lambda *_a, **_kw: [pc_ge]
                )
                g_early = _disp.stream_generate(
                    stub_model,
                    stub_proc,
                    "hi",
                    input_ids=mx.array([[1, 2, 3]]),
                    prompt_cache_state=_StubPromptState(),
                )
                first_res = next(g_early)
                assert first_res.generation_tokens == 1
                g_early.close()
            p_d.drain()
            assert p_d.live_page_count() == 0

            # Full completion transfers ownership to prompt_cache_state.
            pc_ok = PagedKVCache.create(p_d, p_d.create_lease(), 0)
            pc_ok.update_and_fetch(k8, v8)
            mx.eval(*pc_ok.pool_eval_arrays())
            pcs_done = PromptCacheState()
            with monkeypatch.context() as mp_done:
                mp_done.setattr(_disp, "wired_limit", lambda *_a, **_kw: contextlib.nullcontext())
                mp_done.setattr(_disp, "generate_step", _two_tok_gen)
                mp_done.setattr(
                    _disp, "make_streaming_detokenizer", lambda _p: stub_proc.detokenizer
                )
                mp_done.setattr(
                    _disp.cache, "make_prompt_cache", lambda *_a, **_kw: [pc_ok]
                )
                out_done = list(
                    _disp.stream_generate(
                        stub_model,
                        stub_proc,
                        "hi",
                        input_ids=mx.array([[1, 2, 3]]),
                        prompt_cache_state=pcs_done,
                    )
                )
                assert len(out_done) >= 2 and out_done[-1].generation_tokens == 2
            p_d.drain()
            assert p_d.live_page_count() > 0
            release_prompt_cache(pcs_done.cache)
            p_d.drain()
            assert p_d.live_page_count() == 0

            # Explicit prompt_cache=None with APC hit releases on exit, and a
            # BaseException in _prime_cached_prefix_rope_state releases hit.
            from gmlx._vendor.mlx_vlm import apc as _vend_apc

            apc_sg = GmlxAPCManager(num_blocks=8, block_size=16)
            assert apc_sg._free_head is not None
            blk_sg = apc_sg._acquire_existing(apc_sg._free_head)
            pc_hit_ok = PagedKVCache.create(p_d, p_d.create_lease(), 0)
            pc_hit_ok.update_and_fetch(k8, v8)
            mx.eval(*pc_hit_ok.pool_eval_arrays())

            class _StubCoord:
                def __init__(self, mgr, warm_c, blks):
                    self.manager = mgr
                    self.enabled = True
                    self.is_checkpoint = True
                    self._warm = warm_c
                    self._blks = blks

                def prepare_prefill(self, *_a, **_kw):
                    pass

                def checkpoint_lengths(self, *_a, **_kw):
                    return []

                def lookup(self, *_a, **_kw):
                    return {
                        "prefix_len": 1,
                        "warm_cache": self._warm,
                        "matched_blocks": list(self._blks),
                    }

                def materialize_single(self, plan, **_kw):
                    return plan["warm_cache"]

                def release_hit(self, plan):
                    self.manager.release(plan.get("matched_blocks") or ())

            with monkeypatch.context() as mp_apc_ok:
                mp_apc_ok.setattr(_disp, "wired_limit", lambda *_a, **_kw: contextlib.nullcontext())
                mp_apc_ok.setattr(_disp, "generate_step", _two_tok_gen)
                mp_apc_ok.setattr(
                    _disp, "make_streaming_detokenizer", lambda _p: stub_proc.detokenizer
                )
                mp_apc_ok.setattr(
                    _disp, "_prime_cached_prefix_rope_state", lambda *_a, **_kw: True
                )
                mp_apc_ok.setattr(
                    _vend_apc,
                    "APCCoordinator",
                    lambda mgr, _m: _StubCoord(mgr, [pc_hit_ok], [blk_sg]),
                )
                out_hit = list(
                    _disp.stream_generate(
                        stub_model,
                        stub_proc,
                        "hi",
                        input_ids=mx.array([[1, 2, 3]]),
                        prompt_cache=None,
                        apc_manager=apc_sg,
                    )
                )
                assert len(out_hit) >= 2 and out_hit[-1].generation_tokens == 2
            p_d.drain()
            assert p_d.live_page_count() == 0
            assert blk_sg.ref_cnt == 0

            assert apc_sg._free_head is not None
            blk_err = apc_sg._acquire_existing(apc_sg._free_head)
            pc_hit_err = PagedKVCache.create(p_d, p_d.create_lease(), 0)
            pc_hit_err.update_and_fetch(k8, v8)
            mx.eval(*pc_hit_err.pool_eval_arrays())
            with monkeypatch.context() as mp_apc_err:
                mp_apc_err.setattr(
                    _disp,
                    "_prime_cached_prefix_rope_state",
                    lambda *_a, **_kw: (_ for _ in ()).throw(KeyboardInterrupt("stop")),
                )
                mp_apc_err.setattr(
                    _vend_apc,
                    "APCCoordinator",
                    lambda mgr, _m: _StubCoord(mgr, [pc_hit_err], [blk_err]),
                )
                with pytest.raises(KeyboardInterrupt):
                    list(
                        _disp.stream_generate(
                            stub_model,
                            stub_proc,
                            "hi",
                            input_ids=mx.array([[1, 2, 3]]),
                            apc_manager=apc_sg,
                        )
                    )
            p_d.drain()
            assert p_d.live_page_count() == 0
            assert blk_err.ref_cnt == 0

            p_d.drain()
            p_w.drain()
            assert p_d.live_page_count() == 0
            assert p_w.live_page_count() == 0
        finally:
            p_w.close()
            p_d.close()

    def test_minimax_truncation_mixed_merge_apc_release_and_mtp_fallback(self, monkeypatch):
        """Regression suite for MiniMax M3 truncation, mixed prefix_cache_merge,
        APC block single-release, cluster remote exact lookup/store, multi-chunk
        right-padded dense fallback, PagePool peer drain/budget, MTP batch
        empty-reread fallback, Gemma 4 rollback pre-check, and diffusion_gemma."""
        import threading
        import types

        from gmlx._vendor.mlx_vlm.apc_adapters import merge_cache_entries
        from gmlx._vendor.mlx_vlm.generate import ar as _vend_ar
        from gmlx._vendor.mlx_vlm.models.diffusion_gemma.language import (
            _cache_state as _dg_cache_state,
        )
        from gmlx._vendor.mlx_vlm.speculative import mtp as _vend_mtp
        from gmlx.cache.apc_manager import GmlxAPCManager
        from gmlx.cache.kv_cache import (
            BatchKVCache,
            BatchRotatingKVCache,
            KVCache,
            RotatingKVCache,
            release_prompt_cache,
        )
        from gmlx.cache.paged_kv import (
            PagedBatchKVCache,
            PagedBatchWindowKVCache,
            PagedKVCache,
            PagedWindowKVCache,
        )
        from gmlx.cache.paged_sdpa import PagedKVView
        from gmlx.cache.snapshot import retirement_store
        from gmlx.cluster.cache import RemoteSegmentCache
        from gmlx.models.gemma4.language import LanguageModel as Gemma4LM
        from gmlx.models.minimax_m3 import MSAKVCache

        monkeypatch.setenv("GMLX_KV_PAGED_AUDIT", "1")
        p_d = _make_dense_pool(num_layers=1, page_size=128, context_length=2048)
        p_w = _make_win_pool(num_layers=1, page_size=128, context_length=2048)
        try:
            # 1) MiniMax M3 MSAKVCache paging-off truncation via _truncate_kv_snapshot
            # (including n=256 boundary where keys.shape[2] == n) and RingSlidingKVCache
            # rejection.
            from gmlx._vendor.mlx_vlm.models.unlimited_ocr.language import (
                RingSlidingKVCache,
            )
            from gmlx.cache.snapshot import _truncate_kv_snapshot

            mgr_m3 = GmlxAPCManager(num_blocks=8, block_size=16)
            mgr_m3.exact_cache_min_tokens = 8
            msa = MSAKVCache()
            k300, v300 = _rand_kv(1, 2, 300, 64, seed=2801)
            ik300 = mx.arange(300 * 16, dtype=mx.float16).reshape(1, 1, 300, 16)
            msa.update_and_fetch_msa(k300, v300, ik300)
            mx.eval(msa.keys, msa.values, msa.ik)
            assert (
                retirement_store(
                    mgr_m3, "exact", list(range(1, 301)), [msa], row=0, max_len=256
                )
                == 256
            )
            stored_m3 = next(iter(mgr_m3._exact_cache.values())).prompt_cache[0]
            assert isinstance(stored_m3, MSAKVCache)
            assert stored_m3.ik is not None and int(stored_m3.ik.shape[2]) == 256
            hit_m3, hlen_m3 = mgr_m3.lookup_exact_cache(list(range(1, 258)))
            assert hit_m3 is not None and hlen_m3 == 256
            assert isinstance(hit_m3[0], MSAKVCache) and hit_m3[0].offset == 256
            assert int(hit_m3[0].state[2].shape[2]) == 256
            assert mx.allclose(hit_m3[0].state[2], ik300[:, :, :256, :])
            mgr_m3.clear()

            k32, v32 = _rand_kv(1, 2, 32, 64, seed=2813)
            ring_c = RingSlidingKVCache(window_size=8)
            ring_c.update_and_fetch(k32, v32)
            assert _truncate_kv_snapshot([ring_c], 16) is None

            # 2) Mixed [dense, paged] prefix_cache_merge delegates to paged merge,
            # detaches single-run slabs under audit, and trims dense_rows to prefix_lens.
            k12, v12 = _rand_kv(1, 2, 12, 64, seed=2802)
            k16, v16 = _rand_kv(1, 2, 16, 64, seed=2803)
            dk = KVCache()
            dk.update_and_fetch(k12, v12)
            pk = PagedKVCache.create(p_d, p_d.create_lease(), 0)
            pk.update_and_fetch(k16, v16)
            mx.eval(dk.keys, dk.values, *pk.pool_eval_arrays())
            merged_d = merge_cache_entries([dk, pk], [12, 10])
            release_prompt_cache([pk])
            p_d.drain()
            assert isinstance(merged_d, BatchKVCache)
            mx.eval(merged_d.keys, merged_d.values)
            assert not bool(mx.any(mx.isnan(merged_d.keys)).item())
            assert [int(x) for x in merged_d.offset.tolist()] == [12, 10]
            assert mx.allclose(merged_d.keys[1:2, :, 2:12, :], k16[:, :, :10, :])

            dr = RotatingKVCache(max_size=32)
            dr.update_and_fetch(k12, v12)
            pr = PagedWindowKVCache.create(p_w, p_w.create_lease(window_size=32), 0, 32)
            pr.update_and_fetch(k16, v16)
            mx.eval(dr.keys, dr.values, *pr.pool_eval_arrays())
            merged_w = merge_cache_entries([dr, pr], [12, 10])
            release_prompt_cache([pr])
            p_w.drain()
            assert isinstance(merged_w, BatchRotatingKVCache)
            mx.eval(merged_w.keys, merged_w.values)
            assert not bool(mx.any(mx.isnan(merged_w.keys)).item())
            assert [int(x) for x in merged_w.offset.tolist()] == [12, 10]

            # 3) PromptProcessingBatch.generate() partial failure (Exception and
            # BaseException + BatchGenerator.close()) releases each APCBlock once
            # (including unconsumed row 2) with zero free-list cycle, and
            # _build_mixed_prompt_batch mid-pick error releases earlier picks.
            for exc_cls in (RuntimeError, KeyboardInterrupt):
                mgr_pb = GmlxAPCManager(num_blocks=8, block_size=16)
                assert mgr_pb._free_head is not None
                b0 = mgr_pb._acquire_existing(mgr_pb._free_head)
                assert mgr_pb._free_head is not None
                b1 = mgr_pb._acquire_existing(mgr_pb._free_head)
                assert mgr_pb._free_head is not None
                b2 = mgr_pb._acquire_existing(mgr_pb._free_head)
                release_calls: list[int] = []
                orig_rel = mgr_pb.release

                def _track_rel(blks, _orig=orig_rel, _calls=release_calls):
                    _calls.extend(id(b) for b in blks)
                    return _orig(blks)

                mgr_pb.release = _track_rel  # type: ignore[method-assign]

                class _FailSecondCoord:
                    is_checkpoint = False
                    enabled = True

                    def __init__(self, m, e_cls):
                        self.manager = m
                        self._n = 0
                        self._e_cls = e_cls

                    def commit(self, *_a, blocks_in_use=(), **_kw):
                        self._n += 1
                        try:
                            if self._n == 2:
                                raise self._e_cls("row 1 failed")
                        finally:
                            self.manager.release(blocks_in_use)
                        return True

                pb_stub = object.__new__(_vend_ar.PromptProcessingBatch)
                pb_stub.uids = [1, 2, 3]
                pb_stub.prompt_cache = [KVCache()]
                pb_stub._token_context = [[1], [2], [3]]
                pb_stub.logits_processors = [None, None, None]
                pb_stub.thinking_budget_criteria = [None, None, None]
                pb_stub._inputs_embeds = mx.zeros((3, 1, 4), dtype=mx.float16)
                pb_stub._prompt_kwargs = {}
                pb_stub._input_ids = mx.array([[1], [2], [3]], dtype=mx.int32)
                pb_stub._finished_prompt_logits = {}
                pb_stub._speculative_prefill = types.SimpleNamespace(finish=lambda o: o)
                pb_stub.max_tokens = [4, 4, 4]
                pb_stub._total_prompt_tokens = 3
                pb_stub._right_pad_per_row = None
                pb_stub._suffix_lens = None
                pb_stub.draft_model = None
                pb_stub.draft_kind = None
                pb_stub.draft_block_size = None
                pb_stub.greedy_sampling = True
                pb_stub.prefill_step_size = 16
                pb_stub._apc_manager = mgr_pb
                pb_stub._apc_coordinator = _FailSecondCoord(mgr_pb, exc_cls)
                pb_stub._apc_harvest_enabled = True
                pb_stub._apc_mode = "block"
                pb_stub._apc_meta = [
                    {"full_input_ids": [1, 2], "prefix_len": 0, "apc_blocks": [b0]},
                    {"full_input_ids": [3, 4], "prefix_len": 0, "apc_blocks": [b1]},
                    {"full_input_ids": [5, 6], "prefix_len": 0, "apc_blocks": [b2]},
                ]

                class _FakeModel:
                    language_model = types.SimpleNamespace()

                    def __call__(self, *_a, **_kw):
                        return types.SimpleNamespace(
                            logits=mx.zeros((3, 1, 8), dtype=mx.float32)
                        )

                pb_stub.model = _FakeModel()
                _stub_sampler = lambda lp: mx.argmax(lp, axis=-1)
                _stub_stop = lambda _t: False
                if exc_cls is KeyboardInterrupt:
                    with pytest.raises(KeyboardInterrupt):
                        pb_stub.generate(_stub_sampler, _stub_stop)
                    bg_c = object.__new__(_vend_ar.BatchGenerator)
                    bg_c._prompt_batch = pb_stub
                    bg_c._generation_batch = None
                    bg_c._wire_stack = None
                    bg_c.close()
                else:
                    pb_stub.generate(_stub_sampler, _stub_stop)
                assert release_calls.count(id(b0)) == 1
                assert release_calls.count(id(b1)) == 1
                assert release_calls.count(id(b2)) == 1
                assert b0.ref_cnt == 0 and b1.ref_cnt == 0 and b2.ref_cnt == 0
                seen_free: set[int] = set()
                cur = mgr_pb._free_head
                while cur is not None:
                    assert id(cur) not in seen_free
                    seen_free.add(id(cur))
                    cur = cur.next

            # Direct coverage of vendored commit_prefix_blocks finally release,
            # APCCoordinator.commit when disabled, and stream_generate non-checkpoint
            # commit() raising Exception without double-releasing blocks.
            from gmlx._vendor.mlx_vlm import apc as _vend_apc
            from gmlx._vendor.mlx_vlm.apc_coordinator import APCCoordinator
            from gmlx._vendor.mlx_vlm.generate import dispatch as _vend_dispatch

            mgr_cb = GmlxAPCManager(num_blocks=8, block_size=16)
            assert mgr_cb._free_head is not None
            b_harv = mgr_cb._acquire_existing(mgr_cb._free_head)
            with monkeypatch.context() as mp_harv:
                mp_harv.setattr(
                    _vend_apc,
                    "harvest_blocks_from_batch_cache",
                    lambda *_a, **_kw: (_ for _ in ()).throw(RuntimeError("harvest fail")),
                )
                with pytest.raises(RuntimeError, match="harvest fail"):
                    _vend_apc.commit_prefix_blocks(
                        mgr_cb, [KVCache()], [1, 2], blocks_in_use=[b_harv]
                    )
            assert b_harv.ref_cnt == 0

            assert mgr_cb._free_head is not None
            b_dis = mgr_cb._acquire_existing(mgr_cb._free_head)
            coord_dis = object.__new__(APCCoordinator)
            coord_dis.plan = types.SimpleNamespace(restorable=False)
            coord_dis.manager = mgr_cb
            assert coord_dis.commit([KVCache()], [1, 2], blocks_in_use=[b_dis]) is False
            assert b_dis.ref_cnt == 0

            assert mgr_cb._free_head is not None
            b_sg_err = mgr_cb._acquire_existing(mgr_cb._free_head)
            sg_rel_ids: list[int] = []
            orig_cb_rel = mgr_cb.release

            def _track_cb_rel(blks):
                sg_rel_ids.extend(id(b) for b in blks)
                return orig_cb_rel(blks)

            mgr_cb.release = _track_cb_rel  # type: ignore[method-assign]

            class _FailCommitCoord:
                def __init__(self, m, blks):
                    self.manager = m
                    self.enabled = True
                    self.is_checkpoint = False
                    self._blks = blks

                def prepare_prefill(self, *_a, **_kw):
                    pass

                def lookup(self, *_a, **_kw):
                    return {
                        "prefix_len": 1,
                        "warm_cache": [KVCache()],
                        "matched_blocks": list(self._blks),
                    }

                def materialize_single(self, plan, **_kw):
                    return plan["warm_cache"]

                def commit(self, *_a, blocks_in_use=(), **_kw):
                    try:
                        raise RuntimeError("commit fail")
                    finally:
                        self.manager.release(blocks_in_use)

            import contextlib

            stub_m_sg = types.SimpleNamespace(
                config=types.SimpleNamespace(model_type="llama"),
                language_model=types.SimpleNamespace(),
            )
            stub_p_sg = types.SimpleNamespace(
                tokenizer=types.SimpleNamespace(
                    stopping_criteria=lambda _t: False,
                    all_special_ids=[],
                ),
                detokenizer=types.SimpleNamespace(
                    reset=lambda: None,
                    add_token=lambda _t, **_kw: None,
                    finalize=lambda: None,
                    last_segment="",
                ),
            )
            def _one_tok_gen(*_a, **_kw):
                yield (5, None)

            with monkeypatch.context() as mp_sg_c:
                mp_sg_c.setattr(_vend_dispatch, "wired_limit", lambda *_a, **_kw: contextlib.nullcontext())
                mp_sg_c.setattr(_vend_dispatch, "generate_step", _one_tok_gen)
                mp_sg_c.setattr(
                    _vend_dispatch, "make_streaming_detokenizer", lambda _p: stub_p_sg.detokenizer
                )
                mp_sg_c.setattr(
                    _vend_dispatch, "_prime_cached_prefix_rope_state", lambda *_a, **_kw: True
                )
                mp_sg_c.setattr(
                    _vend_apc,
                    "APCCoordinator",
                    lambda mgr, _m: _FailCommitCoord(mgr, [b_sg_err]),
                )
                list(
                    _vend_dispatch.stream_generate(
                        stub_m_sg,
                        stub_p_sg,
                        "hi",
                        input_ids=mx.array([[1, 2, 3]]),
                        apc_manager=mgr_cb,
                    )
                )
            assert sg_rel_ids.count(id(b_sg_err)) == 1
            assert b_sg_err.ref_cnt == 0

            # _build_mixed_prompt_batch mid-pick exception releases row 0.
            mgr_mp = GmlxAPCManager(num_blocks=8, block_size=16)
            assert mgr_mp._free_head is not None
            blk_mp = mgr_mp._acquire_existing(mgr_mp._free_head)
            pc_mp = PagedKVCache.create(p_d, p_d.create_lease(), 0)
            pc_mp.update_and_fetch(k12, v12)
            mx.eval(*pc_mp.pool_eval_arrays())
            bg_mp = object.__new__(_vend_ar.BatchGenerator)
            bg_mp.apc_manager = mgr_mp
            bg_mp.apc = None
            bg_mp.draft_kind = None
            bg_mp.draft_model = None
            bg_mp.prefill_step_size = 16
            pick_n = [0]

            def _pick_fail(_seq):
                pick_n[0] += 1
                if pick_n[0] == 1:
                    return {
                        "prefix_len": 12,
                        "warm_cache": [pc_mp],
                        "matched_blocks": [blk_mp],
                        "extra_hash": 0,
                    }
                raise RuntimeError("pick 2 failed")

            bg_mp._apc_pick_for = _pick_fail  # type: ignore[method-assign]
            with pytest.raises(RuntimeError, match="pick 2 failed"):
                bg_mp._build_mixed_prompt_batch(
                    [
                        (1, list(range(1, 20)), 4, None, None, None),
                        (2, list(range(1, 20)), 4, None, None, None),
                    ]
                )
            p_d.drain()
            assert p_d.live_page_count() == 0
            assert blk_mp.ref_cnt == 0

            # 4) GmlxAPCManager remote cluster exact lookup min_capacity_tokens,
            # stale-entry pop on ClusterCacheMiss, and _store_exact_paged race check.
            mgr_rem = GmlxAPCManager(num_blocks=8, block_size=16)
            mgr_rem.exact_cache_min_tokens = 8
            mgr_rem._exact_cache_max = 1
            mgr_rem.kv_pool = p_d
            seg_r = types.SimpleNamespace(watch_prefix_cache=lambda _m: None)

            seen_caps: list[int | None] = []
            pc_r1 = PagedKVCache.create(p_d, p_d.create_lease(), 0)
            pc_r1.update_and_fetch(k32, v32)
            mx.eval(*pc_r1.pool_eval_arrays())
            stored_rem = RemoteSegmentCache(seg_r, handle=10)
            stored_rem._size = 32

            def _clone_lookup(**kw):
                seen_caps.append(kw.get("min_capacity_tokens"))
                out_r = RemoteSegmentCache(seg_r, handle=11)
                out_r._size = 32
                return out_r

            stored_rem.prefix_cache_clone = _clone_lookup  # type: ignore[method-assign]
            src_rem = RemoteSegmentCache(seg_r, handle=9)
            src_rem._size = 32
            src_rem.prefix_cache_clone = lambda **_kw: stored_rem  # type: ignore[method-assign]
            assert mgr_rem.store_exact_cache(list(range(1, 33)), [pc_r1, src_rem]) is True
            release_prompt_cache([pc_r1])
            q_toks = list(range(1, 41))
            hit_r, hlen_r = mgr_rem.lookup_exact_cache(q_toks)
            assert hit_r is not None and hlen_r == 32
            assert seen_caps == [len(q_toks)]
            release_prompt_cache(hit_r)

            # Store race: evicted remote clone rejected before evicting live LRU entry.
            l_r2 = p_d.create_lease()
            pc_r2 = PagedKVCache.create(p_d, l_r2, 0)
            pc_r2.update_and_fetch(k32, v32)
            mx.eval(*pc_r2.pool_eval_arrays())
            evicted_clone = RemoteSegmentCache(seg_r, handle=12)
            evicted_clone._size = 32
            evicted_clone.evicted = True
            src_ev = RemoteSegmentCache(seg_r, handle=13)
            src_ev._size = 32
            src_ev.prefix_cache_clone = lambda **_kw: evicted_clone  # type: ignore[method-assign]
            assert (
                mgr_rem.store_exact_cache(
                    list(range(101, 133)), [pc_r2, src_ev], retire=True
                )
                is False
            )
            assert l_r2.retired is False
            assert len(mgr_rem._exact_cache) == 1
            release_prompt_cache([pc_r2])

            # Lookup ClusterCacheMiss drops dead entry and releases LayerPageSpan.
            from gmlx.cluster.errors import ClusterCacheMiss

            def _clone_miss(**_kw):
                raise ClusterCacheMiss("gone")

            stored_rem.prefix_cache_clone = _clone_miss  # type: ignore[method-assign]
            hit_miss, hlen_miss = mgr_rem.lookup_exact_cache(q_toks)
            assert hit_miss is None and hlen_miss == 0
            assert len(mgr_rem._exact_cache) == 0
            p_d.drain()
            assert p_d.live_page_count() == 0

            # 5) PagedBatchWindowKVCache multi-chunk right-padded cumulative
            # skipped_rp (including a 3rd post-wrap chunk), PagedBatchKVCache
            # take == 0 zeros, and supports_paged_view=False.
            p_ub = _make_win_pool(num_layers=1, page_size=128, context_length=512)
            try:
                rw0 = PagedWindowKVCache.create(p_ub, p_ub.create_lease(window_size=8), 0, 8)
                rw1 = PagedWindowKVCache.create(p_ub, p_ub.create_lease(window_size=8), 0, 8)
                rw0._switch_lease_to_dense()
                rw1._switch_lease_to_dense()
                pb_rp = PagedBatchWindowKVCache(p_ub, 0, [rw0, rw1], 8, left_padding=[0, 0])
                pb_rp.prepare(lengths=[14, 6], right_padding=[0, 8])
                k_ch1, v_ch1 = _rand_kv(2, 2, 6, 64, seed=2804)
                k_ch2, v_ch2 = _rand_kv(2, 2, 4, 64, seed=2805)
                k_ch3, v_ch3 = _rand_kv(2, 2, 4, 64, seed=2829)
                pb_rp.update_and_fetch(k_ch1, v_ch1)
                ko2, vo2 = pb_rp.update_and_fetch(k_ch2, v_ch2)
                assert not isinstance(ko2, PagedKVView) and ko2.shape == (2, 2, 10, 64)
                # Row 1's 6 valid tokens stay at cols 0..5, not shifted right.
                assert mx.allclose(ko2[1:2, :, 0:6, :], k_ch1[1:2, :, 0:6, :])
                assert mx.allclose(ko2[1:2, :, 6:10, :], mx.zeros((1, 2, 4, 64), dtype=ko2.dtype))
                # 3rd chunk (post-wrap, step_width=11, skipped_rp=[0, 8]): row 1
                # keeps its newest 3 surviving tokens at cols 0..2, tail zeros.
                ko3, vo3 = pb_rp.update_and_fetch(k_ch3, v_ch3)
                assert not isinstance(ko3, PagedKVView) and ko3.shape == (2, 2, 11, 64)
                assert mx.allclose(ko3[1:2, :, 0:3, :], k_ch1[1:2, :, 3:6, :])
                assert mx.allclose(ko3[1:2, :, 3:11, :], mx.zeros((1, 2, 8, 64), dtype=ko3.dtype))
                release_prompt_cache([pb_rp])
            finally:
                p_ub.close()

            p_ud = _make_dense_pool(num_layers=1, page_size=128, context_length=512)
            try:
                rd0 = PagedKVCache.create(p_ud, p_ud.create_lease(), 0)
                rd1 = PagedKVCache.create(p_ud, p_ud.create_lease(), 0)
                rd0._switch_lease_to_dense()
                rd1._switch_lease_to_dense()
                pb_t0 = PagedBatchKVCache(p_ud, 0, [rd0, rd1], left_padding=[10, 10])
                k6, v6 = _rand_kv(2, 2, 6, 64, seed=2806)
                kt0, vt0 = pb_t0.update_and_fetch(k6, v6)
                assert isinstance(kt0, mx.array) and kt0.shape == (2, 2, 6, 64)
                assert isinstance(vt0, mx.array) and vt0.shape == (2, 2, 6, 64)
                release_prompt_cache([pb_t0])
            finally:
                p_ud.close()

            p_nv_d = _make_dense_pool(num_layers=1, page_size=128, context_length=512)
            p_nv_w = _make_win_pool(num_layers=1, page_size=128, context_length=512)
            p_nv_d.supports_paged_view = False
            p_nv_w.supports_paged_view = False
            try:
                k4, v4 = _rand_kv(2, 2, 4, 64, seed=2807)
                pb_nvd = PagedBatchKVCache(
                    p_nv_d,
                    0,
                    [
                        PagedKVCache.create(p_nv_d, p_nv_d.create_lease(), 0),
                        PagedKVCache.create(p_nv_d, p_nv_d.create_lease(), 0),
                    ],
                )
                knvd, vnvd = pb_nvd.update_and_fetch(k4, v4)
                assert isinstance(knvd, mx.array) and not isinstance(knvd, PagedKVView)
                release_prompt_cache([pb_nvd])

                pb_nvw = PagedBatchWindowKVCache(
                    p_nv_w,
                    0,
                    [
                        PagedWindowKVCache.create(p_nv_w, p_nv_w.create_lease(window_size=16), 0, 16),
                        PagedWindowKVCache.create(p_nv_w, p_nv_w.create_lease(window_size=16), 0, 16),
                    ],
                    16,
                )
                knvw, vnvw = pb_nvw.update_and_fetch(k4, v4)
                assert isinstance(knvw, mx.array) and not isinstance(knvw, PagedKVView)
                release_prompt_cache([pb_nvw])
            finally:
                p_nv_w.close()
                p_nv_d.close()

            # 6) PagePool: ensure_capacity arms _pending_idle_budget, off-thread
            # pre-drains sibling peer, on-thread Step 3 counts peer unpinned bytes,
            # and _finish_evict preserves _pending_evict_flush on non-empty quarantine.
            l_ec = p_d.create_lease()
            c_ec = PagedKVCache.create(p_d, l_ec, 0)
            c_ec.update_and_fetch(k32, v32)
            mx.eval(*c_ec.pool_eval_arrays())
            sp_ec = p_d.capture_span(l_ec, 32, retire=False)
            assert sp_ec is not None
            p_d._pending_idle_budget = False
            p_d.ensure_capacity(l_ec, 32, force_move=True)
            assert p_d._pending_idle_budget is True
            sp_ec.release()
            release_prompt_cache([c_ec])
            p_d.drain()

            # Peer pre-drain (off-thread) and sibling cb_rem (on-thread).
            pd_p = _make_dense_pool(num_layers=1, page_size=128, context_length=512)
            pw_p = _make_win_pool(num_layers=1, page_size=128, context_length=512)
            pd_p.attach_budget_peer(pw_p)
            try:
                # Create two distinct idle extents on pd_p so off-thread
                # eviction needs both callbacks when pw_p's pre-existing queued
                # release is pre-drained before snapshotting peer_pre_pend.
                ld_p = pd_p.create_lease()
                cd_p = PagedKVCache.create(pd_p, ld_p, 0)
                cd_p.update_and_fetch(k32, v32)
                mx.eval(*cd_p.pool_eval_arrays())
                ext0_p = pd_p._extents[0]
                assert ext0_p is not None
                ext0_pages = ext0_p.num_pages
                # Fill remaining slots of ext0 so the second lease allocates ext1.
                fill_k, fill_v = _rand_kv(1, 2, 128 * max(1, ext0_pages - 1), 64, seed=2831)
                if ext0_pages > 1:
                    cd_p.update_and_fetch(fill_k, fill_v)
                    mx.eval(*cd_p.pool_eval_arrays())
                spd_0 = pd_p.capture_span(ld_p, cd_p.offset, retire=True)
                release_prompt_cache([cd_p])
                ld_p1 = pd_p.create_lease()
                cd_p1 = PagedKVCache.create(pd_p, ld_p1, 0)
                cd_p1.update_and_fetch(k32, v32)
                mx.eval(*cd_p1.pool_eval_arrays())
                spd_1 = pd_p.capture_span(ld_p1, 32, retire=True)
                release_prompt_cache([cd_p1])

                lw_p = pw_p.create_lease(window_size=128)
                cw_p = PagedWindowKVCache.create(pw_p, lw_p, 0, 128)
                cw_p.update_and_fetch(k32, v32)
                mx.eval(*cw_p.pool_eval_arrays())
                spw_p = pw_p.capture_span(lw_p, 32, retire=True)
                release_prompt_cache([cw_p])
                pd_p.drain()
                pw_p.drain()
                want_two = pd_p.slab_bytes()
                assert pd_p._extents[1] is not None
                # Queue a pre-existing release on sibling pw_p before off-thread call.
                pw_p.queue_release(spw_p)
                cb_off_hits = [0, 0]

                def _cb_evict_1(_want):
                    cb_off_hits[0] += 1
                    if spd_1 is not None and not spd_1.is_released:
                        spd_1.release()
                    return pd_p.bytes_per_page

                def _cb_evict_2(_want):
                    cb_off_hits[1] += 1
                    if spd_0 is not None and not spd_0.is_released:
                        spd_0.release()
                    return pd_p.bytes_per_page

                pd_p.register_evict_callback(_cb_evict_1)
                pd_p.register_evict_callback(_cb_evict_2)
                res_off: list[tuple[int, int]] = []

                def _run_off():
                    res_off.append(pd_p.evict_bytes_result(want_two))

                t_off = threading.Thread(target=_run_off)
                t_off.start()
                t_off.join()
                assert cb_off_hits[0] >= 1 and cb_off_hits[1] >= 1
                assert res_off[0][1] >= want_two
                # Pre-existing release on pw_p must not be misattributed as new
                # callback work that arms pw_p._pending_evict_flush.
                assert pw_p._pending_evict_flush is False
                pd_p.flush_reclaimed_extents_result()
                pw_p.flush_reclaimed_extents_result()

                # On-thread Step 3: first callback frees sibling bytes >= want,
                # so second callback must not be invoked.
                ld2 = pd_p.create_lease()
                cd2 = PagedKVCache.create(pd_p, ld2, 0)
                cd2.update_and_fetch(k32, v32)
                mx.eval(*cd2.pool_eval_arrays())
                spd2 = pd_p.capture_span(ld2, 32, retire=True)
                release_prompt_cache([cd2])
                lw2 = pw_p.create_lease(window_size=128)
                cw2 = PagedWindowKVCache.create(pw_p, lw2, 0, 128)
                cw2.update_and_fetch(k32, v32)
                mx.eval(*cw2.pool_eval_arrays())
                spw2 = pw_p.capture_span(lw2, 32, retire=True)
                release_prompt_cache([cw2])
                pd_p.drain()
                pw_p.drain()
                pd_p._evict_callbacks.clear()
                cb2_called = [0]

                def _cb_sib(_want):
                    if spw2 is not None and not spw2.is_released:
                        spw2.release()
                    return pw_p.bytes_per_page

                def _cb_second(_want):
                    cb2_called[0] += 1
                    return 0

                pd_p.register_evict_callback(_cb_sib)
                pd_p.register_evict_callback(_cb_second)
                freed_on, _ = pd_p.evict_bytes_result(pw_p.bytes_per_page)
                assert freed_on >= pw_p.bytes_per_page
                assert cb2_called[0] == 0
                if spd2 is not None and not spd2.is_released:
                    spd2.release()
                pd_p.drain()

                # _finish_evict preserves _pending_evict_flush when quarantine is non-empty.
                ld3 = pd_p.create_lease()
                cd3 = PagedKVCache.create(pd_p, ld3, 0)
                cd3.update_and_fetch(k32, v32)
                mx.eval(*cd3.pool_eval_arrays())
                pd_p._pending_evict_flush = True
                pd_p._quarantine_pages.append((pd_p._epoch, ld3.pages[0]))
                orig_drain_p = pd_p.drain
                pd_p.drain = lambda: 0  # type: ignore[method-assign]
                try:
                    pd_p.evict_bytes_result(pd_p.bytes_per_page)
                    assert pd_p._pending_evict_flush is True
                    assert pd_p.has_pending_evict() is True
                finally:
                    pd_p.drain = orig_drain_p  # type: ignore[method-assign]
                    pd_p._quarantine_pages.clear()
                    pd_p._pending_evict_flush = False
                release_prompt_cache([cd3])
                pd_p.drain()

                # cover_admission_shortfall skips on-thread pools when seeding pool_pending_seen.
                from gmlx.memory import policy as _mem_policy
                from gmlx.memory import reclaim as _mem_reclaim

                seen_ev_wants: list[int] = []

                class _OnThreadPoolStub:
                    def __init__(self):
                        self._lock = threading.RLock()

                    def os_reclaimable_bytes(self):
                        return 0

                    def os_evictable_bytes(self):
                        return 1000

                    def _is_off_owner_thread(self):
                        return False

                    def _estimate_pending_drop_bytes_locked(self):
                        return 1_000_000

                    def evict_bytes_result(self, want):
                        seen_ev_wants.append(int(want))
                        return (0, 0)

                stub_p = _OnThreadPoolStub()
                with monkeypatch.context() as mp_pol:
                    mp_pol.setattr(mx, "get_cache_memory", lambda: 0)
                    mp_pol.setattr(_mem_reclaim, "reclaimables", lambda _k=None: ())
                    mp_pol.setattr(_mem_reclaim, "peer_reclaimable_bytes", lambda: 0)
                    mp_pol.setattr(_mem_reclaim, "snapshot_store", lambda: None)
                    mp_pol.setattr(_mem_reclaim, "_maybe_register_apc", lambda *_a, **_kw: None)
                    mp_pol.setattr(_mem_reclaim, "run_step_d", lambda _n: (0, 100))
                    mp_pol.setattr(_mem_reclaim, "registered_holders", lambda _k: [stub_p])
                    mp_pol.setattr(_mem_policy, "_clear_cache", lambda: None)
                    gen_stub = types.SimpleNamespace(
                        kv_pool=stub_p, apc_manager=None, _kq_spec_prefix=None
                    )
                    _mem_policy.cover_admission_shortfall(gen_stub, 500)
                assert seen_ev_wants == [400]
            finally:
                pw_p.close()
                pd_p.close()

            # 7) diffusion_gemma._cache_state slices unrotated _idx == 0 to width 0.
            br_z = BatchRotatingKVCache(max_size=4, left_padding=[0, 0])
            kz, vz = _rand_kv(2, 2, 4, 16, seed=2808)
            br_z.keys = kz
            br_z.values = vz
            br_z._offset = 4
            br_z._idx = 0
            br_z.rotated = False
            st_z = _dg_cache_state(br_z)
            assert st_z is not None and int(st_z[0].shape[2]) == 0

            # 8) Gemma 4 rollback pre-check rejects stock BatchRotatingKVCache
            # with _idx < trim or refusing _mtp_undo before mutating layer 0.
            l0_ok = KVCache()
            l0_ok.update_and_fetch(k12, v12)
            br_bad = BatchRotatingKVCache(max_size=8, left_padding=[0, 0])
            br_bad.keys = kz
            br_bad.values = vz
            br_bad._offset = 8
            br_bad.offset = mx.array([8, 8], dtype=mx.int32)
            br_bad._idx = 1
            br_bad.rotated = True
            with pytest.raises(RuntimeError, match="cannot trim"):
                Gemma4LM.rollback_speculative_cache(
                    Gemma4LM.__new__(Gemma4LM),
                    [l0_ok, br_bad],
                    None,
                    accepted=0,
                    block_size=4,
                )
            assert l0_ok.offset == 12

            br_undo = BatchRotatingKVCache(max_size=8, left_padding=[0, 0])
            br_undo.keys = kz
            br_undo.values = vz
            br_undo._offset = 8
            br_undo.offset = mx.array([8, 8], dtype=mx.int32)
            br_undo._idx = 4
            br_undo.rotated = False
            br_undo._mtp_undo = ({}, kz[:, :, :1, :], vz[:, :, :1, :])
            with pytest.raises(RuntimeError, match="cannot trim"):
                Gemma4LM.rollback_speculative_cache(
                    Gemma4LM.__new__(Gemma4LM),
                    [l0_ok, br_undo],
                    None,
                    accepted=0,
                    block_size=4,
                )
            assert l0_ok.offset == 12

            # 9) Vendored _mtp_rounds_batch empty-reread fallback normalizes
            # mixed wrapped PagedBatchWindowKVCache + dense layers with left_padding=None.
            l_mw0 = p_w.create_lease(window_size=4)
            l_mw1 = p_w.create_lease(window_size=4)
            cw0 = PagedWindowKVCache.create(p_w, l_mw0, 0, 4)
            cw1 = PagedWindowKVCache.create(p_w, l_mw1, 0, 4)
            k10, v10 = _rand_kv(1, 2, 10, 64, seed=2809)
            k2, v2 = _rand_kv(1, 2, 2, 64, seed=2810)
            cw0.update_and_fetch(k10, v10)
            cw1.update_and_fetch(k2, v2)
            mx.eval(*cw0.pool_eval_arrays(), *cw1.pool_eval_arrays())
            pb_mw = PagedBatchWindowKVCache.merge([cw0, cw1])
            bc_md = BatchKVCache([0, 8])
            bc_md.keys = mx.zeros((2, 2, 10, 64), dtype=mx.float16)
            bc_md.values = mx.zeros((2, 2, 10, 64), dtype=mx.float16)
            bc_md.keys[0:1] = k10
            bc_md.keys[1:2, :, 8:10, :] = k2
            bc_md.values[0:1] = v10
            bc_md.values[1:2, :, 8:10, :] = v2
            bc_md._idx = 10
            bc_md.offset = mx.array([10, 2], dtype=mx.int32)
            recorded_skv: list[tuple[dict, object]] = []

            class _StubDrafterMtp:
                config = types.SimpleNamespace(block_size=2)
                prefer_requested_block_size = True
                accept_lens: list[int] = []
                supports_ragged_batch_acceptance = False
                supports_left_padded_prefill = False

                def reset(self, *_a, **_kw):
                    pass

                def set_shared_kv(self, skv, *_a, left_padding=None, **_kw):
                    recorded_skv.append((skv, left_padding))

                def release_shared_kv(self):
                    pass

            class _StubTargetLm:
                model = types.SimpleNamespace(layers=[])

            with monkeypatch.context() as mp_mtp:
                mp_mtp.setattr(
                    "gmlx.spec.helpers._mtp_shared_kv_from_prompt_cache",
                    lambda *_a, **_kw: {},
                )
                gen_mtp = _vend_mtp._mtp_rounds_batch(
                    _StubTargetLm(),
                    _StubDrafterMtp(),
                    [pb_mw, bc_md],
                    mx.zeros((2, 1, 16), dtype=mx.float16),
                    {
                        "sliding": (PagedKVView(pb_mw, "k"), PagedKVView(pb_mw, "v")),
                        "full": (bc_md.keys, bc_md.values),
                    },
                    first_bonus=mx.array([1, 2], dtype=mx.int32),
                    max_tokens=1,
                    sampler=lambda x: mx.argmax(x, axis=-1),
                    draft_block_size=2,
                    greedy_sampling=True,
                )
                list(gen_mtp)
            assert len(recorded_skv) == 1
            skv_in, lp_in = recorded_skv[0]
            assert lp_in is None
            assert mx.allclose(skv_in["sliding"][0][1:2, :, :2, :], k2)
            assert mx.allclose(skv_in["full"][0][1:2, :, :2, :], k2)

            # Round-loop empty-reread fallback with ragged accepts [1, 0] and
            # row 0 finishing (filter -> keep row 1): both PagedKVView and dense
            # layers must arrive prefix-aligned with left_padding=None.
            k_step, v_step = _rand_kv(2, 2, 2, 64, seed=2811)
            recorded_skv.clear()
            round_calls = [0]

            class _RoundVerifyStub:
                def __init__(self, skv_d, target_toks):
                    self.hidden = mx.zeros((2, 2, 16), dtype=mx.float16)
                    self.shared_kv_states = skv_d
                    self.target_tokens = target_toks

                def commit(self, _lm, caches, accepted_l, bs):
                    # Ragged trim: mutates bc_md.left_padding via finalize().
                    from gmlx._vendor.mlx_vlm.speculative.cache_state import (
                        _trim_append_caches,
                    )

                    _trim_append_caches(caches, [a + 1 for a in accepted_l], bs)

                def abort(self):
                    pass

            def _stub_verify(_lm, _vin, caches, _sampler, **_kw):
                round_calls[0] += 1
                if round_calls[0] == 1:
                    kv_s = caches[0].update_and_fetch(k_step, v_step)
                    kv_f = caches[1].update_and_fetch(k_step, v_step)
                    return _RoundVerifyStub(
                        {"sliding": kv_s, "full": kv_f},
                        mx.array([[5, 99], [7, 8]], dtype=mx.int32),
                    )
                # Round 2 (1 surviving row): emit EOS 99 to exit cleanly.
                k1_s, v1_s = _rand_kv(1, 2, 2, 64, seed=2812)
                kv_s2 = caches[0].update_and_fetch(k1_s, v1_s)
                kv_f2 = caches[1].update_and_fetch(k1_s, v1_s)
                r2 = _RoundVerifyStub(
                    {"sliding": kv_s2, "full": kv_f2},
                    mx.array([[99, 99]], dtype=mx.int32),
                )
                r2.hidden = mx.zeros((1, 2, 16), dtype=mx.float16)
                r2.commit = lambda *_a, **_kw: None  # type: ignore[method-assign]
                return r2

            def _stub_draft_active(_dm, b_act, *_a, **_kw):
                if len(b_act) == 2:
                    return mx.array([[5], [9]], dtype=mx.int32)
                return mx.array([[99]], dtype=mx.int32)

            with monkeypatch.context() as mp_mtp2:
                mp_mtp2.setattr(
                    "gmlx.spec.helpers._mtp_shared_kv_from_prompt_cache",
                    lambda *_a, **_kw: {},
                )
                mp_mtp2.setattr(_vend_mtp, "_mtp_verify_target", _stub_verify)
                mp_mtp2.setattr(
                    _vend_mtp, "_mtp_draft_block_active", _stub_draft_active
                )
                list(
                    _vend_mtp._mtp_rounds_batch(
                        _StubTargetLm(),
                        _StubDrafterMtp(),
                        [pb_mw, bc_md],
                        mx.zeros((2, 1, 16), dtype=mx.float16),
                        {
                            "sliding": (PagedKVView(pb_mw, "k"), PagedKVView(pb_mw, "v")),
                            "full": (bc_md.keys, bc_md.values),
                        },
                        first_bonus=mx.array([1, 2], dtype=mx.int32),
                        max_tokens=4,
                        sampler=lambda x: mx.argmax(x, axis=-1),
                        draft_block_size=2,
                        greedy_sampling=True,
                        eos_token_ids={99},
                    )
                )
            assert len(recorded_skv) >= 2
            skv_r1, lp_r1 = recorded_skv[1]
            assert lp_r1 is None
            # Surviving row 1 has 3 valid tokens: original k2 + k_step[1:2, :, :1, :].
            exp_r1 = mx.concatenate([k2, k_step[1:2, :, :1, :]], axis=2)
            assert skv_r1["sliding"][0].shape[0] == 1
            assert skv_r1["full"][0].shape[0] == 1
            assert mx.allclose(skv_r1["sliding"][0][:, :, :3, :], exp_r1)
            assert mx.allclose(skv_r1["full"][0][:, :, :3, :], exp_r1)
            release_prompt_cache([pb_mw])

            # Dense sliding-window tensor (supports_paged_view=False on
            # PagedBatchWindowKVCache, unclamped shadow left_padding=[0, 8]
            # with T_win=4) and wrapped BatchRotatingKVCache + PagedBatchKVCache
            # both align per-layer in _mtp_rounds_batch entry fallback.
            p_wnv = _make_win_pool(num_layers=1, page_size=128, context_length=512)
            p_wnv.supports_paged_view = False
            try:
                cw_nv0 = PagedWindowKVCache.create(p_wnv, p_wnv.create_lease(window_size=4), 0, 4)
                cw_nv1 = PagedWindowKVCache.create(p_wnv, p_wnv.create_lease(window_size=4), 0, 4)
                cw_nv0.update_and_fetch(k10, v10)
                cw_nv1.update_and_fetch(k2, v2)
                mx.eval(*cw_nv0.pool_eval_arrays(), *cw_nv1.pool_eval_arrays())
                pb_wnv = PagedBatchWindowKVCache.merge([cw_nv0, cw_nv1])
                dense_win_k, dense_win_v = pb_wnv._materialize_padded_kv(left_align=False)
                assert dense_win_k is not None and int(dense_win_k.shape[2]) == 4
                bc_md2 = BatchKVCache([0, 8])
                bc_md2.keys = mx.zeros((2, 2, 10, 64), dtype=mx.float16)
                bc_md2.values = mx.zeros((2, 2, 10, 64), dtype=mx.float16)
                bc_md2.keys[0:1] = k10
                bc_md2.keys[1:2, :, 8:10, :] = k2
                bc_md2.values[0:1] = v10
                bc_md2.values[1:2, :, 8:10, :] = v2
                bc_md2._idx = 10
                bc_md2.offset = mx.array([10, 2], dtype=mx.int32)
                recorded_skv.clear()
                with monkeypatch.context() as mp_nv:
                    mp_nv.setattr(
                        "gmlx.spec.helpers._mtp_shared_kv_from_prompt_cache",
                        lambda *_a, **_kw: {},
                    )
                    list(
                        _vend_mtp._mtp_rounds_batch(
                            _StubTargetLm(),
                            _StubDrafterMtp(),
                            [pb_wnv, bc_md2],
                            mx.zeros((2, 1, 16), dtype=mx.float16),
                            {
                                "sliding": (dense_win_k, dense_win_v),
                                "full": (bc_md2.keys, bc_md2.values),
                            },
                            first_bonus=mx.array([1, 2], dtype=mx.int32),
                            max_tokens=1,
                            sampler=lambda x: mx.argmax(x, axis=-1),
                            draft_block_size=2,
                            greedy_sampling=True,
                        )
                    )
                assert len(recorded_skv) == 1
                skv_nv, lp_nv = recorded_skv[0]
                assert lp_nv is None
                assert mx.allclose(skv_nv["sliding"][0][1:2, :, :2, :], k2)
                assert mx.allclose(skv_nv["sliding"][0][0:1, :, :4, :], k10[:, :, -4:, :])
                assert mx.allclose(skv_nv["full"][0][1:2, :, :2, :], k2)
                release_prompt_cache([pb_wnv])
            finally:
                p_wnv.close()

            p_d.drain()
            p_w.drain()
            assert p_d.live_page_count() == 0
            assert p_w.live_page_count() == 0
        finally:
            p_w.close()
            p_d.close()

    def test_exact_retry_pending_flush_swa_mask_and_shared_kv_alignment(self, monkeypatch):
        """Verify paged exact-cache retry and stock skip, boolean pending-flush
        reconciliation, run_step_d sibling pending accounting, scalar SWA mask
        validity guard, unified shared-KV alignment/slicing, idempotent APCBlock
        release, dense-fallback class identity, and MSAKVCache truncation."""
        import gc
        import threading
        import weakref

        from gmlx._vendor.mlx_vlm import apc as _apc
        from gmlx._vendor.mlx_vlm.apc_adapters import merge_cache_entries
        from gmlx._vendor.mlx_vlm.apc_coordinator import APCCoordinator
        from gmlx._vendor.mlx_vlm.generate.ar import PromptProcessingBatch
        from gmlx._vendor.mlx_vlm.speculative.drafters.gemma4_assistant.masks import (
            bidirectional_swa_mask,
        )
        from gmlx.cache.apc_manager import GmlxAPCManager
        from gmlx.cache.kv_cache import BatchKVCache
        from gmlx.cache.snapshot import _exact_retirement
        from gmlx.memory import policy as _mem_policy
        from gmlx.memory import reclaim as _mem_reclaim
        from gmlx.models.gemma4.language import (
            Gemma4TextModel,
            LanguageModel as Gemma4LM,
        )
        from gmlx.models.minimax_m3 import MSAKVCache
        from gmlx.spec import speculative as _spec

        p_d = _make_dense_pool(num_layers=1, page_size=128, context_length=512)
        p_w = _make_win_pool(num_layers=1, page_size=128, context_length=512)
        p_d.attach_budget_peer(p_w)
        try:
            # 1) Stock APCManager.lookup_exact_cache skips LayerPageSpan entries
            # (never destroying them), and _lookup_exact_paged retries after
            # ClusterCacheMiss on E_long to return healthy E_short.
            from gmlx.cluster.cache import ClusterCacheMiss

            class _RemoteStub:
                cluster_remote = True

                def __init__(self, fail: bool):
                    self.fail = fail
                    self.evicted = False

                def prefix_cache_clone(self, min_capacity_tokens=None):
                    if self.fail:
                        raise ClusterCacheMiss("remote evicted")
                    return _RemoteStub(False)

                def release(self):
                    pass

            mgr_ex = GmlxAPCManager(num_blocks=8, block_size=16)
            mgr_ex._exact_cache_max = 8
            k32, v32 = _rand_kv(1, 2, 32, 64, seed=2901)
            k64, v64 = _rand_kv(1, 2, 64, 64, seed=2902)
            c_short = PagedKVCache.create(p_d, p_d.create_lease(), 0)
            c_short.update_and_fetch(k32, v32)
            mx.eval(*c_short.pool_eval_arrays())
            c_long = PagedKVCache.create(p_d, p_d.create_lease(), 0)
            c_long.update_and_fetch(k64, v64)
            mx.eval(*c_long.pool_eval_arrays())
            rem_ok = _RemoteStub(False)
            rem_stale = _RemoteStub(False)
            toks_80 = list(range(1, 81))
            assert mgr_ex.store_exact_cache(toks_80[:32], [c_short, rem_ok], retire=True)
            assert mgr_ex.store_exact_cache(toks_80[:64], [c_long, rem_stale], retire=True)
            release_prompt_cache([c_short, c_long])
            # Direct stock lookup must skip paged entries and leave both intact.
            stock_hit, stock_len = _apc.APCManager.lookup_exact_cache(mgr_ex, toks_80)
            assert stock_hit is None and stock_len == 0
            assert len(mgr_ex._exact_cache) == 2
            # Mark E_long's stored remote clone as stale: lookup_exact_cache
            # must pop E_long, retry in _lookup_exact_paged, and return E_short.
            for ent in mgr_ex._exact_cache.values():
                if len(ent.token_ids) == 64:
                    ent.prompt_cache[1].fail = True
            hit_ex, hit_len = mgr_ex.lookup_exact_cache(toks_80)
            assert hit_ex is not None and hit_len == 32
            assert len(mgr_ex._exact_cache) == 1
            release_prompt_cache(hit_ex)
            mgr_ex.clear()
            p_d.drain()
            assert p_d.live_page_count() == 0

            # 2) PagePool on-thread flushes preserve _pending_evict_flush when
            # residual quarantine remains or when drain() raises.
            p_pend = _make_dense_pool(num_layers=1, page_size=128, context_length=512)
            try:
                l0 = p_pend.create_lease()
                c0 = PagedKVCache.create(p_pend, l0, 0)
                c0.update_and_fetch(k32, v32)
                mx.eval(*c0.pool_eval_arrays())
                ext0_p = p_pend._extents[0]
                assert ext0_p is not None
                if ext0_p.num_pages > 1:
                    fk, fv = _rand_kv(1, 2, 128 * (ext0_p.num_pages - 1), 64, seed=2903)
                    c0.update_and_fetch(fk, fv)
                    mx.eval(*c0.pool_eval_arrays())
                l1 = p_pend.create_lease()
                c1 = PagedKVCache.create(p_pend, l1, 0)
                c1.update_and_fetch(k32, v32)
                mx.eval(*c1.pool_eval_arrays())
                assert p_pend._extents[1] is not None
                e1_bytes = p_pend._extents[1].total_bytes
                # Release c1 so ext1 is droppable (freed_self == e1_bytes),
                # while keeping a synthetic quarantine entry and arming
                # _pending_evict_flush.
                release_prompt_cache([c1])
                p_pend.drain()
                p_pend._pending_evict_flush = True
                orig_drain_pp = p_pend.drain

                def _drain_keep_quar():
                    orig_drain_pp()
                    p_pend._quarantine_pages.append((p_pend._epoch, l0.pages[0]))
                    return 0

                p_pend.drain = _drain_keep_quar  # type: ignore[method-assign]
                try:
                    freed_pe, _ = p_pend.evict_bytes_result(e1_bytes)
                    assert freed_pe >= e1_bytes
                    assert p_pend._pending_evict_flush is True
                    assert p_pend.has_pending_evict()
                    # Also check reclaim_non_evicting_result and flush_reclaimed_extents_result.
                    p_pend._pending_evict_flush = True
                    p_pend.reclaim_non_evicting_result(p_pend.bytes_per_page)
                    assert p_pend._pending_evict_flush is True
                    p_pend._pending_evict_flush = True
                    p_pend.flush_reclaimed_extents_result()
                    assert p_pend._pending_evict_flush is True
                finally:
                    p_pend.drain = orig_drain_pp  # type: ignore[method-assign]
                    p_pend._quarantine_pages.clear()
                # If drain() raises in flush_reclaimed_extents_result, flag survives.
                p_pend._pending_evict_flush = True

                def _drain_boom():
                    raise RuntimeError("drain boom")

                p_pend.drain = _drain_boom  # type: ignore[method-assign]
                try:
                    with pytest.raises(RuntimeError, match="drain boom"):
                        p_pend.flush_reclaimed_extents_result()
                    assert p_pend._pending_evict_flush is True
                finally:
                    p_pend.drain = orig_drain_pp  # type: ignore[method-assign]
                    p_pend._pending_evict_flush = False
                release_prompt_cache([c0])
                p_pend.drain()
            finally:
                p_pend.close()

            # 3) run_step_d credits sibling pending bytes from off-thread
            # evict_bytes_result and populates pool_pending_out.
            # cover_admission_shortfall does not over-seed pool_pending_seen
            # beyond pd_b, and PagePool cb_rem ignores trapped sibling pool_bytes.
            p_sa = _make_dense_pool(num_layers=1, page_size=128, context_length=2048)
            p_sb = _make_win_pool(num_layers=1, page_size=128, context_length=2048)
            p_sa.attach_budget_peer(p_sb)
            try:
                lsa = p_sa.create_lease()
                csa = PagedKVCache.create(p_sa, lsa, 0)
                csa.update_and_fetch(k32, v32)
                mx.eval(*csa.pool_eval_arrays())
                spsa = p_sa.capture_span(lsa, 32, retire=True)
                release_prompt_cache([csa])

                lsb = p_sb.create_lease(window_size=128)
                csb = PagedWindowKVCache.create(p_sb, lsb, 0, 128)
                csb.update_and_fetch(k32, v32)
                mx.eval(*csb.pool_eval_arrays())
                spsb = p_sb.capture_span(lsb, 32, retire=True)
                release_prompt_cache([csb])
                p_sa.drain()
                p_sb.drain()
                ea_b = p_sa.slab_bytes()
                eb_b = p_sb.slab_bytes()
                # Register callback only on p_sb that releases both spans
                # (simulating hybrid entry eviction triggered by later pool p_sb).
                def _ev_both(_w):
                    if spsa is not None and not spsa.is_released:
                        spsa.release()
                    if spsb is not None and not spsb.is_released:
                        spsb.release()
                    return ea_b + eb_b

                p_sb.register_evict_callback(_ev_both)
                pout: dict[int, int] = {}
                step_d_res: list[tuple[int, int]] = []
                with monkeypatch.context() as mp_sd:
                    mp_sd.setattr(
                        _mem_reclaim,
                        "registered_holders",
                        lambda kind: [p_sa, p_sb] if kind == "kvpool" else [],
                    )
                    mp_sd.setattr(_mem_reclaim, "_evict_apc_tier", lambda *_a, **_kw: 0)
                    mp_sd.setattr(_mem_reclaim, "_evict_fallback_apc_participants", lambda *_a, **_kw: (0, 0))
                    mp_sd.setattr(_mem_reclaim, "_evict_kinds", lambda *_a, **_kw: (0, 0))
                    mp_sd.setattr(_mem_reclaim, "_evict_spec_prefix_tier", lambda *_a, **_kw: (0, 0))

                    def _run_step_d_off():
                        step_d_res.append(
                            _mem_reclaim.run_step_d(ea_b + eb_b, pool_pending_out=pout)
                        )

                    t_sd = threading.Thread(target=_run_step_d_off)
                    t_sd.start()
                    t_sd.join()
                assert step_d_res[0][1] >= ea_b + eb_b
                assert pout.get(id(p_sa), 0) >= ea_b
                assert pout.get(id(p_sb), 0) >= eb_b
                p_sa.flush_reclaimed_extents_result()
                p_sb.flush_reclaimed_extents_result()

                # cover_admission_shortfall must not over-seed pool_pending_seen
                # beyond pd_b on either real run_step_d or 1-arg monkeypatched stub.
                seen_wants_cap: list[int] = []

                class _OffPoolCapStub:
                    def __init__(self):
                        self._lock = threading.RLock()

                    def os_reclaimable_bytes(self):
                        return 0

                    def os_evictable_bytes(self):
                        return 1000

                    def _is_off_owner_thread(self):
                        return True

                    def _estimate_pending_drop_bytes_locked(self):
                        return 10_000

                    def has_flushable_work(self):
                        return False

                    def evict_bytes_result(self, want):
                        seen_wants_cap.append(int(want))
                        return 0, 0

                cap_stub = _OffPoolCapStub()
                gen_cap = types.SimpleNamespace(
                    kv_pool=cap_stub, apc_manager=None, _kq_spec_prefix=None
                )
                with monkeypatch.context() as mp_cap:
                    mp_cap.setattr(mx, "get_cache_memory", lambda: 0)
                    mp_cap.setattr(_mem_reclaim, "reclaimables", lambda _k=None: ())
                    mp_cap.setattr(_mem_reclaim, "peer_reclaimable_bytes", lambda: 0)
                    mp_cap.setattr(_mem_reclaim, "snapshot_store", lambda: None)
                    mp_cap.setattr(_mem_reclaim, "_maybe_register_apc", lambda *_a, **_kw: None)
                    mp_cap.setattr(_mem_reclaim, "run_step_d", lambda _n: (0, 100))
                    mp_cap.setattr(
                        _mem_reclaim,
                        "registered_holders",
                        lambda kind: [cap_stub] if kind == "kvpool" else [],
                    )
                    mp_cap.setattr(_mem_policy, "_clear_cache", lambda: None)
                    _mem_policy.cover_admission_shortfall(gen_cap, 500)
                # With heuristic re-read removed, a 1-arg stub leaves pool_pending_seen
                # empty (want == left == 400, never over-seeding 10_000).
                assert seen_wants_cap and seen_wants_cap[0] == 400
                # Also verify pool_pending_out path seeds exact per-pool pending (0 if uncredited).
                seen_wants_cap.clear()

                def _step_d_out(_n, *, pool_pending_out=None):
                    if pool_pending_out is not None:
                        pool_pending_out[id(cap_stub)] = 40
                    return (0, 100)

                with monkeypatch.context() as mp_cap2:
                    mp_cap2.setattr(mx, "get_cache_memory", lambda: 0)
                    mp_cap2.setattr(_mem_reclaim, "reclaimables", lambda _k=None: ())
                    mp_cap2.setattr(_mem_reclaim, "peer_reclaimable_bytes", lambda: 0)
                    mp_cap2.setattr(_mem_reclaim, "snapshot_store", lambda: None)
                    mp_cap2.setattr(_mem_reclaim, "_maybe_register_apc", lambda *_a, **_kw: None)
                    mp_cap2.setattr(_mem_reclaim, "run_step_d", _step_d_out)
                    mp_cap2.setattr(
                        _mem_reclaim,
                        "registered_holders",
                        lambda kind: [cap_stub] if kind == "kvpool" else [],
                    )
                    mp_cap2.setattr(_mem_policy, "_clear_cache", lambda: None)
                    _mem_policy.cover_admission_shortfall(gen_cap, 500)
                assert seen_wants_cap and seen_wants_cap[0] == 440

                # cb_rem ignores trapped sibling pool_bytes drops (os_evictable_bytes == 0).
                p_ta = _make_dense_pool(num_layers=1, page_size=128, context_length=2048)
                p_tb = _make_dense_pool(num_layers=1, page_size=128, context_length=2048)
                p_ta.attach_budget_peer(p_tb)
                try:
                    # Put a live row and an idle span in the same extent on p_tb -> trapped.
                    l_trap = p_tb.create_lease()
                    c_trap = PagedKVCache.create(p_tb, l_trap, 0)
                    c_trap._bind_if_needed(k32, v32)
                    ext_tb = p_tb._allocate_extent(4)
                    assert ext_tb is not None
                    p_tb._bind_lease_pages(
                        l_trap, p_tb._claim_run(ext_tb.extent_id, 0, 1), True, offset=0, committed=0
                    )
                    c_trap.update_and_fetch(k32, v32)
                    mx.eval(*c_trap.pool_eval_arrays())
                    sp_trap = p_tb.capture_span(l_trap, 32, retire=True)
                    release_prompt_cache([c_trap])
                    l_live = p_tb.create_lease()
                    c_live = PagedKVCache.create(p_tb, l_live, 0)
                    p_tb._bind_lease_pages(
                        l_live, p_tb._claim_run(ext_tb.extent_id, 1, 1), True, offset=0, committed=0
                    )
                    c_live.update_and_fetch(k32, v32)
                    mx.eval(*c_live.pool_eval_arrays())
                    # Evictable span on p_ta.
                    l_ev = p_ta.create_lease()
                    c_ev = PagedKVCache.create(p_ta, l_ev, 0)
                    c_ev.update_and_fetch(k32, v32)
                    mx.eval(*c_ev.pool_eval_arrays())
                    sp_ev = p_ta.capture_span(l_ev, 32, retire=True)
                    release_prompt_cache([c_ev])
                    p_ta.drain()
                    p_tb.drain()
                    assert sp_trap is not None and p_tb._ext_slot(sp_trap.pages[0])[0] is p_tb._extents[l_live.extent_id]
                    assert p_tb.os_evictable_bytes() == 0
                    cb2_ran = [0]

                    def _cb_trapped_only(_w):
                        if sp_trap is not None and not sp_trap.is_released:
                            sp_trap.release()
                        return p_tb.bytes_per_page

                    def _cb_evict_sa(_w):
                        cb2_ran[0] += 1
                        if sp_ev is not None and not sp_ev.is_released:
                            sp_ev.release()
                        return p_ta.bytes_per_page

                    p_ta.register_evict_callback(_cb_trapped_only)
                    p_ta.register_evict_callback(_cb_evict_sa)
                    freed_tr, _ = p_ta.evict_bytes_result(p_ta.bytes_per_page)
                    assert cb2_ran[0] == 1 and freed_tr >= p_ta.bytes_per_page
                    release_prompt_cache([c_live])
                    p_ta.drain()
                    p_tb.drain()
                finally:
                    p_tb.close()
                    p_ta.close()
            finally:
                p_sb.close()
                p_sa.close()

            # 4) bidirectional_swa_mask scalar fast path checks kv_valid_len.
            m_pad = bidirectional_swa_mask(
                query_len=2,
                query_offset=4,
                kv_len=8,
                window=16,
                kv_valid_len=4,
                key_offset=0,
            )
            assert m_pad is not None
            mx.eval(m_pad)
            assert bool(mx.all(m_pad[..., :4] == 0.0).item())
            assert bool(mx.all(mx.isneginf(m_pad[..., 4:])).item())
            assert (
                bidirectional_swa_mask(
                    query_len=2,
                    query_offset=4,
                    kv_len=8,
                    window=16,
                    kv_valid_len=8,
                    key_offset=0,
                )
                is None
            )

            # 5) _materialize_shared_kv per-layer alignment, _slice_shared_kv_batch
            # prefix_align=True across row filtering, and Gemma4TextModel.__call__
            # retaining W + bs - 1 pre-rollback width under explicit_commit.
            k20, v20 = _rand_kv(1, 2, 20, 64, seed=2904)
            k6, v6 = _rand_kv(1, 2, 6, 64, seed=2905)
            win_k = mx.zeros((2, 2, 12, 64), dtype=mx.float16)
            win_v = mx.zeros((2, 2, 12, 64), dtype=mx.float16)
            win_k[0:1] = k20[:, :, -12:, :]
            win_v[0:1] = v20[:, :, -12:, :]
            win_k[1:2, :, 6:12, :] = k6
            win_v[1:2, :, 6:12, :] = v6
            mat_skv = _spec._materialize_shared_kv(
                {"sliding": (win_k, win_v)},
                left_align=True,
                left_padding=mx.array([0, 14], dtype=mx.int32),
                kv_valid_len=mx.array([20, 6], dtype=mx.int32),
            )
            assert mx.allclose(mat_skv["sliding"][0][0:1], k20[:, :, -12:, :])
            assert mx.allclose(mat_skv["sliding"][0][1:2, :, :6, :], k6)
            assert mx.allclose(
                mat_skv["sliding"][0][1:2, :, 6:12, :],
                mx.zeros((1, 2, 6, 64), dtype=mx.float16),
            )

            # _slice_shared_kv_batch with prefix_align=True aligns wrapped window
            # and full layers before filtering out row 0.
            full_k = mx.zeros((2, 2, 20, 64), dtype=mx.float16)
            full_v = mx.zeros((2, 2, 20, 64), dtype=mx.float16)
            full_k[0:1] = k20
            full_v[0:1] = v20
            full_k[1:2, :, 14:20, :] = k6
            full_v[1:2, :, 14:20, :] = v6
            sliced_al = _spec._slice_shared_kv_batch(
                {"full": (full_k, full_v), "sliding": (win_k, win_v)},
                rejected_global=2,
                accepted_list=[1, 1],
                max_a=1,
                pre_filter_positions=[18, 4],
                prefix_align=True,
            )
            keep1 = mx.array([1], dtype=mx.int32)
            assert mx.allclose(sliced_al["full"][0][keep1][:, :, :4, :], k6[:, :, :4, :])
            assert mx.allclose(sliced_al["sliding"][0][keep1][:, :, :4, :], k6[:, :, :4, :])

            # Gemma4TextModel.__call__ with explicit_commit=True retains W + bs - 1.
            p_g4 = _make_win_pool(num_layers=1, page_size=128, context_length=512)
            try:
                gw0 = PagedWindowKVCache.create(p_g4, p_g4.create_lease(window_size=8), 0, 8)
                gw1 = PagedWindowKVCache.create(p_g4, p_g4.create_lease(window_size=8), 0, 8)
                k12, v12 = _rand_kv(1, 2, 12, 64, seed=2906)
                gw0.update_and_fetch(k12, v12)
                gw1.update_and_fetch(k6, v6)
                mx.eval(*gw0.pool_eval_arrays(), *gw1.pool_eval_arrays())
                pb_g4 = PagedBatchWindowKVCache.merge([gw0, gw1])
                mark_explicit_commit([pb_g4], True)
                k_ver, v_ver = _rand_kv(2, 2, 4, 64, seed=2907)
                # Verify step of bs=4 on W=8 -> extra_tail=3 -> width 11.
                pv_k, pv_v = pb_g4.update_and_fetch(k_ver, v_ver)
                assert isinstance(pv_k, PagedKVView)

                class _FakeG4Layer:
                    layer_type = "sliding_attention"

                    def __call__(self, h, m, c, **_kw):
                        return h, (pv_k, pv_v), 0

                g4_tm = Gemma4TextModel.__new__(Gemma4TextModel)
                g4_tm.layers = [_FakeG4Layer()]
                g4_tm.previous_kvs = [0]
                g4_tm.first_kv_shared_layer_idx = 1
                g4_tm.hidden_size_per_layer_input = 0
                g4_tm.window_size = 8
                g4_tm.embed_scale = 1.0
                g4_tm.embed_tokens = lambda x: mx.zeros((x.shape[0], x.shape[1], 16), dtype=mx.float16)
                g4_tm.norm = lambda x: x
                g4_tm._dflash_capture = None
                g4_tm._make_masks = lambda *_a, **_kw: [None]
                g4_tm._kept_from = lambda *_a, **_kw: None
                skv_sink: dict = {}
                g4_tm(
                    mx.zeros((2, 4), dtype=mx.int32),
                    cache=[pb_g4],
                    shared_kv_sink=skv_sink,
                )
                assert "sliding_attention" in skv_sink
                sk_arr, sv_arr = skv_sink["sliding_attention"]
                assert isinstance(sk_arr, mx.array) and int(sk_arr.shape[2]) == 11
                # Slicing rejected_global=3 retains full W=8 tokens for row 0.
                assert int(sk_arr[:, :, : 11 - 3, :].shape[2]) == 8
                assert mx.allclose(
                    sk_arr[0:1, :, :8, :],
                    mx.concatenate([k12[:, :, 5:12, :], k_ver[0:1, :, :1, :]], axis=2),
                )
                release_prompt_cache([pb_g4])
                p_g4.drain()
            finally:
                p_g4.close()

            # 6) _owned_decode_rounds_batch and owned_server_rounds_batch drop
            # wrapper locals before yield from suspension.
            class _SentinelPayload:
                pass

            sentinel_h = _SentinelPayload()
            sentinel_skv = _SentinelPayload()
            sentinel_pt = _SentinelPayload()
            sentinel_fb = mx.array([7], dtype=mx.int32)
            ref_h = weakref.ref(sentinel_h)
            ref_skv = weakref.ref(sentinel_skv)
            ref_pt = weakref.ref(sentinel_pt)

            def _fake_body(*_a, **_kw):
                _kw.clear()
                yield ([1], {})

            with monkeypatch.context() as mp_wrap:
                mp_wrap.setattr(_spec, "_owned_decode_rounds_batch_body", _fake_body)
                mp_wrap.setattr(_spec, "_buffer_mtp_target_cache", lambda *_a, **_kw: None)
                gen_w = _spec.owned_server_rounds_batch(
                    types.SimpleNamespace(),
                    types.SimpleNamespace(),
                    [],
                    sentinel_h,  # type: ignore[arg-type]
                    first_bonus=sentinel_fb,
                    max_tokens=2,
                    sampler=None,
                    shared_kv_states={"k": sentinel_skv},  # type: ignore[dict-item]
                    prompt_tokens=sentinel_pt,  # type: ignore[arg-type]
                )
                sentinel_h = None
                sentinel_skv = None
                sentinel_pt = None
                assert next(gen_w) == ([1], {})
                gc.collect()
                assert ref_h() is None and ref_skv() is None and ref_pt() is None
                gen_w.close()

            # All-finished adoption path in _owned_decode_rounds_batch_body
            # releases drafter._shared_kv before _filter_batch_rows_empty runs.
            order_af: list[str] = []

            class _DrafterAf:
                uses_shared_kv = True
                prefer_requested_block_size = True
                accept_lens: list[int] = []
                config = types.SimpleNamespace(block_size=2)
                _shared_kv = {"full": (k32, v32)}

                def reset(self, *_a, **_kw):
                    pass

                def release_shared_kv(self):
                    order_af.append("release_shared_kv")
                    self._shared_kv = None

                def set_shared_kv(self, *_a, **_kw):
                    pass

                def draft_block(self, *_a, **_kw):
                    return mx.array([[5]], dtype=mx.int32)

                def accept_tokens(self, *_a, **_kw):
                    pass

                def filter_batch(self, *_a, **_kw):
                    pass

            class _CacheAf(BatchKVCache):
                is_paged = True

                def filter(self, keep_indices):
                    if int(keep_indices.size) == 0:
                        order_af.append("filter_empty")
                        model_af._generator_injections.clear()
                    return super().filter(keep_indices)

            c_af = _CacheAf([0])
            c_af.update_and_fetch(k32[:, :, :4, :], v32[:, :, :4, :])
            model_af = types.SimpleNamespace(_generator_injections=[])
            lm_af = types.SimpleNamespace(
                __call__=lambda *_a, **_kw: mx.zeros((1, 2, 16), dtype=mx.float32),
            )
            drafter_af = _DrafterAf()

            def _fake_verify_af(*_a, **_kw):
                model_af._generator_injections.append({"dummy": True})
                return _spec._MTPVerifyResult(
                    hidden=mx.zeros((1, 2, 16), dtype=mx.float16),
                    shared_kv_states={"full": (k32[:, :, :5, :], v32[:, :, :5, :])},
                    logits=mx.zeros((1, 2, 16), dtype=mx.float32),
                )

            with monkeypatch.context() as mp_af:
                mp_af.setattr(_spec, "_mtp_verify_target", _fake_verify_af)
                mp_af.setattr(
                    _spec,
                    "_mtp_shared_kv_from_prompt_cache",
                    lambda *_a, **_kw: {"full": (k32[:, :, :5, :], v32[:, :, :5, :])},
                )
                mp_af.setattr(
                    _spec,
                    "_drain_injections",
                    lambda *_a, **_kw: None,
                    raising=False,
                )
                # Stop row 0 immediately after first verified token and clear
                # injections right after filter_empty so the loop breaks cleanly.
                orig_flt = c_af.filter

                def _flt_and_clear(idx):
                    res_f = orig_flt(idx)
                    if int(idx.size) == 0:
                        model_af._generator_injections.clear()
                    return res_f

                c_af.filter = _flt_and_clear  # type: ignore[method-assign]
                list(
                    _spec._owned_decode_rounds_batch(
                        model_af,
                        drafter_af,
                        lm_af,
                        [c_af],
                        hidden=mx.zeros((1, 1, 16), dtype=mx.float16),
                        b=[1],
                        shared_kv={"full": (k32[:, :, :4, :], v32[:, :, :4, :])},
                        seed_tokens=None,
                        emitted=[1],
                        max_tokens=2,
                        sampler=None,
                        draft_block_size=2,
                        stop_check=lambda _i, _t: True,
                    )
                )
            assert "release_shared_kv" in order_af and "filter_empty" in order_af
            assert order_af.index("release_shared_kv") < order_af.index("filter_empty")

            # 7) Mid-lookup and mid-store exception cleanup (zero leaks / intact free list).
            # (a) GmlxAPCManager.lookup_exact_cache releases paged_cache if super() raises.
            mgr_err = GmlxAPCManager(num_blocks=4, block_size=16)
            mgr_err._exact_cache_max = 4
            c_le = PagedKVCache.create(p_d, p_d.create_lease(), 0)
            c_le.update_and_fetch(k32, v32)
            mx.eval(*c_le.pool_eval_arrays())
            assert mgr_err.store_exact_cache(list(range(1, 33)), [c_le], retire=True)
            release_prompt_cache([c_le])
            with monkeypatch.context() as mp_le:
                mp_le.setattr(
                    _apc.APCManager,
                    "lookup_exact_cache",
                    lambda *_a, **_kw: (_ for _ in ()).throw(RuntimeError("disk boom")),
                )
                with pytest.raises(RuntimeError, match="disk boom"):
                    mgr_err.lookup_exact_cache(list(range(1, 40)))
            mgr_err.clear()
            p_d.drain()
            assert p_d.live_page_count() == 0

            # (b) apc_lookup_plan releases matched blocks and exact_cache on error.
            mgr_lp = GmlxAPCManager(num_blocks=4, block_size=16)
            b_lp = mgr_lp._acquire_existing(mgr_lp._free_head)
            assert b_lp.ref_cnt == 1
            leaked_rel = [0]

            class _RelProbe:
                def release(self):
                    leaked_rel[0] += 1

            with monkeypatch.context() as mp_lp:
                mp_lp.setattr(mgr_lp, "lookup_prefix", lambda *_a, **_kw: ([b_lp], 16))
                mp_lp.setattr(
                    mgr_lp,
                    "lookup_exact_cache",
                    lambda *_a, **_kw: ([_RelProbe()], 32),
                )
                mp_lp.setattr(
                    mgr_lp,
                    "lookup_prefix_disk_cache",
                    lambda *_a, **_kw: (_ for _ in ()).throw(RuntimeError("disk fail")),
                )
                with pytest.raises(RuntimeError, match="disk fail"):
                    _apc.apc_lookup_plan(
                        mgr_lp,
                        list(range(1, 65)),
                        extra_hash=0,
                        apc_mode="block",
                        safe_lookup_min=0,
                        suffix_is_text_only=lambda _n: True,
                        prefix_has_media=lambda _n: False,
                    )
            assert b_lp.ref_cnt == 0 and leaked_rel[0] == 1

            # (c) store_paged_kv_blocks mid-store error releases partial blocks
            # and restores evicted block to the free list.
            mgr_sp = GmlxAPCManager(num_blocks=4, block_size=16)
            c_sp = PagedKVCache.create(p_d, p_d.create_lease(), 0)
            c_sp.update_and_fetch(k64, v64)
            mx.eval(*c_sp.pool_eval_arrays())
            orig_attach = p_d.attach_block_handle
            attach_calls = [0]

            def _attach_fail_on_2(*a, **kw):
                attach_calls[0] += 1
                if attach_calls[0] == 2:
                    raise RuntimeError("attach boom")
                return orig_attach(*a, **kw)

            with monkeypatch.context() as mp_sp:
                mp_sp.setattr(p_d, "attach_block_handle", _attach_fail_on_2)
                with pytest.raises(RuntimeError, match="attach boom"):
                    mgr_sp.store_paged_kv_blocks(list(range(1, 65)), [c_sp])
            assert all(x.ref_cnt == 0 for x in mgr_sp.pool)
            # Free list must contain all 4 blocks with no cycle.
            seen_fl = []
            cur_fl = mgr_sp._free_head
            while cur_fl is not None:
                assert cur_fl not in seen_fl
                seen_fl.append(cur_fl)
                cur_fl = cur_fl.next
            assert len(seen_fl) == 4
            mgr_sp.clear()
            release_prompt_cache([c_sp])
            p_d.drain()
            assert p_d.live_page_count() == 0

            # (d) _store_kv_blocks_copy_body mid-chunk eval error unwinds
            # unflushed blocks and restores evicted block cleanly.
            mgr_cp = GmlxAPCManager(num_blocks=4, block_size=16)
            orig_mx_eval = mx.eval

            def _eval_boom(*_a, **_kw):
                raise RuntimeError("eval oom")

            with monkeypatch.context() as mp_cp:
                mp_cp.setenv("GMLX_APC_STORE_EVAL_CHUNK", "2")
                mp_cp.setattr(mx, "eval", _eval_boom)
                with pytest.raises(RuntimeError, match="eval oom"):
                    mgr_cp._store_kv_blocks_copy_body(
                        list(range(1, 65)), [k64], [v64]
                    )
            mx.eval = orig_mx_eval
            assert all(x.ref_cnt == 0 for x in mgr_cp.pool)
            assert len(mgr_cp.hash_table) == 0
            seen_cp = []
            cur_cp = mgr_cp._free_head
            while cur_cp is not None:
                assert cur_cp not in seen_cp
                seen_cp.append(cur_cp)
                cur_cp = cur_cp.next
            assert len(seen_cp) == 4

            # 8) Dense-fallback [dk, pk_fb] / [dr, pr_fb] prefix_cache_merge
            # delegates and trims to prefix_lens without mutating caller rows.
            k12_m, v12_m = _rand_kv(1, 2, 12, 64, seed=2908)
            k16_m, v16_m = _rand_kv(1, 2, 16, 64, seed=2909)
            dk_m = KVCache()
            dk_m.update_and_fetch(k16_m, v16_m)
            pk_fb = PagedKVCache.create(p_d, p_d.create_lease(), 0)
            pk_fb.update_and_fetch(k16_m, v16_m)
            mx.eval(dk_m.keys, dk_m.values, *pk_fb.pool_eval_arrays())
            pk_fb._switch_lease_to_dense()
            assert pk_fb.is_paged is True
            assert pk_fb._dense_fallback is True
            assert pk_fb.is_active_paged is False
            merged_dfb = merge_cache_entries([dk_m, pk_fb], [12, 10])
            assert isinstance(merged_dfb, BatchKVCache)
            assert [int(x) for x in merged_dfb.offset.tolist()] == [12, 10]
            # Caller-owned dk_m must not have been mutated in place.
            assert dk_m.offset == 16
            release_prompt_cache([pk_fb])

            dr_m = RotatingKVCache(max_size=32)
            dr_m.update_and_fetch(k16_m, v16_m)
            pr_fb = PagedWindowKVCache.create(p_w, p_w.create_lease(window_size=32), 0, 32)
            pr_fb.update_and_fetch(k16_m, v16_m)
            mx.eval(dr_m.keys, dr_m.values, *pr_fb.pool_eval_arrays())
            pr_fb._switch_lease_to_dense()
            assert pr_fb.is_paged is True
            assert pr_fb.is_paged_window is True
            assert pr_fb._dense_fallback is True
            assert pr_fb.is_active_paged is False
            merged_wfb = merge_cache_entries([dr_m, pr_fb], [12, 10])
            assert isinstance(merged_wfb, BatchRotatingKVCache)
            assert [int(x) for x in merged_wfb.offset.tolist()] == [12, 10]
            assert dr_m.offset == 16
            # Mismatched max_size returns None without mutating dr_m.
            pr_bad = PagedWindowKVCache.create(p_w, p_w.create_lease(window_size=16), 0, 16)
            pr_bad.update_and_fetch(k12_m, v12_m)
            assert merge_cache_entries([dr_m, pr_bad], [10, 10]) is None
            assert dr_m.offset == 16
            release_prompt_cache([pr_fb, pr_bad])

            # 9) n == 0, _idx == 0, force_dense_empty=True returns 4D zero arrays.
            p_nv0_d = _make_dense_pool(
                num_layers=1, page_size=128, context_length=512, supports_paged_view=False
            )
            p_nv0_w = _make_win_pool(
                num_layers=1, page_size=128, context_length=512, supports_paged_view=False
            )
            try:
                k0 = mx.zeros((2, 2, 0, 64), dtype=mx.float16)
                v0 = mx.zeros((2, 2, 0, 64), dtype=mx.float16)
                pb0_d = PagedBatchKVCache(
                    p_nv0_d,
                    0,
                    [
                        PagedKVCache.create(p_nv0_d, p_nv0_d.create_lease(), 0),
                        PagedKVCache.create(p_nv0_d, p_nv0_d.create_lease(), 0),
                    ],
                )
                kd0, vd0 = pb0_d.update_and_fetch(k0, v0)
                assert isinstance(kd0, mx.array) and kd0.shape == (2, 2, 0, 64)
                assert isinstance(vd0, mx.array) and vd0.shape == (2, 2, 0, 64)
                release_prompt_cache([pb0_d])

                pb0_w = PagedBatchWindowKVCache(
                    p_nv0_w,
                    0,
                    [
                        PagedWindowKVCache.create(p_nv0_w, p_nv0_w.create_lease(window_size=16), 0, 16),
                        PagedWindowKVCache.create(p_nv0_w, p_nv0_w.create_lease(window_size=16), 0, 16),
                    ],
                    16,
                )
                kw0, vw0 = pb0_w.update_and_fetch(k0, v0)
                assert isinstance(kw0, mx.array) and kw0.shape == (2, 2, 0, 64)
                assert isinstance(vw0, mx.array) and vw0.shape == (2, 2, 0, 64)
                release_prompt_cache([pb0_w])
            finally:
                p_nv0_w.close()
                p_nv0_d.close()

            # 10) row_ends.arm excludes PagedBatchWindowKVCache, trim_rows keeps
            # dense fallback right-aligned without _row_ends, and
            # row_ends_attention returns None for dense windowed tensors.
            from gmlx.cache import row_ends as _row_ends

            p_re = _make_win_pool(
                num_layers=1, page_size=128, context_length=512, supports_paged_view=False
            )
            try:
                re_f0 = PagedKVCache.create(p_d, p_d.create_lease(), 0)
                re_f1 = PagedKVCache.create(p_d, p_d.create_lease(), 0)
                pb_re_full = PagedBatchKVCache(p_d, 0, [re_f0, re_f1])
                re0 = PagedWindowKVCache.create(p_re, p_re.create_lease(window_size=8), 0, 8)
                re1 = PagedWindowKVCache.create(p_re, p_re.create_lease(window_size=8), 0, 8)
                k10_re, v10_re = _rand_kv(1, 2, 10, 64, seed=2910)
                k6_re, v6_re = _rand_kv(1, 2, 6, 64, seed=2911)
                re0.update_and_fetch(k10_re, v10_re)
                re1.update_and_fetch(k6_re, v6_re)
                mx.eval(*re0.pool_eval_arrays(), *re1.pool_eval_arrays())
                pb_re = PagedBatchWindowKVCache.merge([re0, re1])
                _row_ends.arm([pb_re_full, pb_re])
                assert pb_re_full._row_ends_armed is True
                assert pb_re._row_ends_armed is False
                assert pb_re.trim_rows([0, 2]) == [0, 2]
                assert pb_re._row_ends is None
                k2_re, v2_re = _rand_kv(2, 2, 2, 64, seed=2912)
                kre_o, vre_o = pb_re.update_and_fetch(k2_re, v2_re)
                assert isinstance(kre_o, mx.array) and kre_o.shape == (2, 2, 9, 64)
                # Row 1 (4 kept + 2 new = 6 tokens) sits right-aligned at [3..9).
                assert mx.allclose(kre_o[1:2, :, 3:7, :], k6_re[:, :, :4, :])
                assert mx.allclose(kre_o[1:2, :, 7:9, :], k2_re[1:2])
                # Even if _row_ends is stamped manually, row_ends_attention
                # refuses dense windowed tensors.
                pb_re._set_row_ends([12, 8])
                q_re = mx.zeros((2, 2, 2, 64), dtype=kre_o.dtype)
                assert _row_ends.row_ends_attention(q_re, kre_o, vre_o, pb_re, 1.0) is None
                release_prompt_cache([pb_re_full, pb_re])
            finally:
                p_re.close()

            # 11) Block-release handoff gaps: APCCoordinator.commit list() error,
            # PromptProcessingBatch.generate KeyError, _release_apc_meta_blocks tuple.
            mgr_h = GmlxAPCManager(num_blocks=4, block_size=16)
            bh0 = mgr_h._acquire_existing(mgr_h._free_head)
            coord_h = APCCoordinator.__new__(APCCoordinator)
            coord_h.manager = mgr_h
            coord_h.plan = types.SimpleNamespace(
                restorable=True, strategy="block", legacy_mode="block"
            )
            with pytest.raises(TypeError):
                coord_h.commit(12345, list(range(1, 33)), blocks_in_use=[bh0])  # type: ignore[arg-type]
            assert bh0.ref_cnt == 0

            bh1 = mgr_h._acquire_existing(mgr_h._free_head)
            ppb_h = PromptProcessingBatch.__new__(PromptProcessingBatch)
            ppb_h._apc_manager = mgr_h
            ppb_h._apc_meta = [{"apc_blocks": (bh1,)}]
            ppb_h._release_apc_meta_blocks()
            assert bh1.ref_cnt == 0 and ppb_h._apc_meta[0]["apc_blocks"] == []
            # Repeated call must be a no-op (no double-release).
            ppb_h._release_apc_meta_blocks()
            assert bh1.ref_cnt == 0

            # Direct APCManager.release double-release guard is idempotent with
            # zero free-list cycle.
            bh_dup = mgr_h._acquire_existing(mgr_h._free_head)
            mgr_h.release([bh_dup])
            mgr_h.release([bh_dup])
            assert bh_dup.ref_cnt == 0
            seen_dup = []
            cur_dup = mgr_h._free_head
            while cur_dup is not None:
                assert cur_dup not in seen_dup
                seen_dup.append(cur_dup)
                cur_dup = cur_dup.next
            assert len(seen_dup) == 4

            # PromptProcessingBatch.generate() KeyError on missing full_input_ids
            # leaves apc_blocks attached for _release_apc_meta_blocks() to release once.
            bh2 = mgr_h._acquire_existing(mgr_h._free_head)
            pb_ke = object.__new__(PromptProcessingBatch)
            pb_ke.uids = [1]
            pb_ke.prompt_cache = [KVCache()]
            pb_ke._token_context = [[1]]
            pb_ke.logits_processors = [None]
            pb_ke.thinking_budget_criteria = [None]
            pb_ke._inputs_embeds = mx.zeros((1, 1, 4), dtype=mx.float16)
            pb_ke._prompt_kwargs = {}
            pb_ke._input_ids = mx.array([[1]], dtype=mx.int32)
            pb_ke._finished_prompt_logits = {}
            pb_ke._speculative_prefill = types.SimpleNamespace(finish=lambda o: o)
            pb_ke.max_tokens = [4]
            pb_ke._total_prompt_tokens = 1
            pb_ke._right_pad_per_row = None
            pb_ke._suffix_lens = None
            pb_ke.draft_model = None
            pb_ke.draft_kind = None
            pb_ke.draft_block_size = None
            pb_ke.greedy_sampling = True
            pb_ke.prefill_step_size = 16
            pb_ke._apc_manager = mgr_h
            pb_ke._apc_coordinator = None
            pb_ke._apc_harvest_enabled = True
            pb_ke._apc_mode = "block"
            pb_ke._apc_meta = [{"prefix_len": 0, "apc_blocks": [bh2]}]
            class _FakeModelKe:
                language_model = types.SimpleNamespace()

                def __call__(self, *_a, **_kw):
                    return types.SimpleNamespace(
                        logits=mx.zeros((1, 1, 8), dtype=mx.float32)
                    )

            pb_ke.model = _FakeModelKe()
            pb_ke.generate(lambda lp: mx.argmax(lp, axis=-1), lambda _t: False)
            assert bh2.ref_cnt == 0

            # 12) BatchRotatingKVCache._can_trim vs trim for 3-tuple _mtp_undo
            # when _offset < max_size, plus Gemma 4 ragged-accept pre-check
            # raising before mutating layer 0.
            br_u = BatchRotatingKVCache(max_size=16, left_padding=[0, 0])
            k2_u, v2_u = _rand_kv(2, 2, 2, 64, seed=2913)
            k4_u, v4_u = _rand_kv(2, 2, 4, 64, seed=2914)
            br_u.update_and_fetch(k2_u, v2_u)
            br_u._mtp_undo = ({}, k4_u, v4_u)
            assert br_u._offset == 2 and br_u._can_trim(3) is False
            br_u2 = BatchRotatingKVCache(max_size=16, left_padding=[0, 0])
            k5_u, v5_u = _rand_kv(2, 2, 5, 64, seed=2915)
            k1_u, v1_u = _rand_kv(2, 2, 1, 64, seed=2916)
            br_u2.update_and_fetch(k5_u, v5_u)
            br_u2._mtp_undo = ({}, k1_u, v1_u)
            assert br_u2._offset == 5 and br_u2._can_trim(3) is True
            assert br_u2.trim(3) == 3

            g4_lm_r = Gemma4LM.__new__(Gemma4LM)
            bc_rag = BatchKVCache([0, 0])
            bc_rag.update_and_fetch(k5_u, v5_u)
            assert bc_rag._idx == 5
            with pytest.raises(RuntimeError, match="uniform"):
                g4_lm_r.rollback_speculative_cache(
                    [bc_rag], None, mx.array([2, 0], dtype=mx.int32), block_size=4
                )
            # Layer 0 must be completely untouched when ragged check raises.
            assert bc_rag._idx == 5

            # 13) MSAKVCache.state slicing after prefix_cache_reserve, paged
            # exact-tier LCP retirement for [PagedKVCache, MSAKVCache] at plen=256,
            # and _store_exact_paged stats.record_reject on remote_unavailable / unclonable.
            msa_r = MSAKVCache()
            k256, v256 = _rand_kv(1, 2, 256, 64, seed=2917)
            ik256 = mx.random.normal((1, 1, 256, 16)).astype(mx.float16)
            msa_r.update_and_fetch_msa(k256, v256, ik256)
            msa_r.prefix_cache_reserve(512)
            assert int(msa_r.keys.shape[2]) == 512 and int(msa_r.ik.shape[2]) == 256
            msa_r.offset = 200
            sk_m, sv_m, sik_m = msa_r.state
            assert int(sk_m.shape[2]) == 200 and int(sv_m.shape[2]) == 200 and int(sik_m.shape[2]) == 200
            # Even when keys.shape[2] == offset != ik.shape[2], ik is sliced.
            msa_r.keys = k256[:, :, :200, :]
            msa_r.values = v256[:, :, :200, :]
            assert int(msa_r.state[2].shape[2]) == 200

            mgr_m3p = GmlxAPCManager(num_blocks=8, block_size=16)
            mgr_m3p._exact_cache_max = 4
            k300, v300 = _rand_kv(1, 2, 300, 64, seed=2918)
            ik300 = mx.random.normal((1, 1, 300, 16)).astype(mx.float16)
            c_m3p = PagedKVCache.create(p_d, p_d.create_lease(), 0)
            c_m3p.update_and_fetch(k300, v300)
            msa_p = MSAKVCache()
            msa_p.update_and_fetch_msa(k300, v300, ik300)
            mx.eval(*c_m3p.pool_eval_arrays(), msa_p.keys, msa_p.values, msa_p.ik)
            ret_n = _exact_retirement(
                mgr_m3p,
                list(range(1, 301)),
                [c_m3p, msa_p],
                row=0,
                extra_hash=0,
                max_len=256,
            )
            assert ret_n == 256
            hit_m3p, hlen_m3p = mgr_m3p.lookup_exact_cache(list(range(1, 260)))
            assert hit_m3p is not None and hlen_m3p == 256
            assert isinstance(hit_m3p[1], MSAKVCache) and hit_m3p[1].offset == 256
            assert int(hit_m3p[1].ik.shape[2]) == 256
            assert mx.allclose(hit_m3p[1].state[2], ik300[:, :, :256, :])
            release_prompt_cache(hit_m3p)
            release_prompt_cache([c_m3p])
            mgr_m3p.clear()

            # _store_exact_paged records reject reasons for remote_unavailable / unclonable.
            mgr_rej = GmlxAPCManager(num_blocks=4, block_size=16)
            mgr_rej._exact_cache_max = 4
            c_rej = PagedKVCache.create(p_d, p_d.create_lease(), 0)
            c_rej.update_and_fetch(k32, v32)
            mx.eval(*c_rej.pool_eval_arrays())
            assert not mgr_rej.store_exact_cache(
                list(range(1, 33)), [c_rej, _RemoteStub(True)]
            )
            assert mgr_rej.stats.rejects_by_reason.get("remote_unavailable", 0) >= 1

            class _UnclonableStub:
                pass

            assert not mgr_rej.store_exact_cache(
                list(range(1, 33)), [c_rej, _UnclonableStub()]
            )
            assert mgr_rej.stats.rejects_by_reason.get("unclonable", 0) >= 1
            release_prompt_cache([c_rej])

            # 14) Follow-up edge cases:
            # (a) Wrapped dense-fallback PagedWindowKVCache in
            # _mtp_shared_kv_from_prompt_cache returns temporally ordered KV.
            pw_wrap = PagedWindowKVCache.create(
                p_w, p_w.create_lease(window_size=8), 0, 8
            )
            k14_w, v14_w = _rand_kv(1, 2, 14, 64, seed=2919)
            pw_wrap.update_and_fetch(k14_w[:, :, :6, :], v14_w[:, :, :6, :])
            mx.eval(*pw_wrap.pool_eval_arrays())
            pw_wrap._switch_lease_to_dense()
            for t_w in range(6, 14):
                pw_wrap.update_and_fetch(
                    k14_w[:, :, t_w : t_w + 1, :], v14_w[:, :, t_w : t_w + 1, :]
                )
            assert pw_wrap._dense_fallback is True
            assert pw_wrap._dense is not None and pw_wrap._dense._idx != pw_wrap.max_size
            lm_wrap = types.SimpleNamespace(
                model=types.SimpleNamespace(
                    first_kv_shared_layer_idx=1,
                    layers=[types.SimpleNamespace(layer_type="sliding_attention")],
                )
            )
            skv_wrap = _spec._mtp_shared_kv_from_prompt_cache(lm_wrap, [pw_wrap])
            assert "sliding_attention" in skv_wrap
            assert mx.allclose(skv_wrap["sliding_attention"][0], k14_w[:, :, 6:14, :])
            assert mx.allclose(skv_wrap["sliding_attention"][1], v14_w[:, :, 6:14, :])
            release_prompt_cache([pw_wrap])

            # (b) BatchRotatingKVCache._can_trim_rows / trim_rows with left-padded
            # uniform ns exceeding a row's offset and pre-wrap 3-tuple _mtp_undo.
            br_lp = BatchRotatingKVCache(max_size=16, left_padding=[0, 4])
            k5_lp, v5_lp = _rand_kv(2, 2, 5, 64, seed=2920)
            br_lp.update_and_fetch(k5_lp, v5_lp)
            assert list(br_lp.offset.tolist()) == [5, 1]
            assert br_lp._can_trim_rows([3, 3]) is False
            assert br_lp.trim_rows([3, 3]) == [0, 0]
            assert list(br_lp.offset.tolist()) == [5, 1]
            br_pre = BatchRotatingKVCache(max_size=16, left_padding=[0, 0])
            br_pre.update_and_fetch(k5_lp, v5_lp)
            br_pre._mtp_undo = ({}, k5_lp[:, :, :1, :], v5_lp[:, :, :1, :])
            assert br_pre._can_trim_rows([2, 1]) is True
            assert br_pre.trim_rows([2, 1]) == [2, 1]
            assert list(br_pre.offset.tolist()) == [3, 4]
            assert br_pre._mtp_undo is None

            # (c) flush_pending_evict preserves _pending_evict_flush under
            # residual quarantine and clears it on clean drain.
            p_pf = _make_dense_pool(num_layers=1, page_size=128, context_length=2048)
            try:
                l_pf = p_pf.create_lease()
                c_pf = PagedKVCache.create(p_pf, l_pf, 0)
                c_pf.update_and_fetch(k32, v32)
                mx.eval(*c_pf.pool_eval_arrays())
                sp_pf = p_pf.capture_span(l_pf, 32, retire=True)
                release_prompt_cache([c_pf])
                p_pf.drain()
                assert sp_pf is not None
                sp_pf.release()
                with p_pf._lock:
                    p_pf._pending_evict_flush = True
                orig_drain_locked = p_pf._drain_locked
                p_pf._drain_locked = lambda: 0  # type: ignore[method-assign]
                try:
                    p_pf.flush_pending_evict()
                    assert p_pf.has_pending_evict() is True
                    assert len(p_pf._quarantine_pages) > 0
                finally:
                    p_pf._drain_locked = orig_drain_locked  # type: ignore[method-assign]
                p_pf.flush_pending_evict()
                assert p_pf.has_pending_evict() is False
                assert p_pf.slab_bytes() == 0
            finally:
                p_pf.close()

            # (d) _align_shared_kv_states respects explicit left_padding=[0, 0]
            # and mixed left+right padding. _slice_shared_kv_batch skips slicing
            # on ragged live PagedKVView when already_rolled_back=False and
            # rejected_global=0.
            k12_al, v12_al = _rand_kv(1, 2, 12, 64, seed=2921)
            k6_al, v6_al = _rand_kv(1, 2, 6, 64, seed=2922)
            right_k = mx.zeros((2, 2, 12, 64), dtype=mx.float16)
            right_v = mx.zeros((2, 2, 12, 64), dtype=mx.float16)
            right_k[0:1] = k12_al
            right_v[0:1] = v12_al
            right_k[1:2, :, :6, :] = k6_al
            right_v[1:2, :, :6, :] = v6_al
            al_zero = _spec._materialize_shared_kv(
                {"full": (right_k, right_v)},
                left_align=True,
                left_padding=mx.array([0, 0], dtype=mx.int32),
                kv_valid_len=mx.array([12, 6], dtype=mx.int32),
            )
            assert mx.allclose(al_zero["full"][0][1:2, :, :6, :], k6_al)
            mix_k = mx.zeros((2, 2, 12, 64), dtype=mx.float16)
            mix_v = mx.zeros((2, 2, 12, 64), dtype=mx.float16)
            mix_k[0:1] = k12_al
            mix_v[0:1] = v12_al
            mix_k[1:2, :, 2:8, :] = k6_al
            mix_v[1:2, :, 2:8, :] = v6_al
            al_mix = _spec._materialize_shared_kv(
                {"full": (mix_k, mix_v)},
                left_align=True,
                left_padding=mx.array([0, 2], dtype=mx.int32),
                kv_valid_len=mx.array([12, 6], dtype=mx.int32),
            )
            assert mx.allclose(al_mix["full"][0][1:2, :, :6, :], k6_al)

            r_lv0 = PagedKVCache.create(p_d, p_d.create_lease(), 0)
            r_lv1 = PagedKVCache.create(p_d, p_d.create_lease(), 0)
            r_lv0.update_and_fetch(k12_al, v12_al)
            r_lv1.update_and_fetch(k6_al, v6_al)
            mx.eval(*r_lv0.pool_eval_arrays(), *r_lv1.pool_eval_arrays())
            pb_lv = PagedBatchKVCache.merge([r_lv0, r_lv1])
            k1_lv, v1_lv = _rand_kv(2, 2, 1, 64, seed=2924)
            lv_k, lv_v = pb_lv.update_and_fetch(k1_lv, v1_lv)
            mx.eval(*pb_lv.pool_eval_arrays())
            assert isinstance(lv_k, PagedKVView)
            sl_lv = _spec._slice_shared_kv_batch(
                {"full": (lv_k, lv_v)},
                rejected_global=0,
                accepted_list=[2, 2],
                max_a=2,
                already_rolled_back=False,
                prefix_align=True,
            )
            assert isinstance(sl_lv["full"][0], mx.array)
            # Row 1 must be front-aligned at [0..7) rather than right-aligned.
            assert mx.allclose(sl_lv["full"][0][1:2, :, :6, :], k6_al)
            assert mx.allclose(sl_lv["full"][0][1:2, :, 6:7, :], k1_lv[1:2])
            release_prompt_cache([pb_lv])

            # (e) _lookup_exact_paged pops a dead unpinnable span entry and
            # returns the next-longest healthy paged entry.
            mgr_pin = GmlxAPCManager(num_blocks=8, block_size=16)
            mgr_pin._exact_cache_max = 4
            c_ps = PagedKVCache.create(p_d, p_d.create_lease(), 0)
            c_ps.update_and_fetch(k32, v32)
            c_pl = PagedKVCache.create(p_d, p_d.create_lease(), 0)
            c_pl.update_and_fetch(k64, v64)
            mx.eval(*c_ps.pool_eval_arrays(), *c_pl.pool_eval_arrays())
            assert mgr_pin.store_exact_cache(list(range(1, 33)), [c_ps], retire=True)
            assert mgr_pin.store_exact_cache(list(range(1, 65)), [c_pl], retire=True)
            release_prompt_cache([c_ps, c_pl])
            # Mark the longer entry's span released so pin() fails.
            long_key = next(
                k for k, e in mgr_pin._exact_cache.items() if len(e.token_ids) == 64
            )
            mgr_pin._exact_cache[long_key].prompt_cache[0].span.release()
            hit_pin, len_pin = mgr_pin.lookup_exact_cache(list(range(1, 80)))
            assert hit_pin is not None and len_pin == 32
            assert long_key not in mgr_pin._exact_cache
            release_prompt_cache(hit_pin)
            mgr_pin.clear()

            # (f) Gemma4TextModel.__call__ with explicit_commit=False clamps
            # step_n > 1 windowed PagedKVView to W (no extra_tail).
            p_g4c = _make_win_pool(num_layers=1, page_size=128, context_length=512)
            try:
                gc0 = PagedWindowKVCache.create(p_g4c, p_g4c.create_lease(window_size=8), 0, 8)
                gc1 = PagedWindowKVCache.create(p_g4c, p_g4c.create_lease(window_size=8), 0, 8)
                gc0.update_and_fetch(k12_al, v12_al)
                gc1.update_and_fetch(k6_al, v6_al)
                mx.eval(*gc0.pool_eval_arrays(), *gc1.pool_eval_arrays())
                pb_g4c = PagedBatchWindowKVCache.merge([gc0, gc1])
                k_step4, v_step4 = _rand_kv(2, 2, 4, 64, seed=2923)
                pvc_k, pvc_v = pb_g4c.update_and_fetch(k_step4, v_step4)
                assert isinstance(pvc_k, PagedKVView)

                class _FakeG4LayerC:
                    layer_type = "sliding_attention"

                    def __call__(self, h, m, c, **_kw):
                        return h, (pvc_k, pvc_v), 0

                g4_tmc = Gemma4TextModel.__new__(Gemma4TextModel)
                g4_tmc.layers = [_FakeG4LayerC()]
                g4_tmc.previous_kvs = [0]
                g4_tmc.first_kv_shared_layer_idx = 1
                g4_tmc.hidden_size_per_layer_input = 0
                g4_tmc.window_size = 8
                g4_tmc.embed_scale = 1.0
                g4_tmc.embed_tokens = lambda x: mx.zeros((x.shape[0], x.shape[1], 16), dtype=mx.float16)
                g4_tmc.norm = lambda x: x
                g4_tmc._dflash_capture = None
                g4_tmc._make_masks = lambda *_a, **_kw: [None]
                g4_tmc._kept_from = lambda *_a, **_kw: None
                skv_sink_c: dict = {}
                g4_tmc(
                    mx.zeros((2, 4), dtype=mx.int32),
                    cache=[pb_g4c],
                    shared_kv_sink=skv_sink_c,
                )
                assert int(skv_sink_c["sliding_attention"][0].shape[2]) == 8
                release_prompt_cache([pb_g4c])
                p_g4c.drain()
            finally:
                p_g4c.close()

            # 15) Flushable empty-extent detection, non-windowed left-padding
            # selection, all-finished empty shared_kv width, compacted
            # BufferedRotatingKVCache merge guard, dense-fallback Gemma 4
            # ec_armed, PagedKVCache.prefix_cache_reserve, and ckpt unwind.
            # (a) has_flushable_work detects droppable empty extents after drain.
            p_fw = _make_dense_pool(num_layers=1, page_size=128, context_length=2048)
            try:
                c_fw = PagedKVCache.create(p_fw, p_fw.create_lease(), 0)
                c_fw.update_and_fetch(k32, v32)
                mx.eval(*c_fw.pool_eval_arrays())
                release_prompt_cache([c_fw])
                p_fw.drain()
                assert not p_fw._quarantine_pages and not p_fw._release_deque
                assert p_fw._pending_evict_flush is False
                assert p_fw.has_flushable_work() is True
                freed_fw, _ = p_fw.flush_reclaimed_extents_result()
                assert freed_fw > 0 and p_fw.has_flushable_work() is False
            finally:
                p_fw.close()

            # (b) _batch_left_padding and _batch_cache_left_padding prefer
            # full-attention caches over wrapped BatchRotatingKVCache.
            from gmlx._vendor.mlx_vlm.speculative.common import (
                _batch_cache_left_padding,
            )

            br_sh = BatchRotatingKVCache(max_size=12, left_padding=[0, 14])
            br_sh.update_and_fetch(
                mx.zeros((2, 2, 10, 64), dtype=mx.float16),
                mx.zeros((2, 2, 10, 64), dtype=mx.float16),
            )
            br_sh.update_and_fetch(
                mx.zeros((2, 2, 10, 64), dtype=mx.float16),
                mx.zeros((2, 2, 10, 64), dtype=mx.float16),
            )
            br_sh.update_and_fetch(
                mx.zeros((2, 2, 2, 64), dtype=mx.float16),
                mx.zeros((2, 2, 2, 64), dtype=mx.float16),
            )
            bc_full = BatchKVCache([0, 14])
            assert [int(x) for x in br_sh.left_padding.tolist()][1] < 14
            lp_spec = _spec._batch_left_padding([br_sh, bc_full])
            lp_vend = _batch_cache_left_padding([br_sh, bc_full])
            assert lp_spec is not None and [int(x) for x in lp_spec.tolist()] == [0, 14]
            assert lp_vend is not None and [int(x) for x in lp_vend.tolist()] == [0, 14]
            al_hyb = _spec._materialize_shared_kv(
                {"full": (full_k, full_v)},
                left_align=True,
                left_padding=lp_spec,
                kv_valid_len=mx.array([20, 6], dtype=mx.int32),
            )
            assert mx.allclose(al_hyb["full"][0][1:2, :, :6, :], k6)

            # (c) All-finished adoption produces fresh (0, H, 0, D) shared_kv
            # without retaining the finished row's seq width.
            merged_widths: list[int] = []

            class _DrafterEmpty:
                uses_shared_kv = True
                prefer_requested_block_size = True
                accept_lens: list[int] = []
                config = types.SimpleNamespace(block_size=2)
                _shared_kv = None

                def reset(self, *_a, **_kw):
                    pass

                def release_shared_kv(self):
                    self._shared_kv = None

                def set_shared_kv(self, skv, **_kw):
                    if isinstance(skv, dict) and "full" in skv:
                        merged_widths.append(int(skv["full"][0].shape[2]))

                def draft_block(self, *_a, **_kw):
                    return mx.array([[5]], dtype=mx.int32)

                def accept_tokens(self, *_a, **_kw):
                    pass

                def filter_batch(self, *_a, **_kw):
                    pass

            c_em = BatchKVCache([0])
            c_em.update_and_fetch(k32[:, :, :10, :], v32[:, :, :10, :])
            c_inj = BatchKVCache([0])
            c_inj.update_and_fetch(k6[:, :, :3, :], v6[:, :, :3, :])
            inj_entry = {
                "uids": [99],
                "prompt_cache": [c_inj],
                "hidden": mx.zeros((1, 1, 16), dtype=mx.float16),
                "first_tokens_list": [2],
                "offset": 3,
                "shared_kv_states": {"full": (k6[:, :, :3, :], v6[:, :, :3, :])},
                "max_tokens": [1],
            }
            model_em = types.SimpleNamespace(_generator_injections=[])
            lm_em = types.SimpleNamespace(
                __call__=lambda *_a, **_kw: mx.zeros((1, 2, 16), dtype=mx.float32),
            )
            calls_em = [0]

            def _fake_verify_em(*_a, **_kw):
                calls_em[0] += 1
                if calls_em[0] == 1:
                    model_em._generator_injections.append(inj_entry)
                return _spec._MTPVerifyResult(
                    hidden=mx.zeros((1, 2, 16), dtype=mx.float16),
                    shared_kv_states={"full": (k32[:, :, :11, :], v32[:, :, :11, :])},
                    logits=mx.zeros((1, 2, 16), dtype=mx.float32),
                )

            with monkeypatch.context() as mp_em:
                mp_em.setattr(_spec, "_mtp_verify_target", _fake_verify_em)
                mp_em.setattr(
                    _spec,
                    "_mtp_shared_kv_from_prompt_cache",
                    lambda *_a, **_kw: (
                        {"full": (k32[:, :, :11, :], v32[:, :, :11, :])}
                        if calls_em[0] == 1
                        else {"full": (k6[:, :, :3, :], v6[:, :, :3, :])}
                    ),
                )
                list(
                    _spec._owned_decode_rounds_batch(
                        model_em,
                        _DrafterEmpty(),
                        lm_em,
                        [c_em],
                        hidden=mx.zeros((1, 1, 16), dtype=mx.float16),
                        b=[1],
                        shared_kv={"full": (k32[:, :, :10, :], v32[:, :, :10, :])},
                        seed_tokens=None,
                        emitted=[1],
                        max_tokens=2,
                        sampler=None,
                        draft_block_size=2,
                        stop_check=lambda _i, _t: True,
                    )
                )
            # Initial set_shared_kv sees width 10, while the adopted row sees
            # its own width 3 instead of the finished row's stale width 11.
            assert merged_widths and merged_widths[-1] == 3

            # (d) PagedWindowKVCache.prefix_cache_merge rejects compacted
            # BufferedRotatingKVCache trim below start_position + max_size.
            from gmlx.cache.kv_cache import BufferedRotatingKVCache

            br_comp = BufferedRotatingKVCache(max_size=8, keep=0, buffer_size=4)
            k14_c, v14_c = _rand_kv(1, 2, 14, 64, seed=2925)
            for t_c in range(14):
                br_comp.update_and_fetch(
                    k14_c[:, :, t_c : t_c + 1, :], v14_c[:, :, t_c : t_c + 1, :]
                )
            assert br_comp.start_position > 0 and br_comp.offset == 14
            pw_c = PagedWindowKVCache.create(p_w, p_w.create_lease(window_size=8), 0, 8)
            pw_c.update_and_fetch(k12_al, v12_al)
            mx.eval(*pw_c.pool_eval_arrays())
            assert merge_cache_entries([pw_c, br_comp], [8, br_comp.start_position + 4]) is None
            release_prompt_cache([pw_c])

            # (e) Gemma4TextModel.__call__ treats all-dense-fallback rows
            # upgraded to BufferedRotatingKVCache as ec_armed=True.
            p_g4b = _make_win_pool(num_layers=1, page_size=128, context_length=512)
            try:
                gb0 = PagedWindowKVCache.create(p_g4b, p_g4b.create_lease(window_size=8), 0, 8)
                gb1 = PagedWindowKVCache.create(p_g4b, p_g4b.create_lease(window_size=8), 0, 8)
                gb0.update_and_fetch(k12_al, v12_al)
                gb1.update_and_fetch(k6_al, v6_al)
                mx.eval(*gb0.pool_eval_arrays(), *gb1.pool_eval_arrays())
                gb0._switch_lease_to_dense()
                gb1._switch_lease_to_dense()
                pb_g4b = PagedBatchWindowKVCache.merge([gb0, gb1])
                _spec._buffer_mtp_target_cache(
                    [pb_g4b], types.SimpleNamespace(config=types.SimpleNamespace(block_size=4)), 4
                )
                assert isinstance(pb_g4b.rows[0]._dense, BufferedRotatingKVCache)
                k_vb, v_vb = _rand_kv(2, 2, 4, 64, seed=2926)
                pvb_k, pvb_v = pb_g4b.update_and_fetch(k_vb, v_vb)
                assert isinstance(pvb_k, PagedKVView)

                class _FakeG4LayerB:
                    layer_type = "sliding_attention"

                    def __call__(self, h, m, c, **_kw):
                        return h, (pvb_k, pvb_v), 0

                g4_tmb = Gemma4TextModel.__new__(Gemma4TextModel)
                g4_tmb.layers = [_FakeG4LayerB()]
                g4_tmb.previous_kvs = [0]
                g4_tmb.first_kv_shared_layer_idx = 1
                g4_tmb.hidden_size_per_layer_input = 0
                g4_tmb.window_size = 8
                g4_tmb.embed_scale = 1.0
                g4_tmb.embed_tokens = lambda x: mx.zeros((x.shape[0], x.shape[1], 16), dtype=mx.float16)
                g4_tmb.norm = lambda x: x
                g4_tmb._dflash_capture = None
                g4_tmb._make_masks = lambda *_a, **_kw: [None]
                g4_tmb._kept_from = lambda *_a, **_kw: None
                skv_sink_b: dict = {}
                g4_tmb(
                    mx.zeros((2, 4), dtype=mx.int32),
                    cache=[pb_g4b],
                    shared_kv_sink=skv_sink_b,
                )
                assert int(skv_sink_b["sliding_attention"][0].shape[2]) == 11
                release_prompt_cache([pb_g4b])
                p_g4b.drain()
            finally:
                p_g4b.close()

            # (f) PagedKVCache.prefix_cache_reserve returns () on active paged
            # and forwards to _dense on fallback.
            c_res = PagedKVCache.create(p_d, p_d.create_lease(), 0)
            c_res.update_and_fetch(k32, v32)
            mx.eval(*c_res.pool_eval_arrays())
            assert c_res.prefix_cache_reserve(512) == ()
            c_res._switch_lease_to_dense()
            res_fb = c_res.prefix_cache_reserve(512)
            assert len(res_fb) == 2 and int(res_fb[0].shape[2]) >= 512
            release_prompt_cache([c_res])

            # (g) _l1_lookup_and_arm_store and _pick_with_anchor unwind
            # acquired warm leases and blocks on downstream exception.
            from gmlx.spec import ckpt as _ckpt

            mgr_ck = GmlxAPCManager(num_blocks=4, block_size=16)
            mgr_ck._exact_cache_max = 4
            c_ck = PagedKVCache.create(p_d, p_d.create_lease(), 0)
            c_ck.update_and_fetch(k32, v32)
            mx.eval(*c_ck.pool_eval_arrays())
            bh_ck = mgr_ck._acquire_existing(mgr_ck._free_head)
            assert bh_ck.ref_cnt == 1
            cold_c = [KVCache()]
            batch_ck = types.SimpleNamespace(
                model=types.SimpleNamespace(),
                _mtp_full_input_ids=mx.array([list(range(1, 49))], dtype=mx.int32),
                _prompt_kwargs={},
                _apc_meta=[None],
                prompt_cache=cold_c,
                set_prompt_cache=lambda c: setattr(batch_ck, "prompt_cache", c),
            )

            class _L1ViewBoom:
                def __init__(self, *_a, **_kw):
                    pass

                def _apc_extra_hash(self, _kw):
                    return 0

                def _apc_pick_for(self, _seq):
                    return {
                        "warm_cache": [c_ck],
                        "matched_blocks": [bh_ck],
                        "prefix_len": 32,
                        "extra_hash": 0,
                    }

                def _apc_safe_prefix_lookup_min(self, _ids):
                    return 0

                def _apc_suffix_is_text_only(self, _ids, _p):
                    return True

                def _apc_exact_checkpoint_len(self, _ids):
                    raise RuntimeError("guard boom")

            with monkeypatch.context() as mp_ck:
                mp_ck.setattr(_ckpt, "_ckpt_active", lambda *_a, **_kw: False)
                mp_ck.setattr(_ckpt, "_L1View", _L1ViewBoom)
                with pytest.raises(RuntimeError, match="guard boom"):
                    _ckpt._l1_lookup_and_arm_store(batch_ck, mgr_ck, "exact", 0)
            assert batch_ck.prompt_cache is cold_c
            assert bh_ck.ref_cnt == 0
            mgr_ck.clear()
            p_d.drain()
            assert p_d.live_page_count() == 0

            # _pick_with_anchor releases warm lease when _apc_suffix_is_text_only raises.
            c_anc = PagedKVCache.create(p_d, p_d.create_lease(), 0)
            c_anc.update_and_fetch(k32, v32)
            mx.eval(*c_anc.pool_eval_arrays())
            gen_anc = types.SimpleNamespace(
                apc_mode="exact",
                apc_manager=mgr_ck,
                model=types.SimpleNamespace(),
                _apc_extra_hash=lambda _kw: 0,
                _apc_safe_prefix_lookup_min=lambda _ids: 0,
                _apc_suffix_is_text_only=lambda *_a, **_kw: (_ for _ in ()).throw(
                    RuntimeError("suffix boom")
                ),
            )
            from gmlx._vendor.mlx_vlm.generate import ar as _ar
            from gmlx.cache import snapshot as _snap

            with monkeypatch.context() as mp_anc:
                mp_anc.setattr(_ckpt, "_ckpt_active", lambda *_a, **_kw: False)
                mp_anc.setattr(
                    _snap, "anchor_exact_lookup", lambda *_a, **_kw: ([c_anc], 32)
                )

                def _orig_pick(_self, _seq):
                    return None

                mp_anc.setattr(_ar.BatchGenerator, "_apc_pick_for", _orig_pick)
                _ckpt._install_exact_anchor_pick()
                res_anc = _ar.BatchGenerator._apc_pick_for(
                    gen_anc, (1, list(range(1, 49)), 4, {}, None, None)
                )
            assert res_anc is None
            p_d.drain()
            assert p_d.live_page_count() == 0

            # 16) Dense hybrid shared_kv alignment, CacheList/recurrent
            # left-padding filtering, 1-row dense pass-through, and
            # homogeneous PagedWindowKVCache merge decline.
            # (a) _normalize_shared_kv_tensor clamps left_padding to
            # max(seq_len - valid, 0) for wrapped windows and equal offsets.
            from gmlx._vendor.mlx_vlm.speculative.drafters.gemma4_assistant.masks import (
                _normalize_shared_kv_tensor,
            )

            norm_wrap = _normalize_shared_kv_tensor(
                win_k,
                mx.array([20, 6], dtype=mx.int32),
                mx.array([0, 14], dtype=mx.int32),
            )
            assert mx.allclose(norm_wrap[0:1], k20[:, :, -12:, :])
            assert mx.allclose(norm_wrap[1:2, :, :6, :], k6)
            norm_eq = _normalize_shared_kv_tensor(
                mx.concatenate([k20[:, :, -12:, :], k20[:, :, -12:, :]], axis=0),
                mx.array([20, 20], dtype=mx.int32),
                mx.array([4, 4], dtype=mx.int32),
            )
            assert mx.allclose(norm_eq[0:1], k20[:, :, -12:, :])
            assert mx.allclose(norm_eq[1:2], k20[:, :, -12:, :])
            # _align_shared_kv_states with left_padding only (kv_valid_len=None)
            # derives vlen = max(0, T - left_padding) so roll is not clamped away.
            al_lp_only = _spec._materialize_shared_kv(
                {"full": (full_k, full_v)},
                left_align=True,
                left_padding=mx.array([0, 14], dtype=mx.int32),
            )
            assert mx.allclose(al_lp_only["full"][0][1:2, :, :6, :], k6)
            assert mx.allclose(
                al_lp_only["full"][0][1:2, :, 6:, :],
                mx.zeros((1, 2, 14, 64), dtype=mx.float16),
            )

            # (b) Dense Gemma 4 batch (W=64, prompts 40 and 12) draining to the
            # shorter row preserves all real sliding keys for the drafter.
            k40_d, v40_d = _rand_kv(1, 2, 40, 64, seed=2930)
            k12_d, v12_d = _rand_kv(1, 2, 12, 64, seed=2931)
            k5_d, v5_d = _rand_kv(1, 2, 5, 64, seed=2932)
            # Ensure non-zero magnitude so zero padding is distinguishable.
            k12_d = k12_d + mx.array(2.0, dtype=k12_d.dtype)
            k5_d = k5_d + mx.array(2.0, dtype=k5_d.dtype)
            r_sw0 = RotatingKVCache(max_size=64)
            r_sw1 = RotatingKVCache(max_size=64)
            r_sw0.update_and_fetch(k40_d, v40_d)
            r_sw1.update_and_fetch(k12_d, v12_d)
            br_dr = BatchRotatingKVCache.merge([r_sw0, r_sw1])
            f_dr0 = KVCache()
            f_dr1 = KVCache()
            f_dr0.update_and_fetch(k40_d, v40_d)
            f_dr1.update_and_fetch(k12_d, v12_d)
            bc_dr = BatchKVCache.merge([f_dr0, f_dr1])
            seen_dr_swa: list[mx.array] = []
            seen_dr_lp: list = []

            class _DrafterDrain:
                uses_shared_kv = True
                prefer_requested_block_size = True
                accept_lens: list[int] = []
                config = types.SimpleNamespace(block_size=4)
                _shared_kv = None

                def reset(self, *_a, **_kw):
                    pass

                def release_shared_kv(self):
                    self._shared_kv = None

                def set_shared_kv(self, skv, left_padding=None, **_kw):
                    if isinstance(skv, dict) and "sliding_attention" in skv:
                        seen_dr_swa.append(skv["sliding_attention"][0])
                        seen_dr_lp.append(left_padding)

                def draft_block(self, *_a, **_kw):
                    n_b = len(seen_dr_swa[-1]) if seen_dr_swa else 2
                    return mx.full((n_b, 4), 5, dtype=mx.int32)

                def accept_tokens(self, *_a, **_kw):
                    pass

                def accept_verified_tokens_batch(self, *_a, **_kw):
                    pass

                def filter_batch(self, *_a, **_kw):
                    pass

            lm_dr = types.SimpleNamespace(
                model=types.SimpleNamespace(
                    first_kv_shared_layer_idx=2,
                    layers=[
                        types.SimpleNamespace(layer_type="sliding_attention"),
                        types.SimpleNamespace(layer_type="full_attention"),
                    ],
                ),
            )
            dr_step = [0]

            def _fake_verify_dr(_lm, tokens_v, cache_v, *_a, **_kw):
                dr_step[0] += 1
                b_v = int(tokens_v.shape[0])
                t_v = int(tokens_v.shape[1])
                if dr_step[0] == 1:
                    k_add = mx.concatenate([k5_d[:, :, :t_v, :], k5_d[:, :, :t_v, :]], axis=0)
                    v_add = mx.concatenate([v5_d[:, :, :t_v, :], v5_d[:, :, :t_v, :]], axis=0)
                else:
                    k_add = k5_d[:, :, :t_v, :]
                    v_add = v5_d[:, :, :t_v, :]
                sw_k, sw_v = cache_v[0].update_and_fetch(k_add, v_add)
                fl_k, fl_v = cache_v[1].update_and_fetch(k_add, v_add)
                logits_v = mx.full((b_v, t_v, 16), -10.0, dtype=mx.float32)
                logits_v[:, :, 5] = 10.0
                return _spec._MTPVerifyResult(
                    hidden=mx.zeros((b_v, t_v, 16), dtype=mx.float16),
                    shared_kv_states={
                        "sliding_attention": (sw_k, sw_v),
                        "full_attention": (fl_k, fl_v),
                    },
                    logits=logits_v,
                )

            with monkeypatch.context() as mp_dr:
                mp_dr.setattr(_spec, "_mtp_verify_target", _fake_verify_dr)
                list(
                    _spec._owned_decode_rounds_batch(
                        types.SimpleNamespace(_generator_injections=[]),
                        _DrafterDrain(),
                        lm_dr,
                        [br_dr, bc_dr],
                        hidden=mx.zeros((2, 1, 16), dtype=mx.float16),
                        b=[1, 1],
                        shared_kv={
                            "sliding_attention": (br_dr.keys, br_dr.values),
                            "full_attention": (bc_dr.keys, bc_dr.values),
                        },
                        seed_tokens=None,
                        emitted=[1, 1],
                        max_tokens=11,
                        sampler=None,
                        draft_block_size=4,
                        stop_check=lambda idx, _t: idx == 0,
                    )
                )
            # Round 1 drains row 0 (5 tokens verified on row 1 -> 17 valid).
            # After drain, surviving row 1 must have all 17 real keys front-aligned.
            assert len(seen_dr_swa) >= 2
            drained_swa = seen_dr_swa[1]
            assert int(drained_swa.shape[0]) == 1 and seen_dr_lp[1] is None
            expected_17 = mx.concatenate([k12_d, k5_d], axis=2)
            assert mx.allclose(drained_swa[:, :, :17, :], expected_17)

            # (c) Vendored _mtp_rounds_batch aligns wrapped dense hybrid batches
            # per layer on init and post-verify.
            from gmlx._vendor.mlx_vlm.speculative import mtp as _vm_mtp

            br_vm = BatchRotatingKVCache(max_size=12, left_padding=[0, 14])
            br_vm.update_and_fetch(full_k[:, :, :10, :], full_v[:, :, :10, :])
            br_vm.update_and_fetch(full_k[:, :, 10:20, :], full_v[:, :, 10:20, :])
            bc_vm = BatchKVCache([0, 14])
            bc_vm.update_and_fetch(full_k, full_v)
            seen_vm_swa: list[mx.array] = []
            seen_vm_lp: list = []

            class _DrafterVm:
                uses_shared_kv = True
                prefer_requested_block_size = True
                accept_lens: list[int] = []
                config = types.SimpleNamespace(block_size=2)
                _shared_kv = None

                def reset(self, *_a, **_kw):
                    pass

                def release_shared_kv(self):
                    self._shared_kv = None

                def set_shared_kv(self, skv, left_padding=None, **_kw):
                    if isinstance(skv, dict) and "sliding_attention" in skv:
                        seen_vm_swa.append(skv["sliding_attention"][0])
                        seen_vm_lp.append(left_padding)

                def draft_block(self, *_a, **_kw):
                    return mx.full((2, 2), 5, dtype=mx.int32)

                def accept_verified_tokens_batch(self, *_a, **_kw):
                    pass

                def filter_batch(self, *_a, **_kw):
                    pass

            lm_vm = types.SimpleNamespace(
                model=types.SimpleNamespace(
                    first_kv_shared_layer_idx=2,
                    layers=[
                        types.SimpleNamespace(layer_type="sliding_attention"),
                        types.SimpleNamespace(layer_type="full_attention"),
                    ],
                ),
            )
            model_vm = types.SimpleNamespace(language_model=lm_vm)
            k3_vm, v3_vm = _rand_kv(2, 2, 3, 64, seed=2933)

            def _fake_verify_vm(_lm, tokens_v, cache_v, *_a, **_kw):
                sw_k, sw_v = cache_v[0].update_and_fetch(k3_vm, v3_vm)
                fl_k, fl_v = cache_v[1].update_and_fetch(k3_vm, v3_vm)
                return _vm_mtp._MTPVerifyResult(
                    hidden=mx.zeros((2, 3, 16), dtype=mx.float16),
                    shared_kv_states={
                        "sliding_attention": (sw_k, sw_v),
                        "full_attention": (fl_k, fl_v),
                    },
                    target_tokens=mx.full((2, 3), 5, dtype=mx.int32),
                )

            with monkeypatch.context() as mp_vm:
                mp_vm.setattr(_vm_mtp, "_mtp_verify_target", _fake_verify_vm)
                list(
                    _vm_mtp._mtp_rounds_batch(
                        model_vm,
                        _DrafterVm(),
                        [br_vm, bc_vm],
                        mx.zeros((2, 1, 16), dtype=mx.float16),
                        {"sliding_attention": (win_k, win_v), "full_attention": (full_k, full_v)},
                        prompt_tokens=None,
                        first_bonus=mx.array([1, 1], dtype=mx.int32),
                        max_tokens=8,
                        sampler=None,
                        draft_block_size=2,
                        greedy_sampling=True,
                        stop_check=lambda _i, _t: len(seen_vm_swa) >= 2,
                    )
                )
            assert len(seen_vm_swa) >= 2 and seen_vm_lp[0] is None and seen_vm_lp[1] is None
            assert mx.allclose(seen_vm_swa[0][1:2, :, :6, :], k6)
            assert mx.allclose(
                seen_vm_swa[1][1:2, :, :9, :],
                mx.concatenate([k6, k3_vm[1:2]], axis=2),
            )

            # (d) _batch_left_padding and _batch_cache_left_padding ignore
            # recurrent ArraysCache and list-typed BatchPoolingCache, and
            # recurse into CacheList.
            from gmlx.cache.kv_cache import ArraysCache, BatchPoolingCache, CacheList

            arr_neg = ArraysCache(size=2)
            arr_neg.left_padding = mx.array([-20, -6], dtype=mx.int32)
            pool_list = BatchPoolingCache(4, [0, 4])
            cl_wrap = CacheList(br_sh, bc_full)
            lp_hyb1 = _spec._batch_left_padding([arr_neg, pool_list, cl_wrap])
            lp_hyb2 = _batch_cache_left_padding([arr_neg, pool_list, cl_wrap])
            assert lp_hyb1 is not None and [int(x) for x in lp_hyb1.tolist()] == [0, 14]
            assert lp_hyb2 is not None and [int(x) for x in lp_hyb2.tolist()] == [0, 14]
            assert _spec._batch_left_padding([arr_neg, pool_list]) is None
            assert _batch_cache_left_padding([arr_neg, pool_list]) is None

            # (e) make_warm_batch_kv_cache_multi skips owned_copy on a 1-row
            # dense block hit while keeping owned_copy for active paged warm hits.
            mgr_1r = GmlxAPCManager(num_blocks=4, block_size=16)
            blks_1r = mgr_1r.store_kv_blocks(list(range(1, 33)), [k32], [v32])
            from gmlx.cache import page_pool as _pp

            owned_calls = [0]
            orig_owned = _pp.owned_copy

            def _track_owned(arr):
                owned_calls[0] += 1
                return orig_owned(arr)

            with monkeypatch.context() as mp_1r:
                mp_1r.setattr(_pp, "owned_copy", _track_owned)
                wb_dense, mp_len = _apc.make_warm_batch_kv_cache_multi(
                    [{"matched_blocks": blks_1r, "prefix_len": 32}],
                    num_layers=1,
                )
                assert mp_len == 32 and owned_calls[0] == 0
                assert mx.allclose(wb_dense[0].keys, k32)
                c_p1 = PagedKVCache.create(p_d, p_d.create_lease(), 0)
                c_p1.update_and_fetch(k32, v32)
                mx.eval(*c_p1.pool_eval_arrays())
                wb_paged, mp_len2 = _apc.make_warm_batch_kv_cache_multi(
                    [{"warm_cache": [c_p1], "prefix_len": 32}],
                    num_layers=1,
                )
                assert mp_len2 == 32 and owned_calls[0] == 2
                release_prompt_cache([c_p1])
                p_d.drain()
                assert mx.allclose(wb_paged[0].keys, k32)
            mgr_1r.release(blks_1r)
            mgr_1r.clear()

            # (f) Homogeneous PagedWindowKVCache declining prefix_cache_merge
            # returns None cleanly from merge_cache_entries (no TypeError),
            # while MSAKVCache still dispatches MSAKVCache.merge.
            pw_h0 = PagedWindowKVCache.create(p_w, p_w.create_lease(window_size=8), 0, 8)
            pw_h1 = PagedWindowKVCache.create(p_w, p_w.create_lease(window_size=8), 0, 8)
            pw_h0.update_and_fetch(k12_al, v12_al)
            pw_h1.update_and_fetch(k12_al, v12_al)
            mx.eval(*pw_h0.pool_eval_arrays(), *pw_h1.pool_eval_arrays())
            pw_h0._switch_lease_to_dense()
            pw_h1._switch_lease_to_dense()
            # Wrapped dense-fallback PagedWindowKVCache declines trim below offset -> None.
            assert merge_cache_entries([pw_h0, pw_h1], [6, 6]) is None
            assert PagedWindowKVCache.merge([pw_h0, pw_h1], [6, 6]) is None
            release_prompt_cache([pw_h0, pw_h1])
            msa_m0 = MSAKVCache()
            msa_m1 = MSAKVCache()
            ik32 = mx.random.normal((1, 1, 32, 16)).astype(mx.float16)
            msa_m0.update_and_fetch_msa(k32, v32, ik32)
            msa_m1.update_and_fetch_msa(k32, v32, ik32)
            msa_calls = [0]
            orig_msa_merge = MSAKVCache.merge

            def _spy_msa_merge(caches, prefix_lens=None):
                msa_calls[0] += 1
                return orig_msa_merge(caches, prefix_lens)

            with monkeypatch.context() as mp_msa:
                mp_msa.setattr(MSAKVCache, "merge", classmethod(lambda cls, caches, pl=None: _spy_msa_merge(caches, pl)))
                assert merge_cache_entries([msa_m0, msa_m1], [16, 16]) is None
            assert msa_calls[0] == 1

            p_d.drain()
            p_w.drain()
            assert p_d.live_page_count() == 0
            assert p_w.live_page_count() == 0
        finally:
            p_w.close()
            p_d.close()


def test_deferred_l0_store_survives_max_tokens_1_release(monkeypatch):
    """Deferred L0 store (l0_after_first) pins paged spans before release_prompt_cache.

    On a max_tokens=1 or immediate-EOS speculative request with prefill_last_in_chunk,
    SpeculativeGenerationBatch.filter([]) releases prompt_cache inside the same
    step before spec.run_step_end() runs l0_after_first(). Without pre-pinning
    LayerPageSpan refs before generate() returns, l0_after_first() snapshots
    released PagedKVCache / PagedWindowKVCache layers (None state -> crash) or
    reads audit-NaN-filled pages.
    """
    from gmlx._vendor.mlx_vlm import apc as _apc
    from gmlx._vendor.mlx_vlm.generate import ar as _ar
    import gmlx.spec.engine as _engine
    import gmlx.spec.mtp_prefill as _mtp
    import gmlx.spec.speculative as _spec
    from gmlx.cache.kv_cache import ArraysCache, CacheList, release_prompt_cache
    from gmlx.cache.prefix_cache import SpecPrefixCache

    monkeypatch.setattr(
        _apc,
        "_kq_qsa_apc",
        getattr(_apc, "_kq_qsa_apc", False),
        raising=False,
    )
    for attr in (
        "save_exact_cache",
        "load_exact_cache",
        "save_layer_major_blocks",
        "_snapshot_exact_cache_entry",
        "_load_exact_cache_entry",
    ):
        if hasattr(_apc.DiskBlockStore, attr):
            monkeypatch.setattr(
                _apc.DiskBlockStore, attr, getattr(_apc.DiskBlockStore, attr)
            )
    for cls, names in (
        (_ar.BatchGenerator, ("__init__", "_apc_pick_for", "next", "insert", "_next")),
        (_ar.GenerationBatch, ("_step", "filter", "extend")),
        (
            _ar.PromptProcessingBatch,
            (
                "__init__",
                "prompt_step",
                "generate",
                "_store_apc_exact_checkpoints",
                "prompt_progress",
            ),
        ),
    ):
        for attr in names:
            if hasattr(cls, attr):
                monkeypatch.setattr(cls, attr, getattr(cls, attr))
    monkeypatch.setattr(
        _ar.PromptProcessingBatch,
        _engine._FULL_PREFILL_FLAG,
        getattr(_ar.PromptProcessingBatch, _engine._FULL_PREFILL_FLAG, False),
        raising=False,
    )
    saved_l1_bound = list(_engine._L1_BOUND)
    monkeypatch.setattr(_engine, "_L1_BOUND", list(saved_l1_bound))
    monkeypatch.setattr(_mtp, "_L1_BOUND", _engine._L1_BOUND)
    _mtp.install_full_prompt_mtp_prefill()
    monkeypatch.setattr(_engine, "_SPEC_APC_DISABLED", False)
    monkeypatch.setattr(_mtp, "_SPEC_APC_DISABLED", False)
    monkeypatch.setattr(_mtp, "_LAST_IN_CHUNK", True)
    monkeypatch.setattr(_mtp, "_L0_AFTER_FIRST", True)

    monkeypatch.setenv("GMLX_KV_PAGED_AUDIT", "1")
    p_d = _make_dense_pool(num_layers=2, page_size=128, context_length=512)
    p_w = _make_win_pool(num_layers=1, page_size=128, context_length=512)
    try:
        k_d0, v_d0 = _rand_kv(1, 2, 16, 64, seed=4101)
        k_w0, v_w0 = _rand_kv(1, 2, 16, 64, seed=4102)
        k_d1, v_d1 = _rand_kv(1, 2, 16, 64, seed=4103)
        arr_state = mx.ones((1, 4, 8), dtype=mx.float16)

        def _make_batch(spec_cache: SpecPrefixCache):
            lease_d = p_d.create_lease()
            lease_w = p_w.create_lease(window_size=64)
            c_d0 = PagedKVCache.create(p_d, lease_d, 0)
            c_w0 = PagedWindowKVCache.create(p_w, lease_w, 0, 64)
            c_d1 = PagedKVCache.create(p_d, lease_d, 1)
            c_arr = ArraysCache(size=1)
            c_arr[0] = arr_state
            c_d0.update_and_fetch(k_d0, v_d0)
            c_w0.update_and_fetch(k_w0, v_w0)
            c_d1.update_and_fetch(k_d1, v_d1)
            mx.eval(
                *c_d0.pool_eval_arrays(),
                *c_w0.pool_eval_arrays(),
                *c_d1.pool_eval_arrays(),
                arr_state,
            )
            prompt_cache = [c_d0, c_w0, CacheList(c_d1, c_arr)]
            model = types.SimpleNamespace(
                _spec_prefix_cache=spec_cache,
                prefill_last_in_chunk=True,
                make_cache=lambda: prompt_cache,
            )
            drafter = types.SimpleNamespace(
                uses_shared_kv=False,
                hidden_capture_limit=None,
            )
            ids = mx.array([list(range(1, 17))], dtype=mx.int32)
            last_hidden = mx.ones((1, 1, 8), dtype=mx.float16)
            last_logits = mx.zeros((1, 1, 32), dtype=mx.float16)
            last_out = types.SimpleNamespace(
                logits=last_logits,
                hidden_states=[last_hidden],
                shared_kv_states=None,
            )
            batch = _ar.PromptProcessingBatch.__new__(_ar.PromptProcessingBatch)
            batch.model = model
            batch.draft_model = drafter
            batch.draft_kind = "mtp"
            batch.uids = [1]
            batch.max_tokens = [1]
            batch.prompt_cache = prompt_cache
            batch._input_ids = ids[:, -1:]
            batch._inputs_embeds = None
            batch._prompt_kwargs = {}
            batch._right_pad_per_row = None
            batch._left_padding_per_row = None
            batch._finished_prompt_logits = {}
            batch._token_context = [list(range(1, 17))]
            batch.logits_processors = [[]]
            batch.thinking_budget_criteria = [None]
            batch.draft_block_size = 4
            batch.greedy_sampling = True
            batch._speculative_prefill = types.SimpleNamespace(finish=lambda o: o)
            batch._mtp_full_input_ids = ids
            batch._mtp_chunk_hiddens = [mx.ones((1, 15, 8), dtype=mx.float16)]
            batch._mtp_l1_prefix_len = 0
            batch._mtp_upstream_warm = False
            batch._mtp_l0_salt = 0
            batch._mtp_apc_prefix_len = 0
            batch._mtp_seed_ctx = None
            batch._kq_last_out = last_out
            batch._kq_l0_whole = False
            batch._mtp_apc_done = True
            batch._apc_manager = None
            batch._apc_meta = None
            batch._apc_harvest_enabled = False
            return batch, ids

        # Case 1: max_tokens=1 finishes and releases prompt_cache (plus audit NaN
        # drain) BEFORE run_step_end() executes l0_after_first().
        sc1 = SpecPrefixCache(min_prefix=4, max_entries=4)
        batch1, ids1 = _make_batch(sc1)
        _spec.begin_step()
        try:
            gen1 = batch1.generate(
                sampler=lambda lp: mx.argmax(lp, axis=-1),
                stop_criteria=lambda _tok: False,
                compute_logprobs=False,
                top_logprobs_k=0,
            )
            # Simulate max_tokens=1 finishing inside the same serve step.
            gen1.filter([])
            p_d.drain()
            p_w.drain()
            assert p_d.pool_unclosed_leases == 0
            assert p_w.pool_unclosed_leases == 0
            assert len(sc1) == 0
        finally:
            _spec.run_step_end()

        assert len(sc1) == 1
        hit = sc1.lookup(ids1, salt=0, whole=True, pin=True)
        assert hit is not None
        prefix_len, entry = hit
        assert prefix_len == 16
        rc_list = []
        try:
            r_lease_d = p_d.create_lease()
            r_lease_w = p_w.create_lease(window_size=64)
            rc_d0 = PagedKVCache.create(p_d, r_lease_d, 0)
            rc_w0 = PagedWindowKVCache.create(p_w, r_lease_w, 0, 64)
            rc_d1 = PagedKVCache.create(p_d, r_lease_d, 1)
            rc_arr = ArraysCache(size=1)
            rc_list = [rc_d0, rc_w0, CacheList(rc_d1, rc_arr)]
            sc1.restore(entry, rc_list)
            rk_d0, rv_d0 = rc_d0.state
            rk_w0, rv_w0 = rc_w0.state
            rk_d1, rv_d1 = rc_d1.state
            mx.eval(rk_d0, rv_d0, rk_w0, rv_w0, rk_d1, rv_d1, rc_arr[0])
            assert mx.allclose(rk_d0, k_d0) and mx.allclose(rv_d0, v_d0)
            assert mx.allclose(rk_w0, k_w0) and mx.allclose(rv_w0, v_w0)
            assert mx.allclose(rk_d1, k_d1) and mx.allclose(rv_d1, v_d1)
            assert mx.allclose(rc_arr[0], arr_state)
        finally:
            release_prompt_cache(rc_list)
            entry.unpin()
        sc1.clear()
        p_d.drain()
        p_w.drain()
        assert p_d.live_page_count() == 0
        assert p_w.live_page_count() == 0

        # Case 2: early return (len(ids) < min_prefix) and budget refusal
        # (max_entries=0) both release every pre-pinned LayerPageSpan cleanly.
        for sc_drop in (
            SpecPrefixCache(min_prefix=999, max_entries=4),
            SpecPrefixCache(min_prefix=4, max_entries=0),
        ):
            b_drop, _ = _make_batch(sc_drop)
            _spec.begin_step()
            try:
                g_drop = b_drop.generate(
                    sampler=lambda lp: mx.argmax(lp, axis=-1),
                    stop_criteria=lambda _tok: False,
                    compute_logprobs=False,
                    top_logprobs_k=0,
                )
                g_drop.filter([])
            finally:
                _spec.run_step_end()
            assert len(sc_drop) == 0
            p_d.drain()
            p_w.drain()
            assert p_d.live_page_count() == 0
            assert p_w.live_page_count() == 0
            assert p_d.pool_unclosed_leases == 0
            assert p_w.pool_unclosed_leases == 0
    finally:
        p_w.close()
        p_d.close()
