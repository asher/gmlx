"""Milestone 4 tests: paged sliding-window KV pool (PagedWindowKVCache and
PagedBatchWindowKVCache), unified 0.65 free-RAM budget peer group, commit-gated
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
    reason="requires mlx-kquant with M1 paged KV pool ops",
)


def _need_batch_ops():
    if not kq_has_paged_batch_ops():
        pytest.skip("requires mlx-kquant with M3 batched pool SDPA ops")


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


class TestM4ModesAndBudget:
    def test_paged_kv_modes_window_and_all(self):
        assert paged_kv_modes({"GMLX_KV_PAGED": ""}) == frozenset()
        assert paged_kv_modes({"GMLX_KV_PAGED": "off"}) == frozenset()
        assert paged_kv_modes({"GMLX_KV_PAGED": "1"}) == frozenset(("dense",))
        assert paged_dense_enabled({"GMLX_KV_PAGED": "dense"}) is True
        assert paged_window_enabled({"GMLX_KV_PAGED": "dense"}) is False
        assert paged_dense_enabled({"GMLX_KV_PAGED": "window"}) is False
        assert paged_window_enabled({"GMLX_KV_PAGED": "window"}) is True
        assert paged_kv_modes({"GMLX_KV_PAGED": "all"}) == frozenset(
            ("dense", "window")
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
            assert p_dense.pool_kind == "dense"
            assert p_dense.window_pool is None
            assert iter_pools(p_dense) == (p_dense,)
            c_dense = make_prompt_cache(g4, kv_pool=p_dense)
            assert any(isinstance(c, PagedKVCache) for c in c_dense)
            assert not any(isinstance(c, PagedWindowKVCache) for c in c_dense)
            assert any(type(c) is RotatingKVCache for c in c_dense)
            release_prompt_cache(c_dense)
            p_dense.close()

            # window only: returns window pool directly, full-attn stays dense.
            p_win = build_page_pool_for_model(
                g4, env={"GMLX_KV_PAGED": "window"}, context_length=1024
            )
            assert p_win is not None
            assert p_win.pool_kind == "window"
            assert p_win.page_size == 128
            assert p_win.window_pool is None
            assert iter_pools(p_win) == (p_win,)
            c_win = make_prompt_cache(g4, kv_pool=p_win)
            assert any(type(c) is KVCache for c in c_win)
            assert any(isinstance(c, PagedWindowKVCache) for c in c_win)
            release_prompt_cache(c_win)
            p_win.close()

            # all: dense + attached window_pool sharing one budget peer group.
            p_all = build_page_pool_for_model(
                g4, env={"GMLX_KV_PAGED": "all"}, context_length=1024
            )
            assert p_all is not None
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

        # MLA model skips all pools.
        mla = tf.build("deepseek_v3")
        assert (
            build_page_pool_for_model(
                mla, env={"GMLX_KV_PAGED": "all"}, context_length=1024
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
            # Explicit commit has NOT run yet: page 0 is still intact!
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

            # Shorter divergent query must NOT trim a wrapped window entry.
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
        pool = build_page_pool_for_model(
            model, env={"GMLX_KV_PAGED": "all"}, context_length=512
        )
        if family in ("deepseek_v4", "hy_v4_flash", "deepseek_v41"):
            # MLA families skip PagePool cleanly.
            assert pool is None
            return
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

            # B=2 parity (gemma2 stays dense batch; all others use PagedBatchWindowKVCache)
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


class TestM4ReviewRegressions:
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
        # prefill MUST slide front pages (would crash with ValueError if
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
            try:
                wp = _pkv.build_page_pool_for_model(
                    m_rw, env={"GMLX_KV_PAGED": "window"}, context_length=2048
                )
                assert wp is not None
                assert wp.boot_per_token_bytes == 2048.0
                wp.close()
            finally:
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
                p_d2.close()

            p_win.drain()
            assert p_win.live_page_count() == 0
            assert p_win.pool_unclosed_leases == 0
        finally:
            p_win.close()

    def test_ckpt_batched_finish_and_trimmed_reply_stay_paged(
        self, tmp_path: Path, monkeypatch
    ):
        """Review 1: 3 chats finishing in one batch on a checkpoint-mode hybrid
        model (W=128 divisible by 16) store kv_span + rot_span and stay paged on
        turns 2+; trimmed replies via _snap_assemble keep full-attention layers
        paged with kv_span + rot_span and zero leaks."""
        _need_batch_ops()
        from gmlx._vendor.mlx_vlm.generate.ar import BatchGenerator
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
        from gmlx.spec.mtp_prefill import install_full_prompt_mtp_prefill

        # Preserve stock apc globals so later tests in the same process see stock apc.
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
            pool.close()

    def test_huge_prefill_step_past_window_table_falls_back_dense(self):
        """Review 1 minor: a single prefill chunk wider than window_pool's
        page-table limit falls back cleanly to dense RotatingKVCache instead
        of raising ValueError (both B=1 and B=2)."""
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
        """Review 2 high: on hybrid dense+window pools, when one pool's cached
        entries are trapped in a live extent (os_evictable_bytes == 0) while the
        peer pool has an evictable idle extent, both enforce_idle_budget/evict_bytes
        and run_step_d preserve the trapped pool's cached entries while dropping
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

            # 1) Pool-scoped window_pool.evict_bytes drops window extent WITHOUT
            # wiping dense_pool's trapped cached block!
            freed_w = p_win.evict_bytes(p_win.bytes_per_page)
            assert freed_w > 0
            assert p_win.slab_bytes() == 0
            assert len(mgr.hash_table) == 1, "trapped dense block was wiped!"

            # 2) enforce_idle_budget() when combined slabs exceed budget also
            # drops evictable window extent WITHOUT wiping trapped dense block.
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
        """Review 3 P1 #1 and #2: _owned_decode_rounds_batch with Gemma-4 +
        Gemma4AssistantDraftModel at B=2 mixed depths (Row 0 > W, Row 1 < W)
        handles PagedKVView prefill shared_kv without TypeError, never zeroes
        or mis-rolls Row 1's sliding-window drafter KV, and handles PagedKVView
        in _merge_injected_shared_kv."""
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
        """Review 3 P1 #3, P1 #4, P2 #5, and P3 #6:
        - PageSpan carries valid_start_pos across capture & restore and blocks
          truncated captures / zero-pad trims.
        - Binding _owner_thread_id propagates across _budget_peers so worker
          threads see _is_off_owner_thread() == True on unbound peers.
        - MuseGlimmerModel._skip_mask & _cache_claims_fa_verify_pre never call
          _materialize_padded_kv on paged caches.
        - _capture_span_locked(..., retire=True) resets fill_mark on skipped
          leading pages."""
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

    def test_r3_subagent_findings_dense_fallback_clamp_scoped_evict_disk_oom_and_detach(
        self, monkeypatch
    ):
        """Round-3 subagent findings:
        1. _materialize_padded_kv(left_align=True) clamps _dense_fallback rows
           to r.offset (dense) and min(r.offset, max_size) (window, even after
           _update_concat with q_len > 1 producing > max_size).
        2. Per-pool PagePool eviction passes include_non_paged=False so
           window_pool.evict_bytes preserves dense non-paged blocks while
           dropping window rot_span; cover_admission_shortfall & _make_room &
           check_cache_copy preserve trapped paged blocks.
        3. restore_disk_layers_to_paged raises PagePoolOutOfMemoryError when a
           layer hits _dense_fallback and ValueError on length mismatch (0 leaks).
        4. _materialize_shared_kv(..., detach=True) detaches B=1 paged slab views
           so audit-NaN fill on release never corrupts detached shared_kv."""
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
            # and drop the window extent WITHOUT wiping the unrelated dense block!
            freed = p_win2.evict_bytes(p_win2.bytes_per_page)
            assert freed > 0
            assert p_win2.slab_bytes() == 0
            assert len(_ckpt_records(mgr)) == 0
            assert len(mgr.hash_table) >= 1, "window callback wiped unrelated dense block!"

            # Now trap a window exact entry in a live extent -> cover_admission_shortfall
            # and _make_room / check_cache_copy must NOT wipe trapped window exact entry!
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

    def test_r5_memory_reclaim_dense_pins_shared_evict_alloc_row_and_disk_cleanup(
        self, tmp_path: Path, monkeypatch
    ):
        """Round-5 Group A regressions:
        1. ckpt_release_coldest_split releases dense-block-pinning ckpt records
           under include_paged=False (one live row trapping the paged extent) in
           BOTH GMLX_KV_PAGED=dense and GMLX_KV_PAGED=window modes.
        2. evict_bytes_result keeps looping when callbacks drop records sharing
           multi-holder pages instead of stopping early on round 1.
        3. _alloc_table_row calls _drain_locked (never flush_pending_evict /
           compact_idle mid-transaction).
        4. enforce_idle_budget reclaims idle pages past 0.65 even when
           os_evictable_bytes() == 0, and drop_empty_extents refuses off-thread calls.
        5. make_warm_kv_cache_from_layers falls back to dense on pool OOM, and
           _ckpt_disk_lookup releases pinned main-chain blocks on early window miss."""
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
                p_sh._pending_evict_bytes = p_sh.bytes_per_page
                got_row = p_sh._alloc_table_row()
                assert got_row == extra_row
                p_sh._free_rows.append(got_row)
                p_sh._pending_evict_bytes = 0
            assert flush_called == [], "_alloc_table_row ran flush_pending_evict mid-tx!"

            release_prompt_cache([c_live])
            mgr_sh.clear()
            p_sh.drain()
            assert p_sh.live_page_count() == 0
            assert p_sh.pool_unclosed_leases == 0
        finally:
            p_sh.close()

        # 3) Review 3 P1 #1 & P2 #2: make_warm_kv_cache_from_layers dense fallback
        # on pool OOM, and _ckpt_disk_lookup releasing pinned blocks on window miss.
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
            tmp_path / "ckpt_leak_disk", namespace="r5leak", num_workers=1
        )
        mgr_dk = GmlxAPCManager(num_blocks=32, block_size=128, disk=disk)
        mgr_dk._disk_min_free_ram_bytes = 0
        try:
            kd, vd = _rand_kv(1, 2, 128, 64, seed=1704)
            ids_256 = list(range(1, 257))
            # Store main chain in RAM (blocks pinned during _ckpt_disk_lookup)
            # and a disk skeleton referencing a rotating window chain that is NOT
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

    def test_r5_gemma4_shared_kv_sink_partial_restore_guards_and_batch_edges(
        self, monkeypatch
    ):
        """Round-5 Group B regressions:
        1. Gemma-4 2B/4B (num_kv_shared_layers > 0, len(prompt_cache) < len(layers))
           never exports raw PagedKVView from _mtp_verify_with_inner_model, detaches
           single-run paged slab views under audit=1, and _slice_shared_kv_after_reject
           unwraps PagedKVView cleanly.
        2. PagedWindowKVCache.restore_dense_kv with non-canonical L < min(offset, W)
           and pad_left > 0 clips [start_pos, valid_start_pos) across update_and_fetch,
           make_mask, _read_window_kv, and paged_attention (q_len == 1 and q_len > 1).
        3. Host guards on append_leases_layer, make_sdpa_pool_ref,
           pop_window_front_pages, and trim_lease.
        4. Exact retirement truncation on mixed paged + dense-fallback plain KV,
           ingest_dense_stack_for_paged_batch on empty cold BatchRotatingKVCache,
           PagedBatchKVCache.filter keeping a cold row (never negative _idx), and
           _per_row_fallback_attention with dense-fallback > W + W-bounded 4D mask."""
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

    def test_r8_cold_filter_gemma4_shared_kv_verify_cost_and_hybrid_round2(
        self, monkeypatch
    ):
        """Regression suite for round-8 findings:
        1. PagedBatchKVCache.filter preserves cold rows' _query_left_pad and
           left_padding when dropping an active row, and skips pad tokens on append.
        2. Gemma4 LanguageModel(return_shared_kv=True) materializes PagedKVView
           into right-aligned mx.arrays across batch and split-row paged caches.
        3. _mtp_shared_kv_from_prompt_cache walks in reverse and reads only the
           winning layer per layer_type (at most 2 layers, not N_layers).
        4. _mtp_verify_target(..., need_shared_kv=False) performs zero owned_copy
           and zero _materialize_padded_kv calls during verify on paged E2B/E4B.
        5. Dense hybrid Gemma-4 batch (prompts 200 and 40, window 16) keeps the
           shorter row's full-attention K/V unpadded on rounds 2 and 3.
        6. _unwrap_shared_kv_pair returns right-aligned arrays so trailing
           _slice_shared_kv_after_reject trims rejected tokens on shorter rows.
        7. P2 guards: attach_budget_peer override reconciliation, keep != 0
           rejection in prefix_cache_restore, and post-wrap PagedKVView.shape.
        """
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

        # 7) P2 guards: attach_budget_peer override reconciliation, keep != 0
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

            # Mid-verify OOM fallback on B=1 paged cache inside batch rounds:
            # verify runs with need_shared_kv=False, cache flips to dense during
            # verify, and round 2 drafter still receives valid non-empty KV.
            c_oom = make_prompt_cache(lm, kv_pool=pool_e8)
            bc_oom = [
                type(c).merge([c]) for c in c_oom
            ]
            out_o = lm(
                mx.array([[1, 2, 3, 4]], dtype=mx.int32),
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
                prompt_tokens=mx.array([[1, 2, 3, 4]], dtype=mx.int32),
            )
            for _ in range(3):
                try:
                    next(gen_oom)
                except StopIteration:
                    break
            gen_oom.close()
            assert flipped[0] is True
            assert len(seen_oom) >= 2
            release_prompt_cache(bc_oom)
            for p in (pool_e8, pool_e8.window_pool):
                p.drain()
                assert p.live_page_count() == 0
        finally:
            pool_e8.window_pool.close()
            pool_e8.close()
