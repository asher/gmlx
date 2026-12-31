"""Paged quantized KV cache tests: uniform affine (kv8) and KVarN.

Covers mode parsing, policy-aware PagePool construction, N-stream and tpr=128
pool operations, audit alignment, PagedQuantizedKVCache /
PagedBatchQuantizedKVCache parity and lifecycle, PagedKVarNKVCache /
PagedBatchKVarNKVCache parity and lifecycle, block/exact/ckpt/L0/disk
prompt-cache tiers, serve and speculative wiring, memory accounting, and
end-to-end BatchGenerator parity against dense quantized baselines.
"""

from __future__ import annotations

import types
from pathlib import Path
from typing import Any

import mlx.core as mx
import mlx.nn as nn
import pytest

from gmlx.cache.kv_cache import (
    ArraysCache,
    BatchKVCache,
    BatchQuantizedKVCache,
    KVCache,
    QuantizedKVCache,
    RotatingKVCache,
    make_prompt_cache,
    release_prompt_cache,
)
from gmlx.cache.kv_policy import resolve_kv_quant_policy
from gmlx.cache.kvarn_cache import (
    GROUP,
    BatchKVarNKVCache,
    KVarNKVCache,
    kvarn_batch_row,
)
from gmlx.cache.kvarn_sdpa import kvarn_attention
from gmlx.cache.page_pool import (
    PagePool,
    iter_pools,
    paged_any_enabled,
    paged_dense_enabled,
    paged_kv8_enabled,
    paged_kv_modes,
    paged_kvarn_enabled,
    paged_window_enabled,
    pool_for_kind,
)
from gmlx.cache.paged_kv import (
    PagedBatchKVCache,
    PagedBatchKVarNKVCache,
    PagedBatchQuantizedKVCache,
    PagedKVarNKVCache,
    PagedKVCache,
    PagedQuantizedKVCache,
    PagedWindowKVCache,
    build_page_pool_for_model,
    commit_prompt_cache,
    ingest_dense_stack_for_paged_batch,
    kq_has_paged_batch_ops,
    kq_has_paged_kvarn_ops,
    kq_has_paged_pool_ops,
    paged_no_grow,
    prepare_paged_capacity,
)
from gmlx.cache.paged_sdpa import PagedKVView, paged_attention
from gmlx.serve.kv_policy import ServeKvPolicy

pytestmark = pytest.mark.skipif(
    not kq_has_paged_pool_ops(),
    reason="requires mlx-kquant with paged KV pool ops",
)


_MISSING = object()


@pytest.fixture(autouse=True)
def _restore_global_installers():
    """Restore global hooks mutated by serve/APC/spec installers after each test."""
    import importlib

    apc = importlib.import_module("gmlx._vendor.mlx_vlm.apc")
    adapters = importlib.import_module("gmlx._vendor.mlx_vlm.apc_adapters")
    coord = importlib.import_module("gmlx._vendor.mlx_vlm.apc_coordinator")
    ar = importlib.import_module("gmlx._vendor.mlx_vlm.generate.ar")
    gen = importlib.import_module("gmlx._vendor.mlx_vlm.server.generation")
    su = importlib.import_module("gmlx._vendor.mlx_vlm.speculative.utils")
    disk_cls = apc.DiskBlockStore

    saved_apc = {
        k: apc.__dict__.get(k, _MISSING)
        for k in (
            "harvest_blocks_from_batch_cache",
            "_kq_lone_harvest",
            "_gmlx_kvarn_apc",
            "model_apc_mode",
        )
    }
    saved_adapters = {
        k: adapters.__dict__.get(k, _MISSING)
        for k in ("clone_cache_entry", "merge_cache_entries", "build_prefix_cache_plan")
    }
    cap_registry = getattr(adapters, "_CAPABILITY", None)
    saved_caps = dict(cap_registry) if isinstance(cap_registry, dict) else None
    saved_defaults_reg = getattr(adapters, "_DEFAULTS_REGISTERED", _MISSING)
    saved_coord_plan = coord.__dict__.get("build_prefix_cache_plan", _MISSING)
    saved_disk = (
        disk_cls.__dict__.get("_snapshot_exact_cache_entry", _MISSING),
        disk_cls.__dict__.get("_load_exact_cache_entry", _MISSING),
    )
    saved_ar_make = ar._make_cache
    saved_ar_extend = ar._extend_cache
    saved_gen_make = gen._make_cache
    saved_ppb_init = ar.PromptProcessingBatch.__init__
    saved_bg_init = ar.BatchGenerator.__init__
    saved_ar_spec_make = ar.__dict__.get("make_speculative_prompt_cache", _MISSING)
    saved_su_make = su.make_speculative_prompt_cache
    yield
    for k, v in saved_apc.items():
        if v is _MISSING:
            apc.__dict__.pop(k, None)
        else:
            setattr(apc, k, v)
    for k, v in saved_adapters.items():
        if v is _MISSING:
            adapters.__dict__.pop(k, None)
        else:
            setattr(adapters, k, v)
    if saved_caps is not None and isinstance(cap_registry, dict):
        cap_registry.clear()
        cap_registry.update(saved_caps)
    if saved_defaults_reg is not _MISSING:
        adapters._DEFAULTS_REGISTERED = saved_defaults_reg
    if saved_coord_plan is _MISSING:
        coord.__dict__.pop("build_prefix_cache_plan", None)
    else:
        coord.build_prefix_cache_plan = saved_coord_plan
    if saved_disk[0] is not _MISSING:
        disk_cls._snapshot_exact_cache_entry = saved_disk[0]
    if saved_disk[1] is not _MISSING:
        disk_cls._load_exact_cache_entry = saved_disk[1]
    ar._make_cache = saved_ar_make
    ar._extend_cache = saved_ar_extend
    gen._make_cache = saved_gen_make
    ar.PromptProcessingBatch.__init__ = saved_ppb_init
    ar.BatchGenerator.__init__ = saved_bg_init
    if saved_ar_spec_make is _MISSING:
        ar.__dict__.pop("make_speculative_prompt_cache", None)
    else:
        ar.make_speculative_prompt_cache = saved_ar_spec_make
    su.make_speculative_prompt_cache = saved_su_make


def _need_batch_ops():
    if not kq_has_paged_batch_ops():
        pytest.skip("requires mlx-kquant with batched pool SDPA ops")


def _need_kvarn_pool_ops():
    if mx.default_device() != mx.gpu or not mx.metal.is_available():
        pytest.skip("KVarN kernels are Metal-only")
    if not kq_has_paged_kvarn_ops():
        pytest.skip("requires mlx-kquant with paged KVarN SDPA ops")


def _rand_qkv(
    b: int,
    h_q: int,
    h_kv: int,
    t_q: int,
    t_kv: int,
    d: int,
    seed: int,
    dtype=mx.float16,
):
    mx.random.seed(seed)
    q = mx.random.normal((b, h_q, t_q, d)).astype(dtype) * 0.25
    k = mx.random.normal((b, h_kv, t_kv, d)).astype(dtype) * 0.25
    v = mx.random.normal((b, h_kv, t_kv, d)).astype(dtype) * 0.25
    mx.eval(q, k, v)
    return q, k, v


def _rand_kv(b: int, h: int, t: int, d: int, seed: int, dtype=mx.float16):
    mx.random.seed(seed)
    k = mx.random.normal((b, h, t, d)).astype(dtype) * 0.25
    v = mx.random.normal((b, h, t, d)).astype(dtype) * 0.25
    mx.eval(k, v)
    return k, v


def _max_abs_diff(a: mx.array, b: mx.array) -> float:
    mx.eval(a, b)
    return float(mx.max(mx.abs(a.astype(mx.float32) - b.astype(mx.float32))).item())


def _make_dense_pool(
    num_layers: int = 1,
    *,
    page_size: int = 128,
    context_length: int = 2048,
    budget_bytes: int = 32 * 1024 * 1024,
) -> PagePool:
    return PagePool(
        num_layers=num_layers,
        page_size=page_size,
        context_length=context_length,
        budget_bytes=budget_bytes,
        pool_kind="dense",
        supports_paged_view=True,
    )


def _make_uniform_pool(
    num_layers: int = 1,
    *,
    bits: int = 8,
    group_size: int = 64,
    page_size: int = 128,
    context_length: int = 2048,
    budget_bytes: int = 32 * 1024 * 1024,
) -> PagePool:
    return PagePool(
        num_layers=num_layers,
        page_size=page_size,
        context_length=context_length,
        budget_bytes=budget_bytes,
        pool_kind="dense",
        kv_quant_config={
            "scheme": "uniform",
            "bits": bits,
            "group_size": group_size,
        },
        supports_paged_view=True,
    )


def _make_kvarn_pool(
    num_layers: int = 1,
    *,
    k_bits: int = 6,
    v_bits: int = 6,
    tail_tokens: int = 128,
    page_size: int = 128,
    context_length: int = 4096,
    budget_bytes: int = 32 * 1024 * 1024,
) -> PagePool:
    return PagePool(
        num_layers=num_layers,
        page_size=page_size,
        context_length=context_length,
        budget_bytes=budget_bytes,
        pool_kind="kvarn",
        kv_quant_config={
            "scheme": "kvarn",
            "k_bits": k_bits,
            "v_bits": v_bits,
            "tail_tokens": tail_tokens,
            "sink_cap": GROUP,
        },
        supports_paged_view=True,
    )


def _make_stub_lm(num_layers: int = 4, *, head_dim: int = 128, hybrid_win: int = 0):
    class _Cfg:
        model_type = "stub_quant"
        num_hidden_layers = num_layers
        num_attention_heads = 4
        num_key_value_heads = 2
        hidden_size = 4 * head_dim
        max_position_embeddings = 8192

    _Cfg.head_dim = head_dim
    if hybrid_win > 0:
        _Cfg.sliding_window = hybrid_win
        _Cfg.layer_types = [
            "sliding_attention" if i % 2 == 0 else "full_attention"
            for i in range(num_layers)
        ]

    class _LM:
        def __init__(self):
            self.config = _Cfg()
            self.args = self.config
            self.layers = [object() for _ in range(num_layers)]

        def make_cache(self):
            if hybrid_win > 0:
                return [
                    RotatingKVCache(max_size=hybrid_win, keep=0)
                    if i % 2 == 0
                    else KVCache()
                    for i in range(num_layers)
                ]
            return [KVCache() for _ in range(num_layers)]

    return _LM()


class TestPagedQuantModesAndBuilder:
    def test_mode_parsing_for_kv8_kvarn_and_all(self):
        assert paged_kv_modes({"GMLX_KV_PAGED": ""}) == frozenset()
        assert paged_kv_modes({"GMLX_KV_PAGED": "0"}) == frozenset()
        assert paged_kv_modes({"GMLX_KV_PAGED": "kv8"}) == frozenset(("kv8",))
        assert paged_kv_modes({"GMLX_KV_PAGED": "kvarn"}) == frozenset(("kvarn",))
        assert paged_kv_modes({"GMLX_KV_PAGED": "dense,kv8"}) == frozenset(
            ("dense", "kv8")
        )
        assert paged_kv_modes({"GMLX_KV_PAGED": "window,kvarn"}) == frozenset(
            ("window", "kvarn")
        )
        assert paged_kv_modes({"GMLX_KV_PAGED": "all"}) == frozenset(
            ("dense", "window", "kv8", "kvarn", "latent", "qsa")
        )
        assert paged_kv8_enabled({"GMLX_KV_PAGED": "kv8"}) is True
        assert paged_kv8_enabled({"GMLX_KV_PAGED": "dense"}) is False
        assert paged_kvarn_enabled({"GMLX_KV_PAGED": "kvarn"}) is True
        assert paged_kvarn_enabled({"GMLX_KV_PAGED": "kv8"}) is False
        assert paged_any_enabled({"GMLX_KV_PAGED": "kv8"}) is True
        assert paged_any_enabled({"GMLX_KV_PAGED": "kvarn"}) is True
        assert paged_dense_enabled({"GMLX_KV_PAGED": "kv8"}) is False
        assert paged_window_enabled({"GMLX_KV_PAGED": "kvarn"}) is False

    def test_build_pool_uniform_policy_and_hybrid_budget_peer(self):
        lm = _make_stub_lm(num_layers=4, head_dim=128, hybrid_win=256)
        pol_s = resolve_kv_quant_policy(
            lm.make_cache(),
            kv_bits=8,
            kv_group_size=64,
            scheme="uniform",
            mode="single",
            head_dim=128,
        )
        pol = ServeKvPolicy(pol_s, pol_s)
        lm._gmlx_kv_policy = pol

        # dense alone declines when uniform kv_policy is active.
        assert (
            build_page_pool_for_model(
                lm, env={"GMLX_KV_PAGED": "dense"}, context_length=2048, kv_policy=pol
            )
            is None
        )

        # kv8 alone builds uniform dense_pool only.
        p_kv8 = build_page_pool_for_model(
            lm, env={"GMLX_KV_PAGED": "kv8"}, context_length=2048, kv_policy=pol
        )
        assert p_kv8 is not None
        try:
            assert p_kv8.pool_kind == "dense"
            assert p_kv8.kv_quant_config == {
                "scheme": "uniform",
                "bits": 8,
                "group_size": 64,
                "unsupported_mask": (False, False),
                "quant_mask": (True, False),
            }
            assert p_kv8.window_pool is None
            assert p_kv8.num_layers == 2  # 2 full-attn layers
        finally:
            p_kv8.close()

        # all builds uniform dense_pool + window_pool sharing one lock and peer group.
        p_all = build_page_pool_for_model(
            lm, env={"GMLX_KV_PAGED": "all"}, context_length=2048, kv_policy=pol
        )
        assert p_all is not None
        try:
            assert p_all.pool_kind == "dense"
            assert p_all.window_pool is not None
            assert p_all.window_pool._lock is p_all._lock
            assert p_all.budget_peers() == (p_all, p_all.window_pool)
            assert pool_for_kind(p_all, "dense") is p_all
            assert pool_for_kind(p_all, "window") is p_all.window_pool
            assert pool_for_kind(p_all, "kvarn") is None
            caches = make_prompt_cache(lm, kv_pool=p_all)
            assert isinstance(caches[0], PagedWindowKVCache)
            assert isinstance(caches[1], PagedQuantizedKVCache)
            assert isinstance(caches[2], PagedWindowKVCache)
            # Last layer of a >2-layer stack stays held fp16 per kv_policy_flags.
            assert type(caches[3]) is PagedKVCache
            release_prompt_cache(caches)
        finally:
            p_all.close()

    def test_build_pool_kvarn_three_pool_peer_group_and_preflight_steps(self):
        if not kq_has_paged_kvarn_ops():
            pytest.skip("requires mlx-kquant with paged KVarN SDPA ops")
        from gmlx.serve.capacity import _kvarn_boot_pricing
        from gmlx.serve.kv_policy import region_vector, step_vector
        from gmlx.serve.mem_preflight import FixedRows, StepTokens, _policy_costs, config_geometry

        # 6-layer hybrid: 3 sliding window + 3 full-attn (2 kvarn + 1 held fp16).
        lm = _make_stub_lm(num_layers=6, head_dim=128, hybrid_win=256)
        pol_s = resolve_kv_quant_policy(
            lm.make_cache(),
            kv_bits=6,
            value_bits=4,
            scheme="kvarn",
            tail_tokens=256,
            mode="single",
            head_dim=128,
        )
        pol = ServeKvPolicy(pol_s, pol_s)
        lm._gmlx_kv_policy = pol

        p_all = build_page_pool_for_model(
            lm, env={"GMLX_KV_PAGED": "all"}, context_length=4096, kv_policy=pol
        )
        assert p_all is not None
        try:
            dp = pool_for_kind(p_all, "dense")
            kp = pool_for_kind(p_all, "kvarn")
            wp = pool_for_kind(p_all, "window")
            assert dp is p_all
            assert kp is not None and wp is not None
            assert dp.num_layers == 1  # held-fp16 last full-attn layer
            assert kp.num_layers == 2  # quantized kvarn layers
            assert wp.num_layers == 3  # sliding-window layers
            assert kp._lock is dp._lock and wp._lock is dp._lock
            assert set(iter_pools(p_all)) == {dp, kp, wp}
            assert set(dp.budget_peers()) == {dp, kp, wp}

            # Wrapping single-row stack places each layer in its exact pool.
            caches = make_prompt_cache(lm, kv_pool=p_all)
            assert isinstance(caches[0], PagedWindowKVCache)
            assert isinstance(caches[1], PagedKVarNKVCache)
            assert isinstance(caches[2], PagedWindowKVCache)
            assert isinstance(caches[3], PagedKVarNKVCache)
            assert isinstance(caches[4], PagedWindowKVCache)
            assert isinstance(caches[5], PagedKVCache)
            assert caches[1].k_bits == 6 and caches[1].v_bits == 4
            assert caches[1].tail_cap == 256
            assert caches[1].lease is caches[3].lease
            assert caches[1].lease is not caches[5].lease
            release_prompt_cache(caches)

            # Preflight: step_vector drops StepTokens(4096) for paged KVarN
            # while region_vector keeps FixedRows(kvarn_fixed_tokens).
            rg_dense = types.SimpleNamespace(_gmlx_kv_policy=pol, kv_pool=None)
            rg_paged = types.SimpleNamespace(_gmlx_kv_policy=pol, kv_pool=p_all)
            assert step_vector(rg_dense, 6) is not None
            assert step_vector(rg_paged, 6) is None
            assert region_vector(rg_paged, 6) == region_vector(rg_dense, 6)
            costs_dense = _policy_costs(rg_dense, lm)
            costs_paged = _policy_costs(rg_paged, lm)
            assert any(isinstance(w, StepTokens) for w, _ in costs_dense)
            assert not any(isinstance(w, StepTokens) for w, _ in costs_paged)
            assert any(isinstance(w, FixedRows) for w, _ in costs_paged)

            # Boot pricing also drops StepTokens when GMLX_KV_PAGED=kvarn.
            geom = config_geometry(lm.config)
            cfg_d = {
                "head_dim": 128,
                "num_attention_heads": 4,
                "num_key_value_heads": 2,
            }
            res_off = _kvarn_boot_pricing(
                geom, {"GMLX_KV_PAGED": "0"}, "6", cfg_d, False
            )
            res_on = _kvarn_boot_pricing(
                geom, {"GMLX_KV_PAGED": "kvarn"}, "6", cfg_d, False
            )
            if res_off is not None and res_on is not None:
                _, _, steps_off = res_off
                _, _, steps_on = res_on
                assert any(s > 0 for s in steps_off)
                assert all(s == 0 for s in steps_on)
        finally:
            p_all.close()


class TestPagePoolNStreamAndTpr128:
    def test_tpr128_pool_append_noop_and_audit_alignment(self, monkeypatch):
        if not kq_has_paged_kvarn_ops():
            pytest.skip("requires mlx-kquant with paged KVarN SDPA ops")
        import mlx_kquant as kq

        monkeypatch.setenv("GMLX_KV_PAGED_AUDIT", "1")
        pool = _make_kvarn_pool(num_layers=1, page_size=128)
        try:
            h, d = 2, 128
            k_words = (d // GROUP) * 512 * 6
            ax_w = 3 * d
            streams = [
                kq.KVStream(h, k_words, GROUP, mx.uint32),
                kq.KVStream(h, ax_w, GROUP, mx.float16),
                kq.KVStream(h, k_words, GROUP, mx.uint32),
                kq.KVStream(h, ax_w, GROUP, mx.float16),
            ]
            pool.bind_layer(0, streams)
            assert pool.layer_bytes_per_token(0) > 0.0

            l0 = pool.create_lease()
            l1 = pool.create_lease()
            pool.admit_lease(l0, 256)
            pool.admit_lease(l1, 256)

            xs = [
                mx.full((2, h, 1, k_words), 7, dtype=mx.uint32),
                mx.full((2, h, 1, ax_w), 0.5, dtype=mx.float16),
                mx.full((2, h, 1, k_words), 9, dtype=mx.uint32),
                mx.full((2, h, 1, ax_w), 0.25, dtype=mx.float16),
            ]
            mx.eval(*xs)

            # Host guard: negative offset rejected unless allow_noop_rows=True.
            with pytest.raises(ValueError, match="exceeds lease capacity"):
                pool.append_leases_layer([l0, l1], 0, xs, [0, -1])

            # With allow_noop_rows=True, row 1 is a no-op while row 0 writes.
            res = pool.append_leases_layer(
                [l0, l1], 0, xs, [0, -1], allow_noop_rows=True
            )
            mx.eval(*res)
            pool.note_layer_appended(l0, 128, prev_offset=0)
            g0 = pool.gather_lease_layer(l0, 0, 0, 128)
            mx.eval(*g0)
            assert int(mx.min(g0[0]).item()) == 7
            assert _max_abs_diff(g0[1], xs[1][:1]) == 0.0

            # Unaligned audit range rounds inward to tpr=128 without raising.
            pool._audit_fill_pages([(l0.pages[0], 17, 64)])
            # Full aligned page audit fills cleanly.
            pool._audit_fill_pages([(l0.pages[0], 0, 128)])

            # make_sdpa_pool_ref allows unadmitted row with allow_kvarn_sink_cap.
            l_un = pool.create_lease()
            ref, mkl = pool.make_sdpa_pool_ref(
                [l0, l_un], 0, [190, 90], allow_kvarn_sink_cap=GROUP
            )
            assert ref is not None and mkl == 190
            with pytest.raises(ValueError, match="out of bounds"):
                pool.make_sdpa_pool_ref(
                    [l_un], 0, [GROUP + 256], allow_kvarn_sink_cap=GROUP
                )

            l0.release()
            l1.release()
            l_un.release()
            pool.drain()
            assert pool.live_page_count() == 0
            assert pool.pool_unclosed_leases == 0
        finally:
            pool.close()


class TestPagedUniformQuantParityAndLifecycle:
    @pytest.mark.parametrize("bits,head_dim", [(8, 64), (8, 128), (4, 64)])
    def test_single_run_and_split_run_parity_against_dense(
        self, bits: int, head_dim: int
    ):
        _need_batch_ops()
        pool = _make_uniform_pool(num_layers=1, bits=bits, group_size=64, page_size=128)
        try:
            lease = pool.create_lease()
            pc = PagedQuantizedKVCache.create(
                pool, lease, 0, group_size=64, bits=bits
            )
            dc = QuantizedKVCache(group_size=64, bits=bits)

            # Multi-chunk prefill crossing page boundary (96 + 80 = 176 tokens).
            k1, v1 = _rand_kv(1, 2, 96, head_dim, seed=501 + bits)
            k2, v2 = _rand_kv(1, 2, 80, head_dim, seed=502 + bits)
            pk1, pv1 = pc.update_and_fetch(k1, v1)
            dk1, dv1 = dc.update_and_fetch(k1, v1)
            assert isinstance(pk1, tuple) and len(pk1) == 3
            for a, b in zip(pk1, dk1):
                assert _max_abs_diff(a, b) == 0.0
            for a, b in zip(pv1, dv1):
                assert _max_abs_diff(a, b) == 0.0

            pk2, pv2 = pc.update_and_fetch(k2, v2)
            dk2, dv2 = dc.update_and_fetch(k2, v2)
            for a, b in zip(pk2, dk2):
                assert _max_abs_diff(a, b) == 0.0
            for a, b in zip(pv2, dv2):
                assert _max_abs_diff(a, b) == 0.0

            # Single-run decode parity (qL=1 and qL=3).
            for q_len in (1, 3):
                q, k_s, v_s = _rand_qkv(1, 4, 2, q_len, q_len, head_dim, seed=510 + q_len)
                pks, pvs = pc.update_and_fetch(k_s, v_s)
                dks, dvs = dc.update_and_fetch(k_s, v_s)
                scale = head_dim**-0.5
                mask = "causal" if q_len > 1 else None
                out_p = paged_attention(q, pc, scale, mask=mask)
                fk_d = mx.dequantize(*dks, group_size=64, bits=bits)
                fv_d = mx.dequantize(*dvs, group_size=64, bits=bits)
                out_d = mx.fast.scaled_dot_product_attention(
                    q, fk_d, fv_d, scale=scale, mask=mask
                )
                assert _max_abs_diff(out_p, out_d) < 3e-3

            # Force split-run (non-contiguous): (8, 64) returns PagedKVView;
            # other widths return a gathered 3-tuple.
            lease.single_run = False
            lease.extent_id = -1
            k_sp, v_sp = _rand_kv(1, 2, 1, head_dim, seed=520)
            vk, vv = pc.update_and_fetch(k_sp, v_sp)
            dc.update_and_fetch(k_sp, v_sp)
            if bits == 8:
                assert isinstance(vk, PagedKVView) and isinstance(vv, PagedKVView)
            else:
                assert isinstance(vk, tuple) and isinstance(vv, tuple)
            q1, _, _ = _rand_qkv(1, 4, 2, 1, 1, head_dim, seed=521)
            out_sp = paged_attention(q1, pc, head_dim**-0.5, mask=None)
            fk_d = mx.dequantize(*dc.state[0], group_size=64, bits=bits)
            fv_d = mx.dequantize(*dc.state[1], group_size=64, bits=bits)
            out_ref = mx.fast.scaled_dot_product_attention(
                q1, fk_d, fv_d, scale=head_dim**-0.5, mask=None
            )
            assert _max_abs_diff(out_sp, out_ref) < 3e-3

            release_prompt_cache([pc])
            pool.drain()
            assert pool.live_page_count() == 0
            assert pool.pool_unclosed_leases == 0
        finally:
            pool.close()

    def test_batched_kv8_decode_prefill_filter_extend_and_moved_base(self, monkeypatch):
        _need_batch_ops()
        monkeypatch.setenv("GMLX_KV_PAGED_AUDIT", "1")
        head_dim = 64
        pool = _make_uniform_pool(num_layers=1, bits=8, group_size=64, page_size=128)
        try:
            # Build B=3 batch with unequal left padding [0, 12, 24].
            pads = [0, 12, 24]
            leases = [pool.create_lease() for _ in pads]
            rows = [
                PagedQuantizedKVCache.create(pool, ls, 0, group_size=64, bits=8)
                for ls in leases
            ]
            pb = PagedBatchQuantizedKVCache(
                pool, 0, rows, group_size=64, bits=8, left_padding=pads
            )
            db = BatchQuantizedKVCache(list(pads), group_size=64, bits=8)

            # Prefill S=40 (larger than all pads).
            q_p, k_p, v_p = _rand_qkv(3, 4, 2, 40, 40, head_dim, seed=530)
            vk, vv = pb.update_and_fetch(k_p, v_p)
            dk, dv = db.update_and_fetch(k_p, v_p)
            assert isinstance(vk, PagedKVView)
            assert [int(r.offset) for r in pb.rows] == [40, 28, 16]

            # Decode steps (qL=1 and qL=3 -> 6-stream sdpa_decode_gqa_pool!).
            for q_len in (1, 3):
                q, ks, vs = _rand_qkv(3, 4, 2, q_len, q_len, head_dim, seed=531 + q_len)
                pb.update_and_fetch(ks, vs)
                dks, dvs = db.update_and_fetch(ks, vs)
                scale = head_dim**-0.5
                mask_p = "causal" if q_len > 1 else None
                out_p = paged_attention(q, pb, scale, mask=mask_p)
                # Reference per-row attention over dense BatchQuantizedKVCache.
                fk_d = mx.dequantize(*dks, group_size=64, bits=8)
                fv_d = mx.dequantize(*dvs, group_size=64, bits=8)
                for b_i in range(3):
                    lp_i = int(db.left_padding[b_i].item())
                    out_bi = mx.fast.scaled_dot_product_attention(
                        q[b_i : b_i + 1],
                        fk_d[b_i : b_i + 1, :, lp_i : db._idx, :],
                        fv_d[b_i : b_i + 1, :, lp_i : db._idx, :],
                        scale=scale,
                        mask=mask_p,
                    )
                    assert _max_abs_diff(out_p[b_i : b_i + 1], out_bi) < 3e-3

            # Filter to rows [0, 2] (row 1's lease must release + audit fill).
            pb.filter([0, 2])
            db.filter([0, 2])
            pool.drain()
            assert pb.batch_size == 2

            # Extend with a 1-row dense BatchQuantizedKVCache via ingest.
            db_new = BatchQuantizedKVCache([0], group_size=64, bits=8)
            k_n, v_n = _rand_kv(1, 2, 20, head_dim, seed=540)
            db_new.update_and_fetch(k_n, v_n)
            ingested = ingest_dense_stack_for_paged_batch([pb], [db_new])
            assert ingested is not None
            assert isinstance(ingested[0], PagedBatchQuantizedKVCache)
            pb.extend(ingested[0])
            db.extend(db_new)
            assert pb.batch_size == 3

            # Decode one more step after extend and verify parity across all 3 rows.
            q_e, k_e, v_e = _rand_qkv(3, 4, 2, 1, 1, head_dim, seed=541)
            pb.update_and_fetch(k_e, v_e)
            dks_e, dvs_e = db.update_and_fetch(k_e, v_e)
            out_e = paged_attention(q_e, pb, head_dim**-0.5, mask=None)
            fk_e = mx.dequantize(*dks_e, group_size=64, bits=8)
            fv_e = mx.dequantize(*dvs_e, group_size=64, bits=8)
            for b_i in range(3):
                lp_i = int(db.left_padding[b_i].item())
                ref_bi = mx.fast.scaled_dot_product_attention(
                    q_e[b_i : b_i + 1],
                    fk_e[b_i : b_i + 1, :, lp_i : db._idx, :],
                    fv_e[b_i : b_i + 1, :, lp_i : db._idx, :],
                    scale=head_dim**-0.5,
                    mask=None,
                )
                assert _max_abs_diff(out_e[b_i : b_i + 1], ref_bi) < 3e-3

            # Direct-replay / moved-base test on row 0 (force move to new slot).
            r0 = pb.row_cache(0)
            before_pages = list(r0.lease.pages)
            pool.ensure_capacity(r0.lease, r0.offset + 1, force_move=True)
            assert r0.lease.pages != before_pages
            k_m, v_m = _rand_kv(1, 2, 1, head_dim, seed=542)
            r0.update_and_fetch(k_m, v_m)
            mx.eval(*r0.pool_eval_arrays())
            assert r0.offset == 46

            release_prompt_cache([pb])
            pool.drain()
            assert pool.live_page_count() == 0
            assert pool.pool_unclosed_leases == 0
        finally:
            pool.close()

    def test_mixed_quant_and_held_fp16_oom_fallback_and_trim_audit(self, monkeypatch):
        monkeypatch.setenv("GMLX_KV_PAGED_AUDIT", "1")
        # Tiny budget so growth past 1 page triggers OOM dense fallback across
        # both a 6-stream quantized layer and a 2-stream held-fp16 sibling.
        pool = _make_uniform_pool(
            num_layers=2,
            bits=8,
            group_size=64,
            page_size=128,
            context_length=512,
            budget_bytes=48_000,
        )
        try:
            lease = pool.create_lease()
            c0 = PagedQuantizedKVCache.create(pool, lease, 0, group_size=64, bits=8)
            c1 = PagedKVCache.create(pool, lease, 1)
            d0 = QuantizedKVCache(group_size=64, bits=8)
            d1 = KVCache()

            k_a, v_a = _rand_kv(1, 2, 64, 64, seed=550)
            c0.update_and_fetch(k_a, v_a)
            c1.update_and_fetch(k_a, v_a)
            d0.update_and_fetch(k_a, v_a)
            d1.update_and_fetch(k_a, v_a)

            # Trim + commit with audit=1 while paged.
            assert c0.trim(16) == 16
            assert c1.trim(16) == 16
            d0.trim(16)
            d1.trim(16)
            commit_prompt_cache([c0, c1])
            assert c0.offset == 48 and c1.offset == 48

            # Force OOM on extent growth past Extent 0 by failing further extent
            # allocations (matching a real Metal allocation failure).
            ext0_pages = pool._extents[0].num_pages
            monkeypatch.setattr(pool, "_allocate_extent", lambda *a, **kw: None)
            k_big, v_big = _rand_kv(1, 2, ext0_pages * 128 + 32, 64, seed=551)
            pk0, pv0 = c0.update_and_fetch(k_big, v_big)
            pk1, pv1 = c1.update_and_fetch(k_big, v_big)
            dk0, dv0 = d0.update_and_fetch(k_big, v_big)
            dk1, dv1 = d1.update_and_fetch(k_big, v_big)

            assert c0._dense_fallback is True
            assert c1._dense_fallback is True
            # Immutable class-level identity preserved even in dense fallback!
            assert c0.is_paged is True and c0.is_paged_quant is True
            assert c1.is_paged is True
            for a, b in zip(pk0, dk0):
                assert _max_abs_diff(a, b) == 0.0
            assert _max_abs_diff(pk1, dk1) == 0.0
            assert _max_abs_diff(pv1, dv1) == 0.0

            release_prompt_cache([c0, c1])
            pool.drain()
            assert pool.live_page_count() == 0
            assert pool.pool_unclosed_leases == 0
        finally:
            pool.close()

    def test_mixed_dense_and_paged_quant_prefix_merge_detaches_slabs(self, monkeypatch):
        monkeypatch.setenv("GMLX_KV_PAGED_AUDIT", "1")
        pool = _make_uniform_pool(num_layers=1, bits=8, group_size=64, page_size=128)
        try:
            k0, v0 = _rand_kv(1, 2, 32, 64, seed=560)
            k1, v1 = _rand_kv(1, 2, 48, 64, seed=561)
            d_row = QuantizedKVCache(group_size=64, bits=8)
            d_row.update_and_fetch(k0, v0)

            ls = pool.create_lease()
            p_row = PagedQuantizedKVCache.create(pool, ls, 0, group_size=64, bits=8)
            p_row.update_and_fetch(k1, v1)
            mx.eval(*p_row.pool_eval_arrays())

            # Row 0 is dense QuantizedKVCache -> routes through QuantizedKVCache.prefix_cache_merge.
            merged = d_row.prefix_cache_merge([d_row, p_row], [32, 48])
            assert isinstance(merged, BatchQuantizedKVCache)
            # Immediately release + audit NaN-fill source paged row.
            release_prompt_cache([p_row])
            pool.drain()
            assert pool.live_page_count() == 0
            # Merged batch must have zero NaNs and exact values.
            mx.eval(*merged.keys, *merged.values)
            fk = mx.dequantize(*merged.keys, group_size=64, bits=8)
            assert not bool(mx.any(mx.isnan(fk)).item())
            assert _max_abs_diff(fk[1:2, :, :48, :], mx.dequantize(
                *mx.quantize(k1, group_size=64, bits=8), group_size=64, bits=8
            )) == 0.0
        finally:
            pool.close()


class TestPagedUniformQuantPromptCaches:
    def test_block_tier_exact_tier_l0_and_disk_roundtrip(
        self, tmp_path: Path, monkeypatch
    ):
        _need_batch_ops()
        monkeypatch.setenv("GMLX_KV_PAGED_AUDIT", "1")
        from gmlx._vendor.mlx_vlm import apc as _apc
        from gmlx.cache.apc_blocks import join_blocks
        from gmlx.cache.apc_manager import GmlxAPCManager
        from gmlx.cache.prefix_cache import SpecPrefixCache

        disk = _apc.DiskBlockStore(tmp_path / "kv8_disk", namespace="kv8", num_workers=1)
        mgr = GmlxAPCManager(num_blocks=64, block_size=16, disk=disk)
        mgr._disk_min_free_ram_bytes = 0
        mgr.exact_cache_min_tokens = 16
        # 3 layers: layers 0 and 1 quantized (8-bit g64), layer 2 held fp16.
        pool = _make_uniform_pool(num_layers=3, bits=8, group_size=64, page_size=128)
        mgr.kv_pool = pool
        qcfg = {"bits": 8, "group_size": 64}
        try:
            ls = pool.create_lease()
            stack = [
                PagedQuantizedKVCache.create(pool, ls, 0, group_size=64, bits=8),
                PagedQuantizedKVCache.create(pool, ls, 1, group_size=64, bits=8),
                PagedKVCache.create(pool, ls, 2),
            ]
            ks, vs = [], []
            for li in range(3):
                kl, vl = _rand_kv(1, 2, 144, 64, seed=570 + li)
                ks.append(kl)
                vs.append(vl)
                stack[li].update_and_fetch(kl, vl)
            mx.eval(*(a for c in stack for a in c.pool_eval_arrays()))

            ids = list(range(100, 244))
            # 1) Block-tier zero-copy harvest + disk dequant write.
            blks = _apc.harvest_blocks_from_batch_cache(
                mgr, stack, ids, batch_idx=0
            )
            assert len(blks) == 144 // 16
            assert all(getattr(b.kv_handle(), "is_paged", False) for b in blks)
            disk.flush()

            # Zero-copy block restore into PagedQuantizedKVCache + held-fp16 PagedKVCache.
            warm = _apc.make_warm_kv_cache(blks, kv_quant_config=qcfg, kv_pool=pool)
            assert isinstance(warm[0], PagedQuantizedKVCache)
            assert isinstance(warm[1], PagedQuantizedKVCache)
            assert isinstance(warm[2], PagedKVCache)
            k_s, v_s = _rand_kv(1, 2, 4, 64, seed=579)
            for li in range(3):
                warm[li].update_and_fetch(k_s, v_s)
            assert warm[0].offset == 148 and warm[2].offset == 148
            # join_blocks dequantizes 6-stream paged handles cleanly to float K/V.
            joined = join_blocks(blks)
            assert len(joined) == 3
            assert all(isinstance(k_j, mx.array) for k_j, _ in joined)
            assert _max_abs_diff(joined[2][0], ks[2]) == 0.0
            mgr.release(blks)
            release_prompt_cache(warm)

            # 2) Disk block restore re-quantizes directly into PagePool!
            mgr.clear()
            warm_d, ml_d = mgr.lookup_prefix_disk_cache(ids + [999])
            assert warm_d is not None and ml_d == 144
            assert isinstance(warm_d[0], PagedQuantizedKVCache)
            assert isinstance(warm_d[1], PagedQuantizedKVCache)
            assert isinstance(warm_d[2], PagedKVCache)
            assert _max_abs_diff(warm_d[2].keys, ks[2]) == 0.0
            release_prompt_cache(warm_d)

            # 3) Exact-tier zero-copy LayerPageSpan(bits=8) + disk persistence.
            assert mgr.store_exact_cache(ids, stack, retire=False) is True
            disk.flush()
            warm_ex, ml_ex = mgr.lookup_exact_cache(ids + [999])
            assert warm_ex is not None and ml_ex == 144
            assert isinstance(warm_ex[0], PagedQuantizedKVCache)
            assert isinstance(warm_ex[2], PagedKVCache)
            assert warm_ex[0].bits == 8 and warm_ex[0].group_size == 64
            release_prompt_cache(warm_ex)

            # Clear RAM -> disk exact reload restores QuantizedKVCache + KVCache!
            mgr.clear()
            warm_ex_d, ml_ex_d = mgr.lookup_exact_cache(ids + [999])
            assert warm_ex_d is not None and ml_ex_d == 144
            assert isinstance(warm_ex_d[0], QuantizedKVCache)
            assert isinstance(warm_ex_d[2], KVCache)
            release_prompt_cache(warm_ex_d)

            # 4) L0 SpecPrefixCache span store + restore into paged and dense.
            l0 = SpecPrefixCache(max_entries=2, min_prefix=16)
            hid = mx.zeros((1, 1, 16), dtype=mx.float16)
            l0.store(mx.array(ids, dtype=mx.int32), stack, hid)
            hit = l0.lookup(mx.array(ids + [999], dtype=mx.int32), pin=True)
            assert hit is not None and hit[0] == 144
            try:
                ls_r = pool.create_lease()
                dst_p = [
                    PagedQuantizedKVCache.create(pool, ls_r, 0, group_size=64, bits=8),
                    PagedQuantizedKVCache.create(pool, ls_r, 1, group_size=64, bits=8),
                    PagedKVCache.create(pool, ls_r, 2),
                ]
                l0.restore(hit[1], dst_p)
                assert dst_p[0].offset == 144 and dst_p[2].offset == 144
                release_prompt_cache(dst_p)

                dst_d = [
                    QuantizedKVCache(group_size=64, bits=8),
                    QuantizedKVCache(group_size=64, bits=8),
                    KVCache(),
                ]
                l0.restore(hit[1], dst_d)
                assert dst_d[0].offset == 144 and dst_d[2].offset == 144
            finally:
                hit[1].unpin()
            l0.clear()

            release_prompt_cache(stack)
            mgr.clear()
            pool.drain()
            assert pool.live_page_count() == 0
            assert pool.pool_unclosed_leases == 0
        finally:
            disk.close()
            pool.close()


class TestPagedKVarNParityAndLifecycle:
    @pytest.mark.parametrize(
        "k_bits,v_bits,tail,head_dim",
        [
            (6, 6, 128, 128),
            (4, 6, 0, 128),
            (8, 4, 256, 256),
        ],
    )
    def test_single_run_and_split_run_kvarn_parity(
        self, k_bits: int, v_bits: int, tail: int, head_dim: int
    ):
        _need_kvarn_pool_ops()
        pool = _make_kvarn_pool(
            num_layers=1,
            k_bits=k_bits,
            v_bits=v_bits,
            tail_tokens=tail,
            page_size=128,
        )
        try:
            lease = pool.create_lease()
            pc = PagedKVarNKVCache.create(
                pool, lease, 0, k_bits=k_bits, v_bits=v_bits, tail_tokens=tail
            )
            dc = KVarNKVCache(k_bits=k_bits, v_bits=v_bits, tail_tokens=tail)
            scale = head_dim**-0.5

            # Stage-only (< 256 tokens, 0 sealed records -> lease stays unadmitted!).
            k0, v0 = _rand_kv(1, 2, 180, head_dim, seed=601 + k_bits)
            pc.update_and_fetch(k0, v0)
            dc.update_and_fetch(k0, v0)
            assert pc.n_sealed == 0 and not lease.admitted
            q0, _, _ = _rand_qkv(1, 4, 2, 1, 1, head_dim, seed=602)
            assert _max_abs_diff(
                kvarn_attention(q0, pc, scale, None),
                kvarn_attention(q0, dc, scale, None),
            ) < 2e-3

            # Cross 2 seal boundaries -> 180 + 260 = 440 tokens (2 sealed groups).
            k1, v1 = _rand_kv(1, 2, 260, head_dim, seed=603 + v_bits)
            pc.update_and_fetch(k1, v1)
            dc.update_and_fetch(k1, v1)
            assert pc.n_sealed == dc.n_sealed == 2
            assert lease.admitted and lease.single_run

            # Single-run decode (qL=1..4) and verify (qL=6) parity.
            for q_len in (1, 3, 6):
                q, ks, vs = _rand_qkv(1, 4, 2, q_len, q_len, head_dim, seed=610 + q_len)
                pc.update_and_fetch(ks, vs)
                dc.update_and_fetch(ks, vs)
                mask = "causal" if q_len > 1 else None
                out_p = kvarn_attention(q, pc, scale, mask)
                out_d = kvarn_attention(q, dc, scale, mask)
                assert _max_abs_diff(out_p, out_d) < 3e-3

            # Force split-run so kvarn_sdpa routes to sdpa_*_kvarn_pool!
            lease.single_run = False
            lease.extent_id = -1
            for q_len in (1, 4, 6):
                q, ks, vs = _rand_qkv(1, 4, 2, q_len, q_len, head_dim, seed=620 + q_len)
                pc.update_and_fetch(ks, vs)
                dc.update_and_fetch(ks, vs)
                mask = "causal" if q_len > 1 else None
                out_p = kvarn_attention(q, pc, scale, mask)
                out_d = kvarn_attention(q, dc, scale, mask)
                assert _max_abs_diff(out_p, out_d) < 3e-3

            release_prompt_cache([pc])
            pool.drain()
            assert pool.live_page_count() == 0
            assert pool.pool_unclosed_leases == 0
        finally:
            pool.close()

    def test_batched_kvarn_unequal_lengths_trim_filter_extend_and_audit(
        self, monkeypatch
    ):
        _need_kvarn_pool_ops()
        monkeypatch.setenv("GMLX_KV_PAGED_AUDIT", "1")
        head_dim = 128
        scale = head_dim**-0.5
        pool = _make_kvarn_pool(num_layers=1, k_bits=6, v_bits=4, tail_tokens=128)
        try:
            # 3 rows with unequal lengths: row 0 = 420 (2 sealed), row 1 = 300 (1 sealed),
            # row 2 = 160 (0 sealed -> unadmitted trow=0!).
            lens = [420, 300, 160]
            p_rows = []
            d_rows = []
            for bi, ln in enumerate(lens):
                ls = pool.create_lease()
                pr = PagedKVarNKVCache.create(
                    pool, ls, 0, k_bits=6, v_bits=4, tail_tokens=128
                )
                dr = KVarNKVCache(k_bits=6, v_bits=4, tail_tokens=128)
                kb, vb = _rand_kv(1, 2, ln, head_dim, seed=630 + bi)
                pr.update_and_fetch(kb, vb)
                dr.update_and_fetch(kb, vb)
                p_rows.append(pr)
                d_rows.append(dr)

            pb = PagedBatchKVarNKVCache.merge(p_rows)
            # Build dense BatchKVarNKVCache with the same unshifted physical
            # row starts ([0, 0, 0]) via merge+extend so BatchKVarNKVCache.merge
            # does not left-pad and re-quantize shorter rows at shifted boundaries.
            db = BatchKVarNKVCache.merge([d_rows[0]])
            db.extend(BatchKVarNKVCache.merge([d_rows[1]]))
            db.extend(BatchKVarNKVCache.merge([d_rows[2]]))
            assert isinstance(pb, PagedBatchKVarNKVCache)
            assert pb.ends == lens
            assert pb.starts == db.starts == [0, 0, 0]
            assert pb.leases[2].admitted is False

            # Decode (qL=1, 3) and verify (qL=5) parity across all 3 rows!
            for q_len in (1, 3, 5):
                q, ks, vs = _rand_qkv(3, 4, 2, q_len, q_len, head_dim, seed=640 + q_len)
                pb.update_and_fetch(ks, vs)
                db.update_and_fetch(ks, vs)
                mask = "causal" if q_len > 1 else None
                out_p = kvarn_attention(q, pb, scale, mask)
                out_d = kvarn_attention(q, db, scale, mask)
                assert _max_abs_diff(out_p, out_d) < 3e-3

            # Ragged speculative rollback via prepare+finalize (crossing seal boundary on row 0!).
            pb.prepare(right_padding=[50, 4, 2])
            pb.finalize()
            db.prepare(right_padding=[50, 4, 2])
            db.finalize()
            commit_prompt_cache([pb])
            assert pb.ends == db.ends
            q_r, k_r, v_r = _rand_qkv(3, 4, 2, 1, 1, head_dim, seed=649)
            pb.update_and_fetch(k_r, v_r)
            db.update_and_fetch(k_r, v_r)
            assert _max_abs_diff(
                kvarn_attention(q_r, pb, scale, None),
                kvarn_attention(q_r, db, scale, None),
            ) < 3e-3

            # kvarn_batch_row helper works on PagedBatchKVarNKVCache (1-row identity & PagedKVarNKVCache lift).
            r0_view = pb.row_cache(0)
            one_row = kvarn_batch_row(pb, r0_view)
            assert isinstance(one_row, PagedBatchKVarNKVCache)
            assert one_row.batch_size == 1 and one_row.leases == [pb.leases[0]]
            assert kvarn_batch_row(pb, one_row) is one_row
            one_row.leases = []  # lease stays owned by pb

            # Filter drops row 1 (its lease releases + audit fills).
            pb.filter([0, 2])
            db.filter([0, 2])
            pool.drain()
            assert pb.batch_size == 2

            # Ingest dense KVarNKVCache and extend!
            d_join = KVarNKVCache(k_bits=6, v_bits=4, tail_tokens=128)
            kj, vj = _rand_kv(1, 2, 310, head_dim, seed=650)
            d_join.update_and_fetch(kj, vj)
            ing = ingest_dense_stack_for_paged_batch([pb], [d_join])
            assert ing is not None and isinstance(ing[0], PagedBatchKVarNKVCache)
            pb.extend(ing[0])
            db.extend(BatchKVarNKVCache.merge([d_join]))
            assert pb.batch_size == 3
            q_j, k_j, v_j = _rand_qkv(3, 4, 2, 1, 1, head_dim, seed=651)
            pb.update_and_fetch(k_j, v_j)
            db.update_and_fetch(k_j, v_j)
            assert _max_abs_diff(
                kvarn_attention(q_j, pb, scale, None),
                kvarn_attention(q_j, db, scale, None),
            ) < 3e-3

            release_prompt_cache([pb])
            pool.drain()
            assert pool.live_page_count() == 0
            assert pool.pool_unclosed_leases == 0
        finally:
            pool.close()

    def test_kvarn_trim_across_seal_boundary_oom_fallback_and_side_accounting(
        self, monkeypatch
    ):
        _need_kvarn_pool_ops()
        from gmlx.memory.policy import _non_paged_cache_nbytes

        monkeypatch.setenv("GMLX_KV_PAGED_AUDIT", "1")
        # 4-tier trim crossing seal boundary + memory accounting.
        pool = _make_kvarn_pool(num_layers=1, k_bits=6, v_bits=6, tail_tokens=128)
        try:
            ls = pool.create_lease()
            pc = PagedKVarNKVCache.create(pool, ls, 0, k_bits=6, v_bits=6, tail_tokens=128)
            dc = KVarNKVCache(k_bits=6, v_bits=6, tail_tokens=128)
            k0, v0 = _rand_kv(1, 2, 400, 128, seed=660)
            pc.update_and_fetch(k0, v0)
            dc.update_and_fetch(k0, v0)
            assert pc.n_sealed == 2

            # _non_paged_cache_nbytes counts fixed fp16 side buffers (not slabs!).
            side_b = pc.side_nbytes
            assert side_b > 0
            assert _non_paged_cache_nbytes([pc]) == float(side_b)
            assert pc.nbytes > side_b

            # Trim 60 tokens (crosses back from 2 sealed groups to 1 sealed group!).
            assert pc.trim(60) == 60
            assert dc.trim(60) == 60
            assert pc.n_sealed == dc.n_sealed == 1
            commit_prompt_cache([pc])
            # Re-append under prepare_paged_capacity + paged_no_grow.
            prepare_paged_capacity([pc], 16)
            with paged_no_grow([pc]):
                q1, k1, v1 = _rand_qkv(1, 4, 2, 16, 16, 128, seed=661)
                pc.update_and_fetch(k1, v1)
                dc.update_and_fetch(k1, v1)
            assert _max_abs_diff(
                kvarn_attention(q1, pc, 128**-0.5, "causal"),
                kvarn_attention(q1, dc, 128**-0.5, "causal"),
            ) < 3e-3
            release_prompt_cache([pc])
            pool.drain()
            assert pool.live_page_count() == 0
        finally:
            pool.close()

        # Failed extent allocation triggers mid-ingest OOM dense fallback cleanly.
        tiny_pool = _make_kvarn_pool(
            num_layers=1, k_bits=6, v_bits=6, tail_tokens=128
        )
        try:
            monkeypatch.setattr(tiny_pool, "_allocate_extent", lambda *a, **kw: None)
            ls_t = tiny_pool.create_lease()
            pc_t = PagedKVarNKVCache.create(
                tiny_pool, ls_t, 0, k_bits=6, v_bits=6, tail_tokens=128
            )
            dc_t = KVarNKVCache(k_bits=6, v_bits=6, tail_tokens=128)
            k_big, v_big = _rand_kv(1, 2, 420, 128, seed=665)
            pc_t.update_and_fetch(k_big, v_big)
            dc_t.update_and_fetch(k_big, v_big)
            assert pc_t._dense_fallback is True
            assert pc_t.is_paged is True and pc_t.is_paged_kvarn is True
            assert _non_paged_cache_nbytes([pc_t]) == float(pc_t.nbytes)
            q_t, k_s, v_s = _rand_qkv(1, 4, 2, 1, 1, 128, seed=666)
            pc_t.update_and_fetch(k_s, v_s)
            dc_t.update_and_fetch(k_s, v_s)
            assert _max_abs_diff(
                kvarn_attention(q_t, pc_t, 128**-0.5, None),
                kvarn_attention(q_t, dc_t, 128**-0.5, None),
            ) < 2e-3
            release_prompt_cache([pc_t])
            tiny_pool.drain()
            assert tiny_pool.live_page_count() == 0
            assert tiny_pool.pool_unclosed_leases == 0
        finally:
            tiny_pool.close()


class TestPagedKVarNPromptCachesAndServe:
    def test_exact_ckpt_l0_and_disk_wire_compat_roundtrip(
        self, tmp_path: Path, monkeypatch
    ):
        _need_kvarn_pool_ops()
        monkeypatch.setenv("GMLX_KV_PAGED_AUDIT", "1")
        from gmlx._vendor.mlx_vlm import apc as _apc
        from gmlx.cache.apc_manager import GmlxAPCManager
        from gmlx.cache.kvarn_apc import install_kvarn_apc
        from gmlx.cache.prefix_cache import SpecPrefixCache
        from gmlx.cache.snapshot import (
            _ckpt_disk_lookup,
            ckpt_layout,
            ckpt_lookup,
            ckpt_store,
        )

        install_kvarn_apc()
        disk = _apc.DiskBlockStore(
            tmp_path / "kvarn_disk", namespace="kvarn_paged", num_workers=1
        )
        mgr = GmlxAPCManager(num_blocks=64, block_size=16, disk=disk)
        mgr._disk_min_free_ram_bytes = 0
        mgr.exact_cache_min_tokens = 16

        dp = PagePool(
            num_layers=1,
            page_size=128,
            context_length=2048,
            budget_bytes=32 * 1024 * 1024,
            pool_kind="dense",
        )
        kp = _make_kvarn_pool(num_layers=2, k_bits=6, v_bits=6, tail_tokens=128)
        dp.kvarn_pool = kp
        dp.attach_budget_peer(kp)
        mgr.kv_pool = dp
        try:
            # 1) Exact-tier store (KVarNPageSpan + LayerPageSpan) + disk kind="kq_kvarn".
            kl = kp.create_lease()
            dl = dp.create_lease()
            c0 = PagedKVarNKVCache.create(kp, kl, 0, k_bits=6, v_bits=6, tail_tokens=128)
            c1 = PagedKVarNKVCache.create(kp, kl, 1, k_bits=6, v_bits=6, tail_tokens=128)
            c2 = PagedKVCache.create(dp, dl, 0)
            k_in, v_in = _rand_kv(1, 2, 416, 128, seed=670)
            c0.update_and_fetch(k_in, v_in)
            c1.update_and_fetch(k_in, v_in)
            c2.update_and_fetch(k_in, v_in)
            mx.eval(*(a for c in (c0, c1, c2) for a in c.pool_eval_arrays()))
            stack = [c0, c1, c2]
            ids = list(range(10, 426))

            assert mgr.store_exact_cache(ids, stack, retire=False) is True
            disk.flush()
            # stats_snapshot exposes both kv_pool and kvarn_kv_pool.
            stats = mgr.stats_snapshot()
            assert "kv_pool" in stats and "kvarn_kv_pool" in stats
            # Memory accounting: governor_bytes / reclaimable_bytes count exact
            # trimmed side_nbytes of KVarNPageSpans while excluding pool slabs.
            from gmlx.cache.page_pool import KVarNPageSpan

            stored_entry = next(iter(mgr._exact_cache.values()))
            exp_side = sum(
                c.side_nbytes
                for c in stored_entry.prompt_cache
                if isinstance(c, KVarNPageSpan)
            )
            assert exp_side > 0
            assert exp_side <= c0.side_nbytes + c1.side_nbytes
            assert mgr.governor_bytes() == exp_side
            assert mgr.reclaimable_bytes() == exp_side

            # Zero-copy RAM exact lookup restores PagedKVarNKVCache + PagedKVCache.
            warm, ml = mgr.lookup_exact_cache(ids + [999])
            assert warm is not None and ml == 416
            assert isinstance(warm[0], PagedKVarNKVCache)
            assert isinstance(warm[1], PagedKVarNKVCache)
            assert isinstance(warm[2], PagedKVCache)
            assert warm[0].lease is warm[1].lease
            q1, k1, v1 = _rand_qkv(1, 4, 2, 1, 1, 128, seed=671)
            warm[0].update_and_fetch(k1, v1)
            c0_copy = c0._detached_dense_copy()
            c0_copy.update_and_fetch(k1, v1)
            assert _max_abs_diff(
                kvarn_attention(q1, warm[0], 128**-0.5, None),
                kvarn_attention(q1, c0_copy, 128**-0.5, None),
            ) < 2e-3
            release_prompt_cache(warm)

            # Evicting exact entry frees non-paged side_nbytes immediately.
            freed_os = mgr.evict_exact_bytes(exp_side, include_paged=False)
            assert freed_os >= exp_side

            # Disk exact reload is wire-compatible with dense KVarNKVCache!
            warm_disk, ml_disk = mgr.lookup_exact_cache(ids + [999])
            assert warm_disk is not None and ml_disk == 416
            assert type(warm_disk[0]) is KVarNKVCache
            assert type(warm_disk[1]) is KVarNKVCache
            assert type(warm_disk[2]) is KVCache
            release_prompt_cache(warm_disk)
            mgr.clear()

            # 2) Hybrid ckpt tier ([PagedKVarNKVCache, ArraysCache, PagedKVCache]).
            arr = ArraysCache(size=1)
            arr.cache[0] = mx.full((1, 4), 3.0, dtype=mx.float16)
            mx.eval(arr.cache[0])
            h_stack = [c0, arr, c2]
            h_layout = tuple(ckpt_layout(h_stack, 16) or ())
            assert len(h_layout) == 3 and h_layout[0].startswith("kvarn:6:6:128")
            assert ckpt_store(mgr, ids, h_stack, skeleton_disk=True, kind="retire") == 416
            disk.flush()

            # RAM ckpt lookup restores PagedKVarNKVCache + ArraysCache + PagedKVCache.
            w_ck, ml_ck = ckpt_lookup(mgr, ids + [777], layout=h_layout)
            assert w_ck is not None and ml_ck == 416
            assert isinstance(w_ck[0], PagedKVarNKVCache)
            assert isinstance(w_ck[1], ArraysCache)
            assert isinstance(w_ck[2], PagedKVCache)
            release_prompt_cache(w_ck)

            # Post-restart disk skeleton lookup restores back into paged pools!
            mgr.clear()
            w_dk, ml_dk = _ckpt_disk_lookup(
                mgr, ids + [777], extra_hash=0, min_prefix_tokens=0, layout=h_layout
            )
            assert w_dk is not None and ml_dk == 416
            assert isinstance(w_dk[0], PagedKVarNKVCache)
            assert isinstance(w_dk[2], PagedKVCache)
            release_prompt_cache(w_dk)

            # 3) L0 SpecPrefixCache with KVarNPageSpan + cross-restore.
            l0 = SpecPrefixCache(max_entries=2, min_prefix=16)
            hid = mx.zeros((1, 1, 16), dtype=mx.float16)
            l0.store(mx.array(ids, dtype=mx.int32), stack, hid)
            assert l0.governor_bytes() >= exp_side
            hit = l0.lookup(mx.array(ids + [999], dtype=mx.int32), pin=True)
            assert hit is not None and hit[0] == 416
            try:
                kl_r = kp.create_lease()
                dl_r = dp.create_lease()
                dst_p = [
                    PagedKVarNKVCache.create(kp, kl_r, 0, k_bits=6, v_bits=6, tail_tokens=128),
                    PagedKVarNKVCache.create(kp, kl_r, 1, k_bits=6, v_bits=6, tail_tokens=128),
                    PagedKVCache.create(dp, dl_r, 0),
                ]
                l0.restore(hit[1], dst_p)
                assert dst_p[0].offset == 416 and dst_p[0].n_sealed == 2
                release_prompt_cache(dst_p)

                dst_d = [
                    KVarNKVCache(k_bits=6, v_bits=6, tail_tokens=128),
                    KVarNKVCache(k_bits=6, v_bits=6, tail_tokens=128),
                    KVCache(),
                ]
                l0.restore(hit[1], dst_d)
                assert dst_d[0].offset == 416 and dst_d[0].n_sealed == 2
            finally:
                hit[1].unpin()
            l0.clear()

            release_prompt_cache(stack)
            mgr.clear()
            dp.drain()
            kp.drain()
            assert dp.live_page_count() == 0 and kp.live_page_count() == 0
            assert dp.pool_unclosed_leases == 0 and kp.pool_unclosed_leases == 0
        finally:
            disk.close()
            dp.close()

    def test_serve_and_spec_wiring_for_kv8(self):
        from gmlx._vendor.mlx_vlm import apc_adapters as _adapters
        from gmlx._vendor.mlx_vlm.generate import ar as _ar
        from gmlx._vendor.mlx_vlm.speculative import utils as _su
        from gmlx.spec.kv_quant import install_spec_kv_quant, lift_single_cache

        install_spec_kv_quant()

        # Capability resolution: paged uniform quant is PAGEABLE / block-eligible.
        qp = _make_uniform_pool(num_layers=2, bits=8, group_size=64)
        try:
            ql = qp.create_lease()
            pq = PagedQuantizedKVCache.create(qp, ql, 0, group_size=64, bits=8)
            pbq = PagedBatchQuantizedKVCache(qp, 0, [pq], group_size=64, bits=8)
            assert _adapters.resolve_capability(pq) == _adapters.Capability.PAGEABLE
            assert _adapters.resolve_capability(pbq) == _adapters.Capability.PAGEABLE
            assert _adapters.apc_block_eligible(pq) is True
            assert _adapters.apc_block_eligible(pbq) is True
            k_q, v_q = _rand_kv(1, 2, 16, 64, seed=680)
            pq.update_and_fetch(k_q, v_q)
            lifted_q = lift_single_cache(pq)
            assert type(lifted_q) is BatchKVCache and int(lifted_q.offset[0].item()) == 16
            release_prompt_cache([pq])
            qp.drain()
            assert qp.pool_unclosed_leases == 0
        finally:
            qp.close()

        # Speculative cache construction:
        # B=1 uniform kv8 -> PagedQuantizedKVCache; B>1 uniform MTP -> dense fp16 BatchKVCache.
        lm_u = _make_stub_lm(num_layers=3, head_dim=128)
        pol_u = resolve_kv_quant_policy(
            lm_u.make_cache(),
            kv_bits=8,
            kv_group_size=64,
            scheme="uniform",
            mode="single",
            head_dim=128,
        )
        lm_u._gmlx_kv_policy = ServeKvPolicy(pol_u, pol_u)
        p_u = build_page_pool_for_model(
            lm_u, env={"GMLX_KV_PAGED": "kv8"}, context_length=1024
        )
        assert p_u is not None
        try:
            c_b1 = _su.make_speculative_prompt_cache(
                lm_u,
                draft_kind="mtp",
                batch_size=1,
                left_padding=[0],
                make_cache=lambda m, lp: _ar._make_cache(m, lp, kv_bits=8),
                kv_pool=p_u,
            )
            assert isinstance(c_b1[0], PagedQuantizedKVCache)
            assert isinstance(c_b1[1], PagedQuantizedKVCache)
            assert isinstance(c_b1[2], PagedKVCache)
            release_prompt_cache(c_b1)

            c_b2 = _su.make_speculative_prompt_cache(
                lm_u,
                draft_kind="mtp",
                batch_size=2,
                left_padding=[0, 4],
                make_cache=lambda m, lp: _ar._make_cache(m, lp, kv_bits=8),
                kv_pool=p_u,
            )
            assert all(type(c) is BatchKVCache for c in c_b2)
            p_u.drain()
            assert p_u.pool_unclosed_leases == 0
        finally:
            p_u.close()

    def test_serve_and_spec_wiring_for_kvarn(self):
        _need_kvarn_pool_ops()
        from gmlx._vendor.mlx_vlm import apc_adapters as _adapters
        from gmlx._vendor.mlx_vlm.generate import ar as _ar
        from gmlx._vendor.mlx_vlm.speculative import utils as _su
        from gmlx.cache.kvarn_apc import install_kvarn_apc
        from gmlx.cache.kvarn_serve import install_kvarn_serve
        from gmlx.spec.kv_quant import install_spec_kv_quant, lift_single_cache

        install_kvarn_serve()
        install_kvarn_apc()
        install_spec_kv_quant()

        # Capability resolution: paged kvarn is CHECKPOINT / non-block-eligible.
        kp = _make_kvarn_pool(num_layers=2, k_bits=6, v_bits=6, tail_tokens=128)
        try:
            kl = kp.create_lease()
            pk = PagedKVarNKVCache.create(kp, kl, 0, k_bits=6, v_bits=6, tail_tokens=128)
            pbk = PagedBatchKVarNKVCache(kp, 0, [kl], [0], k_bits=6, v_bits=6, tail_tokens=128)
            assert _adapters.resolve_capability(pk) == _adapters.Capability.CHECKPOINT
            assert _adapters.resolve_capability(pbk) == _adapters.Capability.CHECKPOINT
            assert _adapters.apc_block_eligible(pk) is False
            assert _adapters.apc_block_eligible(pbk) is False
            # lift_single_cache preserves paged KVarN zero-copy!
            lifted_k = lift_single_cache(pk)
            assert isinstance(lifted_k, PagedBatchKVarNKVCache)
            assert lifted_k.leases == [kl]
            release_prompt_cache([lifted_k])
            kp.drain()
            assert kp.pool_unclosed_leases == 0
        finally:
            kp.close()

        # B=1 & B>1 kvarn MTP -> PagedKVarNKVCache / PagedBatchKVarNKVCache!
        lm_k = _make_stub_lm(num_layers=3, head_dim=128)
        pol_k = resolve_kv_quant_policy(
            lm_k.make_cache(),
            kv_bits=6,
            value_bits=6,
            scheme="kvarn",
            tail_tokens=128,
            mode="single",
            head_dim=128,
        )
        lm_k._gmlx_kv_policy = ServeKvPolicy(pol_k, pol_k)
        p_k = build_page_pool_for_model(
            lm_k, env={"GMLX_KV_PAGED": "all"}, context_length=2048
        )
        assert p_k is not None
        try:
            ck_b1 = _su.make_speculative_prompt_cache(
                lm_k,
                draft_kind="mtp",
                batch_size=1,
                left_padding=[0],
                make_cache=lambda m, lp: _ar._make_cache(
                    m, lp, kv_quant_scheme="kvarn"
                ),
                kv_pool=p_k,
            )
            assert isinstance(ck_b1[0], PagedKVarNKVCache)
            assert isinstance(ck_b1[1], PagedKVarNKVCache)
            assert isinstance(ck_b1[2], PagedKVCache)
            release_prompt_cache(ck_b1)

            ck_b2 = _su.make_speculative_prompt_cache(
                lm_k,
                draft_kind="mtp",
                batch_size=2,
                left_padding=[0, 4],
                make_cache=lambda m, lp: _ar._make_cache(
                    m, lp, kv_quant_scheme="kvarn"
                ),
                kv_pool=p_k,
            )
            assert isinstance(ck_b2[0], PagedBatchKVarNKVCache)
            assert isinstance(ck_b2[1], PagedBatchKVarNKVCache)
            assert isinstance(ck_b2[2], PagedBatchKVCache)
            release_prompt_cache(ck_b2)
            for pl in iter_pools(p_k):
                pl.drain()
                assert pl.pool_unclosed_leases == 0
        finally:
            p_k.close()


class _TinyQuantAttn(nn.Module):
    reads_paged_kv = True

    def __init__(self, hidden: int = 256, n_heads: int = 2, head_dim: int = 128):
        super().__init__()
        self.n_heads = n_heads
        self.head_dim = head_dim
        self.scale = head_dim**-0.5
        self.q_proj = nn.Linear(hidden, n_heads * head_dim, bias=False)
        self.k_proj = nn.Linear(hidden, n_heads * head_dim, bias=False)
        self.v_proj = nn.Linear(hidden, n_heads * head_dim, bias=False)
        self.o_proj = nn.Linear(n_heads * head_dim, hidden, bias=False)

    def __call__(self, x: mx.array, mask=None, cache=None):
        b, seq_len, _ = x.shape
        q = self.q_proj(x).reshape(b, seq_len, self.n_heads, self.head_dim).transpose(0, 2, 1, 3)
        k = self.k_proj(x).reshape(b, seq_len, self.n_heads, self.head_dim).transpose(0, 2, 1, 3)
        v = self.v_proj(x).reshape(b, seq_len, self.n_heads, self.head_dim).transpose(0, 2, 1, 3)
        if cache is not None:
            k, v = cache.update_and_fetch(k, v)
        if getattr(cache, "kv_quant_scheme", None) == "kvarn":
            out = kvarn_attention(q, cache, self.scale, mask)
        elif isinstance(k, PagedKVView) or getattr(cache, "is_paged_quant", False):
            out = paged_attention(q, cache, self.scale, mask=mask)
        elif isinstance(k, tuple):
            fk = mx.dequantize(*k, group_size=cache.group_size, bits=cache.bits)
            fv = mx.dequantize(*v, group_size=cache.group_size, bits=cache.bits)
            out = mx.fast.scaled_dot_product_attention(
                q, fk, fv, scale=self.scale, mask=mask
            )
        else:
            out = mx.fast.scaled_dot_product_attention(
                q, k, v, scale=self.scale, mask=mask
            )
        return self.o_proj(out.transpose(0, 2, 1, 3).reshape(b, seq_len, -1))


class _TinyQuantLayer(nn.Module):
    def __init__(self, hidden: int = 256, n_heads: int = 2, head_dim: int = 128):
        super().__init__()
        self.self_attn = _TinyQuantAttn(hidden, n_heads, head_dim)
        self.norm = nn.RMSNorm(hidden)

    def __call__(self, x: mx.array, mask=None, cache=None):
        return x + self.self_attn(self.norm(x), mask=mask, cache=cache)


class _TinyQuantLM(nn.Module):
    def __init__(
        self,
        num_layers: int = 3,
        vocab: int = 64,
        hidden: int = 256,
        n_heads: int = 2,
        head_dim: int = 128,
    ):
        super().__init__()
        self.args = types.SimpleNamespace(
            model_type="tiny_quant_e2e",
            num_hidden_layers=num_layers,
            num_attention_heads=n_heads,
            num_key_value_heads=n_heads,
            hidden_size=hidden,
            head_dim=head_dim,
            max_position_embeddings=2048,
        )
        self.config = self.args
        self.embed_tokens = nn.Embedding(vocab, hidden)
        self.layers = [
            _TinyQuantLayer(hidden, n_heads, head_dim) for _ in range(num_layers)
        ]
        self.norm = nn.RMSNorm(hidden)
        self.lm_head = nn.Linear(hidden, vocab, bias=False)

    def make_cache(self):
        return [KVCache() for _ in self.layers]

    def get_input_embeddings(self, input_ids: mx.array, **kwargs):
        return self.embed_tokens(input_ids)

    def __call__(self, inputs: mx.array | None = None, cache=None, inputs_embeds=None, **kwargs):
        from gmlx._vendor.mlx_lm.models.base import create_attention_mask

        h = inputs_embeds if inputs_embeds is not None else self.embed_tokens(inputs)
        if cache is not None and len(cache) > 0:
            mask = create_attention_mask(h, cache[0])
        else:
            seq_len = int(h.shape[1])
            mask = "causal" if seq_len > 1 else None
        for i, layer in enumerate(self.layers):
            h = layer(h, mask=mask, cache=None if cache is None else cache[i])
        return self.lm_head(self.norm(h))


class _TinyQuantVLM:
    """Thin VLM-shaped wrapper exposing language_model + get_input_embeddings
    for BatchGenerator."""

    def __init__(self, lm: _TinyQuantLM):
        self.language_model = lm
        self.config = lm.config
        self.args = lm.args

    @property
    def _gmlx_kv_policy(self):
        return getattr(self.language_model, "_gmlx_kv_policy", None)

    @_gmlx_kv_policy.setter
    def _gmlx_kv_policy(self, val):
        self.language_model._gmlx_kv_policy = val

    def make_cache(self):
        return self.language_model.make_cache()

    def get_input_embeddings(self, input_ids: mx.array, **kwargs):
        return self.language_model.get_input_embeddings(input_ids, **kwargs)

    def __call__(self, inputs=None, cache=None, **kwargs):
        return self.language_model(inputs, cache=cache, **kwargs)


class TestPagedQuantBatchGeneratorEndToEnd:
    def _run_batch_gen(
        self,
        model: Any,
        prompts: list[list[int]],
        *,
        kv_bits: int | None = None,
        kv_quant_scheme: str = "uniform",
        kv_pool: PagePool | None = None,
        apc_manager=None,
        max_tokens: int = 6,
    ) -> list[list[int]]:
        from gmlx._vendor.mlx_vlm.generate.ar import BatchGenerator

        class _StopCrit:
            def __call__(self, tok):
                return int(tok) == 63

            def add_eos_token_ids(self, ids):
                pass

        dummy_tok = types.SimpleNamespace(
            eos_token_ids={63},
            eos_token_id=63,
            pad_token_id=0,
            stopping_criteria=_StopCrit(),
        )
        dummy_proc = types.SimpleNamespace(tokenizer=dummy_tok)
        pkw = [
            {
                "inputs_embeds": model.get_input_embeddings(
                    mx.array([p], dtype=mx.int32)
                ),
                "_apc_semantic_hash": 0,
            }
            for p in prompts
        ]
        gen = BatchGenerator(
            model=model,
            processor=dummy_proc,
            max_tokens=max_tokens,
            stop_tokens={63},
            sampler=lambda logits: mx.argmax(logits, axis=-1),
            prefill_step_size=128,
            kv_bits=kv_bits,
            kv_group_size=64,
            kv_quant_scheme=kv_quant_scheme,
            quantized_kv_start=0,
            apc_manager=apc_manager,
            kv_pool=kv_pool,
        )
        try:
            uids = gen.insert(
                prompts, [max_tokens] * len(prompts), prompt_kwargs=pkw
            )
            emitted: dict[int, list[int]] = {u: [] for u in uids}
            for _ in range(128):
                pr, gr = gen.next()
                for r in gr:
                    emitted[r.uid].append(int(r.token))
                if (
                    not pr
                    and not gr
                    and gen._prompt_batch is None
                    and not gen._generation_batch.uids
                    and not gen._unprocessed_sequences
                ):
                    break
            seqs = [emitted[u] for u in uids]
            assert all(len(s) > 0 for s in seqs), f"expected generated tokens, got {seqs}"
            return seqs
        finally:
            gen.close()

    def test_e2e_batch_generator_kv8_multi_turn_and_batched_parity(
        self, monkeypatch
    ):
        _need_batch_ops()
        monkeypatch.setenv("GMLX_KV_PAGED_AUDIT", "1")
        from gmlx.cache.apc_manager import GmlxAPCManager
        from gmlx.serve.patches.apc import install_apc_lone_harvest

        install_apc_lone_harvest()
        mx.random.seed(701)
        raw = _TinyQuantLM(num_layers=3, vocab=64, hidden=128, n_heads=2, head_dim=64)
        raw.set_dtype(mx.float16)
        mx.eval(raw.parameters())
        model = _TinyQuantVLM(raw)

        pol_s = resolve_kv_quant_policy(
            model.make_cache(),
            kv_bits=8,
            kv_group_size=64,
            scheme="uniform",
            mode="single",
            head_dim=64,
        )
        model._gmlx_kv_policy = ServeKvPolicy(pol_s, pol_s)

        shared = [((i * 7 + 3) % 60) + 1 for i in range(48)]
        p1 = shared + [10, 11, 12, 13]
        p2 = shared + [20, 21, 22, 23, 24, 25]

        # Dense baseline (GMLX_KV_PAGED off).
        ref_t1 = self._run_batch_gen(model, [p1], kv_bits=8)
        ref_b2 = self._run_batch_gen(model, [p1, p2], kv_bits=8)

        # Paged kv8 with APC block tier.
        mgr = GmlxAPCManager(num_blocks=64, block_size=16)
        pool = build_page_pool_for_model(
            model, apc_manager=mgr, env={"GMLX_KV_PAGED": "kv8"}, context_length=1024
        )
        assert pool is not None
        try:
            got_t1 = self._run_batch_gen(
                model, [p1], kv_bits=8, kv_pool=pool, apc_manager=mgr
            )
            assert got_t1 == ref_t1
            # Verify layers 0..1 actually bound as 6-stream uniform kv8 and
            # layer 2 bound as 2-stream held fp16 on the shared dense_pool!
            assert len(pool.layer_streams(0) or ()) == 6
            assert len(pool.layer_streams(1) or ()) == 6
            assert len(pool.layer_streams(2) or ()) == 2
            assert mgr.stats.stores >= 1
            # Follow-up warm batch hits the paged block tier!
            got_b2 = self._run_batch_gen(
                model, [p1, p2], kv_bits=8, kv_pool=pool, apc_manager=mgr
            )
            assert got_b2 == ref_b2
            assert mgr.stats.hits >= 1
            mgr.clear()
            pool.drain()
            assert pool.live_page_count() == 0
            assert pool.pool_unclosed_leases == 0
        finally:
            pool.close()

    def test_e2e_batch_generator_kvarn_multi_turn_and_batched_parity(
        self, monkeypatch
    ):
        _need_kvarn_pool_ops()
        monkeypatch.setenv("GMLX_KV_PAGED_AUDIT", "1")
        from gmlx.cache.apc_manager import GmlxAPCManager
        from gmlx.cache.kvarn_apc import install_kvarn_apc
        from gmlx.cache.kvarn_serve import install_kvarn_serve

        install_kvarn_serve()
        install_kvarn_apc()
        mx.random.seed(702)
        raw = _TinyQuantLM(
            num_layers=3, vocab=64, hidden=256, n_heads=2, head_dim=128
        )
        raw.set_dtype(mx.float16)
        mx.eval(raw.parameters())
        model = _TinyQuantVLM(raw)

        pol_s = resolve_kv_quant_policy(
            model.make_cache(),
            kv_bits=6,
            value_bits=6,
            scheme="kvarn",
            tail_tokens=128,
            mode="single",
            head_dim=128,
        )
        model._gmlx_kv_policy = ServeKvPolicy(pol_s, pol_s)

        # Prompt > 256 tokens so KVarN seals at least 1 record group into kvarn_pool!
        shared = [((i * 11 + 5) % 60) + 1 for i in range(300)]
        p1 = shared + [1, 2, 3, 4]
        p2 = shared + [9, 8, 7, 6, 5, 4]

        # Dense baseline (GMLX_KV_PAGED off).
        ref_t1 = self._run_batch_gen(model, [p1], kv_quant_scheme="kvarn")
        ref_b2 = self._run_batch_gen(model, [p1, p2], kv_quant_scheme="kvarn")

        # Paged kvarn + held-fp16 dense_pool with APC exact tier.
        mgr = GmlxAPCManager(num_blocks=64, block_size=16)
        mgr.exact_cache_min_tokens = 16
        pool = build_page_pool_for_model(
            model, apc_manager=mgr, env={"GMLX_KV_PAGED": "all"}, context_length=2048
        )
        assert pool is not None
        kp = pool_for_kind(pool, "kvarn")
        assert kp is not None
        try:
            got_t1 = self._run_batch_gen(
                model, [p1], kv_quant_scheme="kvarn", kv_pool=pool, apc_manager=mgr
            )
            assert got_t1 == ref_t1
            assert len(kp.layer_streams(0) or ()) == 4
            assert len(kp.layer_streams(1) or ()) == 4
            assert len(pool.layer_streams(0) or ()) == 2
            assert kp.slab_bytes() > 0
            assert kp.pool_unclosed_leases == 0
            # Multi-row continuous batching with KVarN records in kvarn_pool!
            got_b2 = self._run_batch_gen(
                model, [p1, p2], kv_quant_scheme="kvarn", kv_pool=pool, apc_manager=mgr
            )
            assert got_b2 == ref_b2
            assert mgr.stats.exact_stores >= 1
            assert mgr.stats.exact_hits >= 1
            mgr.clear()
            for pl in iter_pools(pool):
                pl.drain()
                assert pl.live_page_count() == 0
                assert pl.pool_unclosed_leases == 0
        finally:
            pool.close()


class TestPagedQuantEdgeCasesAndFallbackSeams:
    def test_multi_layer_batched_kvarn_oom_fallback_preserves_sibling_layers(
        self, monkeypatch
    ):
        _need_kvarn_pool_ops()
        monkeypatch.setenv("GMLX_KV_PAGED_AUDIT", "1")
        head_dim = 128
        scale = head_dim**-0.5
        pool = _make_kvarn_pool(
            num_layers=3, k_bits=6, v_bits=6, tail_tokens=128, page_size=128
        )
        try:
            leases = [pool.create_lease(), pool.create_lease()]
            pbs = [
                PagedBatchKVarNKVCache(
                    pool, li, leases, [0, 0], k_bits=6, v_bits=6, tail_tokens=128
                )
                for li in range(3)
            ]
            dbs = [
                BatchKVarNKVCache([0, 0], k_bits=6, v_bits=6, tail_tokens=128)
                for _ in range(3)
            ]
            # Step 1: seal 1 record group across all 3 layers (300 tokens).
            for li in range(3):
                k0, v0 = _rand_kv(2, 2, 300, head_dim, seed=710 + li)
                pbs[li].update_and_fetch(k0, v0)
                dbs[li].update_and_fetch(k0, v0)
            mx.eval(*(a for c in pbs for a in c.pool_eval_arrays()))
            assert all(c.n_sealed == 1 for c in pbs)

            # Force OOM on the next growth past Extent 0; layer 0 triggers
            # _switch_batch_to_dense() which must materialize layers 1 and 2
            # before releasing the shared leases.
            ext0_pages = pool._extents[0].num_pages
            need_more = ext0_pages * 128 + 128
            monkeypatch.setattr(pool, "_allocate_extent", lambda *a, **kw: None)
            for li in range(3):
                k1, v1 = _rand_kv(2, 2, need_more, head_dim, seed=720 + li)
                pbs[li].update_and_fetch(k1, v1)
                dbs[li].update_and_fetch(k1, v1)
            assert all(c._dense_fallback is True for c in pbs)
            assert all(c.leases == [] for c in pbs)
            pool.drain()
            assert pool.live_page_count() == 0
            assert pool.pool_unclosed_leases == 0

            # Every layer (including sibling layers 1 and 2) must match dense
            # attention with zero NaNs!
            for li in range(3):
                q, ks, vs = _rand_qkv(2, 4, 2, 1, 1, head_dim, seed=730 + li)
                pbs[li].update_and_fetch(ks, vs)
                dbs[li].update_and_fetch(ks, vs)
                out_p = kvarn_attention(q, pbs[li], scale, None)
                out_d = kvarn_attention(q, dbs[li], scale, None)
                assert not bool(mx.any(mx.isnan(out_p)).item())
                assert _max_abs_diff(out_p, out_d) < 2e-3
        finally:
            pool.close()

    def test_prepare_paged_capacity_and_no_grow_on_batched_kvarn(
        self, monkeypatch
    ):
        _need_kvarn_pool_ops()
        head_dim = 128
        pool = _make_kvarn_pool(
            num_layers=2, k_bits=6, v_bits=6, tail_tokens=128, page_size=128
        )
        try:
            leases = [pool.create_lease()]
            pbs = [
                PagedBatchKVarNKVCache(
                    pool, li, leases, [0], k_bits=6, v_bits=6, tail_tokens=128
                )
                for li in range(2)
            ]
            for li in range(2):
                k0, v0 = _rand_kv(1, 2, 300, head_dim, seed=740 + li)
                pbs[li].update_and_fetch(k0, v0)
            mx.eval(*(a for c in pbs for a in c.pool_eval_arrays()))
            ext0_pages = pool._extents[0].num_pages
            monkeypatch.setattr(pool, "_allocate_extent", lambda *a, **kw: None)

            # Inside paged_no_grow, an OOM growth must raise RuntimeError.
            with pytest.raises(RuntimeError, match="paged_no_grow"):
                with paged_no_grow(pbs):
                    k_g, v_g = _rand_kv(1, 2, ext0_pages * 128 + 128, head_dim, seed=745)
                    pbs[0].update_and_fetch(k_g, v_g)
            assert pbs[0]._dense_fallback is False

            # prepare_paged_capacity switches all sibling layers to dense cleanly.
            prepare_paged_capacity(pbs, ext0_pages * 128 + 256)
            assert all(c._dense_fallback is True for c in pbs)
            pool.drain()
            assert pool.live_page_count() == 0
            assert pool.pool_unclosed_leases == 0
        finally:
            pool.close()

    def test_kvarn_multi_seal_mid_ingest_oom_fallback_no_loop_or_desync(
        self, monkeypatch
    ):
        _need_kvarn_pool_ops()
        head_dim = 128
        scale = head_dim**-0.5
        pool = _make_kvarn_pool(num_layers=1, k_bits=6, v_bits=6, tail_tokens=128)
        try:
            lease = pool.create_lease()
            pc = PagedKVarNKVCache.create(
                pool, lease, 0, k_bits=6, v_bits=6, tail_tokens=128
            )
            dc = KVarNKVCache(k_bits=6, v_bits=6, tail_tokens=128)
            # Bring offset to 200 (0 sealed groups, 72 live tokens).
            k0, v0 = _rand_kv(1, 2, 200, head_dim, seed=750)
            pc.update_and_fetch(k0, v0)
            dc.update_and_fetch(k0, v0)
            assert pc.n_sealed == 0

            # Fail extent allocation, then append 260 tokens (200 -> 460),
            # crossing BOTH group 0 (256) and group 1 (384) with 76 live remainder.
            monkeypatch.setattr(pool, "_allocate_extent", lambda *a, **kw: None)
            k1, v1 = _rand_kv(1, 2, 260, head_dim, seed=751)
            pc.update_and_fetch(k1, v1)
            dc.update_and_fetch(k1, v1)
            assert pc._dense_fallback is True
            assert pc.offset == dc.offset == 460
            assert pc.n_sealed == pc._dense.n_sealed == dc.n_sealed == 2
            assert pc.horizon_valid == pc._dense.horizon_valid == dc.horizon_valid
            q, ks, vs = _rand_qkv(1, 4, 2, 1, 1, head_dim, seed=752)
            pc.update_and_fetch(ks, vs)
            dc.update_and_fetch(ks, vs)
            assert _max_abs_diff(
                kvarn_attention(q, pc, scale, None),
                kvarn_attention(q, dc, scale, None),
            ) < 2e-3
            release_prompt_cache([pc])
            pool.drain()
            assert pool.live_page_count() == 0
        finally:
            pool.close()

    def test_muse_glimmer_fa_verify_sdpa_skips_quantized_and_kvarn_views(self):
        from gmlx.cache.kvarn_cache import KVarNView
        from gmlx.models.muse_glimmer.model import _fa_verify_sdpa

        q, k, v = _rand_qkv(1, 4, 2, 1, 32, 64, seed=760)
        qk = mx.quantize(k, group_size=64, bits=8)
        qv = mx.quantize(v, group_size=64, bits=8)
        assert _fa_verify_sdpa(q, qk, qv, None, 64**-0.5, None) is None
        dc = KVarNKVCache(k_bits=6, v_bits=6, tail_tokens=128)
        kv_k, kv_v = KVarNView(dc, "k"), KVarNView(dc, "v")
        assert _fa_verify_sdpa(q, kv_k, kv_v, dc, 64**-0.5, None) is None

    def test_gemma4_quantized_shared_kv_and_mtp_verify_no_double_forward(self):
        from gmlx.models.gemma4.language import Gemma4TextModel, TextConfig
        from gmlx.spec.helpers import (
            _mtp_verify_without_logits,
            _unwrap_shared_kv_pair,
        )

        # Gemma 4 config where final cache-bearing layer is sliding_attention
        # so the last full_attention layer is quantized, plus 1 KV-shared layer.
        cfg = TextConfig(
            model_type="gemma4_text",
            hidden_size=128,
            num_hidden_layers=3,
            intermediate_size=256,
            num_attention_heads=4,
            head_dim=64,
            global_head_dim=64,
            num_key_value_heads=2,
            num_global_key_value_heads=2,
            vocab_size=64,
            sliding_window=32,
            sliding_window_pattern=2,
            num_kv_shared_layers=1,
            layer_types=["full_attention", "sliding_attention", "full_attention"],
            rope_parameters={
                "sliding_attention": {"rope_theta": 10000.0, "rope_type": "default"},
                "full_attention": {"rope_theta": 10000.0, "rope_type": "default"},
            },
        )
        text_model = Gemma4TextModel(cfg)
        text_model.set_dtype(mx.float16)
        mx.eval(text_model.parameters())

        pool = _make_uniform_pool(num_layers=1, bits=8, group_size=64, page_size=128)
        try:
            ls = pool.create_lease()
            c_full = PagedQuantizedKVCache.create(pool, ls, 0, group_size=64, bits=8)
            c_win = RotatingKVCache(max_size=32, keep=0)
            sink: dict = {}
            x = mx.array([[1, 2, 3, 4]], dtype=mx.int32)
            # Single-run PagedQuantizedKVCache + KV-shared consumer layer + shared_kv_sink.
            h = text_model(x, cache=[c_full, c_win], shared_kv_sink=sink)
            mx.eval(h, *sink["full_attention"])
            assert isinstance(sink["full_attention"][0], mx.array)
            assert sink["full_attention"][0].dtype == mx.float16

            # Split-run PagedKVView unwrap dequantizes cleanly to float arrays.
            ls.single_run = False
            ls.extent_id = -1
            sink_split: dict = {}
            h2 = text_model(
                mx.array([[5]], dtype=mx.int32),
                cache=[c_full, c_win],
                shared_kv_sink=sink_split,
            )
            mx.eval(h2, *sink_split["full_attention"])
            assert isinstance(sink_split["full_attention"][0], mx.array)
            assert not isinstance(sink_split["full_attention"][0], tuple)
            # Direct _unwrap_shared_kv_pair on quantized PagedKVView returns mx.arrays.
            pk, pv = PagedKVView(c_full, "k"), PagedKVView(c_full, "v")
            uk, uv = _unwrap_shared_kv_pair((pk, pv))
            assert isinstance(uk, mx.array) and isinstance(uv, mx.array)

            release_prompt_cache([c_full, c_win])
            pool.drain()
            assert pool.live_page_count() == 0
        finally:
            pool.close()

        # _mtp_verify_without_logits must NEVER invoke lm.model twice when
        # prompt_cache contains a kvarn layer.
        calls = [0]

        class _StubInner:
            layers = [types.SimpleNamespace(layer_type="full_attention")]

            def __call__(self, inp, cache=None, shared_kv_sink=None, skip_final_norm=False):
                calls[0] += 1
                if cache:
                    cache[0].offset += int(inp.shape[1])
                if shared_kv_sink is not None:
                    z = mx.zeros((1, 2, int(inp.shape[1]), 64), dtype=mx.float16)
                    shared_kv_sink["full_attention"] = (z, z)
                return mx.zeros((1, int(inp.shape[1]), 128), dtype=mx.float16)

        lm_stub = types.SimpleNamespace(model=_StubInner())
        c_kv = KVarNKVCache(k_bits=6, v_bits=6, tail_tokens=128)
        res = _mtp_verify_without_logits(
            lm_stub,
            mx.array([[1, 2, 3]], dtype=mx.int32),
            [c_kv],
            need_shared_kv=True,
        )
        assert res is not None
        assert calls[0] == 1
        assert c_kv.offset == 3

    def test_ingest_kvarn_shares_single_lease_and_preserves_cold_padding(self):
        _need_kvarn_pool_ops()
        from gmlx.cache.apc_manager import GmlxAPCManager

        pool = _make_kvarn_pool(num_layers=2, k_bits=6, v_bits=6, tail_tokens=128)
        mgr = GmlxAPCManager(num_blocks=32, block_size=16)
        mgr.exact_cache_min_tokens = 16
        mgr.kv_pool = pool
        try:
            leases = [pool.create_lease()]
            live = [
                PagedBatchKVarNKVCache(
                    pool, li, leases, [0], k_bits=6, v_bits=6, tail_tokens=128
                )
                for li in range(2)
            ]
            for li in range(2):
                k0, v0 = _rand_kv(1, 2, 300, 128, seed=770 + li)
                live[li].update_and_fetch(k0, v0)

            # Ingest a 2-layer fp16 KVCache stack (exact/fp16 hit): both layers
            # must share ONE RowLease so store_exact_cache succeeds!
            fp16_stack = [KVCache(), KVCache()]
            for li in range(2):
                k1, v1 = _rand_kv(1, 2, 280, 128, seed=775 + li)
                fp16_stack[li].update_and_fetch(k1, v1)
            ing = ingest_dense_stack_for_paged_batch(live, fp16_stack)
            assert ing is not None
            assert all(isinstance(c, PagedBatchKVarNKVCache) for c in ing)
            assert ing[0].leases[0] is ing[1].leases[0]
            rows_single = [ing[0].row_cache(0), ing[1].row_cache(0)]
            assert mgr.store_exact_cache(list(range(280)), rows_single, retire=False) is True
            release_prompt_cache(ing)

            # Cold unallocated BatchKVarNKVCache preserves left_padding & _right_padding.
            cold_b = [
                BatchKVarNKVCache([0, 12], k_bits=6, v_bits=6, tail_tokens=128)
                for _ in range(2)
            ]
            for c in cold_b:
                c.prepare(right_padding=[3, 0])
            ing_cold = ingest_dense_stack_for_paged_batch(live, cold_b)
            assert ing_cold is not None
            assert ing_cold[0]._pads == [0, 12]
            assert ing_cold[0]._right_padding == [3, 0]
            assert ing_cold[0].leases == ing_cold[1].leases
            release_prompt_cache(ing_cold)

            release_prompt_cache(live)
            mgr.clear()
            pool.drain()
            assert pool.live_page_count() == 0
            assert pool.pool_unclosed_leases == 0
        finally:
            pool.close()

    def test_disk_restore_respects_bound_layer_streams_and_pool_ceiling_rollback(
        self, monkeypatch
    ):
        import mlx_kquant as kq
        from gmlx.cache.paged_kv import restore_disk_layers_to_paged

        # 3-layer uniform pool where layer 1 was bound as 2-stream held fp16
        # (opted-out middle layer) rather than 6-stream quantized.
        pool = _make_uniform_pool(num_layers=3, bits=4, group_size=64, page_size=128)
        try:
            q_streams = [
                kq.KVStream(2, 16, 1, mx.uint32),
                kq.KVStream(2, 2, 1, mx.float16),
                kq.KVStream(2, 2, 1, mx.float16),
                kq.KVStream(2, 16, 1, mx.uint32),
                kq.KVStream(2, 2, 1, mx.float16),
                kq.KVStream(2, 2, 1, mx.float16),
            ]
            fp_streams = [
                kq.KVStream(2, 128, 1, mx.float16),
                kq.KVStream(2, 128, 1, mx.float16),
            ]
            pool.bind_layer(0, q_streams)
            # Before layer 2 binds, ceiling must still cap for full_d=128 fp16!
            ceil_before = pool.max_pages_by_ceiling()
            assert ceil_before <= (2**31 - 1) // (2 * 128 * 128)

            pool.bind_layer(1, fp_streams)
            ks = [_rand_kv(1, 2, 32, 128, seed=780 + i)[0] for i in range(3)]
            vs = [_rand_kv(1, 2, 32, 128, seed=790 + i)[1] for i in range(3)]
            restored = restore_disk_layers_to_paged(
                pool,
                ks,
                vs,
                32,
                kv_quant_config={"bits": 4, "group_size": 64},
            )
            assert isinstance(restored[0], PagedQuantizedKVCache)
            assert type(restored[1]) is PagedKVCache
            assert type(restored[2]) is PagedKVCache
            assert not pool.is_layer_refused(1)
            release_prompt_cache(restored)
            pool.drain()
            assert pool.live_page_count() == 0
        finally:
            pool.close()

        # bind_layer rolls back cleanly if slab allocation fails on an existing extent.
        pool2 = _make_uniform_pool(num_layers=2, bits=8, group_size=64, page_size=128)
        try:
            ls = pool2.create_lease()
            c0 = PagedQuantizedKVCache.create(pool2, ls, 0, group_size=64, bits=8)
            k0, v0 = _rand_kv(1, 2, 32, 64, seed=795)
            c0.update_and_fetch(k0, v0)
            assert pool2._extents[0] is not None
            monkeypatch.setattr(
                pool2,
                "_alloc_extent_layer_slab",
                lambda *a, **kw: (_ for _ in ()).throw(RuntimeError("OOM slab")),
            )
            with pytest.raises(RuntimeError, match="OOM slab"):
                pool2.bind_layer(
                    1,
                    [
                        kq.KVStream(2, 64, 1, mx.float16),
                        kq.KVStream(2, 64, 1, mx.float16),
                    ],
                )
            assert pool2.layer_streams(1) is None
            assert pool2._extents[0].slabs[1] is None
            release_prompt_cache([c0])
            pool2.drain()
        finally:
            pool2.close()

    def test_l0_quant_span_geometry_validation_and_row_ends_dense_conversion(
        self, monkeypatch
    ):
        from gmlx.cache.prefix_cache import SpecPrefixCache

        p8 = _make_uniform_pool(num_layers=1, bits=8, group_size=64, page_size=128)
        p4 = _make_uniform_pool(num_layers=1, bits=4, group_size=64, page_size=128)
        try:
            ls8 = p8.create_lease()
            c8 = PagedQuantizedKVCache.create(p8, ls8, 0, group_size=64, bits=8)
            k0, v0 = _rand_kv(1, 2, 32, 64, seed=800)
            c8.update_and_fetch(k0, v0)
            mx.eval(*c8.pool_eval_arrays())

            l0 = SpecPrefixCache(max_entries=2, min_prefix=16)
            ids = mx.array(list(range(32)), dtype=mx.int32)
            l0.store(ids, [c8], mx.zeros((1, 1, 16), dtype=mx.float16))
            hit = l0.lookup(mx.array(list(range(33)), dtype=mx.int32), pin=True)
            assert hit is not None
            try:
                # Same-pool bits mismatch raises ValueError loudly.
                ls_bad = p8.create_lease()
                c_bad = PagedQuantizedKVCache.create(
                    p8, ls_bad, 0, group_size=64, bits=4
                )
                with pytest.raises(ValueError, match="geometry mismatch"):
                    l0.restore(hit[1], [c_bad])
                release_prompt_cache([c_bad])

                # Cross-pool bits mismatch dequantizes and re-quantizes cleanly.
                ls4 = p4.create_lease()
                c4 = PagedQuantizedKVCache.create(p4, ls4, 0, group_size=64, bits=4)
                l0.restore(hit[1], [c4])
                assert c4.offset == 32 and c4.bits == 4
                release_prompt_cache([c4])

                # Dense QuantizedKVCache bits mismatch dequantizes and re-quantizes.
                dq4 = QuantizedKVCache(group_size=64, bits=4)
                l0.restore(hit[1], [dq4])
                assert dq4.offset == 32 and dq4.bits == 4
                assert int(dq4.keys[0].shape[-1]) == 64 * 4 // 32
            finally:
                hit[1].unpin()
            l0.clear()

            # PagedBatchQuantizedKVCache: _row_bpt on fallback + uneven _row_ends to_dense_batch.
            ls_a = p8.create_lease()
            ls_b = p8.create_lease()
            ra = PagedQuantizedKVCache.create(p8, ls_a, 0, group_size=64, bits=8)
            rb = PagedQuantizedKVCache.create(p8, ls_b, 0, group_size=64, bits=8)
            ka, va = _rand_kv(1, 2, 40, 64, seed=801)
            kb, vb = _rand_kv(1, 2, 24, 64, seed=802)
            ra.update_and_fetch(ka, va)
            rb.update_and_fetch(kb, vb)
            pb = PagedBatchQuantizedKVCache.merge([ra, rb])
            pb._pads = [0, 0]
            pb._row_ends = [40, 24]
            pb._idx = 40
            dense_b = pb.to_dense_batch()
            assert dense_b.left_padding.tolist() == [0, 16]
            fk_d = mx.dequantize(*dense_b.keys, group_size=64, bits=8)
            ref_b = mx.dequantize(
                *mx.quantize(kb, group_size=64, bits=8), group_size=64, bits=8
            )
            assert _max_abs_diff(fk_d[1:2, :, 16:40, :], ref_b) == 0.0

            # Fallback row _row_bpt matches memory_profile (not 256x inflated at offset=1).
            ls_fb = p8.create_lease()
            r_fb = PagedQuantizedKVCache.create(p8, ls_fb, 0, group_size=64, bits=8)
            r_fb._switch_lease_to_dense()
            k1, v1 = _rand_kv(1, 2, 1, 64, seed=803)
            r_fb.update_and_fetch(k1, v1)
            bpt_fb = pb._row_bpt(r_fb)
            assert bpt_fb == float(r_fb._dense.memory_profile(0).bytes_per_token)
            assert bpt_fb < float(r_fb.nbytes) / 10.0

            release_prompt_cache([c8, pb, r_fb])
            p8.drain()
            p4.drain()
            assert p8.live_page_count() == 0 and p4.live_page_count() == 0
        finally:
            p8.close()
            p4.close()

    def test_kvarn_media_salt_block_chain_and_replay_standin_evict_safety(
        self, tmp_path: Path, monkeypatch
    ):
        _need_kvarn_pool_ops()
        from gmlx._vendor.mlx_vlm import apc as _apc
        from gmlx.cache.apc_manager import GmlxAPCManager, block_chain
        from gmlx.cache.kvarn_apc import install_kvarn_apc
        from gmlx.cache.media_salt import MediaSalt
        from gmlx.cache.snapshot import (
            _ckpt_records,
            _release_record,
            ckpt_layout,
            ckpt_replay_stands_in,
            ckpt_store,
        )

        # 1) MediaSalt inside [0, sink_cap) and post-sink both differentiate hashes.
        toks = tuple(range(1, 513))
        ms_a = MediaSalt(7, ((10, 111), (200, 222)))
        ms_b = MediaSalt(7, ((10, 999), (200, 222)))
        ms_c = MediaSalt(7, ((10, 111), (200, 888)))
        h_a = [h for _, h in block_chain(toks, ms_a, 2, 128, start_offset=128)]
        h_b = [h for _, h in block_chain(toks, ms_b, 2, 128, start_offset=128)]
        h_c = [h for _, h in block_chain(toks, ms_c, 2, 128, start_offset=128)]
        assert h_a[0] != h_b[0]
        assert h_a[0] != h_c[0]

        # 2) ckpt_replay_stands_in pins rec.kvarn_span and preserves KVarN side
        # buffers even if rec is evicted right after manager.lock drops!
        install_kvarn_apc()
        disk = _apc.DiskBlockStore(
            tmp_path / "kvarn_replay_disk", namespace="kvarn_rep", num_workers=1
        )
        mgr = GmlxAPCManager(num_blocks=32, block_size=16, disk=disk)
        mgr._disk_min_free_ram_bytes = 0
        kp = _make_kvarn_pool(num_layers=1, k_bits=6, v_bits=6, tail_tokens=128)
        mgr.kv_pool = kp
        try:
            kl = kp.create_lease()
            c0 = PagedKVarNKVCache.create(kp, kl, 0, k_bits=6, v_bits=6, tail_tokens=128)
            k_in, v_in = _rand_kv(1, 2, 320, 128, seed=810)
            c0.update_and_fetch(k_in, v_in)
            arr = ArraysCache(size=1)
            arr.cache[0] = mx.full((1, 4), 2.0, dtype=mx.float16)
            mx.eval(arr.cache[0], *c0.pool_eval_arrays())
            stack = [c0, arr]
            ids = list(range(10, 330))
            assert ckpt_store(mgr, ids, stack, skeleton_disk=False, kind="replay") == 320

            from gmlx.cache import snapshot as _snap

            orig_dw = _snap._ckpt_disk_write
            disk_called = [0]

            def _evict_then_write(*a, **kw):
                # Simulate concurrent governor eviction right after manager.lock drops!
                with mgr.lock:
                    idx_map = _ckpt_records(mgr)
                    for k_r, r_obj in list(idx_map.items()):
                        idx_map.pop(k_r, None)
                        _release_record(mgr, r_obj)
                disk_called[0] += 1
                return orig_dw(*a, **kw)

            monkeypatch.setattr(_snap, "_ckpt_disk_write", _evict_then_write)
            assert ckpt_replay_stands_in(
                mgr, ids + [999], prompt_cache=stack
            ) is True
            assert disk_called[0] == 1
            disk.flush()
            # Disk skeleton persisted cleanly despite concurrent eviction!
            layout = tuple(ckpt_layout(stack, 16) or ())
            w_dk, ml_dk = _snap._ckpt_disk_lookup(
                mgr, ids + [999], extra_hash=0, min_prefix_tokens=0, layout=layout
            )
            assert w_dk is not None and ml_dk == 320
            release_prompt_cache(w_dk)
            release_prompt_cache(stack)
            mgr.clear()
            kp.drain()
            assert kp.live_page_count() == 0
            assert kp.pool_unclosed_leases == 0
        finally:
            disk.close()
            kp.close()

    def test_fused_gemma4_layers_accept_shared_kv_cache_and_kvarn_unwrap(self):
        from gmlx.load.modules import (
            _make_fused_gemma_attn,
            _make_fused_gemma_layer,
        )
        from gmlx.models.gemma4.language import (
            Attention as Gemma4Attention,
            DecoderLayer as Gemma4DecoderLayer,
            Gemma4TextModel,
            TextConfig,
        )
        from gmlx.spec.helpers import _unwrap_shared_kv_pair

        cfg = TextConfig(
            model_type="gemma4_text",
            hidden_size=128,
            num_hidden_layers=3,
            intermediate_size=256,
            num_attention_heads=4,
            head_dim=64,
            global_head_dim=64,
            num_key_value_heads=2,
            num_global_key_value_heads=2,
            vocab_size=64,
            sliding_window=32,
            sliding_window_pattern=2,
            num_kv_shared_layers=1,
            layer_types=["full_attention", "sliding_attention", "full_attention"],
            rope_parameters={
                "sliding_attention": {"rope_theta": 10000.0, "rope_type": "default"},
                "full_attention": {"rope_theta": 10000.0, "rope_type": "default"},
            },
        )
        text_model = Gemma4TextModel(cfg)
        text_model.set_dtype(mx.float16)
        mx.eval(text_model.parameters())

        caps = types.SimpleNamespace(kq=None, glue_parts=0, has_norm_handoff=False)
        fused_layer_cls = _make_fused_gemma_layer(Gemma4DecoderLayer, caps)
        fused_attn_cls = _make_fused_gemma_attn(Gemma4Attention, caps)
        for layer in text_model.layers:
            layer.__class__ = fused_layer_cls
            layer.self_attn.__class__ = fused_attn_cls

        x = mx.array([[1, 2, 3, 4]], dtype=mx.int32)
        # 1) Unquantized / paging-off forward on fused Gemma-4 layers with KV sharing.
        c_plain = [KVCache(), RotatingKVCache(max_size=32, keep=0)]
        h_plain = text_model(x, cache=c_plain)
        mx.eval(h_plain)
        assert h_plain.shape == (1, 4, 128)

        # 2) Quantized PagedQuantizedKVCache forward + shared_kv_sink on fused layers.
        pool = _make_uniform_pool(num_layers=1, bits=8, group_size=64, page_size=128)
        try:
            ls = pool.create_lease()
            c_q = PagedQuantizedKVCache.create(pool, ls, 0, group_size=64, bits=8)
            c_w = RotatingKVCache(max_size=32, keep=0)
            sink: dict = {}
            h_q = text_model(x, cache=[c_q, c_w], shared_kv_sink=sink)
            mx.eval(h_q, *sink["full_attention"])
            assert isinstance(sink["full_attention"][0], mx.array)
            release_prompt_cache([c_q, c_w])
            pool.drain()
        finally:
            pool.close()

        # 3) _unwrap_shared_kv_pair unrotates KVarNView to raw float K/V.
        if mx.default_device() == mx.gpu and mx.metal.is_available():
            dc = KVarNKVCache(k_bits=6, v_bits=6, tail_tokens=128)
            k0, v0 = _rand_kv(1, 2, 32, 128, seed=820)
            kv_views = dc.update_and_fetch(k0, v0)
            uk, uv = _unwrap_shared_kv_pair(kv_views)
            assert isinstance(uk, mx.array) and isinstance(uv, mx.array)
            assert _max_abs_diff(uk, k0) < 3e-3
            assert _max_abs_diff(uv, v0) < 3e-3

    def test_prepare_capacity_with_live_row_cache_and_ragged_multichunk_oom(
        self, monkeypatch
    ):
        _need_kvarn_pool_ops()
        monkeypatch.setenv("GMLX_KV_PAGED_AUDIT", "1")
        head_dim = 128
        scale = head_dim**-0.5

        # 1) prepare_paged_capacity OOM while row_cache(0) still lives in lease._layers.
        pool1 = _make_kvarn_pool(num_layers=2, k_bits=6, v_bits=6, tail_tokens=128)
        try:
            leases = [pool1.create_lease()]
            pbs = [
                PagedBatchKVarNKVCache(
                    pool1, li, leases, [0], k_bits=6, v_bits=6, tail_tokens=128
                )
                for li in range(2)
            ]
            for li in range(2):
                k0, v0 = _rand_kv(1, 2, 300, head_dim, seed=830 + li)
                pbs[li].update_and_fetch(k0, v0)
            mx.eval(*(a for c in pbs for a in c.pool_eval_arrays()))
            # Keep a live row_cache(0) reference attached to leases[0]._layers!
            live_rc = pbs[0].row_cache(0)
            ext0_pages = pool1._extents[0].num_pages
            monkeypatch.setattr(pool1, "_allocate_extent", lambda *a, **kw: None)

            prepare_paged_capacity(pbs, ext0_pages * 128 + 256)
            assert all(c._dense_fallback is True for c in pbs)
            assert live_rc._dense_fallback is True
            pool1.drain()
            assert pool1.live_page_count() == 0
            assert pool1.pool_unclosed_leases == 0
        finally:
            pool1.close()

        # 2) Ragged multi-chunk _seal_rows OOM: chunk 0 seals group 0 on BOTH
        # rows ([200, 150] + 128 -> [328, 278]); chunk 1 (+80 -> [408, 358])
        # crosses group 1 on row 0 only and hits OOM -> row 1 must NOT lose
        # its chunk-0 sealed group 0!
        pool2 = _make_kvarn_pool(num_layers=1, k_bits=6, v_bits=6, tail_tokens=128)
        try:
            ls0, ls1 = pool2.create_lease(), pool2.create_lease()
            pr0 = PagedKVarNKVCache.create(pool2, ls0, 0, k_bits=6, v_bits=6, tail_tokens=128)
            pr1 = PagedKVarNKVCache.create(pool2, ls1, 0, k_bits=6, v_bits=6, tail_tokens=128)
            dr0 = KVarNKVCache(k_bits=6, v_bits=6, tail_tokens=128)
            dr1 = KVarNKVCache(k_bits=6, v_bits=6, tail_tokens=128)
            k_a, v_a = _rand_kv(1, 2, 200, head_dim, seed=840)
            k_b, v_b = _rand_kv(1, 2, 150, head_dim, seed=841)
            pr0.update_and_fetch(k_a, v_a)
            pr1.update_and_fetch(k_b, v_b)
            dr0.update_and_fetch(k_a, v_a)
            dr1.update_and_fetch(k_b, v_b)
            pb = PagedBatchKVarNKVCache.merge([pr0, pr1])
            db = BatchKVarNKVCache.merge([dr0])
            db.extend(BatchKVarNKVCache.merge([dr1]))

            # Allow chunk 0's _seal_rows to succeed, then force OOM on chunk 1's _seal_rows.
            orig_ensure = pb._ensure_lease_capacity
            seal_calls = [0]

            def _oom_on_second_chunk(b, prev_g, new_g, cur_stream):
                if new_g >= 2:
                    from gmlx.cache.page_pool import PagePoolOutOfMemoryError

                    raise PagePoolOutOfMemoryError("simulated chunk-1 OOM")
                seal_calls[0] += 1
                return orig_ensure(b, prev_g, new_g, cur_stream)

            monkeypatch.setattr(pb, "_ensure_lease_capacity", _oom_on_second_chunk)
            k_m, v_m = _rand_kv(2, 2, 208, head_dim, seed=842)
            pb.update_and_fetch(k_m, v_m)
            db.update_and_fetch(k_m, v_m)
            assert seal_calls[0] == 2
            assert pb._dense_fallback is True
            q_chk, ks_chk, vs_chk = _rand_qkv(2, 4, 2, 1, 1, head_dim, seed=843)
            pb.update_and_fetch(ks_chk, vs_chk)
            db.update_and_fetch(ks_chk, vs_chk)
            out_p = kvarn_attention(q_chk, pb, scale, None)
            out_d = kvarn_attention(q_chk, db, scale, None)
            assert _max_abs_diff(out_p, out_d) < 2e-3
            pool2.drain()
            assert pool2.live_page_count() == 0
            assert pool2.pool_unclosed_leases == 0
        finally:
            pool2.close()

    def test_join_injected_caches_preserves_explicit_commit_on_paged_batch_leases(self):
        _need_kvarn_pool_ops()
        from gmlx.spec.speculative import _join_injected_caches

        kp = _make_kvarn_pool(num_layers=1, k_bits=6, v_bits=6, tail_tokens=128)
        wp = PagePool(
            num_layers=1,
            page_size=128,
            context_length=1024,
            budget_bytes=16 * 1024 * 1024,
            pool_kind="window",
        )
        try:
            kl0, kl1 = kp.create_lease(), kp.create_lease()
            wl0, wl1 = wp.create_lease(window_size=256), wp.create_lease(window_size=256)
            live_k = PagedBatchKVarNKVCache(kp, 0, [kl0], [0], k_bits=6, v_bits=6, tail_tokens=128)
            live_w = PagedWindowKVCache.create(wp, wl0, 0, 256)
            inj_k = PagedKVarNKVCache.create(kp, kl1, 0, k_bits=6, v_bits=6, tail_tokens=128)
            inj_w = PagedWindowKVCache.create(wp, wl1, 0, 256)
            k0, v0 = _rand_kv(1, 2, 64, 128, seed=850)
            k1, v1 = _rand_kv(1, 2, 48, 128, seed=851)
            live_k.update_and_fetch(k0, v0)
            live_w.update_and_fetch(k0, v0)
            inj_k.update_and_fetch(k1, v1)
            inj_w.update_and_fetch(k1, v1)
            live_stack: list[Any] = [live_k, live_w]
            _join_injected_caches(live_stack, [inj_k, inj_w])
            assert kl1.explicit_commit is True
            assert wl1.explicit_commit is True
            release_prompt_cache(live_stack)
            kp.drain()
            wp.drain()
            assert kp.live_page_count() == 0 and wp.live_page_count() == 0
        finally:
            kp.close()
            wp.close()


class TestPagedQuantAndKVarNRegressions:
    def test_kvarn_ckpt_store_dedup_isolates_distinct_sink_prefixes_and_media_salt(
        self, tmp_path: Path
    ):
        _need_kvarn_pool_ops()
        from gmlx._vendor.mlx_vlm import apc as _apc
        from gmlx.cache.apc_manager import GmlxAPCManager
        from gmlx.cache.kvarn_apc import install_kvarn_apc
        from gmlx.cache.media_salt import MediaSalt
        from gmlx.cache.snapshot import ckpt_lookup, ckpt_store

        install_kvarn_apc()
        disk = _apc.DiskBlockStore(
            tmp_path / "kvarn_dedup_disk", namespace="kvarn_dedup", num_workers=1
        )
        mgr = GmlxAPCManager(num_blocks=64, block_size=16, disk=disk)
        mgr._disk_min_free_ram_bytes = 0
        kp = _make_kvarn_pool(num_layers=1, k_bits=6, v_bits=6, tail_tokens=128)
        mgr.kv_pool = kp
        try:
            shared_tail = [500 + i for i in range(256)]
            ids_a = [100 + i for i in range(128)] + shared_tail
            ids_b = [900 + i for i in range(128)] + shared_tail

            la, lb = kp.create_lease(), kp.create_lease()
            ca = PagedKVarNKVCache.create(kp, la, 0, k_bits=6, v_bits=6, tail_tokens=128)
            cb = PagedKVarNKVCache.create(kp, lb, 0, k_bits=6, v_bits=6, tail_tokens=128)
            ka, va = _rand_kv(1, 2, len(ids_a), 128, seed=901)
            kb, vb = _rand_kv(1, 2, len(ids_b), 128, seed=902)
            ca.update_and_fetch(ka, va)
            cb.update_and_fetch(kb, vb)
            arr_a, arr_b = ArraysCache(size=1), ArraysCache(size=1)
            arr_a.cache[0] = mx.array([[1.0]], dtype=mx.float16)
            arr_b.cache[0] = mx.array([[2.0]], dtype=mx.float16)
            mx.eval(
                arr_a.cache[0],
                arr_b.cache[0],
                *ca.pool_eval_arrays(),
                *cb.pool_eval_arrays(),
            )
            assert ckpt_store(mgr, ids_a, [ca, arr_a], extra_hash=7) > 0
            assert ckpt_store(mgr, ids_b, [cb, arr_b], extra_hash=7) > 0
            ca_ref = ca._detached_dense_copy()
            cb_ref = cb._detached_dense_copy()
            release_prompt_cache([ca, cb])

            rec_a = mgr._kq_ckpt_records[(tuple(ids_a), 7)]
            rec_b = mgr._kq_ckpt_records[(tuple(ids_b), 7)]
            assert rec_a.kvarn_span is not None and rec_b.kvarn_span is not None
            assert rec_a.kvarn_span.salted_page_hashes != rec_b.kvarn_span.salted_page_hashes
            assert kp.dedup_span(rec_b.kvarn_span) == 0

            ha, _ = ckpt_lookup(mgr, ids_a + [999], extra_hash=7)
            hb, _ = ckpt_lookup(mgr, ids_b + [999], extra_hash=7)
            assert ha is not None and hb is not None
            ra, _ = ha[0]._raw_single()
            rb, _ = hb[0]._raw_single()
            orig_a, _ = ca_ref._raw_single()
            orig_b, _ = cb_ref._raw_single()
            assert _max_abs_diff(ra, orig_a) < 1e-5
            assert _max_abs_diff(rb, orig_b) < 1e-5
            assert _max_abs_diff(ra, rb) > 0.1
            release_prompt_cache(ha)
            release_prompt_cache(hb)

            lc = kp.create_lease()
            cc = PagedKVarNKVCache.create(kp, lc, 0, k_bits=6, v_bits=6, tail_tokens=128)
            cc.update_and_fetch(ka, va)
            arr_c = ArraysCache(size=1)
            arr_c.cache[0] = mx.array([[3.0]], dtype=mx.float16)
            mx.eval(arr_c.cache[0], *cc.pool_eval_arrays())
            ms1 = MediaSalt(11, ((10, 111),))
            ms2 = MediaSalt(11, ((10, 222),))
            assert ckpt_store(mgr, ids_a, [cc, arr_c], extra_hash=ms1) > 0
            assert ckpt_store(mgr, ids_a, [cc, arr_c], extra_hash=ms2) > 0
            release_prompt_cache([cc])
            r1 = mgr._kq_ckpt_records[(tuple(ids_a), int(ms1))]
            r2 = mgr._kq_ckpt_records[(tuple(ids_a), int(ms2))]
            assert r1.kvarn_span.salted_page_hashes != r2.kvarn_span.salted_page_hashes
            mgr.clear()
            kp.drain()
        finally:
            disk.close()
            kp.close()

    def test_kvarn_exact_budget_trim_and_span_pin_during_disk_write(
        self, tmp_path: Path, monkeypatch
    ):
        _need_kvarn_pool_ops()
        from gmlx._vendor.mlx_vlm import apc as _apc
        from gmlx.cache.apc_manager import GmlxAPCManager
        from gmlx.cache.kvarn_apc import install_kvarn_apc
        from gmlx.cache.snapshot import ckpt_lookup, ckpt_store

        install_kvarn_apc()
        disk = _apc.DiskBlockStore(
            tmp_path / "kvarn_pin_disk", namespace="kvarn_pin", num_workers=1
        )
        mgr = GmlxAPCManager(num_blocks=64, block_size=16, disk=disk)
        mgr._disk_min_free_ram_bytes = 0
        mgr.exact_cache_min_tokens = 16
        mgr._exact_budget_bytes = 64 * 1024 * 1024
        kp = _make_kvarn_pool(num_layers=1, k_bits=6, v_bits=6, tail_tokens=128)
        mgr.kv_pool = kp
        try:
            ls = kp.create_lease()
            cs = PagedKVarNKVCache.create(kp, ls, 0, k_bits=6, v_bits=6, tail_tokens=128)
            ks, vs = _rand_kv(1, 2, 64, 128, seed=910)
            cs.update_and_fetch(ks, vs)
            mx.eval(*cs.pool_eval_arrays())
            assert cs.n_sealed == 0
            short_ids = list(range(1, 65))
            ksp_s = cs.capture_kvarn_span()
            assert ksp_s is not None
            expected_side = ksp_s.side_nbytes
            ksp_s.release()
            assert mgr.store_exact_cache(short_ids, [cs]) is True
            assert mgr.stats.exact_bytes >= expected_side > 0
            release_prompt_cache([cs])
            hit, hlen = mgr.lookup_exact_cache(short_ids + [999])
            assert hit is not None and hlen == 64
            release_prompt_cache(hit)

            lp = kp.create_lease()
            cp = PagedKVarNKVCache.create(kp, lp, 0, k_bits=6, v_bits=6, tail_tokens=128)
            k2, v2 = _rand_kv(1, 2, 320, 128, seed=911)
            cp.update_and_fetch(k2, v2)
            mx.eval(*cp.pool_eval_arrays())
            ksp = cp.capture_kvarn_span()
            assert ksp is not None and ksp.pin() is True
            ksp.release()
            assert ksp._released is False and ksp.stage_k is not None
            ksp.unpin()
            assert ksp._released is True and ksp.stage_k is None
            with pytest.raises(RuntimeError):
                cp.restore_kvarn_span(ksp)

            arr = ArraysCache(size=1)
            arr.cache[0] = mx.array([[1.0]], dtype=mx.float16)
            mx.eval(arr.cache[0])
            ckpt_ids = list(range(10, 330))
            ref_k2, ref_v2 = cp._raw_single()
            mx.eval(ref_k2, ref_v2)
            # Trigger mid-write eviction right before _ckpt_disk_write reads the
            # pinned KVarNPageSpan so deleting disk_pin_spans fails this test.
            from gmlx.cache import snapshot as _snap_mod

            evict_fired = [False]
            orig_disk_write = _snap_mod._ckpt_disk_write

            def _evicting_disk_write(*a, **kw):
                if not evict_fired[0]:
                    evict_fired[0] = True
                    mgr.evict_ckpt_bytes(1 << 40)
                    kp.evict_bytes(kp.slab_bytes())
                    kp.drain()
                    kp.drop_empty_extents()
                return orig_disk_write(*a, **kw)

            with monkeypatch.context() as mp:
                mp.setattr(_snap_mod, "_ckpt_disk_write", _evicting_disk_write)
                assert ckpt_store(mgr, ckpt_ids, [cp, arr], skeleton_disk=True) > 0
            disk.flush()
            assert evict_fired[0] is True
            release_prompt_cache([cp])
            # Clear RAM records via mgr.clear() so all KVarNPageSpan + PageSpan
            # refs drop cleanly to 0, then verify disk restore recovers exact KV.
            mgr.clear()
            kp.drain()
            assert kp.live_page_count() == 0
            disk_hit, disk_len = ckpt_lookup(mgr, ckpt_ids + [999])
            assert disk_hit is not None and disk_len == len(ckpt_ids)
            got_k2, got_v2 = disk_hit[0]._raw_single()
            mx.eval(got_k2, got_v2)
            assert _max_abs_diff(got_k2, ref_k2) < 1e-3
            assert _max_abs_diff(got_v2, ref_v2) < 1e-3
            release_prompt_cache(disk_hit)
            mgr.clear()
            kp.drain()
            assert kp.live_page_count() == 0
        finally:
            disk.close()
            kp.close()

    def test_paged_batch_quant_cold_left_pad_and_single_row_guards(self):
        qp = _make_uniform_pool(num_layers=1, bits=8, group_size=64)
        try:
            leases = [qp.create_lease() for _ in range(3)]
            rows = [
                PagedQuantizedKVCache.create(qp, ls, 0, group_size=64, bits=8)
                for ls in leases
            ]
            pb = PagedBatchQuantizedKVCache(
                qp, 0, rows, group_size=64, bits=8, left_padding=[0, 12, 24]
            )
            assert pb.holds_row_caches is True
            assert pb.is_active_paged is True
            assert pb._idx == 0
            assert pb._query_left_pad == [0, 12, 24]
            k_in, v_in = _rand_kv(3, 2, 40, 64, seed=920)
            pb.update_and_fetch(k_in, v_in)
            assert pb._idx == 40
            assert [r.offset for r in pb.rows] == [40, 28, 16]

            pb._set_row_ends([42, 40, 38])
            assert pb._idx == 42 and pb._row_ends == [42, 40, 38]
            pb.justify_rows()
            assert pb._row_ends is None
            pb._set_row_ends([42, 42, 42])
            assert pb._row_ends is None
            pb.filter([-1])
            assert len(pb.rows) == 1 and pb.rows[0].offset == 16

            c0 = pb.rows[0]
            q_new = type(c0)(group_size=64, bits=8)
            assert type(q_new) is QuantizedKVCache
            q_det = type(c0).from_state(c0.state, c0.meta_state)
            assert type(q_det) is QuantizedKVCache
            with pytest.raises(ValueError):
                c0.prefix_cache_restore(
                    {"state": q_det.state, "meta_state": ("16", "32", "4")}
                )
            c0.prefix_cache_restore({"state": (None, None), "meta_state": None})
            assert c0.offset == 0

            k_w, v_w = _rand_kv(1, 2, 16, 64, seed=921)
            r_w = PagedQuantizedKVCache.create(qp, qp.create_lease(), 0, group_size=64, bits=8)
            r_c = PagedQuantizedKVCache.create(qp, qp.create_lease(), 0, group_size=64, bits=8)
            r_w.update_and_fetch(k_w, v_w)
            pb_mix = PagedBatchQuantizedKVCache(
                qp, 0, [r_w, r_c], group_size=64, bits=8, left_padding=[0, 16]
            )
            assert pb_mix._idx == 16
            assert pb_mix._query_left_pad == [0, 0]

            k_fb, v_fb = _rand_kv(1, 2, 20, 64, seed=922)
            r_fb = PagedQuantizedKVCache.create(qp, qp.create_lease(), 0, group_size=64, bits=8)
            r_fb.update_and_fetch(k_fb, v_fb)
            mx.eval(*r_fb.pool_eval_arrays())
            dense_fb = r_fb._fall_back_dense()
            assert dense_fb.offset == 20
            release_prompt_cache([pb, pb_mix, r_fb])
            qp.drain()
            assert qp.live_page_count() == 0
        finally:
            qp.close()

    def test_release_prompt_cache_exclude_and_shared_lease_restore(self):
        qp = _make_uniform_pool(num_layers=3, bits=8, group_size=64)
        try:
            lease = qp.create_lease()
            l0 = PagedQuantizedKVCache.create(qp, lease, 0, group_size=64, bits=8)
            l1 = PagedQuantizedKVCache.create(qp, lease, 1, group_size=64, bits=8)
            l2 = PagedKVCache.create(qp, lease, 2)
            k, v = _rand_kv(1, 2, 32, 64, seed=930)
            for layer in (l0, l1, l2):
                layer.update_and_fetch(k, v)
            mx.eval(*(a for layer in (l0, l1, l2) for a in layer.pool_eval_arrays()))

            b0 = PagedBatchQuantizedKVCache(qp, 0, [l0], group_size=64, bits=8)
            b1 = PagedBatchQuantizedKVCache(qp, 1, [l1], group_size=64, bits=8)
            release_prompt_cache([b0], exclude=[b1])
            assert lease.released is False

            l0.restore_dense_kv(k, v, 32)
            l1.restore_dense_kv(k, v, 32)
            l2.restore_dense_kv(k, v, 32)
            assert l0.offset == 32 and l1.offset == 32 and l2.offset == 32
            assert l0.lease.committed == 32

            sp0 = l0.capture_l0_span()
            sp1 = l1.capture_l0_span()
            sp2 = l2.capture_l0_span()
            assert sp0 is not None and sp1 is not None and sp2 is not None
            assert sp0.span is sp1.span and sp1.span is sp2.span
            from gmlx.cache.prefix_cache import SpecPrefixCache

            l0_cache = SpecPrefixCache(max_bytes=64 * 1024 * 1024)
            l0_cache.store(
                mx.array([1, 2, 3], dtype=mx.int32),
                [l0, l1, l2],
                mx.zeros((1, 1, 4), dtype=mx.float16),
            )
            single_span_bytes = sp0.span.nbytes
            sp0.release()
            sp1.release()
            sp2.release()
            l0_cache.evict_bytes(single_span_bytes)
            assert l0_cache.evict_bytes(1) == 0
            l0_cache.clear()
            release_prompt_cache([l0, l1, l2])
            qp.drain()
            assert qp.live_page_count() == 0
        finally:
            qp.close()

    def test_kvarn_restore_oom_dense_sync_multilayer_trim_and_batch_guards(
        self, monkeypatch
    ):
        _need_kvarn_pool_ops()
        from gmlx.cache.page_pool import PagePoolOutOfMemoryError

        kp = _make_kvarn_pool(num_layers=2, k_bits=6, v_bits=6, tail_tokens=128)
        try:
            kl = kp.create_lease()
            c0 = PagedKVarNKVCache.create(kp, kl, 0, k_bits=6, v_bits=6, tail_tokens=128)
            c1 = PagedKVarNKVCache.create(kp, kl, 1, k_bits=6, v_bits=6, tail_tokens=128)
            k_long, v_long = _rand_kv(1, 2, 400, 128, seed=940)
            c0.update_and_fetch(k_long, v_long)
            c1.update_and_fetch(k_long, v_long)
            mx.eval(*c0.pool_eval_arrays(), *c1.pool_eval_arrays())
            assert c0.n_sealed == 2 and c1.n_sealed == 2
            assert c0.trim(100) == 100
            assert c1.trim(100) == 100
            assert c0.n_sealed == 1 and c1.n_sealed == 1
            release_prompt_cache([c0, c1])

            dense_src = KVarNKVCache(k_bits=6, v_bits=6, tail_tokens=128)
            k7, v7 = _rand_kv(1, 2, 400, 128, seed=941)
            dense_src.update_and_fetch(k7, v7)
            mx.eval(*dense_src.state)

            kl_oom = kp.create_lease()
            c_oom = PagedKVarNKVCache.create(kp, kl_oom, 0, k_bits=6, v_bits=6, tail_tokens=128)

            def _raise_oom(*args, **kwargs):
                raise PagePoolOutOfMemoryError("full")

            monkeypatch.setattr(kp, "admit_lease", _raise_oom)
            c_oom.restore_dense_kvarn(dense_src)
            assert c_oom._dense_fallback is True
            assert c_oom.offset == 400
            snap = c_oom.snapshot_cursor()
            k_step, v_step = _rand_kv(1, 2, 5, 128, seed=942)
            c_oom.update_and_fetch(k_step, v_step)
            assert c_oom.offset == 405
            c_oom.restore_cursor(snap)
            assert c_oom.offset == 400
            c_oom.restore_dense_kvarn(dense_src)
            assert c_oom.offset == 400

            kl_a, kl_b = kp.create_lease(), kp.create_lease()
            pb_cold = PagedBatchKVarNKVCache(
                kp, 0, [kl_a, kl_b], [0, 12], k_bits=6, v_bits=6, tail_tokens=128
            )
            assert isinstance(pb_cold.row_cache(1), PagedKVarNKVCache)
            pb_fb = PagedBatchKVarNKVCache(
                kp, 0, [kp.create_lease()], [0], k_bits=6, v_bits=6, tail_tokens=128
            )
            pb_fb._dense_fallback = True
            pb_fb._dense = BatchKVarNKVCache([0], k_bits=6, v_bits=6, tail_tokens=128)
            pb_fb.restore_shadow_padding(mx.array([0], dtype=mx.int32), 8)
            assert int(pb_fb._idx) == 8
            pb_other = PagedBatchKVarNKVCache(
                kp, 1, [kl_a, kl_b], [0, 12], k_bits=6, v_bits=6, tail_tokens=128
            )
            release_prompt_cache([pb_cold], exclude=[pb_other])
            assert pb_cold not in kl_a.live_batch_owners()
            release_prompt_cache([pb_other])
            kp.drain()
        finally:
            kp.close()

    def test_muse_glimmer_kvarn_serve_helpers_and_policy_guards(self, monkeypatch):
        from gmlx.cache.kvarn_cache import KVarNView
        from gmlx.cache.kvarn_serve import _kvarn_kv_pool_eligible
        from gmlx.cache.paged_kv import restore_disk_layers_to_paged
        from gmlx.gen import prefill_decay as _pd
        from gmlx.memory import policy as _policy
        from gmlx.memory import reclaim as _rec
        from gmlx.models.muse_glimmer.model import _cache_claims_fa_verify_pre
        from gmlx.spec.helpers import _is_kv_view

        qc = QuantizedKVCache(group_size=64, bits=8)
        kq_in, vq_in = _rand_kv(1, 2, 16, 64, seed=950)
        qc.update_and_fetch(kq_in, vq_in)
        assert _cache_claims_fa_verify_pre(qc, 1, 1, mx.float16, 4, 2, 64, None) is False
        assert _is_kv_view(KVarNView(qc, "k")) is True
        assert _is_kv_view(kq_in) is False

        stub_b = types.SimpleNamespace(draft_model=object(), draft_kind="eagle3")
        assert _kvarn_kv_pool_eligible(stub_b, {}) is False
        assert _kvarn_kv_pool_eligible(types.SimpleNamespace(), {"kv_key_bits": 8}) is False
        assert _kvarn_kv_pool_eligible(types.SimpleNamespace(), {"draft_kind": "mtp"}) is True

        qp = _make_uniform_pool(num_layers=3, bits=8, group_size=64)
        try:
            ks = [_rand_kv(1, 2, 16, 64, seed=960 + i)[0] for i in range(3)]
            vs = [_rand_kv(1, 2, 16, 64, seed=970 + i)[1] for i in range(3)]
            with pytest.raises(ValueError, match="unsupported_mask"):
                restore_disk_layers_to_paged(qp, ks, vs, 16)
            qp.drain()
            assert qp.live_page_count() == 0
        finally:
            qp.close()

        fake_kpool = types.SimpleNamespace(
            supports_paged_view=True,
            pool_kind="kvarn",
            boot_per_token_bytes=100.0,
            window_pool=None,
            kvarn_pool=None,
            reclaimable_room_bytes=lambda: 10_000_000,
            os_reclaimable_bytes=lambda: 0,
        )
        fake_dpool = types.SimpleNamespace(
            supports_paged_view=True,
            pool_kind="dense",
            boot_per_token_bytes=200.0,
            window_pool=None,
            kvarn_pool=fake_kpool,
            reclaimable_room_bytes=lambda: 10_000_000,
            os_reclaimable_bytes=lambda: 0,
        )
        fake_gen = types.SimpleNamespace(
            kv_pool=fake_dpool,
            model=types.SimpleNamespace(),
            prefill_step_size=512,
            _generation_batch=types.SimpleNamespace(uids=[1], prompt_cache=[]),
            _kq_admit_kv_rates={"_boot:None": {"rate": 1000.0, "window": None}},
            _kq_admit_live_bytes=0.0,
            _kq_admit_rect_live_bytes=0.0,
            _kq_admit_live_depth=0,
            _kq_admit_spec_shared=0.0,
            _kq_admit_spec_row_const=0.0,
        )
        monkeypatch.setattr(_policy, "batch_rows", lambda _g: 0)
        monkeypatch.setattr(
            _policy._ceiling, "split_headroom_bytes", lambda: 100_000_000.0
        )
        monkeypatch.setattr(_policy, "join_reserve_bytes", lambda *a, **kw: 0.0)
        monkeypatch.setattr(_pd, "score_transient_bytes", lambda *a, **kw: 0.0)
        monkeypatch.setattr(
            _rec, "split_admission", lambda _m, _kn, _tr, h, **_kw: (h, None)
        )
        proj = _policy.project_admission(fake_gen, [(1, [0] * 100, 0)])
        assert proj is not None
        assert proj[0] >= 70_000.0

    def test_dequantize_exact_row_detaches_held_fp16_and_mtp_verify_single_forward(self):
        from gmlx.spec.helpers import _mtp_verify_without_logits
        from gmlx.spec.kv_quant import dequantize_exact_row

        qp = _make_uniform_pool(num_layers=3, bits=8, group_size=64)
        try:
            lease = qp.create_lease()
            l0 = PagedQuantizedKVCache.create(qp, lease, 0, group_size=64, bits=8)
            l1 = PagedQuantizedKVCache.create(qp, lease, 1, group_size=64, bits=8)
            l2 = PagedKVCache.create(qp, lease, 2)
            k, v = _rand_kv(1, 2, 16, 64, seed=980)
            for layer in (l0, l1, l2):
                layer.update_and_fetch(k, v)
            mx.eval(*(a for layer in (l0, l1, l2) for a in layer.pool_eval_arrays()))
            deq = dequantize_exact_row([l0, l1, l2])
            assert all(type(c) is KVCache for c in deq)
            release_prompt_cache([l0, l1, l2], exclude=deq)
            assert lease.released is True
            qp.drain()
            assert qp.live_page_count() == 0
        finally:
            qp.close()

        calls = [0]

        class _FakeLM(nn.Module):
            def __init__(self):
                super().__init__()
                self.model = self._fwd

            def _fwd(self, x, cache=None, shared_kv_sink=None, skip_final_norm=False):
                calls[0] += 1
                return mx.zeros((1, 1, 4), dtype=mx.float16)

        res = _mtp_verify_without_logits(
            _FakeLM(), mx.array([[1]], dtype=mx.int32), [KVCache()]
        )
        assert res is not None and calls[0] == 1

    def test_pool_tg_probe_kvarn_span_copy_shadow_starts_and_l0_invalidation(
        self, monkeypatch
    ):
        import mlx_kquant as kq
        from gmlx.cache import paged_sdpa as _psdpa
        from gmlx.cache.paged_kv import restore_disk_layers_to_paged
        from tests import helpers as _helpers

        # Threadgroup probe keys on device/kq/variant, parses pipeline limits,
        # and does not poison cache on unrelated errors.
        isolated_limits: dict = {}
        monkeypatch.setattr(_psdpa, "_pool_tg_limits", isolated_limits)
        if (
            _helpers._real_apple_gpu()
            and mx.default_device() == mx.gpu
            and kq_has_paged_batch_ops()
        ):
            assert _psdpa._pool_tg_ok(kq, mx.float16, 128, 1, 1, is_kv8=False) is True
            assert _psdpa._pool_tg_ok(kq, mx.float16, 128, 1, 1, is_kv8=True) is True
            k_fp = (mx.gpu, id(kq), mx.float16, 128, 16, False, False, 1)
            k_q8 = (mx.gpu, id(kq), mx.float16, 128, 32, False, True, 1)
            assert isolated_limits[k_fp] >= 32
            assert isolated_limits[k_q8] >= 32
            assert _psdpa._parse_pipeline_limit(
                "threadgroup of 512 threads exceeds this GPU's pipeline limit (384)."
            ) == 384

            class _FakeCompileFailKQ:
                KVStream = kq.KVStream
                KVPoolRef = kq.KVPoolRef

                @staticmethod
                def sdpa_decode_gqa_pool(*args, **kwargs):
                    raise RuntimeError("Cannot eval inside a compiled function")

            fake_kq = _FakeCompileFailKQ()
            assert _psdpa._pool_tg_ok(fake_kq, mx.float16, 128, 16, 1, is_kv8=False) is False
            assert not any(k[1] == id(fake_kq) for k in isolated_limits)

        # restore_shadow_padding records unconsumed cold left-padding in starts.
        db = BatchKVarNKVCache([9, 0], k_bits=6, v_bits=6, tail_tokens=128)
        db.restore_shadow_padding(mx.array([-9, 0], dtype=mx.int32), 8)
        assert db.starts == [1, 0] and db.ends == [0, 0] and db._idx == 8

        # _l0_capture_group invalidates on append, trim, and release;
        # restore_dense_kv(..., 0) resets populated shared lease;
        # restore_disk_layers_to_paged releases lease on refused layer.
        qp = _make_uniform_pool(num_layers=2, bits=8, group_size=64)
        try:
            lease = qp.create_lease()
            l0 = PagedQuantizedKVCache.create(qp, lease, 0, group_size=64, bits=8)
            k, v = _rand_kv(1, 2, 16, 64, seed=990)
            l0.update_and_fetch(k, v)
            mx.eval(*l0.pool_eval_arrays())
            sp = l0.capture_l0_span()
            assert sp is not None and lease._l0_capture_group is not None
            sp.release()
            l0.trim(4)
            assert lease._l0_capture_group is None
            l0.restore_dense_kv(k, v, 0)
            assert l0.offset == 0 and not lease.admitted

            qp.refuse_layer(0)
            with pytest.raises(ValueError, match="refused"):
                restore_disk_layers_to_paged(
                    qp,
                    [k, k],
                    [v, v],
                    16,
                    kv_quant_config={"bits": 8, "group_size": 64},
                )
            qp.drain()
            assert qp.pool_unclosed_leases == 0
        finally:
            qp.close()

        # KVarNPageSpan.to_dense_kvarn() does not alias stored side buffers.
        if mx.default_device() == mx.gpu and mx.metal.is_available() and kq_has_paged_kvarn_ops():
            kp = _make_kvarn_pool(num_layers=1, k_bits=6, v_bits=6, tail_tokens=128)
            try:
                kl = kp.create_lease()
                ck = PagedKVarNKVCache.create(kp, kl, 0, k_bits=6, v_bits=6, tail_tokens=128)
                k1, v1 = _rand_kv(1, 2, 64, 128, seed=991)
                ck.update_and_fetch(k1, v1)
                mx.eval(*ck.pool_eval_arrays())
                ksp = ck.capture_kvarn_span()
                assert ksp is not None
                orig_tail = mx.array(ksp.tail_k)
                mx.eval(orig_tail)
                dense_copy = ksp.to_dense_kvarn()
                k_mut, v_mut = _rand_kv(1, 2, 4, 128, seed=992)
                dense_copy.update_and_fetch(k_mut, v_mut)
                mx.eval(*dense_copy.state)
                assert _max_abs_diff(ksp.tail_k, orig_tail) == 0.0
                ksp.release()
                release_prompt_cache([ck])
                kp.drain()
                assert kp.live_page_count() == 0
            finally:
                kp.close()

    def test_extend_and_join_dense_with_fallback_paged_kvarn_and_quant_promotion(self):
        from gmlx._vendor.mlx_vlm.generate import ar as _ar
        from gmlx.cache.apc_pooling import install_batched_cachelist_admission
        from gmlx.spec.speculative import _join_injected_caches

        if mx.default_device() == mx.gpu and mx.metal.is_available() and kq_has_paged_kvarn_ops():
            kp = _make_kvarn_pool(num_layers=1, k_bits=6, v_bits=6, tail_tokens=128)
            try:
                def _make_dense_kvarn_batch(seed: int) -> BatchKVarNKVCache:
                    b = BatchKVarNKVCache([0], k_bits=6, v_bits=6, tail_tokens=128)
                    k, v = _rand_kv(1, 2, 32, 128, seed=seed)
                    b.update_and_fetch(k, v)
                    mx.eval(*b.state)
                    return b

                def _make_fallback_paged_kvarn_batch(seed: int) -> PagedBatchKVarNKVCache:
                    ls = kp.create_lease()
                    pb = PagedBatchKVarNKVCache(
                        kp, 0, [ls], [0], k_bits=6, v_bits=6, tail_tokens=128
                    )
                    k, v = _rand_kv(1, 2, 32, 128, seed=seed)
                    pb.update_and_fetch(k, v)
                    pb._switch_batch_to_dense()
                    return pb

                def _make_active_paged_kvarn_batch(seed: int) -> PagedBatchKVarNKVCache:
                    ls = kp.create_lease()
                    pb = PagedBatchKVarNKVCache(
                        kp, 0, [ls], [0], k_bits=6, v_bits=6, tail_tokens=128
                    )
                    # >256 tokens so sealed record pages are actually admitted in kp.
                    k, v = _rand_kv(1, 2, 320, 128, seed=seed)
                    pb.update_and_fetch(k, v)
                    mx.eval(*pb.pool_eval_arrays())
                    assert pb.n_sealed_row(0) >= 1 and ls.admitted is True
                    return pb

                # Direct BatchKVarNKVCache.extend unwraps _dense_fallback partner.
                da = _make_dense_kvarn_batch(1001)
                fb1 = _make_fallback_paged_kvarn_batch(1002)
                da.extend(fb1)
                assert len(da.ends) == 2

                # PagedBatchKVarNKVCache(_dense_fallback=True).extend(active) releases other.
                fb2 = _make_fallback_paged_kvarn_batch(1003)
                act_other = _make_active_paged_kvarn_batch(1004)
                act_lease = act_other.leases[0]
                fb2.extend(act_other)
                assert len(fb2.ends) == 2 and act_lease.released is True

                # Stock ar._extend_cache and apc_pooling._extend_cache: dense + fallback
                # and active paged + fallback both succeed cleanly.
                orig_extend = _ar._extend_cache
                try:
                    for use_pooled in (False, True):
                        if use_pooled:
                            install_batched_cachelist_admission()
                        ext_1 = _ar._extend_cache(
                            [_make_dense_kvarn_batch(1005)],
                            [_make_fallback_paged_kvarn_batch(1006)],
                        )
                        assert type(ext_1[0]) is BatchKVarNKVCache and len(ext_1[0].ends) == 2
                        ext_2 = _ar._extend_cache(
                            [_make_active_paged_kvarn_batch(1007)],
                            [_make_fallback_paged_kvarn_batch(1008)],
                        )
                        assert type(ext_2[0]) is BatchKVarNKVCache and len(ext_2[0].ends) == 2
                finally:
                    _ar._extend_cache = orig_extend

                # Speculative _join_injected_caches: dense + fallback succeeds.
                live_s = [_make_dense_kvarn_batch(1009)]
                inj_s = [_make_fallback_paged_kvarn_batch(1010)]
                _join_injected_caches(live_s, inj_s)
                assert type(live_s[0]) is BatchKVarNKVCache and len(live_s[0].ends) == 2

                kp.drain()
                assert kp.live_page_count() == 0
            finally:
                kp.close()

        # Single-row dense QuantizedKVCache promotes cleanly in both stock
        # ar._extend_cache and apc_pooling._extend_cache, and _kq_lone_warm_cache
        # declines dense QuantizedKVCache when kv_bits=8.
        kq1, vq1 = _rand_kv(1, 2, 16, 64, seed=1011)
        kq2, vq2 = _rand_kv(1, 2, 12, 64, seed=1012)
        orig_ext_q = _ar._extend_cache
        try:
            for use_pooled_q in (False, True):
                if use_pooled_q:
                    install_batched_cachelist_admission()
                q1 = QuantizedKVCache(group_size=64, bits=8)
                q2 = QuantizedKVCache(group_size=64, bits=8)
                q1.update_and_fetch(kq1, vq1)
                q2.update_and_fetch(kq2, vq2)
                ext_q = _ar._extend_cache([q1], [q2])
                assert isinstance(ext_q[0], BatchQuantizedKVCache)
                assert int(ext_q[0].batch_size) == 2
        finally:
            _ar._extend_cache = orig_ext_q

        qp = _make_uniform_pool(num_layers=2, bits=8, group_size=64)
        try:
            gen_stub = types.SimpleNamespace(
                kv_bits=8,
                kv_group_size=64,
                kv_quant_scheme="uniform",
                draft_model=None,
                kv_pool=qp,
                model=types.SimpleNamespace(),
                _generation_batch=None,
                unprocessed_prompts=[],
            )
            dense_warm_pick = [{"warm_cache": [q1, KVCache()], "prefix_len": 16}]
            assert _ar.BatchGenerator._kq_lone_warm_cache(gen_stub, dense_warm_pick) is None

            # Partial-extend failure releases ingested leases without touching cache_a.
            la = qp.create_lease()
            ca0 = PagedQuantizedKVCache.create(qp, la, 0, group_size=64, bits=8)
            ca0.update_and_fetch(kq1, vq1)
            mx.eval(*ca0.pool_eval_arrays())
            cb0 = BatchQuantizedKVCache([0], group_size=64, bits=8)
            cb0.update_and_fetch(kq2, vq2)

            class _BadLayer:
                pass

            with pytest.raises((ValueError, AttributeError)):
                _ar._extend_cache([ca0, _BadLayer()], [cb0, _BadLayer()])
            assert la.released is False
            release_prompt_cache([ca0])
            qp.drain()
            assert qp.live_page_count() == 0
        finally:
            qp.close()

    def test_cold_boot_uniform_kv8_disk_restore_through_block_and_ckpt_callers(
        self, tmp_path: Path, monkeypatch
    ):
        from gmlx._vendor.mlx_vlm import apc as _apc
        from gmlx.cache.apc_manager import GmlxAPCManager
        from gmlx.cache.paged_kv import (
            build_page_pool_for_model,
            restore_disk_layers_to_paged,
        )
        from gmlx.cache.snapshot import ckpt_lookup, ckpt_store

        class _UnsupModel(nn.Module):
            def __init__(self):
                super().__init__()
                self.layers = [object() for _ in range(6)]
                self.args = types.SimpleNamespace(
                    model_type="llama",
                    max_position_embeddings=4096,
                    num_hidden_layers=6,
                    num_key_value_heads=2,
                    head_dim=64,
                )

            def make_cache(self):
                out = [KVCache() for _ in range(6)]
                out[1].kv_quant_unsupported = True
                return out

        monkeypatch.setenv("GMLX_KV_PAGED", "kv8")
        model = _UnsupModel()
        pol_s = resolve_kv_quant_policy(
            model.make_cache(),
            kv_bits=8,
            kv_group_size=64,
            scheme="uniform",
            mode="single",
            head_dim=64,
        )
        pol = ServeKvPolicy(pol_s, pol_s)
        pool = build_page_pool_for_model(model, kv_policy=pol)
        assert pool is not None
        assert pool.kv_quant_config["unsupported_mask"] == (
            False,
            True,
            False,
            False,
            False,
            False,
        )
        try:
            ks = [_rand_kv(1, 2, 16, 64, seed=1100 + i)[0] for i in range(6)]
            vs = [_rand_kv(1, 2, 16, 64, seed=1110 + i)[1] for i in range(6)]
            mx.eval(*ks, *vs)

            # Cold-boot block disk restore (layer_streams all None) succeeds paged
            # and honors both interior kv_quant_unsupported and held-fp16 tail.
            assert all(pool.layer_streams(i) is None for i in range(6))
            warm_blk = _apc.make_warm_kv_cache_from_layers(
                ks,
                vs,
                16,
                kv_quant_config={"bits": 8, "group_size": 64},
                kv_pool=pool,
            )
            assert [type(c) for c in warm_blk] == [
                PagedQuantizedKVCache,
                PagedKVCache,
                PagedQuantizedKVCache,
                PagedQuantizedKVCache,
                PagedQuantizedKVCache,
                PagedKVCache,
            ]
            assert getattr(warm_blk[1], "kv_quant_unsupported", False) is True
            release_prompt_cache(warm_blk)
            pool.drain()
        finally:
            pool.close()

        # Cold-boot checkpoint disk lookup on a fresh 6-layer uniform pool restores
        # 5 paged kv8 + 1 paged fp16; under OOM fallback it restores dense
        # QuantizedKVCache + KVCache (never plain fp16 for all 6 layers).
        pool2 = _make_uniform_pool(num_layers=6, bits=8, group_size=64)
        disk = _apc.DiskBlockStore(
            tmp_path / "kv8_ckpt_disk", namespace="kv8_ckpt", num_workers=1
        )
        mgr = GmlxAPCManager(num_blocks=64, block_size=16, disk=disk)
        mgr._disk_min_free_ram_bytes = 0
        mgr.kv_pool = pool2
        try:
            src_caches: list[Any] = []
            for i in range(6):
                kc = KVCache()
                kc.update_and_fetch(ks[i], vs[i])
                src_caches.append(kc)
            arr = ArraysCache(size=1)
            arr.cache[0] = mx.array([[1.0]], dtype=mx.float16)
            mx.eval(arr.cache[0])
            src_caches.append(arr)
            ids = list(range(1, 17))
            assert ckpt_store(mgr, ids, src_caches, skeleton_disk=True) > 0
            disk.flush()
            mgr._kq_ckpt_records.clear()

            assert all(pool2.layer_streams(i) is None for i in range(6))
            hit, hlen = ckpt_lookup(mgr, ids + [999], extra_hash=0)
            assert hit is not None and hlen == 16
            assert [type(c) for c in hit[:6]] == [
                PagedQuantizedKVCache,
                PagedQuantizedKVCache,
                PagedQuantizedKVCache,
                PagedQuantizedKVCache,
                PagedQuantizedKVCache,
                PagedKVCache,
            ]
            release_prompt_cache(hit)

            # Force OOM on pool2: dense fallback must quantize layers 0..4.
            from gmlx.cache.page_pool import PagePoolOutOfMemoryError

            def _oom(*args, **kwargs):
                raise PagePoolOutOfMemoryError("full")

            monkeypatch.setattr(pool2, "admit_lease", _oom)
            hit_fb, hlen_fb = ckpt_lookup(mgr, ids + [999], extra_hash=0)
            assert hit_fb is not None and hlen_fb == 16
            assert [type(c) for c in hit_fb[:6]] == [
                QuantizedKVCache,
                QuantizedKVCache,
                QuantizedKVCache,
                QuantizedKVCache,
                QuantizedKVCache,
                KVCache,
            ]
            mgr.clear()
            pool2.drain()
        finally:
            disk.close()
            pool2.close()

        # Raw restore_disk_layers_to_paged with n_layers <= 2 and no unsupported_mask
        # still rejects ambiguous unbound layers.
        qp2 = _make_uniform_pool(num_layers=2, bits=8, group_size=64)
        try:
            with pytest.raises(ValueError, match="unsupported_mask"):
                restore_disk_layers_to_paged(qp2, ks[:2], vs[:2], 16)
            qp2.drain()
        finally:
            qp2.close()

    def test_prepare_capacity_multi_row_kvarn_oom_and_min_safe_trim_after_merge(
        self, monkeypatch
    ):
        _need_kvarn_pool_ops()
        from gmlx.cache.page_pool import PagePoolOutOfMemoryError
        from gmlx.cache.paged_kv import prepare_paged_capacity

        kp = _make_kvarn_pool(num_layers=2, k_bits=6, v_bits=6, tail_tokens=128)
        try:
            # Multi-row PagedBatchKVarNKVCache hitting OOM on row 0 skips already
            # released row 1 lease without raising RuntimeError.
            l0, l1 = kp.create_lease(), kp.create_lease()
            pb0 = PagedBatchKVarNKVCache(
                kp, 0, [l0, l1], [0, 0], k_bits=6, v_bits=6, tail_tokens=128
            )
            pb1 = PagedBatchKVarNKVCache(
                kp, 1, [l0, l1], [0, 0], k_bits=6, v_bits=6, tail_tokens=128
            )
            k_in, v_in = _rand_kv(2, 2, 200, 128, seed=1120)
            pb0.update_and_fetch(k_in, v_in)
            pb1.update_and_fetch(k_in, v_in)

            def _oom(*args, **kwargs):
                raise PagePoolOutOfMemoryError("full")

            monkeypatch.setattr(kp, "admit_lease", _oom)
            prepare_paged_capacity([pb0, pb1], 200)
            assert pb0._dense_fallback is True and pb1._dense_fallback is True
            assert l0.released is True and l1.released is True
            kp.drain()
        finally:
            kp.close()

        # Pre-merge single-row PagedKVarNKVCache and live row_cache(0) view in
        # lease._layers must not defeat _min_safe_trim_target on batch trim.
        kp2 = _make_kvarn_pool(num_layers=2, k_bits=6, v_bits=6, tail_tokens=128)
        try:
            ls = kp2.create_lease()
            s0 = PagedKVarNKVCache.create(kp2, ls, 0, k_bits=6, v_bits=6, tail_tokens=128)
            s1 = PagedKVarNKVCache.create(kp2, ls, 1, k_bits=6, v_bits=6, tail_tokens=128)
            k_long, v_long = _rand_kv(1, 2, 400, 128, seed=1121)
            s0.update_and_fetch(k_long, v_long)
            s1.update_and_fetch(k_long, v_long)
            mx.eval(*s0.pool_eval_arrays(), *s1.pool_eval_arrays())
            b0 = PagedBatchKVarNKVCache.merge([s0])
            b1 = PagedBatchKVarNKVCache.merge([s1])
            borrowed = b0.row_cache(0)
            assert s0.n_sealed == 2 and borrowed.n_sealed == 2
            b0.trim(100)
            b1.trim(100)
            assert b0.n_sealed_row(0) == 1 and b1.n_sealed_row(0) == 1
            assert ls.offset == 128 and ls.trimmed is True
            release_prompt_cache([b0, b1])
            del borrowed, s0, s1
            kp2.drain()
            assert kp2.live_page_count() == 0
        finally:
            kp2.close()

    def test_trim_to_zero_admitted_restore_mixed_l0_and_bound_layer_fallback(self):
        # 1. Trim-to-0 admitted lease reset on PagedQuantizedKVCache & PagedKVCache,
        # plus mixed _SPAN_TAG + dense restore preserving earlier sibling layers,
        # plus _fall_back_dense on an already-bound layer not refusing the pool layer.
        qp = _make_uniform_pool(num_layers=2, bits=8, group_size=64)
        try:
            ls = qp.create_lease()
            q0 = PagedQuantizedKVCache.create(qp, ls, 0, group_size=64, bits=8)
            f1 = PagedKVCache.create(qp, ls, 1)
            k1, v1 = _rand_kv(1, 2, 32, 64, seed=1130)
            q0.update_and_fetch(k1, v1)
            f1.update_and_fetch(k1, v1)
            mx.eval(*q0.pool_eval_arrays(), *f1.pool_eval_arrays())
            sp0 = q0.capture_l0_span()
            assert sp0 is not None
            q0.trim(32)
            f1.trim(32)
            assert ls.admitted is True and q0.offset == 0 and f1.offset == 0
            k2, v2 = _rand_kv(1, 2, 16, 64, seed=1131)
            q0.restore_dense_kv(k2, v2, 16)
            f1.restore_dense_kv(k2, v2, 16)
            assert q0.offset == 16 and f1.offset == 16
            # Original captured span must still hold k1 (no in-place overwrite).
            sp_k, _, sp_off = sp0.materialize()
            assert sp_off == 32
            q_ref = QuantizedKVCache(group_size=64, bits=8)
            q_ref.update_and_fetch(k1, v1)
            assert _max_abs_diff(sp_k[0], q_ref.keys[0][..., :32, :]) == 0.0

            # Mixed _SPAN_TAG (layer 0) + dense restore (layer 1) preserves layer 0.
            ls_mix = qp.create_lease()
            m0 = PagedQuantizedKVCache.create(qp, ls_mix, 0, group_size=64, bits=8)
            m1 = PagedKVCache.create(qp, ls_mix, 1)
            m0.restore_l0_span(sp0)
            m1.restore_dense_kv(k1, v1, 32)
            assert m0.offset == 32 and m1.offset == 32
            mk0, _ = m0.dequantize_for_apc()
            assert mk0 is not None and int(mk0.shape[2]) == 32
            sp0.release()

            # _fall_back_dense on already-bound layer 0 must NOT refuse layer 0.
            q0._fall_back_dense()
            assert qp.is_layer_refused(0) is False
            assert object.__getattribute__(q0, "_run_views") is None
            release_prompt_cache([q0, f1, m0, m1])
            qp.drain()
            assert qp.live_page_count() == 0
        finally:
            qp.close()

        # 2. Trim-to-0 admitted lease reset on PagedKVarNKVCache restore_kvarn_span
        # and restore_dense_kvarn, plus state/meta_state fallback sync.
        if mx.default_device() == mx.gpu and mx.metal.is_available() and kq_has_paged_kvarn_ops():
            kp = _make_kvarn_pool(num_layers=1, k_bits=6, v_bits=6, tail_tokens=128)
            try:
                ls_a = kp.create_lease()
                ca = PagedKVarNKVCache.create(kp, ls_a, 0, k_bits=6, v_bits=6, tail_tokens=128)
                k_a, v_a = _rand_kv(1, 2, 320, 128, seed=1132)
                ca.update_and_fetch(k_a, v_a)
                mx.eval(*ca.pool_eval_arrays())
                ksp = ca.capture_kvarn_span()
                assert ksp is not None

                ca.trim(320)
                assert ls_a.admitted is True and ca.offset == 0 and ca.n_sealed == 0
                ca.restore_kvarn_span(ksp)
                assert ls_a.admitted is False and ls_a.pending_span is ksp.span
                ra, _ = ca._raw_single()
                assert int(ra.shape[2]) == 320

                # Bound-layer _fall_back_dense must not refuse layer 0.
                dense_src = ca._detached_dense_copy()
                ca._fall_back_dense()
                assert kp.is_layer_refused(0) is False
                ca.state = dense_src.state
                ca.meta_state = dense_src.meta_state
                assert ca.offset == 320 and ca._dense.offset == 320

                ls_b = kp.create_lease()
                cb = PagedKVarNKVCache.create(kp, ls_b, 0, k_bits=6, v_bits=6, tail_tokens=128)
                with pytest.raises(TypeError):
                    cb.meta_state = dense_src.meta_state
                cb.restore_dense_kvarn(dense_src)
                assert cb.offset == 320 and ls_b.committed == 128
                ksp.release()
                release_prompt_cache([ca, cb])
                kp.drain()
                assert kp.live_page_count() == 0
            finally:
                kp.close()

    def test_kvarn_decline_pool_preservation_and_prompt_batch_pool_gating(
        self, monkeypatch
    ):
        from gmlx._vendor.mlx_vlm.generate import ar as _ar
        from gmlx.cache.kvarn_serve import install_kvarn_serve
        from gmlx.cache.paged_kv import build_page_pool_for_model

        class _HybridDeclineModel(nn.Module):
            def __init__(self):
                super().__init__()
                self.layers = [object() for _ in range(6)]
                self.args = types.SimpleNamespace(
                    model_type="gemma3",
                    max_position_embeddings=4096,
                    num_hidden_layers=6,
                    num_key_value_heads=2,
                    head_dim=64,
                )

            def make_cache(self):
                return [
                    KVCache(),
                    RotatingKVCache(max_size=128, keep=0),
                    KVCache(),
                    KVCache(),
                    RotatingKVCache(max_size=128, keep=0),
                    KVCache(),
                ]

        install_kvarn_serve()
        model = _HybridDeclineModel()

        # Under GMLX_KV_PAGED=dense with kvarn policy, dense_pool is sized only
        # for held-fp16 layers and must NOT be expanded to all N layers when
        # kvarn_batch_policy declines.
        pol_k = resolve_kv_quant_policy(
            model.make_cache(),
            kv_bits=6,
            kv_group_size=64,
            scheme="kvarn",
            mode="single",
            head_dim=128,
        )
        pol_kv = ServeKvPolicy(pol_k, pol_k)
        monkeypatch.setenv("GMLX_KV_PAGED", "dense")
        d_pool = build_page_pool_for_model(model, kv_policy=pol_kv)
        assert d_pool is not None and getattr(d_pool, "_kvarn_held_fp16_only", False) is True
        orig_nl = d_pool.num_layers
        try:
            declined = _ar._make_cache(
                model, [0, 0], kv_quant_scheme="kvarn", kv_pool=d_pool
            )
            assert d_pool.num_layers == orig_nl
            assert all(not getattr(c, "is_paged", False) for c in declined)
        finally:
            d_pool.close()

        # Under GMLX_KV_PAGED=all when KVarN declines, window_pool still wraps
        # rotating layers while held-fp16 dense_pool stays untouched.
        if mx.default_device() == mx.gpu and mx.metal.is_available() and kq_has_paged_kvarn_ops():
            monkeypatch.setenv("GMLX_KV_PAGED", "all")
            all_pool = build_page_pool_for_model(model, kv_policy=pol_kv)
            assert all_pool is not None and all_pool.window_pool is not None
            try:
                declined_all = _ar._make_cache(
                    model, [0, 0], kv_quant_scheme="kvarn", kv_pool=all_pool
                )
                assert not getattr(declined_all[0], "is_paged", False)
                assert getattr(declined_all[1], "is_paged_window", False) is True
                release_prompt_cache(declined_all)
                all_pool.drain()
            finally:
                all_pool.close()

        # _kq_batch_warm_cache declines uniform kv8 pool when kv_bits is None or
        # draft_model is set.
        qp = _make_uniform_pool(num_layers=2, bits=8, group_size=64)
        try:
            for kb, dm in ((None, None), (8, object()), (None, object())):
                gen_s = types.SimpleNamespace(
                    kv_pool=qp,
                    kv_bits=kb,
                    kv_group_size=64,
                    kv_quant_scheme="uniform",
                    draft_model=dm,
                    draft_kind="mtp" if dm is not None else None,
                    kv_key_bits=None,
                    kv_value_bits=None,
                    model=model,
                )
                assert _ar.BatchGenerator._kq_batch_warm_cache(gen_s, [None, None], [0, 0]) is None
        finally:
            qp.close()

    def test_held_fp16_sibling_lease_preemption_batched_dequant_and_collect_ids(self):
        from gmlx.cache.kv_cache import BatchKVCache, CacheList
        from gmlx.spec.kv_quant import dequantize_exact_row, lift_host_cache_stack

        qp = _make_uniform_pool(num_layers=3, bits=8, group_size=64)
        try:
            # 1. Preemption / pre-start lift detaches held-fp16 PagedKVCache sibling.
            ls = qp.create_lease()
            q0 = PagedQuantizedKVCache.create(qp, ls, 0, group_size=64, bits=8)
            q1 = PagedQuantizedKVCache.create(qp, ls, 1, group_size=64, bits=8)
            f2 = PagedKVCache.create(qp, ls, 2)
            k, v = _rand_kv(1, 2, 16, 64, seed=1140)
            for layer in (q0, q1, f2):
                layer.update_and_fetch(k, v)
            mx.eval(*(a for layer in (q0, q1, f2) for a in layer.pool_eval_arrays()))

            old_stack = [q0, q1, f2]
            new_stack = lift_host_cache_stack(old_stack)
            assert all(type(c) is BatchKVCache for c in new_stack)
            release_prompt_cache(old_stack, exclude=new_stack)
            assert ls.released is True

            # 2. Multi-row dequantize_exact_row detaches batched held-fp16 PagedBatchKVCache
            # and nested CacheList members.
            la, lb = qp.create_lease(), qp.create_lease()
            ra = [
                PagedQuantizedKVCache.create(qp, la, 0, group_size=64, bits=8),
                PagedQuantizedKVCache.create(qp, la, 1, group_size=64, bits=8),
                PagedKVCache.create(qp, la, 2),
            ]
            rb = [
                PagedQuantizedKVCache.create(qp, lb, 0, group_size=64, bits=8),
                PagedQuantizedKVCache.create(qp, lb, 1, group_size=64, bits=8),
                PagedKVCache.create(qp, lb, 2),
            ]
            for layer in (*ra, *rb):
                layer.update_and_fetch(k, v)
            mx.eval(*(a for layer in (*ra, *rb) for a in layer.pool_eval_arrays()))
            b0 = PagedBatchQuantizedKVCache(qp, 0, [ra[0], rb[0]], group_size=64, bits=8)
            b1 = CacheList(
                PagedBatchQuantizedKVCache(qp, 1, [ra[1], rb[1]], group_size=64, bits=8)
            )
            b2 = PagedBatchKVCache(qp, 2, [ra[2], rb[2]])
            deq = dequantize_exact_row([b0, b1, b2])
            assert type(deq[0]) is BatchKVCache
            assert isinstance(deq[1], CacheList) and type(deq[1].caches[0]) is BatchKVCache
            assert type(deq[2]) is BatchKVCache
            release_prompt_cache([b0, b1, b2], exclude=deq)
            assert la.released is True and lb.released is True

            # 3. _collect_cache_ids skips _dense_fallback=True siblings so exclude
            # does not leak active leases.
            lc = qp.create_lease()
            c0 = PagedQuantizedKVCache.create(qp, lc, 0, group_size=64, bits=8)
            c1 = PagedKVCache.create(qp, lc, 2)
            c0.update_and_fetch(k, v)
            c1.update_and_fetch(k, v)
            mx.eval(*c0.pool_eval_arrays(), *c1.pool_eval_arrays())
            c0._fall_back_dense()
            release_prompt_cache([c1], exclude=[c0])
            assert lc.released is True

            qp.drain()
            assert qp.live_page_count() == 0
        finally:
            qp.close()

    def test_kvarn_post_trim_merge_mixed_merge_and_qwen35_cold_left_pad(self):
        from gmlx.cache.paged_kv import ingest_dense_stack_for_paged_batch
        from gmlx.models.qwen35 import language as _q35_lang
        from gmlx.models.qwen35 import owned as _q35_owned

        # Qwen3.5 _extract_row_cache on empty dense BatchKVarNKVCache returns
        # KVarNKVCache (not plain KVCache), and _is_single_row_batch_cache is False.
        db_empty = BatchKVarNKVCache([0, 8], k_bits=6, v_bits=6, tail_tokens=128)
        assert type(_q35_lang._extract_row_cache(db_empty, 0)) is KVarNKVCache
        assert type(_q35_owned._extract_row_cache(db_empty, 1)) is KVarNKVCache
        db_one = BatchKVarNKVCache([0], k_bits=6, v_bits=6, tail_tokens=128)
        assert _q35_lang._is_single_row_batch_cache(db_one) is False

        # Multi-chunk restore_shadow_padding with e == s > 0 advances starts past e.
        db_pad = BatchKVarNKVCache([2049, 0], k_bits=6, v_bits=6, tail_tokens=128)
        db_pad.starts = [2048, 0]
        db_pad.ends = [2048, 2048]
        db_pad.restore_shadow_padding(mx.array([-2049, 0], dtype=mx.int32), 2048)
        assert db_pad.starts == [2049, 0]

        if not (mx.default_device() == mx.gpu and mx.metal.is_available() and kq_has_paged_kvarn_ops()):
            return

        # Single-row KVarNKVCache and PagedKVarNKVCache with tail_start > 0 trimmed
        # past slack must NOT leak stale pre-trim tokens into merged batch tail.
        c_dense = KVarNKVCache(k_bits=6, v_bits=6, tail_tokens=128)
        k1, v1 = _rand_kv(1, 2, 200, 128, seed=1150)
        k2, v2 = _rand_kv(1, 2, 60, 128, seed=1151)
        c_dense.update_and_fetch(k1, v1)
        c_dense.update_and_fetch(k2, v2)
        assert c_dense.tail_start > 0
        # Trim across tail slack so tail_end == tail_start (tail_len == 0) while
        # [0 : tail_start] holds stale pre-trim rows.
        c_dense.trim(140)
        assert c_dense.tail_start > 0 and c_dense.tail_len == 0
        b_merged = BatchKVarNKVCache.merge([c_dense])
        rk_ref, rv_ref = c_dense._raw_single()
        rk_m, rv_m = b_merged._raw_row(0)
        assert _max_abs_diff(rk_m, rk_ref) < 1e-2
        assert _max_abs_diff(rv_m, rv_ref) < 1e-2

        kp = _make_kvarn_pool(num_layers=1, k_bits=6, v_bits=6, tail_tokens=128)
        try:
            ls = kp.create_lease()
            cp = PagedKVarNKVCache.create(kp, ls, 0, k_bits=6, v_bits=6, tail_tokens=128)
            cp.update_and_fetch(k1, v1)
            cp.update_and_fetch(k2, v2)
            cp.trim(140)
            pb_m = PagedBatchKVarNKVCache.merge([cp])
            assert isinstance(pb_m, PagedBatchKVarNKVCache)
            rk_pm, rv_pm = pb_m._raw_row(0)
            assert _max_abs_diff(rk_pm, rk_ref) < 1e-2
            assert _max_abs_diff(rv_pm, rv_ref) < 1e-2

            # Mixed [KVarNKVCache, PagedKVarNKVCache] merge falls back cleanly.
            ls2 = kp.create_lease()
            cp2 = PagedKVarNKVCache.create(kp, ls2, 0, k_bits=6, v_bits=6, tail_tokens=128)
            cp2.update_and_fetch(k1, v1)
            mx.eval(*cp2.pool_eval_arrays())
            mixed_b = PagedBatchKVarNKVCache.merge([c_dense, cp2])
            assert type(mixed_b) is BatchKVarNKVCache and len(mixed_b.ends) == 2
            assert ls2.released is True

            # ingest_dense_stack_for_paged_batch preserves cb._idx on warm cb with
            # common leading left_padding > 0.
            db_warm = BatchKVarNKVCache([0, 0], k_bits=6, v_bits=6, tail_tokens=128)
            kw_b, vw_b = _rand_kv(2, 2, 16, 128, seed=1152)
            db_warm.update_and_fetch(kw_b, vw_b)
            db_warm._idx = 24
            db_warm._set_pads([8, 8])
            ing = ingest_dense_stack_for_paged_batch([pb_m], [db_warm])
            assert ing is not None and int(ing[0]._idx) == 24
            assert list(ing[0]._pads) == [8, 8]
            release_prompt_cache([pb_m, *ing])
            kp.drain()
            assert kp.live_page_count() == 0
        finally:
            kp.close()

    def test_template_isolation_negative_filter_empty_dense_and_policy_caps(
        self, monkeypatch
    ):
        from gmlx.cache import kvarn_sdpa as _ksdpa
        from gmlx.cache.prefix_cache import SpecPrefixCache
        from gmlx.gen import prefill_decay as _pd
        from gmlx.memory import policy as _policy
        from gmlx.memory import reclaim as _rec
        from gmlx.spec.helpers import _mtp_verify_without_logits

        # 1. Template _gmlx_cascade and _lease do not leak onto batch caches,
        # and PagedBatchKVCache.filter([-1]) keeps the last row cleanly.
        dp = _make_dense_pool(num_layers=2)
        try:
            la, lb = dp.create_lease(), dp.create_lease()
            ra = PagedKVCache.create(dp, la, 0)
            rb = PagedKVCache.create(dp, lb, 0)
            ra._gmlx_cascade = {"prefix": 16}
            ka, va = _rand_kv(1, 2, 16, 64, seed=1160)
            kb, vb = _rand_kv(1, 2, 20, 64, seed=1161)
            ra.update_and_fetch(ka, va)
            rb.update_and_fetch(kb, vb)
            mx.eval(*ra.pool_eval_arrays(), *rb.pool_eval_arrays())
            pb = PagedBatchKVCache(dp, 0, [ra, rb], template=ra)
            assert not hasattr(pb, "_gmlx_cascade")
            assert not hasattr(pb, "_lease")
            pb.filter([-1])
            assert len(pb.rows) == 1 and pb.rows[0] is rb
            assert la.released is True and lb.released is False

            # SpecPrefixCache.evict_bytes accounts per-layer slab bytes (not
            # whole-pool PageSpan.nbytes) when 1 of 2 layers holds a span.
            l0_c = SpecPrefixCache(max_bytes=64 * 1024 * 1024)
            l0_c.store(
                mx.array([1, 2, 3], dtype=mx.int32),
                [rb],
                mx.zeros((1, 1, 4), dtype=mx.float16),
            )
            l0_c.store(
                mx.array([4, 5, 6], dtype=mx.int32),
                [rb],
                mx.zeros((1, 1, 4), dtype=mx.float16),
            )
            rb_sp = rb.capture_l0_span()
            assert rb_sp is not None
            per_layer_b = rb_sp.nbytes
            rb_sp.release()
            # Requesting per_layer_b + 1 must evict BOTH entries (not stop at 1
            # by over-counting whole-pool 2 * per_layer_b).
            l0_c.evict_bytes(
                per_layer_b + 1,
                include_non_paged=False,
                include_paged=True,
                evictable_pools={id(dp)},
            )
            assert len(l0_c._entries) == 0
            l0_c.clear()
            release_prompt_cache([pb])
            dp.drain()
            assert dp.live_page_count() == 0
        finally:
            dp.close()

        # 2. Positional PagedQuantizedKVCache(64, 8), tuple set_pending_blocks,
        # merge fallback lease release, and supports_paged_view=False empty step.
        qp = _make_uniform_pool(num_layers=2, bits=8, group_size=64)
        qp.supports_paged_view = False
        try:
            assert type(PagedQuantizedKVCache(64, 8)) is QuantizedKVCache
            ls = qp.create_lease()
            q0 = PagedQuantizedKVCache.create(qp, ls, 0, group_size=64, bits=8)
            q1 = PagedQuantizedKVCache.create(qp, ls, 1, group_size=64, bits=8)
            pb_empty = PagedBatchQuantizedKVCache(
                qp, 0, [q0], group_size=64, bits=8, left_padding=[8]
            )
            mask_skip = pb_empty.make_mask(4)
            k_skip, v_skip = _rand_kv(1, 2, 4, 64, seed=1162)
            out_k, out_v = pb_empty.update_and_fetch(k_skip, v_skip)
            assert isinstance(out_k, tuple) and isinstance(out_v, tuple)
            assert int(out_k[0].shape[2]) == int(pb_empty._idx) == 4
            q_skip = mx.zeros((1, 4, 4, 64), dtype=mx.float16)
            from gmlx.cache.attention import quantized_scaled_dot_product_attention

            attn_empty = quantized_scaled_dot_product_attention(
                q_skip,
                out_k,
                out_v,
                scale=64**-0.5,
                mask=mask_skip,
                group_size=64,
                bits=8,
            )
            mx.eval(attn_empty)
            assert tuple(attn_empty.shape) == (1, 4, 4, 64)
            # Merge fallback releases active PagedQuantizedKVCache leases.
            q_m = PagedQuantizedKVCache.create(qp, qp.create_lease(), 0, group_size=64, bits=8)
            lm_m = q_m.lease
            k_m, v_m = _rand_kv(1, 2, 16, 64, seed=1163)
            q_m.update_and_fetch(k_m, v_m)
            mx.eval(*q_m.pool_eval_arrays())
            merged_d = PagedQuantizedKVCache.merge([q_m])
            assert isinstance(merged_d, BatchQuantizedKVCache)
            assert lm_m.released is True
            release_prompt_cache([q0, q1])
            qp.drain()
            assert qp.live_page_count() == 0
        finally:
            qp.close()

        # 3. project_admission credits window_pool on _boot:4096 and shares a
        # single ceiling across dense + kvarn peers on _boot:None.
        fake_wpool = types.SimpleNamespace(
            supports_paged_view=True,
            pool_kind="window",
            boot_per_token_bytes=400.0,
            window_pool=None,
            kvarn_pool=None,
            reclaimable_room_bytes=lambda: 10_000_000,
            os_reclaimable_bytes=lambda: 0,
        )
        fake_kpool = types.SimpleNamespace(
            supports_paged_view=True,
            pool_kind="kvarn",
            boot_per_token_bytes=100.0,
            window_pool=None,
            kvarn_pool=None,
            reclaimable_room_bytes=lambda: 10_000_000,
            os_reclaimable_bytes=lambda: 0,
        )
        fake_dpool = types.SimpleNamespace(
            supports_paged_view=True,
            pool_kind="dense",
            boot_per_token_bytes=0.0,
            window_pool=fake_wpool,
            kvarn_pool=fake_kpool,
            reclaimable_room_bytes=lambda: 10_000_000,
            os_reclaimable_bytes=lambda: 0,
        )
        fake_gen = types.SimpleNamespace(
            kv_pool=fake_dpool,
            model=types.SimpleNamespace(),
            prefill_step_size=512,
            _generation_batch=types.SimpleNamespace(uids=[1], prompt_cache=[]),
            _kq_admit_kv_rates={
                "_boot:None": {"rate": 1000.0, "window": None},
                "_boot:4096": {"rate": 500.0, "window": 4096},
            },
            _kq_admit_live_bytes=0.0,
            _kq_admit_rect_live_bytes=0.0,
            _kq_admit_live_depth=0,
            _kq_admit_spec_shared=0.0,
            _kq_admit_spec_row_const=0.0,
        )
        monkeypatch.setattr(_policy, "batch_rows", lambda _g: 0)
        monkeypatch.setattr(
            _policy._ceiling, "split_headroom_bytes", lambda: 100_000_000.0
        )
        monkeypatch.setattr(_policy, "join_reserve_bytes", lambda *a, **kw: 0.0)
        monkeypatch.setattr(_pd, "score_transient_bytes", lambda *a, **kw: 0.0)
        monkeypatch.setattr(
            _rec, "split_admission", lambda _m, _kn, _tr, h, **_kw: (h, None)
        )
        proj = _policy.project_admission(fake_gen, [(1, [0] * 100, 0)])
        assert proj is not None
        # 100 tokens rounds up to 256-token KV step: _boot:None (1000*256=256k)
        # is fully absorbed by dense+kvarn (capped at 256k, never 281.6k), and
        # _boot:4096 (500*256=128k) is credited up to 400*256=102.4k, leaving
        # exactly (500-400)*256 = 25,600.0 uncredited.
        assert 25_599.0 <= proj[0] <= 25_601.0

        # 4. kvarn_sdpa._fused_ok(..., is_batch=True) never short-circuits via FA
        # when _vector_chunks returns None; _mtp_verify_without_logits detaches views.
        stub_cache = types.SimpleNamespace(
            stage_k=mx.zeros((1, 2, 256, 128), dtype=mx.float16)
        )
        q_v = mx.zeros((1, 4, 2, 128), dtype=mx.float16)
        monkeypatch.setattr(_ksdpa, "_fa_route", lambda *_a, **_kw: True)
        monkeypatch.setattr(_ksdpa, "_vector_chunks", lambda *_a, **_kw: None)
        monkeypatch.setattr(_ksdpa, "_route_enabled", lambda: True)
        assert _ksdpa._fused_ok(q_v, stub_cache, is_batch=True) is False
        assert _ksdpa._fused_ok(q_v, stub_cache, is_batch=False) is True

        monkeypatch.setenv("GMLX_KV_PAGED_AUDIT", "1")
        dp_s = _make_dense_pool(num_layers=1)
        try:
            ls_s = dp_s.create_lease()
            c_s = PagedKVCache.create(dp_s, ls_s, 0)
            k_s, v_s = _rand_kv(1, 2, 16, 64, seed=1164)
            slab_k, slab_v = c_s.update_and_fetch(k_s, v_s)
            mx.eval(*c_s.pool_eval_arrays())
            pb_s = PagedBatchKVCache(dp_s, 0, [c_s])
            from gmlx.cache.paged_sdpa import PagedKVView

            q_tup = (
                mx.zeros((1, 2, 4, 16), dtype=mx.uint32),
                mx.zeros((1, 2, 4, 1), dtype=mx.float16),
                mx.zeros((1, 2, 4, 1), dtype=mx.float16),
            )

            class _SinkLM(nn.Module):
                def __init__(self):
                    super().__init__()
                    self.model = self._fwd

                def _fwd(self, x, cache=None, shared_kv_sink=None, skip_final_norm=False):
                    if shared_kv_sink is not None:
                        shared_kv_sink["full_attention"] = (
                            PagedKVView(pb_s, "k"),
                            PagedKVView(pb_s, "v"),
                        )
                        shared_kv_sink["raw_slab"] = (slab_k, slab_v)
                        shared_kv_sink["quant_tuple"] = (q_tup, q_tup)
                        shared_kv_sink["empty_slot"] = (None, None)
                    return mx.zeros((1, 1, 4), dtype=mx.float16)

            res = _mtp_verify_without_logits(
                _SinkLM(), mx.array([[1]], dtype=mx.int32), [pb_s]
            )
            assert res is not None and "full_attention" in res.shared_kv_states
            sk, sv = res.shared_kv_states["full_attention"]
            rk_det, rv_det = res.shared_kv_states["raw_slab"]
            assert isinstance(sk, mx.array) and isinstance(sv, mx.array)
            assert isinstance(res.shared_kv_states["quant_tuple"][0], tuple)
            assert res.shared_kv_states["empty_slot"] == (None, None)
            # Release + audit-NaN-fill the backing slab: detached arrays must stay intact.
            release_prompt_cache([pb_s])
            dp_s.drain()
            assert _max_abs_diff(sk, k_s) == 0.0
            assert _max_abs_diff(rk_det, k_s) == 0.0
            assert _max_abs_diff(rv_det, v_s) == 0.0
        finally:
            dp_s.close()

    def test_hyv4_lift_window_cow_reverse_l0_hybrid_disk_and_kvarn_probes(
        self, tmp_path: Path, monkeypatch
    ):
        from gmlx._vendor.mlx_vlm import apc as _apc
        from gmlx.cache import kvarn_sdpa as _ksdpa
        from gmlx.cache.apc_manager import GmlxAPCManager
        from gmlx.cache.kv_cache import CacheList
        from gmlx.cache.page_pool import PagePoolOutOfMemoryError
        from gmlx.cache.paged_kv import build_page_pool_for_model
        from gmlx.cache.snapshot import ckpt_lookup, ckpt_store
        from gmlx.gen import prefill_decay as _pd
        from gmlx.memory import policy as _policy
        from gmlx.memory import reclaim as _rec
        from gmlx.spec.kv_quant import lift_host_cache_stack

        # 1. lift_host_cache_stack lifts a merge_entries CacheList whole (hy_v4).
        class _MergedBatch:
            def __init__(self, entries):
                self.entries = list(entries)

            def filter(self, idx):
                pass

            def extend(self, other):
                pass

        class _LeadCache(KVCache):
            @classmethod
            def merge_entries(cls, entries):
                return _MergedBatch(entries)

        cl = CacheList(_LeadCache(), ArraysCache(size=1))
        cl._gmlx_cascade = {"prefix": 4}
        lifted_cl = lift_host_cache_stack([cl])
        assert isinstance(lifted_cl[0], _MergedBatch)
        assert lifted_cl[0].entries == [cl]
        assert getattr(lifted_cl[0], "_gmlx_cascade", None) == {"prefix": 4}

        # 2. PagedWindowKVCache.restore_dense_kv mixed L0 CoW move keeps captured
        # span uncorrupted, and _fall_back_dense releases the lease once all
        # siblings fall back.
        wp = PagePool(
            num_layers=2,
            page_size=128,
            context_length=1024,
            budget_bytes=16 * 1024 * 1024,
            pool_kind="window",
        )
        try:
            lw = wp.create_lease(window_size=256)
            w0 = PagedWindowKVCache.create(wp, lw, 0, 256)
            w1 = PagedWindowKVCache.create(wp, lw, 1, 256)
            k1, v1 = _rand_kv(1, 2, 32, 64, seed=1170)
            k2, v2 = _rand_kv(1, 2, 32, 64, seed=1171)
            w0.update_and_fetch(k1, v1)
            w1.update_and_fetch(k1, v1)
            mx.eval(*w0.pool_eval_arrays(), *w1.pool_eval_arrays())
            sp_w0 = w0.capture_l0_span()
            assert sp_w0 is not None

            lw_m = wp.create_lease(window_size=256)
            wm0 = PagedWindowKVCache.create(wp, lw_m, 0, 256)
            wm1 = PagedWindowKVCache.create(wp, lw_m, 1, 256)
            wm0.restore_l0_span(sp_w0)
            wm1.restore_dense_kv(k2, v2, 32)
            mx.eval(*wm1.pool_eval_arrays())
            # Captured span on layer 1 must still hold k1 (never overwritten by k2).
            sp_w1 = w1.capture_l0_span()
            assert sp_w1 is not None
            sp_k1, _, _ = sp_w1.materialize()
            assert _max_abs_diff(sp_k1, k1) < 1e-5

            # Reverse-order mixed L0 restore on PagedWindowKVCache (layer 0 dense
            # first, then layer 1 _SPAN_TAG) keeps both layers intact.
            lw_rev = wp.create_lease(window_size=256)
            wr0 = PagedWindowKVCache.create(wp, lw_rev, 0, 256)
            wr1 = PagedWindowKVCache.create(wp, lw_rev, 1, 256)
            wr0.restore_dense_kv(k2, v2, 32)
            wr1.restore_l0_span(sp_w1)
            mx.eval(*wr0.pool_eval_arrays(), *wr1.pool_eval_arrays())
            assert wr0.offset == 32 and wr1.offset == 32
            assert _max_abs_diff(wr0.keys, k2) < 1e-5
            assert _max_abs_diff(wr1.keys, k1) < 1e-5
            sp_w0.release()
            sp_w1.release()

            # All siblings falling back dense releases the window lease immediately.
            w0._fall_back_dense()
            assert lw.released is False
            w1._fall_back_dense()
            assert lw.released is True
            release_prompt_cache([wm0, wm1, wr0, wr1])
            wp.drain()
            assert wp.live_page_count() == 0
        finally:
            wp.close()

        # 3. Reverse-order mixed L0 restore on PagedKVCache + PagedQuantizedKVCache,
        # all-sibling _fall_back_dense lease release, template flag isolation on
        # wrap_batch_prompt_cache, and 1-layer mixed warm+cold extend on
        # PagedBatchQuantizedKVCache.
        qp = _make_uniform_pool(num_layers=2, bits=8, group_size=64)
        try:
            ls_src = qp.create_lease()
            s0 = PagedQuantizedKVCache.create(qp, ls_src, 0, group_size=64, bits=8)
            s1 = PagedKVCache.create(qp, ls_src, 1)
            ka, va = _rand_kv(1, 2, 24, 64, seed=1172)
            kb, vb = _rand_kv(1, 2, 24, 64, seed=1173)
            s0.update_and_fetch(ka, va)
            s1.update_and_fetch(ka, va)
            mx.eval(*s0.pool_eval_arrays(), *s1.pool_eval_arrays())
            sp_q0 = s0.capture_l0_span()
            sp_f1 = s1.capture_l0_span()
            assert sp_q0 is not None and sp_f1 is not None

            # Layer 0 dense -> layer 1 span.
            ls_r1 = qp.create_lease()
            r1_0 = PagedQuantizedKVCache.create(qp, ls_r1, 0, group_size=64, bits=8)
            r1_1 = PagedKVCache.create(qp, ls_r1, 1)
            r1_0.restore_dense_kv(kb, vb, 24)
            r1_1.restore_l0_span(sp_f1)
            mx.eval(*r1_0.pool_eval_arrays(), *r1_1.pool_eval_arrays())
            assert r1_0.offset == 24 and r1_1.offset == 24
            assert _max_abs_diff(r1_1.keys, ka) < 1e-5

            # Layer 1 dense -> layer 0 span (reverse order onto PagedQuantizedKVCache).
            ls_r2 = qp.create_lease()
            r2_0 = PagedQuantizedKVCache.create(qp, ls_r2, 0, group_size=64, bits=8)
            r2_1 = PagedKVCache.create(qp, ls_r2, 1)
            r2_1.restore_dense_kv(kb, vb, 24)
            r2_0.restore_l0_span(sp_q0)
            mx.eval(*r2_0.pool_eval_arrays(), *r2_1.pool_eval_arrays())
            assert r2_0.offset == 24 and r2_1.offset == 24
            q_ref = QuantizedKVCache(group_size=64, bits=8)
            q_ref.update_and_fetch(ka, va)
            assert _max_abs_diff(r2_0.keys[0][..., :24, :], q_ref.keys[0][..., :24, :]) == 0.0
            assert _max_abs_diff(r2_1.keys, kb) < 1e-5
            sp_q0.release()
            sp_f1.release()

            # All siblings falling back dense releases the uniform lease.
            s0._fall_back_dense()
            assert ls_src.released is False
            s1._fall_back_dense()
            assert ls_src.released is True

            # wrap_batch_prompt_cache does not leak batch attributes onto row caches.
            t_b0 = BatchQuantizedKVCache([0, 4], group_size=64, bits=8)
            t_b0._idx = 12
            t_b0._gmlx_cascade = {"prefix": 4}
            t_b1 = BatchKVCache([0, 4])
            t_b1._idx = 12
            t_b1._right_padding = mx.array([0, 2], dtype=mx.int32)
            wrapped = qp.wrap_batch_prompt_cache([t_b0, t_b1], [0, 4])
            for pb_l in wrapped:
                for rc in pb_l.rows:
                    assert not hasattr(rc, "left_padding")
                    assert not hasattr(rc, "_right_padding")
                    assert not hasattr(rc, "_gmlx_cascade")
            release_prompt_cache(wrapped)

            # 1-layer PagedBatchQuantizedKVCache.extend with mixed warm+cold dense
            # BatchQuantizedKVCache preserves exact _idx and left_padding.
            qp1 = _make_uniform_pool(num_layers=1, bits=8, group_size=64)
            try:
                ls_ext = qp1.create_lease()
                re0 = PagedQuantizedKVCache.create(qp1, ls_ext, 0, group_size=64, bits=8)
                re0.update_and_fetch(ka, va)
                mx.eval(*re0.pool_eval_arrays())
                pb_ext = PagedBatchQuantizedKVCache(qp1, 0, [re0], group_size=64, bits=8)
                # Mark row 1 cold with unconsumed left pad while row 0 is warm (16).
                db_other_cold = BatchQuantizedKVCache([0, 10], group_size=64, bits=8)
                db_other_cold.keys = (
                    mx.zeros((2, 2, 16, 16), dtype=mx.uint32),
                    mx.zeros((2, 2, 16, 1), dtype=mx.float16),
                    mx.zeros((2, 2, 16, 1), dtype=mx.float16),
                )
                db_other_cold.values = (
                    mx.zeros((2, 2, 16, 16), dtype=mx.uint32),
                    mx.zeros((2, 2, 16, 1), dtype=mx.float16),
                    mx.zeros((2, 2, 16, 1), dtype=mx.float16),
                )
                db_other_cold._idx = 16
                db_other_cold.offset = mx.array([16, -4], dtype=mx.int32)
                db_other_cold.left_padding = mx.array([0, 20], dtype=mx.int32)
                pb_ext.extend(db_other_cold)
                assert pb_ext._idx == 24
                assert list(pb_ext._pads) == [0, 8, 28]
                assert list(pb_ext._query_left_pad) == [0, 0, 4]
                release_prompt_cache([pb_ext])
                qp1.drain()
                assert qp1.live_page_count() == 0
            finally:
                qp1.close()
            release_prompt_cache([r1_0, r1_1, r2_0, r2_1])
            qp.drain()
            assert qp.live_page_count() == 0
        finally:
            qp.close()

        # 4. Cold-boot uniform kv8 disk restore on a hybrid model whose last layer
        # is RotatingKVCache quantizes ALL plain layers (quant_mask=(True, True))
        # on both paged restore and dense OOM fallback (block + ckpt callers).
        class _HybridTailRotModel(nn.Module):
            def __init__(self):
                super().__init__()
                self.layers = [object() for _ in range(4)]
                self.args = types.SimpleNamespace(
                    model_type="llama",
                    max_position_embeddings=4096,
                    num_hidden_layers=4,
                    num_key_value_heads=2,
                    head_dim=64,
                )

            def make_cache(self):
                return [
                    KVCache(),
                    RotatingKVCache(max_size=128, keep=0),
                    KVCache(),
                    RotatingKVCache(max_size=128, keep=0),
                ]

        monkeypatch.setenv("GMLX_KV_PAGED", "kv8")
        h_model = _HybridTailRotModel()
        h_pol_s = resolve_kv_quant_policy(
            h_model.make_cache(),
            kv_bits=8,
            kv_group_size=64,
            scheme="uniform",
            mode="single",
            head_dim=64,
        )
        h_pool = build_page_pool_for_model(
            h_model, kv_policy=ServeKvPolicy(h_pol_s, h_pol_s)
        )
        assert h_pool is not None
        assert h_pool.kv_quant_config["quant_mask"] == (True, True)
        disk_h = _apc.DiskBlockStore(
            tmp_path / "hybrid_qmask_disk", namespace="hqmask", num_workers=1
        )
        mgr_h = GmlxAPCManager(num_blocks=64, block_size=16, disk=disk_h)
        mgr_h._disk_min_free_ram_bytes = 0
        mgr_h.kv_pool = h_pool
        try:
            ks_h = [_rand_kv(1, 2, 16, 64, seed=1180 + i)[0] for i in range(2)]
            vs_h = [_rand_kv(1, 2, 16, 64, seed=1185 + i)[1] for i in range(2)]
            mx.eval(*ks_h, *vs_h)
            wb_p = _apc.make_warm_kv_cache_from_layers(
                ks_h,
                vs_h,
                16,
                kv_quant_config={"bits": 8, "group_size": 64},
                kv_pool=h_pool,
            )
            assert [type(c) for c in wb_p] == [
                PagedQuantizedKVCache,
                PagedQuantizedKVCache,
            ]
            release_prompt_cache(wb_p)
            h_pool.drain()

            # Store ckpt skeleton and test both paged and dense-OOM fallback.
            src_h: list[Any] = []
            for i in range(2):
                kc = KVCache()
                kc.update_and_fetch(ks_h[i], vs_h[i])
                src_h.append(kc)
            arr_h = ArraysCache(size=1)
            arr_h.cache[0] = mx.array([[1.0]], dtype=mx.float16)
            mx.eval(arr_h.cache[0])
            src_h.append(arr_h)
            ids_h = list(range(1, 17))
            assert ckpt_store(mgr_h, ids_h, src_h, skeleton_disk=True) > 0
            disk_h.flush()
            mgr_h._kq_ckpt_records.clear()

            orig_admit = h_pool.admit_lease
            monkeypatch.setattr(
                h_pool,
                "admit_lease",
                lambda *_a, **_kw: (_ for _ in ()).throw(
                    PagePoolOutOfMemoryError("full")
                ),
            )
            wb_d = _apc.make_warm_kv_cache_from_layers(
                ks_h,
                vs_h,
                16,
                kv_quant_config={"bits": 8, "group_size": 64},
                kv_pool=h_pool,
            )
            assert [type(c) for c in wb_d] == [QuantizedKVCache, QuantizedKVCache]
            ck_d, ck_len = ckpt_lookup(mgr_h, ids_h + [99], extra_hash=0)
            assert ck_d is not None and ck_len == 16
            assert [type(c) for c in ck_d[:2]] == [QuantizedKVCache, QuantizedKVCache]
            monkeypatch.setattr(h_pool, "admit_lease", orig_admit)
            mgr_h.clear()
            h_pool.drain()
        finally:
            disk_h.close()
            h_pool.close()

        # 5. Multiple _boot:<w> rates on one window_pool cap total credit at boot_bpt.
        fake_w = types.SimpleNamespace(
            supports_paged_view=True,
            pool_kind="window",
            boot_per_token_bytes=300.0,
            window_pool=None,
            kvarn_pool=None,
            reclaimable_room_bytes=lambda: 10_000_000,
            os_reclaimable_bytes=lambda: 0,
        )
        fake_gen_w = types.SimpleNamespace(
            kv_pool=fake_w,
            model=types.SimpleNamespace(),
            prefill_step_size=512,
            _generation_batch=types.SimpleNamespace(uids=[1], prompt_cache=[]),
            _kq_admit_kv_rates={
                "_boot:512": {"rate": 250.0, "window": 512},
                "_boot:1024": {"rate": 250.0, "window": 1024},
            },
            _kq_admit_live_bytes=0.0,
            _kq_admit_rect_live_bytes=0.0,
            _kq_admit_live_depth=0,
            _kq_admit_spec_shared=0.0,
            _kq_admit_spec_row_const=0.0,
        )
        monkeypatch.setattr(_policy, "batch_rows", lambda _g: 0)
        monkeypatch.setattr(
            _policy._ceiling, "split_headroom_bytes", lambda: 100_000_000.0
        )
        monkeypatch.setattr(_policy, "join_reserve_bytes", lambda *a, **kw: 0.0)
        monkeypatch.setattr(_pd, "score_transient_bytes", lambda *a, **kw: 0.0)
        monkeypatch.setattr(
            _rec, "split_admission", lambda _m, _kn, _tr, h, **_kw: (h, None)
        )
        proj_w = _policy.project_admission(fake_gen_w, [(1, [0] * 100, 0)])
        assert proj_w is not None
        # Total rate is 500 B/tok * 256 = 128,000; window pool caps at 300 * 256 = 76,800,
        # leaving exactly 200 * 256 = 51,200 uncredited.
        assert 51_199.0 <= proj_w[0] <= 51_201.0

        # 6. GPU-only KVarN checks: reverse-order mixed L0 restore, negative filter,
        # and kvarn_sdpa pool TG probe (compile-error non-poisoning + extent class).
        if mx.default_device() == mx.gpu and mx.metal.is_available() and kq_has_paged_kvarn_ops():
            kp = _make_kvarn_pool(num_layers=2, k_bits=6, v_bits=6, tail_tokens=128)
            try:
                ls_k = kp.create_lease()
                k0 = PagedKVarNKVCache.create(kp, ls_k, 0, k_bits=6, v_bits=6, tail_tokens=128)
                k1 = PagedKVarNKVCache.create(kp, ls_k, 1, k_bits=6, v_bits=6, tail_tokens=128)
                tk1, tv1 = _rand_kv(1, 2, 320, 128, seed=1190)
                tk2, tv2 = _rand_kv(1, 2, 320, 128, seed=1191)
                k0.update_and_fetch(tk1, tv1)
                k1.update_and_fetch(tk1, tv1)
                mx.eval(*k0.pool_eval_arrays(), *k1.pool_eval_arrays())
                ksp1 = k1.capture_kvarn_span()
                assert ksp1 is not None
                src_d = KVarNKVCache(k_bits=6, v_bits=6, tail_tokens=128)
                src_d.update_and_fetch(tk2, tv2)
                mx.eval(*src_d.state)

                ls_kr = kp.create_lease()
                kr0 = PagedKVarNKVCache.create(kp, ls_kr, 0, k_bits=6, v_bits=6, tail_tokens=128)
                kr1 = PagedKVarNKVCache.create(kp, ls_kr, 1, k_bits=6, v_bits=6, tail_tokens=128)
                kr0.restore_dense_kvarn(src_d)
                kr1.restore_kvarn_span(ksp1)
                mx.eval(*kr0.pool_eval_arrays(), *kr1.pool_eval_arrays())
                assert kr0.offset == 320 and kr1.offset == 320
                rk0, _ = kr0._raw_single()
                rk1, _ = kr1._raw_single()
                ref0, _ = src_d._raw_single()
                ref1, _ = k1._raw_single()
                assert _max_abs_diff(rk0, ref0) < 1e-3
                assert _max_abs_diff(rk1, ref1) < 1e-3
                ksp1.release()

                # PagedBatchKVarNKVCache.filter([-1]) keeps last row live & releases row 0.
                la_k, lb_k = kp.create_lease(), kp.create_lease()
                pb_k = PagedBatchKVarNKVCache(
                    kp, 0, [la_k, lb_k], [0, 0], k_bits=6, v_bits=6, tail_tokens=128
                )
                pb_k.update_and_fetch(
                    mx.concatenate([tk1[:, :, :32, :], tk2[:, :, :32, :]], axis=0),
                    mx.concatenate([tv1[:, :, :32, :], tv2[:, :, :32, :]], axis=0),
                )
                pb_k.filter([-1])
                assert len(pb_k.leases) == 1 and pb_k.leases[0] is lb_k
                assert la_k.released is True and lb_k.released is False
                release_prompt_cache([k0, k1, kr0, kr1, pb_k])
                kp.drain()
                assert kp.live_page_count() == 0
            finally:
                kp.close()

            # kvarn_sdpa pool TG probe: compile-error returns 0 without poisoning
            # _tg_limits, and extent-class keys distinguish 1 vs 4 vs 16.
            iso_k: dict = {}
            monkeypatch.setattr(_ksdpa, "_tg_limits", iso_k)
            monkeypatch.setattr(_ksdpa, "_probe_pool_tg_limit", lambda *a, **kw: None)
            assert _ksdpa._tg_limit(128, False, is_pool=True, n_extents=5) == 0
            assert iso_k == {}
            seen_ext: list[tuple[int, Any, bool]] = []

            def _fake_probe(d, ql, kb, vb, ext_c, *, dtype=mx.float16, is_batch=False):
                seen_ext.append((ext_c, dtype, is_batch))
                return 256

            monkeypatch.setattr(_ksdpa, "_probe_pool_tg_limit", _fake_probe)
            assert _ksdpa._tg_limit(128, False, is_pool=True, n_extents=5) == 256
            assert _ksdpa._tg_limit(
                128, False, is_pool=True, n_extents=5, dtype=mx.bfloat16, is_batch=True
            ) == 256
            assert seen_ext == [(16, mx.float16, False), (16, mx.bfloat16, True)]
            assert any(k[7] == 16 and k[8] == mx.bfloat16 and k[9] is True for k in iso_k)

    def test_multilayer_kvarn_join_preserves_sealed_records_past_tail(
        self, monkeypatch
    ):
        """Joining a dense KVarN row (1,500 tokens across 4 layers) into a running
        4-layer paged KVarN batch via _extend_cache must preserve all older sealed
        records (tokens between sink_cap and end - tail_cap) on every layer."""
        _need_kvarn_pool_ops()
        monkeypatch.setenv("GMLX_KV_PAGED_AUDIT", "1")
        from gmlx._vendor.mlx_vlm.generate import ar as _ar

        n_layers = 4
        prompt_len = 1500
        tail_cap = 1024
        kp = _make_kvarn_pool(
            num_layers=n_layers,
            k_bits=6,
            v_bits=6,
            tail_tokens=tail_cap,
            budget_bytes=128 * 1024 * 1024,
        )
        try:
            # Build a running 4-layer paged KVarN batch (1 live row).
            live_lease = kp.create_lease()
            live_batch = [
                PagedBatchKVarNKVCache(
                    kp, li, [live_lease], [0], k_bits=6, v_bits=6, tail_tokens=tail_cap
                )
                for li in range(n_layers)
            ]
            for li in range(n_layers):
                kl, vl = _rand_kv(1, 2, 320, 128, seed=1200 + li)
                live_batch[li].update_and_fetch(kl, vl)
            mx.eval(*(a for c in live_batch for a in c.pool_eval_arrays()))

            # Build a 4-layer dense KVarN row (simulating disk restore) with 1,500 tokens
            # so tokens [128..476) live only in sealed record groups (never in sink or tail).
            dense_rows: list[KVarNKVCache] = []
            refs: list[tuple[mx.array, mx.array]] = []
            for li in range(n_layers):
                dc = KVarNKVCache(k_bits=6, v_bits=6, tail_tokens=tail_cap)
                kd, vd = _rand_kv(1, 2, prompt_len, 128, seed=1210 + li)
                dc.update_and_fetch(kd, vd)
                mx.eval(*dc.state)
                assert dc.n_sealed >= 2
                dense_rows.append(dc)
                refs.append(dc._raw_single())
            incoming_batch = [BatchKVarNKVCache.merge([dc]) for dc in dense_rows]

            joined = _ar._extend_cache(live_batch, incoming_batch)
            assert all(isinstance(c, PagedBatchKVarNKVCache) for c in joined)
            assert all(not c._dense_fallback for c in joined)
            for li in range(n_layers):
                rk, rv = joined[li]._raw_row(1)
                ref_k, ref_v = refs[li]
                assert int(rk.shape[2]) == prompt_len
                # Check older sealed middle tokens [128:476] specifically.
                assert _max_abs_diff(rk[:, :, 128:476, :], ref_k[:, :, 128:476, :]) < 1e-3
                assert _max_abs_diff(rv[:, :, 128:476, :], ref_v[:, :, 128:476, :]) < 1e-3
                assert _max_abs_diff(rk, ref_k) < 1e-3
                assert _max_abs_diff(rv, ref_v) < 1e-3
            release_prompt_cache(joined)
            kp.drain()
            assert kp.live_page_count() == 0
            assert kp.pool_unclosed_leases == 0
        finally:
            kp.close()

    def test_disk_restore_held_fp16_guard_extend_unwind_and_kvarn_asym_guard(
        self, tmp_path: Path, monkeypatch
    ):
        from gmlx._vendor.mlx_vlm import apc as _apc
        from gmlx._vendor.mlx_vlm.generate import ar as _ar
        from gmlx.cache.apc_manager import GmlxAPCManager
        from gmlx.cache.apc_pooling import install_batched_cachelist_admission
        from gmlx.cache.kvarn_serve import install_kvarn_serve
        from gmlx.cache.paged_kv import restore_disk_layers_to_paged
        from gmlx.cache.snapshot import ckpt_lookup, ckpt_store

        # 1. restore_disk_layers_to_paged, make_warm_kv_cache_from_layers, and
        # _ckpt_disk_lookup refuse to expand a _kvarn_held_fp16_only pool or bind
        # plain layers onto a window pool.
        held_p = _make_dense_pool(num_layers=1)
        held_p._kvarn_held_fp16_only = True
        win_p = PagePool(
            num_layers=2,
            page_size=128,
            context_length=1024,
            budget_bytes=16 * 1024 * 1024,
            pool_kind="window",
        )
        disk = _apc.DiskBlockStore(
            tmp_path / "held_guard_disk", namespace="held_guard", num_workers=1
        )
        mgr = GmlxAPCManager(num_blocks=64, block_size=16, disk=disk)
        mgr._disk_min_free_ram_bytes = 0
        mgr.kv_pool = held_p
        try:
            ks = [_rand_kv(1, 2, 16, 64, seed=1220 + i)[0] for i in range(4)]
            vs = [_rand_kv(1, 2, 16, 64, seed=1230 + i)[1] for i in range(4)]
            mx.eval(*ks, *vs)

            with pytest.raises(ValueError, match="held-fp16"):
                restore_disk_layers_to_paged(held_p, ks, vs, 16)
            assert held_p.num_layers == 1

            with pytest.raises(ValueError, match="pool_kind='dense'"):
                restore_disk_layers_to_paged(win_p, ks[:2], vs[:2], 16)
            assert win_p.num_layers == 2

            warm_held = _apc.make_warm_kv_cache_from_layers(
                ks, vs, 16, kv_quant_config=None, kv_pool=held_p
            )
            assert all(type(c) is KVCache for c in warm_held)
            assert held_p.num_layers == 1
            # 1-layer restore into 1-layer held-fp16 pool also stays dense
            # (isolating apc.py's guard from restore_disk_layers_to_paged's width check).
            warm_held_1 = _apc.make_warm_kv_cache_from_layers(
                ks[:1], vs[:1], 16, kv_quant_config=None, kv_pool=held_p
            )
            assert len(warm_held_1) == 1 and type(warm_held_1[0]) is KVCache

            warm_win = _apc.make_warm_kv_cache_from_layers(
                ks[:2], vs[:2], 16, kv_quant_config=None, kv_pool=win_p
            )
            assert all(type(c) is KVCache for c in warm_win)

            # _ckpt_disk_lookup with 4 plain fp16 layers falls back dense without
            # expanding 1-layer held_p (clearing RAM via mgr.clear() so lookup reads disk).
            src_c = []
            for i in range(4):
                kc = KVCache()
                kc.update_and_fetch(ks[i], vs[i])
                src_c.append(kc)
            arr = ArraysCache(size=1)
            arr.cache[0] = mx.array([[1.0]], dtype=mx.float16)
            mx.eval(arr.cache[0])
            src_c.append(arr)
            ids = list(range(1, 17))
            assert ckpt_store(mgr, ids, src_c, skeleton_disk=True) > 0
            disk.flush()
            mgr.clear()
            hit, hlen = ckpt_lookup(mgr, ids + [99], extra_hash=0)
            assert hit is not None and hlen == 16
            assert all(type(c) is KVCache for c in hit[:4])
            assert held_p.num_layers == 1
            mgr.clear()

            # Non-kvarn 1-layer checkpoint on 1-layer held-fp16 pool must also
            # stay dense (isolating snapshot.py's not-kvarn_disk_slots guard).
            kc_one = KVCache()
            kc_one.update_and_fetch(ks[0], vs[0])
            ids_one = list(range(200, 216))
            assert ckpt_store(mgr, ids_one, [kc_one, arr], skeleton_disk=True) > 0
            disk.flush()
            mgr.clear()
            hit1, hlen1 = ckpt_lookup(mgr, ids_one + [99], extra_hash=0)
            assert hit1 is not None and hlen1 == 16
            assert type(hit1[0]) is KVCache
            assert held_p.live_page_count() == 0
            mgr.clear()

            # Dense pool with kvarn_pool attached and _kvarn_held_fp16_only=False
            # also stays dense in make_warm_kv_cache_from_layers and _ckpt_disk_lookup
            # (including when kvarn_disk_slots fail pre-expansion validation).
            attached_p = _make_dense_pool(num_layers=1)
            kp_att = _make_kvarn_pool(num_layers=1, k_bits=6, v_bits=6, tail_tokens=128)
            attached_p._kvarn_held_fp16_only = False
            attached_p.kvarn_pool = kp_att
            try:
                warm_att = _apc.make_warm_kv_cache_from_layers(
                    ks[:1], vs[:1], 16, kv_quant_config=None, kv_pool=attached_p
                )
                assert len(warm_att) == 1 and type(warm_att[0]) is KVCache
                assert attached_p.live_page_count() == 0

                mgr.kv_pool = attached_p
                hit_att, hlen_att = ckpt_lookup(mgr, ids_one + [99], extra_hash=0)
                assert hit_att is not None and hlen_att == 16
                assert type(hit_att[0]) is KVCache
                assert attached_p.live_page_count() == 0
                mgr.clear()

                # Mismatched KVarN + 1 plain fp16 layer: KVarN pre-expansion fails,
                # and the 1 plain fp16 layer also stays dense instead of binding attached_p.
                k16_128, v16_128 = _rand_kv(1, 2, 16, 128, seed=1239)
                bad_kv0 = KVarNKVCache(k_bits=4, v_bits=4, tail_tokens=128)
                bad_kv0.update_and_fetch(k16_128, v16_128)
                kc_plain = KVCache()
                kc_plain.update_and_fetch(ks[0], vs[0])
                ids_mix_bad = list(range(300, 316))
                assert (
                    ckpt_store(
                        mgr, ids_mix_bad, [bad_kv0, kc_plain, arr], skeleton_disk=True
                    )
                    > 0
                )
                disk.flush()
                mgr.clear()
                hit_mb, hlen_mb = ckpt_lookup(mgr, ids_mix_bad + [99], extra_hash=0)
                assert hit_mb is not None and hlen_mb == 16
                assert type(hit_mb[0]) is KVarNKVCache
                assert type(hit_mb[1]) is KVCache
                assert attached_p.live_page_count() == 0
                assert kp_att.live_page_count() == 0
                mgr.clear()
            finally:
                mgr.kv_pool = held_p
                attached_p.close()
                kp_att.close()
        finally:
            disk.close()
            held_p.close()
            win_p.close()

        # 2. _extend_cache unwind releases transferred cb leases when eval fails
        # after ca.extend(cb) on promoted single-row PagedKVCache (both stock ar
        # and apc_pooling).
        dp = _make_dense_pool(num_layers=2)
        try:
            k0, v0 = _rand_kv(1, 2, 16, 64, seed=1240)
            k1, v1 = _rand_kv(1, 2, 12, 64, seed=1241)
            orig_ext = _ar._extend_cache
            try:
                for use_pooled in (False, True):
                    if use_pooled:
                        install_batched_cachelist_admission()
                    la = dp.create_lease()
                    ca = [PagedKVCache.create(dp, la, i) for i in range(2)]
                    for c in ca:
                        c.update_and_fetch(k0, v0)
                    mx.eval(*(a for c in ca for a in c.pool_eval_arrays()))
                    before_pages = dp.live_page_count()
                    assert before_pages > 0
                    cb = [BatchKVCache([0]) for _ in range(2)]
                    for c in cb:
                        c.update_and_fetch(k1, v1)
                    mx.eval(*(a for c in cb for a in (c.keys, c.values)))

                    from gmlx.eval_guard import guard as _eg

                    orig_eg_eval = _eg.eval

                    def _boom(*args, **kwargs):
                        if kwargs.get("site") in (
                            "extend-cache-pooled",
                            "extend-cache-batched",
                        ):
                            raise RuntimeError("simulated eval failure")
                        return orig_eg_eval(*args, **kwargs)

                    with monkeypatch.context() as mp:
                        mp.setattr(_eg, "eval", _boom)
                        with pytest.raises(RuntimeError, match="simulated eval failure"):
                            _ar._extend_cache(ca, cb)
                    assert la.released is False
                    # Only la's pages remain live; ingested cb lease was released.
                    dp.drain()
                    assert dp.live_page_count() == before_pages
                    assert dp.pool_unclosed_leases == 0
                    release_prompt_cache(ca)
                    dp.drain()
                    assert dp.live_page_count() == 0
                    assert dp.pool_unclosed_leases == 0
            finally:
                _ar._extend_cache = orig_ext
        finally:
            dp.close()

        # 3. _kvarn_make_cache declines kv_pool when asymmetric kv_key_bits or
        # kv_value_bits is passed.
        install_kvarn_serve()
        lm = _make_stub_lm(num_layers=4, head_dim=128)
        dp_a = _make_dense_pool(num_layers=4)
        try:
            out_asym = _ar._make_cache(
                lm, [0, 0], kv_quant_scheme="kvarn", kv_key_bits=8, kv_pool=dp_a
            )
            assert all(not getattr(c, "is_paged", False) for c in out_asym)
        finally:
            dp_a.close()

    def test_reused_l0_restore_dtype_cast_unbound_oom_filter_and_policy_preservation(
        self, monkeypatch
    ):
        from gmlx._vendor.mlx_vlm import apc as _apc
        from gmlx.cache.paged_kv import PagedBatchWindowKVCache, build_page_pool_for_model

        # 1. Multi-layer PagedKVCache.restore_dense_kv casts dtype on layer 1+
        # and CoW-moves trimmed admitted leases; reused stacks reset siblings cleanly
        # on set_pending_span/blocks and never wipe live state on released span.
        dp = _make_dense_pool(num_layers=2)
        try:
            ls = dp.create_lease()
            c0 = PagedKVCache.create(dp, ls, 0)
            c1 = PagedKVCache.create(dp, ls, 1)
            k_f16, v_f16 = _rand_kv(1, 2, 24, 64, seed=1250, dtype=mx.float16)
            c0.update_and_fetch(k_f16, v_f16)
            c1.update_and_fetch(k_f16, v_f16)
            mx.eval(*c0.pool_eval_arrays(), *c1.pool_eval_arrays())
            sp_orig = c0.capture_l0_span()
            assert sp_orig is not None

            # Trim layer 0 to 16 and layer 1 to 0 on an admitted lease (so
            # ls_b.admitted=True, ls_b.trimmed=True, b0.offset=16, b1.offset=0),
            # then restore bfloat16 on layer 1 -> hits the multi-layer branch,
            # casts bfloat16->float16, and CoW-moves cleanly without wiping b0
            # or corrupting a captured span.
            k_bf16 = k_f16.astype(mx.bfloat16) * 0.5
            v_bf16 = v_f16.astype(mx.bfloat16) * 0.5
            mx.eval(k_bf16, v_bf16)
            ls_b = dp.create_lease()
            b0 = PagedKVCache.create(dp, ls_b, 0)
            b1 = PagedKVCache.create(dp, ls_b, 1)
            b0.update_and_fetch(k_f16, v_f16)
            b1.update_and_fetch(k_f16, v_f16)
            mx.eval(*b0.pool_eval_arrays(), *b1.pool_eval_arrays())
            sp_b1_orig = b1.capture_l0_span()
            assert sp_b1_orig is not None
            b0.trim(8)
            b1.trim(24)
            assert ls_b.trimmed is True and b0.offset == 16 and b1.offset == 0
            b1.restore_dense_kv(k_bf16, v_bf16, 16)
            mx.eval(*b1.pool_eval_arrays())
            assert b0.offset == 16 and b1.offset == 16
            assert b1.keys.dtype == mx.float16
            # Surviving sibling b0 must retain its exact k_f16[:16] values after CoW move.
            assert _max_abs_diff(b0.keys, k_f16[..., :16, :]) < 1e-5
            assert _max_abs_diff(b0.values, v_f16[..., :16, :]) < 1e-5
            assert _max_abs_diff(b1.keys, k_bf16.astype(mx.float16)[..., :16, :]) < 1e-3
            # Captured layer-1 span from before rollback must remain untouched (k_f16).
            sp_bk, _, _ = sp_b1_orig.materialize()
            assert _max_abs_diff(sp_bk, k_f16) < 1e-5
            sp_b1_orig.release()

            # Trimmed lease with no live span still triggers is_rollback CoW move
            # (incrementing pool_rollback_moves) and preserves surviving b0.keys.
            b0.trim(4)
            b1.trim(16)
            assert ls_b.trimmed is True and b0.offset == 12 and b1.offset == 0
            rb_before = dp.pool_rollback_moves
            b1.restore_dense_kv(k_bf16, v_bf16, 12)
            mx.eval(*b1.pool_eval_arrays())
            assert dp.pool_rollback_moves == rb_before + 1
            assert b0.offset == 12 and b1.offset == 12
            assert _max_abs_diff(b0.keys, k_f16[..., :12, :]) < 1e-5
            assert _max_abs_diff(b1.keys, k_bf16.astype(mx.float16)[..., :12, :]) < 1e-3

            # Released span raises without wiping live b0/b1 or releasing ls_b.
            sp_dead = b0.capture_l0_span()
            assert sp_dead is not None
            sp_dead.release()
            with pytest.raises(RuntimeError):
                b0.set_pending_span(sp_dead.span, 12)
            assert ls_b.admitted is True and len(ls_b.pages) > 0
            assert b0.offset == 12 and b1.offset == 12
            assert _max_abs_diff(b0.keys, k_f16[..., :12, :]) < 1e-5
            assert _max_abs_diff(b1.keys, k_bf16.astype(mx.float16)[..., :12, :]) < 1e-3

            # Reused stack [b0, b1] restored with mixed [(_SPAN_TAG, sp_orig), dense_1]
            # preserves layer 0's span when layer 1 writes dense.
            b0.restore_l0_span(sp_orig)
            assert b1.offset == 0
            k_new, v_new = _rand_kv(1, 2, 24, 64, seed=1251, dtype=mx.float16)
            b1.restore_dense_kv(k_new, v_new, 24)
            mx.eval(*b0.pool_eval_arrays(), *b1.pool_eval_arrays())
            assert b0.offset == 24 and b1.offset == 24
            assert _max_abs_diff(b0.keys, k_f16) < 1e-5
            assert _max_abs_diff(b1.keys, k_new) < 1e-5
            sp_orig.release()

            # PagedKVCache.prefix_cache_restore works on active paged cache.
            c0.trim(8)
            c1.trim(8)
            snap_c0 = c0.prefix_cache_snapshot()
            b0.prefix_cache_restore(snap_c0)
            assert b0.offset == 16

            release_prompt_cache([c0, c1, b0, b1])
            dp.drain()
            assert dp.live_page_count() == 0
        finally:
            dp.close()

        # 2. PagedKVCache.set_pending_blocks tuple equality on shared uniform lease
        # + OOM with unbound sibling layer does not raise AssertionError.
        qp = _make_uniform_pool(num_layers=2, bits=8, group_size=64)
        try:
            k_u, v_u = _rand_kv(1, 2, 16, 64, seed=1252)
            ls_u = qp.create_lease()
            q0 = PagedQuantizedKVCache.create(qp, ls_u, 0, group_size=64, bits=8)
            f1 = PagedKVCache.create(qp, ls_u, 1)
            q0.update_and_fetch(k_u, v_u)
            mx.eval(*q0.pool_eval_arrays())
            # Layer 1 is intentionally unbound; forcing _switch_lease_to_dense
            # both when admitted and when holding a pending_span with pending_len > 0
            # must not hit AssertionError in gather_pages_layer.
            sp_u = q0.capture_l0_span()
            assert sp_u is not None
            q0._switch_lease_to_dense()
            assert q0._dense_fallback is True and f1._dense_fallback is True
            assert qp.layer_streams(1) is None

            ls_pend = qp.create_lease()
            pq0 = PagedQuantizedKVCache.create(qp, ls_pend, 0, group_size=64, bits=8)
            pf1 = PagedKVCache.create(qp, ls_pend, 1)
            pq0.set_pending_span(sp_u.span, 16)
            pf1.set_pending_span(sp_u.span, 16)
            assert ls_pend.admitted is False and ls_pend.pending_len == 16
            pq0._switch_lease_to_dense()
            assert pq0._dense_fallback is True and pf1._dense_fallback is True
            assert pq0.offset == 16 and pf1.offset == 0
            sp_u.release()

            # Tuple passed to PagedKVCache.set_pending_blocks after PagedQuantizedKVCache
            # must not clear or unpin pending_blocks.
            ls_blk = qp.create_lease()
            bq0 = PagedQuantizedKVCache.create(qp, ls_blk, 0, group_size=64, bits=8)
            bf1 = PagedKVCache.create(qp, ls_blk, 1)
            released_flag = [False]

            class _FakeHandle:
                def release(self):
                    released_flag[0] = True

            h_tup = (_FakeHandle(),)
            bq0.set_pending_blocks(h_tup, 16)
            bf1.set_pending_blocks(h_tup, 16)
            assert released_flag[0] is False
            release_prompt_cache([bq0, bf1])
            assert released_flag[0] is True
            qp.drain()
        finally:
            qp.close()

        # 3. Interior kv_quant_unsupported flag survives warm hits, dense copy,
        # merge, to_dense_batch, and _align_exact_batch_caches_to_kv_policy.
        class _UnsupHybridLM(nn.Module):
            def __init__(self):
                super().__init__()
                self.layers = [object() for _ in range(4)]
                self.args = types.SimpleNamespace(
                    model_type="llama",
                    max_position_embeddings=4096,
                    num_hidden_layers=4,
                    num_key_value_heads=2,
                    head_dim=64,
                )

            def make_cache(self):
                out = [KVCache() for _ in range(4)]
                out[1].kv_quant_unsupported = True
                return out

        monkeypatch.setenv("GMLX_KV_PAGED", "kv8")
        lm_u = _UnsupHybridLM()
        pol_s = resolve_kv_quant_policy(
            lm_u.make_cache(),
            kv_bits=8,
            kv_group_size=64,
            scheme="uniform",
            mode="single",
            head_dim=64,
        )
        p_u = build_page_pool_for_model(lm_u, kv_policy=ServeKvPolicy(pol_s, pol_s))
        assert p_u is not None
        try:
            ls_p = p_u.create_lease()
            # Created without template (as _lookup_exact_paged / make_warm_kv_cache do):
            # layer 1 must auto-stamp kv_quant_unsupported=True.
            p0 = PagedQuantizedKVCache.create(p_u, ls_p, 0, group_size=64, bits=8)
            p1 = PagedKVCache.create(p_u, ls_p, 1)
            p2 = PagedQuantizedKVCache.create(p_u, ls_p, 2, group_size=64, bits=8)
            p3 = PagedKVCache.create(p_u, ls_p, 3)
            assert getattr(p1, "kv_quant_unsupported", False) is True
            assert getattr(p3, "kv_quant_unsupported", False) is False
            ku, vu = _rand_kv(1, 2, 16, 64, seed=1253)
            for c in (p0, p1, p2, p3):
                c.update_and_fetch(ku, vu)
            mx.eval(*(a for c in (p0, p1, p2, p3) for a in c.pool_eval_arrays()))
            assert getattr(p1._detached_dense_copy(), "kv_quant_unsupported", False) is True
            m1 = PagedKVCache.merge([p1])
            assert getattr(m1, "kv_quant_unsupported", False) is True
            aligned = _apc._align_exact_batch_caches_to_kv_policy(
                [BatchQuantizedKVCache([0], 64, 8), m1, BatchQuantizedKVCache([0], 64, 8), BatchKVCache([0])],
                {"bits": 8, "group_size": 64},
            )
            assert type(aligned[1]) is BatchKVCache
            release_prompt_cache([p0, p1, p2, p3])
            p_u.drain()
        finally:
            p_u.close()

        # 4. Cold & mid-prefill left-padded filter() never drives _idx negative
        # across BatchKVCache, BatchQuantizedKVCache, BatchKVarNKVCache, and
        # PagedBatchKVarNKVCache; BatchQuantizedKVCache.filter([]) does not underflow.
        bk = BatchKVCache([20, 0])
        bk.filter(mx.array([0], dtype=mx.int32))
        assert bk._idx == 0 and int(bk.left_padding[0].item()) == 20
        bk2 = BatchKVCache([20, 0])
        k12, v12 = _rand_kv(2, 2, 12, 64, seed=1254)
        bk2.update_and_fetch(k12, v12)
        bk2.filter(mx.array([0], dtype=mx.int32))
        assert bk2._idx == 0 and bk2.keys is None and int(bk2.left_padding[0].item()) == 8

        bq = BatchQuantizedKVCache([20, 0], group_size=64, bits=8)
        bq.filter(mx.array([0], dtype=mx.int32))
        assert bq._idx == 0 and int(bq.left_padding[0].item()) == 20
        bq.filter(mx.array([], dtype=mx.int32))
        assert bq._idx == 0 and bq.keys is None and int(bq.left_padding.size) == 0

        bkv = BatchKVarNKVCache([20, 0], k_bits=6, v_bits=6, tail_tokens=128)
        bkv.filter([0])
        assert bkv._idx == 0 and list(bkv._pads) == [20]
        bkv_neg = BatchKVarNKVCache([20, 0], k_bits=6, v_bits=6, tail_tokens=128)
        bkv_neg.filter([-1])
        assert bkv_neg._idx == 0 and list(bkv_neg._pads) == [0]

        # 5. PagedBatchQuantizedKVCache meta_state / from_state, extend ValueError
        # precedence, non-empty extend clearing _row_ends/_right_padding,
        # to_dense_batch with _row_ends + cold _query_left_pad, and
        # PagedWindowKVCache.prefix_cache_restore empty reset.
        qp_m = _make_uniform_pool(num_layers=2, bits=8, group_size=64)
        try:
            l1 = qp_m.create_lease()
            r0 = PagedQuantizedKVCache.create(qp_m, l1, 0, group_size=64, bits=8)
            r0.update_and_fetch(k12[:1], v12[:1])
            mx.eval(*r0.pool_eval_arrays())
            pbq = PagedBatchQuantizedKVCache(qp_m, 0, [r0], group_size=64, bits=8)
            assert pbq.meta_state == ("12", "64", "8")
            pbq_rt = PagedBatchQuantizedKVCache.from_state(pbq.state, pbq.meta_state)
            assert isinstance(pbq_rt, BatchQuantizedKVCache) and pbq_rt._idx == 12
            bad_dense = BatchQuantizedKVCache([0], group_size=32, bits=4)
            with pytest.raises(ValueError, match="geometry mismatch"):
                pbq.extend(bad_dense)
            l2 = qp_m.create_lease()
            r1 = PagedQuantizedKVCache.create(qp_m, l2, 0, group_size=64, bits=8)
            pbq2 = PagedBatchQuantizedKVCache(qp_m, 0, [r1], group_size=64, bits=8, left_padding=[4])
            pbq2._set_row_ends([6])
            pbq2._right_padding = mx.array([2], dtype=mx.int32)
            pbq.extend(pbq2)
            assert pbq2._row_ends is None and pbq2._right_padding is None
            pbq._set_row_ends([12, 10])
            dense_b = pbq.to_dense_batch()
            assert list(dense_b.left_padding.tolist()) == [0, 16]
            release_prompt_cache([pbq])
            qp_m.drain()
        finally:
            qp_m.close()

        wp_r = PagePool(
            num_layers=1,
            page_size=128,
            context_length=1024,
            budget_bytes=16 * 1024 * 1024,
            pool_kind="window",
        )
        try:
            lw = wp_r.create_lease(window_size=128)
            w0 = PagedWindowKVCache.create(wp_r, lw, 0, 128)
            w0.update_and_fetch(k12[:1], v12[:1])
            mx.eval(*w0.pool_eval_arrays())
            assert w0.offset == 12
            w0.prefix_cache_restore({"state": (None, None), "meta_state": (0, 128, 0, 0)})
            assert w0.offset == 0

            # 1-layer PagedBatchWindowKVCache.extend preserves cold left_padding.
            pbw = PagedBatchWindowKVCache(wp_r, 0, [w0], 128)
            from gmlx.cache.kv_cache import BatchRotatingKVCache

            br_cold = BatchRotatingKVCache(max_size=128, left_padding=[0, 10])
            pbw.extend(br_cold)
            assert pbw._idx == 0 and list(pbw._query_left_pad) == [0, 0, 10]
            release_prompt_cache([pbw])
            wp_r.drain()
        finally:
            wp_r.close()

        # 6. GPU-only KVarN checks: 2-layer _dense_fallback extend(active_other),
        # PagedKVarNKVCache.prefix_cache_restore, cold filter, and left-aligned
        # KVarNView in _align_shared_kv_states.
        if mx.default_device() == mx.gpu and mx.metal.is_available() and kq_has_paged_kvarn_ops():
            from gmlx.cache.kvarn_cache import KVarNView
            from gmlx.spec.helpers import _align_shared_kv_states

            kp2 = _make_kvarn_pool(num_layers=2, k_bits=6, v_bits=6, tail_tokens=128)
            try:
                # 2-layer _dense_fallback.extend(active_other) with n_sealed > 0.
                la = kp2.create_lease()
                fa = [
                    PagedBatchKVarNKVCache(kp2, li, [la], [0], k_bits=6, v_bits=6, tail_tokens=128)
                    for li in range(2)
                ]
                lb = kp2.create_lease()
                ab = [
                    PagedBatchKVarNKVCache(kp2, li, [lb], [0], k_bits=6, v_bits=6, tail_tokens=128)
                    for li in range(2)
                ]
                for li in range(2):
                    ka_l, va_l = _rand_kv(1, 2, 320, 128, seed=1260 + li)
                    kb_l, vb_l = _rand_kv(1, 2, 320, 128, seed=1270 + li)
                    fa[li].update_and_fetch(ka_l, va_l)
                    ab[li].update_and_fetch(kb_l, vb_l)
                mx.eval(*(a for c in (*fa, *ab) for a in c.pool_eval_arrays()))
                fa[0]._switch_batch_to_dense()
                assert all(c._dense_fallback for c in fa)
                for li in range(2):
                    fa[li].extend(ab[li])
                    assert len(fa[li].ends) == 2
                assert lb.released is True

                # PagedKVarNKVCache.prefix_cache_restore works on active cache.
                lc = kp2.create_lease()
                pk_c = PagedKVarNKVCache.create(kp2, lc, 0, k_bits=6, v_bits=6, tail_tokens=128)
                src_k = KVarNKVCache(k_bits=6, v_bits=6, tail_tokens=128)
                kk, vk = _rand_kv(1, 2, 320, 128, seed=1280)
                src_k.update_and_fetch(kk, vk)
                mx.eval(*src_k.state)
                pk_c.prefix_cache_restore({"state": src_k.state, "meta_state": src_k.meta_state})
                assert pk_c.offset == 320 and pk_c.n_sealed == 1

                # Cold PagedBatchKVarNKVCache.filter([0]) keeps _idx == 0.
                ld, le = kp2.create_lease(), kp2.create_lease()
                pbk_c = PagedBatchKVarNKVCache(
                    kp2, 0, [ld, le], [20, 0], k_bits=6, v_bits=6, tail_tokens=128
                )
                pbk_c.filter([0])
                assert pbk_c._idx == 0 and list(pbk_c._pads) == [20]

                # _align_shared_kv_states left-aligns unequal-length BatchKVarNKVCache.
                bkv_u = BatchKVarNKVCache([0, 8], k_bits=6, v_bits=6, tail_tokens=128)
                ku_b, vu_b = _rand_kv(2, 2, 20, 128, seed=1281)
                bkv_u.update_and_fetch(ku_b, vu_b)
                aligned_kv = _align_shared_kv_states(
                    {"full_attention": (KVarNView(bkv_u, "k"), KVarNView(bkv_u, "v"))},
                    left_align=True,
                )
                ak, av = aligned_kv["full_attention"]
                # Row 1 had left_padding=8 -> valid tokens [8:20] (len 12) must sit at [0:12]!
                r1_raw_k, _ = bkv_u._raw_row(1)
                assert _max_abs_diff(ak[1:2, :, :12, :], r1_raw_k[:, :, 8:20, :]) < 1e-3
                assert float(mx.max(mx.abs(ak[1:2, :, 12:, :])).item()) == 0.0

                # RowLease.has_other_populated_batch_owner ignores same-layer and
                # empty batch owners, and detects populated other-layer owners.
                la_o = kp2.create_lease()
                pb_o0 = PagedBatchKVarNKVCache(
                    kp2, 0, [la_o], [0], k_bits=6, v_bits=6, tail_tokens=128
                )
                rc_o0 = pb_o0.row_cache(0)
                rc_o1 = PagedKVarNKVCache.create(
                    kp2, la_o, 1, k_bits=6, v_bits=6, tail_tokens=128
                )
                assert la_o.has_other_populated_batch_owner(rc_o0) is False
                assert la_o.has_other_populated_batch_owner(rc_o1) is False
                pb_o0.update_and_fetch(kk[:, :, :32, :], vk[:, :, :32, :])
                assert la_o.has_other_populated_batch_owner(rc_o0) is False
                assert la_o.has_other_populated_batch_owner(rc_o1) is True

                # B == 1 BatchKVarNKVCache routes through kvarn_attention with is_batch=True.
                from gmlx.cache import kvarn_sdpa as _ksdpa

                seen_b: list[bool] = []
                orig_vc = _ksdpa._vector_chunks

                def _spy_vc(*a, **kw):
                    seen_b.append(bool(kw.get("is_batch", False)))
                    return orig_vc(*a, **kw)

                with monkeypatch.context() as mp:
                    mp.setattr(_ksdpa, "_vector_chunks", _spy_vc)
                    bkv_one = BatchKVarNKVCache([0], k_bits=6, v_bits=6, tail_tokens=128)
                    bkv_one.update_and_fetch(kk[:, :, :32, :], vk[:, :, :32, :])
                    q_one = mx.zeros((1, 4, 1, 128), dtype=mx.float16)
                    out_one = _ksdpa.kvarn_attention(q_one, bkv_one, 128**-0.5, None)
                    mx.eval(out_one)
                    assert seen_b and all(seen_b)

                release_prompt_cache([pk_c, pbk_c, pb_o0])
                kp2.drain()
                assert kp2.live_page_count() == 0
            finally:
                kp2.close()

        # 7. BatchKVCache / PagedBatchKVCache / PagedBatchQuantizedKVCache
        # filter() with _row_ends never produces negative _row_ends or _idx;
        # PagedWindowKVCache.restore_dense_kv slices L > off on _dense_fallback;
        # PagedBatchWindowKVCache.extend validates max_size before num_layers;
        # paged_sdpa q_len == 1 does not probe _fa_pool_ok when decode_pool runs.
        bk_re = BatchKVCache([20, 20, 0])
        k12_3, v12_3 = _rand_kv(3, 2, 12, 64, seed=1290)
        bk_re.update_and_fetch(k12_3, v12_3)
        bk_re._row_ends_armed = True
        bk_re._set_row_ends([8, 10, 12])
        bk_re.offset = mx.array([-12, -10, 12], dtype=mx.int32)
        bk_re.filter(mx.array([0, 1], dtype=mx.int32))
        assert bk_re._idx == 0 and bk_re.keys is None and bk_re._row_ends is None
        assert list(bk_re.left_padding.tolist()) == [12, 10]
        k4_2, v4_2 = _rand_kv(2, 2, 4, 64, seed=1291)
        out_k_re, _ = bk_re.update_and_fetch(k4_2, v4_2)
        mx.eval(out_k_re)
        assert bk_re._idx == 4

        bk_mix = BatchKVCache([20, 10, 0])
        bk_mix.update_and_fetch(k12_3, v12_3)
        bk_mix._row_ends_armed = True
        bk_mix._set_row_ends([8, 12, 12])
        bk_mix.offset = mx.array([-12, 2, 12], dtype=mx.int32)
        bk_mix.filter(mx.array([0, 1], dtype=mx.int32))
        assert bk_mix._row_ends == [0, 4] and bk_mix._idx == 4

        # Same _row_ends filter invariants on PagedBatchKVCache and PagedBatchQuantizedKVCache.
        dp_re = _make_dense_pool(num_layers=1)
        qp_re = _make_uniform_pool(num_layers=1, bits=8, group_size=64)
        try:
            p_rows = [PagedKVCache.create(dp_re, dp_re.create_lease(), 0) for _ in range(3)]
            pb_re = PagedBatchKVCache(dp_re, 0, p_rows, left_padding=[20, 10, 0])
            pb_re.update_and_fetch(k12_3, v12_3)
            pb_re._row_ends_armed = True
            pb_re._set_row_ends([8, 12, 12])
            pb_re.filter(mx.array([0, 1], dtype=mx.int32))
            assert pb_re._idx >= 0 and (pb_re._row_ends is None or min(pb_re._row_ends) >= 0)
            release_prompt_cache([pb_re])
            dp_re.drain()

            q_rows = [
                PagedQuantizedKVCache.create(qp_re, qp_re.create_lease(), 0, group_size=64, bits=8)
                for _ in range(3)
            ]
            pqb_re = PagedBatchQuantizedKVCache(
                qp_re, 0, q_rows, group_size=64, bits=8, left_padding=[20, 10, 0]
            )
            pqb_re.update_and_fetch(k12_3, v12_3)
            pqb_re._row_ends_armed = True
            pqb_re._set_row_ends([8, 12, 12])
            pqb_re.filter(mx.array([0, 1], dtype=mx.int32))
            assert pqb_re._idx >= 0 and (pqb_re._row_ends is None or min(pqb_re._row_ends) >= 0)
            release_prompt_cache([pqb_re])
            qp_re.drain()
        finally:
            dp_re.close()
            qp_re.close()

        wp_fb = PagePool(
            num_layers=2,
            page_size=128,
            context_length=1024,
            budget_bytes=16 * 1024 * 1024,
            pool_kind="window",
        )
        try:
            lw_fb = wp_fb.create_lease(window_size=128)
            w_fb = PagedWindowKVCache.create(wp_fb, lw_fb, 0, 128)
            w_fb._fall_back_dense()
            k20, v20 = _rand_kv(1, 2, 20, 64, seed=1292)
            w_fb.restore_dense_kv(k20, v20, 12)
            assert w_fb._dense.offset == 12 and w_fb._dense._idx == 12
            assert int(w_fb._dense.keys.shape[2]) == 12

            lw_w = wp_fb.create_lease(window_size=128)
            pbw_m = PagedBatchWindowKVCache(
                wp_fb, 0, [PagedWindowKVCache.create(wp_fb, lw_w, 0, 128)], 128
            )
            from gmlx.cache.kv_cache import BatchRotatingKVCache

            with pytest.raises(ValueError, match="window mismatch"):
                pbw_m.extend(BatchRotatingKVCache(max_size=64, left_padding=[0]))
            release_prompt_cache([pbw_m])
            wp_fb.drain()
        finally:
            wp_fb.close()

        from gmlx.cache import paged_sdpa as _psdpa

        dp_p = _make_dense_pool(num_layers=1)
        try:
            ls_p = dp_p.create_lease()
            c_p = PagedKVCache.create(dp_p, ls_p, 0)
            k16, v16 = _rand_kv(1, 2, 16, 128, seed=1293)
            c_p.update_and_fetch(k16, v16)
            mx.eval(*c_p.pool_eval_arrays())
            pb_p = PagedBatchKVCache(dp_p, 0, [c_p])
            fa_probes: list[int] = []
            orig_fa_probe = _psdpa._probe_fa_pool_ok

            def _spy_fa_probe(*a, **kw):
                fa_probes.append(1)
                return orig_fa_probe(*a, **kw)

            monkeypatch.setattr(_psdpa, "_pool_fa_ok_cache", {})
            monkeypatch.setattr(_psdpa, "_probe_fa_pool_ok", _spy_fa_probe)
            q_dec = mx.zeros((1, 4, 1, 128), dtype=mx.float16)
            out_dec = paged_attention(q_dec, pb_p, 128**-0.5, None)
            mx.eval(out_dec)
            if kq_has_paged_batch_ops():
                assert fa_probes == []
            release_prompt_cache([pb_p])
            dp_p.drain()
        finally:
            dp_p.close()

    def test_already_batched_extend_unwind_and_kvarn_mtp_alignment(
        self, monkeypatch
    ):
        from gmlx._vendor.mlx_vlm.generate import ar as _ar
        from gmlx.cache.apc_pooling import install_batched_cachelist_admission
        from gmlx.eval_guard import guard as _eg
        from gmlx.spec import helpers as _sh

        # 1. Already-batched PagedBatchKVCache _extend_cache failure on later layer
        # and on guard.eval rolls back cache_a to original width and leaks 0 leases/pages.
        dp = _make_dense_pool(num_layers=2)
        try:
            k0, v0 = _rand_kv(1, 2, 16, 64, seed=1300)
            k1, v1 = _rand_kv(1, 2, 12, 64, seed=1301)
            orig_ext = _ar._extend_cache
            try:
                for use_pooled in (False, True):
                    if use_pooled:
                        install_batched_cachelist_admission()
                    la = dp.create_lease()
                    r_a = [PagedKVCache.create(dp, la, i) for i in range(2)]
                    for c in r_a:
                        c.update_and_fetch(k0, v0)
                    mx.eval(*(a for c in r_a for a in c.pool_eval_arrays()))
                    pb_a = [PagedBatchKVCache(dp, i, [r_a[i]]) for i in range(2)]
                    before_pages = dp.live_page_count()

                    # Case A: paged layer 0 mutates pb_a[0] in place from width 1
                    # to width 2 before layer 1 fails on object(). Unwind restores
                    # pb_a[0] to width 1 and releases lb_bad.
                    lb_bad = dp.create_lease()
                    rb_bad0 = PagedKVCache.create(dp, lb_bad, 0)
                    rb_bad0.update_and_fetch(k1, v1)
                    mx.eval(*rb_bad0.pool_eval_arrays())
                    cb_bad_b = [PagedBatchKVCache(dp, 0, [rb_bad0]), object()]
                    with pytest.raises((ValueError, AttributeError)):
                        _ar._extend_cache(pb_a, cb_bad_b)
                    assert pb_a[0].batch_size == 1 and pb_a[1].batch_size == 1
                    assert pb_a[0].rows[0] is r_a[0]
                    assert la.released is False and lb_bad.released is True
                    dp.drain()
                    assert dp.live_page_count() == before_pages
                    assert dp.pool_unclosed_leases == 0

                    # Case B: failure in guard.eval after both layers extended in place.
                    cb_ok = [BatchKVCache([0]) for _ in range(2)]
                    for c in cb_ok:
                        c.update_and_fetch(k1, v1)
                    orig_eg_eval = _eg.eval

                    def _boom(*a, **kw):
                        if kw.get("site") in (
                            "extend-cache-pooled",
                            "extend-cache-batched",
                        ):
                            raise RuntimeError("simulated batched eval failure")
                        return orig_eg_eval(*a, **kw)

                    with monkeypatch.context() as mp:
                        mp.setattr(_eg, "eval", _boom)
                        with pytest.raises(RuntimeError, match="simulated batched eval failure"):
                            _ar._extend_cache(pb_a, cb_ok)
                    assert pb_a[0].batch_size == 1 and pb_a[1].batch_size == 1
                    assert la.released is False
                    dp.drain()
                    assert dp.live_page_count() == before_pages
                    assert dp.pool_unclosed_leases == 0
                    release_prompt_cache(pb_a)
                    dp.drain()
                    assert dp.live_page_count() == 0
                    assert dp.pool_unclosed_leases == 0
            finally:
                _ar._extend_cache = orig_ext
        finally:
            dp.close()

        # 2. _left_align_kvarn_pair tail-zeros when starts == [0, 0] and ends differ,
        # and _mtp_shared_kv_from_prompt_cache(prefix_align_paged_batch=True) aligns
        # batched KVarN layers directly after unequal rollback.
        bkv = BatchKVarNKVCache([0, 0], k_bits=6, v_bits=6, tail_tokens=128)
        k_200, v_200 = _rand_kv(2, 2, 200, 128, seed=1302)
        bkv.update_and_fetch(k_200, v_200)
        bkv._trim_row(1, 40)
        assert bkv.starts == [0, 0] and bkv.ends == [200, 160]
        ak, av = _sh._left_align_kvarn_pair(bkv)
        mx.eval(ak, av)
        assert ak.shape == (2, 2, 200, 128)
        assert float(mx.max(mx.abs(ak[1, :, 160:, :])).item()) == 0.0
        assert float(mx.max(mx.abs(av[1, :, 160:, :])).item()) == 0.0

        class _StubLayer:
            layer_type = "full_attention"

        class _StubInner:
            layers = [_StubLayer()]

        class _StubLM:
            model = _StubInner()

        reread = _sh._mtp_shared_kv_from_prompt_cache(
            _StubLM(), [bkv], prefix_align_paged_batch=True
        )
        assert "full_attention" in reread
        rk, rv = reread["full_attention"]
        mx.eval(rk, rv)
        assert float(mx.max(mx.abs(rk[1, :, 160:, :])).item()) == 0.0
        assert _max_abs_diff(rk, ak) < 1e-6

        # 3. _mtp_verify_without_logits skips redundant owned_copy when model
        # marks shared_kv_sink.detached = True (as Gemma4TextModel does).
        from gmlx.cache import page_pool as _pp

        copy_calls = [0]
        orig_oc = _pp.owned_copy

        def _spy_oc(a):
            copy_calls[0] += 1
            return orig_oc(a)

        class _DetachingInner:
            layers = [_StubLayer(), _StubLayer()]
            first_kv_shared_layer_idx = 1

            def __call__(self, x, cache=None, shared_kv_sink=None, skip_final_norm=False):
                if shared_kv_sink is not None:
                    shared_kv_sink["full_attention"] = (
                        mx.zeros((1, 2, 4, 64), dtype=mx.float16),
                        mx.zeros((1, 2, 4, 64), dtype=mx.float16),
                    )
                    if hasattr(shared_kv_sink, "detached"):
                        shared_kv_sink.detached = True
                return mx.zeros((1, 1, 64), dtype=mx.float16)

        class _DetachingLM:
            model = _DetachingInner()

        dp_d = _make_dense_pool(num_layers=1)
        try:
            pc_d = [PagedKVCache.create(dp_d, dp_d.create_lease(), 0)]
            with monkeypatch.context() as mp:
                mp.setattr(_pp, "owned_copy", _spy_oc)
                res_v = _sh._mtp_verify_without_logits(
                    _DetachingLM(), mx.zeros((1, 1), dtype=mx.int32), pc_d
                )
            assert res_v is not None and "full_attention" in res_v.shared_kv_states
            assert copy_calls[0] == 0
            release_prompt_cache(pc_d)
        finally:
            dp_d.close()

    def test_reattach_pending_from_state_bind_oom_and_kvarn_extend_safety(
        self, monkeypatch
    ):
        from gmlx.cache.paged_kv import PagedBatchWindowKVCache

        # 1. Re-attaching the same pending_span on a reused unadmitted stack
        # resets siblings when self.offset > 0 and updates lease.pending_len after trim.
        dp = _make_dense_pool(num_layers=2)
        try:
            k24, v24 = _rand_kv(1, 2, 24, 64, seed=1310)
            k_alt, v_alt = _rand_kv(1, 2, 24, 64, seed=1311)
            ls_src = dp.create_lease()
            s0 = PagedKVCache.create(dp, ls_src, 0)
            s1 = PagedKVCache.create(dp, ls_src, 1)
            s0.update_and_fetch(k24, v24)
            s1.update_and_fetch(k24, v24)
            mx.eval(*s0.pool_eval_arrays(), *s1.pool_eval_arrays())
            sp = s0.capture_l0_span()
            assert sp is not None

            ls_r = dp.create_lease()
            r0 = PagedKVCache.create(dp, ls_r, 0)
            r1 = PagedKVCache.create(dp, ls_r, 1)
            r0.set_pending_span(sp.span, 24)
            r1.set_pending_span(sp.span, 24)
            # Re-attach same span on r0, then dense restore r1: r1 must be reset
            # to 0 by r0.set_pending_span so r1.restore_dense_kv does not wipe r0.
            r0.set_pending_span(sp.span, 24)
            assert r1.offset == 0
            r1.restore_dense_kv(k_alt, v_alt, 24)
            mx.eval(*r0.pool_eval_arrays(), *r1.pool_eval_arrays())
            assert r0.offset == 24 and r1.offset == 24
            assert _max_abs_diff(r0.keys, k24) < 1e-5
            assert _max_abs_diff(r1.keys, k_alt) < 1e-5

            # Trim unadmitted pending hit then re-attach same span at full length:
            # lease.pending_len must update back from 16 to 24.
            ls_t = dp.create_lease()
            t0 = PagedKVCache.create(dp, ls_t, 0)
            t1 = PagedKVCache.create(dp, ls_t, 1)
            t0.set_pending_span(sp.span, 24)
            t1.set_pending_span(sp.span, 24)
            t0.trim(8)
            t1.trim(8)
            assert ls_t.pending_len == 16
            t0.set_pending_span(sp.span, 24)
            assert ls_t.pending_len == 24 and t1.offset == 0
            t1.set_pending_span(sp.span, 24)
            assert t0.offset == 24 and t1.offset == 24
            assert _max_abs_diff(t0.keys, k24) < 1e-5

            # PagedKVCache.prefix_cache_snapshot detaches before release + audit.
            monkeypatch.setenv("GMLX_KV_PAGED_AUDIT", "1")
            snap = s0.prefix_cache_snapshot()
            sp.release()
            release_prompt_cache([s0, s1, r0, r1, t0, t1])
            dp.drain()
            assert dp.live_page_count() == 0
            assert _max_abs_diff(snap["state"][0], k24) < 1e-5

            # PagedBatchKVCache.from_state + 1-layer dense extend with consumed pad.
            ls_f = dp.create_lease()
            cf = PagedKVCache.create(dp, ls_f, 0)
            cf.update_and_fetch(k24, v24)
            mx.eval(*cf.pool_eval_arrays())
            pbf = PagedBatchKVCache(dp, 0, [cf])
            rest_bk = PagedBatchKVCache.from_state(pbf.state, pbf.meta_state)
            assert type(rest_bk) is BatchKVCache
            rest_bk.filter(mx.array([0], dtype=mx.int32))
            rest_bk.finalize()
            assert int(rest_bk._idx) == 24

            # Consumed cold pad (left_padding=[12], offset=[0]) must not re-apply 12 pad.
            dp1 = _make_dense_pool(num_layers=1)
            try:
                ls1 = dp1.create_lease()
                r1a = PagedKVCache.create(dp1, ls1, 0)
                r1a.update_and_fetch(k24, v24)
                mx.eval(*r1a.pool_eval_arrays())
                pb1 = PagedBatchKVCache(dp1, 0, [r1a])
                dense_consumed = BatchKVCache([12])
                dense_consumed.offset = mx.array([0], dtype=mx.int32)
                pb1.extend(dense_consumed)
                assert pb1._query_left_pad == [0, 0]
                release_prompt_cache([pb1])
                dp1.drain()
            finally:
                dp1.close()

            # _bind_if_needed catches RuntimeError/MemoryError without refusing layer.
            dp_oom = _make_dense_pool(num_layers=1)
            try:
                ls_o = dp_oom.create_lease()
                co = PagedKVCache.create(dp_oom, ls_o, 0)
                with monkeypatch.context() as mp:
                    mp.setattr(
                        dp_oom,
                        "bind_layer",
                        lambda *a, **kw: (_ for _ in ()).throw(MemoryError("slab oom")),
                    )
                    co.update_and_fetch(k24, v24)
                assert co._dense_fallback is True and co.offset == 24
                assert dp_oom.is_layer_refused(0) is False
                release_prompt_cache([co])
                dp_oom.drain()
            finally:
                dp_oom.close()

            release_prompt_cache([pbf])
            dp.drain()
        finally:
            dp.close()

        # 2. PagedBatchQuantizedKVCache.from_state + PagedBatchWindowKVCache.from_state/meta_state.
        qp = _make_uniform_pool(num_layers=1, bits=8, group_size=64)
        wp = PagePool(
            num_layers=1,
            page_size=128,
            context_length=1024,
            budget_bytes=16 * 1024 * 1024,
            pool_kind="window",
        )
        try:
            k16, v16 = _rand_kv(1, 2, 16, 64, seed=1312)
            lq = qp.create_lease()
            rq = PagedQuantizedKVCache.create(qp, lq, 0, group_size=64, bits=8)
            rq.update_and_fetch(k16, v16)
            mx.eval(*rq.pool_eval_arrays())
            pbq = PagedBatchQuantizedKVCache(qp, 0, [rq], group_size=64, bits=8)
            rest_q = PagedBatchQuantizedKVCache.from_state(pbq.state, pbq.meta_state)
            assert type(rest_q) is BatchQuantizedKVCache
            rest_q.filter(mx.array([0], dtype=mx.int32))
            rest_q.finalize()
            assert int(rest_q._idx) == 16
            release_prompt_cache([pbq])
            qp.drain()

            lw = wp.create_lease(window_size=128)
            rw = PagedWindowKVCache.create(wp, lw, 0, 128)
            rw.update_and_fetch(k16, v16)
            mx.eval(*rw.pool_eval_arrays())
            pbw = PagedBatchWindowKVCache(wp, 0, [rw], 128)
            assert len(pbw.meta_state) == 4
            from gmlx.cache.kv_cache import BatchRotatingKVCache

            rest_w = PagedBatchWindowKVCache.from_state(pbw.state, pbw.meta_state)
            assert type(rest_w) is BatchRotatingKVCache
            rest_w.filter(mx.array([0], dtype=mx.int32))
            rest_w.finalize()
            assert int(rest_w._idx) == 16
            release_prompt_cache([pbw])
            wp.drain()
        finally:
            qp.close()
            wp.close()

        # 3. PagedBatchKVarNKVCache(_dense_fallback=True).extend(active_other) and
        # active extend(incompatible PagedKVarNKVCache) validate before mutating other.
        kp = _make_kvarn_pool(num_layers=1, k_bits=6, v_bits=6, tail_tokens=128)
        kp4 = _make_kvarn_pool(num_layers=1, k_bits=4, v_bits=4, tail_tokens=128)
        try:
            k_len_kv = 260 if mx.default_device().type == mx.DeviceType.gpu else 64
            kk, vk = _rand_kv(1, 2, k_len_kv, 128, seed=1313)
            la = kp.create_lease()
            lb = kp4.create_lease()
            pba = PagedBatchKVarNKVCache(kp, 0, [la], [0], k_bits=6, v_bits=6, tail_tokens=128)
            pba.update_and_fetch(kk, vk)
            pba._switch_batch_to_dense()
            other_bad = PagedKVarNKVCache.create(kp4, lb, 0, k_bits=4, v_bits=4, tail_tokens=128)
            other_bad.update_and_fetch(kk, vk)
            mx.eval(*other_bad.pool_eval_arrays())
            assert other_bad._dense_fallback is False and lb.released is False
            with pytest.raises(ValueError):
                pba.extend(other_bad)
            assert other_bad._dense_fallback is False and lb.released is False

            lc = kp.create_lease()
            pbc = PagedBatchKVarNKVCache(kp, 0, [lc], [0], k_bits=6, v_bits=6, tail_tokens=128)
            pbc.update_and_fetch(kk, vk)
            merge_calls = [0]
            orig_merge = PagedBatchKVarNKVCache.merge
            with monkeypatch.context() as mp:
                mp.setattr(
                    PagedBatchKVarNKVCache,
                    "merge",
                    classmethod(
                        lambda cls, rows: merge_calls.__setitem__(0, merge_calls[0] + 1)
                        or orig_merge(rows)
                    ),
                )
                with pytest.raises(ValueError):
                    pbc.extend(other_bad)
                assert merge_calls[0] == 0
                # Same-pool empty vs filled and head-count mismatch also reject
                # before merge() touches batch-owner registration.
                ld_empty = kp.create_lease()
                other_empty = PagedKVarNKVCache.create(
                    kp, ld_empty, 0, k_bits=6, v_bits=6, tail_tokens=128
                )
                with pytest.raises(ValueError, match="empty batch with a filled"):
                    pbc.extend(other_empty)
                assert merge_calls[0] == 0
                le_h = kp.create_lease()
                other_h = PagedKVarNKVCache.create(
                    kp, le_h, 0, k_bits=6, v_bits=6, tail_tokens=128
                )
                kk4, vk4 = _rand_kv(1, 4, 32, 128, seed=1314)
                other_h.update_and_fetch(kk4, vk4)
                with pytest.raises(ValueError, match="head/dim mismatch"):
                    pbc.extend(other_h)
                assert merge_calls[0] == 0
            assert other_bad._dense_fallback is False and lb.released is False
            assert lb.live_batch_owners() == []
            release_prompt_cache([pba, pbc, other_bad, other_empty, other_h])
            kp.drain()
            kp4.drain()
            assert kp.live_page_count() == 0 and kp4.live_page_count() == 0
        finally:
            kp.close()
            kp4.close()

    def test_fa_probe_buckets_uniform_config_and_kv_quant_unsupported_paths(
        self, tmp_path: Path, monkeypatch
    ):
        from gmlx._vendor.mlx_vlm import apc as _apc
        from gmlx.cache import kvarn_sdpa as _ksdpa, paged_sdpa as _psdpa
        from gmlx.cache.apc_manager import GmlxAPCManager
        from gmlx.cache.paged_kv import (
            restore_disk_layers_to_paged,
            uniform_kv_quant_matches_pool,
        )
        from gmlx.cache.prefix_cache import _SPAN_TAG, _restore_entry
        from gmlx.cache.snapshot import ckpt_lookup, ckpt_store

        # 1. _fa_pool_ok checks hasattr(kq, "sdpa_fa_verify_pool") before CPU fast-path,
        # keys on (tile_rows, has_window, q_chunks), and narrow verify skips probing.
        stub_no_fa = types.SimpleNamespace()
        assert _psdpa._fa_pool_ok(stub_no_fa, mx.float16, 128) is False

        seen_fa: list[tuple[int, bool, int]] = []

        def _fake_fa_probe(kq, dtype, d, ext_c, *, tile_rows=16, has_window=False, q_chunks=1):
            seen_fa.append((tile_rows, has_window, q_chunks))
            return tile_rows <= 32

        with monkeypatch.context() as mp:
            mp.setattr(_psdpa, "_pool_fa_ok_cache", {})
            mp.setattr(_psdpa, "_probe_fa_pool_ok", _fake_fa_probe)
            if mx.default_device().type == mx.DeviceType.gpu:
                import mlx_kquant as _kq_m

                if hasattr(_kq_m, "sdpa_fa_verify_pool"):
                    assert _psdpa._fa_pool_ok(
                        _kq_m, mx.float16, 128, n_rows=20, has_window=False, q_chunks=1
                    ) is True
                    assert _psdpa._fa_pool_ok(
                        _kq_m, mx.float16, 128, n_rows=40, has_window=False, q_chunks=1
                    ) is False
                    assert _psdpa._fa_pool_ok(
                        _kq_m, mx.float16, 128, n_rows=20, has_window=True, q_chunks=2
                    ) is True
                    assert seen_fa == [(32, False, 1), (48, False, 1), (32, True, 2)]

        # Narrow verify (q_len=2, gqa=2 -> gqa*q_len=4 < 18) skips _fa_pool_ok.
        dp_nv = _make_dense_pool(num_layers=1)
        try:
            ls_nv = dp_nv.create_lease()
            c_nv = PagedKVCache.create(dp_nv, ls_nv, 0)
            k16, v16 = _rand_kv(1, 2, 16, 128, seed=1320)
            c_nv.update_and_fetch(k16, v16)
            mx.eval(*c_nv.pool_eval_arrays())
            pb_nv = PagedBatchKVCache(dp_nv, 0, [c_nv])
            fa_called = [0]
            with monkeypatch.context() as mp:
                mp.delenv("KQ_DISABLE_NAX", raising=False)
                mp.delenv("KQ_FA_VERIFY_NAX", raising=False)
                mp.delenv("KQ_FA_VERIFY_NAX_WN", raising=False)
                mp.setattr(_psdpa, "_pool_fa_ok_cache", {})
                mp.setattr(
                    _psdpa,
                    "_probe_fa_pool_ok",
                    lambda *a, **kw: fa_called.__setitem__(0, fa_called[0] + 1) or True,
                )
                q_nv = mx.zeros((1, 4, 2, 128), dtype=mx.float16)
                out_nv = paged_attention(q_nv, pb_nv, 128**-0.5, "causal")
                mx.eval(out_nv)
                if kq_has_paged_batch_ops():
                    assert fa_called[0] == 0
            release_prompt_cache([pb_nv])
            dp_nv.drain()
        finally:
            dp_nv.close()

        # 2. uniform_kv_quant_matches_pool rejects TurboQuant, fractional bits,
        # and asymmetric key_bits/value_bits.
        pool_q8 = {"scheme": "uniform", "bits": 8, "group_size": 64}
        assert uniform_kv_quant_matches_pool({"bits": 8, "group_size": 64}, pool_q8) is True
        assert uniform_kv_quant_matches_pool({"scheme": "turboquant", "bits": 8, "group_size": 64}, pool_q8) is False
        assert uniform_kv_quant_matches_pool({"scheme": "uniform", "bits": 4.5, "group_size": 64}, pool_q8) is False
        assert uniform_kv_quant_matches_pool({"scheme": "uniform", "bits": 8, "key_bits": 4, "value_bits": 8, "group_size": 64}, pool_q8) is False
        assert uniform_kv_quant_matches_pool({"scheme": "uniform", "bits": 8, "key_scheme": "turboquant", "group_size": 64}, pool_q8) is False
        assert uniform_kv_quant_matches_pool({"bits": 8, "group_size": None}, pool_q8) is True
        assert uniform_kv_quant_matches_pool({"bits": 8, "group_size": False}, pool_q8) is False
        assert uniform_kv_quant_matches_pool({"bits": 8, "group_size": 0}, pool_q8) is False

        qp_m = _make_uniform_pool(num_layers=2, bits=8, group_size=64)
        try:
            ks2 = [_rand_kv(1, 2, 16, 64, seed=1321 + i)[0] for i in range(2)]
            vs2 = [_rand_kv(1, 2, 16, 64, seed=1323 + i)[1] for i in range(2)]
            for bad_cfg in (
                {"scheme": "turboquant", "bits": 8, "group_size": 64},
                {"scheme": "uniform", "bits": 4.5, "group_size": 64},
                {"scheme": "uniform", "bits": 8, "key_bits": 4, "value_bits": 8, "group_size": 64},
            ):
                with pytest.raises(ValueError, match="does not match pool"):
                    restore_disk_layers_to_paged(qp_m, ks2, vs2, 16, kv_quant_config=bad_cfg)
        finally:
            qp_m.close()

        # 3. kv_quant_unsupported survives BatchKVCache.merge/extract, PagedKVCache,
        # _clone_cache_entry_for_apc, _dense_checkpoint_prefix, exact disk save/load,
        # and make_warm_batch_kv_cache_multi / _align_exact_batch_caches_to_kv_policy.
        kc_u = KVCache()
        k8, v8 = _rand_kv(1, 2, 8, 64, seed=1325)
        kc_u.update_and_fetch(k8, v8)
        kc_u.kv_quant_unsupported = True
        kc_ok = KVCache()
        kc_ok.update_and_fetch(k8, v8)
        bm = BatchKVCache.merge([kc_ok, kc_u])
        assert getattr(bm, "kv_quant_unsupported", False) is True
        assert getattr(bm.extract(0), "kv_quant_unsupported", False) is True
        cl = _apc._clone_cache_entry_for_apc(
            kc_u, min_capacity_tokens=None, eval_targets=[]
        )
        assert getattr(cl, "kv_quant_unsupported", False) is True
        pf = _apc._dense_checkpoint_prefix([kc_u], 4)
        assert getattr(pf[0], "kv_quant_unsupported", False) is True
        aligned = _apc._align_exact_batch_caches_to_kv_policy(
            [bm, BatchKVCache.merge([kc_ok, kc_ok]), BatchKVCache.merge([kc_ok, kc_ok])],
            {"scheme": "uniform", "bits": 8, "group_size": 64},
        )
        assert isinstance(aligned[0], BatchKVCache) and not isinstance(
            aligned[0], BatchQuantizedKVCache
        )
        assert isinstance(aligned[1], BatchQuantizedKVCache)
        assert isinstance(aligned[2], BatchKVCache)

        multi_out, _ = _apc.make_warm_batch_kv_cache_multi(
            [{"warm_cache": [kc_u, kc_ok, kc_ok], "prefix_len": 8}],
            3,
            kv_quant_config={"scheme": "uniform", "bits": 8, "group_size": 64},
        )
        assert isinstance(multi_out[0], BatchKVCache) and getattr(
            multi_out[0], "kv_quant_unsupported", False
        )
        assert isinstance(multi_out[1], BatchQuantizedKVCache)

        disk_u = _apc.DiskBlockStore(
            tmp_path / "unsup_disk", namespace="unsup", num_workers=1
        )
        try:
            key_u = 987654321
            assert disk_u.save_exact_cache(
                key_u, list(range(8)), 0, [kc_u, kc_ok], synchronous=True
            )
            loaded_res = disk_u.load_exact_cache(key_u)
            assert loaded_res is not None
            _, _, loaded_u = loaded_res
            assert getattr(loaded_u[0], "kv_quant_unsupported", False) is True
            assert getattr(loaded_u[1], "kv_quant_unsupported", False) is False
        finally:
            disk_u.close()

        # 4. _ckpt_disk_lookup pre-expansion validation on kvarn_pool prevents
        # width mutation when a short mismatched disk entry is restored.
        kp_val = _make_kvarn_pool(num_layers=1, k_bits=6, v_bits=6, tail_tokens=128)
        disk_kv = _apc.DiskBlockStore(
            tmp_path / "kvarn_val_disk", namespace="kv_val", num_workers=1
        )
        mgr_kv = GmlxAPCManager(num_blocks=32, block_size=16, disk=disk_kv)
        mgr_kv._disk_min_free_ram_bytes = 0
        mgr_kv.kv_pool = kp_val
        try:
            bad_k = [KVarNKVCache(k_bits=4, v_bits=4, tail_tokens=128) for _ in range(3)]
            k32, v32 = _rand_kv(1, 2, 32, 128, seed=1326)
            for c in bad_k:
                c.update_and_fetch(k32, v32)
            arr_k = ArraysCache(size=1)
            arr_k.cache[0] = mx.array([[1.0]], dtype=mx.float16)
            mx.eval(arr_k.cache[0])
            ids_k = list(range(500, 532))
            assert ckpt_store(mgr_kv, ids_k, [*bad_k, arr_k], skeleton_disk=True) > 0
            disk_kv.flush()
            mgr_kv.clear()
            hit_k, hlen_k = ckpt_lookup(mgr_kv, ids_k + [999])
            assert hit_k is not None and hlen_k == 32
            assert all(type(c) is KVarNKVCache for c in hit_k[:3])
            assert kp_val.num_layers == 1

            # sink_cap mismatch (with n_sealed == 0) must also fail pre-expansion validation.
            bad_sink = [
                KVarNKVCache(k_bits=6, v_bits=6, tail_tokens=128, sink_tokens=256)
                for _ in range(3)
            ]
            for c in bad_sink:
                c.update_and_fetch(k32, v32)
            ids_sink = list(range(600, 632))
            assert ckpt_store(mgr_kv, ids_sink, [*bad_sink, arr_k], skeleton_disk=True) > 0
            disk_kv.flush()
            mgr_kv.clear()
            hit_s, hlen_s = ckpt_lookup(mgr_kv, ids_sink + [999])
            assert hit_s is not None and hlen_s == 32
            assert all(type(c) is KVarNKVCache for c in hit_s[:3])
            assert kp_val.num_layers == 1
        finally:
            disk_kv.close()
            kp_val.close()

        # 5. prefix_cache._restore_entry submits mx.async_eval on 3-tuple QuantizedKVCache.
        dp_pc = _make_dense_pool(num_layers=1)
        try:
            ls_pc = dp_pc.create_lease()
            c_pc = PagedKVCache.create(dp_pc, ls_pc, 0)
            k_pc, v_pc = _rand_kv(1, 2, 16, 64, seed=1327)
            c_pc.update_and_fetch(k_pc, v_pc)
            mx.eval(*c_pc.pool_eval_arrays())
            sp_pc = c_pc.capture_l0_span()
            assert sp_pc is not None
            dst_q = QuantizedKVCache(group_size=64, bits=8)
            eval_count = [0]
            orig_ae = mx.async_eval

            def _spy_ae(*a, **kw):
                eval_count[0] += 1
                return orig_ae(*a, **kw)

            with monkeypatch.context() as mp:
                mp.setattr(mx, "async_eval", _spy_ae)
                _restore_entry(dst_q, (_SPAN_TAG, sp_pc))
            assert dst_q.offset == 16 and isinstance(dst_q.keys, tuple)
            assert eval_count[0] >= 1
            sp_pc.release()
            release_prompt_cache([c_pc])
            dp_pc.drain()
        finally:
            dp_pc.close()

        # 6. kvarn_sdpa._fa_runs never poisons _fa_ok on transient error or CPU.
        with monkeypatch.context() as mp:
            iso_fa: dict = {}
            mp.setattr(_ksdpa, "_fa_ok", iso_fa)
            mp.setattr(_ksdpa, "_probe_fa", lambda d: None)
            assert _ksdpa._fa_runs(128) is False
            assert iso_fa == {}

    def test_kvarn_page256_rollback_trim0_reattach_from_state_and_mixed_extend_unwind(
        self, monkeypatch
    ):
        from gmlx._vendor.mlx_vlm.generate import ar as _ar
        from gmlx.cache.apc_pooling import install_batched_cachelist_admission
        from gmlx.cache.kv_cache import BatchRotatingKVCache, CacheList
        from gmlx.cache.paged_kv import PagedBatchWindowKVCache, paged_no_grow

        # 1. Production page_size=256 KVarN pool: max_live_sibling_offset scales
        # by GROUP=128 (not page_size=256), partial single-layer trim arms
        # lease.trimmed=True for CoW rollback, and _bind_records_if_needed re-raises
        # under paged_no_grow.
        if mx.default_device().type == mx.DeviceType.gpu:
            kp256 = _make_kvarn_pool(
                num_layers=2, page_size=256, k_bits=6, v_bits=6, tail_tokens=128
            )
            try:
                ls_k = kp256.create_lease()
                k0 = PagedKVarNKVCache.create(kp256, ls_k, 0, k_bits=6, v_bits=6, tail_tokens=128)
                k1 = PagedKVarNKVCache.create(kp256, ls_k, 1, k_bits=6, v_bits=6, tail_tokens=128)
                k_a, v_a = _rand_kv(1, 2, 400, 128, seed=1340)
                k0.update_and_fetch(k_a, v_a)
                k1.update_and_fetch(k_a, v_a)
                mx.eval(*k0.pool_eval_arrays(), *k1.pool_eval_arrays())
                assert k0.n_sealed == 2 and k1.n_sealed == 2
                # With page_size=256 and 2 sealed groups (256 tokens = 1 page),
                # max_live_sibling_offset must be 256, never 512.
                assert ls_k.max_live_sibling_offset() == 256
                ref_k1, ref_v1 = k1._raw_single()
                mx.eval(ref_k1, ref_v1)

                # Partial single-layer trim on k0 lowers k0.n_sealed from 2 to 1
                # (400 -> 350 tokens = 128 sink + 128 sealed + 94 live) while
                # k1 stays at 2: lease.offset stays 256, lease.trimmed becomes True.
                k0.trim(50)
                assert k0.n_sealed == 1 and k1.n_sealed == 2
                assert ls_k.offset == 256 and ls_k.trimmed is True

                # Re-sealing k0 must trigger rollback CoW move without IndexError
                # and preserve k1's exact sealed records.
                rb0 = kp256.pool_rollback_moves
                k_b, v_b = _rand_kv(1, 2, 60, 128, seed=1341)
                k0.update_and_fetch(k_b, v_b)
                mx.eval(*k0.pool_eval_arrays())
                assert kp256.pool_rollback_moves == rb0 + 1
                assert ls_k.offset == 256
                got_k1, got_v1 = k1._raw_single()
                mx.eval(got_k1, got_v1)
                assert _max_abs_diff(got_k1, ref_k1) < 1e-4
                assert _max_abs_diff(got_v1, ref_v1) < 1e-4
                release_prompt_cache([k0, k1])
                kp256.drain()
                assert kp256.live_page_count() == 0
            finally:
                kp256.close()

            kp_ng = _make_kvarn_pool(num_layers=1, page_size=256, k_bits=6, v_bits=6, tail_tokens=128)
            try:
                ls_ng = kp_ng.create_lease()
                pb_ng = PagedBatchKVarNKVCache(kp_ng, 0, [ls_ng], [0], k_bits=6, v_bits=6, tail_tokens=128)
                with monkeypatch.context() as mp:
                    mp.setattr(
                        kp_ng,
                        "bind_layer",
                        lambda *a, **kw: (_ for _ in ()).throw(MemoryError("oom")),
                    )
                    with paged_no_grow([pb_ng]):
                        with pytest.raises(MemoryError, match="oom"):
                            pb_ng._bind_records_if_needed(2, 128)
                release_prompt_cache([pb_ng])
                kp_ng.drain()
            finally:
                kp_ng.close()

        # 2. Trim-to-0 on layer 0 while layer 1 stays populated on same pending_span:
        # re-attaching layer 0 must reset layer 1 so layer 1 does not wipe layer 0.
        dp = _make_dense_pool(num_layers=2)
        try:
            k24, v24 = _rand_kv(1, 2, 24, 64, seed=1342)
            k_alt, v_alt = _rand_kv(1, 2, 24, 64, seed=1343)
            ls_s = dp.create_lease()
            s0 = PagedKVCache.create(dp, ls_s, 0)
            s1 = PagedKVCache.create(dp, ls_s, 1)
            s0.update_and_fetch(k24, v24)
            s1.update_and_fetch(k24, v24)
            mx.eval(*s0.pool_eval_arrays(), *s1.pool_eval_arrays())
            sp = s0.capture_l0_span()
            assert sp is not None

            ls_r = dp.create_lease()
            r0 = PagedKVCache.create(dp, ls_r, 0)
            r1 = PagedKVCache.create(dp, ls_r, 1)
            r0.set_pending_span(sp.span, 24)
            r1.set_pending_span(sp.span, 24)
            r0.trim(24)
            assert r0.offset == 0 and r1.offset == 24
            r0.set_pending_span(sp.span, 24)
            assert r1.offset == 0
            r1.set_pending_span(sp.span, 24)
            assert r0.offset == 24 and r1.offset == 24

            r0.trim(24)
            r0.set_pending_span(sp.span, 24)
            assert r1.offset == 0
            r1.restore_dense_kv(k_alt, v_alt, 24)
            mx.eval(*r0.pool_eval_arrays(), *r1.pool_eval_arrays())
            assert r0.offset == 24 and r1.offset == 24
            assert _max_abs_diff(r0.keys, k24) < 1e-5
            assert _max_abs_diff(r1.keys, k_alt) < 1e-5

            # PagedBatchKVCache.state with active _row_ends right-aligns shorter rows.
            ls_b0, ls_b1 = dp.create_lease(), dp.create_lease()
            rb0 = PagedKVCache.create(dp, ls_b0, 0)
            rb1 = PagedKVCache.create(dp, ls_b1, 0)
            rb0.update_and_fetch(k24, v24)
            rb1.update_and_fetch(k_alt[:, :, :16, :], v_alt[:, :, :16, :])
            mx.eval(*rb0.pool_eval_arrays(), *rb1.pool_eval_arrays())
            pb_e = PagedBatchKVCache(dp, 0, [rb0, rb1])
            pb_e._row_ends_armed = True
            pb_e._set_pads([0, 0])
            pb_e._set_row_ends([24, 16])
            rest_e = PagedBatchKVCache.from_state(pb_e.state, pb_e.meta_state)
            assert list(rest_e.left_padding.tolist()) == [0, 8]
            assert _max_abs_diff(rest_e.keys[1:2, :, 8:24, :], k_alt[:, :, :16, :]) < 1e-5

            sp.release()
            release_prompt_cache([s0, s1, r0, r1, pb_e])
            dp.drain()
        finally:
            dp.close()

        # 3. PagedBatchWindowKVCache.state / meta_state on mixed warm+cold left-padded
        # rows preserves cold query left-padding in win_lp and matches k.shape[2].
        wp = PagePool(
            num_layers=1,
            page_size=128,
            context_length=1024,
            budget_bytes=16 * 1024 * 1024,
            pool_kind="window",
        )
        try:
            k16, v16 = _rand_kv(1, 2, 16, 64, seed=1344)
            rw0 = PagedWindowKVCache.create(wp, wp.create_lease(window_size=64), 0, 64)
            rw1 = PagedWindowKVCache.create(wp, wp.create_lease(window_size=64), 0, 64)
            rw0.update_and_fetch(k16, v16)
            mx.eval(*rw0.pool_eval_arrays())
            pbw = PagedBatchWindowKVCache(wp, 0, [rw0, rw1], 64)
            object.__setattr__(pbw, "_query_left_pad", [0, 10])
            pbw._set_pads([0, 26])
            pbw._rebind_offset()
            st_w = pbw.state
            ms_w = pbw.meta_state
            assert list(st_w[3].tolist()) == [0, 26]
            assert int(ms_w[2]) == int(st_w[0].shape[2])
            rest_bw = PagedBatchWindowKVCache.from_state(st_w, ms_w)
            assert type(rest_bw) is BatchRotatingKVCache
            assert list(rest_bw.left_padding.tolist()) == [0, 26]
            assert int(rest_bw._idx) == int(rest_bw.keys.shape[2])
            release_prompt_cache([pbw])
            wp.drain()
        finally:
            wp.close()

        # 4. _extend_cache partial-failure unwind rolls back dense BatchKVarNKVCache
        # and CacheList layers in cache_a without leaving mismatched widths.
        dp_m = _make_dense_pool(num_layers=1)
        try:
            k16_128, v16_128 = _rand_kv(1, 2, 16, 128, seed=1345)
            k12_128, v12_128 = _rand_kv(1, 2, 12, 128, seed=1346)
            orig_ext = _ar._extend_cache
            try:
                for use_pooled in (False, True):
                    if use_pooled:
                        install_batched_cachelist_admission()
                    bkv_a = BatchKVarNKVCache([0], k_bits=6, v_bits=6, tail_tokens=128)
                    bkv_a.update_and_fetch(k16_128, v16_128)
                    cl_sub_a = BatchKVCache([0])
                    cl_sub_a.update_and_fetch(k16_128, v16_128)
                    cl_a = CacheList(cl_sub_a)
                    la_m = dp_m.create_lease()
                    ra_m = PagedKVCache.create(dp_m, la_m, 0)
                    ra_m.update_and_fetch(k16_128, v16_128)
                    mx.eval(*ra_m.pool_eval_arrays())
                    pb_m = PagedBatchKVCache(dp_m, 0, [ra_m])
                    before_pg = dp_m.live_page_count()

                    bkv_b = BatchKVarNKVCache([0], k_bits=6, v_bits=6, tail_tokens=128)
                    bkv_b.update_and_fetch(k12_128, v12_128)
                    cl_sub_b = BatchKVCache([0])
                    cl_sub_b.update_and_fetch(k12_128, v12_128)
                    cl_b = CacheList(cl_sub_b)
                    # Layer 2 (pb_m) gets a valid dense BatchKVCache; Layer 3 raises.
                    db_m = BatchKVCache([0])
                    db_m.update_and_fetch(k12_128, v12_128)
                    with pytest.raises((ValueError, AttributeError)):
                        _ar._extend_cache(
                            [bkv_a, cl_a, pb_m, object()],
                            [bkv_b, cl_b, db_m, object()],
                        )
                    assert len(bkv_a.ends) == 1
                    assert cl_a.caches[0].batch_size == 1
                    assert pb_m.batch_size == 1
                    assert la_m.released is False
                    dp_m.drain()
                    assert dp_m.live_page_count() == before_pg
                    assert dp_m.pool_unclosed_leases == 0
                    release_prompt_cache([pb_m])
                    dp_m.drain()
                    assert dp_m.live_page_count() == 0
            finally:
                _ar._extend_cache = orig_ext
        finally:
            dp_m.close()

    def test_window_meta_state_trim0_reuse_kvarn_async_eval_cachelist_unwind_and_tail_probes(
        self, monkeypatch
    ):
        from gmlx._vendor.mlx_vlm import apc as _apc
        from gmlx._vendor.mlx_vlm.generate import ar as _ar
        from gmlx._vendor.mlx_vlm.turboquant import BatchTurboQuantKVCache
        from gmlx.cache import kvarn_sdpa as _ksdpa, paged_sdpa as _psdpa
        from gmlx.cache.apc_pooling import install_batched_cachelist_admission
        from gmlx.cache.kv_cache import (
            BatchRotatingKVCache,
            CacheList,
            opts_out_of_kv_quant,
        )
        from gmlx.cache.paged_kv import (
            PagedBatchWindowKVCache,
            _parse_group_size,
            is_uniform_affine_kv_quant_config,
            paged_no_grow,
            prepare_paged_capacity,
        )
        from gmlx.spec import helpers as _sh

        # 1. PagedBatchWindowKVCache.meta_state emits t_win in meta_state[1] so
        # BatchRotatingKVCache.from_state grows cleanly when r.offset > r.size().
        wp = PagePool(
            num_layers=1,
            page_size=128,
            context_length=1024,
            budget_bytes=16 * 1024 * 1024,
            pool_kind="window",
        )
        try:
            k16, v16 = _rand_kv(1, 2, 16, 64, seed=1400)
            k1, v1 = _rand_kv(1, 2, 1, 64, seed=1401)
            rw = PagedWindowKVCache.create(wp, wp.create_lease(window_size=64), 0, 64)
            rw.restore_dense_kv(k16, v16, offset=100)
            mx.eval(*rw.pool_eval_arrays())
            assert rw.offset == 100 and rw.size() == 16
            pbw = PagedBatchWindowKVCache(wp, 0, [rw], 64)
            assert pbw.meta_state == ("64", "16", "16", "False")
            rest_bw = PagedBatchWindowKVCache.from_state(pbw.state, pbw.meta_state)
            assert int(rest_bw._offset) == 16 and int(rest_bw._idx) == 16
            assert list(rest_bw.offset.tolist()) == [100]
            out_k, out_v = rest_bw.update_and_fetch(k1, v1)
            mx.eval(out_k, out_v)
            assert int(out_k.shape[2]) == 17
            assert list(rest_bw.offset.tolist()) == [101]
            assert _max_abs_diff(out_k[:, :, :16, :], k16) < 1e-5
            assert _max_abs_diff(out_k[:, :, 16:17, :], k1) < 1e-5

            # Partial-window to_dense_batch() and _dense_fallback (state,
            # meta_state, from_state, mixed 2-row win_lp, and 1-token append).
            dense_bw = pbw.to_dense_batch()
            assert int(dense_bw.keys.shape[2]) == 16 and int(dense_bw._offset) == 16
            dk_step, _ = dense_bw.update_and_fetch(k1, v1)
            mx.eval(dk_step)
            assert int(dk_step.shape[2]) == 17

            rw_fb = PagedWindowKVCache.create(wp, wp.create_lease(window_size=64), 0, 64)
            rw_fb.restore_dense_kv(k16, v16, offset=100)
            mx.eval(*rw_fb.pool_eval_arrays())
            rw_fb._switch_lease_to_dense()
            assert rw_fb._dense_fallback is True and rw_fb.size() == 16
            rw_32 = PagedWindowKVCache.create(wp, wp.create_lease(window_size=64), 0, 64)
            k32, v32 = _rand_kv(1, 2, 32, 64, seed=14011)
            rw_32.update_and_fetch(k32, v32)
            mx.eval(*rw_32.pool_eval_arrays())
            pbw_mix = PagedBatchWindowKVCache(wp, 0, [rw_fb, rw_32], 64)
            st_mix = pbw_mix.state
            ms_mix = pbw_mix.meta_state
            assert ms_mix == ("64", "32", "32", "False")
            assert list(st_mix[3].tolist()) == [16, 0]
            rest_mix = PagedBatchWindowKVCache.from_state(st_mix, ms_mix)
            k1_2, v1_2 = _rand_kv(2, 2, 1, 64, seed=14012)
            mk_step, _ = rest_mix.update_and_fetch(k1_2, v1_2)
            mx.eval(mk_step)
            assert int(mk_step.shape[2]) == 33
            fb_k1, _ = rw_fb.update_and_fetch(k1, v1)
            mx.eval(fb_k1)
            assert int(fb_k1.shape[2]) == 17 and rw_fb.offset == 101
            release_prompt_cache([pbw, pbw_mix])
            wp.drain()
        finally:
            wp.close()

        # 2. _pending_attached_layers prevents trim-to-0 on layer 0 from being
        # misclassified as reverse-order restore when reusing [r0, r1] for a
        # different span [sp2_l0, sp2_l1] or [dense_0, sp2_l1], and admit_lease
        # clears _pending_attached_layers so admitted sibling restores stay intact.
        dp = _make_dense_pool(num_layers=2)
        try:
            k24_a, v24_a = _rand_kv(1, 2, 24, 64, seed=1402)
            k24_b, v24_b = _rand_kv(1, 2, 24, 64, seed=1403)
            k24_c, v24_c = _rand_kv(1, 2, 24, 64, seed=1404)
            ls1 = dp.create_lease()
            a0, a1 = (PagedKVCache.create(dp, ls1, i) for i in range(2))
            a0.update_and_fetch(k24_a, v24_a)
            a1.update_and_fetch(k24_a, v24_a)
            mx.eval(*a0.pool_eval_arrays(), *a1.pool_eval_arrays())
            sp1_l0 = a0.capture_l0_span()
            sp1_l1 = a1.capture_l0_span()
            assert sp1_l0 is not None and sp1_l1 is not None

            ls2 = dp.create_lease()
            b0, b1 = (PagedKVCache.create(dp, ls2, i) for i in range(2))
            b0.update_and_fetch(k24_b, v24_b)
            b1.update_and_fetch(k24_b, v24_b)
            mx.eval(*b0.pool_eval_arrays(), *b1.pool_eval_arrays())
            sp2_l0 = b0.capture_l0_span()
            sp2_l1 = b1.capture_l0_span()
            assert sp2_l0 is not None and sp2_l1 is not None

            # Case 2a: sp1 attached -> r0.trim(24) -> restore [sp2_l0, sp2_l1].
            ls_r = dp.create_lease()
            r0, r1 = (PagedKVCache.create(dp, ls_r, i) for i in range(2))
            r0.restore_l0_span(sp1_l0)
            r1.restore_l0_span(sp1_l1)
            r0.trim(24)
            assert r0.offset == 0 and r1.offset == 24
            r0.restore_l0_span(sp2_l0)
            assert ls_r.admitted is False and r1.offset == 0
            r1.restore_l0_span(sp2_l1)
            assert r0.offset == 24 and r1.offset == 24
            assert _max_abs_diff(r0.keys, k24_b) < 1e-5
            assert ls_r.admitted is True and ls_r._pending_attached_layers == set()
            assert ls_r._touched_layers == {0, 1}
            assert _max_abs_diff(r1.keys, k24_b) < 1e-5

            # Case 2b: unadmitted sp2 attached -> r0.trim(24) -> restore [dense_0, sp1_l1].
            # (Reading r0.keys/r1.keys above admitted ls_r, so re-attach sp2 first.)
            r0.restore_l0_span(sp2_l0)
            r1.restore_l0_span(sp2_l1)
            assert ls_r.admitted is False and ls_r._pending_attached_layers == {0, 1}
            r0.trim(24)
            assert r0.offset == 0 and r1.offset == 24
            r0.restore_dense_kv(k24_c, v24_c, 24)
            assert ls_r.admitted is True and ls_r._pending_attached_layers == set()
            assert r1.offset == 0
            r1.restore_l0_span(sp1_l1)
            mx.eval(*r0.pool_eval_arrays(), *r1.pool_eval_arrays())
            assert r0.offset == 24 and r1.offset == 24
            assert _max_abs_diff(r0.keys, k24_c) < 1e-5
            assert _max_abs_diff(r1.keys, k24_a) < 1e-5

            # Case 2c: prepare_paged_capacity performs CoW rollback move when
            # partial single-layer trim left lease.offset == lease.max_written.
            r0.trim(8)
            assert ls_r.trimmed is True and ls_r.offset == 24 == ls_r.max_written
            rb_prev = dp.pool_rollback_moves
            prepare_paged_capacity([r0, r1], 4)
            assert dp.pool_rollback_moves == rb_prev + 1
            assert ls_r.trimmed is False
            k4, v4 = _rand_kv(1, 2, 4, 64, seed=1405)
            with paged_no_grow([r0, r1]):
                r0.update_and_fetch(k4, v4)
            mx.eval(*r0.pool_eval_arrays())
            assert r0.offset == 20 and r1.offset == 24
            assert _max_abs_diff(r1.keys, k24_a) < 1e-5

            for sp_tmp in (sp1_l0, sp1_l1, sp2_l0, sp2_l1):
                sp_tmp.release()
            release_prompt_cache([a0, a1, b0, b1, r0, r1])
            dp.drain()
            assert dp.live_page_count() == 0
        finally:
            dp.close()

        # 3. _mtp_shared_kv_from_prompt_cache on paged KVarN (B=1 and batched,
        # regardless of prefix_align_paged_batch) submits mx.async_eval so
        # _filter_batch_rows lease release + audit NaN-fill cannot corrupt
        # next_shared_kv. _can_reread_shared_kv is True for KVarN.
        class _StubLayer:
            layer_type = "full_attention"

        class _StubInner:
            layers = [_StubLayer()]

        class _StubLM:
            model = _StubInner()

        assert _sh._can_reread_shared_kv(_StubLM(), [KVarNKVCache()]) is True

        if mx.default_device().type == mx.DeviceType.gpu and kq_has_paged_kvarn_ops():
            with monkeypatch.context() as mp_audit:
                mp_audit.setenv("GMLX_KV_PAGED_AUDIT", "1")
                kp_skv = _make_kvarn_pool(num_layers=1, page_size=256, k_bits=6, v_bits=6, tail_tokens=128)
                try:
                    l0, l1 = kp_skv.create_lease(), kp_skv.create_lease()
                    pbk = PagedBatchKVarNKVCache(
                        kp_skv, 0, [l0, l1], [0, 0], k_bits=6, v_bits=6, tail_tokens=128
                    )
                    k300, v300 = _rand_kv(2, 2, 300, 128, seed=1406)
                    pbk.update_and_fetch(k300, v300)
                    mx.eval(*pbk.pool_eval_arrays())
                    ref_k, ref_v = _sh._left_align_kvarn_pair(pbk)
                    mx.eval(ref_k, ref_v)

                    # Readback without mx.eval before pbk.filter([0]) releases l1
                    # and audit-fills l1's slab pages with NaN.
                    skv_b = _sh._mtp_shared_kv_from_prompt_cache(
                        _StubLM(), [pbk], prefix_align_paged_batch=True
                    )
                    pbk.filter([0])
                    kp_skv.drain()
                    assert l1.released is True
                    got_bk, got_bv = skv_b["full_attention"]
                    mx.eval(got_bk, got_bv)
                    assert not bool(mx.any(mx.isnan(got_bk)).item())
                    assert _max_abs_diff(got_bk, ref_k) < 1e-5
                    assert _max_abs_diff(got_bv, ref_v) < 1e-5

                    # B=1 PagedKVarNKVCache without prefix_align_paged_batch=True.
                    ls_1 = kp_skv.create_lease()
                    pk1 = PagedKVarNKVCache.create(
                        kp_skv, ls_1, 0, k_bits=6, v_bits=6, tail_tokens=128
                    )
                    pk1.update_and_fetch(k300[:1], v300[:1])
                    mx.eval(*pk1.pool_eval_arrays())
                    skv_1 = _sh._mtp_shared_kv_from_prompt_cache(_StubLM(), [pk1])
                    assert "full_attention" in skv_1
                    release_prompt_cache([pk1])
                    kp_skv.drain()
                    got_1k, got_1v = skv_1["full_attention"]
                    mx.eval(got_1k, got_1v)
                    assert not bool(mx.any(mx.isnan(got_1k)).item())

                    release_prompt_cache([pbk])
                    kp_skv.drain()
                finally:
                    kp_skv.close()

            # prepare_paged_capacity on partial single-layer trimmed KVarN
            # performs CoW move before paged_no_grow.
            kp_pg = _make_kvarn_pool(num_layers=2, page_size=256, k_bits=6, v_bits=6, tail_tokens=128)
            try:
                ls_pg = kp_pg.create_lease()
                pk_a = PagedKVarNKVCache.create(kp_pg, ls_pg, 0, k_bits=6, v_bits=6, tail_tokens=128)
                pk_b = PagedKVarNKVCache.create(kp_pg, ls_pg, 1, k_bits=6, v_bits=6, tail_tokens=128)
                k400, v400 = _rand_kv(1, 2, 400, 128, seed=1407)
                pk_a.update_and_fetch(k400, v400)
                pk_b.update_and_fetch(k400, v400)
                mx.eval(*pk_a.pool_eval_arrays(), *pk_b.pool_eval_arrays())
                pk_a.trim(50)
                assert ls_pg.trimmed is True and ls_pg.offset == 256 == ls_pg.max_written
                prepare_paged_capacity([pk_a, pk_b], 60)
                assert ls_pg.trimmed is False
                k60, v60 = _rand_kv(1, 2, 60, 128, seed=1408)
                with paged_no_grow([pk_a, pk_b]):
                    pk_a.update_and_fetch(k60, v60)
                mx.eval(*pk_a.pool_eval_arrays())
                release_prompt_cache([pk_a, pk_b])
                kp_pg.drain()
            finally:
                kp_pg.close()

        # 4. _extend_cache unwind handles PagedBatchKVarNKVCache(_dense_fallback=True)
        # in cache_a and CacheList(ArraysCache, PagedBatchKVCache) with both cold
        # and allocated incoming ArraysCache without leaking or deleting live rows,
        # plus prev_b == 0 empty filter on BatchRotatingKVCache / BatchTurboQuantKVCache
        # and 1-layer dense extend() mid-loop cleanup.
        br_empty = BatchRotatingKVCache(max_size=32, left_padding=[0])
        k8_64, v8_64 = _rand_kv(1, 2, 8, 64, seed=1409)
        br_empty.update_and_fetch(k8_64, v8_64)
        br_empty.filter(mx.array([], dtype=mx.int32))
        assert br_empty.keys is None and br_empty._idx == 0 and br_empty._offset == 0

        btq_empty = BatchTurboQuantKVCache([0], bits=4)
        btq_empty.update_and_fetch(k8_64, v8_64)
        btq_empty.filter(mx.array([], dtype=mx.int32))
        assert btq_empty.keys is None and btq_empty._idx == 0

        dp_1l = _make_dense_pool(num_layers=1)
        try:
            pb_1l = PagedBatchKVCache(
                dp_1l, 0, [PagedKVCache.create(dp_1l, dp_1l.create_lease(), 0)]
            )
            bad_dense_b = BatchKVCache([0, 0])
            k8_b2, v8_b2 = _rand_kv(2, 2, 8, 64, seed=1419)
            bad_dense_b.update_and_fetch(k8_b2, v8_b2)
            orig_ex = bad_dense_b.extract
            bad_dense_b.extract = lambda bi: (
                orig_ex(0) if bi == 0 else (_ for _ in ()).throw(RuntimeError("row1 boom"))
            )
            with pytest.raises(RuntimeError, match="row1 boom"):
                pb_1l.extend(bad_dense_b)
            dp_1l.drain()
            assert dp_1l.pool_unclosed_leases == 0
            release_prompt_cache([pb_1l])
            dp_1l.drain()
            assert dp_1l.live_page_count() == 0
        finally:
            dp_1l.close()

        kp_u = _make_kvarn_pool(num_layers=1, k_bits=6, v_bits=6, tail_tokens=128)
        dp_u = _make_dense_pool(num_layers=1)
        try:
            k16_128, v16_128 = _rand_kv(1, 2, 16, 128, seed=1410)
            k12_128, v12_128 = _rand_kv(1, 2, 12, 128, seed=1411)
            orig_ext = _ar._extend_cache
            try:
                for use_pooled in (False, True):
                    if use_pooled:
                        install_batched_cachelist_admission()

                    # 4a: PagedBatchKVarNKVCache(_dense_fallback=True) in cache_a.
                    lk_a = kp_u.create_lease()
                    pbk_fb = PagedBatchKVarNKVCache(
                        kp_u, 0, [lk_a], [0], k_bits=6, v_bits=6, tail_tokens=128
                    )
                    pbk_fb.update_and_fetch(k16_128, v16_128)
                    pbk_fb._switch_batch_to_dense()
                    assert pbk_fb._dense_fallback is True and len(pbk_fb._dense.ends) == 1
                    assert pbk_fb.to_dense_batch() is not pbk_fb._dense
                    bkv_in = BatchKVarNKVCache([0], k_bits=6, v_bits=6, tail_tokens=128)
                    bkv_in.update_and_fetch(k12_128, v12_128)
                    with pytest.raises((ValueError, AttributeError)):
                        _ar._extend_cache([pbk_fb, object()], [bkv_in, object()])
                    assert len(pbk_fb.ends) == 1 and len(pbk_fb._dense.ends) == 1

                    # 4b: CacheList(unallocated ArraysCache, B=2 PagedBatchKVCache)
                    # extended with cold CacheList and allocated B=1 ArraysCache.
                    for alloc_incoming_arr in (False, True):
                        l_a0, l_a1 = dp_u.create_lease(), dp_u.create_lease()
                        r_a0 = PagedKVCache.create(dp_u, l_a0, 0)
                        r_a1 = PagedKVCache.create(dp_u, l_a1, 0)
                        r_a0.update_and_fetch(k16_128, v16_128)
                        r_a1.update_and_fetch(k16_128, v16_128)
                        mx.eval(*r_a0.pool_eval_arrays(), *r_a1.pool_eval_arrays())
                        arr_a = ArraysCache(size=1)
                        pb_sub_a = PagedBatchKVCache(dp_u, 0, [r_a0, r_a1])
                        cl_a = CacheList(arr_a, pb_sub_a)
                        before_pg = dp_u.live_page_count()

                        l_b0 = dp_u.create_lease()
                        r_b0 = PagedKVCache.create(dp_u, l_b0, 0)
                        r_b0.update_and_fetch(k12_128, v12_128)
                        mx.eval(*r_b0.pool_eval_arrays())
                        arr_b = ArraysCache(size=1)
                        if alloc_incoming_arr:
                            arr_b.cache[0] = mx.ones((1, 4), dtype=mx.float16)
                            mx.eval(arr_b.cache[0])
                        pb_sub_b = PagedBatchKVCache(dp_u, 0, [r_b0])
                        cl_b = CacheList(arr_b, pb_sub_b)

                        with pytest.raises((ValueError, AttributeError)):
                            _ar._extend_cache([cl_a, object()], [cl_b, object()])
                        assert arr_a.cache == [None]
                        assert pb_sub_a.batch_size == 2
                        assert l_a0.released is False and l_a1.released is False
                        assert l_b0.released is True
                        dp_u.drain()
                        assert dp_u.live_page_count() == before_pg
                        assert dp_u.pool_unclosed_leases == 0
                        release_prompt_cache([cl_a])
                        dp_u.drain()
                        assert dp_u.live_page_count() == 0
            finally:
                _ar._extend_cache = orig_ext
        finally:
            kp_u.close()
            dp_u.close()

        # 5. make_warm_kv_cache_from_layers and make_warm_kv_cache honor
        # kv_quant_config["unsupported_mask"] and group_size=None / float bits.
        # is_uniform_affine_kv_quant_config rejects nan/inf. _clone_cache_entry_for_apc
        # preserves kv_quant_unsupported inside CacheList/tuple.
        assert is_uniform_affine_kv_quant_config({"bits": float("inf")}) is False
        assert is_uniform_affine_kv_quant_config({"bits": float("nan")}) is False
        assert is_uniform_affine_kv_quant_config({"bits": 8, "key_bits": float("nan")}) is False
        assert _parse_group_size({"group_size": float("inf")}) is None
        assert _parse_group_size({"group_size": float("nan")}) is None

        qp_w = _make_uniform_pool(num_layers=3, bits=8, group_size=64)
        try:
            ks3 = [_rand_kv(1, 2, 16, 64, seed=1412 + i)[0] for i in range(3)]
            vs3 = [_rand_kv(1, 2, 16, 64, seed=1415 + i)[1] for i in range(3)]
            mx.eval(*ks3, *vs3)
            qcfg_u = {
                "scheme": "uniform",
                "bits": 8.0,
                "group_size": None,
                "unsupported_mask": (True, False, False),
            }
            warm3 = _apc.make_warm_kv_cache_from_layers(
                ks3, vs3, 16, kv_quant_config=qcfg_u, kv_pool=qp_w
            )
            assert type(warm3[0]) is PagedKVCache
            assert getattr(warm3[0], "kv_quant_unsupported", False) is True
            assert type(warm3[1]) is PagedQuantizedKVCache
            assert type(warm3[2]) is PagedKVCache

            # Block-handle restore via make_warm_kv_cache on fresh unbound uniform pool
            # also honors kv_quant_config["unsupported_mask"] and group_size=None.
            qp_blk = _make_uniform_pool(num_layers=3, bits=8, group_size=64)
            try:
                ls_blk = qp_blk.create_lease()
                qp_blk.admit_lease(ls_blk, 16)
                hdl = qp_blk.attach_block_handle(ls_blk, 0, 0, 16, (0, 1, 2))
                assert hdl is not None

                class _BlkStub:
                    def kv_handle(self):
                        return hdl

                warm_blk = _apc.make_warm_kv_cache(
                    [_BlkStub()], kv_quant_config=qcfg_u, kv_pool=qp_blk
                )
                assert type(warm_blk[0]) is PagedKVCache
                assert getattr(warm_blk[0], "kv_quant_unsupported", False) is True
                assert type(warm_blk[1]) is PagedQuantizedKVCache
                release_prompt_cache(warm_blk)
                hdl.release()
                ls_blk.release()
                qp_blk.drain()
                assert qp_blk.live_page_count() == 0
            finally:
                qp_blk.close()

            release_prompt_cache(warm3)
            qp_w.drain()
        finally:
            qp_w.close()

        kc_in_cl = KVCache()
        kc_in_cl.update_and_fetch(k8_64, v8_64)
        kc_in_cl.kv_quant_unsupported = True
        cl_unsup = CacheList(ArraysCache(size=1), kc_in_cl)
        cloned_cl = _apc._clone_cache_entry_for_apc(
            cl_unsup, min_capacity_tokens=None, eval_targets=[]
        )
        assert cloned_cl is not None and opts_out_of_kv_quant(cloned_cl) is True
        cloned_tup = _apc._clone_cache_entry_for_apc(
            (ArraysCache(size=1), kc_in_cl), min_capacity_tokens=None, eval_targets=[]
        )
        assert cloned_tup is not None and opts_out_of_kv_quant(cloned_tup) is True

        # 6. kvarn_sdpa FA probes check kq.sdpa_fa_verify + bq=(16,32,48,64) + NAX env,
        # and paged_sdpa passes has_window=(window > 0 and window < max_kv_len).
        assert [_ksdpa._kvarn_fa_bq(n) for n in (8, 16, 20, 32, 40, 48, 64)] == [
            16,
            16,
            32,
            32,
            48,
            48,
            64,
        ]
        if mx.default_device().type == mx.DeviceType.gpu and not _ksdpa.kvarn_ops_missing():
            import mlx_kquant as _kq_mod

            if hasattr(_kq_mod, "sdpa_fa_verify"):
                with monkeypatch.context() as mp:
                    mp.setattr(_ksdpa, "_fa_ok", {})
                    mp.setattr(_ksdpa, "_fa_pool_ok", {})
                    mp.setattr(
                        _kq_mod,
                        "sdpa_fa_verify",
                        lambda *a, **kw: (_ for _ in ()).throw(
                            RuntimeError("NAX threadgroup exceeds pipeline limit (256)")
                        ),
                    )
                    assert _ksdpa._fa_runs(128, n_rows=8) is False
                    assert _ksdpa._fa_pool_runs(128, 6, 6, 1, mx.float16, n_rows=8) is False

        wp_sdpa = PagePool(
            num_layers=1,
            page_size=128,
            context_length=1024,
            budget_bytes=16 * 1024 * 1024,
            pool_kind="window",
        )
        try:
            k16_128s, v16_128s = _rand_kv(1, 1, 16, 128, seed=1420)
            rw_s = PagedWindowKVCache.create(
                wp_sdpa, wp_sdpa.create_lease(window_size=64), 0, 64
            )
            rw_s.update_and_fetch(k16_128s, v16_128s)
            mx.eval(*rw_s.pool_eval_arrays())
            pbw_s = PagedBatchWindowKVCache(wp_sdpa, 0, [rw_s], 64)
            seen_win: list[bool] = []
            with monkeypatch.context() as mp:
                mp.delenv("KQ_DISABLE_NAX", raising=False)
                mp.delenv("KQ_FA_VERIFY_NAX", raising=False)
                mp.delenv("KQ_FA_VERIFY_NAX_WN", raising=False)
                mp.setattr(_psdpa, "_pool_fa_ok_cache", {})
                mp.setattr(
                    _psdpa,
                    "_probe_fa_pool_ok",
                    lambda *a, **kw: seen_win.append(bool(kw.get("has_window"))) or False,
                )
                # gqa=16, q_len=2 -> gqa*q_len=32 >= 18 -> routes to _fa_pool_ok.
                q_wide = mx.zeros((1, 16, 2, 128), dtype=mx.float16)
                # Pre-wrap (max_kv_len=16 <= window=64): has_window is False.
                out_pre = paged_attention(q_wide, pbw_s, 128**-0.5, "causal", window=64)
                mx.eval(out_pre)
                # Wrapped (max_kv_len=16 > window=8): has_window is True.
                out_wrap = paged_attention(q_wide, pbw_s, 128**-0.5, "causal", window=8)
                mx.eval(out_wrap)
                if mx.default_device().type == mx.DeviceType.gpu and kq_has_paged_batch_ops():
                    assert seen_win == [False, True]
                    # Changing KQ_FA_VERIFY_NAX triggers a separate probe cache key.
                    mp.setenv("KQ_FA_VERIFY_NAX", "0")
                    out_nax0 = paged_attention(q_wide, pbw_s, 128**-0.5, "causal", window=8)
                    mx.eval(out_nax0)
                    assert seen_win == [False, True, True]
            release_prompt_cache([pbw_s])
            wp_sdpa.drain()
        finally:
            wp_sdpa.close()

    def test_partial_window_roundtrip_admitted_reuse_cow_and_extend_guards(
        self, monkeypatch
    ):
        from gmlx._vendor.mlx_vlm import apc_adapters as _adapters
        from gmlx._vendor.mlx_vlm.generate import ar as _ar
        from gmlx._vendor.mlx_vlm.models.minimax_m3_vl.language import (
            MiniMaxM3BatchKVCache,
        )
        from gmlx._vendor.mlx_vlm.turboquant import BatchTurboQuantKVCache
        from gmlx.cache import kvarn_sdpa as _ksdpa
        from gmlx.cache.kv_cache import (
            BatchKVCache,
            BatchQuantizedKVCache,
            BufferedRotatingKVCache,
            RotatingKVCache,
        )
        from gmlx.cache.paged_kv import (
            PagedBatchWindowKVCache,
            _parse_group_size,
            is_uniform_affine_kv_quant_config,
            paged_no_grow,
        )
        from gmlx.models.deepseek_v4.cache import DS4BatchPoolingCache
        from gmlx.spec import helpers as _sh

        # 1. Partial-window PagedWindowKVCache snapshot/clone/restore,
        # BufferedRotatingKVCache.from_state/_state_clone, BatchRotatingKVCache
        # extract(0) and empty .state, and PagedBatchWindowKVCache.make_mask.
        wp = PagePool(
            num_layers=2,
            page_size=128,
            context_length=1024,
            budget_bytes=16 * 1024 * 1024,
            pool_kind="window",
        )
        try:
            k16, v16 = _rand_kv(1, 2, 16, 64, seed=1501)
            k32, v32 = _rand_kv(1, 2, 32, 64, seed=1502)
            k1, v1 = _rand_kv(1, 2, 1, 64, seed=1503)
            mx.eval(k16, v16, k32, v32, k1, v1)

            ls_pw = wp.create_lease(window_size=64)
            rw = PagedWindowKVCache.create(wp, ls_pw, 0, 64)
            rw.restore_dense_kv(k16, v16, 100)
            snap = rw.prefix_cache_snapshot()
            assert len(snap["meta_state"]) == 6

            cloned_rw = _adapters.clone_cache_entry(
                rw, min_capacity_tokens=None, eval_targets=[]
            )
            assert isinstance(cloned_rw, BufferedRotatingKVCache)
            assert cloned_rw.size() == 16 and cloned_rw.offset == 100
            ck_a, _ = cloned_rw.update_and_fetch(k1, v1)
            assert int(ck_a.shape[2]) == 17 and cloned_rw.offset == 101

            plain_rot = RotatingKVCache(max_size=64, keep=0)
            plain_rot.prefix_cache_restore(snap)
            assert isinstance(plain_rot, BufferedRotatingKVCache)
            assert plain_rot.size() == 16 and plain_rot.offset == 100
            pk_a, _ = plain_rot.update_and_fetch(k1, v1)
            assert int(pk_a.shape[2]) == 17 and plain_rot.offset == 101

            # BufferedRotatingKVCache.from_state and _state_clone (6-tuple & 4-tuple).
            b_rt = BufferedRotatingKVCache.from_state(
                cloned_rw.state, cloned_rw.meta_state
            )
            assert b_rt.size() == 17 and b_rt.offset == 101
            assert b_rt.start_position == 84
            b_rt4 = BufferedRotatingKVCache.from_state(
                cloned_rw.state, cloned_rw.meta_state[:4]
            )
            assert b_rt4.start_position == 84
            b_sc = _adapters._state_clone(cloned_rw, [], None)
            assert isinstance(b_sc, BufferedRotatingKVCache)
            assert b_sc.size() == 17 and b_sc.offset == 101

            # Buffered snapshot trimmed to idx == 0 restores empty on PagedWindowKVCache.
            empty_buf_snap = {
                "state": (mx.zeros((1, 2, 256, 64), dtype=mx.float16), mx.zeros((1, 2, 256, 64), dtype=mx.float16)),
                "meta_state": ("0", "64", "84", "0", "84", "64"),
            }
            rw.prefix_cache_restore(empty_buf_snap)
            assert rw.offset == 0 and rw.size() == 0

            # BatchRotatingKVCache.extract(0) on partial-window row and empty .state.
            rw.restore_dense_kv(k16, v16, 100)
            ls_pw2 = wp.create_lease(window_size=64)
            rw2 = PagedWindowKVCache.create(wp, ls_pw2, 0, 64)
            rw2.restore_dense_kv(k32, v32, 32)
            pbw = PagedBatchWindowKVCache(wp, 0, [rw, rw2], 64)
            # make_mask masks the 47 leading zero slots on row 0 and 31 on row 1.
            m_pw = pbw.make_mask(1, return_array=True)
            mx.eval(m_pw)
            assert int(m_pw.shape[-1]) == 64
            assert bool(m_pw[0, 0, 0, 46].item()) is False
            assert bool(m_pw[0, 0, 0, 47].item()) is True
            assert bool(m_pw[1, 0, 0, 30].item()) is False
            assert bool(m_pw[1, 0, 0, 31].item()) is True

            br_partial = pbw.to_dense_batch()
            ex0 = br_partial.extract(0)
            assert isinstance(ex0, BufferedRotatingKVCache)
            assert ex0.size() == 16 and ex0.offset == 100
            m_ex0 = ex0.make_mask(2, return_array=True)
            assert int(m_ex0.shape[-1]) == 18
            exk, _ = ex0.update_and_fetch(k1, v1)
            assert int(exk.shape[2]) == 17 and ex0.offset == 101

            br_partial.filter(mx.array([], dtype=mx.int32))
            st_empty = br_partial.state
            assert st_empty[0] is None and st_empty[1] is None

            # _switch_lease_to_dense(use_buffered=True) keeps offset == 0 when take == 0.
            ls_sw = wp.create_lease(window_size=64)
            ls_sw.explicit_commit = True
            rw_sw = PagedWindowKVCache.create(wp, ls_sw, 0, 64)
            rw_sw.restore_dense_kv(k16, v16, 16)
            d_sw = rw_sw._switch_lease_to_dense(max_offset=0)
            assert isinstance(d_sw, BufferedRotatingKVCache) and d_sw.offset == 0

            release_prompt_cache([pbw])
            wp.drain()
        finally:
            wp.close()

        # 2. Admitted 2-layer trim-to-0 reuse across dense, window, quant, and kvarn
        # plus pending_blocks admission clearing _pending_attached_layers.
        dp = _make_dense_pool(num_layers=2, page_size=128)
        try:
            k24_a, v24_a = _rand_kv(1, 2, 24, 64, seed=1510)
            k24_b, v24_b = _rand_kv(1, 2, 24, 64, seed=1511)
            k24_c, v24_c = _rand_kv(1, 2, 24, 64, seed=1512)
            k4, v4 = _rand_kv(1, 2, 4, 64, seed=1513)

            ls1 = dp.create_lease()
            a0, a1 = (PagedKVCache.create(dp, ls1, i) for i in range(2))
            a0.update_and_fetch(k24_a, v24_a)
            a1.update_and_fetch(k24_a, v24_a)
            mx.eval(*a0.pool_eval_arrays(), *a1.pool_eval_arrays())
            sp1_l0, sp1_l1 = a0.capture_l0_span(), a1.capture_l0_span()
            blk_h = dp.attach_block_handle(ls1, 0, 0, 16, (0, 1))
            assert sp1_l0 is not None and sp1_l1 is not None and blk_h is not None

            ls2 = dp.create_lease()
            b0, b1 = (PagedKVCache.create(dp, ls2, i) for i in range(2))
            b0.update_and_fetch(k24_b, v24_b)
            b1.update_and_fetch(k24_b, v24_b)
            mx.eval(*b0.pool_eval_arrays(), *b1.pool_eval_arrays())
            sp2_l0, sp2_l1 = b0.capture_l0_span(), b1.capture_l0_span()
            assert sp2_l0 is not None and sp2_l1 is not None

            # Admitted via update_and_fetch -> r0.trim(24) -> reuse [sp2_l0, sp2_l1]
            # and [dense_0, sp2_l1] without wiping layer 0.
            ls_u = dp.create_lease()
            u0, u1 = (PagedKVCache.create(dp, ls_u, i) for i in range(2))
            u0.update_and_fetch(k24_a, v24_a)
            u1.update_and_fetch(k24_a, v24_a)
            mx.eval(*u0.pool_eval_arrays(), *u1.pool_eval_arrays())
            u0.trim(24)
            assert u0.offset == 0 and u1.offset == 24
            assert ls_u._touched_layers == {0, 1}
            u0.restore_l0_span(sp2_l0)
            assert ls_u.admitted is False and u1.offset == 0
            u1.restore_l0_span(sp2_l1)
            mx.eval(u0.keys, u1.keys)
            assert _max_abs_diff(u0.keys, k24_b) < 1e-5
            assert _max_abs_diff(u1.keys, k24_b) < 1e-5

            # Admitted via reading r0.keys -> r0.trim(24) -> reuse [dense_0, sp1_l1].
            u0.trim(24)
            u0.restore_dense_kv(k24_c, v24_c, 24)
            assert u1.offset == 0
            u1.restore_l0_span(sp1_l1)
            mx.eval(*u0.pool_eval_arrays(), *u1.pool_eval_arrays())
            assert u0.offset == 24 and u1.offset == 24
            assert _max_abs_diff(u0.keys, k24_c) < 1e-5
            assert _max_abs_diff(u1.keys, k24_a) < 1e-5

            # pending_blocks admission clears _pending_attached_layers and sets _touched_layers.
            ls_pb = dp.create_lease()
            p0, p1 = (PagedKVCache.create(dp, ls_pb, i) for i in range(2))
            p0.set_pending_blocks([blk_h], 16)
            p1.set_pending_blocks([blk_h], 16)
            assert ls_pb._pending_attached_layers == {0, 1}
            dp.admit_lease(ls_pb, 16)
            assert ls_pb._pending_attached_layers == set()
            assert ls_pb._touched_layers == {0, 1}

            # prepare_paged_capacity CoW on trimmed pending span (Repro A) and
            # committed partial-trim (Repro B), and no trim-to-0 resurrection.
            ls_ca = dp.create_lease()
            c0, c1 = (PagedKVCache.create(dp, ls_ca, i) for i in range(2))
            c0.restore_l0_span(sp1_l0)
            c1.restore_l0_span(sp1_l1)
            c0.trim(8)
            assert ls_ca.admitted is False and c0.offset == 16 and c1.offset == 24
            prepare_paged_capacity([c0, c1], 4)
            with paged_no_grow([c0, c1]):
                c0.update_and_fetch(k4, v4)
            mx.eval(*c0.pool_eval_arrays())
            assert c0.offset == 20 and c1.offset == 24

            ls_res = dp.create_lease()
            z0, z1 = (PagedKVCache.create(dp, ls_res, i) for i in range(2))
            z0.restore_l0_span(sp1_l0)
            z1.restore_l0_span(sp1_l1)
            z0.trim(24)
            prepare_paged_capacity([z0, z1], 4)
            assert z0.offset == 0 and z1.offset == 24

            ls_cb = dp.create_lease()
            m0, m1 = (PagedKVCache.create(dp, ls_cb, i) for i in range(2))
            m0.update_and_fetch(k24_a, v24_a)
            m1.update_and_fetch(k24_a, v24_a)
            mx.eval(*m0.pool_eval_arrays(), *m1.pool_eval_arrays())
            sp_hold = m0.capture_l0_span()
            assert sp_hold is not None
            m0.trim(8)
            commit_prompt_cache([m0, m1])
            ls_cb.trimmed = False
            assert ls_cb.offset == 24 and m0.offset == 16
            prepare_paged_capacity([m0, m1], 4)
            with paged_no_grow([m0, m1]):
                m0.update_and_fetch(k4, v4)
            mx.eval(*m0.pool_eval_arrays())
            assert m0.offset == 20 and m1.offset == 24

            for sp_t in (sp1_l0, sp1_l1, sp2_l0, sp2_l1, sp_hold):
                sp_t.release()
            blk_h.release()
            release_prompt_cache([a0, a1, b0, b1, u0, u1, p0, p1, c0, c1, z0, z1, m0, m1])
            dp.drain()
            assert dp.live_page_count() == 0
        finally:
            dp.close()

        # Window and quant admitted trim-to-0 reuse.
        wp2 = PagePool(
            num_layers=2,
            page_size=128,
            context_length=256,
            budget_bytes=8 * 1024 * 1024,
            pool_kind="window",
        )
        try:
            kw, vw = _rand_kv(1, 2, 24, 64, seed=1514)
            kw2, vw2 = _rand_kv(1, 2, 24, 64, seed=1515)
            lwa = wp2.create_lease(window_size=64)
            w0, w1 = (PagedWindowKVCache.create(wp2, lwa, i, 64) for i in range(2))
            w0.update_and_fetch(kw, vw)
            w1.update_and_fetch(kw, vw)
            mx.eval(*w0.pool_eval_arrays(), *w1.pool_eval_arrays())
            wsp0, wsp1 = w0.capture_l0_span(), w1.capture_l0_span()
            assert wsp0 is not None and wsp1 is not None
            w0.trim(24)
            w0.restore_dense_kv(kw2, vw2, 24)
            assert w1.offset == 0
            w1.restore_l0_span(wsp1)
            mx.eval(*w0.pool_eval_arrays(), *w1.pool_eval_arrays())
            assert w0.offset == 24 and w1.offset == 24
            wsp0.release()
            wsp1.release()
            release_prompt_cache([w0, w1])
            wp2.drain()
        finally:
            wp2.close()

        qp2 = _make_uniform_pool(num_layers=2, page_size=128, bits=8, group_size=64)
        try:
            kq_a, vq_a = _rand_kv(1, 2, 24, 64, seed=1516)
            kq_b, vq_b = _rand_kv(1, 2, 24, 64, seed=1517)
            lq = qp2.create_lease()
            q0 = PagedQuantizedKVCache.create(qp2, lq, 0, group_size=64, bits=8)
            q1 = PagedQuantizedKVCache.create(qp2, lq, 1, group_size=64, bits=8)
            q0.update_and_fetch(kq_a, vq_a)
            q1.update_and_fetch(kq_a, vq_a)
            mx.eval(*q0.pool_eval_arrays(), *q1.pool_eval_arrays())
            qsp0, qsp1 = q0.capture_l0_span(), q1.capture_l0_span()
            assert qsp0 is not None and qsp1 is not None
            q0.trim(24)
            q0.restore_l0_span(qsp0)
            assert lq.admitted is False and q1.offset == 0
            q1.restore_l0_span(qsp1)
            assert q0.offset == 24 and q1.offset == 24
            qsp0.release()
            qsp1.release()
            release_prompt_cache([q0, q1])
            qp2.drain()
        finally:
            qp2.close()

        # 3. KVarN stage-only (n_sealed == 0) pending tracking, admitted trim-to-0,
        # and PagedBatchKVarNKVCache.extend with trimmed-to-0 allocated row.
        kp = _make_kvarn_pool(num_layers=2, page_size=256, k_bits=6, v_bits=6, tail_tokens=128)
        try:
            k64, v64 = _rand_kv(1, 2, 64, 128, seed=1520)
            k300, v300 = _rand_kv(1, 2, 300, 128, seed=1521)
            lks = kp.create_lease()
            s0 = PagedKVarNKVCache.create(kp, lks, 0, k_bits=6, v_bits=6, tail_tokens=128)
            s1 = PagedKVarNKVCache.create(kp, lks, 1, k_bits=6, v_bits=6, tail_tokens=128)
            s0.update_and_fetch(k64, v64)
            s1.update_and_fetch(k64, v64)
            sp_short0, sp_short1 = s0.capture_l0_span(), s1.capture_l0_span()
            assert sp_short0 is not None and sp_short1 is not None
            assert sp_short0.span is None and sp_short1.span is None
            dense_short = sp_short0.to_dense_kvarn()

            lkt = kp.create_lease()
            t0 = PagedKVarNKVCache.create(kp, lkt, 0, k_bits=6, v_bits=6, tail_tokens=128)
            t1 = PagedKVarNKVCache.create(kp, lkt, 1, k_bits=6, v_bits=6, tail_tokens=128)
            # Path A: stage-only sp_short0 -> trim(64) -> [dense_short_l1, dense_short_l0].
            t0.restore_kvarn_span(sp_short0)
            t0.trim(64)
            assert lkt._pending_attached_layers == set()
            t1.restore_dense_kvarn(dense_short)
            t0.restore_dense_kvarn(dense_short)
            assert t0.offset == 64 and t1.offset == 64

            # Path B: stage-only [sp_short0, sp_short1] -> t1.trim(64) -> reverse [sp_short1, sp_short0].
            t0.restore_kvarn_span(sp_short0)
            t1.restore_kvarn_span(sp_short1)
            assert lkt._pending_attached_layers == {0, 1}
            t1.trim(64)
            assert t1.offset == 0 and t0.offset == 64
            t1.restore_kvarn_span(sp_short1)
            assert t0.offset == 0 and t1.offset == 64
            t0.restore_kvarn_span(sp_short0)
            assert t0.offset == 64 and t1.offset == 64

            # PagedBatchKVarNKVCache.extend accepts trimmed-to-0 allocated row
            # on empty self and rejects it cleanly on filled self without merging.
            lt_zero = kp.create_lease()
            pz = PagedKVarNKVCache.create(kp, lt_zero, 0, k_bits=6, v_bits=6, tail_tokens=128)
            pz.update_and_fetch(k64, v64)
            pz.trim(64)
            assert pz._allocated() is True and pz.offset == 0
            pbk_empty = PagedBatchKVarNKVCache(
                kp, 0, [], [], k_bits=6, v_bits=6, tail_tokens=128
            )
            pbk_empty.extend(pz)
            assert len(pbk_empty.ends) == 1 and pbk_empty.ends[0] == 0

            lt_fill = kp.create_lease()
            pf = PagedKVarNKVCache.create(kp, lt_fill, 0, k_bits=6, v_bits=6, tail_tokens=128)
            pf.update_and_fetch(k300, v300)
            pbk_fill = PagedBatchKVarNKVCache.merge([pf])
            lt_zero2 = kp.create_lease()
            pz2 = PagedKVarNKVCache.create(kp, lt_zero2, 0, k_bits=6, v_bits=6, tail_tokens=128)
            pz2.update_and_fetch(k64, v64)
            pz2.trim(64)
            with pytest.raises(ValueError, match="empty batch"):
                pbk_fill.extend(pz2)
            assert pz2.lease.live_batch_owners() == []

            release_prompt_cache([s0, s1, t0, t1, pbk_empty, pbk_fill, pz2])
            kp.drain()
        finally:
            kp.close()

        # 4. DS4BatchPoolingCache / MiniMaxM3BatchKVCache batch_size + empty filter,
        # BatchTurboQuantKVCache.filter cold left-pad clamp, cold ArraysCache
        # left_padding restore on unwind, and 1-layer extend type checks.
        ds4 = DS4BatchPoolingCache(ratio=2, left_padding=[0, 2])
        assert ds4.batch_size == 2
        mm3 = MiniMaxM3BatchKVCache([0, 0])
        assert mm3.batch_size == 2
        mm3.update_and_fetch(mx.repeat(k4, 2, axis=0), mx.repeat(v4, 2, axis=0))
        mm3.filter(mx.array([], dtype=mx.int32))
        assert mm3.batch_size == 0 and mm3.index_keys is None

        btq_cold = BatchTurboQuantKVCache([4], bits=4)
        btq_cold.filter(mx.array([0], dtype=mx.int32))
        assert btq_cold._idx == 0 and btq_cold.left_padding.tolist() == [4]

        btq_mix = BatchTurboQuantKVCache([0, 6], bits=4)
        k4_b2, v4_b2 = _rand_kv(2, 2, 4, 64, seed=1522)
        btq_mix.update_and_fetch(k4_b2, v4_b2)
        btq_mix.filter(mx.array([1], dtype=mx.int32))
        assert btq_mix._idx == 0 and btq_mix.keys is None
        assert btq_mix.left_padding.tolist() == [2]

        arr_cold = ArraysCache(size=1)
        arr_cold.left_padding = mx.array([4], dtype=mx.int32)
        arr_in = ArraysCache(size=1)
        arr_in.cache[0] = mx.ones((1, 4), dtype=mx.float16)
        arr_in.left_padding = mx.array([0], dtype=mx.int32)
        with pytest.raises((ValueError, AttributeError)):
            _ar._extend_cache([arr_cold, object()], [arr_in, object()])
        assert arr_cold.cache == [None]
        assert arr_cold.left_padding.tolist() == [4]

        dp1 = _make_dense_pool(num_layers=1)
        wp1 = PagePool(
            num_layers=1,
            page_size=128,
            context_length=256,
            budget_bytes=8 * 1024 * 1024,
            pool_kind="window",
        )
        qp1 = _make_uniform_pool(num_layers=1, bits=8, group_size=64)
        try:
            pb1 = PagedBatchKVCache(dp1, 0, [PagedKVCache.create(dp1, dp1.create_lease(), 0)])
            pw1 = PagedBatchWindowKVCache(
                wp1, 0, [PagedWindowKVCache.create(wp1, wp1.create_lease(window_size=64), 0, 64)], 64
            )
            pq1 = PagedBatchQuantizedKVCache(
                qp1, 0, [PagedQuantizedKVCache.create(qp1, qp1.create_lease(), 0, group_size=64, bits=8)],
                group_size=64, bits=8,
            )
            for bad in (object(), ArraysCache(size=1)):
                with pytest.raises(TypeError):
                    pb1.extend(bad)
                with pytest.raises(TypeError):
                    pw1.extend(bad)
                with pytest.raises(TypeError):
                    pq1.extend(bad)
            with pytest.raises(TypeError):
                pq1.extend(BatchKVCache([0]))
            assert isinstance(BatchQuantizedKVCache([0]), BatchQuantizedKVCache)
            release_prompt_cache([pb1, pw1, pq1])
            dp1.drain()
            wp1.drain()
            qp1.drain()
        finally:
            dp1.close()
            wp1.close()
            qp1.close()

        # 5. _left_align_kvarn_pair empty guard, prefix_align_paged_batch=False,
        # _fa_nax_env_key / _fa_runs under KQ_DISABLE_NAX=1 / missing sdpa_fa_verify,
        # and OverflowError handling in config parsers.
        class _StubLayer:
            layer_type = "full_attention"

        class _StubLM:
            model = type("_Inner", (), {"layers": [_StubLayer()]})()

        class _EmptyKVarNStub:
            kv_quant_scheme = "kvarn"
            starts = [0, 0]
            ends = [0, 0]

            def _allocated(self):
                return True

            def materialize(self):
                raise AssertionError("materialize should not run on empty KVarN")

        assert _sh._left_align_kvarn_pair(_EmptyKVarNStub()) == (None, None)
        assert _sh._mtp_shared_kv_from_prompt_cache(_StubLM(), [_EmptyKVarNStub()]) == {}

        assert is_uniform_affine_kv_quant_config({"bits": 10**400}) is False
        assert is_uniform_affine_kv_quant_config({"bits": 8, "key_bits": 10**400}) is False
        assert _parse_group_size({"group_size": 10**400}) is None

        if mx.default_device().type == mx.DeviceType.gpu and not _ksdpa.kvarn_ops_missing():
            import mlx_kquant as _kq_mod

            with monkeypatch.context() as mp:
                mp.setenv("KQ_DISABLE_NAX", "1")
                mp.delenv("KQ_FA_VERIFY_NAX", raising=False)
                mp.delenv("KQ_FA_VERIFY_NAX_WN", raising=False)
                assert _ksdpa._fa_nax_env_key() == ("1", "", "")
                mp.setattr(_ksdpa, "_fa_ok", {})
                mp.setattr(_ksdpa, "_probe_fa", lambda d: None)
                assert _ksdpa._fa_runs(128) is False

            if hasattr(_kq_mod, "sdpa_fa_verify_kvarn") and hasattr(
                _kq_mod, "sdpa_fa_verify"
            ):
                with monkeypatch.context() as mp:
                    mp.delenv("KQ_DISABLE_NAX", raising=False)
                    mp.delenv("KQ_FA_VERIFY_NAX", raising=False)
                    mp.delenv("KQ_FA_VERIFY_NAX_WN", raising=False)
                    mp.setattr(_ksdpa, "_fa_ok", {})
                    calls = [0]

                    def _fail_fa(*a, **kw):
                        calls[0] += 1
                        raise RuntimeError("NAX threadgroup exceeds pipeline limit")

                    mp.setattr(_kq_mod, "sdpa_fa_verify", _fail_fa)
                    assert _ksdpa._fa_runs(128, n_rows=8) is False
                    assert _ksdpa._fa_runs(128, n_rows=8) is False
                    assert calls[0] == 1

                with monkeypatch.context() as mp:
                    mp.setattr(_ksdpa, "_fa_ok", {})
                    mp.delattr(_kq_mod, "sdpa_fa_verify", raising=False)
                    assert _ksdpa._fa_runs(128, n_rows=8) is False

            kp_pa = _make_kvarn_pool(num_layers=1, page_size=256, k_bits=6, v_bits=6, tail_tokens=128)
            try:
                l0, l1 = kp_pa.create_lease(), kp_pa.create_lease()
                r0 = PagedKVarNKVCache.create(kp_pa, l0, 0, k_bits=6, v_bits=6, tail_tokens=128)
                r1 = PagedKVarNKVCache.create(kp_pa, l1, 0, k_bits=6, v_bits=6, tail_tokens=128)
                k12, v12 = _rand_kv(1, 2, 12, 128, seed=1523)
                k24, v24 = _rand_kv(1, 2, 24, 128, seed=1524)
                r0.update_and_fetch(k12, v12)
                r1.update_and_fetch(k24, v24)
                pbk_pa = PagedBatchKVarNKVCache.merge([r0, r1])
                assert pbk_pa.starts == [0, 0] and pbk_pa.ends == [12, 24]
                la_calls = [0]
                orig_la = _sh._left_align_kvarn_pair

                def _spy_la(c_obj):
                    la_calls[0] += 1
                    return orig_la(c_obj)

                with monkeypatch.context() as mp_la:
                    mp_la.setattr(_sh, "_left_align_kvarn_pair", _spy_la)
                    skv_no_align = _sh._mtp_shared_kv_from_prompt_cache(
                        _StubLM(), [pbk_pa], prefix_align_paged_batch=False
                    )
                    assert la_calls[0] == 0
                    skv_align = _sh._mtp_shared_kv_from_prompt_cache(
                        _StubLM(), [pbk_pa], prefix_align_paged_batch=True
                    )
                    assert la_calls[0] == 1
                na_k = skv_no_align["full_attention"][0]
                al_k = skv_align["full_attention"][0]
                mx.eval(na_k, al_k)
                assert _max_abs_diff(na_k[0:1, :, :12, :], al_k[0:1, :, :12, :]) < 1e-5
                assert float(mx.max(mx.abs(al_k[0:1, :, 12:24, :])).item()) == 0.0
                release_prompt_cache([pbk_pa])
                kp_pa.drain()
            finally:
                kp_pa.close()

        # 6. 4-tuple rotated snapshot onto promoted
        # BufferedRotatingKVCache, keep > 0 from_state preserving _idx, direct
        # update_and_fetch on trimmed-to-0 pending span, unadmitted layer-1
        # repair preserving layer 0, empty KVarNView in shared-KV helpers,
        # MiniMaxM3 mixed filter clamping, and ArraysCache _left_padding_advance.
        k64_r, v64_r = _rand_kv(1, 2, 64, 64, seed=1530)
        k1_r, v1_r = _rand_kv(1, 2, 1, 64, seed=1531)
        mx.eval(k64_r, v64_r, k1_r, v1_r)
        ring_snap = {
            "state": (k64_r, v64_r),
            "meta_state": ("0", "64", "200", "10"),
        }
        buf_rot = BufferedRotatingKVCache(max_size=64, keep=0, buffer_size=64)
        buf_rot.prefix_cache_restore(ring_snap)
        assert buf_rot.size() == 64 and buf_rot._idx == 64 and buf_rot.start_position == 136
        exp_rot = mx.concatenate([k64_r[..., 10:, :], k64_r[..., :10, :]], axis=2)
        assert _max_abs_diff(buf_rot.keys[..., :64, :], exp_rot) < 1e-5

        buf_keep = BufferedRotatingKVCache(max_size=64, keep=4, buffer_size=64)
        buf_keep.keys = k64_r
        buf_keep.values = v64_r
        buf_keep.offset = 200
        buf_keep._idx = 10
        buf_keep.start_position = 0
        bk_rt = BufferedRotatingKVCache.from_state(
            (k64_r, v64_r), buf_keep.meta_state
        )
        assert bk_rt.keep == 4 and bk_rt._idx == 10

        # Direct update_and_fetch on trimmed-to-0 pending span and unadmitted
        # layer-1 repair across dense, window, quant, and stage-only KVarN.
        dp_r = _make_dense_pool(num_layers=2, page_size=128)
        try:
            k24_x, v24_x = _rand_kv(1, 2, 24, 64, seed=1532)
            k4_x, v4_x = _rand_kv(1, 2, 4, 64, seed=1533)
            ls_sx = dp_r.create_lease()
            sx0, sx1 = (PagedKVCache.create(dp_r, ls_sx, i) for i in range(2))
            sx0.update_and_fetch(k24_x, v24_x)
            sx1.update_and_fetch(k24_x, v24_x)
            mx.eval(*sx0.pool_eval_arrays(), *sx1.pool_eval_arrays())
            spx0, spx1 = sx0.capture_l0_span(), sx1.capture_l0_span()
            assert spx0 is not None and spx1 is not None

            ls_d = dp_r.create_lease()
            d0, d1 = (PagedKVCache.create(dp_r, ls_d, i) for i in range(2))
            d0.restore_l0_span(spx0)
            d1.restore_l0_span(spx1)
            d0.trim(24)
            d0.update_and_fetch(k4_x, v4_x)
            assert d0.offset == 4 and d1.offset == 24

            # Unadmitted layer-1 repair preserves layer 0.
            ls_rep = dp_r.create_lease()
            rp0, rp1 = (PagedKVCache.create(dp_r, ls_rep, i) for i in range(2))
            rp0.restore_l0_span(spx0)
            rp1.restore_l0_span(spx1)
            rp0.trim(8)
            rp1.trim(24)
            rp1.restore_dense_kv(k24_x, v24_x, 16)
            assert rp0.offset == 16 and rp1.offset == 16

            spx0.release()
            spx1.release()
            release_prompt_cache([sx0, sx1, d0, d1, rp0, rp1])
            dp_r.drain()
        finally:
            dp_r.close()

        wp_r = PagePool(
            num_layers=2,
            page_size=128,
            context_length=256,
            budget_bytes=8 * 1024 * 1024,
            pool_kind="window",
        )
        try:
            k24_w, v24_w = _rand_kv(1, 2, 24, 64, seed=1534)
            k4_w, v4_w = _rand_kv(1, 2, 4, 64, seed=1535)
            lsw_s = wp_r.create_lease(window_size=64)
            ws0, ws1 = (PagedWindowKVCache.create(wp_r, lsw_s, i, 64) for i in range(2))
            ws0.update_and_fetch(k24_w, v24_w)
            ws1.update_and_fetch(k24_w, v24_w)
            mx.eval(*ws0.pool_eval_arrays(), *ws1.pool_eval_arrays())
            wpx0, wpx1 = ws0.capture_l0_span(), ws1.capture_l0_span()
            assert wpx0 is not None and wpx1 is not None
            lsw_d = wp_r.create_lease(window_size=64)
            wd0, wd1 = (PagedWindowKVCache.create(wp_r, lsw_d, i, 64) for i in range(2))
            wd0.restore_l0_span(wpx0)
            wd1.restore_l0_span(wpx1)
            wd0.trim(24)
            wd0.update_and_fetch(k4_w, v4_w)
            assert wd0.offset == 4 and wd1.offset == 24
            wpx0.release()
            wpx1.release()
            release_prompt_cache([ws0, ws1, wd0, wd1])
            wp_r.drain()
        finally:
            wp_r.close()

        qp_r = _make_uniform_pool(num_layers=2, page_size=128, bits=8, group_size=64)
        try:
            k24_q, v24_q = _rand_kv(1, 2, 24, 64, seed=1536)
            k4_q, v4_q = _rand_kv(1, 2, 4, 64, seed=1537)
            lsq_s = qp_r.create_lease()
            qs0 = PagedQuantizedKVCache.create(qp_r, lsq_s, 0, group_size=64, bits=8)
            qs1 = PagedQuantizedKVCache.create(qp_r, lsq_s, 1, group_size=64, bits=8)
            qs0.update_and_fetch(k24_q, v24_q)
            qs1.update_and_fetch(k24_q, v24_q)
            mx.eval(*qs0.pool_eval_arrays(), *qs1.pool_eval_arrays())
            qpx0, qpx1 = qs0.capture_l0_span(), qs1.capture_l0_span()
            assert qpx0 is not None and qpx1 is not None
            lsq_d = qp_r.create_lease()
            qd0 = PagedQuantizedKVCache.create(qp_r, lsq_d, 0, group_size=64, bits=8)
            qd1 = PagedQuantizedKVCache.create(qp_r, lsq_d, 1, group_size=64, bits=8)
            qd0.restore_l0_span(qpx0)
            qd1.restore_l0_span(qpx1)
            qd0.trim(24)
            qd0.update_and_fetch(k4_q, v4_q)
            assert qd0.offset == 4 and qd1.offset == 24
            qpx0.release()
            qpx1.release()
            release_prompt_cache([qs0, qs1, qd0, qd1])
            qp_r.drain()
        finally:
            qp_r.close()

        kp_rep = _make_kvarn_pool(num_layers=2, page_size=256, k_bits=6, v_bits=6, tail_tokens=128)
        try:
            k64_k, v64_k = _rand_kv(1, 2, 64, 128, seed=1538)
            lsk_rep = kp_rep.create_lease()
            kr0 = PagedKVarNKVCache.create(kp_rep, lsk_rep, 0, k_bits=6, v_bits=6, tail_tokens=128)
            kr1 = PagedKVarNKVCache.create(kp_rep, lsk_rep, 1, k_bits=6, v_bits=6, tail_tokens=128)
            kr0.update_and_fetch(k64_k, v64_k)
            kr1.update_and_fetch(k64_k, v64_k)
            sp_k0 = kr0.capture_l0_span()
            assert sp_k0 is not None
            d_k0 = sp_k0.to_dense_kvarn()
            kr0.trim(32)
            kr1.trim(64)
            kr1.restore_dense_kvarn(d_k0)
            assert kr0.offset == 32 and kr1.offset == 64
            release_prompt_cache([kr0, kr1])
            kp_rep.drain()
        finally:
            kp_rep.close()

        # Empty KVarNView in _align_shared_kv_states and _slice_shared_kv_batch.
        class _EmptyKVView:
            cache = _EmptyKVarNStub()
            side = "k"

        kv_empty_pair = (_EmptyKVView(), _EmptyKVView())
        assert (
            _sh._align_shared_kv_states(
                {"full_attention": kv_empty_pair},
                left_align=True,
                detach=True,
            )
            == {}
        )
        assert (
            _sh._align_shared_kv_states(
                {"full_attention": kv_empty_pair},
                left_align=True,
                detach=False,
            )
            == {}
        )
        assert (
            _sh._slice_shared_kv_batch(
                {"full_attention": kv_empty_pair},
                0,
                [1],
                1,
                already_rolled_back=True,
                prefix_align=True,
            )
            == {}
        )

        # MiniMaxM3BatchKVCache mixed warm+cold filter clamping index_offset.
        mm3_mix = MiniMaxM3BatchKVCache([0, 6])
        k4_m2, v4_m2 = _rand_kv(2, 2, 4, 64, seed=1539)
        mm3_mix.update_and_fetch(k4_m2, v4_m2)
        mm3_mix.update_index_and_fetch(k4_m2)
        mm3_mix.filter(mx.array([1], dtype=mx.int32))
        assert mm3_mix.index_offset == 0 and mm3_mix.index_keys is None
        assert mm3_mix.left_padding.tolist() == [2]

        # Cold ArraysCache with non-zero _left_padding_advance preserves effective
        # left_padding on _extend_cache unwind.
        arr_adv = ArraysCache(size=1)
        arr_adv.left_padding = mx.array([6], dtype=mx.int32)
        arr_adv.advance(2)
        assert arr_adv.left_padding.tolist() == [4]
        arr_in2 = ArraysCache(size=1)
        arr_in2.cache[0] = mx.ones((1, 4), dtype=mx.float16)
        arr_in2.left_padding = mx.array([0], dtype=mx.int32)
        with pytest.raises((ValueError, AttributeError)):
            _ar._extend_cache([arr_adv, object()], [arr_in2, object()])
        assert arr_adv.cache == [None]
        assert arr_adv.left_padding.tolist() == [4]

    def test_buffered_keep_restore_batch_pending_admit_and_unwrap_empty_kvarn(
        self, monkeypatch
    ):
        from gmlx.cache.kv_cache import BufferedRotatingKVCache, RotatingKVCache
        from gmlx.cache.paged_kv import PagedBatchWindowKVCache
        from gmlx.spec import helpers as _sh

        # Wrapped BufferedRotatingKVCache(keep > 0) snapshot/restore keeps ring intact.
        src = BufferedRotatingKVCache(max_size=64, keep=4, buffer_size=64)
        k_seq, v_seq = _rand_kv(1, 2, 71, 64, seed=1540)
        for t in range(70):
            src.update_and_fetch(k_seq[:, :, t : t + 1, :], v_seq[:, :, t : t + 1, :])
        assert src.offset == 70 and src._idx == 10 and int(src.keys.shape[2]) == 64
        snap = src.prefix_cache_snapshot()
        ref_k, ref_v = src.update_and_fetch(k_seq[:, :, 70:71, :], v_seq[:, :, 70:71, :])

        dst_buf = BufferedRotatingKVCache(max_size=64, keep=4, buffer_size=64)
        dst_buf.prefix_cache_restore(snap)
        assert (
            dst_buf.offset == 70
            and dst_buf._idx == 10
            and int(dst_buf.keys.shape[2]) == 64
            and dst_buf.keep == 4
            and dst_buf.start_position == src.start_position
            and dst_buf.buffer_size == 64
        )
        got_k, got_v = dst_buf.update_and_fetch(
            k_seq[:, :, 70:71, :], v_seq[:, :, 70:71, :]
        )
        assert _max_abs_diff(got_k, ref_k) == 0.0
        assert _max_abs_diff(got_v, ref_v) == 0.0

        dst_rot = RotatingKVCache(max_size=64, keep=4)
        dst_rot.prefix_cache_restore(snap)
        assert (
            dst_rot.offset == 70
            and dst_rot._idx == 10
            and int(dst_rot.keys.shape[2]) == 64
        )
        rk, rv = dst_rot.update_and_fetch(k_seq[:, :, 70:71, :], v_seq[:, :, 70:71, :])
        assert _max_abs_diff(rk, ref_k) == 0.0
        assert _max_abs_diff(rv, ref_v) == 0.0

        # Batched pending-span admission preserves a trimmed-to-0 layer offset.
        k24, v24 = _rand_kv(1, 2, 24, 64, seed=1541)
        k4, v4 = _rand_kv(1, 2, 4, 64, seed=1542)
        k4_2, v4_2 = mx.repeat(k4, 2, axis=0), mx.repeat(v4, 2, axis=0)
        cur_stream = mx.default_stream(mx.default_device())

        dp = _make_dense_pool(num_layers=2, page_size=128)
        try:
            ls_s = dp.create_lease()
            s0, s1 = PagedKVCache.create(dp, ls_s, 0), PagedKVCache.create(dp, ls_s, 1)
            s0.update_and_fetch(k24, v24)
            s1.update_and_fetch(k24, v24)
            mx.eval(*s0.pool_eval_arrays(), *s1.pool_eval_arrays())
            px0, px1 = s0.capture_l0_span(), s1.capture_l0_span()
            assert px0 is not None and px1 is not None
            ls_d = dp.create_lease()
            d0, d1 = PagedKVCache.create(dp, ls_d, 0), PagedKVCache.create(dp, ls_d, 1)
            d0.restore_l0_span(px0)
            d1.restore_l0_span(px1)
            d0.trim(24)
            assert not ls_d.admitted and 0 in ls_d._pending_attached_layers
            d_other = PagedKVCache.create(dp, dp.create_lease(), 0)
            b_d = PagedBatchKVCache.merge([d0, d_other])
            if kq_has_paged_batch_ops():
                orig_prep_d = b_d._prepare_row_for_append
                prep_calls_d = 0

                def _spy_prep_d(*a, **kw):
                    nonlocal prep_calls_d
                    prep_calls_d += 1
                    return orig_prep_d(*a, **kw)

                monkeypatch.setattr(b_d, "_prepare_row_for_append", _spy_prep_d)
                b_d.update_and_fetch(k4_2, v4_2)
                assert prep_calls_d >= 1
                assert d0.offset == 4 and d1.offset == 24
            else:
                assert b_d._prepare_row_for_append(d0, k4, v4, 4, cur_stream) is True
                assert ls_d.admitted and d0.offset == 0 and d1.offset == 24
            px0.release()
            px1.release()
            release_prompt_cache([s0, s1, b_d, d1])
            dp.drain()
        finally:
            dp.close()

        wp = PagePool(
            num_layers=2,
            page_size=128,
            context_length=1024,
            budget_bytes=16 * 1024 * 1024,
            pool_kind="window",
        )
        try:
            ls_ws = wp.create_lease(window_size=64)
            ws0, ws1 = (
                PagedWindowKVCache.create(wp, ls_ws, i, 64) for i in range(2)
            )
            ws0.update_and_fetch(k24, v24)
            ws1.update_and_fetch(k24, v24)
            mx.eval(*ws0.pool_eval_arrays(), *ws1.pool_eval_arrays())
            wpx0, wpx1 = ws0.capture_l0_span(), ws1.capture_l0_span()
            assert wpx0 is not None and wpx1 is not None
            ls_wd = wp.create_lease(window_size=64)
            wd0, wd1 = (
                PagedWindowKVCache.create(wp, ls_wd, i, 64) for i in range(2)
            )
            wd0.restore_l0_span(wpx0)
            wd1.restore_l0_span(wpx1)
            wd0.trim(24)
            assert not ls_wd.admitted and 0 in ls_wd._pending_attached_layers
            wd_other = PagedWindowKVCache.create(
                wp, wp.create_lease(window_size=64), 0, 64
            )
            b_wd = PagedBatchWindowKVCache.merge([wd0, wd_other])
            if kq_has_paged_batch_ops():
                orig_prep_w = b_wd._prepare_window_row_for_append
                prep_calls_w = 0

                def _spy_prep_w(*a, **kw):
                    nonlocal prep_calls_w
                    prep_calls_w += 1
                    return orig_prep_w(*a, **kw)

                monkeypatch.setattr(b_wd, "_prepare_window_row_for_append", _spy_prep_w)
                b_wd.update_and_fetch(k4_2, v4_2)
                assert prep_calls_w >= 1
                assert wd0.offset == 4 and wd1.offset == 24
            else:
                assert (
                    b_wd._prepare_window_row_for_append(wd0, k4, v4, 4, cur_stream)
                    is True
                )
                assert ls_wd.admitted and wd0.offset == 0 and wd1.offset == 24
            wpx0.release()
            wpx1.release()
            release_prompt_cache([ws0, ws1, b_wd, wd1])
            wp.drain()
        finally:
            wp.close()

        qp = _make_uniform_pool(num_layers=2, page_size=128, bits=8, group_size=64)
        try:
            ls_qs = qp.create_lease()
            qs0 = PagedQuantizedKVCache.create(qp, ls_qs, 0, group_size=64, bits=8)
            qs1 = PagedQuantizedKVCache.create(qp, ls_qs, 1, group_size=64, bits=8)
            qs0.update_and_fetch(k24, v24)
            qs1.update_and_fetch(k24, v24)
            mx.eval(*qs0.pool_eval_arrays(), *qs1.pool_eval_arrays())
            qpx0, qpx1 = qs0.capture_l0_span(), qs1.capture_l0_span()
            assert qpx0 is not None and qpx1 is not None
            ls_qd = qp.create_lease()
            qd0 = PagedQuantizedKVCache.create(qp, ls_qd, 0, group_size=64, bits=8)
            qd1 = PagedQuantizedKVCache.create(qp, ls_qd, 1, group_size=64, bits=8)
            qd0.restore_l0_span(qpx0)
            qd1.restore_l0_span(qpx1)
            qd0.trim(24)
            assert not ls_qd.admitted and 0 in ls_qd._pending_attached_layers
            qd_other = PagedQuantizedKVCache.create(
                qp, qp.create_lease(), 0, group_size=64, bits=8
            )
            b_qd = PagedBatchQuantizedKVCache.merge([qd0, qd_other])
            if kq_has_paged_batch_ops():
                orig_prep_q = b_qd._prepare_row_for_append
                prep_calls_q = 0

                def _spy_prep_q(*a, **kw):
                    nonlocal prep_calls_q
                    prep_calls_q += 1
                    return orig_prep_q(*a, **kw)

                monkeypatch.setattr(b_qd, "_prepare_row_for_append", _spy_prep_q)
                b_qd.update_and_fetch(k4_2, v4_2)
                assert prep_calls_q >= 1
                assert qd0.offset == 4 and qd1.offset == 24
            else:
                k4_q = mx.quantize(k4, group_size=64, bits=8)
                v4_q = mx.quantize(v4, group_size=64, bits=8)
                assert (
                    b_qd._prepare_row_for_append(qd0, k4_q, v4_q, 4, cur_stream)
                    is True
                )
                assert ls_qd.admitted and qd0.offset == 0 and qd1.offset == 24
            qpx0.release()
            qpx1.release()
            release_prompt_cache([qs0, qs1, b_qd, qd1])
            qp.drain()
        finally:
            qp.close()

        # _unwrap_shared_kv_pair skips empty KVarN views and async-evals paged ones.
        class _EmptyKVarN:
            kv_quant_scheme = "kvarn"
            is_paged_kvarn = True
            offset = 0

            def _allocated(self):
                return False

            def materialize(self):
                raise AssertionError("empty KVarN cache must not materialize")

        class _View:
            def __init__(self, cache, side):
                self.cache = cache
                self.side = side

        empty_kvarn = _EmptyKVarN()
        empty_pair = (_View(empty_kvarn, "k"), _View(empty_kvarn, "v"))
        assert _sh._unwrap_shared_kv_pair(empty_pair) == (None, None)
        assert (
            _sh._align_shared_kv_states(
                {"full_attention": empty_pair}, left_align=False, detach=False
            )
            == {}
        )
        assert (
            _sh._slice_shared_kv_batch(
                {"full_attention": empty_pair},
                0,
                [1],
                1,
                already_rolled_back=True,
                prefix_align=False,
            )
            == {}
        )
        assert _sh._slice_shared_kv_after_reject({"full_attention": empty_pair}, 0) == {}
        assert _sh._slice_shared_kv_after_reject({"full_attention": empty_pair}, 1) == {}

        kp = _make_kvarn_pool(num_layers=1, page_size=256, k_bits=6, v_bits=6, tail_tokens=128)
        try:
            k16, v16 = _rand_kv(1, 2, 16, 128, seed=1543)
            lsk = kp.create_lease()
            kc = PagedKVarNKVCache.create(kp, lsk, 0, k_bits=6, v_bits=6, tail_tokens=128)
            kc.update_and_fetch(k16, v16)
            async_calls: list[int] = []
            orig_async = mx.async_eval

            def _spy_async(*arrs):
                async_calls.append(len(arrs))
                return orig_async(*arrs)

            monkeypatch.setattr(mx, "async_eval", _spy_async)
            uk, uv = _sh._unwrap_shared_kv_pair((_View(kc, "k"), _View(kc, "v")))
            assert uk is not None and uv is not None and int(uk.shape[2]) == 16
            assert async_calls == [2]
            release_prompt_cache([kc])
            kp.drain()
        finally:
            kp.close()

    def test_kv8_mtp_closure_uniform_widths_window_decline_trim_and_refuse(
        self, monkeypatch
    ):
        from gmlx._vendor.mlx_vlm.generate import ar as _ar
        from gmlx.cache import page_pool as _pp
        from gmlx.cache.kv_cache import BatchRotatingKVCache
        from gmlx.cache.kvarn_cache import kvarn_mtp_window_decline
        from gmlx.spec import speculative as _sp
        from gmlx.spec.kv_quant import install_spec_kv_quant

        install_spec_kv_quant()

        # 1. Production PromptProcessingBatch closure omits kv_pool when KV quant is on.
        lm_u = _make_stub_lm(num_layers=3, head_dim=128)
        pol_u = resolve_kv_quant_policy(
            lm_u.make_cache(),
            kv_bits=8,
            kv_group_size=64,
            scheme="uniform",
            mode="single",
            head_dim=128,
        )
        lm_u._gmlx_kv_policy = ServeKvPolicy(pol_u, pol_u)
        p_u = build_page_pool_for_model(
            lm_u, env={"GMLX_KV_PAGED": "kv8"}, context_length=1024
        )
        assert p_u is not None
        seen_closure_pools: list[object] = []
        orig_make_cache = _ar._make_cache

        def _spy_make_cache(*a, **kw):
            seen_closure_pools.append(kw.get("kv_pool"))
            return orig_make_cache(*a, **kw)

        monkeypatch.setattr(_ar, "_make_cache", _spy_make_cache)
        try:
            ppb1 = _ar.PromptProcessingBatch(
                lm_u,
                [0],
                [[1, 2, 3, 4]],
                [8],
                None,
                {},
                prefill_step_size=16,
                kv_bits=8,
                kv_group_size=64,
                kv_quant_scheme="uniform",
                draft_model=object(),
                draft_kind="mtp",
                kv_pool=p_u,
            )
            assert isinstance(ppb1.prompt_cache[0], PagedQuantizedKVCache)
            assert isinstance(ppb1.prompt_cache[1], PagedQuantizedKVCache)
            assert type(ppb1.prompt_cache[2]) is PagedKVCache
            release_prompt_cache(ppb1.prompt_cache)

            seen_closure_pools.clear()
            ppb2 = _ar.PromptProcessingBatch(
                lm_u,
                [1, 2],
                [[1, 2, 3, 4], [5, 6]],
                [8, 8],
                None,
                {},
                prefill_step_size=16,
                kv_bits=8,
                kv_group_size=64,
                kv_quant_scheme="uniform",
                draft_model=object(),
                draft_kind="mtp",
                kv_pool=p_u,
            )
            assert seen_closure_pools == [None]
            assert all(type(c) is BatchKVCache for c in ppb2.prompt_cache)
            k32, v32 = _rand_kv(2, 2, 16, 64, seed=1550)
            k16, v16 = _rand_kv(1, 2, 8, 64, seed=1551)
            for c in ppb2.prompt_cache:
                c.update_and_fetch(k32, v32)
            ppb_inj = _ar.PromptProcessingBatch(
                lm_u,
                [10],
                [[1, 2, 3, 4]],
                [8],
                None,
                {},
                prefill_step_size=16,
                kv_bits=8,
                kv_group_size=64,
                kv_quant_scheme="uniform",
                draft_model=object(),
                draft_kind="mtp",
                kv_pool=p_u,
            )
            assert isinstance(ppb_inj.prompt_cache[0], PagedQuantizedKVCache)
            assert isinstance(ppb_inj.prompt_cache[1], PagedQuantizedKVCache)
            assert type(ppb_inj.prompt_cache[2]) is PagedKVCache
            for c in ppb_inj.prompt_cache:
                c.update_and_fetch(k16, v16)
            _sp._join_injected_caches(ppb2.prompt_cache, ppb_inj.prompt_cache)
            assert all(type(c) is BatchKVCache for c in ppb2.prompt_cache)
            release_prompt_cache(ppb2.prompt_cache)

            seen_closure_pools.clear()
            _ar.PromptProcessingBatch(
                lm_u,
                [3, 4],
                [[1, 2], [3, 4]],
                [8, 8],
                None,
                {},
                prefill_step_size=16,
                kv_bits=None,
                kv_quant_scheme="kvarn",
                draft_model=object(),
                draft_kind="mtp",
                kv_pool=p_u,
            )
            assert seen_closure_pools == [None]
            p_u.drain()
            assert p_u.pool_unclosed_leases == 0
        finally:
            p_u.close()

        # 2. build_page_pool_for_model only builds uniform dense pools for
        # bits=8, group_size=64, head_dim in (64, 128, 256, 512).
        for bad_bits, bad_gs, bad_hd in (
            (4, 64, 128),
            (8, 32, 128),
            (8, 128, 128),
            (8, 64, 192),
            (8, 64, 320),
        ):
            lm_b = _make_stub_lm(num_layers=3, head_dim=bad_hd)
            pol_b = resolve_kv_quant_policy(
                lm_b.make_cache(),
                kv_bits=bad_bits,
                kv_group_size=bad_gs,
                scheme="uniform",
                mode="single",
                head_dim=bad_hd,
            )
            lm_b._gmlx_kv_policy = ServeKvPolicy(pol_b, pol_b)
            assert (
                build_page_pool_for_model(
                    lm_b,
                    env={"GMLX_KV_PAGED": "kv8"},
                    context_length=1024,
                    kv_policy=lm_b._gmlx_kv_policy,
                )
                is None
            )

        lm_g192 = _make_stub_lm(num_layers=3, head_dim=128)
        lm_g192.args.global_head_dim = 192
        pol_g192 = resolve_kv_quant_policy(
            lm_g192.make_cache(),
            kv_bits=8,
            kv_group_size=64,
            scheme="uniform",
            mode="single",
            head_dim=192,
        )
        assert (
            build_page_pool_for_model(
                lm_g192,
                env={"GMLX_KV_PAGED": "kv8"},
                context_length=1024,
                kv_policy=ServeKvPolicy(pol_g192, pol_g192),
            )
            is None
        )

        lm_h192 = _make_stub_lm(num_layers=4, head_dim=192, hybrid_win=128)
        pol_h192 = resolve_kv_quant_policy(
            lm_h192.make_cache(),
            kv_bits=8,
            kv_group_size=64,
            scheme="uniform",
            mode="single",
            head_dim=192,
        )
        p_h192 = build_page_pool_for_model(
            lm_h192,
            env={"GMLX_KV_PAGED": "all"},
            context_length=1024,
            kv_policy=ServeKvPolicy(pol_h192, pol_h192),
        )
        assert p_h192 is not None
        try:
            assert p_h192.pool_kind == "window"
            assert pool_for_kind(p_h192, "dense") is None
        finally:
            p_h192.close()

        lm_h4 = _make_stub_lm(num_layers=4, head_dim=128, hybrid_win=128)
        pol_h4 = resolve_kv_quant_policy(
            lm_h4.make_cache(),
            kv_bits=4,
            kv_group_size=64,
            scheme="uniform",
            mode="single",
            head_dim=128,
        )
        p_h4 = build_page_pool_for_model(
            lm_h4,
            env={"GMLX_KV_PAGED": "all"},
            context_length=1024,
            kv_policy=ServeKvPolicy(pol_h4, pol_h4),
        )
        assert p_h4 is not None
        try:
            assert p_h4.pool_kind == "window"
            assert pool_for_kind(p_h4, "dense") is None
        finally:
            p_h4.close()

        # 3. kvarn_mtp_window_decline recognizes paged window caches.
        wp = PagePool(
            num_layers=2,
            page_size=128,
            context_length=1024,
            budget_bytes=8 * 1024 * 1024,
            pool_kind="window",
        )
        try:
            pw_b = wp.wrap_batch_prompt_cache(
                [BatchRotatingKVCache(256, [0, 0]), BatchKVCache([0, 0])], [0, 0]
            )
            assert type(pw_b[0]).__name__ == "PagedBatchWindowKVCache"
            assert kvarn_mtp_window_decline(pw_b) == (
                "sliding-window cache stack cannot quantize"
            )
            pw_s = wp.wrap_prompt_cache([RotatingKVCache(256), KVCache()])
            assert isinstance(pw_s[0], PagedWindowKVCache)
            assert kvarn_mtp_window_decline(pw_s) == (
                "sliding-window cache stack cannot quantize"
            )
            release_prompt_cache([*pw_b, *pw_s])
            wp.drain()
        finally:
            wp.close()

        # 4. Rollback across L layers scans siblings O(1) times per lease.
        n_layers = 16
        dp = _make_dense_pool(num_layers=n_layers, page_size=256)
        try:
            cs = dp.wrap_batch_prompt_cache(
                [BatchKVCache([0, 0]) for _ in range(n_layers)], [0, 0]
            )
            kz, vz = mx.zeros((2, 1, 32, 64), mx.float16), mx.zeros((2, 1, 32, 64), mx.float16)
            for c in cs:
                c.update_and_fetch(kz, vz)
            leases = [r.lease for r in cs[0].rows]
            scan_calls = 0
            orig_scan = _pp.RowLease._scan_max_live_sibling_offset

            def _spy_scan(self):
                nonlocal scan_calls
                scan_calls += 1
                return orig_scan(self)

            monkeypatch.setattr(_pp.RowLease, "_scan_max_live_sibling_offset", _spy_scan)
            for c in cs:
                c.trim(1)
            assert all(ls.offset == 31 for ls in leases)
            assert scan_calls == 4  # 2 scans per row (layer 0 + layer 15)
            scan_calls = 0
            for c in cs:
                c.trim(1)
            assert all(ls.offset == 30 for ls in leases)
            assert scan_calls == 2  # 1 scan per row on warm cache
            # Partial trim keeps lease.offset at max live sibling until all trim.
            cs[0].trim(4)
            assert all(ls.offset == 30 for ls in leases)
            for c in cs[1:]:
                c.trim(4)
            assert all(ls.offset == 26 for ls in leases)
            # Appending invalidates the cached max before the next trim.
            k1, v1 = mx.zeros((2, 1, 1, 64), mx.float16), mx.zeros((2, 1, 1, 64), mx.float16)
            for c in cs:
                c.update_and_fetch(k1, v1)
            assert all(ls.offset == 27 for ls in leases)
            for c in cs:
                c.trim(1)
            assert all(ls.offset == 26 for ls in leases)
            release_prompt_cache(cs)
            dp.drain()
        finally:
            dp.close()

        # 5. Refused quantizable layer on a uniform pool stays QuantizedKVCache.
        qp = _make_uniform_pool(num_layers=4, page_size=256, bits=8, group_size=64)
        try:
            qp.refuse_layer(1)
            qp.refuse_layer(3)
            out = qp.wrap_prompt_cache([KVCache() for _ in range(4)])
            assert [type(c) for c in out] == [
                PagedQuantizedKVCache,
                QuantizedKVCache,
                PagedQuantizedKVCache,
                KVCache,
            ]
            assert out[1].bits == 8 and out[1].group_size == 64
            release_prompt_cache(out)
            qp.drain()
        finally:
            qp.close()

        # 6. Nested CacheList with rotating/paged-window member declines kvarn MTP.
        from gmlx.cache.kv_cache import CacheList

        assert kvarn_mtp_window_decline([CacheList(KVCache(), RotatingKVCache(256))]) == (
            "sliding-window cache stack cannot quantize"
        )

        # 7. Sibling offset cache invalidates across restore_cursor, same-span
        # re-attach, _fall_back_dense, GC'd sibling, and KVarN batch filter().
        import gc

        dp2 = _make_dense_pool(num_layers=2, page_size=256)
        try:
            k32_s, v32_s = _rand_kv(1, 2, 32, 64, seed=1560)
            ls_c = dp2.create_lease()
            c0, c1 = PagedKVCache.create(dp2, ls_c, 0), PagedKVCache.create(dp2, ls_c, 1)
            c0.update_and_fetch(k32_s[:, :, :24, :], v32_s[:, :, :24, :])
            c1.update_and_fetch(k32_s[:, :, :24, :], v32_s[:, :, :24, :])
            snap0, snap1 = c0.snapshot_cursor(), c1.snapshot_cursor()
            c0.update_and_fetch(k32_s[:, :, 24:, :], v32_s[:, :, 24:, :])
            c1.update_and_fetch(k32_s[:, :, 24:, :], v32_s[:, :, 24:, :])
            c0.trim(8)
            assert ls_c.offset == 32
            c0.restore_cursor(snap0)
            c1.restore_cursor(snap1)
            assert ls_c.offset == 24
            c0.trim(4)
            c1.trim(4)
            assert ls_c.offset == 20

            # Same-span re-attach reset.
            sp_c = c0.capture_l0_span()
            assert sp_c is not None
            ls_sp = dp2.create_lease()
            p0, p1 = PagedKVCache.create(dp2, ls_sp, 0), PagedKVCache.create(dp2, ls_sp, 1)
            p0.set_pending_span(sp_c, 20)
            p1.set_pending_span(sp_c, 20)
            p0.trim(4)
            assert ls_sp.pending_len == 20
            p0.set_pending_span(sp_c, 20)
            assert p1.offset == 0
            p0.trim(4)
            assert ls_sp.pending_len == 16
            sp_c.release()

            # 3-layer non-reset attach raises sibling above a stale-low cached max.
            dp3 = _make_dense_pool(num_layers=3, page_size=256)
            try:
                k24_3, v24_3 = _rand_kv(1, 2, 24, 64, seed=1562)
                ls3s = dp3.create_lease()
                s3 = PagedKVCache.create(dp3, ls3s, 0)
                s3.update_and_fetch(k24_3, v24_3)
                sp3 = s3.capture_l0_span()
                assert sp3 is not None
                ls3 = dp3.create_lease()
                r3_0, r3_1, r3_2 = (PagedKVCache.create(dp3, ls3, i) for i in range(3))
                r3_0.set_pending_span(sp3, 24)
                r3_0.trim(8)
                assert ls3.pending_len == 16
                r3_1.set_pending_span(sp3, 24)
                assert ls3.pending_len == 24
                r3_2.set_pending_span(sp3, 16)
                r3_2.trim(4)
                assert ls3.pending_len == 24
                sp3.release()
                release_prompt_cache([s3, r3_0, r3_1, r3_2])
                dp3.drain()
            finally:
                dp3.close()

            # _fall_back_dense and GC'd sibling must not pin lease.offset.
            ls_fb = dp2.create_lease()
            f0, f1 = PagedKVCache.create(dp2, ls_fb, 0), PagedKVCache.create(dp2, ls_fb, 1)
            f0.update_and_fetch(k32_s, v32_s)
            f1.update_and_fetch(k32_s, v32_s)
            f0.trim(8)
            assert ls_fb.offset == 32
            f1._fall_back_dense()
            f0.trim(4)
            assert ls_fb.offset == 20

            ls_gc = dp2.create_lease()
            g0, g1 = PagedKVCache.create(dp2, ls_gc, 0), PagedKVCache.create(dp2, ls_gc, 1)
            g0.update_and_fetch(k32_s, v32_s)
            g1.update_and_fetch(k32_s, v32_s)
            g0.trim(8)
            assert ls_gc.offset == 32
            del g1
            gc.collect()
            g0.trim(4)
            assert ls_gc.offset == 20

            release_prompt_cache([c0, c1, p0, p1, f0, f1, g0])
            dp2.drain()
        finally:
            dp2.close()

        if kq_has_paged_kvarn_ops() and mx.default_device().type == mx.DeviceType.gpu:
            kp_f = _make_kvarn_pool(
                num_layers=2, page_size=512, k_bits=6, v_bits=6, tail_tokens=128
            )
            try:
                k_kv, v_kv = _rand_kv(2, 2, 528, 128, seed=1561)
                lsa, lsb = kp_f.create_lease(), kp_f.create_lease()
                pbk0 = PagedBatchKVarNKVCache(
                    kp_f, 0, [lsa, lsb], [0, 0], k_bits=6, v_bits=6, tail_tokens=128
                )
                pbk1 = PagedBatchKVarNKVCache(
                    kp_f, 1, [lsa, lsb], [0, 0], k_bits=6, v_bits=6, tail_tokens=128
                )
                pbk0.update_and_fetch(k_kv, v_kv)
                pbk1.update_and_fetch(k_kv, v_kv)
                assert lsb.offset == 384
                pbk0._trim_row(1, 128)
                assert lsb.offset == 384
                pbk0.filter([1])
                pbk1.filter([1])
                pbk1._trim_row(0, 128)
                assert lsb.offset == 256
                release_prompt_cache([pbk0, pbk1])
                kp_f.drain()
            finally:
                kp_f.close()

    def test_decode_ckpt_tick_paged_kvarn_capture_assemble_retire_and_cleanup(
        self, monkeypatch
    ):
        _need_kvarn_pool_ops()
        from gmlx.cache import retire_key as _rk
        from gmlx.cache.apc_manager import GmlxAPCManager
        from gmlx.cache.kv_cache import ArraysCache
        from gmlx.cache.page_pool import KVarNPageSpan
        from gmlx.cache.snapshot import (
            _ckpt_records,
            _ckpt_retirement,
            _snap_assemble,
            decode_ckpt_tick,
            evict_snapshot_rings,
        )
        from gmlx.eval_guard import guard

        monkeypatch.setenv("GMLX_APC_DECODE_CKPT", "1")
        monkeypatch.setattr(_rk, "next_turn_lcp", lambda *a, **kw: 512)

        kp = _make_kvarn_pool(
            num_layers=1, page_size=512, k_bits=6, v_bits=6, tail_tokens=128
        )
        mgr = GmlxAPCManager(num_blocks=64, block_size=16)
        mgr.kv_pool = kp
        try:
            k416, v416 = _rand_kv(1, 2, 416, 128, seed=1570)
            seq_full = [((i * 5 + 3) % 97) + 1 for i in range(416)]
            ls = kp.create_lease()
            kc = PagedKVarNKVCache.create(kp, ls, 0, k_bits=6, v_bits=6, tail_tokens=128)
            kc.update_and_fetch(k416[:, :, :400, :], v416[:, :, :400, :])
            arr_c = ArraysCache(1)
            arr_c[0] = mx.ones((1, 4), dtype=mx.float16)
            mx.eval(*kc.pool_eval_arrays(), arr_c[0])
            ref_k, ref_v = kc.materialize()
            mx.eval(ref_k, ref_v)

            stash: dict = {
                "snap_next": 128,
                "snap_ok": True,
                "snap_grid": 16,
                "render_ctx": object(),
                "full_ids": seq_full[:300],
            }
            decode_ckpt_tick(stash, [kc, arr_c], seq_full[300:400], row=None)
            assert stash["snap_ok"] is True
            assert len(stash.get("snaps", [])) == 1
            snap0 = stash["snaps"][0]
            assert isinstance(snap0[1][0], KVarNPageSpan)
            assert snap0[1][0].span is not None

            # Assemble after advancing live cache: restored KVarN matches 400-token snapshot.
            kc.update_and_fetch(k416[:, :, 400:, :], v416[:, :, 400:, :])
            mx.eval(*kc.pool_eval_arrays())
            assembled = _snap_assemble([kc, arr_c], snap0[1], snap0[0])
            assert assembled is not None
            assert isinstance(assembled[0], PagedKVarNKVCache)
            assert assembled[0].offset == 400
            ak, av = assembled[0].materialize()
            mx.eval(ak, av)
            assert _max_abs_diff(ak, ref_k) == 0.0
            assert _max_abs_diff(av, ref_v) == 0.0
            release_prompt_cache(assembled)

            stored = _ckpt_retirement(
                mgr,
                seq_full,
                [kc, arr_c],
                extra_hash=0,
                max_len=405,
                decode_snaps=stash["snaps"],
                layout=("kvarn:6:6:128", "arr"),
            )
            assert stored == 400
            recs = list(_ckpt_records(mgr).values())
            assert len(recs) == 1 and recs[0].kvarn_span is not None
            for s in list(stash["snaps"]):
                s.release()
            stash["snaps"].clear()
            release_prompt_cache([kc])
            mgr.clear()

            # 1-row PagedBatchKVarNKVCache with row=None captures KVarNPageSpan and evicts cleanly.
            lsb = kp.create_lease()
            pbk = PagedBatchKVarNKVCache(
                kp, 0, [lsb], [0], k_bits=6, v_bits=6, tail_tokens=128
            )
            pbk.update_and_fetch(k416[:, :, :400, :], v416[:, :, :400, :])
            mx.eval(*pbk.pool_eval_arrays())
            stash_b: dict = {
                "snap_next": 128,
                "snap_ok": True,
                "snap_grid": 16,
                "render_ctx": object(),
                "full_ids": seq_full[:300],
            }
            decode_ckpt_tick(stash_b, [pbk, arr_c], seq_full[300:400], row=None)
            assert stash_b["snap_ok"] is True
            assert len(stash_b.get("snaps", [])) == 1
            assert isinstance(stash_b["snaps"][0][1][0], KVarNPageSpan)
            evict_snapshot_rings(0.5)
            assert len(stash_b.get("snaps", [])) == 0

            # Failure during guard.eval releases captured KVarNPageSpan cleanly.
            def _boom(*a, **kw):
                raise RuntimeError("injected eval failure")

            monkeypatch.setattr(guard, "eval", _boom)
            stash_e: dict = {
                "snap_next": 128,
                "snap_ok": True,
                "snap_grid": 16,
                "render_ctx": object(),
                "full_ids": seq_full[:300],
            }
            decode_ckpt_tick(stash_e, [pbk, arr_c], seq_full[300:400], row=None)
            assert stash_e["snap_ok"] is False
            release_prompt_cache([pbk])
            kp.drain()
            assert kp.live_page_count() == 0
            assert kp.pool_unclosed_leases == 0
        finally:
            mgr.clear()
            kp.close()
