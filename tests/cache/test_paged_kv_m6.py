"""Tests for Milestone 6 of the paged KV cache plan: MLA latent, indexer,
and QSA 5-stream paged caches (`GMLX_KV_PAGED=latent`, `qsa`, `all`)."""

from __future__ import annotations

import types

import mlx.core as mx
import mlx_kquant as kq
import pytest

from gmlx._vendor.mlx_vlm import apc as _apc
from gmlx._vendor.mlx_vlm import apc_adapters as _adapters
from gmlx._vendor.mlx_vlm.generate import ar as _ar
from gmlx.cache.apc_manager import GmlxAPCManager
from gmlx.cache.kv_cache import (
    ArraysCache,
    BatchKVCache,
    BatchRotatingKVCache,
    CacheList,
    KVCache,
    RotatingKVCache,
    make_prompt_cache,
    release_prompt_cache,
)
from gmlx.cache.page_pool import (
    LayerPageSpan,
    PagePool,
    PagePoolOutOfMemoryError,
    iter_pools,
    paged_any_enabled,
    paged_dense_enabled,
    paged_kv_modes,
    paged_latent_enabled,
    paged_qsa_enabled,
    paged_window_enabled,
    pool_for_kind,
)
from gmlx.cache.paged_kv import (
    PagedKVCache,
    PagedWindowKVCache,
    _is_mla_refusal,
    build_page_pool_for_model,
    model_is_mla,
    model_is_qsa,
    model_supports_paged_view,
)
from gmlx.cache.paged_latent import (
    PagedBatchNemochonkAttnCache,
    PagedMSAKVCache,
    PagedNemochonkAttnCache,
)
from gmlx.cache.paged_qsa import PagedBatchQSAKVCache, PagedQSAKVCache
from gmlx.cache.prefix_cache import SpecPrefixCache
from gmlx.cache.snapshot import (
    _snap_assemble,
    ckpt_layout,
    ckpt_lookup,
    ckpt_store,
)
from gmlx.models.hy_v4.model import BatchHyV4KVCache, HyV4KVCache
from gmlx.models.hy_v4_flash.model import HyV4FlashKVCache
from gmlx.models.minimax_m3 import BatchMSAKVCache, MSAKVCache
from gmlx.models.nemochonk.cache import BatchNemochonkAttnCache, NemochonkAttnCache
from gmlx.models.qwen4_exp import model as q4
from gmlx.models.qwen4_exp.model import BatchQSAKVCache, QSAKVCache
from f32_exact import f32_exact
from helpers import _real_apple_gpu, pin_apc_arms


def _max_abs_diff(a: mx.array, b: mx.array) -> float:
    mx.eval(a, b)
    return float(mx.max(mx.abs(a.astype(mx.float32) - b.astype(mx.float32))).item())


def _tiny_qwen4_args(
    *,
    num_layers: int = 4,
    head_dim: int = 32,
    n_heads: int = 4,
    n_kv_heads: int = 2,
    indexer_head_dim: int = 128,
    indexer_n_heads: int = 4,
    indexer_budget: int = 32,
    ratio: int = 4,
):
    return q4.ModelArgs(
        hidden_size=64,
        num_hidden_layers=num_layers,
        num_attention_heads=n_heads,
        num_key_value_heads=n_kv_heads,
        head_dim=head_dim,
        vocab_size=64,
        rms_norm_eps=1e-5,
        rope_theta=10000.0,
        partial_rotary_factor=0.5,
        hc_count=2,
        hc_lowrank=16,
        linear_num_key_heads=2,
        linear_num_value_heads=4,
        linear_key_head_dim=16,
        linear_value_head_dim=16,
        linear_conv_kernel_dim=4,
        num_experts=4,
        num_experts_per_tok=2,
        moe_intermediate_size=32,
        shared_expert_intermediate_size=32,
        layer_types=[
            "linear_attention" if i % 2 == 0 else "full_attention"
            for i in range(num_layers)
        ],
        compress_ratios=[0 if i % 2 == 0 else ratio for i in range(num_layers)],
        indexer_n_heads=indexer_n_heads,
        indexer_head_dim=indexer_head_dim,
        indexer_budget=indexer_budget,
        mrope_section=[3, 3, 2] if head_dim == 32 else [22, 22, 22],
    )


def _configure_pool_geometry(pool: PagePool, extent_pages: int) -> None:
    """Configure small extent size on every peer pool for deterministic
    single-run vs multi-extent split-row testing without mutating page_size
    or max_pages_per_row after PagePool initialization."""
    ep = int(extent_pages)
    for pp in iter_pools(pool):
        pp.extent_schedule = lambda _ep=ep: [_ep] * 16  # type: ignore[method-assign]
        if ep == 1:
            pp._headroom_fn = lambda _p=pp: max(1, int(_p.bytes_per_page))


def _build_tiny_qwen4(dtype=None, **kw):
    mx.random.seed(11)
    if dtype is None:
        dtype = mx.float16 if mx.default_device() == mx.gpu else mx.float32
    args = _tiny_qwen4_args(**kw)
    lm = q4.Model(args)
    lm.set_dtype(dtype)
    mx.eval(lm.parameters())
    lm.eval()
    return lm, args


def _run_greedy_b1(model, prompt_ids: list[int], n_decode: int, cache):
    x = mx.array([prompt_ids], dtype=mx.int32)
    logits = model(x, cache=cache)
    last = logits[:, -1, :]
    mx.eval(last)
    toks = [int(mx.argmax(last[0].astype(mx.float32)).item())]
    outs = [last]
    for _ in range(n_decode):
        step = mx.array([[toks[-1]]], dtype=mx.int32)
        logits = model(step, cache=cache)
        last = logits[:, -1, :]
        mx.eval(last)
        toks.append(int(mx.argmax(last[0].astype(mx.float32)).item()))
        outs.append(last)
    return toks, outs


def _make_batch_cache_for_model(model, left_padding, kv_pool=None):
    base = make_prompt_cache(model)
    batched = []
    for c in base:
        if isinstance(c, CacheList):
            batched.append(
                CacheList(
                    *[
                        _make_batch_leaf(sub, left_padding)
                        for sub in c.caches
                    ]
                )
            )
        else:
            batched.append(_make_batch_leaf(c, left_padding))
    if kv_pool is not None:
        batched = kv_pool.wrap_batch_prompt_cache(
            batched, left_padding, model=model
        )
    return batched


def _make_batch_leaf(c, left_padding):
    n = len(left_padding)
    if type(c) is KVCache:
        return BatchKVCache(left_padding)
    if type(c) is RotatingKVCache:
        return BatchRotatingKVCache(
            int(c.max_size), left_padding, keep=int(getattr(c, "keep", 0) or 0)
        )
    if isinstance(c, QSAKVCache):
        return BatchQSAKVCache(
            [QSAKVCache(int(c.ratio)) for _ in range(n)],
            prefill_left_pad=list(left_padding),
        )
    if isinstance(c, MSAKVCache):
        return BatchMSAKVCache([MSAKVCache() for _ in range(n)])
    if isinstance(c, NemochonkAttnCache):
        return BatchNemochonkAttnCache([NemochonkAttnCache() for _ in range(n)])
    if isinstance(c, HyV4KVCache):
        return BatchHyV4KVCache([HyV4KVCache() for _ in range(n)])
    if isinstance(c, HyV4FlashKVCache):
        return BatchKVCache(left_padding)
    if isinstance(c, ArraysCache):
        return ArraysCache(size=len(c.cache), left_padding=list(left_padding))
    from gmlx.models.deepseek_v4.cache import DS4BatchPoolingCache, DS4PoolingCache

    if isinstance(c, DS4PoolingCache):
        return DS4BatchPoolingCache(
            c.ratio, lookback=c.lookback, left_padding=list(left_padding)
        )
    if hasattr(type(c), "merge"):
        return type(c).merge([c for _ in range(n)])
    return c


class TestPagedLatentAndQsaModesAndBuilder:
    def test_mode_parsing_latent_qsa_and_all(self):
        assert paged_kv_modes({"GMLX_KV_PAGED": ""}) == frozenset()
        assert paged_kv_modes({"GMLX_KV_PAGED": "off"}) == frozenset()
        assert paged_kv_modes({"GMLX_KV_PAGED": "latent"}) == frozenset(("latent",))
        assert paged_kv_modes({"GMLX_KV_PAGED": "qsa"}) == frozenset(("qsa",))
        assert paged_kv_modes({"GMLX_KV_PAGED": "latent,qsa"}) == frozenset(
            ("latent", "qsa")
        )
        assert paged_kv_modes({"GMLX_KV_PAGED": "all"}) == frozenset(
            ("dense", "window", "kv8", "kvarn", "latent", "qsa")
        )
        assert paged_latent_enabled({"GMLX_KV_PAGED": "latent"}) is True
        assert paged_latent_enabled({"GMLX_KV_PAGED": "dense"}) is False
        assert paged_latent_enabled({"GMLX_KV_PAGED": "all"}) is True
        assert paged_qsa_enabled({"GMLX_KV_PAGED": "qsa"}) is True
        assert paged_qsa_enabled({"GMLX_KV_PAGED": "dense"}) is False
        assert paged_qsa_enabled({"GMLX_KV_PAGED": "all"}) is True
        assert paged_any_enabled({"GMLX_KV_PAGED": "latent"}) is True
        assert paged_any_enabled({"GMLX_KV_PAGED": "qsa"}) is True
        assert paged_dense_enabled({"GMLX_KV_PAGED": "latent"}) is False
        assert paged_window_enabled({"GMLX_KV_PAGED": "qsa"}) is False

    def test_model_classification_and_builder_across_m6_families(self):
        from tests.cluster import tiny_families as tf

        # QSA model is classified as QSA (not MLA) and builds qsa_pool only
        # when qsa or all is enabled.
        q4_m, _ = _build_tiny_qwen4()
        assert model_is_qsa(q4_m) is True
        assert model_is_mla(q4_m) is False
        assert model_supports_paged_view(q4_m, allow_latent=True) is True
        assert (
            build_page_pool_for_model(
                q4_m, env={"GMLX_KV_PAGED": "dense"}, context_length=512
            )
            is None
        )
        qp = build_page_pool_for_model(
            q4_m, env={"GMLX_KV_PAGED": "qsa"}, context_length=512
        )
        assert qp is not None
        try:
            assert qp.pool_kind == "qsa"
            assert pool_for_kind(qp, "qsa") is qp
            assert iter_pools(qp) == (qp,)
            c_q = make_prompt_cache(q4_m, kv_pool=qp)
            assert any(isinstance(c, PagedQSAKVCache) for c in c_q)
            assert any(type(c) is ArraysCache for c in c_q)
            release_prompt_cache(c_q)
            assert qp.pool_unclosed_leases == 0
        finally:
            qp.close()

        # MLA and indexer families: dense-only skips MLA, latent enables it.
        mla_no_batch_view = ("deepseek_v3", "kimi_k3")
        mla_batch_view = (
            "hy_v4",
            "hy_v4_flash",
            "glm5_next",
            "deepseek_v4",
            "deepseek_v41",
        )
        indexer_families = ("minimax_m3", "nemochonk")

        for fam in mla_no_batch_view:
            m = tf.build(fam)
            assert model_is_mla(m) is True
            assert model_supports_paged_view(m, allow_latent=True) is False
            assert (
                build_page_pool_for_model(
                    m, env={"GMLX_KV_PAGED": "dense"}, context_length=512
                )
                is None
            )
            p = build_page_pool_for_model(
                m, env={"GMLX_KV_PAGED": "latent"}, context_length=512
            )
            assert p is not None, fam
            try:
                assert p.allow_latent is True
                assert p.supports_paged_view is False
                cs = make_prompt_cache(m, kv_pool=p)
                assert any(isinstance(c, PagedKVCache) for c in cs)
                release_prompt_cache(cs)
                assert p.pool_unclosed_leases == 0
            finally:
                p.close()

        for fam in mla_batch_view:
            m = tf.build(fam)
            assert model_supports_paged_view(m, allow_latent=True) is True
            p = build_page_pool_for_model(
                m, env={"GMLX_KV_PAGED": "latent"}, context_length=512
            )
            assert p is not None, fam
            try:
                assert p.allow_latent is True
                assert p.supports_paged_view is True
                cs = make_prompt_cache(m, kv_pool=p)
                flat = [
                    sub
                    for item in cs
                    for sub in (item.caches if isinstance(item, CacheList) else (item,))
                ]
                assert any(getattr(x, "is_paged", False) for x in flat), fam
                release_prompt_cache(cs)
                for pp in iter_pools(p):
                    assert pp.pool_unclosed_leases == 0
            finally:
                p.close()

        for fam in indexer_families:
            m = tf.build(fam)
            assert model_supports_paged_view(m, allow_latent=True) is True
            p = build_page_pool_for_model(
                m, env={"GMLX_KV_PAGED": "latent"}, context_length=512
            )
            assert p is not None, fam
            try:
                assert p.allow_latent is True
                cs = make_prompt_cache(m, kv_pool=p)
                assert any(getattr(x, "is_paged", False) for x in cs), fam
                release_prompt_cache(cs)
                assert p.pool_unclosed_leases == 0
            finally:
                p.close()

        # deepseek_v32 / kimi_linear config stubs.
        class _KimiLinearStub:
            args = types.SimpleNamespace(
                model_type="kimi_linear",
                kv_lora_rank=512,
                qk_rope_head_dim=0,
            )

            def make_cache(self):
                return [ArraysCache(size=2), KVCache()]

        p_kl = build_page_pool_for_model(
            _KimiLinearStub(), env={"GMLX_KV_PAGED": "latent"}, context_length=512
        )
        assert p_kl is not None
        try:
            assert p_kl.allow_latent is True
        finally:
            p_kl.close()

        class _Dsv32Stub:
            args = types.SimpleNamespace(
                model_type="deepseek_v32",
                kv_lora_rank=512,
                qk_rope_head_dim=64,
                index_head_dim=128,
            )

            def make_cache(self):
                return [CacheList(KVCache(), KVCache())]

        p_d32 = build_page_pool_for_model(
            _Dsv32Stub(), env={"GMLX_KV_PAGED": "latent"}, context_length=512
        )
        assert p_d32 is not None
        try:
            cs32 = make_prompt_cache(_Dsv32Stub(), kv_pool=p_d32)
            assert isinstance(cs32[0], CacheList)
            assert isinstance(cs32[0].caches[0], PagedKVCache)
            assert isinstance(cs32[0].caches[1], PagedKVCache)
            assert cs32[0].caches[0].lease is cs32[0].caches[1].lease
            release_prompt_cache(cs32)
            assert p_d32.pool_unclosed_leases == 0
        finally:
            p_d32.close()


class TestPagedLatentCoreAndGuards:
    def test_mla_refusal_guard_vs_allow_latent(self):
        k_lat = mx.zeros((1, 1, 4, 32), dtype=mx.float16)
        v_empty = mx.zeros((1, 0, 4, 0), dtype=mx.float16)
        k_pe = mx.zeros((1, 1, 4, 8), dtype=mx.float16)
        assert _is_mla_refusal(k_lat, v_empty, allow_latent=False) is True
        assert _is_mla_refusal(k_lat, v_empty, allow_latent=True) is False
        assert _is_mla_refusal(k_lat, k_pe, allow_latent=False) is True
        assert _is_mla_refusal(k_lat, k_pe, allow_latent=True) is False
        # Multi-head mismatched width is still refused even with allow_latent.
        k_mh = mx.zeros((1, 2, 4, 32), dtype=mx.float16)
        v_mh = mx.zeros((1, 2, 4, 8), dtype=mx.float16)
        assert _is_mla_refusal(k_mh, v_mh, allow_latent=True) is True

    def test_one_stream_width0_kv_and_window_lifecycle(self, monkeypatch):
        monkeypatch.setenv("GMLX_KV_PAGED_AUDIT", "1")
        # Dense 1-stream width-0 V: single-run, forced split-row, rollback, OOM fallback.
        pool = PagePool(
            num_layers=1,
            page_size=128,
            context_length=512,
            budget_bytes=64 << 20,
            allow_latent=True,
        )
        _configure_pool_geometry(pool, 1)
        try:
            lease = pool.create_lease()
            c = PagedKVCache.create(pool, lease, 0)
            k1 = mx.random.normal((1, 1, 96, 32)).astype(mx.float16)
            v1 = mx.zeros((1, 0, 96, 0), dtype=mx.float16)
            k2 = mx.random.normal((1, 1, 64, 32)).astype(mx.float16)
            v2 = mx.zeros((1, 0, 64, 0), dtype=mx.float16)
            mx.eval(k1, v1, k2, v2)
            ko1, vo1 = c.update_and_fetch(k1, v1)
            assert ko1.shape == (1, 1, 96, 32)
            assert vo1.shape == (1, 0, 96, 0)
            assert vo1.dtype == mx.float16
            assert _max_abs_diff(ko1, k1) == 0.0
            assert len(pool.layer_streams(0) or ()) == 1
            # Grow past single 1-page extent (128 rows) -> split across extents.
            ko2, vo2 = c.update_and_fetch(k2, v2)
            assert ko2.shape == (1, 1, 160, 32)
            assert vo2.shape == (1, 0, 160, 0)
            assert not lease.single_run
            assert _max_abs_diff(ko2, mx.concatenate([k1, k2], axis=2)) == 0.0
            # Snapshot/restore cursor and trim/commit rollback.
            snap = c.snapshot_cursor()
            c.trim(12)
            assert c.offset == 148
            c.restore_cursor(snap)
            assert c.offset == 160
            c.trim(8)
            c.commit()
            assert c.offset == 152
            # Capture span and restore preserving 1-stream v_dtype.
            sp = c.capture_l0_span()
            assert isinstance(sp, LayerPageSpan)
            assert sp.v_dtype == mx.float16
            l2 = pool.create_lease()
            c2 = PagedKVCache.create(pool, l2, 0)
            c2.restore_l0_span(sp)
            k3 = mx.random.normal((1, 1, 4, 32)).astype(mx.float16)
            v3 = mx.zeros((1, 0, 4, 0), dtype=mx.float16)
            mx.eval(k3, v3)
            ko3, vo3 = c2.update_and_fetch(k3, v3)
            assert ko3.shape == (1, 1, 156, 32)
            assert vo3.shape == (1, 0, 156, 0)
            assert _max_abs_diff(
                ko3,
                mx.concatenate(
                    [mx.concatenate([k1, k2], axis=2)[..., :152, :], k3], axis=2
                ),
            ) == 0.0
            sp.release()
            release_prompt_cache([c, c2])
            assert pool.pool_unclosed_leases == 0
        finally:
            pool.close()

        # Window 1-stream width-0 V.
        wpool = PagePool(
            num_layers=1,
            page_size=128,
            context_length=512,
            budget_bytes=64 << 20,
            pool_kind="window",
            allow_latent=True,
        )
        _configure_pool_geometry(wpool, 2)
        try:
            wl = wpool.create_lease(window_size=16)
            wc = PagedWindowKVCache.create(wpool, wl, 0, max_size=16)
            kw = mx.random.normal((1, 1, 24, 32)).astype(mx.float16)
            vw = mx.zeros((1, 0, 24, 0), dtype=mx.float16)
            mx.eval(kw, vw)
            kwo, vwo = wc.update_and_fetch(kw, vw)
            assert kwo.shape == (1, 1, 24, 32)
            assert vwo.shape == (1, 0, 24, 0)
            k_step = mx.random.normal((1, 1, 1, 32)).astype(mx.float16)
            v_step = mx.zeros((1, 0, 1, 0), dtype=mx.float16)
            mx.eval(k_step, v_step)
            kwo2, vwo2 = wc.update_and_fetch(k_step, v_step)
            assert kwo2.shape[2] == 16
            assert vwo2.shape == (1, 0, 16, 0)
            expected = mx.concatenate([kw[..., -15:, :], k_step], axis=2)
            assert _max_abs_diff(kwo2, expected) == 0.0
            release_prompt_cache([wc])
            assert wpool.pool_unclosed_leases == 0
        finally:
            wpool.close()

    def test_custom_latent_caches_single_split_rollback_oom_and_capabilities(
        self, monkeypatch
    ):
        monkeypatch.setenv("GMLX_KV_PAGED_AUDIT", "1")
        # 3-stream MSA & Nemochonk single-run, split-row, rollback, OOM fallback.
        for cls, batch_cls in (
            (PagedMSAKVCache, BatchMSAKVCache),
            (PagedNemochonkAttnCache, PagedBatchNemochonkAttnCache),
        ):
            pool = PagePool(
                num_layers=1,
                page_size=128,
                context_length=512,
                budget_bytes=64 << 20,
                allow_latent=True,
            )
            _configure_pool_geometry(pool, 1)
            try:
                l0 = pool.create_lease()
                c0 = cls.create(pool, l0, 0)
                assert _adapters.resolve_capability(c0) == _adapters.Capability.CHECKPOINT
                assert _adapters.apc_block_eligible(c0) is False

                k1 = mx.random.normal((1, 2, 96, 16)).astype(mx.float16)
                v1 = mx.random.normal((1, 2, 96, 16)).astype(mx.float16)
                ik1_shape = (1, 1, 96, 16) if cls is PagedMSAKVCache else (1, 96, 16)
                ik2_shape = (1, 1, 64, 16) if cls is PagedMSAKVCache else (1, 64, 16)
                ik3_shape = (1, 1, 4, 16) if cls is PagedMSAKVCache else (1, 4, 16)
                ik_cat_axis = 2 if cls is PagedMSAKVCache else 1
                ik1 = mx.random.normal(ik1_shape).astype(mx.float16)
                k2 = mx.random.normal((1, 2, 64, 16)).astype(mx.float16)
                v2 = mx.random.normal((1, 2, 64, 16)).astype(mx.float16)
                ik2 = mx.random.normal(ik2_shape).astype(mx.float16)
                mx.eval(k1, v1, ik1, k2, v2, ik2)

                if cls is PagedMSAKVCache:
                    ok1, ov1, oi1 = c0.update_and_fetch_msa(k1, v1, ik1)
                    assert _max_abs_diff(ok1, k1) == 0.0
                    assert _max_abs_diff(ov1, v1) == 0.0
                    assert _max_abs_diff(oi1, ik1) == 0.0
                    ok2, ov2, oi2 = c0.update_and_fetch_msa(k2, v2, ik2)
                else:
                    c0.append(k1, v1, ik1)
                    ok1, ov1 = c0.kv_full()
                    oi1 = c0.ik_full()
                    assert _max_abs_diff(ok1, k1) == 0.0
                    assert _max_abs_diff(ov1, v1) == 0.0
                    assert _max_abs_diff(oi1, ik1) == 0.0
                    c0.append(k2, v2, ik2)
                    ok2, ov2 = c0.kv_full()
                    oi2 = c0.ik_full()
                assert not l0.single_run
                assert _max_abs_diff(ok2, mx.concatenate([k1, k2], axis=2)) == 0.0
                assert _max_abs_diff(ov2, mx.concatenate([v1, v2], axis=2)) == 0.0
                assert _max_abs_diff(oi2, mx.concatenate([ik1, ik2], axis=ik_cat_axis)) == 0.0

                # Trim + commit + append rollback CoW.
                c0.trim(12)
                c0.commit()
                assert c0.offset == 148
                k3 = mx.random.normal((1, 2, 4, 16)).astype(mx.float16)
                v3 = mx.random.normal((1, 2, 4, 16)).astype(mx.float16)
                ik3 = mx.random.normal(ik3_shape).astype(mx.float16)
                mx.eval(k3, v3, ik3)
                if cls is PagedMSAKVCache:
                    ok3, ov3, oi3 = c0.update_and_fetch_msa(k3, v3, ik3)
                else:
                    c0.append(k3, v3, ik3)
                    ok3, ov3 = c0.kv_full()
                    oi3 = c0.ik_full()
                assert ok3.shape == (1, 2, 152, 16)
                assert _max_abs_diff(ok3[..., -4:, :], k3) == 0.0
                assert _max_abs_diff(ov3[..., -4:, :], v3) == 0.0
                assert _max_abs_diff(
                    oi3[:, :, -4:, :] if cls is PagedMSAKVCache else oi3[:, -4:, :],
                    ik3,
                ) == 0.0

                # Batch filter releases dropped row lease cleanly.
                l1 = pool.create_lease()
                c1 = cls.create(pool, l1, 0)
                if cls is PagedMSAKVCache:
                    c1.update_and_fetch_msa(k1, v1, ik1)
                    b = batch_cls([c0, c1])
                else:
                    c1.append(k1, v1, ik1)
                    b = batch_cls(pool, 0, [c0, c1])
                b.filter([-2])  # negative index -> keep row 0, drop row 1
                assert len(b.rows) == 1
                assert l1.released is True
                release_prompt_cache([b])
                assert pool.pool_unclosed_leases == 0
            finally:
                pool.close()

        # Forced OOM dense fallback on PagedMSAKVCache.
        pool_oom = PagePool(
            num_layers=1,
            page_size=128,
            context_length=1024,
            budget_bytes=16 << 20,
            allow_latent=True,
        )
        _configure_pool_geometry(pool_oom, 1)
        try:
            l_oom = pool_oom.create_lease()
            c_oom = PagedMSAKVCache.create(pool_oom, l_oom, 0)
            k1 = mx.random.normal((1, 2, 64, 16)).astype(mx.float16)
            v1 = mx.random.normal((1, 2, 64, 16)).astype(mx.float16)
            ik1 = mx.random.normal((1, 1, 64, 16)).astype(mx.float16)
            mx.eval(k1, v1, ik1)
            c_oom.update_and_fetch_msa(k1, v1, ik1)
            grow_n = max(96, int(l_oom.capacity_rows) - 64 + 16)
            monkeypatch.setattr(
                pool_oom,
                "ensure_capacity",
                lambda *a, **kw: (_ for _ in ()).throw(
                    PagePoolOutOfMemoryError("forced OOM")
                ),
            )
            k2 = mx.random.normal((1, 2, grow_n, 16)).astype(mx.float16)
            v2 = mx.random.normal((1, 2, grow_n, 16)).astype(mx.float16)
            ik2 = mx.random.normal((1, 1, grow_n, 16)).astype(mx.float16)
            mx.eval(k2, v2, ik2)
            ok, ov, oi = c_oom.update_and_fetch_msa(k2, v2, ik2)
            assert c_oom._dense_fallback is True
            assert c_oom.is_paged is True  # class-level identity never mutates
            assert c_oom.is_active_paged is False
            assert _max_abs_diff(ok, mx.concatenate([k1, k2], axis=2)) == 0.0
            assert _max_abs_diff(oi, mx.concatenate([ik1, ik2], axis=2)) == 0.0
            assert pool_oom.pool_unclosed_leases == 0
        finally:
            pool_oom.close()


class TestPagedQsaCoreAndGuards:
    def test_qsa_five_stream_vlm_pos_backfill_blocks_rollback_and_guards(
        self, monkeypatch
    ):
        monkeypatch.setenv("GMLX_KV_PAGED_AUDIT", "1")
        pool = PagePool(
            num_layers=1,
            page_size=128,
            context_length=512,
            budget_bytes=64 << 20,
            pool_kind="qsa",
        )
        _configure_pool_geometry(pool, 1)
        try:
            # Guard: ratio not dividing page_size raises ValueError.
            l_bad = pool.create_lease()
            with pytest.raises(ValueError, match="must divide page_size"):
                PagedQSAKVCache.create(pool, l_bad, 0, ratio=3)
            l_bad.release()

            lease = pool.create_lease()
            pq = PagedQSAKVCache.create(pool, lease, 0, ratio=4)
            dq = QSAKVCache(ratio=4)
            assert _adapters.resolve_capability(pq) == _adapters.Capability.CHECKPOINT
            assert _adapters.apc_block_eligible(pq) is False

            # Turn 1: text-only (pos=None) -> stream 4 stays inactive.
            k1 = mx.random.normal((1, 2, 96, 32)).astype(mx.float16)
            v1 = mx.random.normal((1, 2, 96, 32)).astype(mx.float16)
            ik1 = mx.random.normal((1, 96, 128)).astype(mx.float16)
            mx.eval(k1, v1, ik1)
            pq.append_qsa(k1, v1, ik1, pos=None)
            dq.append_qsa(k1, v1, ik1, pos=None)
            assert pq._has_pos is False
            assert pq.pos is None

            # Turn 2: VLM chunk with explicit mrope positions -> lazy backfill
            # of [0..96) + append of pos2. Also grow past 128 rows -> split-row.
            k2 = mx.random.normal((1, 2, 64, 32)).astype(mx.float16)
            v2 = mx.random.normal((1, 2, 64, 32)).astype(mx.float16)
            ik2 = mx.random.normal((1, 64, 128)).astype(mx.float16)
            pos2 = mx.stack(
                [
                    mx.arange(96, 160, dtype=mx.int32),
                    mx.arange(200, 264, dtype=mx.int32),
                    mx.arange(300, 364, dtype=mx.int32),
                ],
                axis=0,
            )[:, None, :]
            mx.eval(k2, v2, ik2, pos2)
            pq.append_qsa(k2, v2, ik2, pos=pos2)
            dq.append_qsa(k2, v2, ik2, pos=pos2)
            assert pq._has_pos is True
            assert not lease.single_run
            assert _max_abs_diff(pq.pos, dq.pos[:, :, : dq.offset]) == 0.0

            # Turn 3: text-only decode step after VLM -> advances pos from max+1.
            k3 = mx.random.normal((1, 2, 4, 32)).astype(mx.float16)
            v3 = mx.random.normal((1, 2, 4, 32)).astype(mx.float16)
            ik3 = mx.random.normal((1, 4, 128)).astype(mx.float16)
            mx.eval(k3, v3, ik3)
            pq.append_qsa(k3, v3, ik3, pos=None)
            dq.append_qsa(k3, v3, ik3, pos=None)
            assert _max_abs_diff(pq.pos, dq.pos[:, :, : dq.offset]) == 0.0
            pk_f, pv_f = pq.kv_full()
            dk_f, dv_f = dq.kv_full()
            assert _max_abs_diff(pk_f, dk_f) == 0.0
            assert _max_abs_diff(pv_f, dv_f) == 0.0
            assert _max_abs_diff(pq.ik_full(), dq.ik[:, : dq.offset, :]) == 0.0

            # Block finishing into stream 3 (tpr=4) matches dense block_segments.
            def _finish(raw, start_block):
                m = raw.shape[1] // 4
                return raw[:, : m * 4].reshape(1, m, 4, -1).mean(axis=2)

            p_blk, p_bt = pq.block_segments(pq.offset // 4, _finish)
            d_blk, d_bt = dq.block_segments(dq.offset // 4, _finish)
            d_all = d_blk if d_bt is None else mx.concatenate([d_blk, d_bt], axis=1)
            assert p_bt is None
            assert _max_abs_diff(p_blk, d_all) < 1e-3

            # Snapshot/restore cursor + trim/commit + span restore with stale n_blocks=0.
            cur = pq.snapshot_cursor()
            pq.trim(8)
            assert pq.offset == 156
            pq.restore_cursor(cur)
            assert pq.offset == 164
            pq.trim(4)
            pq.commit()
            assert pq.offset == 160
            sp = pool.capture_span(lease, 160, retire=False, holder_refs=1)
            assert sp is not None
            l_res = pool.create_lease()
            pq_res = PagedQSAKVCache.create(pool, l_res, 0, ratio=4)
            # Simulate dense-depth span (n_blocks=0) transitioning to sparse.
            pq_res.set_pending_span(sp, 160, has_pos=True, n_blocks=0)
            r_blk, _ = pq_res.block_segments(40, _finish)
            assert r_blk.shape == (1, 40, 128)
            assert _max_abs_diff(r_blk, p_blk[:, :40, :]) < 1e-3
            sp.release()

            # Snapshot/restore contract round-trip.
            snap_dict = pq.prefix_cache_snapshot()
            l_sr = pool.create_lease()
            pq_sr = PagedQSAKVCache.create(pool, l_sr, 0, ratio=4)
            pq_sr.prefix_cache_restore(snap_dict)
            assert pq_sr.offset == 160
            assert _max_abs_diff(pq_sr.pos, pq.pos) == 0.0

            release_prompt_cache([pq, pq_res, pq_sr])
            assert pool.pool_unclosed_leases == 0
        finally:
            pool.close()


class TestPagedLatentModelParity:
    @f32_exact
    @pytest.mark.parametrize(
        "family",
        [
            "deepseek_v3",
            "kimi_k3",
            "hy_v4",
            "hy_v4_flash",
            "glm5_next",
            "deepseek_v4",
            "deepseek_v41",
            "minimax_m3",
            "nemochonk",
        ],
    )
    def test_b1_single_and_split_row_parity(self, family, monkeypatch):
        from tests.cluster import tiny_families as tf

        monkeypatch.setenv("GMLX_KV_PAGED_AUDIT", "1")
        model = tf.build(family)
        # 132 tokens crosses page_size=128 into a 2nd extent when extent_pages=1,
        # exercising both single-run and true split-row execution.
        prompt = [(i * 7 + 1) % 31 + 1 for i in range(132)]
        dense_cache = make_prompt_cache(model)
        ref_toks, ref_outs = _run_greedy_b1(model, prompt, 4, dense_cache)

        for extent_pages in (8, 1):
            pool = build_page_pool_for_model(
                model,
                env={"GMLX_KV_PAGED": "latent"},
                context_length=512,
            )
            assert pool is not None
            _configure_pool_geometry(pool, extent_pages)
            try:
                pcache = make_prompt_cache(model, kv_pool=pool)
                got_toks, got_outs = _run_greedy_b1(model, prompt, 4, pcache)
                assert got_toks == ref_toks, f"{family} extent={extent_pages}"
                for r_o, g_o in zip(ref_outs, got_outs):
                    assert _max_abs_diff(r_o, g_o) < 2e-2, family
                if extent_pages == 1:
                    flat = [
                        sub
                        for item in pcache
                        for sub in (
                            item.caches if isinstance(item, CacheList) else (item,)
                        )
                    ]
                    dense_paged = [
                        x
                        for x in flat
                        if getattr(x, "is_active_paged", False)
                        and not getattr(x, "is_paged_window", False)
                    ]
                    if dense_paged:
                        assert any(
                            not x.lease.single_run for x in dense_paged
                        ), f"{family} expected split-row lease"
                release_prompt_cache(pcache)
                for pp in iter_pools(pool):
                    assert pp.pool_unclosed_leases == 0
            finally:
                pool.close()

    @f32_exact
    @pytest.mark.parametrize(
        "family",
        [
            "deepseek_v3",
            "kimi_k3",
            "hy_v4",
            "hy_v4_flash",
            "glm5_next",
            "deepseek_v4",
            "deepseek_v41",
            "minimax_m3",
            "nemochonk",
        ],
    )
    def test_b2_join_extend_filter_parity(self, family, monkeypatch):
        from tests.cluster import tiny_families as tf

        monkeypatch.setenv("GMLX_KV_PAGED_AUDIT", "1")
        model = tf.build(family)
        p0 = [1, 4, 7, 10, 13, 16, 19, 22, 25, 28]
        p1 = [2, 6, 11, 15, 20, 24, 29, 33, 5, 9]

        # Dense reference: two B=1 prefills joined via _extend_cache, then B=2
        # decode, then filter to row 0 and decode 2 more steps.
        dc0 = make_prompt_cache(model)
        dc1 = make_prompt_cache(model)
        r0 = model(mx.array([p0], dtype=mx.int32), cache=dc0)[:, -1, :]
        r1 = model(mx.array([p1], dtype=mx.int32), cache=dc1)[:, -1, :]
        mx.eval(r0, r1)
        t0 = int(mx.argmax(r0[0].astype(mx.float32)).item())
        t1 = int(mx.argmax(r1[0].astype(mx.float32)).item())
        dc_b = _ar._extend_cache(dc0, dc1)
        ref_b = []
        for _ in range(3):
            out_b = model(mx.array([[t0], [t1]], dtype=mx.int32), cache=dc_b)[:, -1, :]
            mx.eval(out_b)
            ref_b.append(out_b)
            t0 = int(mx.argmax(out_b[0].astype(mx.float32)).item())
            t1 = int(mx.argmax(out_b[1].astype(mx.float32)).item())
        for c in dc_b:
            c.filter(mx.array([0], dtype=mx.int32))
        out_f_ref = model(mx.array([[t0]], dtype=mx.int32), cache=dc_b)[:, -1, :]
        mx.eval(out_f_ref)

        # Paged run.
        pool = build_page_pool_for_model(
            model, env={"GMLX_KV_PAGED": "latent"}, context_length=512
        )
        assert pool is not None
        _configure_pool_geometry(pool, 2)
        try:
            pc0 = make_prompt_cache(model, kv_pool=pool)
            pc1 = make_prompt_cache(model, kv_pool=pool)
            pr0 = model(mx.array([p0], dtype=mx.int32), cache=pc0)[:, -1, :]
            pr1 = model(mx.array([p1], dtype=mx.int32), cache=pc1)[:, -1, :]
            mx.eval(pr0, pr1)
            pt0 = int(mx.argmax(pr0[0].astype(mx.float32)).item())
            pt1 = int(mx.argmax(pr1[0].astype(mx.float32)).item())
            assert (pt0, pt1) == (
                int(mx.argmax(r0[0].astype(mx.float32)).item()),
                int(mx.argmax(r1[0].astype(mx.float32)).item()),
            )
            pc_b = _ar._extend_cache(pc0, pc1)
            if family in ("deepseek_v3", "kimi_k3"):
                # supports_paged_view=False MLA demotes cleanly on B=2 join.
                assert not any(getattr(c, "is_paged_batch", False) for c in pc_b)
            for step_i in range(3):
                out_pb = model(
                    mx.array([[pt0], [pt1]], dtype=mx.int32), cache=pc_b
                )[:, -1, :]
                mx.eval(out_pb)
                assert _max_abs_diff(out_pb, ref_b[step_i]) < 3e-2, family
                pt0 = int(mx.argmax(out_pb[0].astype(mx.float32)).item())
                pt1 = int(mx.argmax(out_pb[1].astype(mx.float32)).item())
            for c in pc_b:
                c.filter(mx.array([0], dtype=mx.int32))
            out_f_got = model(mx.array([[pt0]], dtype=mx.int32), cache=pc_b)[:, -1, :]
            mx.eval(out_f_got)
            assert _max_abs_diff(out_f_got, out_f_ref) < 3e-2, family
            release_prompt_cache(pc_b)
            for pp in iter_pools(pool):
                assert pp.pool_unclosed_leases == 0
        finally:
            pool.close()


class TestPagedQsaModelParity:
    def test_qwen4_exp_b1_dense_sparse_split_and_vlm_pos_parity(self, monkeypatch):
        monkeypatch.setenv("GMLX_KV_PAGED_AUDIT", "1")
        # indexer_budget=16, ratio=4 -> block_topk=4 -> sparse kicks in at >16 tokens.
        model, _ = _build_tiny_qwen4(
            head_dim=32,
            indexer_budget=16,
            ratio=4,
        )
        # 140 tokens crosses page_size=128 to exercise split-row QSA when extent_pages=1.
        prompt = [(i * 7 + 3) % 60 + 1 for i in range(140)]
        dc = make_prompt_cache(model)
        ref_toks, ref_outs = _run_greedy_b1(model, prompt, 6, dc)

        for extent_pages in (8, 1):
            pool = build_page_pool_for_model(
                model, env={"GMLX_KV_PAGED": "qsa"}, context_length=512
            )
            assert pool is not None
            _configure_pool_geometry(pool, extent_pages)
            try:
                pc = make_prompt_cache(model, kv_pool=pool)
                assert any(isinstance(c, PagedQSAKVCache) for c in pc)
                got_toks, got_outs = _run_greedy_b1(model, prompt, 6, pc)
                assert got_toks == ref_toks
                for r_o, g_o in zip(ref_outs, got_outs):
                    assert _max_abs_diff(r_o, g_o) < 5e-2
                qsa_c = next(c for c in pc if isinstance(c, PagedQSAKVCache))
                assert qsa_c.is_active_paged is True
                if extent_pages == 1:
                    assert not qsa_c.lease.single_run
                release_prompt_cache(pc)
                assert pool.pool_unclosed_leases == 0
            finally:
                pool.close()

        # Forced OOM fallback mid-decode on Qwen4Exp stays exact with dense.
        pool_oom = build_page_pool_for_model(
            model, env={"GMLX_KV_PAGED": "qsa"}, context_length=2048
        )
        assert pool_oom is not None
        _configure_pool_geometry(pool_oom, 1)
        try:
            dc_o = make_prompt_cache(model)
            pc_o = make_prompt_cache(model, kv_pool=pool_oom)
            y_d1 = model(mx.array([prompt[:64]], dtype=mx.int32), cache=dc_o)[:, -1, :]
            y_p1 = model(mx.array([prompt[:64]], dtype=mx.int32), cache=pc_o)[:, -1, :]
            mx.eval(y_d1, y_p1)
            assert _max_abs_diff(y_d1, y_p1) < 5e-2
            qsa_o = next(c for c in pc_o if isinstance(c, PagedQSAKVCache))
            grow_len = max(76, int(qsa_o.lease.capacity_rows) - 64 + 16)
            grow_toks = [(i * 11 + 2) % 60 + 1 for i in range(grow_len)]
            monkeypatch.setattr(
                pool_oom,
                "ensure_capacity",
                lambda *a, **kw: (_ for _ in ()).throw(
                    PagePoolOutOfMemoryError("forced QSA OOM")
                ),
            )
            # Grow past lease capacity to trigger OOM fallback, then run sparse decode steps.
            y_d2 = model(mx.array([grow_toks], dtype=mx.int32), cache=dc_o)[:, -1, :]
            y_p2 = model(mx.array([grow_toks], dtype=mx.int32), cache=pc_o)[:, -1, :]
            mx.eval(y_d2, y_p2)
            assert _max_abs_diff(y_d2, y_p2) < 5e-2
            assert qsa_o._dense_fallback is True
            assert qsa_o.is_paged is True
            assert qsa_o.is_active_paged is False
            for tok in (5, 9, 13):
                step = mx.array([[tok]], dtype=mx.int32)
                yd = model(step, cache=dc_o)[:, -1, :]
                yp = model(step, cache=pc_o)[:, -1, :]
                mx.eval(yd, yp)
                assert _max_abs_diff(yd, yp) < 5e-2
            release_prompt_cache(pc_o)
            assert pool_oom.pool_unclosed_leases == 0
        finally:
            pool_oom.close()

        # VLM mrope position_ids parity (passed through Qwen4ExpModel.__call__).
        x_vlm = mx.array([prompt[:20]], dtype=mx.int32)
        pos_vlm = mx.stack(
            [
                mx.arange(20, dtype=mx.int32),
                mx.arange(20, dtype=mx.int32) + 2,
                mx.arange(20, dtype=mx.int32) + 4,
            ],
            axis=0,
        )[:, None, :]
        dc_v = make_prompt_cache(model)
        ref_v1 = model.model(x_vlm, cache=dc_v, position_ids=pos_vlm)[:, -1, :]
        ref_v2 = model.model(mx.array([[5]], dtype=mx.int32), cache=dc_v)[:, -1, :]
        mx.eval(ref_v1, ref_v2)

        pool_v = build_page_pool_for_model(
            model, env={"GMLX_KV_PAGED": "qsa"}, context_length=512
        )
        assert pool_v is not None
        _configure_pool_geometry(pool_v, 1)
        try:
            pc_v = make_prompt_cache(model, kv_pool=pool_v)
            got_v1 = model.model(x_vlm, cache=pc_v, position_ids=pos_vlm)[:, -1, :]
            got_v2 = model.model(mx.array([[5]], dtype=mx.int32), cache=pc_v)[:, -1, :]
            mx.eval(got_v1, got_v2)
            assert _max_abs_diff(got_v1, ref_v1) < 5e-2
            assert _max_abs_diff(got_v2, ref_v2) < 5e-2
            qsa_v = next(c for c in pc_v if isinstance(c, PagedQSAKVCache))
            assert qsa_v._has_pos is True
            release_prompt_cache(pc_v)
            assert pool_v.pool_unclosed_leases == 0
        finally:
            pool_v.close()

    def test_qwen4_exp_b2_paged_batch_dense_and_sparse_parity(self, monkeypatch):
        monkeypatch.setenv("GMLX_KV_PAGED_AUDIT", "1")
        # Sparse batch kernel supports topk in {511, 512, 2048}; test dense batch
        # (topk=512, prompt=24) through qsa_batch_dense_attend_pool AND per-row
        # sparse fallback (topk=4, prompt=24) plus extend + filter.
        for budget in (2048, 16):
            model, _ = _build_tiny_qwen4(
                head_dim=32,
                indexer_budget=budget,
                ratio=4,
            )
            p0 = [(i * 5 + 1) % 60 + 1 for i in range(24)]
            p1 = [(i * 9 + 2) % 60 + 1 for i in range(20)]
            # Dense B=2 via _extend_cache.
            dc0 = make_prompt_cache(model)
            dc1 = make_prompt_cache(model)
            r0 = model(mx.array([p0], dtype=mx.int32), cache=dc0)[:, -1, :]
            r1 = model(mx.array([p1], dtype=mx.int32), cache=dc1)[:, -1, :]
            mx.eval(r0, r1)
            dc_b = _ar._extend_cache(dc0, dc1)
            step_in = mx.array([[3, 7], [4, 8]], dtype=mx.int32)
            ref_s1 = model(step_in, cache=dc_b)
            ref_s2 = model(mx.array([[9], [10]], dtype=mx.int32), cache=dc_b)
            mx.eval(ref_s1, ref_s2)
            for c in dc_b:
                c.filter(mx.array([1], dtype=mx.int32))
            ref_f = model(mx.array([[11]], dtype=mx.int32), cache=dc_b)
            mx.eval(ref_f)

            pool = build_page_pool_for_model(
                model, env={"GMLX_KV_PAGED": "qsa"}, context_length=512
            )
            assert pool is not None
            _configure_pool_geometry(pool, 2)
            try:
                pc0 = make_prompt_cache(model, kv_pool=pool)
                pc1 = make_prompt_cache(model, kv_pool=pool)
                model(mx.array([p0], dtype=mx.int32), cache=pc0)
                model(mx.array([p1], dtype=mx.int32), cache=pc1)
                pc_b = _ar._extend_cache(pc0, pc1)
                assert any(isinstance(c, PagedBatchQSAKVCache) for c in pc_b)
                got_s1 = model(step_in, cache=pc_b)
                got_s2 = model(mx.array([[9], [10]], dtype=mx.int32), cache=pc_b)
                mx.eval(got_s1, got_s2)
                assert _max_abs_diff(got_s1, ref_s1) < 5e-2
                assert _max_abs_diff(got_s2, ref_s2) < 5e-2
                for c in pc_b:
                    c.filter(mx.array([1], dtype=mx.int32))
                got_f = model(mx.array([[11]], dtype=mx.int32), cache=pc_b)
                mx.eval(got_f)
                assert _max_abs_diff(got_f, ref_f) < 5e-2
                release_prompt_cache(pc_b)
                assert pool.pool_unclosed_leases == 0
            finally:
                pool.close()

        # Real B=2 sparse batch kernel path (topk=512, prompt > 2052 tokens)
        # through qsa_batch_sparse_select_pool + qsa_batch_sparse_attend_pool.
        model_sp, _ = _build_tiny_qwen4(
            num_layers=2,
            head_dim=32,
            indexer_budget=2048,
            ratio=4,
        )
        sp0 = [(i * 5 + 1) % 60 + 1 for i in range(2056)]
        sp1 = [(i * 9 + 2) % 60 + 1 for i in range(2060)]
        dc_s0 = make_prompt_cache(model_sp)
        dc_s1 = make_prompt_cache(model_sp)
        for st in range(0, len(sp0), 512):
            mx.eval(model_sp(mx.array([sp0[st : st + 512]], dtype=mx.int32), cache=dc_s0))
        for st in range(0, len(sp1), 512):
            mx.eval(model_sp(mx.array([sp1[st : st + 512]], dtype=mx.int32), cache=dc_s1))
        dc_sb = _ar._extend_cache(dc_s0, dc_s1)
        ref_sp = model_sp(mx.array([[3, 7], [4, 8]], dtype=mx.int32), cache=dc_sb)
        mx.eval(ref_sp)

        pool_sp = build_page_pool_for_model(
            model_sp, env={"GMLX_KV_PAGED": "qsa"}, context_length=4096
        )
        assert pool_sp is not None
        _configure_pool_geometry(pool_sp, 8)
        try:
            pc_s0 = make_prompt_cache(model_sp, kv_pool=pool_sp)
            pc_s1 = make_prompt_cache(model_sp, kv_pool=pool_sp)
            for st in range(0, len(sp0), 512):
                mx.eval(
                    model_sp(mx.array([sp0[st : st + 512]], dtype=mx.int32), cache=pc_s0)
                )
            for st in range(0, len(sp1), 512):
                mx.eval(
                    model_sp(mx.array([sp1[st : st + 512]], dtype=mx.int32), cache=pc_s1)
                )
            pc_sb = _ar._extend_cache(pc_s0, pc_s1)
            assert any(isinstance(c, PagedBatchQSAKVCache) for c in pc_sb)
            got_sp = model_sp(mx.array([[3, 7], [4, 8]], dtype=mx.int32), cache=pc_sb)
            mx.eval(got_sp)
            assert _max_abs_diff(got_sp, ref_sp) < 5e-2
            release_prompt_cache(pc_sb)
            assert pool_sp.pool_unclosed_leases == 0
        finally:
            pool_sp.close()

    @pytest.mark.skipif(
        not (hasattr(kq, "fused_bind") and _real_apple_gpu()),
        reason="needs direct graph replay and a real Apple GPU",
    )
    def test_qsa_whole_paged_direct_replay_gpu_parity(self, monkeypatch):
        """Single-run PagedQSAKVCache past sparse boundary (2056 tokens,
        head_dim=256, ratio=4, topk=512) records and replays one direct graph
        and matches plain paged execution."""
        from gmlx.models.qwen4_exp import qsa_whole as W
        from gmlx.models.qwen4_exp.mtp import Qwen4ExpSpecLM

        monkeypatch.setenv("GMLX_KV_PAGED_AUDIT", "1")
        monkeypatch.setattr(q4, "_VERIFY_BLOCKED", False)
        monkeypatch.setattr(q4, "_VERIFY_FUSED", True)
        monkeypatch.setattr(q4, "_VERIFY_FUSED_QSA", True)
        monkeypatch.setattr(q4, "_FUSED_WHOLE", True)
        monkeypatch.setattr(q4, "_FUSED_LIMITS", (4096, 256 << 20))

        mx.random.seed(11)
        args = _tiny_qwen4_args(
            num_layers=2,
            head_dim=256,
            n_heads=4,
            n_kv_heads=1,
            indexer_head_dim=128,
            indexer_n_heads=4,
            indexer_budget=2048,
            ratio=4,
        )
        model = Qwen4ExpSpecLM(args)
        model.set_dtype(mx.bfloat16)
        mx.eval(model.parameters())
        q4.prepare_runtime(model)
        model.eval()
        # Prefill 2056 tokens (> 4 * 513 = 2052 sparse boundary) in chunks.
        prompt = [(i * 13 + 5) % 60 + 1 for i in range(2056)]
        steps = [
            mx.array([[1, 2, 3, 4]], dtype=mx.int32),
            mx.array([[5, 6, 7, 8]], dtype=mx.int32),
            mx.array([[9, 10, 11, 12]], dtype=mx.int32),
            mx.array([[13, 14, 15, 16]], dtype=mx.int32),
        ]

        # Plain paged reference (whole replay off).
        monkeypatch.setattr(q4, "_FUSED_WHOLE", False)
        p_ref = PagePool(
            num_layers=1,
            page_size=256,
            context_length=4096,
            budget_bytes=256 << 20,
            pool_kind="qsa",
        )
        _configure_pool_geometry(p_ref, 16)
        try:
            c_ref = make_prompt_cache(model, kv_pool=p_ref)
            for start in range(0, len(prompt), 512):
                y = model(
                    mx.array([prompt[start : start + 512]], dtype=mx.int32),
                    cache=c_ref,
                )
                mx.eval(y.logits)
            ref_outs = []
            for s in steps:
                y, _, _ = model.speculative_verify_hidden(s, c_ref)
                mx.eval(y)
                ref_outs.append(y)
            release_prompt_cache(c_ref)
            assert p_ref.pool_unclosed_leases == 0
        finally:
            p_ref.close()

        # Paged direct-replay run.
        monkeypatch.setattr(q4, "_FUSED_WHOLE", True)
        p_whl = PagePool(
            num_layers=1,
            page_size=256,
            context_length=4096,
            budget_bytes=256 << 20,
            pool_kind="qsa",
        )
        _configure_pool_geometry(p_whl, 16)
        try:
            c_whl = make_prompt_cache(model, kv_pool=p_whl)
            for start in range(0, len(prompt), 512):
                y = model(
                    mx.array([prompt[start : start + 512]], dtype=mx.int32),
                    cache=c_whl,
                )
                mx.eval(y.logits)
            qsa_layer_c = next(c for c in c_whl if isinstance(c, PagedQSAKVCache))
            qsa_layer = next(m for m in model.layers if not m.is_linear)
            qsa_layer_c.ensure_blocks_finished(
                qsa_layer_c.offset // 4, qsa_layer.self_attn.indexer.finish_blocks
            )
            assert W.paged_state(qsa_layer.self_attn, qsa_layer_c, 4) is not None
            for idx_s, s in enumerate(steps):
                y, _, _ = model.speculative_verify_hidden(s, c_whl)
                mx.eval(y)
                assert _max_abs_diff(y, ref_outs[idx_s]) < 1e-1, f"step {idx_s}"
            stats = q4.verify_fused_stats(model)
            assert stats["records"] > 0
            release_prompt_cache(c_whl)
            assert p_whl.pool_unclosed_leases == 0
        finally:
            p_whl.close()
            kq.env_cache(False)


class TestPagedM6PromptCacheIntegration:
    def test_apc_exact_and_l0_roundtrip_for_cachelist_and_qsa(
        self, tmp_path, monkeypatch
    ):
        from gmlx.cache.apc_pooling import install_pooling_apc_support
        from gmlx.cache.apc_qsa import install_qsa_apc_support
        from tests.cluster import tiny_families as tf

        pin_apc_arms(monkeypatch)
        monkeypatch.setattr(_apc, "_kq_pooling_apc", False, raising=False)
        monkeypatch.setattr(_apc, "_kq_qsa_apc", False, raising=False)
        install_pooling_apc_support()
        install_qsa_apc_support()

        # 1. Recursive CacheList exact-tier + L0 round-trip on deepseek_v4.
        d4 = tf.build("deepseek_v4")
        p_d4 = build_page_pool_for_model(
            d4, env={"GMLX_KV_PAGED": "latent"}, context_length=512
        )
        assert p_d4 is not None
        _configure_pool_geometry(p_d4, 4)
        disk_d4 = _apc.DiskBlockStore(str(tmp_path / "d4_disk"))
        mgr = GmlxAPCManager(
            num_blocks=32,
            block_size=16,
            disk=disk_d4,
        )
        mgr.memory_reserve_bytes = 0
        mgr._disk_min_free_ram_bytes = 0
        mgr._exact_cache_max = 4
        mgr.kv_pool = p_d4
        try:
            prompt = [1, 3, 5, 7, 9, 11, 13, 15, 17, 19, 21, 23, 25, 27, 29, 31, 2, 4]
            c = make_prompt_cache(d4, kv_pool=p_d4)
            y0 = d4(mx.array([prompt], dtype=mx.int32), cache=c)
            mx.eval(y0)
            assert mgr.store_exact_cache(prompt, c, retire=False) is True
            # Governor/reclaimable must not double-count nested LayerPageSpan.
            assert mgr.reclaimable_bytes() >= 0
            warm, matched = mgr.lookup_exact_cache(prompt + [6])
            assert matched == len(prompt)
            assert warm is not None
            flat_w = [
                sub
                for item in warm
                for sub in (item.caches if isinstance(item, CacheList) else (item,))
            ]
            assert any(getattr(x, "is_paged", False) for x in flat_w)
            y_ref = d4(mx.array([[6]], dtype=mx.int32), cache=c)[:, -1, :]
            y_wrm = d4(mx.array([[6]], dtype=mx.int32), cache=warm)[:, -1, :]
            mx.eval(y_ref, y_wrm)
            assert _max_abs_diff(y_ref, y_wrm) < 2e-2

            # L0 SpecPrefixCache round-trip (paged -> paged and paged -> dense).
            l0 = SpecPrefixCache(max_entries=2, min_prefix=4)
            l0.store(mx.array([prompt], dtype=mx.int32), c, mx.zeros((1, 1, 32)))
            c_l0_p = make_prompt_cache(d4, kv_pool=p_d4)
            hit_p = l0.lookup(mx.array([prompt + [8]], dtype=mx.int32), pin=True)
            assert hit_p is not None and hit_p[0] == len(prompt)
            try:
                l0.restore(hit_p[1], c_l0_p)
            finally:
                hit_p[1].unpin()
            c_l0_d = make_prompt_cache(d4)
            hit_d = l0.lookup(mx.array([prompt + [8]], dtype=mx.int32), pin=True)
            assert hit_d is not None and hit_d[0] == len(prompt)
            try:
                l0.restore(hit_d[1], c_l0_d)
            finally:
                hit_d[1].unpin()
            l0.clear()

            release_prompt_cache(c)
            release_prompt_cache(warm)
            release_prompt_cache(c_l0_p)
            mgr.clear()
            for pp in iter_pools(p_d4):
                assert pp.pool_unclosed_leases == 0
        finally:
            if mgr.disk is not None:
                mgr.disk.close()
            p_d4.close()

    def test_qsa_ckpt_tier_memory_decode_tick_and_disk_restart(
        self, tmp_path, monkeypatch
    ):
        from gmlx.cache.apc_pooling import install_pooling_apc_support
        from gmlx.cache.apc_qsa import install_qsa_apc_support

        pin_apc_arms(monkeypatch)
        monkeypatch.setattr(_apc, "_kq_pooling_apc", False, raising=False)
        monkeypatch.setattr(_apc, "_kq_qsa_apc", False, raising=False)
        install_pooling_apc_support()
        install_qsa_apc_support()
        model, _ = _build_tiny_qwen4(
            head_dim=32, indexer_budget=16, ratio=4
        )
        pool = build_page_pool_for_model(
            model, env={"GMLX_KV_PAGED": "qsa"}, context_length=512
        )
        assert pool is not None
        _configure_pool_geometry(pool, 4)
        disk_q = _apc.DiskBlockStore(str(tmp_path / "qsa_ckpt_disk"))
        mgr = GmlxAPCManager(
            num_blocks=64,
            block_size=16,
            disk=disk_q,
        )
        mgr.memory_reserve_bytes = 0
        mgr._disk_min_free_ram_bytes = 0
        mgr._exact_cache_max = 4
        mgr.kv_pool = pool
        try:
            snap_stats = mgr.stats_snapshot()
            assert "qsa_kv_pool" in snap_stats

            prompt = [(i * 5 + 3) % 60 + 1 for i in range(24)]
            c = make_prompt_cache(model, kv_pool=pool)
            layout = ckpt_layout(c, block_size=16)
            assert layout is not None
            assert any(t.startswith("qsa:") for t in layout)
            y0 = model(mx.array([prompt], dtype=mx.int32), cache=c)
            mx.eval(y0)
            stored_p = ckpt_store(mgr, prompt, c, extra_hash=0, kind="boundary")
            assert stored_p == len(prompt)

            # Verify in-RAM record holds lightweight paged_qsa metadata (no dense ik).
            recs = list(getattr(mgr, "_kq_ckpt_records", {}).values())
            assert len(recs) == 1
            assert recs[0].kv_span is not None
            assert recs[0].qsa[0][0] == "paged_qsa"

            # In-memory checkpoint hit restores zero-copy PagedQSAKVCache.
            warm, hit_p = ckpt_lookup(mgr, prompt + [7], layout=tuple(layout))
            assert hit_p == len(prompt)
            assert warm is not None
            assert any(isinstance(x, PagedQSAKVCache) for x in warm)
            y_ref = model(mx.array([[7]], dtype=mx.int32), cache=c)[:, -1, :]
            y_hit = model(mx.array([[7]], dtype=mx.int32), cache=warm)[:, -1, :]
            mx.eval(y_ref, y_hit)
            assert _max_abs_diff(y_ref, y_hit) < 5e-2

            # _snap_assemble keeps PagedQSAKVCache zero-copy paged.
            arr_states = [
                _apc._clone_cache_entry_for_apc(x, min_capacity_tokens=None, eval_targets=[])
                for x in c
                if isinstance(x, ArraysCache)
            ]
            assembled = _snap_assemble(c, arr_states, len(prompt))
            assert assembled is not None
            assert any(isinstance(x, PagedQSAKVCache) for x in assembled)
            release_prompt_cache(assembled)

            # Flush disk shards, clear RAM, and restore from disk into qsa_pool.
            if mgr.disk is not None:
                mgr.disk.flush()
            release_prompt_cache(warm)
            mgr.clear()
            warm_disk, disk_p = ckpt_lookup(
                mgr, prompt + [7], layout=tuple(layout)
            )
            assert disk_p == len(prompt)
            assert warm_disk is not None
            assert any(isinstance(x, PagedQSAKVCache) for x in warm_disk)
            y_disk = model(mx.array([[7]], dtype=mx.int32), cache=warm_disk)[:, -1, :]
            mx.eval(y_disk)
            assert _max_abs_diff(y_ref, y_disk) < 5e-2

            # L0 SpecPrefixCache round-trip for PagedQSAKVCache (paged->paged and paged->dense).
            l0_q = SpecPrefixCache(max_entries=2, min_prefix=4)
            l0_q.store(mx.array([prompt + [7]], dtype=mx.int32), warm_disk, mx.zeros((1, 1, 64)))
            q_p = make_prompt_cache(model, kv_pool=pool)
            hit_qp = l0_q.lookup(mx.array([prompt + [7, 9]], dtype=mx.int32), pin=True)
            assert hit_qp is not None and hit_qp[0] == len(prompt) + 1
            try:
                l0_q.restore(hit_qp[1], q_p)
            finally:
                hit_qp[1].unpin()
            q_d = make_prompt_cache(model)
            hit_qd = l0_q.lookup(mx.array([prompt + [7, 9]], dtype=mx.int32), pin=True)
            assert hit_qd is not None and hit_qd[0] == len(prompt) + 1
            try:
                l0_q.restore(hit_qd[1], q_d)
            finally:
                hit_qd[1].unpin()
            y_qp = model(mx.array([[9]], dtype=mx.int32), cache=q_p)[:, -1, :]
            y_qd = model(mx.array([[9]], dtype=mx.int32), cache=q_d)[:, -1, :]
            mx.eval(y_qp, y_qd)
            assert _max_abs_diff(y_qp, y_qd) < 5e-2
            l0_q.clear()
            release_prompt_cache(q_p)

            release_prompt_cache(c)
            release_prompt_cache(warm_disk)
            mgr.clear()
            assert pool.pool_unclosed_leases == 0
        finally:
            if mgr.disk is not None:
                mgr.disk.close()
            pool.close()


class TestPagedM6GuardsAndIntegrationEdgeCases:
    def test_qsa_dedup_does_not_corrupt_lazy_blocks_or_vlm_pos(self, monkeypatch):
        """QSA pools never dedup spans via page_hash_index because stream 3
        (blocks) and stream 4 (pos) populate lazily independently of prefix hash."""
        monkeypatch.setenv("GMLX_KV_PAGED_AUDIT", "1")
        pool = PagePool(
            num_layers=1,
            page_size=128,
            context_length=512,
            budget_bytes=64 << 20,
            pool_kind="qsa",
        )
        try:
            # 1. Stream 3 (blocks): span A has n_blocks=0 (unwritten stream 3),
            # span B shares identical K/V/ik prefix hash but finishes blocks.
            k = mx.random.normal((1, 2, 128, 32)).astype(mx.float16)
            v = mx.random.normal((1, 2, 128, 32)).astype(mx.float16)
            ik = mx.random.normal((1, 128, 128)).astype(mx.float16)
            mx.eval(k, v, ik)

            la = pool.create_lease()
            ca = PagedQSAKVCache.create(pool, la, 0, ratio=4)
            ca.append_qsa(k, v, ik, pos=None)
            sp_a = pool.capture_span(
                la, 128, retire=True, salted_page_hashes=(0x1234,), holder_refs=1
            )
            assert sp_a is not None
            release_prompt_cache([ca])

            lb = pool.create_lease()
            cb = PagedQSAKVCache.create(pool, lb, 0, ratio=4)
            cb.append_qsa(k, v, ik, pos=None)
            def _finish(raw, start_blk):
                m = raw.shape[1] // 4
                return raw[:, : m * 4].reshape(1, m, 4, -1).mean(axis=2)
            ref_blk, _ = cb.block_segments(32, _finish)
            mx.eval(ref_blk)
            sp_b = pool.capture_span(
                lb, 128, retire=True, salted_page_hashes=(0x1234,), holder_refs=1
            )
            assert sp_b is not None
            pages_b_before = list(sp_b.pages)
            release_prompt_cache([cb])

            assert pool.dedup_idle_entries() == 0
            assert pool.dedup_span(sp_b) == 0
            assert sp_b.pages == pages_b_before

            # Restoring span B with n_blocks=32 must read finite exact blocks.
            lr = pool.create_lease()
            cr = PagedQSAKVCache.create(pool, lr, 0, ratio=4)
            cr.set_pending_span(sp_b, 128, has_pos=False, n_blocks=32)
            got_blk, _ = cr.block_segments(32, _finish)
            mx.eval(got_blk)
            assert not bool(mx.any(mx.isnan(got_blk)).item())
            assert _max_abs_diff(got_blk, ref_blk) == 0.0
            release_prompt_cache([cr])

            # 2. Stream 4 (pos): span C shares prefix hash with text-only span A
            # but carries explicit VLM positions.
            pos_vlm = mx.stack(
                [
                    mx.arange(10, 138, dtype=mx.int32),
                    mx.arange(20, 148, dtype=mx.int32),
                    mx.arange(30, 158, dtype=mx.int32),
                ],
                axis=0,
            )[:, None, :]
            mx.eval(pos_vlm)
            lc = pool.create_lease()
            cc = PagedQSAKVCache.create(pool, lc, 0, ratio=4)
            cc.append_qsa(k, v, ik, pos=pos_vlm)
            sp_c = pool.capture_span(
                lc, 128, retire=True, salted_page_hashes=(0x1234,), holder_refs=1
            )
            assert sp_c is not None
            pages_c_before = list(sp_c.pages)
            release_prompt_cache([cc])

            assert pool.dedup_idle_entries() == 0
            assert pool.dedup_span(sp_c) == 0
            assert sp_c.pages == pages_c_before

            lrc = pool.create_lease()
            crc = PagedQSAKVCache.create(pool, lrc, 0, ratio=4)
            crc.set_pending_span(sp_c, 128, has_pos=True, n_blocks=0)
            assert crc.pos is not None
            assert _max_abs_diff(crc.pos, pos_vlm) == 0.0
            release_prompt_cache([crc])
            sp_a.release()
            sp_b.release()
            sp_c.release()
            assert pool.pool_unclosed_leases == 0
        finally:
            pool.close()

    def test_hy_v4_dfly2_target_rows_split_row_parity(self, monkeypatch):
        """Split-row PagedHyV4KVCache passes explicit lengths to gather_rows_layer
        in hy_v4 dfly2.target_rows and matches dense HyV4KVCache bit for bit."""
        from gmlx.models.hy_v4 import dfly2 as _dfly2
        from tests.cluster import tiny_families as tf

        monkeypatch.setenv("GMLX_KV_PAGED_AUDIT", "1")
        model = tf.build("hy_v4")
        prompt = [(i * 5 + 1) % 31 + 1 for i in range(136)]
        dc = make_prompt_cache(model)
        mx.eval(model(mx.array([prompt], dtype=mx.int32), cache=dc))

        pool = build_page_pool_for_model(
            model, env={"GMLX_KV_PAGED": "latent"}, context_length=512
        )
        assert pool is not None
        _configure_pool_geometry(pool, 1)
        try:
            pc = make_prompt_cache(model, kv_pool=pool)
            mx.eval(model(mx.array([prompt], dtype=mx.int32), cache=pc))
            kv_p = pc[0].caches[0] if isinstance(pc[0], CacheList) else pc[0]
            assert getattr(kv_p, "is_active_paged", False)
            assert not kv_p.lease.single_run

            idx = mx.array([0, 3, 127, 128, 135], dtype=mx.int32)
            rank = int(model.args.kv_lora_rank)
            ref_lat, ref_pe = _dfly2.target_rows(dc[0], idx, rank)
            got_lat, got_pe = _dfly2.target_rows(pc[0], idx, rank)
            mx.eval(ref_lat, ref_pe, got_lat, got_pe)
            assert _max_abs_diff(got_lat, ref_lat) < 1e-4
            assert _max_abs_diff(got_pe, ref_pe) < 1e-4
            release_prompt_cache(pc)
            for pp in iter_pools(pool):
                assert pp.pool_unclosed_leases == 0
        finally:
            pool.close()

    @f32_exact
    def test_hy_v4_flash_b2_sparse_batch_step_gather_rows_parity(self, monkeypatch):
        """Batched paged hy_v4_flash sparse decode past index_topk exercises
        gather_rows_layer with row_lens and matches dense batch decode."""
        from tests.cluster import tiny_families as tf

        monkeypatch.setenv("GMLX_KV_PAGED_AUDIT", "1")
        model = tf.build("hy_v4_flash")

        # Tiny hy_v4_flash uses index_topk=2, index_kpool=2 -> prompts of 18/16
        # tokens are well past index_topk so _batch_step takes the paged
        # gather_rows_layer + mla_sparse_decode_pool path.
        p0 = [(i * 3 + 1) % 60 + 1 for i in range(18)]
        p1 = [(i * 7 + 2) % 60 + 1 for i in range(16)]
        dc0 = make_prompt_cache(model)
        dc1 = make_prompt_cache(model)
        r0 = model(mx.array([p0], dtype=mx.int32), cache=dc0)[:, -1, :]
        r1 = model(mx.array([p1], dtype=mx.int32), cache=dc1)[:, -1, :]
        mx.eval(r0, r1)
        dc_b = _ar._extend_cache(dc0, dc1)
        step1 = mx.array([[4], [9]], dtype=mx.int32)
        step2 = mx.array([[12], [15]], dtype=mx.int32)
        ref1 = model(step1, cache=dc_b)[:, -1, :]
        ref2 = model(step2, cache=dc_b)[:, -1, :]
        mx.eval(ref1, ref2)

        pool = build_page_pool_for_model(
            model, env={"GMLX_KV_PAGED": "latent"}, context_length=512
        )
        assert pool is not None
        try:
            pc0 = make_prompt_cache(model, kv_pool=pool)
            pc1 = make_prompt_cache(model, kv_pool=pool)
            mx.eval(model(mx.array([p0], dtype=mx.int32), cache=pc0))
            mx.eval(model(mx.array([p1], dtype=mx.int32), cache=pc1))
            pc_b = _ar._extend_cache(pc0, pc1)
            got1 = model(step1, cache=pc_b)[:, -1, :]
            got2 = model(step2, cache=pc_b)[:, -1, :]
            mx.eval(got1, got2)
            assert _max_abs_diff(got1, ref1) < 2e-2
            assert _max_abs_diff(got2, ref2) < 2e-2
            release_prompt_cache(pc_b)
            for pp in iter_pools(pool):
                assert pp.pool_unclosed_leases == 0
        finally:
            pool.close()

    def test_depends_keys_hy_v4_flash_capabilities_and_cachelist_hints(self):
        """depends_keys works on active PagedKVCache, PagedHyV4FlashKVCache is
        classified CHECKPOINT / non-block-eligible, and _stamp_paged_hint walks
        nested CacheLists and row batches."""
        from gmlx.cache.kv_append import depends_keys
        from gmlx.cache.paged_latent import PagedHyV4FlashKVCache

        pool = PagePool(
            num_layers=2,
            page_size=128,
            context_length=512,
            budget_bytes=32 << 20,
            allow_latent=True,
        )
        try:
            l0 = pool.create_lease()
            pk = PagedKVCache.create(pool, l0, 0)
            k = mx.random.normal((1, 1, 8, 32)).astype(mx.float16)
            v = mx.zeros((1, 0, 8, 0), dtype=mx.float16)
            h = mx.zeros((1, 1, 16), dtype=mx.float16)
            mx.eval(k, v, h)
            pk.update_and_fetch(k, v)
            depends_keys(pk, [h])  # must not raise on PagedKVCache

            # PagedHyV4FlashKVCache capabilities and block-mode rejection.
            l1 = pool.create_lease()
            pf = PagedHyV4FlashKVCache.create(pool, l1, 1)
            assert _adapters.resolve_capability(pf) == _adapters.Capability.CHECKPOINT
            assert _adapters.apc_block_eligible(pf) is False
            mgr = GmlxAPCManager(num_blocks=16, block_size=16)
            assert mgr.store_paged_kv_blocks([1] * 16, [pf]) == []
            assert _apc.harvest_blocks_from_batch_cache(mgr, [pf], [1] * 16) == []

            # _stamp_paged_hint recurses into CacheList and holds_row_caches.
            l2 = pool.create_lease()
            c_in_cl = PagedKVCache.create(pool, l2, 0)
            l3 = pool.create_lease()
            c_in_rb = PagedMSAKVCache.create(pool, l3, 1)
            rb = BatchMSAKVCache([c_in_rb])
            stub = types.SimpleNamespace(
                _prompt_tokens_per_row=[300], max_tokens=[64]
            )
            _ar.PromptProcessingBatch._stamp_paged_hint(
                stub, [CacheList(c_in_cl), rb]
            )
            assert l2.prompt_tokens_hint == 300
            assert l2.max_tokens_hint == 64
            assert l3.prompt_tokens_hint == 300
            assert l3.max_tokens_hint == 64

            release_prompt_cache([pk, pf, c_in_cl, rb])
            assert pool.pool_unclosed_leases == 0
        finally:
            pool.close()

    def test_exact_paged_prefix_truncation_and_governor_evict_cachelist(self):
        """_lookup_exact_paged truncates diverging prefixes on dense and
        CacheList-wrapped LayerPageSpans, and governor_evict counts 0 OS bytes
        for CacheList-wrapped LayerPageSpans."""
        pool = PagePool(
            num_layers=2,
            page_size=128,
            context_length=512,
            budget_bytes=32 << 20,
            allow_latent=True,
        )
        mgr = GmlxAPCManager(num_blocks=32, block_size=16)
        mgr.memory_reserve_bytes = 0
        mgr._exact_cache_max = 4
        mgr.kv_pool = pool
        try:
            # 1. Plain dense PagedKVCache partial-prefix truncation.
            l0 = pool.create_lease()
            c0 = PagedKVCache.create(pool, l0, 0)
            k = mx.random.normal((1, 2, 32, 16)).astype(mx.float16)
            v = mx.random.normal((1, 2, 32, 16)).astype(mx.float16)
            mx.eval(k, v)
            c0.update_and_fetch(k, v)
            toks = list(range(1, 33))
            assert mgr.store_exact_cache(toks, [c0], retire=False) is True
            warm, matched = mgr.lookup_exact_cache(toks[:16] + [99, 98, 97, 96])
            assert matched == 16
            assert warm is not None
            assert isinstance(warm[0], PagedKVCache)
            assert warm[0].offset == 16
            release_prompt_cache(warm)
            release_prompt_cache([c0])
            mgr.clear()

            # 2. CacheList-wrapped LayerPageSpans: truncation + governor_evict == 0 OS bytes.
            l1 = pool.create_lease()
            cl_k = PagedKVCache.create(pool, l1, 0)
            cl_i = PagedKVCache.create(pool, l1, 1)
            k1 = mx.random.normal((1, 1, 32, 16)).astype(mx.float16)
            v1 = mx.zeros((1, 0, 32, 0), dtype=mx.float16)
            mx.eval(k1, v1)
            cl_k.update_and_fetch(k, v)
            cl_i.update_and_fetch(k1, v1)
            assert (
                mgr.store_exact_cache(toks, [CacheList(cl_k, cl_i)], retire=False)
                is True
            )
            warm_cl, matched_cl = mgr.lookup_exact_cache(
                toks[:16] + [88, 87, 86, 85]
            )
            assert matched_cl == 16
            assert warm_cl is not None and isinstance(warm_cl[0], CacheList)
            release_prompt_cache(warm_cl)
            release_prompt_cache([cl_k, cl_i])

            # governor_evict(1.0) evicts the CacheList entry but returns 0 OS bytes
            # because its leaves are PagePool-owned LayerPageSpans.
            assert mgr.governor_evict(1.0) == 0
            assert len(mgr._exact_cache) == 0
            assert pool.pool_unclosed_leases == 0
        finally:
            pool.close()

    def test_nemochonk_score_profile_empty_and_split_row_paged(self):
        """NemochonkModel score_profile works on empty and populated split-row
        PagedNemochonkAttnCache without raising or triggering slab gathers."""
        from gmlx.gen import prefill_decay
        from gmlx.models.nemochonk import model as nm

        nm.ensure_registered()
        mx.random.seed(23)
        args = nm.ModelArgs(
            model_type="nemochonk",
            vocab_size=64,
            hidden_size=64,
            intermediate_size=64,
            num_hidden_layers=2,
            num_attention_heads=4,
            num_key_value_heads=2,
            head_dim=128,
            v_head_dim=128,
            rms_norm_eps=1e-5,
            rope_theta=10000.0,
            max_position_embeddings=512,
            indexer_n_heads=4,
            indexer_head_dim=128,
            indexer_top_k=512,
            layer_types=["attention", "attention"],
        )
        m = nm.Model(args)
        dt = mx.float16 if mx.default_device() == mx.gpu else mx.float32
        m.set_dtype(dt)
        mx.eval(m.parameters())
        m.eval()

        pool = build_page_pool_for_model(
            m, env={"GMLX_KV_PAGED": "latent"}, context_length=512
        )
        assert pool is not None
        _configure_pool_geometry(pool, 1)
        try:
            pc = make_prompt_cache(m, kv_pool=pool)
            assert isinstance(pc[0], PagedNemochonkAttnCache)
            # Empty cache: _kb/_vb/_ib return None without raising.
            assert pc[0]._kb is None
            assert pc[0]._vb is None
            assert pc[0]._ib is None
            g_before = pool.pool_gathers
            prof_empty = prefill_decay.resolve_score_profile(m, pc)
            assert pool.pool_gathers == g_before
            if mx.default_device() == mx.gpu:
                assert prof_empty is not None

            # Populated split-row cache: score_profile inspects layer_streams with 0 gathers.
            prompt = [(i * 5 + 1) % 60 + 1 for i in range(136)]
            mx.eval(m(mx.array([prompt], dtype=mx.int32), cache=pc))
            assert not pc[0].lease.single_run
            g_after = pool.pool_gathers
            prof_pop = prefill_decay.resolve_score_profile(m, pc)
            assert pool.pool_gathers == g_after
            if mx.default_device() == mx.gpu:
                assert prof_pop is not None

            release_prompt_cache(pc)
            assert pool.pool_unclosed_leases == 0
        finally:
            pool.close()

    def test_disk_layer_major_blocks_one_stream_width0_v_restore(self, tmp_path):
        """DiskBlockStore.save_layer_major_blocks writes 1-stream width-0 V with
        shape (1, H, L, 0) so dense KVCache restores and appends cleanly."""
        pool = PagePool(
            num_layers=1,
            page_size=128,
            context_length=512,
            budget_bytes=32 << 20,
            allow_latent=True,
        )
        disk = _apc.DiskBlockStore(str(tmp_path / "one_stream_disk"))
        try:
            lease = pool.create_lease()
            c = PagedKVCache.create(pool, lease, 0)
            k = mx.random.normal((1, 1, 16, 32)).astype(mx.float16)
            v = mx.zeros((1, 1, 16, 0), dtype=mx.float16)
            mx.eval(k, v)
            c.update_and_fetch(k, v)
            sp = pool.capture_span(lease, 16, retire=False, holder_refs=1)
            assert sp is not None
            blk_hash = _apc._hash_tokens(_apc.SEED_PARENT_HASH, tuple(range(16)), 0)
            disk_blk = _apc._DiskLayerMajorBlock(
                block_hash=int(blk_hash),
                parent_hash=int(_apc.SEED_PARENT_HASH),
                extra_hash=0,
                token_ids=tuple(range(16)),
                source_block_idx=0,
            )
            disk.save_layer_major_blocks(
                [disk_blk], [], [], 16, paged=True, page_span=sp, layer_indices=[0]
            )
            disk.flush()
            loaded = disk.load_layer_major_prefix(
                [int(blk_hash)], preserve_capacity=False
            )
            assert loaded is not None
            lk, lv, _ = loaded
            assert lk[0].shape == (1, 1, 16, 32)
            assert lv[0].shape == (1, 1, 16, 0)
            # Restoring into a dense KVCache and appending 1-stream width-0 V succeeds.
            dc = KVCache()
            dc.state = (lk[0], lv[0])
            k_next = mx.random.normal((1, 1, 4, 32)).astype(mx.float16)
            v_next = mx.zeros((1, 1, 4, 0), dtype=mx.float16)
            mx.eval(k_next, v_next)
            ok, ov = dc.update_and_fetch(k_next, v_next)
            assert ok.shape == (1, 1, 20, 32)
            assert ov.shape == (1, 1, 20, 0)
            assert _max_abs_diff(ok, mx.concatenate([k, k_next], axis=2)) == 0.0
            sp.release()
            release_prompt_cache([c])
            assert pool.pool_unclosed_leases == 0
        finally:
            disk.close()
            pool.close()

    def test_exact_retirement_and_lazy_extract_cachelist_and_row_batches(
        self, monkeypatch
    ):
        """retirement_store(mode='exact') and extract_prompt_cache_from_batch(lazy=True)
        preserve zero-copy paged retirement on all-CacheList stacks (glm5_next),
        RowBatchCache stacks (minimax_m3, hy_v4), and batched deepseek_v41."""
        from gmlx.cache.apc_pooling import install_pooling_apc_support
        from gmlx.cache.snapshot import retirement_store
        from tests.cluster import tiny_families as tf

        pin_apc_arms(monkeypatch)
        monkeypatch.setattr(_apc, "_kq_pooling_apc", False, raising=False)
        install_pooling_apc_support()

        # 1. Single-row all-CacheList (glm5_next).
        g5 = tf.build("glm5_next")
        p_g5 = build_page_pool_for_model(
            g5, env={"GMLX_KV_PAGED": "latent"}, context_length=512
        )
        assert p_g5 is not None
        mgr_g5 = GmlxAPCManager(num_blocks=32, block_size=16)
        mgr_g5.memory_reserve_bytes = 0
        mgr_g5._exact_cache_max = 4
        mgr_g5.kv_pool = p_g5
        try:
            toks = list(range(1, 21))
            c_g5 = make_prompt_cache(g5, kv_pool=p_g5)
            mx.eval(g5(mx.array([toks], dtype=mx.int32), cache=c_g5))
            ret_n = retirement_store(mgr_g5, "exact", toks, c_g5, row=0)
            assert ret_n == len(toks)
            assert len(mgr_g5._exact_cache) == 1
            ent = next(iter(mgr_g5._exact_cache.values()))
            leaves = [
                sub
                for item in ent.prompt_cache
                for sub in (item.caches if isinstance(item, CacheList) else (item,))
            ]
            assert any(isinstance(x, LayerPageSpan) for x in leaves)
            release_prompt_cache(c_g5)
            mgr_g5.clear()
            for pp in iter_pools(p_g5):
                assert pp.pool_unclosed_leases == 0
        finally:
            p_g5.close()

        # 2. Batched RowBatchCache (minimax_m3 and hy_v4) + batched CacheList (deepseek_v41).
        for fam in ("minimax_m3", "hy_v4", "deepseek_v41"):
            m = tf.build(fam)
            p = build_page_pool_for_model(
                m, env={"GMLX_KV_PAGED": "latent"}, context_length=512
            )
            assert p is not None
            mgr = GmlxAPCManager(num_blocks=32, block_size=16)
            mgr.memory_reserve_bytes = 0
            mgr._exact_cache_max = 4
            mgr.kv_pool = p
            try:
                t0 = list(range(1, 17))
                t1 = list(range(2, 18))
                c0 = make_prompt_cache(m, kv_pool=p)
                c1 = make_prompt_cache(m, kv_pool=p)
                mx.eval(m(mx.array([t0], dtype=mx.int32), cache=c0))
                mx.eval(m(mx.array([t1], dtype=mx.int32), cache=c1))
                cb = _ar._extend_cache(c0, c1)
                # Lazy batch extraction borrows paged row views (including nested CacheList).
                lazy_row = _apc.extract_prompt_cache_from_batch(cb, 0, lazy=True)
                assert lazy_row is not None
                lazy_leaves = [
                    sub
                    for item in lazy_row
                    for sub in (
                        item.caches if isinstance(item, CacheList) else (item,)
                    )
                ]
                assert any(getattr(x, "is_active_paged", False) for x in lazy_leaves), fam

                if fam in ("minimax_m3", "hy_v4"):
                    ret_n = retirement_store(mgr, "exact", t0, cb, row=0)
                    assert ret_n == len(t0), fam
                    ent = next(iter(mgr._exact_cache.values()))
                    ent_leaves = [
                        sub
                        for item in ent.prompt_cache
                        for sub in (
                            item.caches if isinstance(item, CacheList) else (item,)
                        )
                    ]
                    assert any(isinstance(x, LayerPageSpan) for x in ent_leaves), fam
                release_prompt_cache(cb)
                mgr.clear()
                for pp in iter_pools(p):
                    assert pp.pool_unclosed_leases == 0
            finally:
                p.close()

    def test_qsa_ckpt_replay_stands_in_with_disk(self, tmp_path, monkeypatch):
        """ckpt_replay_stands_in promotes a paged QSA replay record to boundary
        and persists its disk skeleton cleanly."""
        from gmlx.cache.apc_pooling import install_pooling_apc_support
        from gmlx.cache.apc_qsa import install_qsa_apc_support
        from gmlx.cache.snapshot import ckpt_replay_stands_in

        pin_apc_arms(monkeypatch)
        monkeypatch.setattr(_apc, "_kq_pooling_apc", False, raising=False)
        monkeypatch.setattr(_apc, "_kq_qsa_apc", False, raising=False)
        install_pooling_apc_support()
        install_qsa_apc_support()

        model, _ = _build_tiny_qwen4(head_dim=32, indexer_budget=16, ratio=4)
        pool = build_page_pool_for_model(
            model, env={"GMLX_KV_PAGED": "qsa"}, context_length=512
        )
        assert pool is not None
        disk_q = _apc.DiskBlockStore(str(tmp_path / "qsa_replay_disk"))
        mgr = GmlxAPCManager(num_blocks=64, block_size=16, disk=disk_q)
        mgr.memory_reserve_bytes = 0
        mgr._disk_min_free_ram_bytes = 0
        mgr._exact_cache_max = 4
        mgr.kv_pool = pool
        try:
            prompt = [(i * 5 + 3) % 60 + 1 for i in range(25)]
            c = make_prompt_cache(model, kv_pool=pool)
            layout = ckpt_layout(c, block_size=16)
            assert layout is not None
            mx.eval(model(mx.array([prompt[:-1]], dtype=mx.int32), cache=c))
            assert ckpt_store(mgr, prompt[:-1], c, extra_hash=0, kind="replay") == 24
            # Replay at N-1 stands in for p=N and writes disk skeleton.
            assert ckpt_replay_stands_in(mgr, prompt, c, extra_hash=0) is True
            disk_q.flush()
            mgr.clear()
            warm_d, hit_d = ckpt_lookup(mgr, prompt, layout=tuple(layout))
            assert hit_d == 24
            assert warm_d is not None
            assert any(isinstance(x, PagedQSAKVCache) for x in warm_d)
            release_prompt_cache(warm_d)
            release_prompt_cache(c)
            mgr.clear()
            assert pool.pool_unclosed_leases == 0
        finally:
            disk_q.close()
            pool.close()

    def test_restore_cursor_preserves_concurrent_lease_slab_write(self):
        """Rolling back Lease A's cursor never clobbers an intervening slab
        update written by Lease B to a shared extent."""
        pool = PagePool(
            num_layers=1,
            page_size=128,
            context_length=512,
            budget_bytes=32 << 20,
        )
        try:
            # Put both leases in the same extent and force split-row so
            # snapshot_cursor captures ext.slabs[0] and Lease B writes via
            # kv_pool_append / kv_pool_scatter.
            la = pool.create_lease()
            lb = pool.create_lease()
            ca = PagedKVCache.create(pool, la, 0)
            cb = PagedKVCache.create(pool, lb, 0)
            k_init = mx.random.normal((1, 2, 16, 16)).astype(mx.float16)
            v_init = mx.random.normal((1, 2, 16, 16)).astype(mx.float16)
            mx.eval(k_init, v_init)
            ca.update_and_fetch(k_init, v_init)
            cb.update_and_fetch(k_init, v_init)
            assert la.extent_id == lb.extent_id >= 0
            eid = la.extent_id
            # Mark both split-row so snapshot_cursor captures layer slabs and
            # appends route through update_layer_slabs.
            la.single_run = False
            lb.single_run = False

            snap_a = ca.snapshot_cursor()
            k_b = mx.random.normal((1, 2, 8, 16)).astype(mx.float16)
            v_b = mx.random.normal((1, 2, 8, 16)).astype(mx.float16)
            mx.eval(k_b, v_b)
            cb.update_and_fetch(k_b, v_b)
            slab_after_b = pool._extents[eid].slabs[0]

            ca.restore_cursor(snap_a)
            assert pool._extents[eid].slabs[0] is slab_after_b
            gb_k, gb_v = cb.keys, cb.values
            mx.eval(gb_k, gb_v)
            assert _max_abs_diff(gb_k, mx.concatenate([k_init, k_b], axis=2)) == 0.0
            assert _max_abs_diff(gb_v, mx.concatenate([v_init, v_b], axis=2)) == 0.0
            release_prompt_cache([ca, cb])
            assert pool.pool_unclosed_leases == 0
        finally:
            pool.close()
