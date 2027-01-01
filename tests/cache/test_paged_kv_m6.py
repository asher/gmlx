"""Tests for MLA latent, indexer, and QSA 5-stream paged KV caches
(`GMLX_KV_PAGED=latent`, `qsa`, `all`)."""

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
    _entry_has_active_paged,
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
            assert _entry_has_active_paged(pc0), family
            assert _entry_has_active_paged(pc1), family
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
            else:
                assert _entry_has_active_paged(pc_b), family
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
            if family not in ("deepseek_v3", "kimi_k3"):
                assert _entry_has_active_paged(pc_b), family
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
        # through qsa_batch_sparse_select_pool + qsa_batch_sparse_attend_pool,
        # including a second unaligned step (offset % ratio != 0).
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
        ref_sp2 = model_sp(mx.array([[5, 9], [6, 10]], dtype=mx.int32), cache=dc_sb)
        mx.eval(ref_sp2)

        sp_counts = {
            "qsa_batch_sparse_select_pool": 0,
            "qsa_batch_sparse_attend_pool": 0,
        }
        orig_sel = getattr(kq, "qsa_batch_sparse_select_pool", None)
        orig_att = getattr(kq, "qsa_batch_sparse_attend_pool", None)
        if orig_sel is not None and orig_att is not None:
            def _wrap_sel(*args, _orig=orig_sel, **kwargs):
                sp_counts["qsa_batch_sparse_select_pool"] += 1
                return _orig(*args, **kwargs)

            def _wrap_att(*args, _orig=orig_att, **kwargs):
                sp_counts["qsa_batch_sparse_attend_pool"] += 1
                return _orig(*args, **kwargs)

            monkeypatch.setattr(kq, "qsa_batch_sparse_select_pool", _wrap_sel)
            monkeypatch.setattr(kq, "qsa_batch_sparse_attend_pool", _wrap_att)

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
            # Step 2 starts at unaligned offsets 2058 and 2062 (% 4 == 2).
            got_sp2 = model_sp(mx.array([[5, 9], [6, 10]], dtype=mx.int32), cache=pc_sb)
            mx.eval(got_sp2)
            assert _max_abs_diff(got_sp2, ref_sp2) < 5e-2
            if mx.default_device() == mx.gpu:
                assert orig_sel is not None and orig_att is not None
                assert sp_counts["qsa_batch_sparse_select_pool"] >= 2
                assert sp_counts["qsa_batch_sparse_attend_pool"] >= 2
            release_prompt_cache(pc_sb)
            assert pool_sp.pool_unclosed_leases == 0
        finally:
            pool_sp.close()

    @pytest.mark.skipif(
        not (
            mx.default_device().type == mx.DeviceType.gpu
            and hasattr(kq, "fused_bind")
            and _real_apple_gpu()
        ),
        reason="needs GPU default device, direct graph replay, and a real Apple GPU",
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
            mx.array([[17]], dtype=mx.int32),
            mx.array([[18]], dtype=mx.int32),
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
            assert W.paged_state(qsa_layer.self_attn, qsa_layer_c, 1) is not None
            for idx_s, s in enumerate(steps):
                y, _, _ = model.speculative_verify_hidden(s, c_whl)
                mx.eval(y)
                assert _max_abs_diff(y, ref_outs[idx_s]) < 1e-1, f"step {idx_s}"
            stats = q4.verify_fused_stats(model)
            assert stats["records"] >= 2
            assert stats["replays"] + stats["plain_runs"] >= 2
            recs_m = vars(qsa_layer).get("_verify_fused")
            assert recs_m is not None
            whole_recs = [
                v
                for k, v in recs_m[1].items()
                if isinstance(k, tuple)
                and k[0] == "whole-paged"
                and isinstance(v, tuple)
                and v[2] == "whole"
            ]
            assert whole_recs
            assert any(int(v[-1][0]) >= 2 for v in whole_recs)
            p_whl.drain()
            release_prompt_cache(c_whl)
            assert p_whl.pool_unclosed_leases == 0
        finally:
            p_whl.close()
            kq.env_cache(False)

        # Child process isolates KQ_FUSED_DIRECT_ANY=1 so direct Metal replay
        # is verified without mutating kq's process-wide env cache.
        import os
        import subprocess
        import sys

        child_code = """
import mlx.core as mx
import mlx_kquant as kq
from gmlx.cache.kv_cache import make_prompt_cache, release_prompt_cache
from gmlx.cache.page_pool import PagePool
from gmlx.cache.paged_qsa import PagedQSAKVCache
from gmlx.models.qwen4_exp import model as q4
from gmlx.models.qwen4_exp.mtp import Qwen4ExpSpecLM

q4._VERIFY_BLOCKED = False
q4._VERIFY_FUSED = True
q4._VERIFY_FUSED_QSA = True
q4._FUSED_WHOLE = True
q4._FUSED_LIMITS = (4096, 256 << 20)
kq.env_cache(True)
mx.random.seed(11)
args = q4.ModelArgs(
    hidden_size=64,
    num_hidden_layers=2,
    num_attention_heads=4,
    num_key_value_heads=1,
    head_dim=256,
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
    layer_types=["linear_attention", "full_attention"],
    compress_ratios=[0, 4],
    indexer_n_heads=4,
    indexer_head_dim=128,
    indexer_budget=2048,
    mrope_section=[22, 22, 22],
)
model = Qwen4ExpSpecLM(args)
model.set_dtype(mx.bfloat16)
mx.eval(model.parameters())
q4.prepare_runtime(model)
model.eval()
p = PagePool(
    num_layers=1,
    page_size=256,
    context_length=4096,
    budget_bytes=256 << 20,
    pool_kind="qsa",
)
p.extent_schedule = lambda: [16] * 16
try:
    c = make_prompt_cache(model, kv_pool=p)
    prompt = [(i * 13 + 5) % 60 + 1 for i in range(2056)]
    for start in range(0, len(prompt), 512):
        mx.eval(model(mx.array([prompt[start : start + 512]], dtype=mx.int32), cache=c).logits)
    qc = next(x for x in c if isinstance(x, PagedQSAKVCache))
    ql = next(m for m in model.layers if not m.is_linear)
    qc.ensure_blocks_finished(qc.offset // 4, ql.self_attn.indexer.finish_blocks)
    for s in (
        mx.array([[1, 2, 3, 4]], dtype=mx.int32),
        mx.array([[5, 6, 7, 8]], dtype=mx.int32),
        mx.array([[9, 10, 11, 12]], dtype=mx.int32),
        mx.array([[13, 14, 15, 16]], dtype=mx.int32),
        mx.array([[17, 18, 19, 20]], dtype=mx.int32),
        mx.array([[21, 22, 23, 24]], dtype=mx.int32),
    ):
        y, _, _ = model.speculative_verify_hidden(s, c)
        mx.eval(y)
    stats = q4.verify_fused_stats(model)
    assert stats["records"] > 0, stats
    assert stats["direct"] >= 1, stats
    assert stats["replays"] >= 2, stats
    p.drain()
    release_prompt_cache(c)
    assert p.pool_unclosed_leases == 0
finally:
    p.close()
    kq.env_cache(False)
"""
        env = dict(os.environ)
        env["KQ_FUSED_DIRECT_ANY"] = "1"
        proc = subprocess.run(
            [sys.executable, "-c", child_code],
            env=env,
            capture_output=True,
            text=True,
            check=False,
        )
        assert proc.returncode == 0, f"stdout={proc.stdout}\nstderr={proc.stderr}"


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
            rec_b = mgr.reclaimable_bytes()
            assert 0 < rec_b < 2 * p_d4.pool_bytes() + 65536
            warm, matched = mgr.lookup_exact_cache(prompt + [6])
            assert matched == len(prompt)
            assert warm is not None
            flat_w = [
                sub
                for item in warm
                for sub in (item.caches if isinstance(item, CacheList) else (item,))
            ]
            assert any(getattr(x, "is_paged", False) for x in flat_w)

            # L0 SpecPrefixCache store at the 18-token prompt before advancing c.
            l0 = SpecPrefixCache(max_entries=2, min_prefix=4)
            l0.store(mx.array([prompt], dtype=mx.int32), c, mx.zeros((1, 1, 32)))
            y_ref = d4(mx.array([[6]], dtype=mx.int32), cache=c)[:, -1, :]
            y_wrm = d4(mx.array([[6]], dtype=mx.int32), cache=warm)[:, -1, :]
            mx.eval(y_ref, y_wrm)
            assert _max_abs_diff(y_ref, y_wrm) < 2e-2

            # L0 SpecPrefixCache round-trip (paged -> paged and paged -> dense).
            c_l0_p = make_prompt_cache(d4, kv_pool=p_d4)
            hit_p = l0.lookup(mx.array([prompt + [6]], dtype=mx.int32), pin=True)
            assert hit_p is not None and hit_p[0] == len(prompt)
            try:
                l0.restore(hit_p[1], c_l0_p)
            finally:
                hit_p[1].unpin()
            flat_l0_p = [
                sub
                for item in c_l0_p
                for sub in (item.caches if isinstance(item, CacheList) else (item,))
            ]
            assert any(
                getattr(x, "is_active_paged", False) and int(x.offset) == len(prompt)
                for x in flat_l0_p
            )
            c_l0_d = make_prompt_cache(d4)
            hit_d = l0.lookup(mx.array([prompt + [6]], dtype=mx.int32), pin=True)
            assert hit_d is not None and hit_d[0] == len(prompt)
            try:
                l0.restore(hit_d[1], c_l0_d)
            finally:
                hit_d[1].unpin()
            flat_l0_d = [
                sub
                for item in c_l0_d
                for sub in (item.caches if isinstance(item, CacheList) else (item,))
            ]
            assert not any(getattr(x, "is_paged", False) for x in flat_l0_d)
            assert any(
                isinstance(x, (KVCache, RotatingKVCache))
                and int(x.offset) == len(prompt)
                for x in flat_l0_d
            )
            y_l0_p = d4(mx.array([[6]], dtype=mx.int32), cache=c_l0_p)[:, -1, :]
            y_l0_d = d4(mx.array([[6]], dtype=mx.int32), cache=c_l0_d)[:, -1, :]
            mx.eval(y_l0_p, y_l0_d)
            assert _max_abs_diff(y_ref, y_l0_p) < 2e-2
            assert _max_abs_diff(y_ref, y_l0_d) < 2e-2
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

        # Tiny fp32 hy_v4_flash uses index_topk=2, index_kpool=2 -> prompts of
        # 18/16 tokens exercise the sparse batch_step path (the half-precision
        # width-512 gather_rows_layer + sdpa_sparse_decode_pool path is tested
        # separately on GPU).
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
            assert _entry_has_active_paged(pc_b)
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
            pf.update_and_fetch(
                mx.random.normal((1, 1, 20, 32)).astype(mx.float16),
                mx.zeros((1, 0, 20, 0), dtype=mx.float16),
            )
            assert _adapters.resolve_capability(pf) == _adapters.Capability.CHECKPOINT
            assert _adapters.apc_block_eligible(pf) is False
            mgr = GmlxAPCManager(num_blocks=16, block_size=16)
            assert mgr.store_paged_kv_blocks([1] * 20, [pf]) == []
            assert _apc.harvest_blocks_from_batch_cache(mgr, [pf], [1] * 20) == []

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

        model, _ = _build_tiny_qwen4(
            head_dim=32, indexer_head_dim=16, indexer_budget=16, ratio=4
        )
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
        pool.extent_schedule = lambda: [16] * 16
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

    def test_wrap_batch_prompt_cache_qsa_cold_b2_and_exception_cleanup(self):
        """Cold B=2 BatchQSAKVCache wraps into PagedBatchQSAKVCache via
        wrap_batch_prompt_cache without AttributeError on .ratio, matches
        dense forward parity, and releases leases if wrapping fails."""
        model, _ = _build_tiny_qwen4(num_layers=2, indexer_budget=16)
        pool = build_page_pool_for_model(
            model, env={"GMLX_KV_PAGED": "qsa"}, context_length=512
        )
        assert pool is not None
        try:
            # Cold B=2 batch via production helper (_ar._make_cache).
            batch_c = _ar._make_cache(model, [0, 0], kv_pool=pool)
            assert any(isinstance(c, PagedBatchQSAKVCache) for c in batch_c)
            ref_c = _ar._make_cache(model, [0, 0])

            mx.random.seed(19)
            p_ids = mx.array(
                [
                    [(i * 3 + 1) % 60 + 1 for i in range(12)],
                    [(i * 5 + 2) % 60 + 1 for i in range(12)],
                ],
                dtype=mx.int32,
            )
            out_p = model(p_ids, cache=batch_c)[:, -1, :]
            out_d = model(p_ids, cache=ref_c)[:, -1, :]
            mx.eval(out_p, out_d)
            assert _max_abs_diff(out_p, out_d) < 2e-2

            step = mx.array([[7], [11]], dtype=mx.int32)
            out_p2 = model(step, cache=batch_c)[:, -1, :]
            out_d2 = model(step, cache=ref_c)[:, -1, :]
            mx.eval(out_p2, out_d2)
            assert _max_abs_diff(out_p2, out_d2) < 2e-2

            release_prompt_cache(batch_c)
            assert pool.pool_unclosed_leases == 0

            # Exception during wrap_batch_prompt_cache releases all leases.
            bad_rows = [QSAKVCache(4), QSAKVCache(4)]
            bad_batch = [
                BatchQSAKVCache(bad_rows),
                BatchQSAKVCache([QSAKVCache(4), QSAKVCache(4)]),
            ]
            orig_create = PagedQSAKVCache.create
            calls = [0]

            def _boom(*args, **kwargs):
                calls[0] += 1
                if calls[0] == 3:
                    raise RuntimeError("injected wrap failure")
                return orig_create(*args, **kwargs)

            PagedQSAKVCache.create = classmethod(
                lambda cls, *a, **kw: _boom(*a, **kw)
            )
            try:
                with pytest.raises(RuntimeError, match="injected wrap failure"):
                    pool.wrap_batch_prompt_cache(bad_batch, [0, 0], model=model)
            finally:
                PagedQSAKVCache.create = orig_create
            assert pool.pool_unclosed_leases == 0
        finally:
            pool.close()

    def test_drop_empty_extents_reuse_does_not_corrupt_on_restore_cursor(self):
        """Dropping an empty extent and allocating a new extent in the same
        slot invalidates slab rollback history so restore_cursor on another
        lease never replaces the new extent's slab with the dropped one."""
        pool = PagePool(
            num_layers=1,
            page_size=128,
            context_length=128,
            budget_bytes=32 << 20,
        )
        try:
            # Force 1-page extents via _configure_pool_geometry so Lease A sits
            # strictly on extent 0 and Lease C sits strictly on extent 1.
            _configure_pool_geometry(pool, 1)
            la = pool.create_lease()
            lc = pool.create_lease()
            ca = PagedKVCache.create(pool, la, 0)
            cc = PagedKVCache.create(pool, lc, 0)
            k_a = mx.random.normal((1, 2, 16, 16)).astype(mx.float16)
            v_a = mx.random.normal((1, 2, 16, 16)).astype(mx.float16)
            k_c = mx.random.normal((1, 2, 16, 16)).astype(mx.float16)
            v_c = mx.random.normal((1, 2, 16, 16)).astype(mx.float16)
            mx.eval(k_a, v_a, k_c, v_c)
            ca.update_and_fetch(k_a, v_a)
            cc.update_and_fetch(k_c, v_c)
            assert not ca._dense_fallback and not cc._dense_fallback
            assert la.extent_id == 0
            assert lc.extent_id == 1

            la.single_run = False
            snap_a = ca.snapshot_cursor()

            # Drop extent 1 after releasing Lease C.
            cc.release()
            pool.drain()
            assert pool.drop_empty_extents() > 0
            assert pool._extents[1] is None

            # Reallocate extent 1 with a different page count and write via
            # single-run kv_append_strided (note_slab_write).
            pool.extent_schedule = lambda: [2] * 16
            pool._headroom_fn = lambda: max(1, int(pool.bytes_per_page) * 4)
            ld = pool.create_lease()
            cd = PagedKVCache.create(pool, ld, 0)
            k_d = mx.random.normal((1, 2, 20, 16)).astype(mx.float16)
            v_d = mx.random.normal((1, 2, 20, 16)).astype(mx.float16)
            mx.eval(k_d, v_d)
            cd.update_and_fetch(k_d, v_d)
            assert ld.extent_id == 1
            slab_d = pool._extents[1].slabs[0]
            assert slab_d is not None

            ca.restore_cursor(snap_a)
            assert pool._extents[1].slabs[0] is slab_d
            dk, dv = cd.keys, cd.values
            mx.eval(dk, dv)
            assert _max_abs_diff(dk, k_d) == 0.0
            assert _max_abs_diff(dv, v_d) == 0.0
            release_prompt_cache([ca, cd])
            assert pool.pool_unclosed_leases == 0
        finally:
            pool.close()

    def test_restore_cursor_single_run_interleaving_and_preexisting_deps(self):
        """restore_layer_slabs respects intervening single-run note_slab_write
        entries, restores pre-existing foreign _last_write_deps popped by
        update_layer_slabs, and keys slab tracking by monotonic _holder_key."""
        pool = PagePool(
            num_layers=1,
            page_size=128,
            context_length=512,
            budget_bytes=32 << 20,
        )
        pool.extent_schedule = lambda: [16] * 16
        try:
            # Case A: intervening single-run write by Lease D after snap_a.
            la = pool.create_lease()
            ld = pool.create_lease()
            assert la._holder_key < 0 and ld._holder_key < 0
            assert la._holder_key != ld._holder_key
            ca = PagedKVCache.create(pool, la, 0)
            cd = PagedKVCache.create(pool, ld, 0)
            k0 = mx.random.normal((1, 2, 16, 16)).astype(mx.float16)
            v0 = mx.random.normal((1, 2, 16, 16)).astype(mx.float16)
            mx.eval(k0, v0)
            ca.update_and_fetch(k0, v0)
            cd.update_and_fetch(k0, v0)
            assert la.extent_id == ld.extent_id >= 0
            eid = la.extent_id
            la.single_run = False
            assert ld.single_run is True

            snap_a = ca.snapshot_cursor()
            k_d = mx.random.normal((1, 2, 8, 16)).astype(mx.float16)
            v_d = mx.random.normal((1, 2, 8, 16)).astype(mx.float16)
            k_a = mx.random.normal((1, 2, 8, 16)).astype(mx.float16)
            v_a = mx.random.normal((1, 2, 8, 16)).astype(mx.float16)
            mx.eval(k_d, v_d, k_a, v_a)
            # Single-run Lease D writes (note_slab_write), then split-row Lease A
            # writes (update_layer_slabs pops _last_write_deps).
            cd.update_and_fetch(k_d, v_d)
            ca.update_and_fetch(k_a, v_a)
            slab_after = pool._extents[eid].slabs[0]
            ca.restore_cursor(snap_a)
            assert pool._extents[eid].slabs[0] is slab_after
            gd_k, gd_v = cd.keys, cd.values
            mx.eval(gd_k, gd_v)
            assert _max_abs_diff(gd_k, mx.concatenate([k0, k_d], axis=2)) == 0.0
            assert _max_abs_diff(gd_v, mx.concatenate([v0, v_d], axis=2)) == 0.0

            # Case B: pre-existing single-run dep on Lease D BEFORE snap_a is
            # restored into _last_write_deps when Lease A rolls back its own write.
            k_d2 = mx.random.normal((1, 2, 4, 16)).astype(mx.float16)
            v_d2 = mx.random.normal((1, 2, 4, 16)).astype(mx.float16)
            mx.eval(k_d2, v_d2)
            cd.update_and_fetch(k_d2, v_d2)
            assert ld._holder_key in pool._last_write_deps.get((0, eid), {})
            dep_d2 = pool._last_write_deps[(0, eid)][ld._holder_key]

            slab_before = pool._extents[eid].slabs[0]
            snap_a2 = ca.snapshot_cursor()
            ca.update_and_fetch(k_a, v_a)
            assert (0, eid) not in pool._last_write_deps
            ca.restore_cursor(snap_a2)
            assert pool._extents[eid].slabs[0] is slab_before
            assert pool._last_write_deps.get((0, eid), {}).get(ld._holder_key) is dep_d2

            release_prompt_cache([ca, cd])
            assert pool.pool_unclosed_leases == 0
        finally:
            pool.close()

    def test_msa_exact_disk_save_and_l0_dense_restore_preserve_4d_ik(
        self, tmp_path
    ):
        """Paged MSA exact-tier disk persistence and L0 SpecPrefixCache restore
        into a dense MSAKVCache preserve 4-D ik [1, 1, T, D_idx] without
        crashing or refusing the pool layer."""
        from tests.cluster import tiny_families as tf

        model = tf.build("minimax_m3")
        pool = build_page_pool_for_model(
            model, env={"GMLX_KV_PAGED": "latent"}, context_length=512
        )
        assert pool is not None
        disk = _apc.DiskBlockStore(str(tmp_path / "msa_disk"), max_bytes=32 << 20)
        mgr = GmlxAPCManager(
            num_blocks=64,
            block_size=16,
            disk=disk,
        )
        mgr._disk_min_free_ram_bytes = 0
        mgr.kv_pool = pool
        try:
            prompt = [(i * 5 + 3) % 60 + 1 for i in range(20)]
            next_tok = mx.array([[13]], dtype=mx.int32)
            # Dense reference for 20-token prompt + 1-token continuation.
            ref_c = make_prompt_cache(model)
            mx.eval(model(mx.array([prompt], dtype=mx.int32), cache=ref_c))
            ref_out = model(next_tok, cache=ref_c)[:, -1, :]
            mx.eval(ref_out)

            # 1. Exact-tier paged store -> disk flush -> RAM clear -> restore
            #    into both dense MSAKVCache and paged PagedMSAKVCache.
            pc = make_prompt_cache(model, kv_pool=pool)
            mx.eval(model(mx.array([prompt], dtype=mx.int32), cache=pc))
            # Capture L0 SpecPrefixCache while pc is live (before retirement).
            prompt_arr = mx.array([prompt], dtype=mx.int32)
            l0 = SpecPrefixCache(max_entries=2, min_prefix=8)
            l0.store(prompt_arr, pc, mx.zeros((1, 1, 1)))
            mgr.store_exact_cache(prompt, pc, extra_hash=0)
            disk.flush()

            # Clear RAM exact tier so lookup reloads from disk (query has +1
            # token so max_prefix_tokens covers the full 20-token entry).
            mgr._exact_cache.clear()
            query = prompt + [13]
            warm_disk, hit_len = mgr.lookup_exact_cache(query, extra_hash=0)
            assert hit_len == len(prompt)
            assert warm_disk is not None
            msa_disk = [x for x in warm_disk if isinstance(x, MSAKVCache)]
            assert msa_disk
            assert all(x.ik is not None and x.ik.ndim == 4 for x in msa_disk)

            # Continuing on the disk-restored dense MSAKVCache must match ref.
            out_disk_dense = model(next_tok, cache=warm_disk)[:, -1, :]
            mx.eval(out_disk_dense)
            assert _max_abs_diff(out_disk_dense, ref_out) < 1e-3

            # Reload from disk into fresh PagedMSAKVCache via prefix_cache_restore.
            mgr._exact_cache.clear()
            warm_disk2, hit_len2 = mgr.lookup_exact_cache(query, extra_hash=0)
            assert hit_len2 == len(prompt) and warm_disk2 is not None
            pc_restored = make_prompt_cache(model, kv_pool=pool)
            for dst, src in zip(pc_restored, warm_disk2):
                if hasattr(dst, "prefix_cache_restore") and hasattr(
                    src, "prefix_cache_snapshot"
                ):
                    dst.prefix_cache_restore(src.prefix_cache_snapshot())
            assert not any(
                pool.is_layer_refused(c.layer_idx)
                for c in pc_restored
                if isinstance(c, PagedMSAKVCache)
            )
            out_disk_paged = model(next_tok, cache=pc_restored)[:, -1, :]
            mx.eval(out_disk_paged)
            assert _max_abs_diff(out_disk_paged, ref_out) < 1e-3

            # 2. L0 SpecPrefixCache restore of PagedMSAKVCache span into dense MSAKVCache.
            dense_target = make_prompt_cache(model)
            l0_hit = l0.lookup(mx.array([query], dtype=mx.int32))
            assert l0_hit is not None
            hit_n, l0_entry = l0_hit
            assert hit_n == len(prompt)
            l0.restore(l0_entry, dense_target)
            msa_l0 = [x for x in dense_target if isinstance(x, MSAKVCache)]
            assert msa_l0
            assert all(x.ik is not None and x.ik.ndim == 4 for x in msa_l0)
            out_l0_dense = model(next_tok, cache=dense_target)[:, -1, :]
            mx.eval(out_l0_dense)
            assert _max_abs_diff(out_l0_dense, ref_out) < 1e-3

            release_prompt_cache(pc)
            release_prompt_cache(pc_restored)
            l0.clear()
            mgr.clear()
            for pp in iter_pools(pool):
                assert pp.pool_unclosed_leases == 0
        finally:
            disk.close()
            pool.close()

    def test_prepare_paged_capacity_qsa_shared_stream3_cow_before_no_grow(self):
        """prepare_paged_capacity CoWs shared prefix pages when a warm
        PagedQSAKVCache still has unfinished stream-3 blocks (_n_blocks == 0),
        so ensure_blocks_finished succeeds inside _paged_no_grow."""
        from gmlx.cache.paged_kv import paged_no_grow, prepare_paged_capacity

        pool = PagePool(
            num_layers=1,
            page_size=128,
            context_length=256,
            budget_bytes=32 << 20,
            pool_kind="qsa",
        )
        try:
            l1 = pool.create_lease()
            c1 = PagedQSAKVCache.create(pool, l1, 0, ratio=4)
            mx.random.seed(23)
            k = mx.random.normal((1, 2, 32, 32)).astype(mx.float16)
            v = mx.random.normal((1, 2, 32, 32)).astype(mx.float16)
            ik = mx.random.normal((1, 32, 16)).astype(mx.float16)
            mx.eval(k, v, ik)
            c1.append_qsa(k, v, ik)
            assert c1._n_blocks == 0
            span = pool.capture_span(l1, 32, retire=True)
            assert span is not None
            c1.release()

            # Warm hit on shared span with _n_blocks == 0.
            l2 = pool.create_lease()
            c2 = PagedQSAKVCache.create(pool, l2, 0, ratio=4)
            c2.set_pending_span(span, 32, has_pos=False, n_blocks=0)
            # Admit and prepare for a 4-token verify step before paged_no_grow.
            prepare_paged_capacity([c2], 4)
            assert not pool.would_overwrite_shared(l2, 0, 36)

            def _finish(raw: mx.array, b0: int) -> mx.array:
                del b0
                return raw.reshape(1, -1, 4, raw.shape[-1]).mean(axis=2)

            with paged_no_grow([c2]):
                c2.ensure_blocks_finished(8, _finish)
            assert c2._n_blocks == 8
            c2.release()
            span.release()
            assert pool.pool_unclosed_leases == 0
        finally:
            pool.close()

    def test_ingest_dense_qsa_and_nemochonk_batches_stay_paged_and_cursor_guard(
        self,
    ):
        """Joining dense BatchQSAKVCache or BatchNemochonkAttnCache into live
        paged caches via _extend_cache ingests them into PagePool without
        demoting to dense, and snapshot_cursor rejects mixed dense fallback rows."""
        from tests.cluster import tiny_families as tf

        # 1. Qwen4Exp QSA: live PagedBatchQSAKVCache (and single-row PagedQSAKVCache)
        #    joined with dense BatchQSAKVCache stays paged and matches dense parity.
        q_model, _ = _build_tiny_qwen4(num_layers=2, indexer_budget=16)
        q_pool = build_page_pool_for_model(
            q_model, env={"GMLX_KV_PAGED": "qsa"}, context_length=512
        )
        assert q_pool is not None
        try:
            p0 = [(i * 3 + 1) % 60 + 1 for i in range(10)]
            p1 = [(i * 5 + 2) % 60 + 1 for i in range(12)]
            p2 = [(i * 7 + 4) % 60 + 1 for i in range(14)]
            # Dense reference.
            d0 = make_prompt_cache(q_model)
            d1 = make_prompt_cache(q_model)
            d2 = make_prompt_cache(q_model)
            mx.eval(q_model(mx.array([p0], dtype=mx.int32), cache=d0))
            mx.eval(q_model(mx.array([p1], dtype=mx.int32), cache=d1))
            mx.eval(q_model(mx.array([p2], dtype=mx.int32), cache=d2))
            d_b12 = _ar._extend_cache(d1, d2)
            d_all = _ar._extend_cache(d0, d_b12)
            step3 = mx.array([[5], [9], [14]], dtype=mx.int32)
            ref_q = q_model(step3, cache=d_all)[:, -1, :]
            mx.eval(ref_q)

            # Paged single-row + dense BatchQSAKVCache (2 rows) via _extend_cache.
            pc0 = make_prompt_cache(q_model, kv_pool=q_pool)
            mx.eval(q_model(mx.array([p0], dtype=mx.int32), cache=pc0))
            db1 = make_prompt_cache(q_model)
            db2 = make_prompt_cache(q_model)
            mx.eval(q_model(mx.array([p1], dtype=mx.int32), cache=db1))
            mx.eval(q_model(mx.array([p2], dtype=mx.int32), cache=db2))
            dense_b = _ar._extend_cache(db1, db2)
            assert any(type(c) is BatchQSAKVCache for c in dense_b)

            joined_q = _ar._extend_cache(pc0, dense_b)
            p_qsa = [c for c in joined_q if isinstance(c, PagedBatchQSAKVCache)]
            assert p_qsa
            assert all(c.all_rows_active_paged() for c in p_qsa)
            got_q = q_model(step3, cache=joined_q)[:, -1, :]
            mx.eval(got_q)
            assert _max_abs_diff(got_q, ref_q) < 2e-2

            # Also extend the live B>=2 PagedBatchQSAKVCache with another dense
            # BatchQSAKVCache (covers both single-row and multi-row paged base).
            db3 = make_prompt_cache(q_model)
            db4 = make_prompt_cache(q_model)
            mx.eval(q_model(mx.array([p0], dtype=mx.int32), cache=db3))
            mx.eval(q_model(mx.array([p1], dtype=mx.int32), cache=db4))
            dense_b2 = _ar._extend_cache(db3, db4)
            joined_q = _ar._extend_cache(joined_q, dense_b2)
            p_qsa = [c for c in joined_q if isinstance(c, PagedBatchQSAKVCache)]
            assert p_qsa and len(p_qsa[0].rows) == 5
            assert all(c.all_rows_active_paged() for c in p_qsa)

            # snapshot_cursor must raise TypeError if a row is dense fallback.
            saved_row = p_qsa[0].rows[1]
            p_qsa[0].rows[1] = QSAKVCache(4)
            with pytest.raises(TypeError):
                p_qsa[0].snapshot_cursor()
            p_qsa[0].rows[1] = saved_row
            release_prompt_cache(joined_q)
            assert q_pool.pool_unclosed_leases == 0
        finally:
            q_pool.close()

        # 2. Nemochonk: live PagedBatchNemochonkAttnCache joined with dense
        #    BatchNemochonkAttnCache stays paged and matches dense parity.
        n_model = tf.build("nemochonk")
        n_pool = build_page_pool_for_model(
            n_model, env={"GMLX_KV_PAGED": "latent"}, context_length=512
        )
        assert n_pool is not None
        try:
            p0 = [(i * 3 + 1) % 60 + 1 for i in range(9)]
            p1 = [(i * 5 + 2) % 60 + 1 for i in range(11)]
            p2 = [(i * 7 + 4) % 60 + 1 for i in range(10)]
            d0 = make_prompt_cache(n_model)
            d1 = make_prompt_cache(n_model)
            d2 = make_prompt_cache(n_model)
            mx.eval(n_model(mx.array([p0], dtype=mx.int32), cache=d0))
            mx.eval(n_model(mx.array([p1], dtype=mx.int32), cache=d1))
            mx.eval(n_model(mx.array([p2], dtype=mx.int32), cache=d2))
            d_all = _ar._extend_cache(d0, _ar._extend_cache(d1, d2))
            step3 = mx.array([[4], [8], [12]], dtype=mx.int32)
            ref_n = n_model(step3, cache=d_all)[:, -1, :]
            mx.eval(ref_n)

            pc0 = make_prompt_cache(n_model, kv_pool=n_pool)
            mx.eval(n_model(mx.array([p0], dtype=mx.int32), cache=pc0))
            db1 = make_prompt_cache(n_model)
            db2 = make_prompt_cache(n_model)
            mx.eval(n_model(mx.array([p1], dtype=mx.int32), cache=db1))
            mx.eval(n_model(mx.array([p2], dtype=mx.int32), cache=db2))
            dense_nb = _ar._extend_cache(db1, db2)

            joined_n = _ar._extend_cache(pc0, dense_nb)
            p_nemo = [
                c for c in joined_n if isinstance(c, PagedBatchNemochonkAttnCache)
            ]
            assert p_nemo
            assert all(c.all_rows_active_paged() for c in p_nemo)
            got_n = n_model(step3, cache=joined_n)[:, -1, :]
            mx.eval(got_n)
            assert _max_abs_diff(got_n, ref_n) < 2e-2

            # Also extend the live B>=2 PagedBatchNemochonkAttnCache with
            # another dense BatchNemochonkAttnCache.
            db3 = make_prompt_cache(n_model)
            db4 = make_prompt_cache(n_model)
            mx.eval(n_model(mx.array([p0], dtype=mx.int32), cache=db3))
            mx.eval(n_model(mx.array([p1], dtype=mx.int32), cache=db4))
            dense_nb2 = _ar._extend_cache(db3, db4)
            joined_n = _ar._extend_cache(joined_n, dense_nb2)
            p_nemo = [
                c for c in joined_n if isinstance(c, PagedBatchNemochonkAttnCache)
            ]
            assert p_nemo and len(p_nemo[0].rows) == 5
            assert all(c.all_rows_active_paged() for c in p_nemo)

            # snapshot_cursor must raise TypeError if a row is dense fallback.
            saved_nr = p_nemo[0].rows[1]
            p_nemo[0].rows[1] = NemochonkAttnCache()
            with pytest.raises(TypeError):
                p_nemo[0].snapshot_cursor()
            p_nemo[0].rows[1] = saved_nr
            release_prompt_cache(joined_n)
            for pp in iter_pools(n_pool):
                assert pp.pool_unclosed_leases == 0
        finally:
            n_pool.close()

    def test_paged_kv_view_ik_side_and_deepseek_v41_batch_left_padding_guards(
        self,
    ):
        """PagedKVView(cache, 'ik') reports stream-2 dtype/shape/materialize,
        and deepseek_v41._batch_left_padding declines PagedBatchWindowKVCache
        when right-padding, _row_ends, or partial-window rows are active."""
        from gmlx.cache.paged_kv import PagedBatchWindowKVCache
        from gmlx.cache.paged_sdpa import PagedKVView
        from gmlx.models.deepseek_v41 import model as dsv41

        # 1. PagedKVView("ik") on 3-stream PagedMSAKVCache.
        pool = PagePool(
            num_layers=1,
            page_size=128,
            context_length=256,
            budget_bytes=32 << 20,
            allow_latent=True,
        )
        try:
            lease = pool.create_lease()
            mc = PagedMSAKVCache.create(pool, lease, 0)
            k = mx.random.normal((1, 2, 10, 16)).astype(mx.float16)
            v = mx.random.normal((1, 2, 10, 16)).astype(mx.float16)
            ik = mx.random.normal((1, 1, 10, 8)).astype(mx.bfloat16)
            mx.eval(k, v, ik)
            mc.update_and_fetch_msa(k[:, :, :4, :], v[:, :, :4, :], ik[:, :, :4, :])
            # Split-row view path returns PagedKVView for k, v, and ik.
            lease.single_run = False
            kv_v, vv_v, ik_v = mc.update_and_fetch_msa_views(
                k[:, :, 4:, :], v[:, :, 4:, :], ik[:, :, 4:, :]
            )
            assert isinstance(ik_v, PagedKVView) and ik_v.side == "ik"
            assert ik_v.dtype == mx.bfloat16
            assert ik_v.shape == (1, 1, 10, 8)
            mat_ik = ik_v.materialize()
            mx.eval(mat_ik)
            assert _max_abs_diff(mat_ik, ik) == 0.0
            del kv_v, vv_v
            mc.release()
            assert pool.pool_unclosed_leases == 0
        finally:
            pool.close()

        # 2. deepseek_v41._batch_left_padding guards on PagedBatchWindowKVCache.
        wpool = PagePool(
            num_layers=1,
            page_size=128,
            context_length=256,
            budget_bytes=32 << 20,
            pool_kind="window",
        )
        try:
            l0 = wpool.create_lease(window_size=16)
            l1 = wpool.create_lease(window_size=16)
            r0 = PagedWindowKVCache.create(wpool, l0, 0, max_size=16)
            r1 = PagedWindowKVCache.create(wpool, l1, 0, max_size=16)
            bc = PagedBatchWindowKVCache(wpool, 0, [r0, r1], max_size=16, left_padding=[0, 2])
            k_in = mx.random.normal((2, 2, 6, 16)).astype(mx.float16)
            v_in = mx.random.normal((2, 2, 6, 16)).astype(mx.float16)
            mx.eval(k_in, v_in)
            bc.update_and_fetch(k_in, v_in)
            lp = dsv41._batch_left_padding(bc, 2)
            assert lp is not None and lp.tolist() == [0, 2]

            # _right_padding active -> None.
            bc._right_padding = mx.array([0, 1], dtype=mx.int32)
            assert dsv41._batch_left_padding(bc, 2) is None
            bc._right_padding = None

            # _row_ends active -> None.
            bc._set_row_ends([6, 4])
            assert dsv41._batch_left_padding(bc, 2) is None
            bc._clear_row_ends()

            # Partial-window row (r.size() < r.offset) -> None.
            object.__setattr__(r0, "_offset", 12)
            object.__setattr__(r0, "_valid_start_pos", 6)
            assert r0.size() < r0.offset
            assert dsv41._batch_left_padding(bc, 2) is None

            release_prompt_cache([bc])
            assert wpool.pool_unclosed_leases == 0
        finally:
            wpool.close()

    def test_row_kv_for_fallback_width0_window_dense_fallback(self):
        """_row_kv_for_fallback substitutes tv = tk for a 1-stream width-0 V
        PagedWindowKVCache that fell back to dense RotatingKVCache."""
        from gmlx.cache.paged_sdpa import _row_kv_for_fallback

        pool = PagePool(
            num_layers=1,
            page_size=128,
            context_length=256,
            budget_bytes=32 << 20,
            pool_kind="window",
            allow_latent=True,
        )
        try:
            lease = pool.create_lease(window_size=16)
            wc = PagedWindowKVCache.create(pool, lease, 0, max_size=16)
            k = mx.random.normal((1, 1, 10, 32)).astype(mx.float16)
            v0 = mx.zeros((1, 1, 10, 0), dtype=mx.float16)
            mx.eval(k, v0)
            wc.update_and_fetch(k, v0)
            wc._switch_lease_to_dense()
            assert wc._dense_fallback is True
            tk, tv = _row_kv_for_fallback(wc, q_len=1)
            assert tk.shape == (1, 1, 10, 32)
            assert tv.shape == (1, 1, 10, 32)
            q = mx.random.normal((1, 2, 1, 32)).astype(mx.float16)
            out = mx.fast.scaled_dot_product_attention(q, tk, tv, scale=32**-0.5)
            mx.eval(out)
            assert out.shape == (1, 2, 1, 32)
            wc.release()
            assert pool.pool_unclosed_leases == 0
        finally:
            pool.close()

    def test_hy_v4_dense_fallback_join_and_hy_v4_flash_ingest_flags(self):
        """Joining paged hy_v4 with a _dense_fallback row via _extend_cache
        preserves BatchHyV4KVCache without crashing; joining paged hy_v4_flash
        with dense HyV4FlashKVCache preserves PagedHyV4FlashKVCache and batch
        auxiliary flags."""
        from gmlx.cache.paged_kv import PagedBatchKVCache
        from gmlx.cache.paged_latent import PagedHyV4FlashKVCache
        from tests.cluster import tiny_families as tf

        # 1. hy_v4: paged row + _dense_fallback row joined via _extend_cache.
        m_v4 = tf.build("hy_v4")
        p_v4 = build_page_pool_for_model(
            m_v4, env={"GMLX_KV_PAGED": "latent"}, context_length=512
        )
        assert p_v4 is not None
        try:
            p0 = [(i * 3 + 1) % 60 + 1 for i in range(10)]
            p1 = [(i * 5 + 2) % 60 + 1 for i in range(12)]
            d0 = make_prompt_cache(m_v4)
            d1 = make_prompt_cache(m_v4)
            mx.eval(m_v4(mx.array([p0], dtype=mx.int32), cache=d0))
            mx.eval(m_v4(mx.array([p1], dtype=mx.int32), cache=d1))
            d_b = _ar._extend_cache(d0, d1)
            step = mx.array([[7], [9]], dtype=mx.int32)
            ref = m_v4(step, cache=d_b)[:, -1, :]
            mx.eval(ref)

            c0 = make_prompt_cache(m_v4, kv_pool=p_v4)
            c1 = make_prompt_cache(m_v4, kv_pool=p_v4)
            mx.eval(m_v4(mx.array([p0], dtype=mx.int32), cache=c0))
            mx.eval(m_v4(mx.array([p1], dtype=mx.int32), cache=c1))
            # Force c1 onto dense fallback across all paged leaves.
            for item in c1:
                leaves = item.caches if isinstance(item, CacheList) else (item,)
                for leaf in leaves:
                    if hasattr(leaf, "_switch_lease_to_dense") and not getattr(
                        leaf, "_dense_fallback", False
                    ):
                        leaf._switch_lease_to_dense()

            joined = _ar._extend_cache(c0, c1)
            for item in joined:
                kv_b = item[0] if isinstance(item, CacheList) else item
                assert isinstance(kv_b, BatchHyV4KVCache)
                assert len(kv_b.rows) == 2
            got = m_v4(step, cache=joined)[:, -1, :]
            mx.eval(got)
            assert _max_abs_diff(got, ref) < 2e-2
            release_prompt_cache(joined)
            for pp in iter_pools(p_v4):
                assert pp.pool_unclosed_leases == 0
        finally:
            p_v4.close()

        # 2. hy_v4_flash: paged + dense join preserves PagedHyV4FlashKVCache
        #    and propagates is_paged_hy_v4_flash / preserve_auxiliary_kv_state.
        m_f = tf.build("hy_v4_flash")
        p_f = build_page_pool_for_model(
            m_f, env={"GMLX_KV_PAGED": "latent"}, context_length=512
        )
        assert p_f is not None
        try:
            p0 = [(i * 3 + 1) % 60 + 1 for i in range(10)]
            p1 = [(i * 5 + 2) % 60 + 1 for i in range(12)]
            pc_f = make_prompt_cache(m_f, kv_pool=p_f)
            dc_f = make_prompt_cache(m_f)
            mx.eval(m_f(mx.array([p0], dtype=mx.int32), cache=pc_f))
            mx.eval(m_f(mx.array([p1], dtype=mx.int32), cache=dc_f))
            joined_f = _ar._extend_cache(pc_f, dc_f)
            hvf_batches = []
            for item in joined_f:
                leaves = item.caches if isinstance(item, CacheList) else (item,)
                for leaf in leaves:
                    if isinstance(leaf, PagedBatchKVCache) and not getattr(
                        leaf, "is_paged_window", False
                    ):
                        hvf_batches.append(leaf)
            assert hvf_batches
            for bc in hvf_batches:
                assert getattr(bc, "is_paged_hy_v4_flash", False) is True
                assert getattr(bc, "preserve_auxiliary_kv_state", False) is True
                assert all(isinstance(r, PagedHyV4FlashKVCache) for r in bc.rows)
                assert _adapters.apc_block_eligible([bc]) is False
            release_prompt_cache(joined_f)
            for pp in iter_pools(p_f):
                assert pp.pool_unclosed_leases == 0
        finally:
            p_f.close()

    def test_msa_and_nemochonk_sibling_restore_use_holder_key_and_abort_cleanup(
        self,
    ):
        """restore_dense_msa and restore_dense_nemochonk on sibling layers of a
        shared single-run lease record lease._holder_key (not id(lease)) so
        unretired abort clears _last_write_deps cleanly."""
        # 1. PagedMSAKVCache 2-layer stack.
        pool_m = PagePool(
            num_layers=2,
            page_size=128,
            context_length=256,
            budget_bytes=32 << 20,
            allow_latent=True,
        )
        try:
            lm = pool_m.create_lease()
            m0 = PagedMSAKVCache.create(pool_m, lm, 0)
            m1 = PagedMSAKVCache.create(pool_m, lm, 1)
            k = mx.random.normal((1, 2, 12, 16)).astype(mx.float16)
            v = mx.random.normal((1, 2, 12, 16)).astype(mx.float16)
            ik = mx.random.normal((1, 1, 12, 8)).astype(mx.float16)
            mx.eval(k, v, ik)
            m0.restore_dense_msa(k, v, ik, 12)
            m1.restore_dense_msa(k, v, ik, 12)
            eid = lm.extent_id
            assert eid >= 0
            b1 = pool_m._last_write_deps.get((1, eid), {})
            assert lm._holder_key in b1
            assert id(lm) not in b1
            release_prompt_cache([m0, m1])
            assert pool_m._last_write_deps == {}
            assert pool_m.pool_unclosed_leases == 0
        finally:
            pool_m.close()

        # 2. PagedNemochonkAttnCache 2-layer stack.
        pool_n = PagePool(
            num_layers=2,
            page_size=128,
            context_length=256,
            budget_bytes=32 << 20,
            allow_latent=True,
        )
        try:
            ln = pool_n.create_lease()
            n0 = PagedNemochonkAttnCache.create(pool_n, ln, 0)
            n1 = PagedNemochonkAttnCache.create(pool_n, ln, 1)
            k = mx.random.normal((1, 1, 12, 16)).astype(mx.float16)
            v = mx.random.normal((1, 1, 12, 16)).astype(mx.float16)
            ik = mx.random.normal((1, 12, 8)).astype(mx.float16)
            mx.eval(k, v, ik)
            n0.restore_dense_nemochonk(k, v, ik, 12)
            n1.restore_dense_nemochonk(k, v, ik, 12)
            eid = ln.extent_id
            assert eid >= 0
            b1 = pool_n._last_write_deps.get((1, eid), {})
            assert ln._holder_key in b1
            assert id(ln) not in b1
            release_prompt_cache([n0, n1])
            assert pool_n._last_write_deps == {}
            assert pool_n.pool_unclosed_leases == 0
        finally:
            pool_n.close()

    def test_restore_layer_slabs_skips_aborted_dep_and_keeps_retired_dep(self):
        """restore_layer_slabs never resurrects an aborted foreign lease's
        dropped write dep, while preserving a retired APC span's pending dep."""
        pool = PagePool(
            num_layers=1,
            page_size=128,
            context_length=512,
            budget_bytes=32 << 20,
        )
        pool.extent_schedule = lambda: [16] * 16
        try:
            la = pool.create_lease()
            ld = pool.create_lease()
            le = pool.create_lease()
            ca = PagedKVCache.create(pool, la, 0)
            cd = PagedKVCache.create(pool, ld, 0)
            ce = PagedKVCache.create(pool, le, 0)
            k0 = mx.random.normal((1, 2, 16, 16)).astype(mx.float16)
            v0 = mx.random.normal((1, 2, 16, 16)).astype(mx.float16)
            mx.eval(k0, v0)
            ca.update_and_fetch(k0, v0)
            cd.update_and_fetch(k0, v0)
            ce.update_and_fetch(k0, v0)
            assert la.extent_id == ld.extent_id == le.extent_id >= 0
            eid = la.extent_id
            la.single_run = False

            # Lease D (will abort) and Lease E (will retire) write lazily.
            k1 = mx.random.normal((1, 2, 4, 16)).astype(mx.float16)
            v1 = mx.random.normal((1, 2, 4, 16)).astype(mx.float16)
            mx.eval(k1, v1)
            cd.update_and_fetch(k1, v1)
            ce.update_and_fetch(k1, v1)
            dep_e = pool._last_write_deps[(0, eid)][le._holder_key]

            snap_a = ca.snapshot_cursor()
            # Abort Lease D unretired; retire Lease E into an APC span.
            cd.release()
            assert ld._holder_key not in pool._last_write_deps.get((0, eid), {})
            span_e = pool.capture_span(le, 20, retire=True)
            assert span_e is not None
            ce.release()

            # Lease A writes split-row (popping _last_write_deps), then rolls back.
            ca.update_and_fetch(k1, v1)
            assert (0, eid) not in pool._last_write_deps
            ca.restore_cursor(snap_a)

            bucket = pool._last_write_deps.get((0, eid), {})
            assert ld._holder_key not in bucket
            assert bucket.get(le._holder_key) is dep_e

            ca.release()
            span_e.release()
            assert pool.pool_unclosed_leases == 0
        finally:
            pool.close()

    def test_qsa_bound_session_wait_ds41_records_guard_and_dfly2_split_skip(
        self, monkeypatch
    ):
        """(1) PagePool.drain() waits on noted bound sessions and ignores
        ValueError after bound_session_close; (2) deepseek_v41._whole_layer_plan
        declines PagedBatchWindowKVCache without touching .keys/.values;
        (3) hy_v4_flash dfly2._context skips .keys on split-row paged caches."""
        from gmlx.cache.paged_kv import PagedBatchWindowKVCache
        from gmlx.cache.paged_latent import PagedHyV4FlashKVCache
        from gmlx.models.deepseek_v41 import records as ds41_rec
        from gmlx.models.hy_v4_flash import dfly2 as hvf_dfly2

        # 1. Bound session tracking + closed-session ValueError tolerance.
        pool_b = PagePool(
            num_layers=1,
            page_size=128,
            context_length=256,
            budget_bytes=32 << 20,
            pool_kind="qsa",
        )
        try:
            waited: list[int] = []

            class _FakeKq:
                def bound_wait(self, sid: int) -> None:
                    waited.append(sid)
                    if sid == 999:
                        raise ValueError("bad session")

            monkeypatch.setattr(pool_b, "_kq", _FakeKq())
            pool_b.note_bound_session(101)
            pool_b.note_bound_session(999)
            pool_b.drain()
            assert set(waited) == {101, 999}
            assert not pool_b._bound_sessions
        finally:
            pool_b.close()

        # 2. deepseek_v41._whole_layer_plan declines PagedBatchWindowKVCache
        #    before touching .keys or .values.
        wpool = PagePool(
            num_layers=1,
            page_size=128,
            context_length=256,
            budget_bytes=32 << 20,
            pool_kind="window",
        )
        try:
            l0 = wpool.create_lease(window_size=16)
            l1 = wpool.create_lease(window_size=16)
            r0 = PagedWindowKVCache.create(wpool, l0, 0, max_size=16)
            r1 = PagedWindowKVCache.create(wpool, l1, 0, max_size=16)
            bc = PagedBatchWindowKVCache(wpool, 0, [r0, r1], max_size=16)

            class _SpyWin(PagedBatchWindowKVCache):
                @property
                def keys(self):
                    raise AssertionError("_whole_layer_plan must not touch .keys")

                @property
                def values(self):
                    raise AssertionError("_whole_layer_plan must not touch .values")

            bc.__class__ = _SpyWin
            fake_layer = types.SimpleNamespace(
                attn=types.SimpleNamespace(
                    is_kv_source=False, is_index_source=False
                )
            )
            deps = (
                None,
                None,
                None,
                None,
                RotatingKVCache,
                BatchRotatingKVCache,
                None,
                None,
                None,
                None,
                None,
                None,
                None,
                None,
            )
            plan = ds41_rec._whole_layer_plan(
                0,
                fake_layer,
                None,
                2,
                1,
                mx.bfloat16,
                None,
                0,
                bc,
                None,
                False,
                None,
                None,
                False,
                {},
                deps,
            )
            assert plan is None
            bc.__class__ = PagedBatchWindowKVCache
            release_prompt_cache([bc])
            assert wpool.pool_unclosed_leases == 0
        finally:
            wpool.close()

        # 3. hy_v4_flash dfly2._context skips .keys on split-row paged caches
        #    and calls base.target_rows directly.
        lpool = PagePool(
            num_layers=1,
            page_size=128,
            context_length=512,
            budget_bytes=32 << 20,
            allow_latent=True,
        )
        try:
            lease = lpool.create_lease()
            hc = PagedHyV4FlashKVCache.create(lpool, lease, 0)
            k = mx.random.normal((1, 1, 16, 24)).astype(mx.float16)
            v0 = mx.zeros((1, 1, 16, 0), dtype=mx.float16)
            mx.eval(k, v0)
            hc.update_and_fetch(k, v0)
            lease.single_run = False

            class _SpyHvf(PagedHyV4FlashKVCache):
                @property
                def keys(self):
                    raise AssertionError("dfly2._context must not touch .keys on split row")

            hc.__class__ = _SpyHvf
            called_target = [0]
            orig_target = hvf_dfly2.base.target_rows

            def _spy_target(entry, pos, rank):
                called_target[0] += 1
                return (
                    mx.zeros((1, int(pos.shape[0]), rank), dtype=mx.float16),
                    mx.zeros((1, int(pos.shape[0]), 8), dtype=mx.float16),
                )

            monkeypatch.setattr(hvf_dfly2.base, "target_rows", _spy_target)
            dummy_self = types.SimpleNamespace(
                config=types.SimpleNamespace(
                    text=types.SimpleNamespace(kv_lora_rank=16),
                    kv_layers=[0],
                    index_layers=[0],
                    top_k=4,
                ),
                _kpool=2,
                _entry=lambda _li: hc,
                _picked=lambda _li, _a: mx.array([0, 1], dtype=mx.int32),
                _keys=lambda sel, anchor: hvf_dfly2.HyV4FlashDFly2Drafter._keys(
                    dummy_self, sel, anchor
                ),
            )
            try:
                lat, pe, bias = hvf_dfly2.HyV4FlashDFly2Drafter._context(
                    dummy_self, 0, 16
                )
                assert called_target[0] == 1
                assert lat.shape[-1] == 16 and pe.shape[-1] == 8
                assert bias.dtype == mx.float32
            finally:
                monkeypatch.setattr(hvf_dfly2.base, "target_rows", orig_target)
                hc.__class__ = PagedHyV4FlashKVCache
            hc.release()
            assert lpool.pool_unclosed_leases == 0
        finally:
            lpool.close()

    def test_inplace_lease_reset_rotates_holder_key_without_aliasing_epochs(
        self,
    ):
        """In-place RowLease reset in _release_lease_now rotates _holder_key
        (and _leak_box[6]) so reused leases are neither poisoned by a prior
        abort nor able to pop a prior retired span's _last_write_deps."""
        pool = PagePool(
            num_layers=1,
            page_size=128,
            context_length=512,
            budget_bytes=32 << 20,
        )
        pool.extent_schedule = lambda: [16] * 16
        try:
            la = pool.create_lease()
            ld = pool.create_lease()
            ca = PagedKVCache.create(pool, la, 0)
            cd = PagedKVCache.create(pool, ld, 0)
            k0 = mx.random.normal((1, 2, 16, 16)).astype(mx.float16)
            v0 = mx.random.normal((1, 2, 16, 16)).astype(mx.float16)
            k1 = mx.random.normal((1, 2, 4, 16)).astype(mx.float16)
            v1 = mx.random.normal((1, 2, 4, 16)).astype(mx.float16)
            mx.eval(k0, v0, k1, v1)
            ca.update_and_fetch(k0, v0)
            cd.update_and_fetch(k0, v0)
            old_key = ld._holder_key

            # Case A: unretired in-place reset via restore_dense_kv rotates key.
            cd.restore_dense_kv(k0, v0, 16)
            new_key = ld._holder_key
            assert new_key != old_key
            assert ld._leak_box[6] == new_key
            assert old_key in pool._aborted_lease_keys
            assert new_key not in pool._aborted_lease_keys

            assert la.extent_id == ld.extent_id >= 0
            eid = la.extent_id
            la.single_run = False
            cd.update_and_fetch(k1, v1)
            dep_new = pool._last_write_deps[(0, eid)][new_key]
            snap_a = ca.snapshot_cursor()
            ca.update_and_fetch(k1, v1)
            ca.restore_cursor(snap_a)
            assert pool._last_write_deps.get((0, eid), {}).get(new_key) is dep_new

            # Case B: retired lease reset in place; aborting new epoch leaves
            # the prior retired span's _last_write_deps entry untouched.
            le = pool.create_lease()
            ce = PagedKVCache.create(pool, le, 0)
            ce.update_and_fetch(k0, v0)
            ret_key = le._holder_key
            ret_dep = pool._last_write_deps[(0, le.extent_id)][ret_key]
            span_e = pool.capture_span(le, 16, retire=True)
            assert span_e is not None
            ce.restore_dense_kv(k0, v0, 16)
            assert le._holder_key != ret_key
            ce.release()
            assert (
                pool._last_write_deps.get((0, eid), {}).get(ret_key) is ret_dep
            )

            ca.release()
            cd.release()
            span_e.release()
            assert pool.pool_unclosed_leases == 0
        finally:
            pool.close()

    def test_cross_drain_and_foreign_dep_rollback_never_resurrect_dropped_deps(
        self,
    ):
        """(a) restore_layer_slabs never resurrects an aborted dep across
        pool.drain(); (b) restore_slab_write_dep(None) on Lease B logs a
        sequence step so Lease A's restore_cursor cannot resurrect B's dep."""
        pool = PagePool(
            num_layers=1,
            page_size=128,
            context_length=512,
            budget_bytes=32 << 20,
        )
        pool.extent_schedule = lambda: [16] * 16
        try:
            la = pool.create_lease()
            lb = pool.create_lease()
            ca = PagedKVCache.create(pool, la, 0)
            cb = PagedKVCache.create(pool, lb, 0)
            k0 = mx.random.normal((1, 2, 16, 16)).astype(mx.float16)
            v0 = mx.random.normal((1, 2, 16, 16)).astype(mx.float16)
            k1 = mx.random.normal((1, 2, 4, 16)).astype(mx.float16)
            v1 = mx.random.normal((1, 2, 4, 16)).astype(mx.float16)
            mx.eval(k0, v0, k1, v1)
            ca.update_and_fetch(k0, v0)
            cb.update_and_fetch(k0, v0)
            assert la.extent_id == lb.extent_id >= 0
            eid = la.extent_id
            la.single_run = False

            # Case B (no drain): Lease B rolls back its own single-run dep via
            # restore_slab_write_dep(..., None) after Lease A snapshots.
            cb.update_and_fetch(k1, v1)
            snap_a1 = ca.snapshot_cursor()
            pool.restore_slab_write_dep(0, eid, lb._holder_key, None)
            ca.update_and_fetch(k1, v1)
            ca.restore_cursor(snap_a1)
            assert lb._holder_key not in pool._last_write_deps.get((0, eid), {})

            # Case A (cross-drain): Lease B aborts and pool.drain() clears
            # _last_write_deps and _aborted_lease_keys.
            cb.update_and_fetch(k1, v1)
            b_key = lb._holder_key
            snap_a2 = ca.snapshot_cursor()
            cb.release()
            pool.drain()
            ca.restore_cursor(snap_a2)
            assert b_key not in pool._last_write_deps.get((0, eid), {})

            ca.release()
            assert pool.pool_unclosed_leases == 0
        finally:
            pool.close()

    def test_flush_active_bound_session_before_drain_and_wait(
        self, monkeypatch
    ):
        """PagePool._flush_active_bound_sessions_locked commits an open
        verify_bound.Session before mx.eval and bound_wait in drain()."""
        from gmlx.models.qwen4_exp import verify_bound as vb_mod

        pool = PagePool(
            num_layers=1,
            page_size=128,
            context_length=256,
            budget_bytes=32 << 20,
            pool_kind="qsa",
        )
        try:
            events: list[str] = []

            class _FakeSession:
                sid = 42
                open = True

                def flush(self) -> None:
                    events.append("flush")
                    self.open = False

            fake_s = _FakeSession()

            class _FakeKq:
                def bound_wait(self, sid: int) -> None:
                    events.append(f"wait:{sid}")

            monkeypatch.setattr(vb_mod, "current", lambda: fake_s)
            monkeypatch.setattr(pool, "_kq", _FakeKq())
            pool.note_bound_session(42)
            pool.drain()
            assert events == ["flush", "wait:42"]
        finally:
            pool.close()


class TestPagedLatentRealWidthPoolKernelsGPU:
    """Real-width bfloat16 GPU parity tests that verify each MLA / indexer
    kq.*_pool kernel actually fires (no silent fallback to materialize)."""

    @staticmethod
    def _skip_unless_metal_gpu() -> None:
        if not _real_apple_gpu() or mx.default_device().type != mx.DeviceType.gpu:
            pytest.skip("needs a real Apple GPU")

    def test_hy_v4_flash_real_width_pool_kernels_gpu_parity(self, monkeypatch):
        """Width-512 bfloat16 hy_v4_flash fires sdpa_sparse_prefill_pool,
        sdpa_sparse_decode_pool (_step_raw), and B=2 gather_rows_layer +
        sdpa_sparse_decode_pool (_batch_step) without materializing KV."""
        self._skip_unless_metal_gpu()
        if not (
            hasattr(kq, "sdpa_sparse_prefill_pool")
            and hasattr(kq, "sdpa_sparse_decode_pool")
        ):
            pytest.skip("mlx-kquant lacks hy_v4_flash sparse pool kernels")
        from gmlx.models.hy_v4_flash import model as hvf_m
        from tests.cluster import tiny_families as tf

        cfg = dict(tf.CONFIGS["hy_v4_flash"])
        cfg.update(
            num_hidden_layers=4,
            num_attention_heads=[4, 4, 4, 4],
            kv_lora_rank=512,
            qk_nope_head_dim=64,
            qk_rope_head_dim=64,
            v_head_dim=64,
            index_head_dim=64,
            index_topk=2,
            index_kpool=2,
            first_k_dense_replace=4,
        )
        mx.random.seed(31)
        model, _ = tf.build_model(cfg)
        model.set_dtype(mx.bfloat16)
        tf._fill_zeros(model)
        model.eval()
        mx.eval(model.parameters())

        # Spy on _kq_tail_kernel to confirm pool kernels fire.
        counts = {"prefill_pool": 0, "decode_pool": 0}
        orig_tail = hvf_m._kq_tail_kernel

        def _spy_tail(name: str):
            fn = orig_tail(name)
            if fn is None:
                return None
            if name == "sdpa_sparse_prefill_pool":
                def _wrap_p(*a, **kw):
                    counts["prefill_pool"] += 1
                    return fn(*a, **kw)
                return _wrap_p
            if name == "sdpa_sparse_decode_pool":
                def _wrap_d(*a, **kw):
                    counts["decode_pool"] += 1
                    return fn(*a, **kw)
                return _wrap_d
            return fn

        monkeypatch.setattr(hvf_m, "_kq_tail_kernel", _spy_tail)

        # Prompt > 128 tokens with 1-page (128-tok) extents puts the B=1 row
        # onto 2 extents (single_run=False -> PagedKVView -> *_pool kernels).
        p0 = [(i * 3 + 1) % 60 + 1 for i in range(140)]
        p1 = [(i * 7 + 2) % 60 + 1 for i in range(136)]
        # Dense references: B=1 prefill + decode, then B=2 batch decode.
        dc0 = make_prompt_cache(model)
        dc1 = make_prompt_cache(model)
        ref_pre0 = model(mx.array([p0], dtype=mx.int32), cache=dc0)[:, -1, :]
        ref_dec0 = model(mx.array([[5]], dtype=mx.int32), cache=dc0)[:, -1, :]
        mx.eval(ref_pre0, ref_dec0)
        mx.eval(model(mx.array([p1], dtype=mx.int32), cache=dc1))
        dc_b = _ar._extend_cache(dc0, dc1)
        step_b = mx.array([[9], [13]], dtype=mx.int32)
        ref_b = model(step_b, cache=dc_b)[:, -1, :]
        mx.eval(ref_b)

        pool = build_page_pool_for_model(
            model,
            env={"GMLX_KV_PAGED": "latent", "GMLX_KV_PAGE_SIZE": "128"},
            context_length=512,
        )
        assert pool is not None
        _configure_pool_geometry(pool, 1)
        try:
            pc0 = make_prompt_cache(model, kv_pool=pool)
            pc1 = make_prompt_cache(model, kv_pool=pool)
            got_pre0 = model(mx.array([p0], dtype=mx.int32), cache=pc0)[:, -1, :]
            mx.eval(got_pre0)
            assert counts["prefill_pool"] > 0
            assert _max_abs_diff(got_pre0, ref_pre0) < 5e-2

            dec_before = counts["decode_pool"]
            got_dec0 = model(mx.array([[5]], dtype=mx.int32), cache=pc0)[:, -1, :]
            mx.eval(got_dec0)
            assert counts["decode_pool"] > dec_before
            assert _max_abs_diff(got_dec0, ref_dec0) < 5e-2

            mx.eval(model(mx.array([p1], dtype=mx.int32), cache=pc1))
            pc_b = _ar._extend_cache(pc0, pc1)
            batch_before = counts["decode_pool"]
            got_b = model(step_b, cache=pc_b)[:, -1, :]
            mx.eval(got_b)
            assert counts["decode_pool"] > batch_before
            assert _max_abs_diff(got_b, ref_b) < 5e-2

            release_prompt_cache(pc_b)
            for pp in iter_pools(pool):
                assert pp.pool_unclosed_leases == 0
        finally:
            pool.close()

    def test_hy_v4_real_width_pool_kernels_gpu_parity(self, monkeypatch):
        """Width-512 / index_head_dim=128 / topk=512 bfloat16 hy_v4 fires
        both dsa_indexer_score_decode_pool and sdpa_sparse_decode_pool."""
        self._skip_unless_metal_gpu()
        if not (
            hasattr(kq, "dsa_indexer_score_decode_pool")
            and hasattr(kq, "sdpa_sparse_decode_pool")
        ):
            pytest.skip("mlx-kquant lacks hy_v4 sparse/indexer pool kernels")
        from gmlx.models.hy_v4 import idx_kernels as hv_idx
        from gmlx.models.hy_v4 import model as hv_m
        from tests.cluster import tiny_families as tf

        cfg = dict(tf.CONFIGS["hy_v4"])
        cfg.update(
            num_hidden_layers=1,
            num_attention_heads=4,
            kv_lora_rank=512,
            qk_nope_head_dim=64,
            qk_rope_head_dim=64,
            v_head_dim=64,
            index_n_heads=32,
            index_head_dim=128,
            index_topk=512,
            index_is_full=[1],
            first_k_dense_replace=1,
        )
        mx.random.seed(37)
        model, _ = tf.build_model(cfg)
        model.set_dtype(mx.bfloat16)
        tf._fill_zeros(model)
        model.eval()
        mx.eval(model.parameters())

        counts = {"idx_pool": 0, "sdpa_pool": 0}
        orig_tail = hv_m._kq_tail_kernel

        def _spy_tail(name: str):
            fn = orig_tail(name)
            if fn is not None and name == "sdpa_sparse_decode_pool":
                def _wrap(*a, **kw):
                    counts["sdpa_pool"] += 1
                    return fn(*a, **kw)
                return _wrap
            return fn

        orig_idx_fn = hv_idx._kq.dsa_indexer_score_decode_pool

        def _spy_idx(*a, **kw):
            counts["idx_pool"] += 1
            return orig_idx_fn(*a, **kw)

        monkeypatch.setattr(hv_m, "_kq_tail_kernel", _spy_tail)
        monkeypatch.setattr(hv_idx._kq, "dsa_indexer_score_decode_pool", _spy_idx)

        prompt = [(i * 5 + 3) % 60 + 1 for i in range(520)]
        dc = make_prompt_cache(model)
        mx.eval(model(mx.array([prompt], dtype=mx.int32), cache=dc))
        ref_dec = model(mx.array([[11]], dtype=mx.int32), cache=dc)[:, -1, :]
        mx.eval(ref_dec)

        pool = build_page_pool_for_model(
            model, env={"GMLX_KV_PAGED": "latent"}, context_length=1024
        )
        assert pool is not None
        # 1-page extents (256 tokens) put the 520-token row onto 3 extents
        # (single_run=False -> PagedKVView -> dsa_indexer_score_decode_pool
        # and sdpa_sparse_decode_pool).
        _configure_pool_geometry(pool, 1)
        try:
            pc = make_prompt_cache(model, kv_pool=pool)
            mx.eval(model(mx.array([prompt], dtype=mx.int32), cache=pc))
            got_dec = model(mx.array([[11]], dtype=mx.int32), cache=pc)[:, -1, :]
            mx.eval(got_dec)
            assert counts["idx_pool"] > 0
            assert counts["sdpa_pool"] > 0
            assert _max_abs_diff(got_dec, ref_dec) < 5e-2
            release_prompt_cache(pc)
            for pp in iter_pools(pool):
                assert pp.pool_unclosed_leases == 0
        finally:
            pool.close()

    def test_glm5_next_real_width_indexed_pool_kernel_gpu_parity(
        self, monkeypatch
    ):
        """Width-512 bfloat16 glm5_next fires sdpa_fa_indexed_pool on sparse
        decode and matches dense parity."""
        self._skip_unless_metal_gpu()
        if not hasattr(kq, "sdpa_fa_indexed_pool"):
            pytest.skip("mlx-kquant lacks sdpa_fa_indexed_pool")
        from tests.cluster import tiny_families as tf

        cfg = dict(tf.CONFIGS["glm5_next"])
        cfg.update(
            num_hidden_layers=2,
            layer_types=["linear_attention", "full_attention"],
            num_attention_heads=4,
            kv_lora_rank=512,
            qk_nope_head_dim=64,
            v_head_dim=64,
            index_topk=2,
            index_kpool=2,
            first_k_dense_replace=2,
        )
        mx.random.seed(41)
        model, _ = tf.build_model(cfg)
        model.set_dtype(mx.bfloat16)
        tf._fill_zeros(model)
        model.eval()
        mx.eval(model.parameters())

        # Exercise Glm5NextMLAAttention directly (layer 1) with build_page_pool_for_model
        # and make_prompt_cache so KDA layer-0 float16 decay noise does not mask
        # attention parity. Prompt > 128 tokens with 1-page (128-tok) extents
        # spans 2 extents (single_run=False -> PagedKVView -> sdpa_fa_indexed_pool).
        mla = model.layers[1].self_attn
        hidden = int(cfg["hidden_size"])
        x_pre = (mx.random.normal((1, 140, hidden)) * 0.2).astype(mx.bfloat16)
        x_dec = (mx.random.normal((1, 1, hidden)) * 0.2).astype(mx.bfloat16)
        mx.eval(x_pre, x_dec)

        dc = make_prompt_cache(model)
        mx.eval(mla(x_pre, mask="causal", cache=dc[1]))
        ref_dec = mla(x_dec, mask=None, cache=dc[1])
        mx.eval(ref_dec)

        pool = build_page_pool_for_model(
            model,
            env={"GMLX_KV_PAGED": "latent", "GMLX_KV_PAGE_SIZE": "128"},
            context_length=512,
        )
        assert pool is not None
        _configure_pool_geometry(pool, 1)
        counts = {"fa_indexed_pool": 0}
        orig_op = kq.sdpa_fa_indexed_pool

        def _spy_fa(*a, **kw):
            counts["fa_indexed_pool"] += 1
            return orig_op(*a, **kw)

        monkeypatch.setattr(kq, "sdpa_fa_indexed_pool", _spy_fa)
        try:
            pc = make_prompt_cache(model, kv_pool=pool)
            mx.eval(mla(x_pre, mask="causal", cache=pc[1]))
            got_dec = mla(x_dec, mask=None, cache=pc[1])
            mx.eval(got_dec)
            assert counts["fa_indexed_pool"] > 0
            assert _max_abs_diff(got_dec, ref_dec) < 1e-2
            release_prompt_cache(pc)
            for pp in iter_pools(pool):
                assert pp.pool_unclosed_leases == 0
        finally:
            pool.close()

    def test_nemochonk_real_width_pool_kernels_gpu_parity(self, monkeypatch):
        """Real-width (head_dim=128, indexer_head_dim=128, top_k=512) bfloat16
        nemochonk fires dsa_indexer_score_decode_pool (split-row B=1),
        qsa_batch_dense_attend_pool (B=2 dense), qsa_batch_sparse_select_pool
        and qsa_batch_sparse_attend_pool (B=2 sparse), all matching dense."""
        self._skip_unless_metal_gpu()
        required = (
            "dsa_indexer_score_decode_pool",
            "qsa_batch_dense_attend_pool",
            "qsa_batch_sparse_select_pool",
            "qsa_batch_sparse_attend_pool",
        )
        if not all(hasattr(kq, op) for op in required):
            pytest.skip("mlx-kquant lacks nemochonk pool kernels")
        from gmlx.models.nemochonk import model as nc_m
        from tests.cluster import tiny_families as tf

        cfg = dict(tf.CONFIGS["nemochonk"])
        cfg.update(
            num_hidden_layers=2,
            num_key_value_heads=[0, 1],
            head_dim=128,
            v_head_dim=128,
            intermediate_size=[64, 0],
            moe_intermediate_size=[0, 0],
            indexer_n_heads=4,
            indexer_head_dim=128,
            indexer_top_k=512,
        )
        mx.random.seed(43)
        model, _ = tf.build_model(cfg)
        model.set_dtype(mx.bfloat16)
        tf._fill_zeros(model)
        model.eval()
        mx.eval(model.parameters())

        counts = {k: 0 for k in required}
        orig_kq_op = nc_m._kq_op

        def _spy_op(name: str):
            fn = orig_kq_op(name)
            if fn is not None and name in counts:
                def _wrap(*a, **kw):
                    counts[name] += 1
                    return fn(*a, **kw)
                return _wrap
            return fn

        monkeypatch.setattr(nc_m, "_kq_op", _spy_op)

        # 1. B=2 dense-regime decode (S < 512) -> qsa_batch_dense_attend_pool.
        p_s0 = [(i * 3 + 1) % 60 + 1 for i in range(20)]
        p_s1 = [(i * 5 + 2) % 60 + 1 for i in range(18)]
        dc0 = make_prompt_cache(model)
        dc1 = make_prompt_cache(model)
        mx.eval(model(mx.array([p_s0], dtype=mx.int32), cache=dc0))
        mx.eval(model(mx.array([p_s1], dtype=mx.int32), cache=dc1))
        dc_d = _ar._extend_cache(dc0, dc1)
        step2 = mx.array([[7], [11]], dtype=mx.int32)
        ref_d = model(step2, cache=dc_d)[:, -1, :]
        mx.eval(ref_d)

        pool = build_page_pool_for_model(
            model, env={"GMLX_KV_PAGED": "latent"}, context_length=1024
        )
        assert pool is not None
        # 1. B=2 dense-regime decode (S <= 512) -> qsa_batch_dense_attend_pool.
        _configure_pool_geometry(pool, 1)
        try:
            pc0 = make_prompt_cache(model, kv_pool=pool)
            pc1 = make_prompt_cache(model, kv_pool=pool)
            mx.eval(model(mx.array([p_s0], dtype=mx.int32), cache=pc0))
            mx.eval(model(mx.array([p_s1], dtype=mx.int32), cache=pc1))
            pc_d = _ar._extend_cache(pc0, pc1)
            got_d = model(step2, cache=pc_d)[:, -1, :]
            mx.eval(got_d)
            assert counts["qsa_batch_dense_attend_pool"] > 0
            assert _max_abs_diff(got_d, ref_d) < 5e-2
            release_prompt_cache(pc_d)

            # 2. B=1 split-row sparse decode (S=520 > 512) ->
            #    dsa_indexer_score_decode_pool + qsa_batch_sparse_attend_pool.
            p_l0 = [(i * 3 + 1) % 60 + 1 for i in range(520)]
            p_l1 = [(i * 5 + 2) % 60 + 1 for i in range(516)]
            dl0 = make_prompt_cache(model)
            dl1 = make_prompt_cache(model)
            mx.eval(model(mx.array([p_l0], dtype=mx.int32), cache=dl0))
            ref_b1 = model(mx.array([[9]], dtype=mx.int32), cache=dl0)[:, -1, :]
            mx.eval(ref_b1)
            mx.eval(model(mx.array([p_l1], dtype=mx.int32), cache=dl1))
            dl_b = _ar._extend_cache(dl0, dl1)
            ref_b2 = model(step2, cache=dl_b)[:, -1, :]
            mx.eval(ref_b2)

            # Force split-row extents for the B=1 sparse decode test.
            pool_split = PagePool(
                num_layers=1,
                page_size=256,
                context_length=1024,
                budget_bytes=64 << 20,
                allow_latent=True,
            )
            pool_split.extent_schedule = lambda: [1] * 16
            pool_split._headroom_fn = lambda: max(
                1, int(pool_split.bytes_per_page)
            )
            try:
                pl0 = make_prompt_cache(model, kv_pool=pool_split)
                mx.eval(model(mx.array([p_l0], dtype=mx.int32), cache=pl0))
                nemo_c = [
                    c for c in pl0 if isinstance(c, PagedNemochonkAttnCache)
                ]
                assert nemo_c and not nemo_c[0].lease.single_run
                got_b1 = model(mx.array([[9]], dtype=mx.int32), cache=pl0)[
                    :, -1, :
                ]
                mx.eval(got_b1)
                assert counts["dsa_indexer_score_decode_pool"] > 0
                assert counts["qsa_batch_sparse_attend_pool"] > 0
                assert _max_abs_diff(got_b1, ref_b1) < 5e-2

                # 3. B=2 sparse-regime decode -> qsa_batch_sparse_select_pool
                #    + qsa_batch_sparse_attend_pool.
                pl1 = make_prompt_cache(model, kv_pool=pool_split)
                mx.eval(model(mx.array([p_l1], dtype=mx.int32), cache=pl1))
                pl_b = _ar._extend_cache(pl0, pl1)
                sel_before = counts["qsa_batch_sparse_select_pool"]
                att_before = counts["qsa_batch_sparse_attend_pool"]
                got_b2 = model(step2, cache=pl_b)[:, -1, :]
                mx.eval(got_b2)
                assert counts["qsa_batch_sparse_select_pool"] > sel_before
                assert counts["qsa_batch_sparse_attend_pool"] > att_before
                assert _max_abs_diff(got_b2, ref_b2) < 5e-2
                release_prompt_cache(pl_b)
                assert pool_split.pool_unclosed_leases == 0
            finally:
                pool_split.close()

            for pp in iter_pools(pool):
                assert pp.pool_unclosed_leases == 0
        finally:
            pool.close()


class TestPagedM6LifecycleAndMergeRegressions:
    def test_cachelist_lazy_arrays_skips_dense_materialization(
        self, monkeypatch
    ):
        """CacheList.lazy_arrays() collects pooled child eval arrays without
        calling .state / _materialize_padded_kv, including inside
        lookup_exact_batch_cache."""
        from gmlx.cache.paged_kv import PagedBatchKVCache

        pool = PagePool(
            num_layers=2,
            page_size=128,
            context_length=256,
            budget_bytes=8 << 20,
            allow_latent=True,
        )
        try:
            l0 = pool.create_lease()
            l1 = pool.create_lease()
            c0 = PagedKVCache.create(pool, l0, 0)
            c1 = PagedKVCache.create(pool, l1, 0)
            k0 = mx.ones((1, 2, 4, 8), dtype=mx.float16)
            v0 = mx.zeros((1, 2, 4, 0), dtype=mx.float16)
            k1 = mx.full((1, 2, 6, 8), 2.0, dtype=mx.float16)
            v1 = mx.zeros((1, 2, 6, 0), dtype=mx.float16)
            c0.update_and_fetch(k0, v0)
            c1.update_and_fetch(k1, v1)
            batch = PagedBatchKVCache.merge([c0, c1])
            assert isinstance(batch, PagedBatchKVCache)
            dense_aux = KVCache()
            dense_aux.update_and_fetch(
                mx.ones((2, 1, 4, 4), dtype=mx.float16),
                mx.ones((2, 1, 4, 4), dtype=mx.float16),
            )
            cl = CacheList(batch, dense_aux)

            def _forbid_materialize(*_a, **_kw):
                raise AssertionError("_materialize_padded_kv must not run")

            monkeypatch.setattr(
                batch, "_materialize_padded_kv", _forbid_materialize
            )
            arrs = cl.lazy_arrays()
            assert len(arrs) == 2

            # make_warm_batch_exact_cache_multi uses lazy_arrays() on CacheList too.
            monkeypatch.setattr(
                _apc,
                "_merge_exact_cache_entries",
                lambda rows, _plens: cl,
            )
            out, pref = _apc.make_warm_batch_exact_cache_multi(
                [[cl], [cl]], [4, 4]
            )
            assert out is not None and pref == 4
            assert out[0] is cl
            release_prompt_cache([cl])
            assert pool.pool_unclosed_leases == 0
        finally:
            pool.close()

    def test_retire_false_capture_pins_single_run_deps_across_unretired_abort(
        self,
    ):
        """retire=False PageSpan and PagedBlockHandle captures pin a
        single-run lease's lazy slab deps under a positive key so an unretired
        abort or in-place reset drops only post-capture deps while preserving
        the captured prefix writes."""
        pool = PagePool(
            num_layers=1,
            page_size=128,
            context_length=256,
            budget_bytes=8 << 20,
        )
        try:
            lease = pool.create_lease()
            pool.bind_layer(
                0,
                [
                    kq.KVStream(1, 8, 1, mx.float16),
                    kq.KVStream(1, 8, 1, mx.float16),
                ],
            )
            pool.admit_lease(lease, 16)
            assert lease.single_run
            eid = lease.extent_id
            lid = lease._holder_key
            dep_prefix = (mx.ones((1,), dtype=mx.float16),)
            pool.note_slab_write(0, eid, dep_prefix, lease_id=lid)
            lease.offset = 16
            lease.committed = 16

            span = pool.capture_span(lease, 16, retire=False)
            assert span is not None
            bucket = pool._last_write_deps.get((0, eid), {})
            pos_keys = [k for k in bucket if k > 0]
            assert pos_keys == [-lid]
            assert bucket[-lid] is dep_prefix

            # Capturing again after another write on the same lease coalesces
            # into the same -lid positive key (O(1) entries per epoch).
            dep_prefix2 = (mx.full((1,), 2.0, dtype=mx.float16),)
            pool.note_slab_write(0, eid, dep_prefix2, lease_id=lid)
            span2 = pool.capture_span(lease, 16, retire=False)
            assert span2 is not None
            assert [k for k in bucket if k > 0] == [-lid]
            assert bucket[-lid] is dep_prefix2
            dep_prefix = dep_prefix2

            # Capturing block handles with the same dep does not duplicate.
            handles = pool.capture_block_handles(lease, 16, 1, (0,))
            assert len(handles) == 1
            assert [k for k in bucket if k > 0] == [-lid]

            # A subsequent failed decode step overwrites bucket[lid] only;
            # unretired release pops bucket[lid] and keeps bucket[pos_key].
            dep_failed = (mx.zeros((1,), dtype=mx.float16),)
            pool.note_slab_write(0, eid, dep_failed, lease_id=lid)
            snap = pool.snapshot_layer_slabs(0)
            pool.update_layer_slabs(
                0,
                [pool._extents[eid].slabs[0]],
                writer_leases=frozenset((-999999,)),
            )
            pool._release_lease_now(lease)
            pool.restore_layer_slabs(0, snap, frozenset((-999999,)))

            bucket_after = pool._last_write_deps.get((0, eid), {})
            assert lid not in bucket_after
            assert pos_keys[0] in bucket_after
            assert bucket_after[pos_keys[0]] is dep_prefix
            assert pool.slab_for_read(0, eid) is not None

            pool.drain()
            assert not pool._last_write_deps

            for h in handles:
                h.release()
            span2.release()
            span.release()
            lease.release()
            assert pool.pool_unclosed_leases == 0
        finally:
            pool.close()

    def test_paged_batch_qsa_and_nemochonk_merge_idempotency_and_multi(self):
        """PagedBatchQSAKVCache.merge and PagedBatchNemochonkAttnCache.merge
        are 1-element idempotent, support multi-batch merges, and fall back to
        dense when supports_paged_view is False."""
        # 1. QSA batch merge.
        q_pool = PagePool(
            num_layers=1,
            page_size=128,
            context_length=256,
            budget_bytes=8 << 20,
            pool_kind="qsa",
        )
        try:
            ql0 = q_pool.create_lease()
            ql1 = q_pool.create_lease()
            qr0 = PagedQSAKVCache.create(q_pool, ql0, 0, ratio=4)
            qr1 = PagedQSAKVCache.create(q_pool, ql1, 0, ratio=4)
            k = mx.ones((1, 2, 4, 32), dtype=mx.float16)
            v = mx.ones((1, 2, 4, 32), dtype=mx.float16)
            ik = mx.ones((1, 4, 16), dtype=mx.float16)
            qr0.append_qsa(k, v, ik)
            qr1.append_qsa(k, v, ik)
            qb0 = PagedBatchQSAKVCache(q_pool, 0, [qr0])
            qb1 = PagedBatchQSAKVCache(q_pool, 0, [qr1])
            assert PagedBatchQSAKVCache.merge([qb0]) is qb0
            merged_q = PagedBatchQSAKVCache.merge([qb0, qb1])
            assert isinstance(merged_q, PagedBatchQSAKVCache)
            assert len(merged_q.rows) == 2

            # supports_paged_view=False falls back cleanly to dense BatchQSAKVCache.
            q_pool.supports_paged_view = False
            dense_q = PagedBatchQSAKVCache.merge([qb0, qb1])
            assert type(dense_q) is q4.BatchQSAKVCache
            assert len(dense_q.rows) == 2
            release_prompt_cache([merged_q])
            assert q_pool.pool_unclosed_leases == 0
        finally:
            q_pool.close()

        # 2. Nemochonk batch merge.
        n_pool = PagePool(
            num_layers=1,
            page_size=128,
            context_length=256,
            budget_bytes=8 << 20,
            allow_latent=True,
        )
        try:
            nl0 = n_pool.create_lease()
            nl1 = n_pool.create_lease()
            nr0 = PagedNemochonkAttnCache.create(n_pool, nl0, 0)
            nr1 = PagedNemochonkAttnCache.create(n_pool, nl1, 0)
            k = mx.ones((1, 2, 4, 16), dtype=mx.float16)
            v = mx.ones((1, 2, 4, 16), dtype=mx.float16)
            ik = mx.ones((1, 4, 16), dtype=mx.float16)
            nr0.append(k, v, ik)
            nr1.append(k, v, ik)
            nb0 = PagedBatchNemochonkAttnCache(n_pool, 0, [nr0])
            nb1 = PagedBatchNemochonkAttnCache(n_pool, 0, [nr1])
            assert PagedBatchNemochonkAttnCache.merge([nb0]) is nb0
            merged_n = PagedBatchNemochonkAttnCache.merge([nb0, nb1])
            assert isinstance(merged_n, PagedBatchNemochonkAttnCache)
            assert len(merged_n.rows) == 2

            n_pool.supports_paged_view = False
            dense_n = PagedBatchNemochonkAttnCache.merge([nb0, nb1])
            assert type(dense_n) is BatchNemochonkAttnCache
            assert len(dense_n.rows) == 2
            release_prompt_cache([merged_n])
            assert n_pool.pool_unclosed_leases == 0
        finally:
            n_pool.close()

    def test_bound_session_close_flush_runtime_error_drop_and_qsa_oom_flush(
        self, monkeypatch
    ):
        """pool.close() flushes open bound sessions before eval/wait,
        bound_wait RuntimeError clears _bound_sessions and drops the session,
        and PagedQSAKVCache._switch_lease_to_dense() flushes open bound
        sessions before slab readback."""
        from gmlx.models.qwen4_exp import verify_bound as vb

        events: list[str] = []

        class _FakeSession:
            def __init__(self, sid: int):
                self.sid = sid
                self.open = True

            def flush(self):
                events.append(f"flush:{self.sid}")
                self.open = False

        # (a) close() flushes open session before bound_wait.
        sess_a = _FakeSession(41)
        monkeypatch.setattr(vb, "current", lambda: sess_a)
        p_close = PagePool(
            num_layers=1, page_size=128, context_length=256, budget_bytes=4 << 20
        )
        p_close._kq = types.SimpleNamespace(
            bound_wait=lambda sid: events.append(f"wait:{sid}")
        )
        p_close.note_bound_session(41)
        p_close.close()
        assert events == ["flush:41", "wait:41"]
        assert not p_close._bound_sessions

        # (b) bound_wait RuntimeError drops verify_bound session and clears
        # _bound_sessions so a follow-up drain does not re-fail.
        events.clear()
        sess_b = _FakeSession(42)
        monkeypatch.setattr(vb, "current", lambda: sess_b)
        monkeypatch.setattr(vb, "_drop", lambda: events.append("drop"))
        p_err = PagePool(
            num_layers=1, page_size=128, context_length=256, budget_bytes=4 << 20
        )
        try:
            def _boom(sid: int):
                events.append(f"wait_err:{sid}")
                raise RuntimeError("command buffer fault")

            p_err._kq = types.SimpleNamespace(bound_wait=_boom)
            p_err.note_bound_session(42)
            with pytest.raises(RuntimeError, match="command buffer fault"):
                p_err.drain()
            assert events == ["flush:42", "wait_err:42", "drop"]
            assert not p_err._bound_sessions
            p_err.drain()
        finally:
            p_err.close()

        # (c) PagedQSAKVCache._switch_lease_to_dense flushes open bound session.
        events.clear()
        sess_c = _FakeSession(43)
        monkeypatch.setattr(vb, "current", lambda: sess_c)
        p_qsa = PagePool(
            num_layers=1,
            page_size=128,
            context_length=256,
            budget_bytes=8 << 20,
            pool_kind="qsa",
        )
        try:
            lease = p_qsa.create_lease()
            rc = PagedQSAKVCache.create(p_qsa, lease, 0, ratio=4)
            rc.append_qsa(
                mx.ones((1, 2, 4, 32), dtype=mx.float16),
                mx.ones((1, 2, 4, 32), dtype=mx.float16),
                mx.ones((1, 4, 16), dtype=mx.float16),
            )
            p_qsa.note_bound_session(43)
            dense = rc._switch_lease_to_dense()
            assert rc._dense_fallback and dense.offset == 4
            assert events == ["flush:43"]
            assert not sess_c.open
            assert p_qsa.pool_unclosed_leases == 0
        finally:
            p_qsa._bound_sessions.clear()
            p_qsa.close()

    def test_ingest_dense_stack_single_nested_and_cascade_for_qsa_nemochonk_kvarn(
        self,
    ):
        """ingest_dense_stack_for_paged_batch preserves _gmlx_cascade and
        unwraps is_single_nested leaves for qsa, nemochonk, and kvarn."""
        from gmlx.cache.kvarn_cache import KVarNKVCache
        from gmlx.cache.paged_kv import ingest_dense_stack_for_paged_batch
        from gmlx.cache.paged_kvarn import PagedKVarNKVCache

        # 1. Nested single-row QSA with _gmlx_cascade.
        q_pool = PagePool(
            num_layers=1,
            page_size=128,
            context_length=256,
            budget_bytes=8 << 20,
            pool_kind="qsa",
        )
        try:
            ql = q_pool.create_lease()
            qa = PagedQSAKVCache.create(q_pool, ql, 0, ratio=4)
            qb = q4.QSAKVCache(4)
            qb.append_qsa(
                mx.ones((1, 2, 4, 32), dtype=mx.float16),
                mx.ones((1, 2, 4, 32), dtype=mx.float16),
                mx.ones((1, 4, 16), dtype=mx.float16),
            )
            qb._gmlx_cascade = ("tag-qsa", 1)
            ing = ingest_dense_stack_for_paged_batch(
                [CacheList(qa)], [CacheList(qb)]
            )
            assert ing is not None
            leaf = ing[0][0]
            assert isinstance(leaf, PagedQSAKVCache)
            assert getattr(leaf, "_gmlx_cascade", None) == ("tag-qsa", 1)
            assert leaf.offset == 4
            release_prompt_cache([CacheList(qa)])
            release_prompt_cache(ing)
            assert q_pool.pool_unclosed_leases == 0
        finally:
            q_pool.close()

        # 2. Nested single-row Nemochonk with _gmlx_cascade.
        n_pool = PagePool(
            num_layers=1,
            page_size=128,
            context_length=256,
            budget_bytes=8 << 20,
            allow_latent=True,
        )
        try:
            nl = n_pool.create_lease()
            na = PagedNemochonkAttnCache.create(n_pool, nl, 0)
            nb = NemochonkAttnCache()
            nb.append(
                mx.ones((1, 2, 4, 16), dtype=mx.float16),
                mx.ones((1, 2, 4, 16), dtype=mx.float16),
                mx.ones((1, 4, 16), dtype=mx.float16),
            )
            nb._gmlx_cascade = ("tag-nemo", 2)
            ing_n = ingest_dense_stack_for_paged_batch(
                [CacheList(na)], [CacheList(nb)]
            )
            assert ing_n is not None
            leaf_n = ing_n[0][0]
            assert isinstance(leaf_n, PagedNemochonkAttnCache)
            assert getattr(leaf_n, "_gmlx_cascade", None) == ("tag-nemo", 2)
            assert leaf_n.offset == 4
            release_prompt_cache([CacheList(na)])
            release_prompt_cache(ing_n)
            assert n_pool.pool_unclosed_leases == 0
        finally:
            n_pool.close()

        # 3. Nested single-row KVarN (empty) with _gmlx_cascade.
        k_pool = PagePool(
            num_layers=1,
            page_size=256,
            context_length=512,
            budget_bytes=16 << 20,
            pool_kind="kvarn",
        )
        try:
            kl = k_pool.create_lease()
            ka = PagedKVarNKVCache.create(k_pool, kl, 0)
            kb = KVarNKVCache()
            kb._gmlx_cascade = ("tag-kvarn", 3)
            ing_k = ingest_dense_stack_for_paged_batch(
                [CacheList(ka)], [CacheList(kb)]
            )
            assert ing_k is not None
            leaf_k = ing_k[0][0]
            assert isinstance(leaf_k, PagedKVarNKVCache)
            assert getattr(leaf_k, "_gmlx_cascade", None) == ("tag-kvarn", 3)
            release_prompt_cache([CacheList(ka)])
            release_prompt_cache(ing_k)
            assert k_pool.pool_unclosed_leases == 0
        finally:
            k_pool.close()

    def test_qsa_cow_copy_rows_unaligned_tail_parity(self):
        """Forcing CoW _copy_pages_prefix -> kv_pool_copy_rows on a 5-stream
        QSA cache at an unaligned offset (10 % 4 != 0) preserves all 5 streams
        (K, V, ik, finished stream-3 blocks, and pos) bit-for-bit."""
        pool = PagePool(
            num_layers=1,
            page_size=128,
            context_length=256,
            budget_bytes=8 << 20,
            pool_kind="qsa",
        )
        try:
            lease = pool.create_lease()
            pc = PagedQSAKVCache.create(pool, lease, 0, ratio=4)
            dc = q4.QSAKVCache(4)

            mx.random.seed(99)
            k0 = mx.random.normal((1, 2, 10, 32)).astype(mx.float16)
            v0 = mx.random.normal((1, 2, 10, 32)).astype(mx.float16)
            ik0 = mx.random.normal((1, 10, 16)).astype(mx.float16)
            pos0 = mx.arange(10, dtype=mx.int32)[None, None, :] * mx.ones(
                (3, 1, 1), dtype=mx.int32
            )

            def _finish(raw: mx.array, _start: int) -> mx.array:
                # Mean pool every ratio=4 rows to build stream-3 block keys.
                b, n, d = raw.shape
                return raw.reshape(b, n // 4, 4, d).mean(axis=2)

            pc.append_qsa(k0, v0, ik0, pos=pos0)
            dc.append_qsa(k0, v0, ik0, pos=pos0)
            pc.ensure_blocks_finished(2, _finish)
            dc.block_segments(2, _finish)

            # Pin the unaligned 10-token prefix, then force CoW
            # _copy_pages_prefix(n_rows=10) via ensure_capacity(..., force_move=True)
            # AND also test prefix-hit adoption of the unaligned 10-token tail.
            span = pool.capture_span(lease, 10, retire=False)
            assert span is not None
            old_pages = list(lease.pages)
            pool.ensure_capacity(lease, 16, force_move=True)
            assert lease.pages != old_pages

            k1 = mx.random.normal((1, 2, 6, 32)).astype(mx.float16)
            v1 = mx.random.normal((1, 2, 6, 32)).astype(mx.float16)
            ik1 = mx.random.normal((1, 6, 16)).astype(mx.float16)
            pos1 = (mx.arange(10, 16, dtype=mx.int32)[None, None, :] + 100) * mx.ones(
                (3, 1, 1), dtype=mx.int32
            )
            pc.append_qsa(k1, v1, ik1, pos=pos1)
            dc.append_qsa(k1, v1, ik1, pos=pos1)

            pc.ensure_blocks_finished(4, _finish)
            dc.block_segments(4, _finish)

            pk, pv = pc.kv_full()
            dk, dv = dc.kv_full()
            assert _max_abs_diff(pk, dk) == 0.0
            assert _max_abs_diff(pv, dv) == 0.0
            assert _max_abs_diff(pc.ik_full(), dc.ik[:, :16, :]) == 0.0
            assert _max_abs_diff(pc.pos, dc.pos[:, :, :16]) == 0.0
            def _cat_blks(segs):
                return (
                    segs[0]
                    if segs[1] is None
                    else mx.concatenate([segs[0], segs[1]], axis=1)
                )

            p_blks = _cat_blks(pc.block_segments(4, _finish))
            d_blks = _cat_blks(dc.block_segments(4, _finish))
            assert _max_abs_diff(p_blks, d_blks) < 1e-3

            # Second lease adopts the unaligned 10-token span (rem_len=10) and
            # copies the partial page tail via _copy_pages_prefix -> kv_pool_copy_rows.
            l2 = pool.create_lease()
            pc2 = PagedQSAKVCache.create(pool, l2, 0, ratio=4)
            pc2.restore_l0_span(
                LayerPageSpan(
                    span,
                    0,
                    kind="qsa",
                    ratio=4,
                    has_pos=True,
                    n_blocks=2,
                )
            )
            pc2.append_qsa(k1, v1, ik1, pos=pos1)
            pc2.ensure_blocks_finished(4, _finish)
            pk2, pv2 = pc2.kv_full()
            assert _max_abs_diff(pk2, dk) == 0.0
            assert _max_abs_diff(pv2, dv) == 0.0
            assert _max_abs_diff(pc2.ik_full(), dc.ik[:, :16, :]) == 0.0
            assert _max_abs_diff(pc2.pos, dc.pos[:, :, :16]) == 0.0
            p2_blks = _cat_blks(pc2.block_segments(4, _finish))
            assert _max_abs_diff(p2_blks, d_blks) < 1e-3

            l2.release()
            span.release()
            lease.release()
            assert pool.pool_unclosed_leases == 0
        finally:
            pool.close()

    def test_reconcile_paged_extend_demotes_supports_paged_view_false_mla_batches(
        self,
    ):
        """Joining two 1-row unpadded PagedBatchKVCache stacks on a
        supports_paged_view=False MLA pool demotes both to dense BatchKVCache
        instead of leaving B>=2 on PagedBatchKVCache."""
        from gmlx.cache.paged_kv import PagedBatchKVCache
        from tests.cluster import tiny_families as tf

        model = tf.build("deepseek_v3")
        model.eval()
        pool = build_page_pool_for_model(
            model, env={"GMLX_KV_PAGED": "latent"}, context_length=256
        )
        assert pool is not None
        assert not pool.supports_paged_view
        try:
            c0 = _ar._make_cache(model, [0], kv_pool=pool)
            c1 = _ar._make_cache(model, [0], kv_pool=pool)
            assert any(isinstance(c, PagedBatchKVCache) for c in c0)
            assert any(isinstance(c, PagedBatchKVCache) for c in c1)

            p0 = mx.array([[1, 2, 3, 4]], dtype=mx.int32)
            p1 = mx.array([[5, 6, 7, 8]], dtype=mx.int32)
            mx.eval(model(p0, cache=c0))
            mx.eval(model(p1, cache=c1))

            joined = _ar._extend_cache(c0, c1)
            assert not any(isinstance(c, PagedBatchKVCache) for c in joined)
            assert any(type(c) is BatchKVCache for c in joined)

            # Parity against pure dense B=2 reference.
            d0 = _ar._make_cache(model, [0])
            d1 = _ar._make_cache(model, [0])
            mx.eval(model(p0, cache=d0))
            mx.eval(model(p1, cache=d1))
            d_joined = _ar._extend_cache(d0, d1)
            step = mx.array([[9], [10]], dtype=mx.int32)
            got = model(step, cache=joined)[:, -1, :]
            ref = model(step, cache=d_joined)[:, -1, :]
            mx.eval(got, ref)
            assert _max_abs_diff(got, ref) < 5e-2
            release_prompt_cache(joined)
            for pp in iter_pools(pool):
                assert pp.pool_unclosed_leases == 0
        finally:
            pool.close()

    def test_depends_keys_wires_step_edge_and_releases_prior_deps_without_growth(
        self,
    ):
        """depends_keys / note_extra_deps on active PagedKVCache and
        PagedBatchKVCache chains Step t deps into Step t+1's slab read and
        clears Python dep lists on Step t+1 without O(T) growth."""
        from gmlx.cache.kv_append import depends_keys
        from gmlx.cache.paged_kv import PagedBatchKVCache

        pool = PagePool(
            num_layers=1,
            page_size=128,
            context_length=256,
            budget_bytes=8 << 20,
            allow_latent=True,
        )
        try:
            # 1. Single-run PagedKVCache.
            lease = pool.create_lease()
            pc = PagedKVCache.create(pool, lease, 0)
            for step in range(5):
                k = mx.full((1, 2, 1, 8), float(step + 1), dtype=mx.float16)
                v = mx.zeros((1, 2, 1, 0), dtype=mx.float16)
                rk, _ = pc.update_and_fetch(k, v)
                assert len(object.__getattribute__(pc, "_split_deps")) == 0
                bucket = pool._last_write_deps.get((0, lease.extent_id), {})
                assert len(bucket.get(lease._holder_key, ())) == 1
                mx.eval(rk)

                side = mx.full((1, 4), float(step + 10), dtype=mx.float16)
                depends_keys(pc, [side])
                # Immediately after depends_keys, pool_eval_arrays retains
                # both the slab write and side dep, and _run_version is reset.
                assert object.__getattribute__(pc, "_run_version") == -1
                eval_arrs = pc.pool_eval_arrays()
                assert any(a is side for a in eval_arrs)
                bucket_after = pool._last_write_deps.get(
                    (0, lease.extent_id), {}
                )
                assert any(
                    a is side for a in bucket_after.get(lease._holder_key, ())
                )
            release_prompt_cache([pc])

            # 2. PagedBatchKVCache (B=1 Fast Path A and B=2 Fast Path B).
            l0 = pool.create_lease()
            l1 = pool.create_lease()
            r0 = PagedKVCache.create(pool, l0, 0)
            r1 = PagedKVCache.create(pool, l1, 0)
            r0.update_and_fetch(
                mx.ones((1, 2, 2, 8), dtype=mx.float16),
                mx.zeros((1, 2, 2, 0), dtype=mx.float16),
            )
            r1.update_and_fetch(
                mx.ones((1, 2, 2, 8), dtype=mx.float16),
                mx.zeros((1, 2, 2, 0), dtype=mx.float16),
            )
            bc = PagedBatchKVCache.merge([r0, r1])
            assert isinstance(bc, PagedBatchKVCache)
            for step in range(4):
                side_b = mx.full((2, 4), float(step), dtype=mx.float16)
                depends_keys(bc, [side_b])
                assert any(a is side_b for a in bc.pool_eval_arrays())
                bc.update_and_fetch(
                    mx.ones((2, 2, 1, 8), dtype=mx.float16),
                    mx.zeros((2, 2, 1, 0), dtype=mx.float16),
                )
                for r in bc.rows:
                    assert len(object.__getattribute__(r, "_split_deps")) == 0
                assert len(bc._batch_deps) <= 2
            release_prompt_cache([bc])
            assert pool.pool_unclosed_leases == 0
        finally:
            pool.close()

    def test_qsa_ensure_admitted_for_read_respects_paged_no_grow(self):
        """Reading or finishing blocks on a pending PagedQSAKVCache inside
        paged_no_grow raises RuntimeError instead of silently demoting."""
        from gmlx.cache.paged_kv import paged_no_grow

        pool = PagePool(
            num_layers=1,
            page_size=128,
            context_length=256,
            budget_bytes=8 << 20,
            pool_kind="qsa",
        )
        try:
            l_src = pool.create_lease()
            src = PagedQSAKVCache.create(pool, l_src, 0, ratio=4)
            src.append_qsa(
                mx.ones((1, 2, 8, 32), dtype=mx.float16),
                mx.ones((1, 2, 8, 32), dtype=mx.float16),
                mx.ones((1, 8, 16), dtype=mx.float16),
            )
            span = pool.capture_span(l_src, 8, retire=False)
            assert span is not None

            l_dst = pool.create_lease()
            dst = PagedQSAKVCache.create(pool, l_dst, 0, ratio=4)
            dst.restore_l0_span(
                LayerPageSpan(
                    span, 0, kind="qsa", ratio=4, has_pos=False, n_blocks=0
                )
            )
            assert not l_dst.admitted
            with paged_no_grow([dst]):
                with pytest.raises(RuntimeError, match="paged_no_grow"):
                    dst.kv_full()
            assert not dst._dense_fallback

            # Dense-lift merge where dense_lift=True lives ONLY nested inside a
            # BatchQSAKVCache row (post-flatten check) unwraps cleanly.
            qb = PagedBatchQSAKVCache(pool, 0, [src])
            dl = q4.QSAKVCache(4)
            dl.dense_lift = True
            dl.append_qsa(
                mx.ones((1, 2, 8, 32), dtype=mx.float16),
                mx.ones((1, 2, 8, 32), dtype=mx.float16),
                mx.ones((1, 8, 16), dtype=mx.float16),
            )
            dl_batch = q4.BatchQSAKVCache([dl])
            assert not getattr(dl_batch, "dense_lift", False)
            merged_dl = PagedQSAKVCache.merge([qb, dl_batch])
            assert type(merged_dl) is BatchKVCache

            span.release()
            l_dst.release()
            l_src.release()
            assert pool.pool_unclosed_leases == 0
        finally:
            pool.close()

    def test_hybrid_qwen4_dense_lift_extend_and_batch_wrap(self):
        """Hybrid qwen4_exp (dense_lift=True) joins active paged single-row
        QSA with dense QSA through _extend_cache cleanly into BatchKVCache,
        and wrap_batch_prompt_cache skips multi-row dense_lift BatchQSAKVCache."""
        pool = PagePool(
            num_layers=1,
            page_size=128,
            context_length=256,
            budget_bytes=8 << 20,
            pool_kind="qsa",
        )
        try:
            k = mx.ones((1, 2, 8, 32), dtype=mx.float16)
            v = mx.ones((1, 2, 8, 32), dtype=mx.float16)
            ik = mx.ones((1, 8, 16), dtype=mx.float16)

            # 1. _extend_cache([PagedQSAKVCache(dense_lift=True)], [QSAKVCache(dense_lift=True)])
            la = pool.create_lease()
            ca = PagedQSAKVCache.create(pool, la, 0, ratio=4)
            ca.dense_lift = True
            ca.append_qsa(k, v, ik)
            cb = q4.QSAKVCache(4)
            cb.dense_lift = True
            cb.append_qsa(k, v, ik)

            joined = _ar._extend_cache([ca], [cb])
            assert type(joined[0]) is BatchKVCache
            assert int(joined[0].keys.shape[0]) == 2
            assert pool.pool_unclosed_leases == 0

            # 2. PagedBatchQSAKVCache.to_dense_batch honors dense_lift=True.
            lb = pool.create_lease()
            rb = PagedQSAKVCache.create(pool, lb, 0, ratio=4)
            rb.dense_lift = True
            rb.append_qsa(k, v, ik)
            pbatch = PagedBatchQSAKVCache(pool, 0, [rb])
            dense_b = pbatch.to_dense_batch()
            assert type(dense_b) is BatchKVCache
            release_prompt_cache([pbatch])

            # 3. wrap_batch_prompt_cache leaves 1-row and multi-row dense_lift BatchQSAKVCache dense.
            dr0 = q4.QSAKVCache(4)
            dr1 = q4.QSAKVCache(4)
            dr0.dense_lift = True
            dr1.dense_lift = True
            b_qsa_1 = q4.BatchQSAKVCache([dr0])
            wrapped_1 = pool.wrap_batch_prompt_cache([b_qsa_1], [0])
            assert wrapped_1[0] is b_qsa_1
            b_qsa = q4.BatchQSAKVCache([dr0, dr1])
            wrapped = pool.wrap_batch_prompt_cache([b_qsa], [0, 0])
            assert wrapped[0] is b_qsa
            assert pool.pool_unclosed_leases == 0
        finally:
            pool.close()

    def test_make_warm_batch_kv_cache_multi_asymmetric_mla_shapes(self):
        """make_warm_batch_kv_cache_multi handles asymmetric MLA K/V widths
        (e.g. k_dim=64, v_dim=16) and 1-stream width-0 V on both cold rows and
        shorter left-padded warm rows."""
        c_long = [KVCache(), KVCache()]
        c_long[0].update_and_fetch(
            mx.ones((1, 1, 8, 64), dtype=mx.float16),
            mx.full((1, 1, 8, 16), 2.0, dtype=mx.float16),
        )
        c_long[1].update_and_fetch(
            mx.full((1, 1, 8, 48), 3.0, dtype=mx.float16),
            mx.zeros((1, 1, 8, 0), dtype=mx.float16),
        )
        c_short = [KVCache(), KVCache()]
        c_short[0].update_and_fetch(
            mx.full((1, 1, 4, 64), 4.0, dtype=mx.float16),
            mx.full((1, 1, 4, 16), 5.0, dtype=mx.float16),
        )
        c_short[1].update_and_fetch(
            mx.full((1, 1, 4, 48), 6.0, dtype=mx.float16),
            mx.zeros((1, 1, 4, 0), dtype=mx.float16),
        )
        picks = [
            {"prefix_len": 8, "warm_cache": c_long},
            {"prefix_len": 4, "warm_cache": c_short},
            None,
        ]
        out, max_pref = _apc.make_warm_batch_kv_cache_multi(picks, num_layers=2)
        assert max_pref == 8
        assert len(out) == 2
        assert out[0].keys.shape == (3, 1, 8, 64)
        assert out[0].values.shape == (3, 1, 8, 16)
        assert out[1].keys.shape == (3, 1, 8, 48)
        assert out[1].values.shape == (3, 1, 8, 0)
        assert out[0].keys.dtype == mx.float16
        assert out[0].values.dtype == mx.float16
        assert out[1].keys.dtype == mx.float16
        assert out[1].values.dtype == mx.float16
        assert out[0].left_padding.tolist() == [0, 4, 8]
        assert out[0].offset.tolist() == [8, 4, 0]
        assert float(mx.min(out[0].keys[0]).item()) == 1.0
        assert float(mx.max(out[0].values[0]).item()) == 2.0
        assert float(mx.min(out[1].keys[0]).item()) == 3.0
        assert float(mx.max(out[0].keys[1, :, :4]).item()) == 0.0
        assert float(mx.min(out[0].keys[1, :, 4:]).item()) == 4.0
        assert float(mx.min(out[0].values[1, :, 4:]).item()) == 5.0
        assert float(mx.min(out[1].keys[1, :, 4:]).item()) == 6.0
        assert float(mx.max(out[0].keys[2]).item()) == 0.0

        # Single-row paged warm hit detaches from slab via owned_copy so
        # immediate source release under audit NaN-fill keeps values finite.
        with pytest.MonkeyPatch.context() as mp:
            mp.setenv("GMLX_KV_PAGED_AUDIT", "1")
            pool = PagePool(
                num_layers=2,
                page_size=128,
                context_length=256,
                budget_bytes=8 << 20,
                allow_latent=True,
            )
            try:
                lp = pool.create_lease()
                p0 = PagedKVCache.create(pool, lp, 0)
                p1 = PagedKVCache.create(pool, lp, 1)
                k0 = mx.full((1, 1, 8, 64), 7.0, dtype=mx.float16)
                v0 = mx.full((1, 1, 8, 16), 8.0, dtype=mx.float16)
                k1 = mx.full((1, 1, 8, 48), 9.0, dtype=mx.float16)
                v1 = mx.zeros((1, 1, 8, 0), dtype=mx.float16)
                p0.update_and_fetch(k0, v0)
                p1.update_and_fetch(k1, v1)
                out1, pref1 = _apc.make_warm_batch_kv_cache_multi(
                    [{"prefix_len": 8, "warm_cache": [p0, p1]}], num_layers=2
                )
                release_prompt_cache([p0, p1])
                pool.drain()
                mx.eval(out1[0].keys, out1[0].values, out1[1].keys, out1[1].values)
                assert pref1 == 8
                assert not bool(mx.any(mx.isnan(out1[0].keys)).item())
                assert float(mx.min(out1[0].keys).item()) == 7.0
                assert float(mx.max(out1[0].keys).item()) == 7.0
                assert float(mx.min(out1[0].values).item()) == 8.0
                assert float(mx.min(out1[1].keys).item()) == 9.0
                assert out1[1].values.shape == (1, 1, 8, 0)
                assert pool.pool_unclosed_leases == 0
            finally:
                pool.close()

    def test_pin_write_deps_preserved_across_restore_cursor_rollback(self):
        """A retire=False capture after restore_slab_write_dep merges with the
        pre-rollback pinned dep rather than overwriting and dropping it."""
        pool = PagePool(
            num_layers=1,
            page_size=128,
            context_length=256,
            budget_bytes=8 << 20,
        )
        try:
            lease = pool.create_lease()
            pool.bind_layer(
                0,
                [
                    kq.KVStream(1, 8, 1, mx.float16),
                    kq.KVStream(1, 8, 1, mx.float16),
                ],
            )
            pool.admit_lease(lease, 16)
            eid = lease.extent_id
            lid = lease._holder_key

            dep_a = (mx.ones((1,), dtype=mx.float16),)
            pool.note_slab_write(0, eid, dep_a, lease_id=lid)
            dep_b = (mx.full((1,), 2.0, dtype=mx.float16),)
            pool.note_slab_write(0, eid, dep_b, lease_id=lid)
            lease.offset = 16
            lease.committed = 16

            sp_b = pool.capture_span(lease, 16, retire=False)
            assert sp_b is not None
            pool.restore_slab_write_dep(0, eid, lid, dep_a)
            sp_a = pool.capture_span(lease, 8, retire=False)
            assert sp_a is not None

            pool._release_lease_now(lease)
            pinned = pool._last_write_deps.get((0, eid), {}).get(-lid, ())
            assert any(a is dep_b[0] for a in pinned)
            assert any(a is dep_a[0] for a in pinned)

            # Post-snapshot retire=False pin also survives update_layer_slabs +
            # restore_layer_slabs rollback + unretired abort.
            pool.drain()
            pool.admit_lease(lease, 16)
            eid2 = lease.extent_id
            lid2 = lease._holder_key
            dep_c = (mx.full((1,), 3.0, dtype=mx.float16),)
            pool.note_slab_write(0, eid2, dep_c, lease_id=lid2)
            lease.offset = 16
            lease.committed = 16
            snap2 = pool.snapshot_layer_slabs(0)
            sp_c = pool.capture_span(lease, 16, retire=False)
            assert sp_c is not None
            pool.update_layer_slabs(
                0,
                [pool._extents[eid2].slabs[0]],
                writer_leases=frozenset((lid2,)),
            )
            pool.restore_layer_slabs(0, snap2, frozenset((lid2,)))
            pool._release_lease_now(lease)
            pinned2 = pool._last_write_deps.get((0, eid2), {}).get(-lid2, ())
            assert any(a is dep_c[0] for a in pinned2)

            pool.drain()
            assert not pool._last_write_deps
            assert not pool._rolled_back_pins
            sp_c.release()
            sp_a.release()
            sp_b.release()
            lease.release()
            assert pool.pool_unclosed_leases == 0
        finally:
            pool.close()

    def test_extend_cache_rollback_undoes_unmodified_cachelist_sibling_on_demotion(
        self,
    ):
        """When _reconcile_paged_extend_pair rebuilds a CacheList because one
        child demoted and a later layer fails, the un-demoted original sibling
        inside the rebuilt CacheList is rolled back to its original width."""
        from gmlx.cache.paged_kv import PagedBatchKVCache

        pool = PagePool(
            num_layers=1,
            page_size=128,
            context_length=256,
            budget_bytes=8 << 20,
            supports_paged_view=False,
            allow_latent=True,
        )
        try:
            la = pool.create_lease()
            ra = PagedKVCache.create(pool, la, 0)
            ra.update_and_fetch(
                mx.ones((1, 1, 4, 8), dtype=mx.float16),
                mx.zeros((1, 1, 4, 0), dtype=mx.float16),
            )
            pa = PagedBatchKVCache(pool, 0, [ra])
            sib_a = BatchKVCache([0])
            sib_a.update_and_fetch(
                mx.ones((1, 1, 4, 8), dtype=mx.float16),
                mx.ones((1, 1, 4, 8), dtype=mx.float16),
            )

            lb = pool.create_lease()
            rb = PagedKVCache.create(pool, lb, 0)
            rb.update_and_fetch(
                mx.ones((1, 1, 4, 8), dtype=mx.float16),
                mx.zeros((1, 1, 4, 0), dtype=mx.float16),
            )
            pb = PagedBatchKVCache(pool, 0, [rb])
            sib_b = BatchKVCache([0])
            sib_b.update_and_fetch(
                mx.ones((1, 1, 4, 8), dtype=mx.float16),
                mx.ones((1, 1, 4, 8), dtype=mx.float16),
            )

            class _BoomCache:
                is_batch = True

                def extend(self, _other):
                    raise RuntimeError("injected layer 1 failure")

            with pytest.raises(RuntimeError, match="injected layer 1 failure"):
                _ar._extend_cache(
                    [CacheList(pa, sib_a), _BoomCache()],
                    [CacheList(pb, sib_b), _BoomCache()],
                )
            # sib_a must have been rolled back from batch width 2 to 1.
            assert int(sib_a.keys.shape[0]) == 1
            release_prompt_cache([CacheList(pa, sib_a)])
            release_prompt_cache([CacheList(pb, sib_b)])
            assert pool.pool_unclosed_leases == 0
        finally:
            pool.close()


class TestPagedM6ReviewRegressions:
    def test_restore_dense_oom_preserves_msa_nemochonk_and_qsa(self, monkeypatch):
        """Dense fallback inside restore_dense_* keeps all input tensors and
        offset without mutating lease.committed on the released lease."""
        k = mx.random.normal((1, 2, 12, 32)).astype(mx.float16)
        v = mx.random.normal((1, 2, 12, 32)).astype(mx.float16)
        ik4 = mx.random.normal((1, 1, 12, 16)).astype(mx.float16)
        ik3 = ik4[:, 0, :, :]
        pos = mx.broadcast_to(mx.arange(12, dtype=mx.int32)[None, None, :], (3, 1, 12))
        mx.eval(k, v, ik4, ik3, pos)

        def _oom_admit(*_args, **_kwargs):
            raise PagePoolOutOfMemoryError("injected oom")

        # PagedMSAKVCache
        pm = PagePool(
            num_layers=1, page_size=128, context_length=256,
            budget_bytes=8 << 20, allow_latent=True,
        )
        try:
            lm = pm.create_lease()
            cm = PagedMSAKVCache.create(pm, lm, 0)
            monkeypatch.setattr(pm, "admit_lease", _oom_admit)
            cm.restore_dense_msa(k, v, ik4, 12)
            assert cm._dense_fallback
            assert cm.offset == 12
            assert lm.committed == 0
            assert _max_abs_diff(cm.keys, k) == 0.0
            assert _max_abs_diff(cm.values, v) == 0.0
            assert _max_abs_diff(cm.ik, ik4) == 0.0
            assert pm.pool_unclosed_leases == 0
        finally:
            pm.close()

        # PagedNemochonkAttnCache
        pn = PagePool(
            num_layers=1, page_size=128, context_length=256,
            budget_bytes=8 << 20, allow_latent=True,
        )
        try:
            ln = pn.create_lease()
            cn = PagedNemochonkAttnCache.create(pn, ln, 0)
            monkeypatch.setattr(pn, "admit_lease", _oom_admit)
            cn.restore_dense_nemochonk(k, v, ik3, 12)
            assert cn._dense_fallback
            assert cn.offset == 12
            assert ln.committed == 0
            nk, nv = cn.kv_full()
            assert _max_abs_diff(nk, k) == 0.0
            assert _max_abs_diff(nv, v) == 0.0
            assert _max_abs_diff(cn.ik_full(), ik3) == 0.0
            assert pn.pool_unclosed_leases == 0
        finally:
            pn.close()

        # PagedQSAKVCache
        pq = PagePool(
            num_layers=1, page_size=128, context_length=256,
            budget_bytes=8 << 20, pool_kind="qsa",
        )
        try:
            lq = pq.create_lease()
            cq = PagedQSAKVCache.create(pq, lq, 0, ratio=4)
            monkeypatch.setattr(pq, "admit_lease", _oom_admit)
            cq.restore_dense_qsa(k, v, ik3, 12, pos=pos)
            assert cq._dense_fallback
            assert cq.offset == 12
            assert lq.committed == 0
            assert cq._dense.n_blocks == 0
            qk, qv = cq.kv_full()
            assert _max_abs_diff(qk, k) == 0.0
            assert _max_abs_diff(qv, v) == 0.0
            assert _max_abs_diff(cq.ik_full(), ik3) == 0.0
            assert cq.pos is not None
            assert _max_abs_diff(cq.pos[:, :, : cq.offset], pos) == 0.0
            assert len(cq.state) == 4
            assert _max_abs_diff(cq.state[3], pos) == 0.0
            assert pq.pool_unclosed_leases == 0
        finally:
            pq.close()

        # Genuine full-pool 3-layer PagedMSAKVCache stack (no monkeypatch):
        # fill all MAX_EXTENTS slots with 1-page live leases so no free pages
        # or extent slots remain, then verify all 3 layers fall back to dense
        # and keep offset 12 with exact tensors.
        from gmlx.cache.page_pool import MAX_EXTENTS

        pm_full = PagePool(
            num_layers=3,
            page_size=128,
            context_length=256,
            budget_bytes=256 << 20,
            allow_latent=True,
        )
        pm_full.extent_schedule = lambda: [1] * MAX_EXTENTS  # type: ignore[method-assign]
        pm_full._headroom_fn = lambda: 0
        try:
            k_pg = mx.zeros((1, 2, 128, 32), dtype=mx.float16)
            v_pg = mx.zeros((1, 2, 128, 32), dtype=mx.float16)
            ik_pg = mx.zeros((1, 1, 128, 16), dtype=mx.float16)
            mx.eval(k_pg, v_pg, ik_pg)
            holds = []
            for _ in range(MAX_EXTENTS):
                l_hold = pm_full.create_lease()
                c_hold = PagedMSAKVCache.create(pm_full, l_hold, 0)
                c_hold.update_and_fetch_msa(k_pg, v_pg, ik_pg)
                holds.append(c_hold)
            assert all(e is not None for e in pm_full._extents)
            assert pm_full.free_page_count() == 0

            l_stack = pm_full.create_lease()
            stack = [PagedMSAKVCache.create(pm_full, l_stack, li) for li in range(3)]
            for c_l in stack:
                c_l.restore_dense_msa(k, v, ik4, 12)
            assert [c_l.offset for c_l in stack] == [12, 12, 12]
            assert all(c_l._dense_fallback for c_l in stack)
            for c_l in stack:
                assert _max_abs_diff(c_l.keys, k) == 0.0
                assert _max_abs_diff(c_l.values, v) == 0.0
                assert _max_abs_diff(c_l.ik, ik4) == 0.0
            assert l_stack.committed == 0
            release_prompt_cache([*holds, *stack])
            assert pm_full.pool_unclosed_leases == 0
        finally:
            pm_full.close()

    def test_split_run_multi_extent_deps_rollback_and_pin_cap(self):
        """note_extra_deps spans every extent of a split-run lease,
        capture_span(retire=False) pins them, restore_cursor removes aborted
        deps without touching sibling rows, and >=32 pin cap clears
        _rolled_back_pins."""
        from gmlx.cache.page_pool import decode_page_id

        pool = PagePool(
            num_layers=1, page_size=128, context_length=512,
            budget_bytes=16 << 20, allow_latent=True,
        )
        _configure_pool_geometry(pool, 1)
        try:
            pool.bind_layer(
                0,
                [
                    kq.KVStream(1, 8, 1, mx.float16),
                    kq.KVStream(1, 8, 1, mx.float16),
                ],
            )
            l_split = pool.create_lease()
            c_split = PagedKVCache.create(pool, l_split, 0)
            k = mx.ones((1, 1, 140, 8), dtype=mx.float16)
            v = mx.ones((1, 1, 140, 8), dtype=mx.float16)
            mx.eval(k, v)
            c_split.update_and_fetch(k, v)
            assert not l_split.single_run
            eids = tuple(dict.fromkeys(decode_page_id(p)[0] for p in l_split.pages))
            assert len(eids) >= 2

            # Sibling single-run lease sharing extent 0 check: add dep on another lease.
            other_dep = mx.full((1,), 5.0, dtype=mx.float16)
            other_lid = -999999
            pool.note_slab_write(0, eids[0], (other_dep,), lease_id=other_lid)

            snap = c_split.snapshot_cursor()
            poison = mx.full((1,), 9.0, dtype=mx.float16)
            c_split.note_extra_deps([poison])
            for eid in eids:
                bucket = pool._last_write_deps.get((0, eid), {})
                assert any(
                    a is poison for a in bucket.get(l_split._holder_key, ())
                )
            # Pinning via capture_span(retire=False) pins across all extents.
            sp = pool.capture_span(l_split, 140, retire=False)
            assert sp is not None
            pos_key = -l_split._holder_key
            for eid in eids:
                bucket = pool._last_write_deps.get((0, eid), {})
                assert any(a is poison for a in bucket.get(pos_key, ()))
            # Rollback removes poison from l_split._holder_key on all extents
            # while leaving other_lid untouched.
            c_split.restore_cursor(snap)
            for eid in eids:
                bucket = pool._last_write_deps.get((0, eid), {})
                assert not any(
                    a is poison for a in bucket.get(l_split._holder_key, ())
                )
            assert any(
                a is other_dep
                for a in pool._last_write_deps.get((0, eids[0]), {}).get(other_lid, ())
            )

            # Evict >=32 pinned epochs and verify _rolled_back_pins entries drop.
            eid0 = eids[0]
            bucket0 = pool._last_write_deps.setdefault((0, eid0), {})
            for pk in range(1, 35):
                bucket0[pk] = (mx.full((1,), float(pk), dtype=mx.float16),)
                pool._rolled_back_pins.add((0, eid0, pk))
            bucket0[l_split._holder_key] = (mx.ones((1,), dtype=mx.float16),)
            with pool._lock:
                pool._pin_lease_write_deps_locked(l_split)
            remaining = [k for k in bucket0 if k > 0 and k != pos_key]
            assert len(remaining) == 16
            for old_k in range(1, 19):
                assert (0, eid0, old_k) not in pool._rolled_back_pins

            sp.release()
            release_prompt_cache([c_split])
            pool.drain()
            assert pool.pool_unclosed_leases == 0
        finally:
            pool.close()

    def test_snap_assemble_preserves_hy_v4_hy_v4_flash_and_msa(self):
        """_snap_assemble keeps PagedHyV4KVCache, PagedHyV4FlashKVCache
        (including _v_dtype and custom merge), and PagedMSAKVCache / dense
        MSAKVCache (including 4-D ik) intact without slab aliasing."""
        from gmlx.cache.paged_latent import (
            PagedHyV4FlashKVCache,
            PagedHyV4KVCache,
        )

        pool = PagePool(
            num_layers=3, page_size=128, context_length=256,
            budget_bytes=16 << 20, allow_latent=True,
        )
        try:
            l0 = pool.create_lease()
            hv4 = PagedHyV4KVCache.create(pool, l0, 0)
            hvf = PagedHyV4FlashKVCache.create(pool, l0, 1)
            msa = PagedMSAKVCache.create(pool, l0, 2)
            kl = mx.random.normal((1, 1, 16, 32)).astype(mx.float16)
            v0 = mx.zeros((1, 0, 16, 0), dtype=mx.float16)
            km = mx.random.normal((1, 2, 16, 16)).astype(mx.float16)
            vm = mx.random.normal((1, 2, 16, 16)).astype(mx.float16)
            ikm = mx.random.normal((1, 1, 16, 16)).astype(mx.float16)
            mx.eval(kl, v0, km, vm, ikm)
            hv4.update_and_fetch(kl, v0)
            hvf.update_and_fetch(kl, v0)
            msa.update_and_fetch_msa(km, vm, ikm)

            assembled = _snap_assemble([hv4, hvf, msa], [], 12)
            assert assembled is not None
            assert type(assembled[0]) is PagedHyV4KVCache
            assert type(assembled[1]) is PagedHyV4FlashKVCache
            assert type(assembled[2]) is PagedMSAKVCache
            assert object.__getattribute__(assembled[1], "_v_dtype") == mx.float16
            assert assembled[0].offset == 12
            assert assembled[1].offset == 12
            assert assembled[2].offset == 12
            assert _max_abs_diff(assembled[2].ik, ikm[..., :12, :]) == 0.0
            assert ckpt_layout([msa], block_size=16) is None
            release_prompt_cache(assembled)

            # Dense MSAKVCache in _snap_assemble preserves 4-D ik and detaches.
            dm = MSAKVCache()
            dm.update_and_fetch_msa(km, vm, ikm)
            asm_d = _snap_assemble([dm], [], 10)
            assert asm_d is not None and type(asm_d[0]) is MSAKVCache
            assert asm_d[0].offset == 10
            assert _max_abs_diff(asm_d[0].ik, ikm[..., :10, :]) == 0.0
            release_prompt_cache([hv4, hvf, msa])
            assert pool.pool_unclosed_leases == 0
        finally:
            pool.close()

    def test_mixed_nemochonk_batch_append_and_extend_validation(self):
        """Mixed [NemochonkAttnCache, PagedNemochonkAttnCache] runs
        append_batch without AttributeError, and PagedBatch* extend rejects
        mismatched pool/layer/ratio/dense_lift."""
        pool1 = PagePool(
            num_layers=2, page_size=128, context_length=256,
            budget_bytes=8 << 20, allow_latent=True,
        )
        pool2 = PagePool(
            num_layers=1, page_size=128, context_length=256,
            budget_bytes=8 << 20, allow_latent=True,
        )
        try:
            k1 = mx.random.normal((1, 1, 6, 32)).astype(mx.float16)
            v1 = mx.random.normal((1, 1, 6, 32)).astype(mx.float16)
            ik1 = mx.random.normal((1, 6, 16)).astype(mx.float16)
            dc = NemochonkAttnCache()
            dc.append(k1, v1, ik1)
            lp = pool1.create_lease()
            pc = PagedNemochonkAttnCache.create(pool1, lp, 0)
            pc.append(k1, v1, ik1)
            mixed = BatchNemochonkAttnCache([dc, pc])
            mixed.append_batch(
                mx.random.normal((2, 1, 2, 32)).astype(mx.float16),
                mx.random.normal((2, 1, 2, 32)).astype(mx.float16),
                mx.random.normal((2, 2, 16)).astype(mx.float16),
            )
            assert mixed.rows[0].offset == 8
            assert mixed.rows[1].offset == 8

            # Direct extend rejects mismatched pool and layer_idx.
            la = pool1.create_lease()
            ra = PagedNemochonkAttnCache.create(pool1, la, 0)
            ra.append(k1, v1, ik1)
            ba = PagedBatchNemochonkAttnCache(pool1, 0, [ra])
            l_other_layer = pool1.create_lease()
            r_other_layer = PagedNemochonkAttnCache.create(pool1, l_other_layer, 1)
            r_other_layer.append(k1, v1, ik1)
            b_other_layer = PagedBatchNemochonkAttnCache(pool1, 1, [r_other_layer])
            l_other_pool = pool2.create_lease()
            r_other_pool = PagedNemochonkAttnCache.create(pool2, l_other_pool, 0)
            r_other_pool.append(k1, v1, ik1)
            b_other_pool = PagedBatchNemochonkAttnCache(pool2, 0, [r_other_pool])
            with pytest.raises(ValueError):
                ba.extend(b_other_layer)
            with pytest.raises(ValueError):
                ba.extend(b_other_pool)

            # _reconcile_paged_extend_pair demotes cross-pool pairs cleanly.
            from gmlx.cache.paged_kv import _reconcile_paged_extend_pair

            out_a, out_b, dem = _reconcile_paged_extend_pair(ba, b_other_pool)
            assert not getattr(out_a, "is_paged_batch", False)
            assert not getattr(out_b, "is_paged_batch", False)
            assert len(dem) == 2
            release_prompt_cache([pc, ba, b_other_layer, b_other_pool])
            assert pool1.pool_unclosed_leases == 0
            assert pool2.pool_unclosed_leases == 0
        finally:
            pool1.close()
            pool2.close()

    def test_qsa_asymmetric_dense_lift_reconcile_and_extend_guard(self):
        """_reconcile_paged_extend_pair reconciles dense_lift=False + True in
        both directions and mixed PagedBatchQSAKVCache pairs cleanly."""
        from gmlx.cache.paged_kv import _reconcile_paged_extend_pair

        pool = PagePool(
            num_layers=1, page_size=128, context_length=256,
            budget_bytes=8 << 20, pool_kind="qsa",
        )
        try:
            k = mx.random.normal((1, 2, 4, 32)).astype(mx.float16)
            v = mx.random.normal((1, 2, 4, 32)).astype(mx.float16)
            ik = mx.random.normal((1, 4, 16)).astype(mx.float16)

            def _mk_paged_qsa(dense_lift: bool):
                l_q = pool.create_lease()
                r_q = PagedQSAKVCache.create(pool, l_q, 0, ratio=4)
                r_q.dense_lift = dense_lift
                r_q.append_qsa(k, v, ik)
                return PagedBatchQSAKVCache(pool, 0, [r_q])

            # 1. Paged(False) + dense BatchQSAKVCache(True)
            pb1 = _mk_paged_qsa(False)
            d1 = QSAKVCache(4)
            d1.dense_lift = True
            d1.append_qsa(k, v, ik)
            bd1 = BatchQSAKVCache([d1])
            oa, ob, dem = _reconcile_paged_extend_pair(pb1, bd1)
            assert type(oa) is BatchKVCache and type(ob) is BatchKVCache
            oa.extend(ob)
            assert int(oa.keys.shape[0]) == 2
            release_prompt_cache(dem)

            # 2. dense BatchQSAKVCache(True) + Paged(False)
            pb2 = _mk_paged_qsa(False)
            d2 = QSAKVCache(4)
            d2.dense_lift = True
            d2.append_qsa(k, v, ik)
            bd2 = BatchQSAKVCache([d2])
            oa2, ob2, dem2 = _reconcile_paged_extend_pair(bd2, pb2)
            assert type(oa2) is BatchKVCache and type(ob2) is BatchKVCache
            oa2.extend(ob2)
            assert int(oa2.keys.shape[0]) == 2
            release_prompt_cache(dem2)

            # 3. Paged(False) + Paged(True): direct extend raises, reconcile lifts.
            pb3a = _mk_paged_qsa(False)
            pb3b = _mk_paged_qsa(True)
            with pytest.raises(ValueError):
                pb3a.extend(pb3b)
            oa3, ob3, dem3 = _reconcile_paged_extend_pair(pb3a, pb3b)
            assert type(oa3) is BatchKVCache and type(ob3) is BatchKVCache
            oa3.extend(ob3)
            assert int(oa3.keys.shape[0]) == 2
            release_prompt_cache(dem3)
            assert pool.pool_unclosed_leases == 0
        finally:
            pool.close()

    def test_raw_pagespan_restore_and_qsa_vlm_disk_roundtrip(self, tmp_path, monkeypatch):
        """Raw PageSpan works on MSA/Nemochonk fallback restore, QSA rejects
        bare PageSpan without has_pos, and QSA VLM has_pos=True survives disk
        checkpoint round-trip."""
        from gmlx.cache.apc_pooling import install_pooling_apc_support
        from gmlx.cache.apc_qsa import install_qsa_apc_support

        k = mx.random.normal((1, 2, 16, 32)).astype(mx.float16)
        v = mx.random.normal((1, 2, 16, 32)).astype(mx.float16)
        ik4 = mx.random.normal((1, 1, 16, 16)).astype(mx.float16)
        ik3 = ik4[:, 0, :, :]
        pos = mx.stack(
            [
                mx.arange(10, 26, dtype=mx.int32),
                mx.arange(20, 36, dtype=mx.int32),
                mx.arange(30, 46, dtype=mx.int32),
            ],
            axis=0,
        )[:, None, :]
        mx.eval(k, v, ik4, ik3, pos)

        pm = PagePool(
            num_layers=1, page_size=128, context_length=256,
            budget_bytes=8 << 20, allow_latent=True,
        )
        try:
            lm1 = pm.create_lease()
            m1 = PagedMSAKVCache.create(pm, lm1, 0)
            m1.update_and_fetch_msa(k, v, ik4)
            sp = pm.capture_span(lm1, 16, retire=False)
            assert sp is not None
            lm2 = pm.create_lease()
            m2 = PagedMSAKVCache.create(pm, lm2, 0)
            m2._fall_back_dense()
            m2.restore_l0_span(sp)
            assert m2.offset == 16
            assert _max_abs_diff(m2.ik, ik4) == 0.0
            sp.release()
            release_prompt_cache([m1, m2])
            assert pm.pool_unclosed_leases == 0
        finally:
            pm.close()

        pn = PagePool(
            num_layers=1, page_size=128, context_length=256,
            budget_bytes=8 << 20, allow_latent=True,
        )
        try:
            ln1 = pn.create_lease()
            n1 = PagedNemochonkAttnCache.create(pn, ln1, 0)
            n1.append(k, v, ik3)
            spn = pn.capture_span(ln1, 16, retire=False)
            assert spn is not None
            ln2 = pn.create_lease()
            n2 = PagedNemochonkAttnCache.create(pn, ln2, 0)
            n2._fall_back_dense()
            n2.restore_l0_span(spn)
            assert n2.offset == 16
            assert _max_abs_diff(n2.ik_full(), ik3) == 0.0
            spn.release()
            release_prompt_cache([n1, n2])
            assert pn.pool_unclosed_leases == 0
        finally:
            pn.close()

        pin_apc_arms(monkeypatch)
        monkeypatch.setattr(_apc, "_kq_pooling_apc", False, raising=False)
        monkeypatch.setattr(_apc, "_kq_qsa_apc", False, raising=False)
        install_pooling_apc_support()
        install_qsa_apc_support()
        model, _ = _build_tiny_qwen4(
            head_dim=32, indexer_head_dim=16, indexer_budget=16, ratio=4
        )
        pq = build_page_pool_for_model(
            model, env={"GMLX_KV_PAGED": "qsa"}, context_length=512
        )
        assert pq is not None
        disk = _apc.DiskBlockStore(str(tmp_path / "qsa_vlm_disk"))
        mgr = GmlxAPCManager(num_blocks=64, block_size=16, disk=disk)
        mgr.memory_reserve_bytes = 0
        mgr._disk_min_free_ram_bytes = 0
        mgr._exact_cache_max = 4
        mgr.kv_pool = pq
        try:
            # Bare PageSpan without has_pos raises TypeError.
            lq1 = pq.create_lease()
            q1 = PagedQSAKVCache.create(pq, lq1, 0, ratio=4)
            q1.append_qsa(k, v, ik3, pos=pos)
            spq = pq.capture_span(lq1, 16, retire=False)
            assert spq is not None
            lq2 = pq.create_lease()
            q2 = PagedQSAKVCache.create(pq, lq2, 0, ratio=4)
            with pytest.raises(TypeError, match="LayerPageSpan"):
                q2.restore_l0_span(spq)
            q2.restore_l0_span(
                LayerPageSpan(spq, 0, kind="qsa", ratio=4, has_pos=True)
            )
            assert _max_abs_diff(q2.pos, pos) == 0.0
            spq.release()
            release_prompt_cache([q1, q2])

            # VLM has_pos=True survives ckpt_store -> disk flush -> clear -> lookup.
            prompt = [(i * 5 + 3) % 60 + 1 for i in range(16)]
            c = make_prompt_cache(model, kv_pool=pq)
            layout = ckpt_layout(c, block_size=16)
            assert layout is not None
            pos_m = mx.stack(
                [
                    mx.arange(5, 21, dtype=mx.int32),
                    mx.arange(15, 31, dtype=mx.int32),
                    mx.arange(25, 41, dtype=mx.int32),
                ],
                axis=0,
            )[:, None, :]
            mx.eval(
                model.model(
                    mx.array([prompt], dtype=mx.int32),
                    cache=c,
                    position_ids=pos_m,
                )
            )
            assert ckpt_store(mgr, prompt, c, extra_hash=0, kind="boundary") == 16
            if mgr.disk is not None:
                mgr.disk.flush()
            mgr.clear()
            warm, hit_p = ckpt_lookup(mgr, prompt + [7], layout=tuple(layout))
            assert hit_p == 16 and warm is not None
            q_src = next(x for x in c if isinstance(x, PagedQSAKVCache))
            q_dst = next(x for x in warm if isinstance(x, PagedQSAKVCache))
            assert q_dst._has_pos is True
            assert q_dst.pos is not None
            assert _max_abs_diff(q_dst.pos, q_src.pos) == 0.0
            release_prompt_cache(c)
            release_prompt_cache(warm)
            mgr.clear()
            assert pq.pool_unclosed_leases == 0
        finally:
            if mgr.disk is not None:
                mgr.disk.close()
            pq.close()

    def test_unattached_pending_offset_sync_qwen4_and_hy_v4_flash(self):
        """When layer 1 has offset=0 while lease.pending_len > 0 from layer 0,
        sync_pending_offset matches a fully attached pending span."""
        from tests.cluster import tiny_families as tf

        model, _ = _build_tiny_qwen4(num_layers=4, head_dim=32, indexer_budget=16, ratio=4)
        pool = build_page_pool_for_model(
            model, env={"GMLX_KV_PAGED": "qsa"}, context_length=512
        )
        assert pool is not None
        try:
            prompt = [(i * 3 + 5) % 60 + 1 for i in range(20)]
            c_src = make_prompt_cache(model, kv_pool=pool)
            mx.eval(model(mx.array([prompt], dtype=mx.int32), cache=c_src))
            q_layers = [x for x in c_src if isinstance(x, PagedQSAKVCache)]
            assert len(q_layers) >= 2
            sp = pool.capture_span(q_layers[0].lease, 20, retire=False)
            assert sp is not None

            c_ref = make_prompt_cache(model, kv_pool=pool)
            c_unatt = make_prompt_cache(model, kv_pool=pool)
            q_ref = [x for x in c_ref if isinstance(x, PagedQSAKVCache)]
            q_unatt = [x for x in c_unatt if isinstance(x, PagedQSAKVCache)]
            for qr in q_ref:
                qr.set_pending_span(sp, 20, has_pos=False, n_blocks=0)
            # Only attach layer 0 on c_unatt so sibling layer 1 starts unattached.
            q_unatt[0].set_pending_span(sp, 20, has_pos=False, n_blocks=0)
            assert q_unatt[1].offset == 0

            # Single-row _attend
            out_ref = model(mx.array([[9]], dtype=mx.int32), cache=c_ref)
            out_unatt = model(mx.array([[9]], dtype=mx.int32), cache=c_unatt)
            mx.eval(out_ref, out_unatt)
            assert _max_abs_diff(out_ref, out_unatt) < 2e-2
            assert q_unatt[1].offset == 21

            sp.release()
            release_prompt_cache(c_src)
            release_prompt_cache(c_ref)
            release_prompt_cache(c_unatt)
            assert pool.pool_unclosed_leases == 0
        finally:
            pool.close()

        # hy_v4_flash unattached pending offset sync (both dense_pool and window_pool).
        from gmlx.cache.page_pool import owned_copy

        def _copy_non_paged(dst, src):
            def _cp(v):
                if isinstance(v, mx.array):
                    return owned_copy(v)
                if isinstance(v, tuple):
                    return tuple(_cp(x) for x in v)
                if isinstance(v, list):
                    return [_cp(x) for x in v]
                return v

            dst.state = _cp(src.state)
            dst.meta_state = _cp(src.meta_state)

        hf_m = tf.build("hy_v4_flash")
        p_hf = build_page_pool_for_model(
            hf_m, env={"GMLX_KV_PAGED": "latent"}, context_length=512
        )
        assert p_hf is not None
        assert p_hf.window_pool is not None
        hs = None
        h_ref = None
        h_un = None
        sp_h = None
        sp_w = None
        try:
            prompt_h = [(i * 5 + 1) % 60 + 1 for i in range(12)]
            hs = make_prompt_cache(hf_m, kv_pool=p_hf)
            mx.eval(hf_m(mx.array([prompt_h], dtype=mx.int32), cache=hs))

            def _iter_leaves(items):
                for item in items:
                    if isinstance(item, CacheList):
                        yield from item.caches
                    else:
                        yield item

            h_dense = [
                x
                for x in _iter_leaves(hs)
                if isinstance(x, PagedKVCache) and not isinstance(x, PagedWindowKVCache)
            ]
            h_win = [
                x for x in _iter_leaves(hs) if isinstance(x, PagedWindowKVCache)
            ]
            assert len(h_dense) >= 2 and len(h_win) >= 2
            sp_h = p_hf.capture_span(h_dense[0].lease, 12, retire=False)
            sp_w = p_hf.window_pool.capture_span(h_win[0].lease, 12, retire=False)
            assert sp_h is not None and sp_w is not None

            h_ref = make_prompt_cache(hf_m, kv_pool=p_hf)
            h_un = make_prompt_cache(hf_m, kv_pool=p_hf)
            attached_d = False
            attached_w = False
            unatt_d_leaves: list[PagedKVCache] = []
            unatt_w_leaves: list[PagedWindowKVCache] = []
            for idx_h in range(len(hs)):
                src_item = hs[idx_h]
                if isinstance(src_item, CacheList):
                    ref_subs = list(h_ref[idx_h].caches)
                    un_subs = list(h_un[idx_h].caches)
                    for sub_i, src_s in enumerate(src_item.caches):
                        if isinstance(src_s, PagedWindowKVCache):
                            ref_subs[sub_i].set_pending_span(sp_w, 12)
                            if not attached_w:
                                un_subs[sub_i].set_pending_span(sp_w, 12)
                                attached_w = True
                            else:
                                unatt_w_leaves.append(un_subs[sub_i])
                        elif isinstance(src_s, PagedKVCache):
                            ref_subs[sub_i].set_pending_span(sp_h, 12)
                            if not attached_d:
                                un_subs[sub_i].set_pending_span(sp_h, 12)
                                attached_d = True
                            else:
                                unatt_d_leaves.append(un_subs[sub_i])
                        else:
                            _copy_non_paged(ref_subs[sub_i], src_s)
                            _copy_non_paged(un_subs[sub_i], src_s)
                elif isinstance(src_item, PagedWindowKVCache):
                    h_ref[idx_h].set_pending_span(sp_w, 12)
                    if not attached_w:
                        h_un[idx_h].set_pending_span(sp_w, 12)
                        attached_w = True
                    else:
                        unatt_w_leaves.append(h_un[idx_h])
                elif isinstance(src_item, PagedKVCache):
                    h_ref[idx_h].set_pending_span(sp_h, 12)
                    if not attached_d:
                        h_un[idx_h].set_pending_span(sp_h, 12)
                        attached_d = True
                    else:
                        unatt_d_leaves.append(h_un[idx_h])
                else:
                    _copy_non_paged(h_ref[idx_h], src_item)
                    _copy_non_paged(h_un[idx_h], src_item)

            assert unatt_d_leaves and unatt_w_leaves
            assert all(x.offset == 0 for x in unatt_d_leaves)
            assert all(x.offset == 0 for x in unatt_w_leaves)
            yr = hf_m(mx.array([[4]], dtype=mx.int32), cache=h_ref)
            yu = hf_m(mx.array([[4]], dtype=mx.int32), cache=h_un)
            mx.eval(yr, yu)
            assert _max_abs_diff(yr, yu) < 2e-2
            assert all(x.offset == 13 for x in unatt_d_leaves)
            assert all(x.offset == 13 for x in unatt_w_leaves)
        finally:
            if sp_h is not None:
                sp_h.release()
            if sp_w is not None:
                sp_w.release()
            if hs is not None:
                release_prompt_cache(hs)
            if h_ref is not None:
                release_prompt_cache(h_ref)
            if h_un is not None:
                release_prompt_cache(h_un)
            for pp in iter_pools(p_hf):
                assert pp.pool_unclosed_leases == 0
            p_hf.close()

    def test_no_grow_detached_copy_qsa_dedup_and_cluster_cachelist_watch(self):
        """Covers paged_no_grow on unbound MSA/Nemochonk/QSA, unadmitted QSA
        _detached_dense_copy, QSA _count_deduplicable_pages == 0, dense-fallback
        snapshot_cursor isolation, and CacheList RemoteSegmentCache watching."""
        from gmlx.cache.paged_kv import paged_no_grow
        from gmlx.cluster.cache import (
            RemoteSegmentCache,
            SegmentRef,
            drop_evicted_prefix_entries,
            watch_prefix_cache,
        )

        # 1. paged_no_grow on unbound MSA and Nemochonk.
        pm = PagePool(
            num_layers=1, page_size=128, context_length=256,
            budget_bytes=8 << 20, allow_latent=True,
        )
        try:
            k = mx.ones((1, 1, 4, 16), dtype=mx.float16)
            v = mx.ones((1, 1, 4, 16), dtype=mx.float16)
            ik4 = mx.ones((1, 1, 4, 8), dtype=mx.float16)
            ik3 = mx.ones((1, 4, 8), dtype=mx.float16)
            cm = PagedMSAKVCache.create(pm, pm.create_lease(), 0)
            with paged_no_grow([cm]):
                with pytest.raises(RuntimeError, match="paged_no_grow"):
                    cm.update_and_fetch_msa(k, v, ik4)
            cn = PagedNemochonkAttnCache.create(pm, pm.create_lease(), 0)
            with paged_no_grow([cn]):
                with pytest.raises(RuntimeError, match="paged_no_grow"):
                    cn.append(k, v, ik3)
            release_prompt_cache([cm, cn])
            assert pm.pool_unclosed_leases == 0
        finally:
            pm.close()

        # 2. Unadmitted QSA _detached_dense_copy stays unadmitted under
        # paged_no_grow, and QSA _count_deduplicable_pages is always 0.
        pq = PagePool(
            num_layers=1, page_size=128, context_length=256,
            budget_bytes=8 << 20, pool_kind="qsa",
        )
        try:
            k = mx.random.normal((1, 2, 16, 32)).astype(mx.float16)
            v = mx.random.normal((1, 2, 16, 32)).astype(mx.float16)
            ik = mx.random.normal((1, 16, 16)).astype(mx.float16)
            mx.eval(k, v, ik)
            l1 = pq.create_lease()
            q1 = PagedQSAKVCache.create(pq, l1, 0, ratio=4)
            q1.append_qsa(k, v, ik)
            sp = pq.capture_span(
                l1, 16, retire=True, salted_page_hashes=(0xBEEF,)
            )
            assert sp is not None
            assert pq._count_deduplicable_pages() == 0

            l_un = pq.create_lease()
            q_un = PagedQSAKVCache.create(pq, l_un, 0, ratio=4)
            q_un.set_pending_span(sp, 16, has_pos=False, n_blocks=0)
            with paged_no_grow([q_un]):
                det = q_un._detached_dense_copy()
            assert not l_un.admitted
            assert det.offset == 16
            assert _max_abs_diff(det.kv_full()[0], k) == 0.0

            # Unadmitted QSA capture_span(retire=True) skips _dedup_candidates.
            sp2 = pq.capture_span(
                l_un, 16, retire=True, salted_page_hashes=(0xCAFE,)
            )
            assert sp2 is not None
            assert id(sp2) not in pq._dedup_candidates

            # Dense-fallback snapshot_cursor copies are isolated from mutation.
            q_fb = PagedQSAKVCache.create(pq, pq.create_lease(), 0, ratio=4)
            q_fb._fall_back_dense()
            q_fb.append_qsa(k, v, ik)
            snap_fb = q_fb.snapshot_cursor()
            q_fb.append_qsa(
                mx.full((1, 2, 4, 32), 7.0, dtype=mx.float16),
                mx.full((1, 2, 4, 32), 7.0, dtype=mx.float16),
                mx.full((1, 4, 16), 7.0, dtype=mx.float16),
            )
            q_fb.restore_cursor(snap_fb)
            assert q_fb.offset == 16
            assert _max_abs_diff(q_fb.kv_full()[0], k) == 0.0

            sp.release()
            sp2.release()
            release_prompt_cache([q1, q_un, q_fb])
            assert pq.pool_unclosed_leases == 0
        finally:
            pq.close()

        # 3. CacheList-wrapped RemoteSegmentCache is watched and evicted.
        watched: list[object] = []

        class _FakeSeg(SegmentRef):
            def watch_prefix_cache(self, mgr_obj):
                watched.append(mgr_obj)

        seg = _FakeSeg()
        rc = RemoteSegmentCache(seg, handle=1)
        mgr = GmlxAPCManager(num_blocks=16, block_size=16)
        mgr._exact_cache_max = 4
        watch_prefix_cache(mgr, [CacheList(rc)])
        assert watched == [mgr]

        class _FakeEntry:
            def __init__(self, caches):
                self.prompt_cache = caches

        with mgr.lock:
            mgr._exact_cache["k"] = _FakeEntry([CacheList(rc)])
        rc.evicted = True
        assert drop_evicted_prefix_entries(mgr, seg) == 1
        assert "k" not in mgr._exact_cache

    def test_qsa_unaligned_checkpoint_finishes_next_block_without_cow(self):
        """Unaligned QSA checkpoints (length % ratio != 0) do not trigger a
        full-row CoW move when finishing the next stream-3 block key past the
        checkpoint's completed blocks, while still CoW-moving if token writes
        or a pinned block overlap shared_bound."""
        from gmlx.cache.paged_kv import prepare_paged_capacity
        from gmlx.models.qwen4_exp import qsa_whole as W

        def _finish(raw: mx.array, _start_b: int) -> mx.array:
            return raw.reshape(1, -1, 4, raw.shape[-1]).mean(axis=2)

        def _qsa_data(n: int, hd: int = 32, idim: int = 16):
            k = mx.random.normal((1, 2, n, hd)).astype(mx.float16)
            v = mx.random.normal((1, 2, n, hd)).astype(mx.float16)
            ik = mx.random.normal((1, n, idim)).astype(mx.float16)
            mx.eval(k, v, ik)
            return k, v, ik

        # 1. Checkpoint lengths 32, 33, 34, 35 on page_size=128, ratio=4.
        for ckpt_len in (32, 33, 34, 35):
            pq = PagePool(
                num_layers=1,
                page_size=128,
                context_length=512,
                budget_bytes=16 << 20,
                pool_kind="qsa",
            )
            try:
                k, v, ik = _qsa_data(40)
                lease = pq.create_lease()
                c = PagedQSAKVCache.create(pq, lease, 0, ratio=4)
                c.append_qsa(
                    k[:, :, :ckpt_len, :],
                    v[:, :, :ckpt_len, :],
                    ik[:, :ckpt_len, :],
                )
                c.ensure_blocks_finished(ckpt_len // 4, _finish)
                sp = pq.capture_span(lease, ckpt_len, retire=False)
                assert sp is not None
                pages_before = list(lease.pages)
                moves_before = pq.pool_moves

                # Token write touching [0, ckpt_len) must still report overlap.
                assert pq.would_overwrite_shared(lease, ckpt_len - 1, ckpt_len)
                assert not pq.would_overwrite_shared(
                    lease, (ckpt_len // 4) * 4, 40, row_granularity=4
                )

                rem = 40 - ckpt_len
                prepare_paged_capacity([c], rem)
                c.append_qsa(
                    k[:, :, ckpt_len:, :],
                    v[:, :, ckpt_len:, :],
                    ik[:, ckpt_len:, :],
                )
                c.ensure_blocks_finished(10, _finish)
                assert pq.pool_moves == moves_before, ckpt_len
                assert list(lease.pages) == pages_before, ckpt_len
                arrs, sp_len = sp.materialize_streams(0, stream_indices=(0, 1, 2))
                assert sp_len == ckpt_len
                assert _max_abs_diff(arrs[0], k[:, :, :ckpt_len, :]) == 0.0
                assert _max_abs_diff(arrs[1], v[:, :, :ckpt_len, :]) == 0.0
                assert (
                    _max_abs_diff(
                        arrs[2].reshape(1, ckpt_len, -1), ik[:, :ckpt_len, :]
                    )
                    == 0.0
                )
                sp.release()
                release_prompt_cache([c])
                assert pq.pool_unclosed_leases == 0
            finally:
                pq.close()

        # 2. Positive block-overlap guard: ckpt_len=36 pins block 8 ([32, 36)).
        pq_pos = PagePool(
            num_layers=1,
            page_size=128,
            context_length=512,
            budget_bytes=16 << 20,
            pool_kind="qsa",
        )
        try:
            k, v, ik = _qsa_data(40)
            lease_p = pq_pos.create_lease()
            c_p = PagedQSAKVCache.create(pq_pos, lease_p, 0, ratio=4)
            c_p.append_qsa(k[:, :, :36, :], v[:, :, :36, :], ik[:, :36, :])
            c_p.ensure_blocks_finished(9, _finish)
            sp_p = pq_pos.capture_span(lease_p, 36, retire=False)
            assert sp_p is not None
            # Simulate finishing block 8 while checkpoint owns [0, 36).
            object.__setattr__(c_p, "_n_blocks", 8)
            assert pq_pos.would_overwrite_shared(
                lease_p, 32, 36, row_granularity=4
            )
            moves_before = pq_pos.pool_moves
            c_p.ensure_blocks_finished(9, _finish)
            assert pq_pos.pool_moves > moves_before
            sp_p.release()
            release_prompt_cache([c_p])
            assert pq_pos.pool_unclosed_leases == 0
        finally:
            pq_pos.close()

        # 3. Page-boundary unaligned length 257 on page_size=256, ratio=4.
        pq_b = PagePool(
            num_layers=1,
            page_size=256,
            context_length=512,
            budget_bytes=16 << 20,
            pool_kind="qsa",
        )
        try:
            k, v, ik = _qsa_data(264)
            lease_b = pq_b.create_lease()
            c_b = PagedQSAKVCache.create(pq_b, lease_b, 0, ratio=4)
            c_b.append_qsa(k[:, :, :257, :], v[:, :, :257, :], ik[:, :257, :])
            c_b.ensure_blocks_finished(257 // 4, _finish)
            sp_b = pq_b.capture_span(lease_b, 257, retire=False)
            assert sp_b is not None
            pages_before = list(lease_b.pages)
            moves_before = pq_b.pool_moves
            prepare_paged_capacity([c_b], 7)
            c_b.append_qsa(k[:, :, 257:, :], v[:, :, 257:, :], ik[:, 257:, :])
            c_b.ensure_blocks_finished(264 // 4, _finish)
            assert pq_b.pool_moves == moves_before
            assert list(lease_b.pages) == pages_before
            arrs_b, len_b = sp_b.materialize_streams(0, stream_indices=(0, 1, 2))
            assert len_b == 257
            assert _max_abs_diff(arrs_b[0], k[:, :, :257, :]) == 0.0
            sp_b.release()
            release_prompt_cache([c_b])
            assert pq_b.pool_unclosed_leases == 0
        finally:
            pq_b.close()

        # 4. qsa_whole.paged_state at off=2057 with retire=False span pinned at 2057.
        pq_w = PagePool(
            num_layers=1,
            page_size=256,
            context_length=4096,
            budget_bytes=128 << 20,
            pool_kind="qsa",
        )
        _configure_pool_geometry(pq_w, 16)
        try:
            k, v, ik = _qsa_data(2057, hd=256, idim=128)
            lease_w = pq_w.create_lease()
            c_w = PagedQSAKVCache.create(pq_w, lease_w, 0, ratio=4)
            c_w.append_qsa(k, v, ik)
            c_w.ensure_blocks_finished(2057 // 4, _finish)
            sp_w = pq_w.capture_span(lease_w, 2057, retire=False)
            assert sp_w is not None
            assert pq_w.would_overwrite_shared(lease_w, 2056, 2060)
            assert not pq_w.would_overwrite_shared(lease_w, 2057, 2061)
            assert not pq_w.would_overwrite_shared(
                lease_w, 514 * 4, (514 + W.MAX_NEW) * 4, row_granularity=4
            )
            attn = types.SimpleNamespace(
                ratio=4, indexer=types.SimpleNamespace(block_topk=512)
            )
            assert W.paged_state(attn, c_w, 4) is not None
            sp_w.release()
            release_prompt_cache([c_w])
            assert pq_w.pool_unclosed_leases == 0
        finally:
            pq_w.close()

    def test_exact_offset_ok_rejects_mismatched_nemochonk_and_kvarn(self):
        """_exact_offset_ok checks int offset == plen on NemochonkAttnCache
        and KVarNKVCache while exempting DS4PoolingCache."""
        from gmlx.cache.kvarn_cache import KVarNKVCache
        from gmlx.models.deepseek_v4.cache import DS4PoolingCache

        mgr = GmlxAPCManager(num_blocks=16, block_size=16)
        mgr._exact_cache_max = 4
        mgr.exact_cache_min_tokens = 1
        tokens16 = list(range(1, 17))
        tokens12 = list(range(1, 13))

        # Build NemochonkAttnCache and KVarNKVCache at offset 12, then check
        # GmlxAPCManager._store_exact_paged -> _exact_offset_ok when mixed with
        # a PagedKVCache (offset 16 vs plen 16 rejected; offset 12 vs plen 12
        # accepted), while DS4PoolingCache (pooled offset 4 != plen 16) passes.
        nemo = NemochonkAttnCache()
        kn = mx.random.normal((1, 2, 12, 32)).astype(mx.float16)
        vn = mx.random.normal((1, 2, 12, 32)).astype(mx.float16)
        ikn = mx.random.normal((1, 12, 16)).astype(mx.float16)
        mx.eval(kn, vn, ikn)
        nemo.append(kn, vn, ikn)
        assert nemo.offset == 12

        kv_n = KVarNKVCache(k_bits=6, v_bits=6, tail_tokens=128, sink_tokens=128)
        kk = mx.random.normal((1, 2, 12, 128)).astype(mx.float16)
        vk = mx.random.normal((1, 2, 12, 128)).astype(mx.float16)
        mx.eval(kk, vk)
        kv_n.update_and_fetch(kk, vk)
        assert kv_n.offset == 12

        pool = PagePool(
            num_layers=1, page_size=128, context_length=256, budget_bytes=8 << 20
        )
        try:
            kp = mx.random.normal((1, 2, 16, 32)).astype(mx.float16)
            vp = mx.random.normal((1, 2, 16, 32)).astype(mx.float16)
            mx.eval(kp, vp)

            l_bad = pool.create_lease()
            c_bad = PagedKVCache.create(pool, l_bad, 0)
            c_bad.update_and_fetch(kp, vp)
            assert mgr.store_exact_cache(tokens16, [c_bad, nemo]) is False
            assert mgr.store_exact_cache(tokens16, [c_bad, kv_n]) is False

            l_12 = pool.create_lease()
            c_12 = PagedKVCache.create(pool, l_12, 0)
            c_12.update_and_fetch(kp[:, :, :12, :], vp[:, :, :12, :])
            assert mgr.store_exact_cache(tokens12, [c_12, nemo]) is True
            assert mgr.store_exact_cache(tokens12, [c_12, kv_n]) is True

            l_ok = pool.create_lease()
            c_ok = PagedKVCache.create(pool, l_ok, 0)
            c_ok.update_and_fetch(kp, vp)
            ds4_p = DS4PoolingCache(ratio=4)
            ds4_p.append_pooled(mx.zeros((1, 4, 16), dtype=mx.float16))
            assert ds4_p.offset == 4
            assert mgr.store_exact_cache(tokens16, [c_ok, ds4_p]) is True

            release_prompt_cache([c_bad, c_12, c_ok])
            mgr.clear()
            assert pool.pool_unclosed_leases == 0
        finally:
            pool.close()

    def test_pipeline_depends_keys_with_paged_caches(self, monkeypatch):
        """pipeline_rank != 0 forwards route cache[-1] dependency tracking
        through depends_keys instead of assigning cache[-1].keys directly."""
        from gmlx._vendor.mlx_lm.models import glm4_moe as glm_lm
        from gmlx._vendor.mlx_lm.models import ministral3 as min_lm
        from gmlx._vendor.mlx_vlm.models.glm4_moe import (
            config as glm_vlm_cfg,
            language as glm_vlm,
        )
        from gmlx._vendor.mlx_vlm.models.ministral3 import (
            config as min_vlm_cfg,
            language as min_vlm,
        )
        from gmlx.models.hy_v3 import model as hy_v3

        sent: list[int] = []

        def _fake_recv(h, _src):
            return h

        def _fake_send(h, dst):
            sent.append(int(dst))
            return h

        def _fake_all_gather(h):
            return h

        monkeypatch.setattr(mx.distributed, "recv_like", _fake_recv)
        monkeypatch.setattr(mx.distributed, "send", _fake_send)
        monkeypatch.setattr(mx.distributed, "all_gather", _fake_all_gather)

        hy_args = hy_v3.ModelArgs(
            model_type="hy_v3",
            vocab_size=32,
            hidden_size=32,
            intermediate_size=64,
            num_hidden_layers=2,
            num_attention_heads=2,
            num_key_value_heads=2,
            head_dim=16,
            num_experts=2,
            num_experts_per_tok=1,
            num_shared_experts=0,
            expert_hidden_dim=32,
            first_k_dense_replace=2,
            rms_norm_eps=1e-5,
            rope_parameters={"rope_theta": 10000.0},
            tie_word_embeddings=True,
        )
        glm_kw = dict(
            model_type="glm4_moe",
            vocab_size=32,
            hidden_size=32,
            intermediate_size=64,
            max_position_embeddings=256,
            moe_intermediate_size=32,
            norm_topk_prob=True,
            num_attention_heads=2,
            n_group=1,
            head_dim=16,
            topk_group=1,
            n_shared_experts=0,
            n_routed_experts=2,
            routed_scaling_factor=1.0,
            num_experts_per_tok=1,
            first_k_dense_replace=2,
            num_hidden_layers=2,
            num_key_value_heads=2,
            rms_norm_eps=1e-5,
            rope_theta=10000.0,
            rope_scaling=None,
            use_qk_norm=True,
            tie_word_embeddings=True,
            attention_bias=False,
            partial_rotary_factor=0.5,
        )
        min_kw = dict(
            model_type="ministral3",
            hidden_size=32,
            num_hidden_layers=2,
            intermediate_size=64,
            num_attention_heads=2,
            rms_norm_eps=1e-5,
            vocab_size=32,
            head_dim=16,
            max_position_embeddings=256,
            num_key_value_heads=2,
            rope_parameters={
                "rope_theta": 10000.0,
                "llama_4_scaling_beta": 0.1,
                "original_max_position_embeddings": 128,
            },
            tie_word_embeddings=True,
            layer_types=["full_attention", "sliding_attention"],
            sliding_window=16,
        )

        cases = [
            ("hy_v3", hy_v3.Model(hy_args).model, "dense"),
            ("glm4_moe_lm", glm_lm.Model(glm_lm.ModelArgs(**glm_kw)).model, "dense"),
            (
                "glm4_moe_vlm",
                glm_vlm.LanguageModel(glm_vlm_cfg.ModelConfig(**glm_kw)).model,
                "dense",
            ),
            (
                "ministral3_lm",
                min_lm.Model(min_lm.ModelArgs(**min_kw)).model,
                "window",
            ),
            (
                "ministral3_vlm",
                min_vlm.LanguageModel(min_vlm_cfg.ModelConfig(**min_kw)).model,
                "window",
            ),
        ]

        x = mx.array([[1, 2, 3]], dtype=mx.int32)
        for name, dec, mode in cases:
            dec.pipeline_rank = 1
            dec.pipeline_size = 2
            dec.start_idx = 0
            dec.end_idx = 2
            pool_d = PagePool(
                num_layers=2, page_size=128, context_length=256, budget_bytes=8 << 20
            )
            pool_w = (
                PagePool(
                    num_layers=1,
                    page_size=128,
                    context_length=256,
                    budget_bytes=8 << 20,
                    pool_kind="window",
                )
                if mode == "window"
                else None
            )
            try:
                if mode == "window":
                    assert pool_w is not None
                    cache = [
                        PagedKVCache.create(pool_d, pool_d.create_lease(), 0),
                        PagedWindowKVCache.create(
                            pool_w,
                            pool_w.create_lease(window_size=16),
                            0,
                            16,
                        ),
                    ]
                else:
                    lease = pool_d.create_lease()
                    cache = [
                        PagedKVCache.create(pool_d, lease, 0),
                        PagedKVCache.create(pool_d, lease, 1),
                    ]
                last_c = cache[-1]
                deps_seen: list[int] = []
                orig_note = last_c.note_extra_deps

                def _spy(arrs, _orig=orig_note, _seen=deps_seen):
                    _seen.append(len(arrs))
                    _orig(arrs)

                monkeypatch.setattr(last_c, "note_extra_deps", _spy)
                sent_before = len(sent)
                out = dec(x, cache=cache)
                mx.eval(out)
                assert len(sent) == sent_before + 1, name
                assert deps_seen and deps_seen[-1] >= 1, name
                release_prompt_cache(cache)
                assert pool_d.pool_unclosed_leases == 0
                if pool_w is not None:
                    assert pool_w.pool_unclosed_leases == 0
            finally:
                pool_d.close()
                if pool_w is not None:
                    pool_w.close()


def test_join_injected_caches_releases_plain_batch_qsa_on_dense_lift():
    """_join_injected_caches releases PagedQSAKVCache leases held by a plain
    BatchQSAKVCache (top-level or inside CacheList) when lifted to BatchKVCache."""
    from gmlx.spec.speculative import _join_injected_caches

    for wrap_cachelist in (False, True):
        pool = PagePool(
            num_layers=1, page_size=128, context_length=512, pool_kind="qsa"
        )
        try:
            k = mx.ones((1, 2, 4, 16), dtype=mx.float16)
            v = mx.ones((1, 2, 4, 16), dtype=mx.float16)
            ik = mx.ones((1, 4, 8), dtype=mx.float16)
            l0, l1 = pool.create_lease(), pool.create_lease()
            r0 = PagedQSAKVCache.create(pool, l0, 0, ratio=4)
            r1 = PagedQSAKVCache.create(pool, l1, 0, ratio=4)
            r0.append_qsa(k, v, ik)
            r1.append_qsa(k, v, ik)
            mx.eval(*r0.pool_eval_arrays(), *r1.pool_eval_arrays())
            live_b = BatchQSAKVCache([r0, r1])
            q_inj = QSAKVCache(4)
            q_inj.dense_lift = True
            q_inj.append_qsa(k, v, ik)
            inj_b = BatchQSAKVCache([q_inj])
            if wrap_cachelist:
                live = [CacheList(live_b)]
                inj = [CacheList(inj_b)]
            else:
                live = [live_b]
                inj = [inj_b]
            _join_injected_caches(live, inj)
            assert l0.released and l1.released
            leaf = live[0].caches[0] if wrap_cachelist else live[0]
            assert type(leaf) is BatchKVCache
            assert leaf.batch_size == 3
            release_prompt_cache(live)
            pool.drain()
            pool.drop_empty_extents()
            assert pool.pool_bytes() == 0
            assert pool.pool_unclosed_leases == 0
        finally:
            pool.close()


def test_apc_manager_releases_cachelist_spans_across_evict_replace_and_clear():
    """APCManager releases LayerPageSpan entries inside CacheList on key
    replacement, LRU eviction, _make_room, clear(), and refuses evicted remote
    stand-ins inside CacheList."""
    pool = PagePool(
        num_layers=1, page_size=128, context_length=512, pool_kind="dense"
    )
    mgr = _apc.APCManager(
        num_blocks=4,
        block_size=16,
    )
    mgr._exact_cache_max = 1
    mgr.exact_cache_min_tokens = 1
    mgr.memory_max_bytes = 1 << 20
    try:
        k = mx.ones((1, 2, 16, 16), dtype=mx.float16)
        v = mx.ones((1, 2, 16, 16), dtype=mx.float16)

        def _make_entry():
            lease = pool.create_lease()
            c = PagedKVCache.create(pool, lease, 0)
            c.update_and_fetch(k, v)
            mx.eval(*c.pool_eval_arrays())
            sp = pool.capture_span(lease, 16, retire=True)
            assert sp is not None
            lease.release()
            pad = KVCache()
            pad.keys = mx.zeros((1, 2, 16, 16), dtype=mx.float16)
            pad.values = mx.zeros((1, 2, 16, 16), dtype=mx.float16)
            pad.offset = 16
            return sp, [CacheList(LayerPageSpan(sp, 0), pad)]

        t1 = tuple(range(16))
        t2 = tuple(range(16, 32))
        sp1, e1 = _make_entry()
        sp1_rep, e1_rep = _make_entry()
        sp2, e2 = _make_entry()

        assert mgr.store_exact_cache(t1, e1, materialize=[])
        assert not sp1.is_released
        # Key replacement releases sp1 inside CacheList.
        assert mgr.store_exact_cache(t1, e1_rep, materialize=[])
        assert sp1.is_released
        assert not sp1_rep.is_released
        # LRU eviction releases sp1_rep inside CacheList.
        assert mgr.store_exact_cache(t2, e2, materialize=[])
        assert sp1_rep.is_released
        assert not sp2.is_released
        # _make_room eviction releases sp2 inside CacheList.
        prev_max = mgr.memory_max_bytes
        mgr.memory_max_bytes = 0
        mgr._make_room(1024)
        assert sp2.is_released
        mgr.memory_max_bytes = prev_max
        # clear() releases spans inside CacheList.
        sp3, e3 = _make_entry()
        assert mgr.store_exact_cache(t1, e3, materialize=[])
        mgr.clear()
        assert sp3.is_released
        # Evicted cluster_remote leaf inside CacheList is rejected.
        remote = types.SimpleNamespace(
            cluster_remote=True, evicted=True, nbytes=0
        )
        assert not mgr.store_exact_cache(
            t2, [CacheList(remote)], materialize=[]
        )
        # GmlxAPCManager evict_bytes and clear release CacheList spans too.
        gmgr = GmlxAPCManager(num_blocks=4, block_size=16)
        gmgr._exact_cache_max = 1
        gmgr.exact_cache_min_tokens = 1
        gmgr.memory_max_bytes = 1 << 20
        gmgr.kv_pool = pool
        sp4, e4 = _make_entry()
        assert gmgr.store_exact_cache(t1, e4, materialize=[])
        gmgr.evict_bytes(1 << 20, include_paged=False)
        assert sp4.is_released
        sp5, e5 = _make_entry()
        assert gmgr.store_exact_cache(t2, e5, materialize=[])
        gmgr.clear()
        assert sp5.is_released
        pool.drain()
        pool.drop_empty_extents()
        assert pool.pool_bytes() == 0
        assert pool.pool_unclosed_leases == 0
    finally:
        pool.close()


def test_unattached_pending_qsa_and_window_siblings_sync_metadata():
    """Unattached PagedQSAKVCache siblings sync _has_pos and exact _n_blocks
    (0 at dense depth, >0 when finished), and unattached PagedWindowKVCache
    siblings preserve per-layer valid_start_pos without blocking trim()."""
    # Part A: QSA _has_pos and exact _n_blocks sync.
    qpool = PagePool(
        num_layers=2, page_size=128, context_length=512, pool_kind="qsa"
    )
    try:
        k = mx.ones((1, 2, 12, 16), dtype=mx.float16)
        v = mx.ones((1, 2, 12, 16), dtype=mx.float16)
        ik = mx.ones((1, 12, 8), dtype=mx.float16)
        base = mx.arange(12, dtype=mx.int32)
        pos = mx.stack([100 + base, 200 + base, 300 + base], axis=0)[:, None, :]

        l_src = qpool.create_lease()
        s0 = PagedQSAKVCache.create(qpool, l_src, 0, ratio=4)
        s1 = PagedQSAKVCache.create(qpool, l_src, 1, ratio=4)
        s0.append_qsa(k, v, ik, pos=pos)
        s1.append_qsa(k, v, ik, pos=pos)
        mx.eval(*s0.pool_eval_arrays(), *s1.pool_eval_arrays())
        assert s0._n_blocks == 0 and s1._n_blocks == 0
        sp = qpool.capture_span(l_src, 12, retire=True)
        assert sp is not None
        l_src.release()

        # sync_pending_offset preserves _has_pos=True and _n_blocks=0.
        l_sync = qpool.create_lease()
        n0 = PagedQSAKVCache.create(qpool, l_sync, 0, ratio=4)
        n1 = PagedQSAKVCache.create(qpool, l_sync, 1, ratio=4)
        n0.set_pending_span(sp, 12, has_pos=True, n_blocks=0)
        assert n1.sync_pending_offset() == 12
        assert n1._has_pos is True
        assert n1._n_blocks == 0
        l_sync.release()

        # admit_lease preserves _has_pos=True (3D mrope intact after text append)
        # and keeps _n_blocks=0 at dense depth.
        l_adm = qpool.create_lease()
        m0 = PagedQSAKVCache.create(qpool, l_adm, 0, ratio=4)
        m1 = PagedQSAKVCache.create(qpool, l_adm, 1, ratio=4)
        m0.set_pending_span(sp, 12, has_pos=True, n_blocks=0)
        qpool.admit_lease(l_adm, 16)
        assert m1.offset == 12
        assert m1._has_pos is True
        assert m1._n_blocks == 0
        m1.append_qsa(k[:, :, :2, :], v[:, :, :2, :], ik[:, :2, :], pos=None)
        mx.eval(*m1.pool_eval_arrays())
        assert m1.pos is not None
        assert mx.array_equal(m1.pos[:, :, :12], pos).item()
        l_adm.release()

        # When the span carries finished blocks (n_blocks=2), both paths sync 2.
        l_nb = qpool.create_lease()
        b0 = PagedQSAKVCache.create(qpool, l_nb, 0, ratio=4)
        b1 = PagedQSAKVCache.create(qpool, l_nb, 1, ratio=4)
        b0.set_pending_span(sp, 12, has_pos=False, n_blocks=2)
        assert b1.sync_pending_offset() == 12
        assert b1._n_blocks == 2
        l_nb.release()

        l_nb2 = qpool.create_lease()
        c0 = PagedQSAKVCache.create(qpool, l_nb2, 0, ratio=4)
        c1 = PagedQSAKVCache.create(qpool, l_nb2, 1, ratio=4)
        c0.set_pending_span(sp, 12, has_pos=False, n_blocks=2)
        qpool.admit_lease(l_nb2, 16)
        assert c1.offset == 12
        assert c1._n_blocks == 2
        l_nb2.release()
        sp.release()
        qpool.drain()
        qpool.drop_empty_extents()
        assert qpool.pool_bytes() == 0
    finally:
        qpool.close()

    # Part B: Window per-layer valid_start_pos sync without blocking trim().
    wpool = PagePool(
        num_layers=2, page_size=128, context_length=512, pool_kind="window"
    )
    try:
        kw = mx.ones((1, 2, 320, 16), dtype=mx.float16)
        vw = mx.ones((1, 2, 320, 16), dtype=mx.float16)
        lw = wpool.create_lease(window_size=128)
        w0 = PagedWindowKVCache.create(wpool, lw, 0, 128)
        w1 = PagedWindowKVCache.create(wpool, lw, 1, 128)
        w0.update_and_fetch(kw, vw)
        w1.update_and_fetch(kw, vw)
        mx.eval(*w0.pool_eval_arrays(), *w1.pool_eval_arrays())
        wsp = wpool.capture_span(lw, 320, retire=True)
        assert wsp is not None
        object.__setattr__(wsp, "window_start_pos", 128)
        object.__setattr__(wsp, "valid_start_pos", 128)
        object.__setattr__(wsp, "_layer_valid_start_pos", {0: 128, 1: 140})
        lw.release()

        ls1 = wpool.create_lease(window_size=128)
        nw0 = PagedWindowKVCache.create(wpool, ls1, 0, 128)
        nw1 = PagedWindowKVCache.create(wpool, ls1, 1, 128)
        nw0.set_pending_span(wsp, 320)
        assert nw1.sync_pending_offset() == 320
        assert nw1.valid_start_pos == 140
        ls1.release()

        ls2 = wpool.create_lease(window_size=128)
        mw0 = PagedWindowKVCache.create(wpool, ls2, 0, 128)
        mw1 = PagedWindowKVCache.create(wpool, ls2, 1, 128)
        mw0.set_pending_span(wsp, 320)
        wpool.admit_lease(ls2, 320)
        assert mw1.offset == 320
        assert mw1.valid_start_pos == 140
        assert mw0.trim(150) == 64
        assert mw0.offset == 256
        ls2.release()
        wsp.release()
        wpool.drain()
        wpool.drop_empty_extents()
        assert wpool.pool_bytes() == 0
    finally:
        wpool.close()


def test_depends_keys_all_paged_and_dense_cache_types():
    """depends_keys attaches dependencies cleanly across CacheList, paged and
    dense quantized, KVarN, QSA, and Nemochonk caches without leaking deps or
    corrupting tuple/tail ownership."""
    from gmlx.cache.kv_append import depends_keys
    from gmlx.cache.kv_cache import QuantizedKVCache
    from gmlx.cache.kvarn_cache import KVarNKVCache
    from gmlx.cache.paged_kvarn import PagedBatchKVarNKVCache, PagedKVarNKVCache
    from gmlx.cache.paged_quant import (
        PagedBatchQuantizedKVCache,
        PagedQuantizedKVCache,
    )

    h = mx.ones((1, 2), dtype=mx.float32)

    # 1. CacheList unwraps to caches[-1].
    kv_leaf = KVCache()
    kv_leaf.update_and_fetch(
        mx.ones((1, 2, 4, 8), dtype=mx.float16),
        mx.ones((1, 2, 4, 8), dtype=mx.float16),
    )
    depends_keys(CacheList(kv_leaf), h)
    mx.eval(kv_leaf.keys)

    # 2. Dense QuantizedKVCache preserves tuple keys.
    dq = QuantizedKVCache(group_size=32, bits=8)
    dq.update_and_fetch(
        mx.ones((1, 2, 4, 32), dtype=mx.float16),
        mx.ones((1, 2, 4, 32), dtype=mx.float16),
    )
    depends_keys(dq, h)
    assert isinstance(dq.keys, tuple) and len(dq.keys) == 3
    mx.eval(*dq.keys)

    # 3. Dense KVarNKVCache wraps stage_k without AttributeError.
    dkv = KVarNKVCache(k_bits=6, v_bits=6, tail_tokens=256, sink_tokens=128)
    dkv.stage_k = mx.zeros((1, 2, 256, 128), dtype=mx.float16)
    prev_sk = dkv.stage_k
    depends_keys(dkv, h)
    assert dkv.stage_k is not prev_sk
    mx.eval(dkv.stage_k)

    # 4. Dense QSAKVCache & NemochonkAttnCache wrap _kt/_kb without folding tail.
    for cls_c, is_qsa in ((QSAKVCache, True), (NemochonkAttnCache, False)):
        c_b = cls_c(4) if is_qsa else cls_c()
        k4 = mx.ones((1, 2, 4, 16), dtype=mx.float16)
        v4 = mx.ones((1, 2, 4, 16), dtype=mx.float16)
        ik4 = mx.ones((1, 4, 8), dtype=mx.float16)
        if is_qsa:
            c_b.append_qsa(k4, v4, ik4)
        else:
            c_b.append(k4, v4, ik4)
        prev_kb = c_b._kb
        depends_keys(c_b, h)
        assert c_b._kb is not prev_kb
        if is_qsa:
            c_b.append_qsa(k4[:, :, :1, :], v4[:, :, :1, :], ik4[:, :1, :])
        else:
            c_b.append(k4[:, :, :1, :], v4[:, :, :1, :], ik4[:, :1, :])
        assert c_b._tl == 1
        prev_kt = c_b._kt
        depends_keys(c_b, h)
        assert c_b._kt is not prev_kt
        assert c_b._tail_own is not None and c_b._tail_own[1] is c_b._kt
        assert c_b._tl == 1
        mx.eval(c_b._kt)

    # 5. PagedQuantizedKVCache & PagedBatchQuantizedKVCache.
    qp_d = PagePool(
        num_layers=1,
        page_size=128,
        context_length=512,
        pool_kind="dense",
        kv_quant_config={"bits": 8, "group_size": 64},
    )
    try:
        lq = qp_d.create_lease()
        pq = PagedQuantizedKVCache.create(qp_d, lq, 0, group_size=64, bits=8)
        kq64 = mx.ones((1, 2, 4, 64), dtype=mx.float16)
        vq64 = mx.ones((1, 2, 4, 64), dtype=mx.float16)
        pq.update_and_fetch(kq64, vq64)
        mx.eval(*pq.pool_eval_arrays())
        depends_keys(pq, h)
        assert len(object.__getattribute__(pq, "_split_deps")) >= 1
        pq.update_and_fetch(kq64[:, :, :1, :], vq64[:, :, :1, :])
        assert object.__getattribute__(pq, "_split_deps") == []
        mx.eval(*pq.pool_eval_arrays())
        pbq = PagedBatchQuantizedKVCache(
            qp_d, 0, [pq], group_size=64, bits=8
        )
        depends_keys(pbq, h)
        pbq_empty = PagedBatchQuantizedKVCache(
            qp_d, 0, [], group_size=64, bits=8
        )
        depends_keys(pbq_empty, h)
        assert len(object.__getattribute__(pbq_empty, "_extra_deps")) == 1
        lq.release()
    finally:
        qp_d.close()

    # 6. PagedKVarNKVCache & PagedBatchKVarNKVCache.
    kp = PagePool(
        num_layers=1,
        page_size=128,
        context_length=512,
        pool_kind="kvarn",
    )
    try:
        lk = kp.create_lease()
        pk = PagedKVarNKVCache.create(
            kp, lk, 0, k_bits=6, v_bits=6, tail_tokens=256, sink_tokens=128
        )
        pk._alloc_side_buffers(2, 128)
        prev_psk = pk.stage_k
        depends_keys(pk, h)
        assert pk.stage_k is not prev_psk
        assert pk._split_deps == []
        if mx.metal.is_available() and mx.default_device().type == mx.DeviceType.gpu:
            kk = mx.ones((1, 2, 4, 128), dtype=mx.float16)
            vk = mx.ones((1, 2, 4, 128), dtype=mx.float16)
            pk.update_and_fetch(kk, vk)
            depends_keys(pk, h)
            pk.update_and_fetch(kk[:, :, :1, :], vk[:, :, :1, :])
            assert pk._split_deps == []
            mx.eval(*pk.pool_eval_arrays())
        pbk = PagedBatchKVarNKVCache(
            kp, 0, [lk], [0], k_bits=6, v_bits=6, tail_tokens=256, sink_tokens=128
        )
        pbk._alloc(1, 2, 128)
        prev_pbsk = pbk.stage_k
        depends_keys(pbk, h)
        assert pbk.stage_k is not prev_pbsk
        assert pbk._batch_deps == []
        lk.release()
    finally:
        kp.close()

    # 7. PagedBatchQSAKVCache & PagedBatchNemochonkAttnCache.
    qsp = PagePool(
        num_layers=1, page_size=128, context_length=512, pool_kind="qsa"
    )
    npool = PagePool(
        num_layers=1,
        page_size=128,
        context_length=512,
        pool_kind="dense",
        allow_latent=True,
    )
    try:
        k4 = mx.ones((1, 2, 4, 16), dtype=mx.float16)
        v4 = mx.ones((1, 2, 4, 16), dtype=mx.float16)
        ik4 = mx.ones((1, 4, 8), dtype=mx.float16)
        lqs = qsp.create_lease()
        pqsa = PagedQSAKVCache.create(qsp, lqs, 0, ratio=4)
        pqsa.append_qsa(k4, v4, ik4)
        mx.eval(*pqsa.pool_eval_arrays())
        pbqsa = PagedBatchQSAKVCache(qsp, 0, [pqsa])
        depends_keys(pbqsa, h)
        assert len(object.__getattribute__(pqsa, "_split_deps")) >= 1
        pbqsa_empty = PagedBatchQSAKVCache(qsp, 0, [])
        depends_keys(pbqsa_empty, h)
        assert len(pbqsa_empty._extra_deps) == 1
        lqs.release()

        lnm = npool.create_lease()
        pnm = PagedNemochonkAttnCache.create(npool, lnm, 0)
        pnm.append(k4, v4, ik4)
        mx.eval(*pnm.pool_eval_arrays())
        pbnm = PagedBatchNemochonkAttnCache(npool, 0, [pnm])
        depends_keys(pbnm, h)
        assert len(object.__getattribute__(pnm, "_split_deps")) >= 1
        pbnm_empty = PagedBatchNemochonkAttnCache(npool, 0, [])
        depends_keys(pbnm_empty, h)
        assert len(pbnm_empty._extra_deps) == 1
        lnm.release()
    finally:
        qsp.close()
        npool.close()


def test_qsa_dense_lift_preserves_prefill_left_pad():
    """Mixing a warm QSA row with a cold left-padded QSA row under dense_lift
    keeps _prefill_left_pad in BatchKVCache.left_padding and offset across
    to_dense_batch, _reconcile_paged_extend_pair, and PagedQSAKVCache.merge."""
    from gmlx.cache.paged_kv import _reconcile_paged_extend_pair

    pool = PagePool(
        num_layers=1, page_size=128, context_length=512, pool_kind="qsa"
    )
    try:
        k = mx.ones((1, 2, 6, 16), dtype=mx.float16)
        v = mx.ones((1, 2, 6, 16), dtype=mx.float16)
        ik = mx.ones((1, 6, 8), dtype=mx.float16)

        def _make_pair():
            l0, l1 = pool.create_lease(), pool.create_lease()
            r0 = PagedQSAKVCache.create(pool, l0, 0, ratio=4)
            r1 = PagedQSAKVCache.create(pool, l1, 0, ratio=4)
            r0.dense_lift = True
            r0.append_qsa(k, v, ik)
            mx.eval(*r0.pool_eval_arrays())
            return PagedBatchQSAKVCache(
                pool, 0, [r0, r1], prefill_left_pad=[0, 4]
            ), (l0, l1)

        # (a) to_dense_batch
        b1, ls1 = _make_pair()
        d1 = b1.to_dense_batch()
        mx.eval(d1.keys, d1.values, d1.left_padding, d1.offset)
        assert type(d1) is BatchKVCache
        assert d1.left_padding.tolist() == [0, 10]
        assert d1.offset.tolist() == [6, -4]
        for ls in ls1:
            ls.release()

        # (b) _reconcile_paged_extend_pair (_lift_qsa_to_batch_kv)
        b2, ls2 = _make_pair()
        d2, _, dem = _reconcile_paged_extend_pair(b2, BatchKVCache([0]))
        mx.eval(d2.keys, d2.values, d2.left_padding, d2.offset)
        assert type(d2) is BatchKVCache
        assert b2 in dem
        assert d2.left_padding.tolist() == [0, 10]
        assert d2.offset.tolist() == [6, -4]
        for ls in ls2:
            ls.release()

        # (c) PagedQSAKVCache.merge
        b3, ls3 = _make_pair()
        d3 = PagedQSAKVCache.merge([b3])
        mx.eval(d3.keys, d3.values, d3.left_padding, d3.offset)
        assert type(d3) is BatchKVCache
        assert d3.left_padding.tolist() == [0, 10]
        assert d3.offset.tolist() == [6, -4]
        for ls in ls3:
            ls.release()

        pool.drain()
        pool.drop_empty_extents()
        assert pool.pool_bytes() == 0
        assert pool.pool_unclosed_leases == 0
    finally:
        pool.close()


def test_restore_dense_kv_oom_leaves_committed_zero_and_mla_one_row_demote():
    """Full-pool OOM in PagedKVCache.restore_dense_kv leaves lease.committed=0,
    and 1-row unpadded MLA BatchKVCache wraps paged then demotes cleanly at B=2."""
    from gmlx.cache.page_pool import MAX_EXTENTS
    from gmlx.cache.paged_kv import _reconcile_paged_extend_pair

    # Part A: full-pool OOM leaves lease.committed == 0.
    pool = PagePool(
        num_layers=1, page_size=128, context_length=512, pool_kind="dense"
    )
    holders = []
    try:
        pool._headroom_fn = lambda: 0
        k = mx.ones((1, 2, 8, 16), dtype=mx.float16)
        v = mx.ones((1, 2, 8, 16), dtype=mx.float16)
        for _ in range(MAX_EXTENTS):
            lh = pool.create_lease()
            ch = PagedKVCache.create(pool, lh, 0)
            ch.update_and_fetch(k, v)
            mx.eval(*ch.pool_eval_arrays())
            holders.append(ch)
        l_oom = pool.create_lease()
        c_oom = PagedKVCache.create(pool, l_oom, 0)
        c_oom.restore_dense_kv(k, v, 8)
        assert c_oom._dense_fallback is True
        assert c_oom.offset == 8
        assert l_oom.committed == 0
        release_prompt_cache([c_oom, *holders])
        pool.drain()
        pool.drop_empty_extents()
        assert pool.pool_bytes() == 0
        assert pool.pool_unclosed_leases == 0
    finally:
        pool.close()

    # Part B: 1-row unpadded MLA wrap -> B=2 extend demotion -> filter.
    mpool = PagePool(
        num_layers=1,
        page_size=128,
        context_length=512,
        pool_kind="dense",
        allow_latent=True,
        supports_paged_view=False,
    )
    try:
        b1 = mpool.wrap_batch_prompt_cache([BatchKVCache([0])], [0])
        b2 = mpool.wrap_batch_prompt_cache([BatchKVCache([0])], [0])
        assert getattr(b1[0], "is_paged_batch", False)
        assert getattr(b2[0], "is_paged_batch", False)
        k_mla = mx.ones((1, 1, 4, 16), dtype=mx.float16)
        v_mla = mx.zeros((1, 1, 4, 0), dtype=mx.float16)
        b1[0].update_and_fetch(k_mla, v_mla)
        b2[0].update_and_fetch(k_mla, v_mla)
        mx.eval(*b1[0].pool_eval_arrays(), *b2[0].pool_eval_arrays())
        da, db, dem = _reconcile_paged_extend_pair(b1[0], b2[0])
        assert type(da) is BatchKVCache and type(db) is BatchKVCache
        assert b1[0] in dem and b2[0] in dem
        da.extend(db)
        assert da.batch_size == 2
        da.filter([0])
        assert da.batch_size == 1
        release_prompt_cache(dem)
        mpool.drain()
        mpool.drop_empty_extents()
        assert mpool.pool_bytes() == 0
        assert mpool.pool_unclosed_leases == 0
    finally:
        mpool.close()


def test_hy_v4_ckpt_layout_declined_and_exact_roundtrip():
    """ckpt_layout declines HyV4/HyV4Flash and their paged subclasses so hybrid
    stacks route to the exact tier, preserving class identity and _v_dtype."""
    from gmlx.cache.paged_latent import PagedHyV4FlashKVCache, PagedHyV4KVCache

    assert ckpt_layout([HyV4KVCache(), RotatingKVCache(max_size=128)], 16) is None
    assert (
        ckpt_layout([HyV4FlashKVCache(), RotatingKVCache(max_size=128)], 16) is None
    )
    pool_l = PagePool(
        num_layers=1,
        page_size=128,
        context_length=512,
        pool_kind="dense",
        allow_latent=True,
    )
    pool_w = PagePool(
        num_layers=1, page_size=128, context_length=512, pool_kind="window"
    )
    try:
        l_h = pool_l.create_lease()
        l_hf = pool_l.create_lease()
        l_w = pool_w.create_lease(window_size=128)
        ph = PagedHyV4KVCache.create(pool_l, l_h, 0)
        phf = PagedHyV4FlashKVCache.create(pool_l, l_hf, 0)
        pw = PagedWindowKVCache.create(pool_w, l_w, 0, 128)
        assert ckpt_layout([ph, pw], 16) is None
        assert ckpt_layout([phf, pw], 16) is None

        k = mx.ones((1, 1, 16, 32), dtype=mx.float16)
        v = mx.zeros((1, 1, 16, 0), dtype=mx.bfloat16)
        mx.eval(k, v)
        phf.update_and_fetch(k, v)
        mx.eval(*phf.pool_eval_arrays())
        mgr = GmlxAPCManager(num_blocks=4, block_size=16)
        mgr._exact_cache_max = 4
        mgr.exact_cache_min_tokens = 1
        mgr.kv_pool = pool_l
        toks = list(range(1, 17))
        assert mgr.store_exact_cache(toks, [phf])
        hit, matched = mgr.lookup_exact_cache(toks + [17])
        assert hit is not None and matched == 16
        assert isinstance(hit[0], PagedHyV4FlashKVCache)
        assert object.__getattribute__(hit[0], "_v_dtype") == mx.bfloat16
        release_prompt_cache(hit)
        mgr.clear()
        release_prompt_cache([ph, phf, pw])
        pool_l.drain()
        pool_l.drop_empty_extents()
        pool_w.drain()
        pool_w.drop_empty_extents()
        assert pool_l.pool_unclosed_leases == 0
        assert pool_w.pool_unclosed_leases == 0
    finally:
        pool_l.close()
        pool_w.close()


def test_disk_block_store_one_stream_zero_width_v_multi_segment(tmp_path):
    """DiskBlockStore strips and restores zero-width MLA values in shard
    metadata across both single-segment and multi-segment layerwise loads."""
    import json

    pool = PagePool(
        num_layers=1,
        page_size=128,
        context_length=512,
        budget_bytes=32 << 20,
        allow_latent=True,
    )
    disk = _apc.DiskBlockStore(str(tmp_path / "one_stream_multi"))
    try:
        lease = pool.create_lease()
        c = PagedKVCache.create(pool, lease, 0)
        k = mx.random.normal((1, 1, 32, 32)).astype(mx.float16)
        v = mx.zeros((1, 1, 32, 0), dtype=mx.float16)
        mx.eval(k, v)
        c.update_and_fetch(k, v)
        sp = pool.capture_span(lease, 32, retire=False, holder_refs=1)
        assert sp is not None
        h0 = _apc._hash_tokens(_apc.SEED_PARENT_HASH, tuple(range(16)), 0)
        h1 = _apc._hash_tokens(h0, tuple(range(16, 32)), 0)
        b0 = _apc._DiskLayerMajorBlock(
            block_hash=int(h0),
            parent_hash=int(_apc.SEED_PARENT_HASH),
            extra_hash=0,
            token_ids=tuple(range(16)),
            source_block_idx=0,
        )
        b1 = _apc._DiskLayerMajorBlock(
            block_hash=int(h1),
            parent_hash=int(h0),
            extra_hash=0,
            token_ids=tuple(range(16, 32)),
            source_block_idx=0,
        )
        disk.save_layer_major_blocks(
            [b0], [], [], 16, paged=True, page_span=sp, layer_indices=[0],
            page_span_row_offset=0,
        )
        disk.save_layer_major_blocks(
            [b1], [], [], 16, paged=True, page_span=sp, layer_indices=[0],
            page_span_row_offset=16,
        )
        disk.flush()
        assert getattr(disk, "write_failures", 0) == 0
        shards = sorted(disk.dir.glob("*.safetensors"))
        assert len(shards) == 2
        for sh in shards:
            parsed = _apc._read_safetensors_header(sh)
            assert parsed is not None
            entries, meta, _ = parsed
            assert "v0" not in entries
            specs = json.loads(meta[_apc._EMPTY_TENSORS_METADATA])
            assert specs["v0"]["shape"][-1] == 0
        loaded_1 = disk.load_layer_major_prefix([int(h0)], preserve_capacity=False)
        assert loaded_1 is not None
        assert loaded_1[1][0].shape == (1, 1, 16, 0)
        loaded_2 = disk.load_layer_major_prefix(
            [int(h0), int(h1)], preserve_capacity=False
        )
        assert loaded_2 is not None
        assert loaded_2[1][0].shape == (1, 1, 32, 0)
        assert _max_abs_diff(loaded_2[0][0], k) == 0.0
        sp.release()
        release_prompt_cache([c])
        assert pool.pool_unclosed_leases == 0
    finally:
        disk.close()
        pool.close()


def test_paged_batch_extra_deps_preserved_across_all_paths():
    """Pre-admission note_extra_deps stays in _extra_deps and is consumed by
    Fast Path A (B=1), Fast Path B (B=2), left-padded per-row prefill, and
    extend(), while all-pad steps retain it and filter([]) clears it."""
    from gmlx.cache.kv_append import depends_keys
    from gmlx.cache.paged_kv import PagedBatchKVCache, PagedBatchWindowKVCache
    from gmlx.cache.paged_quant import (
        PagedBatchQuantizedKVCache,
        PagedQuantizedKVCache,
    )

    h = mx.ones((1, 2), dtype=mx.float32)

    def _make_batch(kind: str, b: int, *, left_padding=None):
        qcfg = {"bits": 8, "group_size": 64} if kind == "quant" else None
        p_kind = "window" if kind == "window" else "dense"
        pool = PagePool(
            num_layers=1,
            page_size=128,
            context_length=512,
            pool_kind=p_kind,
            kv_quant_config=qcfg,
        )
        rows = []
        for _ in range(b):
            ls = pool.create_lease(window_size=128 if kind == "window" else 0)
            if kind == "window":
                rows.append(PagedWindowKVCache.create(pool, ls, 0, 128))
            elif kind == "quant":
                rows.append(
                    PagedQuantizedKVCache.create(
                        pool, ls, 0, group_size=64, bits=8
                    )
                )
            else:
                rows.append(PagedKVCache.create(pool, ls, 0))
        if kind == "window":
            bc = PagedBatchWindowKVCache(pool, 0, rows, 128, left_padding=left_padding)
        elif kind == "quant":
            bc = PagedBatchQuantizedKVCache(
                pool, 0, rows, group_size=64, bits=8, left_padding=left_padding
            )
        else:
            bc = PagedBatchKVCache(pool, 0, rows, left_padding=left_padding)
        return pool, bc

    for kind in ("dense", "window", "quant"):
        d = 64 if kind == "quant" else 16
        # Fast Path A (B=1).
        pool, bc = _make_batch(kind, 1)
        try:
            depends_keys(bc, h)
            assert len(object.__getattribute__(bc, "_extra_deps")) == 1
            k1 = mx.ones((1, 2, 4, d), dtype=mx.float16)
            v1 = mx.ones((1, 2, 4, d), dtype=mx.float16)
            bc.update_and_fetch(k1, v1)
            assert object.__getattribute__(bc, "_extra_deps") == []
            assert object.__getattribute__(bc, "_batch_deps") == []
            mx.eval(*bc.pool_eval_arrays())
            bc.release()
        finally:
            pool.close()

        # Fast Path B (B=2) + stale _batch_deps cleared after switching to per-row.
        pool, bc = _make_batch(kind, 2)
        try:
            depends_keys(bc, h)
            assert len(object.__getattribute__(bc, "_extra_deps")) == 1
            k2 = mx.ones((2, 2, 4, d), dtype=mx.float16)
            v2 = mx.ones((2, 2, 4, d), dtype=mx.float16)
            bc.update_and_fetch(k2, v2)
            assert object.__getattribute__(bc, "_extra_deps") == []
            mx.eval(*bc.pool_eval_arrays())
            bc.release()
        finally:
            pool.close()

        # Per-row left-padded path + all-pad retention + extend + filter([]).
        pool, bc = _make_batch(kind, 2, left_padding=[4, 4])
        try:
            depends_keys(bc, h)
            k2 = mx.ones((2, 2, 2, d), dtype=mx.float16)
            v2 = mx.ones((2, 2, 2, d), dtype=mx.float16)
            bc.update_and_fetch(k2, v2)
            # All-pad chunk wrote 0 tokens, so _extra_deps is retained.
            assert len(object.__getattribute__(bc, "_extra_deps")) == 1
            bc.update_and_fetch(
                mx.ones((2, 2, 4, d), dtype=mx.float16),
                mx.ones((2, 2, 4, d), dtype=mx.float16),
            )
            assert object.__getattribute__(bc, "_extra_deps") == []
            assert object.__getattribute__(bc, "_batch_deps") == []
            mx.eval(*bc.pool_eval_arrays())
            bc.filter([])
            assert object.__getattribute__(bc, "_extra_deps") == []
            bc.release()
        finally:
            pool.close()

        pool, bc_a = _make_batch(kind, 1)
        try:
            ls_b = pool.create_lease(window_size=128 if kind == "window" else 0)
            if kind == "window":
                rb = PagedWindowKVCache.create(pool, ls_b, 0, 128)
                bc_b = PagedBatchWindowKVCache(pool, 0, [rb], 128)
            elif kind == "quant":
                rb = PagedQuantizedKVCache.create(
                    pool, ls_b, 0, group_size=64, bits=8
                )
                bc_b = PagedBatchQuantizedKVCache(
                    pool, 0, [rb], group_size=64, bits=8
                )
            else:
                rb = PagedKVCache.create(pool, ls_b, 0)
                bc_b = PagedBatchKVCache(pool, 0, [rb])
            depends_keys(bc_b, h)
            bc_a.extend(bc_b)
            assert len(object.__getattribute__(bc_a, "_extra_deps")) == 1
            assert object.__getattribute__(bc_b, "_extra_deps") == []
            bc_a.release()
            bc_b.release()
        finally:
            pool.close()


def test_qsa_batch_append_pending_pos_and_oom_batch_deps():
    """append_batch_qsa declines rows with unattached _pending_qsa_has_pos and
    preserves _batch_deps across empty row-0 OOM fallback."""
    pool = PagePool(
        num_layers=2, page_size=128, context_length=512, pool_kind="qsa"
    )
    try:
        k = mx.ones((1, 2, 12, 16), dtype=mx.float16)
        v = mx.ones((1, 2, 12, 16), dtype=mx.float16)
        ik = mx.ones((1, 12, 8), dtype=mx.float16)
        base = mx.arange(12, dtype=mx.int32)
        pos = mx.stack([base, base, base], axis=0)[:, None, :]

        l_src = pool.create_lease()
        s0 = PagedQSAKVCache.create(pool, l_src, 0, ratio=4)
        s1 = PagedQSAKVCache.create(pool, l_src, 1, ratio=4)
        s0.append_qsa(k, v, ik, pos=pos)
        s1.append_qsa(k, v, ik, pos=pos)
        mx.eval(*s0.pool_eval_arrays(), *s1.pool_eval_arrays())
        sp = pool.capture_span(l_src, 12, retire=True)
        assert sp is not None
        l_src.release()

        # Part A: unattached layer-1 sibling sees _pending_qsa_has_pos=True.
        l_p = pool.create_lease()
        p0 = PagedQSAKVCache.create(pool, l_p, 0, ratio=4)
        p1 = PagedQSAKVCache.create(pool, l_p, 1, ratio=4)
        p0.set_pending_span(sp, 12, has_pos=True, n_blocks=0)
        assert p1._has_pos is False and l_p._pending_qsa_has_pos is True
        bq = PagedBatchQSAKVCache(pool, 1, [p1])
        assert (
            bq.append_batch_qsa(k[:, :, :1, :], v[:, :, :1, :], ik[:, :1, :])
            is False
        )
        l_p.release()
        sp.release()

        # Part B: preserve _batch_deps when row 0 falls back empty on OOM.
        h = mx.ones((1, 2), dtype=mx.float32)
        l0 = pool.create_lease()
        l1 = pool.create_lease()
        r0 = PagedQSAKVCache.create(pool, l0, 0, ratio=4)
        r1 = PagedQSAKVCache.create(pool, l1, 0, ratio=4)
        bq_oom = PagedBatchQSAKVCache(pool, 0, [r0, r1])
        bq_oom._batch_deps = [h]

        def _fail_empty(*_a, **_kw):
            r0._fall_back_dense()
            return False

        r0._prepare_row_for_append = _fail_empty  # type: ignore[method-assign]
        assert (
            bq_oom.append_batch_qsa(
                mx.ones((2, 2, 1, 16), dtype=mx.float16),
                mx.ones((2, 2, 1, 16), dtype=mx.float16),
                mx.ones((2, 1, 8), dtype=mx.float16),
            )
            is False
        )
        assert bq_oom._batch_deps == []
        assert any(a is h for a in object.__getattribute__(r0, "_extra_deps"))
        assert any(a is h for a in object.__getattribute__(r1, "_extra_deps"))
        assert any(a is h for a in bq_oom.pool_eval_arrays())

        # When row 1 is admitted while row 0 falls back empty, deps move to both rows.
        l0b = pool.create_lease()
        l1b = pool.create_lease()
        r0b = PagedQSAKVCache.create(pool, l0b, 0, ratio=4)
        r1b = PagedQSAKVCache.create(pool, l1b, 0, ratio=4)
        r1b.append_qsa(k[:, :, :4, :], v[:, :, :4, :], ik[:, :4, :])
        mx.eval(*r1b.pool_eval_arrays())
        bq_oom2 = PagedBatchQSAKVCache(pool, 0, [r0b, r1b])
        bq_oom2._batch_deps = [h]

        def _fail_empty_b(*_a, **_kw):
            r0b._fall_back_dense()
            return False

        r0b._prepare_row_for_append = _fail_empty_b  # type: ignore[method-assign]
        assert (
            bq_oom2.append_batch_qsa(
                mx.ones((2, 2, 1, 16), dtype=mx.float16),
                mx.ones((2, 2, 1, 16), dtype=mx.float16),
                mx.ones((2, 1, 8), dtype=mx.float16),
            )
            is False
        )
        assert bq_oom2._batch_deps == []
        assert any(a is h for a in object.__getattribute__(r0b, "_extra_deps"))
        assert any(a is h for a in object.__getattribute__(r1b, "_split_deps"))
        l0.release()
        l1.release()
        l0b.release()
        l1b.release()
        pool.drain()
        pool.drop_empty_extents()
        assert pool.pool_unclosed_leases == 0
    finally:
        pool.close()


def test_depends_keys_cachelist_reverse_walk_and_hy_v4_step_kq_dtype_guard(
    monkeypatch,
):
    """depends_keys skips non-attachable trailing CacheList entries, and
    HyV4Attention._step_kq falls back to kv.materialize() when q dtype differs
    from pool stream 0 dtype."""
    from gmlx.cache.kv_append import depends_keys
    from gmlx.cache.paged_sdpa import PagedKVView
    from gmlx.models.deepseek_v4.cache import DS4PoolingCache
    from gmlx.models.hy_v4 import model as hy4

    h = mx.ones((1, 2), dtype=mx.float32)
    kv_leaf = KVCache()
    kv_leaf.update_and_fetch(
        mx.ones((1, 2, 4, 8), dtype=mx.float16),
        mx.ones((1, 2, 4, 8), dtype=mx.float16),
    )
    prev_k = kv_leaf.keys
    depends_keys(CacheList(kv_leaf, DS4PoolingCache(ratio=4)), h)
    assert kv_leaf.keys is not prev_k
    mx.eval(kv_leaf.keys)

    pool = PagePool(
        num_layers=1,
        page_size=128,
        context_length=512,
        pool_kind="dense",
        allow_latent=True,
    )
    try:
        lease = pool.create_lease()
        c = PagedKVCache.create(pool, lease, 0)
        k = mx.ones((1, 1, 8, 32), dtype=mx.float16)
        v = mx.zeros((1, 1, 8, 0), dtype=mx.float16)
        c.update_and_fetch(k, v)
        mx.eval(*c.pool_eval_arrays())
        view = PagedKVView(c, "k")

        called_pool = []
        called_dense = []

        def _fake_pool(*_a, **_kw):
            called_pool.append(True)
            return mx.zeros((1, 1, 1, 24), dtype=mx.float32)

        def _fake_dense(*_a, **_kw):
            called_dense.append(True)
            return mx.zeros((1, 1, 1, 24), dtype=mx.float32)

        def _fake_tail(name):
            return _fake_pool if name == "sdpa_sparse_decode_pool" else _fake_dense

        monkeypatch.setattr(hy4, "_kq_tail_kernel", _fake_tail)
        attn = hy4.HyV4Attention.__new__(hy4.HyV4Attention)
        dict.__init__(attn)
        attn.scale = 1.0
        attn.sinks = mx.zeros((1,), dtype=mx.float32)
        attn._sinks_cast = None
        attn.kv_lora_rank = 24
        attn.qk_rope_head_dim = 8
        attn.unembed_out = lambda x: x

        q_f32 = mx.zeros((1, 1, 1, 32), dtype=mx.float32)
        idx = mx.zeros((1, 1, 1, 4), dtype=mx.int32)
        out = attn._step_kq(
            q_f32[..., :24], q_f32[..., 24:], view, idx, None, q=q_f32
        )
        mx.eval(out)
        assert not called_pool
        assert called_dense
        release_prompt_cache([c])
        pool.drain()
        pool.drop_empty_extents()
        assert pool.pool_unclosed_leases == 0
    finally:
        pool.close()


def test_paged_hy_v4_and_flash_not_plain_kv_and_refuse_prefix_cache_merge(
    monkeypatch,
):
    """PagedHyV4KVCache and PagedHyV4FlashKVCache report is_plain_kv=False,
    decline prefix_cache_merge without trimming warm rows, and return their
    dense Hy4 classes from from_state()."""
    from gmlx.cache.apc_pooling import install_pooling_apc_support
    from gmlx.cache.kv_cache import is_plain_kv_cache, is_truncatable_kv_layer
    from gmlx.cache.paged_kv import PagedBatchKVCache
    from gmlx.cache.paged_latent import PagedHyV4FlashKVCache, PagedHyV4KVCache
    from gmlx.models.deepseek_v4.cache import DS4PoolingCache

    pin_apc_arms(monkeypatch)
    monkeypatch.setattr(_apc, "_kq_pooling_apc", False, raising=False)
    install_pooling_apc_support()

    pool = PagePool(
        num_layers=2,
        page_size=128,
        context_length=512,
        pool_kind="dense",
        allow_latent=True,
    )
    try:
        k16 = mx.ones((1, 1, 16, 32), dtype=mx.float16)
        v16 = mx.zeros((1, 1, 16, 0), dtype=mx.float16)

        l0, l1 = pool.create_lease(), pool.create_lease()
        h0 = PagedHyV4KVCache.create(pool, l0, 0)
        h1 = PagedHyV4KVCache.create(pool, l1, 0)
        h0.update_and_fetch(k16, v16)
        h1.update_and_fetch(k16, v16)
        assert is_plain_kv_cache(h0) is False
        assert is_truncatable_kv_layer(h0) is True
        assert _adapters.merge_cache_entries([h0, h1], [12, 10]) is None
        assert h0.offset == 16 and h1.offset == 16
        assert isinstance(PagedHyV4KVCache.merge([h0, h1]), BatchHyV4KVCache)

        l2, l3 = pool.create_lease(), pool.create_lease()
        f0 = PagedHyV4FlashKVCache.create(pool, l2, 1)
        f1 = PagedHyV4FlashKVCache.create(pool, l3, 1)
        f0.update_and_fetch(k16, v16)
        f1.update_and_fetch(k16, v16)
        assert is_plain_kv_cache(f0) is False
        assert is_truncatable_kv_layer(f0) is True
        assert _adapters.merge_cache_entries([f0, f1], [12, 10]) is None
        assert f0.offset == 16 and f1.offset == 16

        cl0 = CacheList(f0, DS4PoolingCache(ratio=4))
        cl1 = CacheList(f1, DS4PoolingCache(ratio=4))
        assert _adapters.merge_cache_entries([cl0, cl1], [12, 10]) is None
        assert f0.offset == 16 and f1.offset == 16
        assert isinstance(
            PagedHyV4FlashKVCache.merge([f0, f1]), PagedBatchKVCache
        )

        # Dense fallback retains non-plain-KV classification.
        h0._switch_lease_to_dense()
        f0._switch_lease_to_dense()
        assert is_plain_kv_cache(h0) is False
        assert is_plain_kv_cache(f0) is False
        assert is_truncatable_kv_layer(h0) is True
        assert is_truncatable_kv_layer(f0) is True

        # from_state() yields the dense Hy4 classes instead of plain KVCache.
        h_rt = PagedHyV4KVCache.from_state((k16, v16), "")
        f_rt = PagedHyV4FlashKVCache.from_state((k16, v16), "")
        assert type(h_rt) is HyV4KVCache
        assert type(f_rt) is HyV4FlashKVCache

        release_prompt_cache([h0, h1, f0, f1])
        pool.drain()
        pool.drop_empty_extents()
        assert pool.pool_unclosed_leases == 0
    finally:
        pool.close()


def test_sync_disk_exact_spill_paged_wrappers_and_buffered_window(
    tmp_path, monkeypatch
):
    """Synchronous exact-cache disk spills (exact_cache_max=0) never persist
    lazy gmlx.cache.paged_* module names and canonicalize dense-fallback
    BufferedRotatingKVCache windows."""
    import json
    import sys

    from gmlx.cache import kvarn_apc
    from gmlx.cache.kv_cache import BufferedRotatingKVCache, QuantizedKVCache
    from gmlx.cache.kvarn_cache import KVarNKVCache
    from gmlx.cache.paged_kvarn import PagedKVarNKVCache
    from gmlx.cache.paged_latent import PagedHyV4FlashKVCache, PagedHyV4KVCache
    from gmlx.cache.paged_quant import PagedQuantizedKVCache
    from gmlx.cache.snapshot import rotating_invariant

    pin_apc_arms(monkeypatch)
    monkeypatch.setattr(_apc, "_gmlx_kvarn_apc", False, raising=False)
    kvarn_apc.install_kvarn_apc()
    disk = _apc.DiskBlockStore(
        str(tmp_path / "sync_exact"), max_bytes=16 * 1024 * 1024
    )
    mgr = GmlxAPCManager(num_blocks=4, block_size=16)
    mgr.exact_cache_max = 0
    mgr._exact_cache_max = 0
    mgr.exact_cache_min_tokens = 1
    mgr._disk_min_free_ram_bytes = 0
    mgr.disk = disk

    d_pool = PagePool(
        num_layers=2,
        page_size=128,
        context_length=512,
        pool_kind="dense",
        allow_latent=True,
    )
    q_pool = PagePool(
        num_layers=1,
        page_size=128,
        context_length=512,
        pool_kind="dense",
        kv_quant_config={"bits": 8, "group_size": 64},
    )
    kv_pool = PagePool(
        num_layers=1,
        page_size=128,
        context_length=512,
        pool_kind="kvarn",
    )
    m_pool = PagePool(
        num_layers=1,
        page_size=128,
        context_length=512,
        pool_kind="dense",
        allow_latent=True,
    )
    w_pool = PagePool(
        num_layers=1,
        page_size=128,
        context_length=512,
        pool_kind="window",
    )
    try:
        k_lat = mx.ones((1, 1, 16, 32), dtype=mx.float16)
        v_lat = mx.zeros((1, 1, 16, 0), dtype=mx.float16)
        k_m = mx.ones((1, 2, 16, 16), dtype=mx.float16)
        v_m = mx.ones((1, 2, 16, 16), dtype=mx.float16)
        ik_m = mx.ones((1, 1, 16, 8), dtype=mx.float16)
        k_q = mx.ones((1, 2, 16, 64), dtype=mx.float16)
        v_q = mx.ones((1, 2, 16, 64), dtype=mx.float16)

        lh, lf = d_pool.create_lease(), d_pool.create_lease()
        ch = PagedHyV4KVCache.create(d_pool, lh, 0)
        cf = PagedHyV4FlashKVCache.create(d_pool, lf, 1)
        ch.update_and_fetch(k_lat, v_lat)
        cf.update_and_fetch(k_lat, v_lat)
        ch._switch_lease_to_dense()
        cf._switch_lease_to_dense()

        lm = m_pool.create_lease()
        cm = PagedMSAKVCache.create(m_pool, lm, 0)
        cm.update_and_fetch_msa(k_m, v_m, ik_m)
        cm._switch_lease_to_dense()

        lq = q_pool.create_lease()
        cq = PagedQuantizedKVCache.create(q_pool, lq, 0, group_size=64, bits=8)
        cq.update_and_fetch(k_q, v_q)
        cq._switch_lease_to_dense()

        lk = kv_pool.create_lease()
        ck = PagedKVarNKVCache.create(
            kv_pool, lk, 0, k_bits=6, v_bits=6, tail_tokens=128, sink_tokens=128
        )
        ck._switch_lease_to_dense()
        if mx.metal.is_available() and mx.default_device().type == mx.DeviceType.gpu:
            ck.update_and_fetch(
                mx.ones((1, 2, 16, 128), dtype=mx.float16),
                mx.ones((1, 2, 16, 128), dtype=mx.float16),
            )

        toks = list(range(1, 17))
        entries = [ch, cf, cm, cq, ck]
        assert mgr.store_exact_cache(toks, entries, extra_hash=11) is True
        disk.flush()

        shards = sorted(disk.dir.glob("exact_*.safetensors"))
        assert len(shards) == 1
        raw = shards[0].read_bytes()
        header_len = int.from_bytes(raw[:8], "little")
        meta = json.loads(raw[8 : 8 + header_len])["__metadata__"]
        assert not any(
            "gmlx.cache.paged_" in str(val) for val in meta.values()
        )
        assert meta["c0_kind"] == "checkpoint"
        assert meta["c1_kind"] == "checkpoint"
        assert meta["c2_kind"] == "checkpoint"
        assert meta["c3_kind"] == "checkpoint"
        assert meta["c4_kind"] == "kq_kvarn"

        # Reload with lazy paged_* modules removed from sys.modules.
        hidden_mods = {}
        for name in (
            "gmlx.cache.paged_latent",
            "gmlx.cache.paged_quant",
            "gmlx.cache.paged_kvarn",
        ):
            if name in sys.modules:
                hidden_mods[name] = sys.modules.pop(name)
        try:
            loaded_hit = mgr.lookup_exact_cache(toks + [99], extra_hash=11)
        finally:
            sys.modules.update(hidden_mods)
        assert loaded_hit is not None
        loaded_caches, plen = loaded_hit
        assert plen == 16
        assert type(loaded_caches[0]) is HyV4KVCache
        assert type(loaded_caches[1]) is HyV4FlashKVCache
        assert type(loaded_caches[2]) is MSAKVCache
        assert type(loaded_caches[3]) is QuantizedKVCache
        assert type(loaded_caches[4]) is KVarNKVCache
        assert getattr(loaded_caches[0], "kv_quant_unsupported", False) is True
        assert getattr(loaded_caches[1], "kv_quant_unsupported", False) is True
        assert getattr(loaded_caches[2], "kv_quant_unsupported", False) is True

        # Full-window wrapped BufferedRotatingKVCache inside PagedWindowKVCache.
        lw_full = w_pool.create_lease()
        pw_full = PagedWindowKVCache.create(w_pool, lw_full, 0, max_size=64)
        br_full = BufferedRotatingKVCache(max_size=64, keep=0, buffer_size=64)
        br_full.update_and_fetch(
            mx.arange(72, dtype=mx.float16).reshape(1, 1, 72, 1)
            * mx.ones((1, 2, 72, 8), dtype=mx.float16),
            mx.ones((1, 2, 72, 8), dtype=mx.float16),
        )
        assert int(br_full._idx) == 72 and int(br_full.offset) == 72
        object.__setattr__(pw_full, "_dense", br_full)
        object.__setattr__(pw_full, "_dense_fallback", True)
        toks_full = list(range(100, 172))
        assert mgr.store_exact_cache(toks_full, [pw_full], extra_hash=13) is True
        disk.flush()
        loaded_full = mgr.lookup_exact_cache(toks_full + [1], extra_hash=13)
        assert loaded_full is not None
        (rot_full,), plen_full = loaded_full
        assert plen_full == 72
        assert type(rot_full) is RotatingKVCache
        assert rotating_invariant(rot_full) == (True, True)
        assert int(rot_full.keys.shape[2]) == 64
        rk_f, rv_f = rot_full.update_and_fetch(
            mx.ones((1, 2, 1, 8), dtype=mx.float16),
            mx.ones((1, 2, 1, 8), dtype=mx.float16),
        )
        mx.eval(rk_f, rv_f)
        assert int(rot_full.offset) == 73

        # Partial-window BufferedRotatingKVCache inside PagedWindowKVCache.
        lw_part = w_pool.create_lease()
        pw_part = PagedWindowKVCache.create(w_pool, lw_part, 0, max_size=64)
        br_part = BufferedRotatingKVCache(max_size=64, keep=0, buffer_size=64)
        cap = br_part._capacity_for(16)
        br_part.keys = mx.zeros((1, 2, cap, 8), dtype=mx.float16)
        br_part.values = mx.zeros((1, 2, cap, 8), dtype=mx.float16)
        br_part.keys[..., :16, :] = mx.ones((1, 2, 16, 8), dtype=mx.float16)
        br_part.values[..., :16, :] = mx.ones((1, 2, 16, 8), dtype=mx.float16)
        br_part.offset = 100
        br_part._idx = 16
        br_part.start_position = 84
        object.__setattr__(pw_part, "_dense", br_part)
        object.__setattr__(pw_part, "_dense_fallback", True)
        toks_part = list(range(200, 300))
        assert mgr.store_exact_cache(toks_part, [pw_part], extra_hash=17) is True
        disk.flush()
        loaded_part = mgr.lookup_exact_cache(toks_part + [1], extra_hash=17)
        assert loaded_part is not None
        (rot_part,), plen_part = loaded_part
        assert plen_part == 100
        assert type(rot_part) is BufferedRotatingKVCache
        assert int(rot_part.offset) == 100
        assert int(rot_part._idx) == 16
        assert int(rot_part.start_position) == 84
        assert int(rot_part.keys.shape[2]) == 16
        rk_p, rv_p = rot_part.update_and_fetch(
            mx.ones((1, 2, 1, 8), dtype=mx.float16),
            mx.ones((1, 2, 1, 8), dtype=mx.float16),
        )
        mx.eval(rk_p, rv_p)
        assert int(rot_part.offset) == 101
        assert int(rot_part._idx) == 17

        release_prompt_cache([ch, cf, cm, cq, ck, pw_full, pw_part])
        d_pool.drain()
        q_pool.drain()
        kv_pool.drain()
        m_pool.drain()
        w_pool.drain()
    finally:
        d_pool.close()
        q_pool.close()
        kv_pool.close()
        m_pool.close()
        w_pool.close()


def test_unadmitted_single_row_and_qsa_nemochonk_batch_extra_deps():
    """Cold/unadmitted single-row paged caches preserve note_extra_deps in
    _extra_deps until a write drains them (including on OOM dense fallback),
    and QSA/Nemochonk batch caches preserve _extra_deps across non-empty
    filter()."""
    from gmlx.cache.kv_append import depends_keys
    from gmlx.cache.paged_quant import PagedQuantizedKVCache

    d_pool = PagePool(num_layers=1, page_size=128, context_length=512, pool_kind="dense")
    w_pool = PagePool(
        num_layers=1,
        page_size=128,
        context_length=512,
        pool_kind="window",
    )
    q_pool = PagePool(
        num_layers=1,
        page_size=128,
        context_length=512,
        pool_kind="dense",
        kv_quant_config={"bits": 8, "group_size": 64},
    )
    m_pool = PagePool(
        num_layers=1,
        page_size=128,
        context_length=512,
        pool_kind="dense",
        allow_latent=True,
    )
    n_pool = PagePool(
        num_layers=1,
        page_size=128,
        context_length=512,
        pool_kind="dense",
        allow_latent=True,
    )
    qs_pool = PagePool(
        num_layers=1, page_size=128, context_length=512, pool_kind="qsa"
    )
    try:
        k8 = mx.ones((1, 2, 4, 8), dtype=mx.float16)
        v8 = mx.ones((1, 2, 4, 8), dtype=mx.float16)
        ik8 = mx.ones((1, 1, 4, 8), dtype=mx.float16)
        ik3 = mx.ones((1, 4, 8), dtype=mx.float16)
        k64 = mx.ones((1, 2, 4, 64), dtype=mx.float16)
        v64 = mx.ones((1, 2, 4, 64), dtype=mx.float16)

        cases = [
            (
                PagedKVCache.create(d_pool, d_pool.create_lease(), 0),
                lambda c: c.update_and_fetch(k8, v8),
            ),
            (
                PagedWindowKVCache.create(w_pool, w_pool.create_lease(), 0, max_size=64),
                lambda c: c.update_and_fetch(k8, v8),
            ),
            (
                PagedQuantizedKVCache.create(
                    q_pool, q_pool.create_lease(), 0, group_size=64, bits=8
                ),
                lambda c: c.update_and_fetch(k64, v64),
            ),
            (
                PagedMSAKVCache.create(m_pool, m_pool.create_lease(), 0),
                lambda c: c.update_and_fetch_msa(k8, v8, ik8),
            ),
            (
                PagedNemochonkAttnCache.create(n_pool, n_pool.create_lease(), 0),
                lambda c: c.append(k8, v8, ik3),
            ),
            (
                PagedQSAKVCache.create(qs_pool, qs_pool.create_lease(), 0, ratio=4),
                lambda c: c.append_qsa(k8, v8, ik3),
            ),
        ]
        for cache, write_fn in cases:
            h = mx.add(
                mx.ones((1, 2), dtype=mx.float32),
                mx.ones((1, 2), dtype=mx.float32),
            )
            depends_keys(cache, h)
            assert object.__getattribute__(cache, "_split_deps") == []
            assert any(a is h for a in object.__getattribute__(cache, "_extra_deps"))
            assert any(a is h for a in cache.pool_eval_arrays())
            write_fn(cache)
            assert cache._dense_fallback is False
            assert object.__getattribute__(cache, "_extra_deps") == []
            arrs = cache.pool_eval_arrays()
            if arrs:
                mx.eval(*arrs)
            cache.release()

        # Verify OOM dense fallback drains _extra_deps cleanly as well.
        h_oom = mx.add(
            mx.ones((1, 2), dtype=mx.float32),
            mx.ones((1, 2), dtype=mx.float32),
        )
        c_oom = PagedKVCache.create(d_pool, d_pool.create_lease(), 0)
        depends_keys(c_oom, h_oom)

        def _raise_oom(*_a, **_kw):
            raise PagePoolOutOfMemoryError("forced oom")

        orig_admit = d_pool.admit_lease
        d_pool.admit_lease = _raise_oom  # type: ignore[method-assign]
        try:
            ok_k, ok_v = c_oom.update_and_fetch(k8, v8)
        finally:
            d_pool.admit_lease = orig_admit  # type: ignore[method-assign]
        assert c_oom._dense_fallback is True
        assert object.__getattribute__(c_oom, "_extra_deps") == []
        mx.eval(ok_k, ok_v)

        # QSA and Nemochonk batch caches keep _extra_deps across non-empty filter().
        hq = mx.ones((1, 2), dtype=mx.float32)
        bq = PagedBatchQSAKVCache(
            qs_pool,
            0,
            [
                PagedQSAKVCache.create(qs_pool, qs_pool.create_lease(), 0, ratio=4),
                PagedQSAKVCache.create(qs_pool, qs_pool.create_lease(), 0, ratio=4),
            ],
        )
        bq.note_extra_deps([hq])
        assert bq._batch_deps == []
        assert any(a is hq for a in bq._extra_deps)
        bq.filter([0])
        assert any(a is hq for a in bq._extra_deps)
        assert any(a is hq for a in bq.pool_eval_arrays())
        bq.filter([])
        assert bq._extra_deps == []

        hn = mx.ones((1, 2), dtype=mx.float32)
        bn = PagedBatchNemochonkAttnCache(
            n_pool,
            0,
            [
                PagedNemochonkAttnCache.create(n_pool, n_pool.create_lease(), 0),
                PagedNemochonkAttnCache.create(n_pool, n_pool.create_lease(), 0),
            ],
        )
        bn.note_extra_deps([hn])
        assert bn._batch_deps == []
        assert any(a is hn for a in bn._extra_deps)
        bn.filter([0])
        assert any(a is hn for a in bn._extra_deps)
        assert any(a is hn for a in bn.pool_eval_arrays())
        bn.filter([])
        assert bn._extra_deps == []

        for p in (d_pool, w_pool, q_pool, m_pool, n_pool, qs_pool):
            p.drain()
            p.drop_empty_extents()
            assert p.pool_unclosed_leases == 0
    finally:
        d_pool.close()
        w_pool.close()
        q_pool.close()
        m_pool.close()
        n_pool.close()
        qs_pool.close()


def test_layer_page_span_preserves_policy_flags_and_window_v_shape(tmp_path):
    """LayerPageSpan preserves kv_quant_unsupported, kv_policy_exempt, _v_dtype,
    and _v_heads across paged exact-tier RAM hits, disk spills, and tick
    restore; mixed admitted/unadmitted note_extra_deps and merge() preserve
    _extra_deps (and _batch_deps on PagedHyV4FlashKVCache)."""
    from gmlx.cache.paged_kv import PagedBatchKVCache
    from gmlx.cache.paged_latent import PagedHyV4FlashKVCache

    d_pool = PagePool(
        num_layers=1,
        page_size=128,
        context_length=512,
        pool_kind="dense",
        allow_latent=True,
    )
    w_pool = PagePool(
        num_layers=1,
        page_size=128,
        context_length=512,
        pool_kind="window",
        allow_latent=True,
    )
    qs_pool = PagePool(
        num_layers=1, page_size=128, context_length=512, pool_kind="qsa"
    )
    n_pool = PagePool(
        num_layers=1,
        page_size=128,
        context_length=512,
        pool_kind="dense",
        allow_latent=True,
    )
    try:
        k16 = mx.ones((1, 1, 16, 32), dtype=mx.float16)
        v16 = mx.zeros((1, 4, 16, 0), dtype=mx.bfloat16)

        ld = d_pool.create_lease()
        pd = PagedKVCache.create(d_pool, ld, 0)
        object.__setattr__(pd, "kv_quant_unsupported", True)
        object.__setattr__(pd, "kv_policy_exempt", True)
        pd.update_and_fetch(k16, v16)

        lw = w_pool.create_lease()
        pw = PagedWindowKVCache.create(w_pool, lw, 0, max_size=64)
        object.__setattr__(pw, "kv_quant_unsupported", True)
        object.__setattr__(pw, "kv_policy_exempt", True)
        pw.update_and_fetch(k16, v16)
        mx.eval(*pd.pool_eval_arrays(), *pw.pool_eval_arrays())

        disk = _apc.DiskBlockStore(
            str(tmp_path / "span_flags"), max_bytes=16 * 1024 * 1024
        )
        mgr = GmlxAPCManager(num_blocks=4, block_size=16)
        mgr.exact_cache_max = 4
        mgr._exact_cache_max = 4
        mgr.exact_cache_min_tokens = 1
        mgr._disk_min_free_ram_bytes = 0
        mgr.disk = disk

        toks = list(range(1, 17))
        assert mgr.store_exact_cache(toks, [pd, pw], extra_hash=23) is True
        disk.flush()

        # 1. In-memory paged RAM hit preserves policy flags and latent V meta.
        ram_hit = mgr.lookup_exact_cache(toks + [99], extra_hash=23)
        assert ram_hit is not None
        (rd, rw), rlen = ram_hit
        assert rlen == 16
        for rc in (rd, rw):
            assert getattr(rc, "kv_quant_unsupported", False) is True
            assert getattr(rc, "kv_policy_exempt", False) is True
            assert object.__getattribute__(rc, "_v_dtype") == mx.bfloat16
            assert object.__getattribute__(rc, "_v_heads") == 4
            assert rc.values is not None
            assert rc.values.dtype == mx.bfloat16
            assert tuple(rc.values.shape) == (1, 4, 16, 0)
        release_prompt_cache([rd, rw])

        # 2. Disk exact-cache reload on a fresh manager preserves policy flags.
        mgr_disk = GmlxAPCManager(num_blocks=4, block_size=16)
        mgr_disk.exact_cache_max = 0
        mgr_disk._exact_cache_max = 0
        mgr_disk.exact_cache_min_tokens = 1
        mgr_disk._disk_min_free_ram_bytes = 0
        mgr_disk.disk = disk
        disk_hit = mgr_disk.lookup_exact_cache(toks + [99], extra_hash=23)
        assert disk_hit is not None
        (dd, dw), dlen = disk_hit
        assert dlen == 16
        assert getattr(dd, "kv_quant_unsupported", False) is True
        assert getattr(dd, "kv_policy_exempt", False) is True
        assert getattr(dw, "kv_quant_unsupported", False) is True
        assert getattr(dw, "kv_policy_exempt", False) is True
        assert dd.offset == 16
        assert tuple(dd.state[1].shape) == (1, 4, 16, 0)
        assert dd.state[1].dtype == mx.bfloat16
        assert dw.offset == 16
        assert tuple(dw.values.shape) == (1, 4, 16, 0)
        assert dw.values.dtype == mx.bfloat16

        # 3. _snap_assemble preserves LayerPageSpan window metadata.
        w_span = pw.capture_l0_span()
        assert w_span is not None
        assert w_span.v_dtype == mx.bfloat16
        assert w_span.v_heads == 4
        assert w_span.kv_quant_unsupported is True
        assert w_span.kv_policy_exempt is True
        assembled = _snap_assemble([pw], [w_span], 16)
        assert assembled is not None and len(assembled) == 1
        aw = assembled[0]
        assert object.__getattribute__(aw, "_v_dtype") == mx.bfloat16
        assert object.__getattribute__(aw, "_v_heads") == 4
        assert getattr(aw, "kv_quant_unsupported", False) is True
        assert getattr(aw, "kv_policy_exempt", False) is True
        assert tuple(aw.values.shape) == (1, 4, 16, 0)
        assert aw.values.dtype == mx.bfloat16
        release_prompt_cache(assembled)
        w_span.release()

        # 4. Mixed admitted + unadmitted PagedBatchKVCache.note_extra_deps.
        l_adm = d_pool.create_lease()
        l_cold = d_pool.create_lease()
        r_adm = PagedKVCache.create(d_pool, l_adm, 0)
        r_cold = PagedKVCache.create(d_pool, l_cold, 0)
        r_adm.update_and_fetch(k16[:, :, :4, :], v16[:, :, :4, :])
        mx.eval(*r_adm.pool_eval_arrays())
        pb_mix = PagedBatchKVCache(d_pool, 0, [r_adm, r_cold])
        h_mix = mx.ones((1, 2), dtype=mx.float32)
        pb_mix.note_extra_deps([h_mix])
        assert any(a is h_mix for a in object.__getattribute__(pb_mix, "_extra_deps"))
        pb_mix.filter([1])
        assert any(a is h_mix for a in object.__getattribute__(pb_mix, "_extra_deps"))
        assert any(a is h_mix for a in pb_mix.pool_eval_arrays())
        pb_mix.release()

        # 5. merge() flattening preserves _extra_deps (and _batch_deps for HyV4Flash).
        k_q4 = mx.ones((1, 2, 4, 16), dtype=mx.float16)
        v_q4 = mx.ones((1, 2, 4, 16), dtype=mx.float16)
        ik_q4 = mx.ones((1, 4, 8), dtype=mx.float16)

        hq_e = mx.ones((1, 2), dtype=mx.float32)
        bq = PagedBatchQSAKVCache(
            qs_pool,
            0,
            [PagedQSAKVCache.create(qs_pool, qs_pool.create_lease(), 0, ratio=4)],
        )
        bq._extra_deps = [hq_e]
        q_solo = PagedQSAKVCache.create(qs_pool, qs_pool.create_lease(), 0, ratio=4)
        q_solo.append_qsa(k_q4, v_q4, ik_q4)
        mx.eval(*q_solo.pool_eval_arrays())
        bq_m = PagedQSAKVCache.merge([bq, q_solo])
        assert any(a is hq_e for a in bq_m._extra_deps)
        bq_m.release()

        hn_e = mx.ones((1, 2), dtype=mx.float32)
        bn = PagedBatchNemochonkAttnCache(
            n_pool,
            0,
            [PagedNemochonkAttnCache.create(n_pool, n_pool.create_lease(), 0)],
        )
        bn._extra_deps = [hn_e]
        n_solo = PagedNemochonkAttnCache.create(n_pool, n_pool.create_lease(), 0)
        n_solo.append(k_q4, v_q4, ik_q4)
        mx.eval(*n_solo.pool_eval_arrays())
        bn_m = PagedNemochonkAttnCache.merge([bn, n_solo])
        assert any(a is hn_e for a in bn_m._extra_deps)
        bn_m.release()

        hf_b = mx.ones((1, 2), dtype=mx.float32)
        hf_e = mx.ones((1, 2), dtype=mx.float32)
        fh0 = PagedHyV4FlashKVCache.create(d_pool, d_pool.create_lease(), 0)
        fh1 = PagedHyV4FlashKVCache.create(d_pool, d_pool.create_lease(), 0)
        pbf = PagedBatchKVCache(d_pool, 0, [fh0])
        object.__setattr__(pbf, "_batch_deps", [hf_b])
        object.__setattr__(pbf, "_extra_deps", [hf_e])
        pbf_m = PagedHyV4FlashKVCache.merge([pbf, fh1])
        assert any(a is hf_b for a in object.__getattribute__(pbf_m, "_batch_deps"))
        assert any(a is hf_e for a in object.__getattribute__(pbf_m, "_extra_deps"))
        pbf_m.release()

        release_prompt_cache([pd, pw])
        for p in (d_pool, w_pool, qs_pool, n_pool):
            p.drain()
            p.drop_empty_extents()
            assert p.pool_unclosed_leases == 0
    finally:
        d_pool.close()
        w_pool.close()
        qs_pool.close()
        n_pool.close()


def test_exact_disk_save_partial_post_wrap_window_span(tmp_path, monkeypatch):
    """Exact-tier disk save converts partial post-wrap window spans into
    BufferedRotatingKVCache so S=1 decode and S>1 suffix prefill stay valid."""
    from gmlx._vendor.mlx_vlm import apc as _apc
    from gmlx.cache.apc_manager import GmlxAPCManager
    from gmlx.cache.kv_cache import BufferedRotatingKVCache, release_prompt_cache
    from tests.helpers import pin_apc_arms

    pin_apc_arms(monkeypatch)
    disk = _apc.DiskBlockStore(
        str(tmp_path / "partial_win_exact"), max_bytes=16 * 1024 * 1024
    )
    mgr = GmlxAPCManager(num_blocks=4, block_size=16)
    mgr.exact_cache_max = 8
    mgr._exact_cache_max = 8
    mgr.exact_cache_min_tokens = 1
    mgr._disk_min_free_ram_bytes = 0
    mgr.disk = disk

    w_pool = PagePool(
        num_layers=2, page_size=128, context_length=512, pool_kind="window"
    )
    try:
        lw_src = w_pool.create_lease(window_size=64)
        pw0 = PagedWindowKVCache.create(w_pool, lw_src, 0, max_size=32)
        pw1 = PagedWindowKVCache.create(w_pool, lw_src, 1, max_size=64)
        k32 = mx.arange(32, dtype=mx.float16).reshape(1, 1, 32, 1) * mx.ones(
            (1, 2, 32, 8), dtype=mx.float16
        )
        v32 = mx.full((1, 2, 32, 8), 2.0, dtype=mx.float16)
        k64 = mx.ones((1, 2, 64, 8), dtype=mx.float16)
        v64 = mx.ones((1, 2, 64, 8), dtype=mx.float16)
        pw0.restore_dense_kv(k32, v32, 100)
        pw1.restore_dense_kv(k64, v64, 100)
        mx.eval(*pw0.pool_eval_arrays(), *pw1.pool_eval_arrays())
        sp0 = pw0.capture_l0_span()
        assert sp0 is not None
        release_prompt_cache([pw0, pw1])

        lw = w_pool.create_lease(window_size=64)
        pw = PagedWindowKVCache.create(w_pool, lw, 0, max_size=64)
        pw.restore_l0_span(sp0)
        sp0.release()

        toks = list(range(1, 101))
        assert mgr.store_exact_cache(toks, [pw], extra_hash=23) is True
        disk.flush()
        with mgr.lock:
            mgr._exact_cache.clear()
        release_prompt_cache([pw])

        hit = mgr.lookup_exact_cache(toks + [999], extra_hash=23)
        assert hit is not None
        (restored,), plen = hit
        assert plen == 100
        assert type(restored) is BufferedRotatingKVCache
        assert int(restored.offset) == 100
        assert int(restored._idx) == 32
        assert int(restored.start_position) == 68

        # S=1 decode step.
        rk1, rv1 = restored.update_and_fetch(
            mx.ones((1, 2, 1, 8), dtype=mx.float16),
            mx.ones((1, 2, 1, 8), dtype=mx.float16),
        )
        mx.eval(rk1, rv1)
        assert int(restored.offset) == 101
        assert int(restored._idx) == 33
        assert int(rk1.shape[2]) == 33

        # S=4 suffix prefill mask + update_and_fetch.
        mask4 = restored.make_mask(4)
        rk4, rv4 = restored.update_and_fetch(
            mx.ones((1, 2, 4, 8), dtype=mx.float16),
            mx.ones((1, 2, 4, 8), dtype=mx.float16),
        )
        mx.eval(rk4, rv4)
        assert int(restored.offset) == 105
        assert int(restored._idx) == 37
        assert int(rk4.shape[2]) == 37
        if isinstance(mask4, mx.array):
            assert int(mask4.shape[-1]) == int(rk4.shape[2])
        else:
            assert mask4 == "causal"

        w_pool.drain()
        w_pool.drop_empty_extents()
        assert w_pool.pool_unclosed_leases == 0
    finally:
        w_pool.close()


def test_batch_qsa_and_nemochonk_multi_row_fallback_and_extend_deps():
    """Verify multi-row fallback dependency fan-out on QSA/Nemochonk, L==0
    dep retention, and _batch_deps/_split_deps/_extra_deps transfer across
    batch extend() and PagedBatchKVarNKVCache.merge()."""
    from gmlx.cache.paged_kv import PagedBatchKVCache, PagedBatchWindowKVCache
    from gmlx.cache.paged_kvarn import PagedBatchKVarNKVCache, PagedKVarNKVCache
    from gmlx.cache.paged_latent import PagedHyV4FlashKVCache
    from gmlx.cache.paged_quant import (
        PagedBatchQuantizedKVCache,
        PagedQuantizedKVCache,
    )

    qs_pool = PagePool(
        num_layers=1, page_size=128, context_length=512, pool_kind="qsa"
    )
    n_pool = PagePool(
        num_layers=1,
        page_size=128,
        context_length=512,
        pool_kind="dense",
        allow_latent=True,
    )
    d_pool = PagePool(
        num_layers=1, page_size=128, context_length=512, pool_kind="dense"
    )
    w_pool = PagePool(
        num_layers=1, page_size=128, context_length=512, pool_kind="window"
    )
    q_pool = PagePool(
        num_layers=1,
        page_size=128,
        context_length=512,
        pool_kind="dense",
        kv_quant_config={"scheme": "uniform", "bits": 8, "group_size": 64},
    )
    kv_pool = PagePool(
        num_layers=1, page_size=128, context_length=512, pool_kind="kvarn"
    )
    try:
        # 1. PagedBatchQSAKVCache 3-row fallback fans deps to every row and L==0 keeps deps.
        k4 = mx.ones((1, 2, 4, 16), dtype=mx.float16)
        v4 = mx.ones((1, 2, 4, 16), dtype=mx.float16)
        ik4 = mx.ones((1, 4, 8), dtype=mx.float16)
        h_q_b = mx.ones((1, 2), dtype=mx.float32)
        h_q_e = mx.ones((1, 2), dtype=mx.float32)

        r0 = PagedQSAKVCache.create(qs_pool, qs_pool.create_lease(), 0, ratio=4)
        r0.append_qsa(k4, v4, ik4)
        mx.eval(*r0.pool_eval_arrays())
        r1 = PagedQSAKVCache.create(qs_pool, qs_pool.create_lease(), 0, ratio=4)
        r2 = PagedQSAKVCache.create(qs_pool, qs_pool.create_lease(), 0, ratio=4)
        r2.append_qsa(k4, v4, ik4)
        mx.eval(*r2.pool_eval_arrays())

        def _fail_r1(*_a, **_kw):
            r1._fall_back_dense()
            return False

        r1._prepare_row_for_append = _fail_r1  # type: ignore[method-assign]
        bq = PagedBatchQSAKVCache(qs_pool, 0, [r0, r1, r2])
        bq._batch_deps = [h_q_b]
        bq._extra_deps = [h_q_e]
        seen_r0_deps: list[mx.array] = []
        orig_r0_note = r0.note_extra_deps

        def _spy_r0_note(arrs):
            seen_r0_deps.extend(arrs)
            return orig_r0_note(arrs)

        r0.note_extra_deps = _spy_r0_note  # type: ignore[method-assign]
        assert (
            bq.append_batch_qsa(
                mx.ones((3, 2, 1, 16), dtype=mx.float16),
                mx.ones((3, 2, 1, 16), dtype=mx.float16),
                mx.ones((3, 1, 8), dtype=mx.float16),
            )
            is False
        )
        assert bq._batch_deps == []
        assert bq._extra_deps == []
        assert any(a is h_q_b for a in seen_r0_deps)
        assert any(a is h_q_e for a in seen_r0_deps)
        assert any(a is h_q_b for a in object.__getattribute__(r1, "_extra_deps"))
        assert any(a is h_q_e for a in object.__getattribute__(r1, "_extra_deps"))
        assert any(a is h_q_b for a in object.__getattribute__(r2, "_split_deps"))
        assert any(a is h_q_e for a in object.__getattribute__(r2, "_split_deps"))
        # Calling again with r1 now dense-fallback exits early without clearing deps.
        bq._batch_deps = [h_q_b]
        bq._extra_deps = [h_q_e]
        assert (
            bq.append_batch_qsa(
                mx.ones((3, 2, 1, 16), dtype=mx.float16),
                mx.ones((3, 2, 1, 16), dtype=mx.float16),
                mx.ones((3, 1, 8), dtype=mx.float16),
            )
            is False
        )
        assert any(a is h_q_b for a in bq._batch_deps)
        assert any(a is h_q_e for a in bq._extra_deps)
        bq.release()

        # L == 0 early return on compatible active PagedBatchQSAKVCache preserves _batch_deps.
        q_ok = PagedQSAKVCache.create(qs_pool, qs_pool.create_lease(), 0, ratio=4)
        bq_ok = PagedBatchQSAKVCache(qs_pool, 0, [q_ok])
        bq_ok._batch_deps = [h_q_b]
        assert (
            bq_ok.append_batch_qsa(
                mx.zeros((1, 2, 0, 16), dtype=mx.float16),
                mx.zeros((1, 2, 0, 16), dtype=mx.float16),
                mx.zeros((1, 0, 8), dtype=mx.float16),
            )
            is True
        )
        assert any(a is h_q_b for a in bq_ok._batch_deps)
        bq_ok.release()

        # 2. PagedBatchNemochonkAttnCache mixed fallback attaches prev_deps to all rows and L==0 keeps deps.
        n0 = PagedNemochonkAttnCache.create(n_pool, n_pool.create_lease(), 0)
        n0.append(k4, v4, ik4)
        n0._switch_lease_to_dense()
        n1 = PagedNemochonkAttnCache.create(n_pool, n_pool.create_lease(), 0)
        bn = PagedBatchNemochonkAttnCache(n_pool, 0, [n0, n1])
        h_n_b = mx.ones((1, 2), dtype=mx.float32)
        h_n_e = mx.ones((1, 2), dtype=mx.float32)
        bn._batch_deps = [h_n_b]
        bn._extra_deps = [h_n_e]
        bn.append_batch(
            mx.zeros((2, 2, 0, 16), dtype=mx.float16),
            mx.zeros((2, 2, 0, 16), dtype=mx.float16),
            mx.zeros((2, 0, 8), dtype=mx.float16),
        )
        assert any(a is h_n_b for a in bn._batch_deps)
        assert any(a is h_n_e for a in bn._extra_deps)

        seen_depends_calls: list[list[mx.array]] = []
        orig_depends = mx.depends
        import gmlx.cache.paged_latent as _plat

        orig_plat_mx = _plat.mx

        class _SpyMx:
            def __getattr__(self, name):
                return getattr(orig_plat_mx, name)

            def depends(self, x, deps):
                seen_depends_calls.append(list(deps))
                return orig_depends(x, deps)

        _plat.mx = _SpyMx()  # type: ignore[assignment]
        try:
            bn.append_batch(
                mx.ones((2, 2, 1, 16), dtype=mx.float16),
                mx.ones((2, 2, 1, 16), dtype=mx.float16),
                mx.ones((2, 1, 8), dtype=mx.float16),
            )
        finally:
            _plat.mx = orig_plat_mx
        assert bn._batch_deps == []
        assert bn._extra_deps == []
        assert any(
            any(a is h_n_b for a in call) and any(a is h_n_e for a in call)
            for call in seen_depends_calls
        )
        bn.release()

        # 3. extend() transfers _batch_deps across KV, window, quantized, and KVarN batches.
        h_d = mx.ones((1, 2), dtype=mx.float32)
        pb_a = PagedBatchKVCache(
            d_pool, 0, [PagedKVCache.create(d_pool, d_pool.create_lease(), 0)]
        )
        pb_b = PagedBatchKVCache(
            d_pool, 0, [PagedKVCache.create(d_pool, d_pool.create_lease(), 0)]
        )
        object.__setattr__(pb_b, "_batch_deps", [h_d])
        pb_a.extend(pb_b)
        assert any(a is h_d for a in pb_a.pool_eval_arrays())
        assert pb_b._batch_deps == []
        pb_a.release()

        h_w = mx.ones((1, 2), dtype=mx.float32)
        pw_a = PagedBatchWindowKVCache(
            w_pool,
            0,
            [PagedWindowKVCache.create(w_pool, w_pool.create_lease(window_size=64), 0, 64)],
            64,
        )
        pw_b = PagedBatchWindowKVCache(
            w_pool,
            0,
            [PagedWindowKVCache.create(w_pool, w_pool.create_lease(window_size=64), 0, 64)],
            64,
        )
        object.__setattr__(pw_b, "_batch_deps", [h_w])
        pw_a.extend(pw_b)
        assert any(a is h_w for a in pw_a.pool_eval_arrays())
        assert pw_b._batch_deps == []
        pw_a.release()

        h_q = mx.ones((1, 2), dtype=mx.float32)
        pq_a = PagedBatchQuantizedKVCache(
            q_pool,
            0,
            [PagedQuantizedKVCache.create(q_pool, q_pool.create_lease(), 0, group_size=64, bits=8)],
            group_size=64,
            bits=8,
        )
        pq_b = PagedBatchQuantizedKVCache(
            q_pool,
            0,
            [PagedQuantizedKVCache.create(q_pool, q_pool.create_lease(), 0, group_size=64, bits=8)],
            group_size=64,
            bits=8,
        )
        object.__setattr__(pq_b, "_batch_deps", [h_q])
        pq_a.extend(pq_b)
        assert any(a is h_q for a in pq_a.pool_eval_arrays())
        assert pq_b._batch_deps == []
        pq_a.release()

        # PagedBatchKVarNKVCache.merge + extend transfer _extra_deps, _split_deps, and _batch_deps.
        h_ke = mx.ones((1, 2), dtype=mx.float32)
        h_ks = mx.ones((1, 2), dtype=mx.float32)
        h_kb = mx.ones((1, 2), dtype=mx.float32)
        kv0 = PagedKVarNKVCache.create(
            kv_pool, kv_pool.create_lease(), 0, k_bits=6, v_bits=6, tail_tokens=256, sink_tokens=128
        )
        kv1 = PagedKVarNKVCache.create(
            kv_pool, kv_pool.create_lease(), 0, k_bits=6, v_bits=6, tail_tokens=256, sink_tokens=128
        )
        kv0._extra_deps.append(h_ke)
        kv1._split_deps.append(h_ks)
        kv_m = PagedBatchKVarNKVCache.merge([kv0, kv1])
        assert any(a is h_ke for a in kv_m.pool_eval_arrays())
        assert any(a is h_ks for a in kv_m.pool_eval_arrays())
        assert kv0._extra_deps == []
        assert kv1._split_deps == []
        kv_other = PagedBatchKVarNKVCache(
            kv_pool,
            0,
            [kv_pool.create_lease()],
            [0],
            k_bits=6,
            v_bits=6,
            tail_tokens=256,
            sink_tokens=128,
        )
        kv_other._batch_deps.append(h_kb)
        kv_m.extend(kv_other)
        assert any(a is h_kb for a in kv_m.pool_eval_arrays())
        assert kv_other._batch_deps == []

        # Non-empty filter keeps queued deps on unallocated survivors, clears on empty.
        kv_m.filter([0])
        assert any(a is h_kb for a in kv_m.pool_eval_arrays())
        kv_m.filter([])
        assert kv_m._batch_deps == []
        kv_m.release()

        # Allocated PagedBatchKVarNKVCache drains _batch_deps on update_and_fetch and filter().
        kv_alloc = PagedBatchKVarNKVCache(
            kv_pool,
            0,
            [kv_pool.create_lease()],
            [0],
            k_bits=6,
            v_bits=6,
            tail_tokens=256,
            sink_tokens=128,
        )
        kv_alloc._alloc(1, 2, 128)
        kv_alloc._idx = 4
        kv_alloc.ends = [4]
        kv_alloc.tail_ends = [4]
        h_ka = mx.ones((1, 2), dtype=mx.float32)
        prev_sk = kv_alloc.stage_k
        kv_alloc._batch_deps = [h_ka]
        kv_alloc.filter([0])
        assert kv_alloc._batch_deps == []
        assert kv_alloc.stage_k is not prev_sk
        if mx.metal.is_available() and mx.default_device().type == mx.DeviceType.gpu:
            h_ku = mx.ones((1, 2), dtype=mx.float32)
            kv_alloc._batch_deps = [h_ku]
            kv_alloc.update_and_fetch(
                mx.ones((1, 2, 2, 128), dtype=mx.float16),
                mx.ones((1, 2, 2, 128), dtype=mx.float16),
            )
            assert kv_alloc._batch_deps == []
        kv_alloc.release()

        # Empty dense-fallback merge preserves pending deps on BatchKVarNKVCache and BatchKVCache.
        h_kf = mx.ones((1, 2), dtype=mx.float32)
        kv_fb_a = PagedKVarNKVCache.create(
            kv_pool, kv_pool.create_lease(), 0, k_bits=6, v_bits=6, tail_tokens=256, sink_tokens=128
        )
        kv_fb_b = PagedKVarNKVCache.create(
            kv_pool, kv_pool.create_lease(), 0, k_bits=6, v_bits=6, tail_tokens=256, sink_tokens=128
        )
        kv_fb_a._switch_lease_to_dense()
        kv_fb_b._switch_lease_to_dense()
        kv_fb_a._extra_deps.append(h_kf)
        merged_kfb = PagedBatchKVarNKVCache.merge([kv_fb_a, kv_fb_b])
        assert any(a is h_kf for a in merged_kfb.__dict__.get("_extra_deps", ()))
        kv_fb_a.release()
        kv_fb_b.release()

        h_hf = mx.ones((1, 2), dtype=mx.float32)
        fh_a = PagedHyV4FlashKVCache.create(n_pool, n_pool.create_lease(), 0)
        fh_b = PagedHyV4FlashKVCache.create(n_pool, n_pool.create_lease(), 0)
        fh_a._switch_lease_to_dense()
        pbf_e = PagedBatchKVCache(n_pool, 0, [fh_a])
        object.__setattr__(pbf_e, "_batch_deps", [h_hf])
        merged_hf = PagedHyV4FlashKVCache.merge([pbf_e, fh_b])
        assert any(a is h_hf for a in merged_hf.__dict__.get("_extra_deps", ()))
        pbf_e.release()
        fh_b.release()

        for p in (qs_pool, n_pool, d_pool, w_pool, q_pool, kv_pool):
            p.drain()
            p.drop_empty_extents()
            assert p.pool_unclosed_leases == 0
    finally:
        qs_pool.close()
        n_pool.close()
        d_pool.close()
        w_pool.close()
        q_pool.close()
        kv_pool.close()


def test_empty_dense_fallback_extra_deps_and_wrap_lease_unwind_and_ingest_flags(
    monkeypatch,
):
    """Empty _dense_fallback paged caches queue depends_keys into _extra_deps
    or _batch_deps, wrap_*_prompt_cache unwinds leases on exceptions including
    peer kvarn_pool leases, and ingest_dense_stack_for_paged_batch keeps
    policy flags."""
    from gmlx._vendor.mlx_vlm import apc as _apc
    from gmlx.cache import kvarn_apc
    from gmlx.cache.kv_append import depends_keys
    from gmlx.cache.kv_cache import (
        BatchKVCache,
        BatchQuantizedKVCache,
        BatchRotatingKVCache,
        BufferedRotatingKVCache,
        CacheList,
        KVCache,
        QuantizedKVCache,
        RotatingKVCache,
        release_prompt_cache,
    )
    from gmlx.cache.kvarn_cache import BatchKVarNKVCache, KVarNKVCache
    from gmlx.cache.prefix_cache import _SPAN_TAG, _restore_entry
    from tests.helpers import pin_apc_arms
    from gmlx.cache.paged_kv import (
        PagedBatchKVCache,
        PagedBatchWindowKVCache,
        _entry_has_active_paged,
        ingest_dense_stack_for_paged_batch,
    )
    from gmlx.cache.paged_kvarn import PagedBatchKVarNKVCache, PagedKVarNKVCache
    from gmlx.cache.paged_quant import PagedQuantizedKVCache
    from gmlx.models.qwen4_exp.model import QSAKVCache

    d_pool = PagePool(
        num_layers=2, page_size=128, context_length=512, pool_kind="dense"
    )
    w_pool = PagePool(
        num_layers=2, page_size=128, context_length=512, pool_kind="window"
    )
    q_pool = PagePool(
        num_layers=2,
        page_size=128,
        context_length=512,
        pool_kind="dense",
        kv_quant_config={"scheme": "uniform", "bits": 8, "group_size": 64},
    )
    m_pool = PagePool(
        num_layers=1,
        page_size=128,
        context_length=512,
        pool_kind="dense",
        allow_latent=True,
    )
    qs_pool = PagePool(
        num_layers=2, page_size=128, context_length=512, pool_kind="qsa"
    )
    kv_pool = PagePool(
        num_layers=2, page_size=128, context_length=512, pool_kind="kvarn"
    )
    try:
        # 1. Empty _dense_fallback caches queue depends_keys (including inside CacheList).
        h = mx.ones((1, 2), dtype=mx.float32)
        fb_cases = [
            (
                PagedKVCache.create(d_pool, d_pool.create_lease(), 0),
                "_extra_deps",
                lambda c: c.update_and_fetch(
                    mx.ones((1, 2, 2, 16), dtype=mx.float16),
                    mx.ones((1, 2, 2, 16), dtype=mx.float16),
                ),
            ),
            (
                PagedWindowKVCache.create(
                    w_pool, w_pool.create_lease(window_size=64), 0, 64
                ),
                "_extra_deps",
                lambda c: c.update_and_fetch(
                    mx.ones((1, 2, 2, 16), dtype=mx.float16),
                    mx.ones((1, 2, 2, 16), dtype=mx.float16),
                ),
            ),
            (
                PagedQuantizedKVCache.create(
                    q_pool, q_pool.create_lease(), 0, group_size=64, bits=8
                ),
                "_extra_deps",
                lambda c: c.update_and_fetch(
                    mx.ones((1, 2, 2, 64), dtype=mx.float16),
                    mx.ones((1, 2, 2, 64), dtype=mx.float16),
                ),
            ),
            (
                PagedMSAKVCache.create(m_pool, m_pool.create_lease(), 0),
                "_extra_deps",
                lambda c: c.update_and_fetch_msa(
                    mx.ones((1, 2, 2, 16), dtype=mx.float16),
                    mx.ones((1, 2, 2, 16), dtype=mx.float16),
                    mx.ones((1, 1, 2, 8), dtype=mx.float16),
                ),
            ),
            (
                PagedNemochonkAttnCache.create(m_pool, m_pool.create_lease(), 0),
                "_extra_deps",
                lambda c: c.append(
                    mx.ones((1, 2, 2, 16), dtype=mx.float16),
                    mx.ones((1, 2, 2, 16), dtype=mx.float16),
                    mx.ones((1, 2, 8), dtype=mx.float16),
                ),
            ),
            (
                PagedQSAKVCache.create(qs_pool, qs_pool.create_lease(), 0, ratio=4),
                "_extra_deps",
                lambda c: c.append_qsa(
                    mx.ones((1, 2, 2, 16), dtype=mx.float16),
                    mx.ones((1, 2, 2, 16), dtype=mx.float16),
                    mx.ones((1, 2, 8), dtype=mx.float16),
                ),
            ),
            (
                PagedKVarNKVCache.create(
                    kv_pool,
                    kv_pool.create_lease(),
                    0,
                    k_bits=6,
                    v_bits=6,
                    tail_tokens=256,
                    sink_tokens=128,
                ),
                "_extra_deps",
                lambda c: c.update_and_fetch(
                    mx.ones((1, 2, 2, 128), dtype=mx.float16),
                    mx.ones((1, 2, 2, 128), dtype=mx.float16),
                ),
            ),
        ]
        for cache, attr, write_fn in fb_cases:
            cache._switch_lease_to_dense()
            assert cache._dense_fallback is True
            cl = CacheList(KVCache(), cache)
            depends_keys(cl, h)
            assert any(a is h for a in object.__getattribute__(cache, attr))
            assert any(a is h for a in cache.pool_eval_arrays())
            snap = cache.snapshot_cursor()
            object.__getattribute__(cache, attr).clear()
            cache.restore_cursor(snap)
            assert any(a is h for a in object.__getattribute__(cache, attr))
            if isinstance(cache, PagedKVarNKVCache):
                cache.restore_dense_kvarn(
                    KVarNKVCache(
                        k_bits=6, v_bits=6, tail_tokens=256, sink_tokens=128
                    )
                )
                assert any(a is h for a in object.__getattribute__(cache, attr))
            write_fn(cache)
            assert object.__getattribute__(cache, attr) == []

        pbk_fb = PagedBatchKVarNKVCache(
            kv_pool,
            0,
            [kv_pool.create_lease()],
            [0],
            k_bits=6,
            v_bits=6,
            tail_tokens=256,
            sink_tokens=128,
        )
        pbk_fb._switch_batch_to_dense()
        depends_keys(pbk_fb, h)
        assert any(a is h for a in pbk_fb._batch_deps)
        assert any(a is h for a in pbk_fb.pool_eval_arrays())
        pbk_fb.update_and_fetch(
            mx.ones((1, 2, 2, 128), dtype=mx.float16),
            mx.ones((1, 2, 2, 128), dtype=mx.float16),
        )
        assert pbk_fb._batch_deps == []

        # Empty PagedBatchKVCache and PagedBatchKVarNKVCache report inactive.
        pb_empty = PagedBatchKVCache(d_pool, 0, [])
        assert _entry_has_active_paged(pb_empty) is False
        pbk_empty = PagedBatchKVarNKVCache(kv_pool, 0, [], [])
        assert _entry_has_active_paged(pbk_empty) is False
        pbk_rel = PagedBatchKVarNKVCache(
            kv_pool,
            0,
            [kv_pool.create_lease()],
            [0],
            k_bits=6,
            v_bits=6,
            tail_tokens=256,
            sink_tokens=128,
        )
        assert _entry_has_active_paged(pbk_rel) is True
        pbk_rel.release()
        assert _entry_has_active_paged(pbk_rel) is False

        # 2. wrap_prompt_cache & wrap_batch_prompt_cache unwind all leases on error.
        with pytest.raises(ValueError):
            qs_pool.wrap_prompt_cache([QSAKVCache(ratio=3), QSAKVCache(ratio=4)])
        assert qs_pool.pool_unclosed_leases == 0

        with pytest.raises(ValueError):
            q_pool.wrap_prompt_cache(
                [QuantizedKVCache(group_size=64, bits=8), QuantizedKVCache(group_size=64, bits=4)]
            )
        assert q_pool.pool_unclosed_leases == 0

        q_peer = PagePool(
            num_layers=2,
            page_size=128,
            context_length=512,
            pool_kind="dense",
            kv_quant_config={"scheme": "uniform", "bits": 8, "group_size": 64},
        )
        kv_peer = PagePool(
            num_layers=1, page_size=128, context_length=512, pool_kind="kvarn"
        )
        q_peer.kvarn_pool = kv_peer
        try:
            with pytest.raises(ValueError):
                q_peer.wrap_prompt_cache(
                    [
                        KVarNKVCache(k_bits=6, v_bits=6, tail_tokens=256, sink_tokens=128),
                        QuantizedKVCache(group_size=64, bits=8),
                        QuantizedKVCache(group_size=64, bits=4),
                    ]
                )
            assert kv_peer.pool_unclosed_leases == 0
            assert q_peer.pool_unclosed_leases == 0

            with pytest.raises(ValueError):
                q_peer.wrap_batch_prompt_cache(
                    [
                        BatchKVarNKVCache([0], k_bits=6, v_bits=6, tail_tokens=256, sink_tokens=128),
                        BatchQuantizedKVCache([0], group_size=64, bits=8),
                        BatchQuantizedKVCache([0], group_size=64, bits=4),
                    ],
                    [0],
                )
            assert kv_peer.pool_unclosed_leases == 0
            assert q_peer.pool_unclosed_leases == 0
        finally:
            q_peer.close()
            kv_peer.close()

        # 3. ingest_dense_stack_for_paged_batch preserves policy flags across arms.
        ca_d = PagedKVCache.create(d_pool, d_pool.create_lease(), 0)
        ca_d.kv_policy_exempt = True
        cb_d = BatchKVCache(left_padding=[0])
        cb_d.kv_quant_unsupported = True
        cb_d.kv_policy_exempt = False
        ing_d = ingest_dense_stack_for_paged_batch([ca_d], [cb_d])
        assert ing_d is not None
        assert getattr(ing_d[0], "kv_quant_unsupported", False) is True
        assert getattr(ing_d[0], "kv_policy_exempt", False) is True
        assert getattr(ing_d[0].rows[0], "kv_quant_unsupported", False) is True
        assert getattr(ing_d[0].rows[0], "kv_policy_exempt", False) is True
        ing_d[0].release()
        ca_d.release()

        ca_l = PagedKVCache.create(m_pool, m_pool.create_lease(), 0)
        ca_l.kv_quant_unsupported = True
        cb_l = BatchKVCache(left_padding=[0])
        cb_l.kv_policy_exempt = True
        ing_l = ingest_dense_stack_for_paged_batch([ca_l], [cb_l])
        assert ing_l is not None
        assert getattr(ing_l[0], "kv_quant_unsupported", False) is True
        assert getattr(ing_l[0], "kv_policy_exempt", False) is True
        assert getattr(ing_l[0].rows[0], "kv_quant_unsupported", False) is True
        assert getattr(ing_l[0].rows[0], "kv_policy_exempt", False) is True
        ing_l[0].release()
        ca_l.release()

        ca_w = PagedWindowKVCache.create(
            w_pool, w_pool.create_lease(window_size=64), 0, 64
        )
        ca_w.kv_policy_exempt = True
        cb_w = BatchRotatingKVCache(max_size=64, left_padding=[0])
        cb_w.kv_quant_unsupported = True
        ing_w = ingest_dense_stack_for_paged_batch([ca_w], [cb_w])
        assert ing_w is not None
        assert getattr(ing_w[0], "kv_quant_unsupported", False) is True
        assert getattr(ing_w[0], "kv_policy_exempt", False) is True
        assert getattr(ing_w[0].rows[0], "kv_quant_unsupported", False) is True
        assert getattr(ing_w[0].rows[0], "kv_policy_exempt", False) is True
        ing_w[0].release()
        ca_w.release()

        ca_q = PagedQuantizedKVCache.create(
            q_pool, q_pool.create_lease(), 0, group_size=64, bits=8
        )
        ca_q.kv_policy_exempt = True
        cb_q = BatchQuantizedKVCache([0], group_size=64, bits=8)
        cb_q.kv_quant_unsupported = True
        ing_q = ingest_dense_stack_for_paged_batch([ca_q], [cb_q])
        assert ing_q is not None
        assert getattr(ing_q[0], "kv_quant_unsupported", False) is True
        assert getattr(ing_q[0], "kv_policy_exempt", False) is True
        assert getattr(ing_q[0].rows[0], "kv_quant_unsupported", False) is True
        assert getattr(ing_q[0].rows[0], "kv_policy_exempt", False) is True
        ing_q[0].release()
        ca_q.release()

        # 4. Partial post-wrap window span restore into bare RotatingKVCache
        # and dense-fallback PagedWindowKVCache preserves flags and advances.
        lw_s = w_pool.create_lease(window_size=64)
        pw0_s = PagedWindowKVCache.create(w_pool, lw_s, 0, max_size=32)
        pw1_s = PagedWindowKVCache.create(w_pool, lw_s, 1, max_size=64)
        pw0_s.kv_policy_exempt = True
        k32 = mx.ones((1, 2, 32, 8), dtype=mx.float16)
        v32 = mx.ones((1, 2, 32, 8), dtype=mx.float16)
        k64 = mx.ones((1, 2, 64, 8), dtype=mx.float16)
        v64 = mx.ones((1, 2, 64, 8), dtype=mx.float16)
        pw0_s.restore_dense_kv(k32, v32, 100)
        pw1_s.restore_dense_kv(k64, v64, 100)
        mx.eval(*pw0_s.pool_eval_arrays(), *pw1_s.pool_eval_arrays())
        sp_win = pw0_s.capture_l0_span()
        assert sp_win is not None
        release_prompt_cache([pw0_s, pw1_s])

        bare_rot = RotatingKVCache(max_size=64, keep=0)
        _restore_entry(bare_rot, (_SPAN_TAG, sp_win))
        assert type(bare_rot) is BufferedRotatingKVCache
        assert int(bare_rot.offset) == 100
        assert int(bare_rot._idx) == 32
        assert int(bare_rot.start_position) == 68
        assert getattr(bare_rot, "kv_policy_exempt", False) is True
        rk_b1, rv_b1 = bare_rot.update_and_fetch(
            mx.ones((1, 2, 1, 8), dtype=mx.float16),
            mx.ones((1, 2, 1, 8), dtype=mx.float16),
        )
        mx.eval(rk_b1, rv_b1)
        rk_b4, rv_b4 = bare_rot.update_and_fetch(
            mx.ones((1, 2, 4, 8), dtype=mx.float16),
            mx.ones((1, 2, 4, 8), dtype=mx.float16),
        )
        mx.eval(rk_b4, rv_b4)
        assert int(bare_rot.offset) == 105
        assert int(bare_rot._idx) == 37

        pw_fb = PagedWindowKVCache.create(
            w_pool, w_pool.create_lease(window_size=64), 0, max_size=64
        )
        pw_fb._switch_lease_to_dense()
        pw_fb.restore_l0_span(sp_win)
        assert type(pw_fb._dense) is BufferedRotatingKVCache
        assert getattr(pw_fb._dense, "kv_policy_exempt", False) is True
        sp_win.release()

        # 5. KVarNPageSpan and kvarn_apc.clone_entry preserve policy flags.
        pin_apc_arms(monkeypatch)
        monkeypatch.setattr(_apc, "_gmlx_kvarn_apc", False, raising=False)
        kvarn_apc.install_kvarn_apc()
        kv_src = PagedKVarNKVCache.create(
            kv_pool,
            kv_pool.create_lease(),
            0,
            k_bits=6,
            v_bits=6,
            tail_tokens=256,
            sink_tokens=128,
        )
        kv_src.kv_policy_exempt = True
        kv_src._alloc_side_buffers(2, 128)
        kv_src.offset = 4
        ksp = kv_src.capture_kvarn_span(retire=False)
        assert ksp is not None
        assert ksp.kv_policy_exempt is True
        dkv = ksp.to_dense_kvarn()
        assert getattr(dkv, "kv_policy_exempt", False) is True
        kv_dst = PagedKVarNKVCache.create(
            kv_pool,
            kv_pool.create_lease(),
            0,
            k_bits=6,
            v_bits=6,
            tail_tokens=256,
            sink_tokens=128,
        )
        kv_dst.restore_kvarn_span(ksp)
        assert getattr(kv_dst, "kv_policy_exempt", False) is True
        cloned_kv = _apc._clone_cache_entry_for_apc(
            kv_src, min_capacity_tokens=None, eval_targets=[]
        )
        assert cloned_kv is not None
        assert getattr(cloned_kv, "kv_policy_exempt", False) is True
        ksp.release()
        kv_src.release()
        kv_dst.release()

        # 6. Asymmetric hk != hv width-0 values in PagedBatchWindowKVCache.
        lw_asym = w_pool.create_lease(window_size=64)
        pw_asym = PagedWindowKVCache.create(w_pool, lw_asym, 0, max_size=64)
        pbw_asym = PagedBatchWindowKVCache(w_pool, 0, [pw_asym], 64)
        k_as = mx.ones((1, 1, 4, 16), dtype=mx.float16)
        v_as = mx.zeros((1, 4, 4, 0), dtype=mx.float16)
        kp_as, vp_as = pbw_asym._pad_step_kv([(0, k_as, v_as, 0)], 4)
        assert tuple(kp_as.shape) == (1, 1, 4, 16)
        assert tuple(vp_as.shape) == (1, 4, 4, 0)
        pw_asym._switch_lease_to_dense()
        pw_asym._dense.keys = k_as
        pw_asym._dense.values = v_as
        pw_asym._dense.offset = 4
        pw_asym._dense._idx = 4
        pw_asym.kv_policy_exempt = True
        dense_asym = pbw_asym.to_dense_batch()
        assert tuple(dense_asym.keys.shape) == (1, 1, 4, 16)
        assert tuple(dense_asym.values.shape) == (1, 4, 4, 0)
        assert getattr(dense_asym, "kv_policy_exempt", False) is True
        pbw_asym.release()

        for p in (d_pool, w_pool, q_pool, m_pool, qs_pool, kv_pool):
            p.drain()
            p.drop_empty_extents()
            assert p.pool_unclosed_leases == 0
    finally:
        d_pool.close()
        w_pool.close()
        q_pool.close()
        m_pool.close()
        qs_pool.close()
        kv_pool.close()
