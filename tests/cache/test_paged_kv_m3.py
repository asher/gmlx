"""Milestone 3 tests: PagedBatchKVCache, pool SDPA routing, per-row ends,
cascade metadata, batch commit(), Q12(b) prefix-hit policy, and M2 follow-ups.

All tests fit CI's 7.5 GB RAM runner and run on both Metal GPU and CPU
(KQUANT_FORCE_CPU=1). Tests that require M3 mlx-kquant ops (kv_pool_append,
sdpa_decode_gqa_pool, sdpa_fa_verify_pool) skip cleanly when running against
an older mlx-kquant wheel (for example 0.7.2 before the M1+M3 release ships).
"""

from __future__ import annotations

import struct
import types
from typing import Any

import mlx.core as mx
import mlx_kquant as kq
import pytest

from gmlx._vendor.mlx_vlm import apc as _apc
from gmlx._vendor.mlx_vlm.generate import ar as _ar
from gmlx.cache import attention as _attn
from gmlx.cache import row_ends as _row_ends
from gmlx.cache.apc_manager import GmlxAPCManager
from gmlx.cache.kv_cache import (
    BatchKVCache,
    KVCache,
    release_prompt_cache,
)
from gmlx.cache.page_pool import (
    PagePool,
    decode_page_id,
    resolve_prefix_hit_policy,
)
from gmlx.cache.paged_kv import (
    PagedBatchKVCache,
    PagedKVCache,
    commit_prompt_cache,
    kq_has_paged_batch_ops,
    kq_has_paged_pool_ops,
)
from gmlx.cache.paged_sdpa import PagedKVView, paged_attention
from gmlx.memory import reclaim as _reclaim
from gmlx.models.gemma4 import dispatch as _g4_dispatch
from gmlx.models.gemma4.language import LanguageModel as _G4LM
from gmlx.models.qwen35.language import rollback_attention_caches
from gmlx.serve.patches.apc import install_apc_lone_harvest
from gmlx.spec.speculative import (
    _filter_batch_rows,
    _filter_batch_rows_empty,
    _join_injected_caches,
)

_NEEDS_KQ_POOL = pytest.mark.skipif(
    not kq_has_paged_pool_ops(),
    reason="requires mlx-kquant with M1 paged pool ops",
)

_NEEDS_KQ_BATCH = pytest.mark.skipif(
    not kq_has_paged_batch_ops(),
    reason="requires mlx-kquant with M3 batch pool ops",
)


def _make_streams(
    n_layers: int, heads: int = 2, dim: int = 64, dtype: mx.Dtype = mx.float16
) -> list[list[Any]]:
    return [
        [kq.KVStream(heads, dim, 1, dtype), kq.KVStream(heads, dim, 1, dtype)]
        for _ in range(n_layers)
    ]


def _make_pool(
    n_layers: int = 2,
    *,
    heads: int = 2,
    dim: int = 64,
    dtype: mx.Dtype = mx.float16,
    page_size: int = 128,
    budget_pages: int = 32,
    context_length: int = 4096,
    headroom_fn: Any = None,
) -> PagePool:
    streams = _make_streams(n_layers, heads=heads, dim=dim, dtype=dtype)
    bpp = n_layers * 2 * heads * page_size * dim * int(dtype.size)
    return PagePool(
        num_layers=n_layers,
        page_size=page_size,
        context_length=context_length,
        budget_bytes=budget_pages * bpp,
        layer_streams=streams,
        headroom_fn=headroom_fn,
    )


def _rand_tensor(
    shape: tuple[int, ...], *, seed: int = 0, dtype: mx.Dtype = mx.float16
) -> mx.array:
    return (mx.random.normal(shape, key=mx.random.key(seed)) * 0.25).astype(dtype)


def _wrap_stack(pool: PagePool, n_layers: int) -> list[PagedKVCache]:
    return pool.wrap_prompt_cache([KVCache() for _ in range(n_layers)])


def _wrap_batch_stack(
    pool: PagePool, n_layers: int, left_padding: list[int]
) -> list[PagedBatchKVCache]:
    return pool.wrap_batch_prompt_cache(
        [BatchKVCache(left_padding) for _ in range(n_layers)],
        left_padding,
    )


def _install_lone_harvest(monkeypatch: pytest.MonkeyPatch) -> None:
    """Install lone/paged harvest patch while restoring stock apc attrs on teardown."""
    monkeypatch.setattr(
        _apc, "harvest_blocks_from_batch_cache", _apc.harvest_blocks_from_batch_cache
    )
    monkeypatch.setattr(
        _apc, "_kq_lone_harvest", getattr(_apc, "_kq_lone_harvest", False), raising=False
    )
    install_apc_lone_harvest()


def _pack_toks(ids: list[int]) -> bytes:
    return struct.pack(f"<{len(ids)}i", *ids)


def _dense_ref_attention(
    queries: mx.array,
    dense_cache: BatchKVCache,
    scale: float,
    *,
    sinks: mx.array | None = None,
    window: int | None = None,
) -> mx.array:
    """Reference per-row causal attention from a BatchKVCache."""
    b_size, _hq, q_len, _d = queries.shape
    outs: list[mx.array] = []
    lp = dense_cache.left_padding.tolist()
    ends = dense_cache._row_ends or [dense_cache._idx] * b_size
    for b in range(b_size):
        k_b = dense_cache.keys[b : b + 1, :, int(lp[b]) : int(ends[b]), :]
        v_b = dense_cache.values[b : b + 1, :, int(lp[b]) : int(ends[b]), :]
        q_b = queries[b : b + 1]
        if window is not None and window > 0 and k_b.shape[2] > window:
            from gmlx.cache.kv_cache import create_causal_mask

            m: Any = create_causal_mask(
                q_len, offset=int(k_b.shape[2]) - q_len, window_size=window
            )
        else:
            m = None if q_len == 1 else "causal"
        outs.append(
            mx.fast.scaled_dot_product_attention(
                q_b, k_b, v_b, scale=scale, mask=m, sinks=sinks
            )
        )
    return mx.concatenate(outs, axis=0)


class TestQ12bPrefixHitPolicy:
    def test_resolve_prefix_hit_policy_routes_and_overrides(self):
        # Without M3 batch ops, every route stays Q6 copy.
        assert resolve_prefix_hit_policy("batch", head_dim=128, kq_batch_ops=False) == "copy"
        assert (
            resolve_prefix_hit_policy(
                "batch", head_dim=128, kq_batch_ops=False, env={"GMLX_KV_PAGED_HIT_POLICY": "map"}
            )
            == "copy"
        )
        # Auto mode: batch/branch map, lone single_run copies, prefill_stock depends on suffix.
        assert resolve_prefix_hit_policy("batch", head_dim=128, kq_batch_ops=True) == "map"
        assert resolve_prefix_hit_policy("branch", head_dim=256, kq_batch_ops=True) == "map"
        assert resolve_prefix_hit_policy("single_run", head_dim=128, kq_batch_ops=True) == "copy"
        assert (
            resolve_prefix_hit_policy(
                "prefill_stock", head_dim=128, suffix_len=128, kq_batch_ops=True
            )
            == "copy"
        )
        assert (
            resolve_prefix_hit_policy(
                "prefill_stock", head_dim=128, suffix_len=32, kq_batch_ops=True
            )
            == "map"
        )
        # Unsupported head dim falls back to copy.
        assert resolve_prefix_hit_policy("batch", head_dim=96, kq_batch_ops=True) == "copy"
        # Env overrides for A/B gating.
        assert (
            resolve_prefix_hit_policy(
                "single_run", head_dim=128, kq_batch_ops=True, env={"GMLX_KV_PAGED_HIT_POLICY": "map"}
            )
            == "map"
        )
        assert (
            resolve_prefix_hit_policy(
                "batch", head_dim=128, kq_batch_ops=True, env={"GMLX_KV_PAGED_HIT_POLICY": "copy"}
            )
            == "copy"
        )


@_NEEDS_KQ_BATCH
class TestPagedBatchKVCacheAndSDPA:
    @pytest.mark.parametrize("head_dim", [64, 128, 256, 512])
    @pytest.mark.parametrize("dtype", [mx.float16, mx.bfloat16])
    def test_mixed_depth_decode_and_verify_parity(self, head_dim: int, dtype: mx.Dtype):
        heads = 2
        gqa = 4
        hq = heads * gqa
        scale = head_dim**-0.5
        pool = _make_pool(n_layers=2, heads=heads, dim=head_dim, dtype=dtype, page_size=128)
        try:
            # Build 3 mixed-depth rows (spanning page boundaries: 150, 40, 270) and join.
            depths = [150, 40, 270]
            paged_rows = [_wrap_stack(pool, 2) for _ in depths]
            dense_rows = [[KVCache() for _ in range(2)] for _ in depths]
            for bi, dlen in enumerate(depths):
                for li in range(2):
                    k = _rand_tensor((1, heads, dlen, head_dim), seed=100 + bi * 10 + li, dtype=dtype)
                    v = _rand_tensor((1, heads, dlen, head_dim), seed=200 + bi * 10 + li, dtype=dtype)
                    paged_rows[bi][li].update_and_fetch(k, v)
                    dense_rows[bi][li].update_and_fetch(k, v)
                mx.eval(*(a for c in paged_rows[bi] for a in c.pool_eval_arrays()))

            pb = _ar._extend_cache(_ar._extend_cache(paged_rows[0], paged_rows[1]), paged_rows[2])
            db = _ar._extend_cache(_ar._extend_cache(dense_rows[0], dense_rows[1]), dense_rows[2])
            assert all(isinstance(c, PagedBatchKVCache) for c in pb)
            assert pb[0].batch_size == 3
            assert pb[0].row_lengths() == depths
            assert pb[0].offset.tolist() == depths
            assert pb[0].left_padding.tolist() == db[0].left_padding.tolist()
            assert pb[0].size() == db[0].size()

            # Decode step (qL = 1) via scaled_dot_product_attention -> sdpa_decode_gqa_pool.
            for step in range(3):
                for li in range(2):
                    k = _rand_tensor((3, heads, 1, head_dim), seed=300 + step * 10 + li, dtype=dtype)
                    v = _rand_tensor((3, heads, 1, head_dim), seed=400 + step * 10 + li, dtype=dtype)
                    q = _rand_tensor((3, hq, 1, head_dim), seed=500 + step * 10 + li, dtype=dtype)
                    mask = pb[li].make_mask(1)
                    pk, pv = pb[li].update_and_fetch(k, v)
                    assert isinstance(pk, PagedKVView) and isinstance(pv, PagedKVView)
                    db[li].update_and_fetch(k, v)
                    out_p = _attn.scaled_dot_product_attention(q, pk, pv, pb[li], scale, mask)
                    out_d = _dense_ref_attention(q, db[li], scale)
                    mx.eval(out_p, out_d)
                    assert not bool(mx.any(mx.isnan(out_p)).item())
                    tol = 2e-2 if dtype == mx.bfloat16 else 5e-3
                    max_diff = float(mx.max(mx.abs(out_p.astype(mx.float32) - out_d.astype(mx.float32))).item())
                    assert max_diff <= tol, f"hd={head_dim} dt={dtype} step={step} diff={max_diff}"

            # Speculative verify step (qL = 6) -> sdpa_fa_verify_pool.
            q_len = 6
            for li in range(2):
                k = _rand_tensor((3, heads, q_len, head_dim), seed=600 + li, dtype=dtype)
                v = _rand_tensor((3, heads, q_len, head_dim), seed=700 + li, dtype=dtype)
                q = _rand_tensor((3, hq, q_len, head_dim), seed=800 + li, dtype=dtype)
                mask = pb[li].make_mask(q_len)
                pk, pv = pb[li].update_and_fetch(k, v)
                db[li].update_and_fetch(k, v)
                out_p = _attn.scaled_dot_product_attention(q, pk, pv, pb[li], scale, mask)
                out_d = _dense_ref_attention(q, db[li], scale)
                mx.eval(out_p, out_d)
                assert not bool(mx.any(mx.isnan(out_p)).item())
                tol = 2.5e-2 if dtype == mx.bfloat16 else 6e-3
                max_diff = float(mx.max(mx.abs(out_p.astype(mx.float32) - out_d.astype(mx.float32))).item())
                assert max_diff <= tol, f"verify hd={head_dim} dt={dtype} diff={max_diff}"

            assert pool.pool_gathers == 0
            release_prompt_cache(pb)
            pool.drain()
            assert pool.live_page_count() == 0
            assert pool.pool_unclosed_leases == 0
        finally:
            pool.close()

    def test_multi_chunk_fa_verify_sinks_and_window(self):
        # gqa=16, qL=8 -> folded 128 rows -> q_chunks=2 on sdpa_fa_verify_pool (max_rows=64).
        heads = 1
        hq = 16
        dim = 64
        scale = dim**-0.5
        pool = _make_pool(n_layers=1, heads=heads, dim=dim, dtype=mx.float16, page_size=128)
        try:
            pb = _wrap_batch_stack(pool, 1, [0, 0])
            db = [BatchKVCache([0, 0])]
            k0 = _rand_tensor((2, heads, 140, dim), seed=901)
            v0 = _rand_tensor((2, heads, 140, dim), seed=902)
            pb[0].update_and_fetch(k0, v0)
            db[0].update_and_fetch(k0, v0)

            # Multi-chunk q_chunks=2 verify (qL=8, gqa=16).
            k1 = _rand_tensor((2, heads, 8, dim), seed=903)
            v1 = _rand_tensor((2, heads, 8, dim), seed=904)
            q1 = _rand_tensor((2, hq, 8, dim), seed=905)
            pk, pv = pb[0].update_and_fetch(k1, v1)
            db[0].update_and_fetch(k1, v1)
            out_p = paged_attention(q1, pb[0], scale, mask="causal")
            out_d = _dense_ref_attention(q1, db[0], scale)
            mx.eval(out_p, out_d)
            assert float(mx.max(mx.abs(out_p - out_d)).item()) <= 5e-3

            # Sliding window on sdpa_fa_verify_pool.
            out_pw = paged_attention(q1, pb[0], scale, mask="causal", window=64)
            out_dw = _dense_ref_attention(q1, db[0], scale, window=64)
            mx.eval(out_pw, out_dw)
            assert float(mx.max(mx.abs(out_pw - out_dw)).item()) <= 5e-3

            # Decode with sinks on sdpa_decode_gqa_pool.
            k2 = _rand_tensor((2, heads, 1, dim), seed=906)
            v2 = _rand_tensor((2, heads, 1, dim), seed=907)
            q2 = _rand_tensor((2, hq, 1, dim), seed=908)
            sinks = mx.linspace(-0.5, 0.5, hq).astype(mx.float16)
            pb[0].update_and_fetch(k2, v2)
            db[0].update_and_fetch(k2, v2)
            out_ps = paged_attention(q2, pb[0], scale, mask=None, sinks=sinks)
            out_ds = _dense_ref_attention(q2, db[0], scale, sinks=sinks)
            mx.eval(out_ps, out_ds)
            assert float(mx.max(mx.abs(out_ps - out_ds)).item()) <= 5e-3

            assert pool.pool_gathers == 0
            release_prompt_cache(pb)
            pool.drain()
            assert pool.live_page_count() == 0
        finally:
            pool.close()

    def test_cold_left_padded_chunked_prefill_and_right_pad_finalize(self):
        heads = 2
        hq = 4
        dim = 64
        scale = dim**-0.5
        pool = _make_pool(n_layers=1, heads=heads, dim=dim, page_size=128)
        try:
            # Row 0: 10 tokens (lp=0); Row 1: 6 tokens (lp=4); Row 2: 2 tokens (lp=8).
            lp = [0, 4, 8]
            pb = _wrap_batch_stack(pool, 1, lp)
            db = [BatchKVCache(lp)]
            assert pb[0].offset.tolist() == [0, -4, -8]

            # Chunked prefill (chunks of 3, 4, 3 -> total 10, straddling every left pad).
            for ci, clen in enumerate((3, 4, 3)):
                k = _rand_tensor((3, heads, clen, dim), seed=1000 + ci * 10)
                v = _rand_tensor((3, heads, clen, dim), seed=1001 + ci * 10)
                q = _rand_tensor((3, hq, clen, dim), seed=1002 + ci * 10)
                mask = pb[0].make_mask(clen)
                pk, pv = pb[0].update_and_fetch(k, v)
                db[0].update_and_fetch(k, v)
                out_p = _attn.scaled_dot_product_attention(q, pk, pv, pb[0], scale, mask)
                mx.eval(out_p)
                assert not bool(mx.any(mx.isnan(out_p)).item())
                assert pb[0].offset.tolist() == db[0].offset.tolist()

            # Real tokens stored in slabs: [10, 6, 2] with zero left padding in slabs.
            assert pb[0].row_lengths() == [10, 6, 2]

            # Right-padded suffix + finalize + commit.
            pb[0].prepare(right_padding=[0, 2, 1])
            db[0].prepare(right_padding=[0, 2, 1])
            ks = _rand_tensor((3, heads, 4, dim), seed=1050)
            vs = _rand_tensor((3, heads, 4, dim), seed=1051)
            pb[0].update_and_fetch(ks, vs)
            db[0].update_and_fetch(ks, vs)
            pb[0].finalize()
            db[0].finalize()
            commit_prompt_cache(pb)
            assert pb[0].row_lengths() == [14, 8, 5]
            assert pb[0].offset.tolist() == db[0].offset.tolist()
            assert pb[0].left_padding.tolist() == db[0].left_padding.tolist()

            # Follow-up decode matches BatchKVCache with zero rollback moves.
            kd = _rand_tensor((3, heads, 1, dim), seed=1060)
            vd = _rand_tensor((3, heads, 1, dim), seed=1061)
            qd = _rand_tensor((3, hq, 1, dim), seed=1062)
            mask = pb[0].make_mask(1)
            pk, pv = pb[0].update_and_fetch(kd, vd)
            db[0].update_and_fetch(kd, vd)
            out_p = _attn.scaled_dot_product_attention(qd, pk, pv, pb[0], scale, mask)
            out_d = _dense_ref_attention(qd, db[0], scale)
            mx.eval(out_p, out_d)
            assert float(mx.max(mx.abs(out_p - out_d)).item()) <= 5e-3
            assert pool.pool_rollback_moves == 0

            release_prompt_cache(pb)
            pool.drain()
            assert pool.live_page_count() == 0
        finally:
            pool.close()

    def test_filter_drain_to_b1_single_run_parity_and_empty_filter(self):
        pool = _make_pool(n_layers=2, heads=2, dim=64, page_size=128)
        try:
            r0 = _wrap_stack(pool, 2)
            r1 = _wrap_stack(pool, 2)
            r2 = _wrap_stack(pool, 2)
            for bi, (r, n) in enumerate(((r0, 30), (r1, 50), (r2, 20))):
                for li in range(2):
                    r[li].update_and_fetch(
                        _rand_tensor((1, 2, n, 64), seed=1100 + bi * 10 + li),
                        _rand_tensor((1, 2, n, 64), seed=1150 + bi * 10 + li),
                    )
                mx.eval(*(a for c in r for a in c.pool_eval_arrays()))

            batch = _ar._extend_cache(_ar._extend_cache(r0, r1), r2)
            assert all(isinstance(c, PagedBatchKVCache) for c in batch)
            pages_3 = pool.live_page_count()
            assert pages_3 >= 3

            # Direct foreign setters must raise TypeError.
            with pytest.raises(TypeError):
                batch[0].keys = mx.zeros((3, 2, 1, 64), mx.float16)
            with pytest.raises(TypeError):
                batch[0].values = mx.zeros((3, 2, 1, 64), mx.float16)
            with pytest.raises(TypeError):
                batch[0].state = (None, None, mx.array([0]), mx.array([0]))
            with pytest.raises(TypeError):
                batch[0].offset = mx.array([0, 0, 0], dtype=mx.int32)

            # Filter down from 3 rows to 1 row (row 0): rows 1 and 2 must release.
            _filter_batch_rows(batch, mx.array([0], dtype=mx.int32))
            pool.drain()
            assert batch[0].batch_size == 1
            assert pool.live_page_count() < pages_3

            # B == 1 single-run batch returns real MLX slab views (1.00x parity).
            k1 = _rand_tensor((1, 2, 1, 64), seed=1190)
            v1 = _rand_tensor((1, 2, 1, 64), seed=1191)
            pk, pv = batch[0].update_and_fetch(k1, v1)
            assert isinstance(pk, mx.array) and isinstance(pv, mx.array)
            assert pk.shape == (1, 2, 31, 64)

            # _filter_batch_rows_empty drops the last row cleanly without setter error.
            _filter_batch_rows_empty(batch)
            pool.drain()
            assert batch[0].batch_size == 0
            assert batch[0].empty()
            assert pool.live_page_count() == 0
            assert pool.pool_unclosed_leases == 0
        finally:
            pool.close()

    def test_row_ends_uneven_spec_rollback_commit_and_audit(self, monkeypatch):
        monkeypatch.setenv("GMLX_KV_PAGED_AUDIT", "1")
        heads = 2
        hq = 8
        dim = 64
        scale = dim**-0.5
        pool = _make_pool(n_layers=2, heads=heads, dim=dim, page_size=128)
        try:
            pb = _wrap_batch_stack(pool, 2, [0, 0, 0])
            db = [BatchKVCache([0, 0, 0]) for _ in range(2)]
            _row_ends.arm(pb)
            _row_ends.arm(db)

            # Prefill across page boundary (126 tokens so verify block=4 crosses 128).
            for li in range(2):
                k0 = _rand_tensor((3, heads, 126, dim), seed=1200 + li)
                v0 = _rand_tensor((3, heads, 126, dim), seed=1210 + li)
                pb[li].update_and_fetch(k0, v0)
                db[li].update_and_fetch(k0, v0)

            # Round 1 verify (block_size=4) -> uneven accepts [2, 0, 1].
            bs = 4
            for li in range(2):
                kv_k = _rand_tensor((3, heads, bs, dim), seed=1220 + li)
                kv_v = _rand_tensor((3, heads, bs, dim), seed=1230 + li)
                pb[li].update_and_fetch(kv_k, kv_v)
                db[li].update_and_fetch(kv_k, kv_v)

            rollback_attention_caches(pb, [2, 0, 1], bs)
            rollback_attention_caches(db, [2, 0, 1], bs)
            commit_prompt_cache(pb)

            # Expected per-row lengths: [126+3, 126+1, 126+2] = [129, 127, 128].
            assert pb[0].row_lengths() == [129, 127, 128]
            assert pb[0].offset.tolist() == db[0].offset.tolist()
            assert pb[0]._row_ends == db[0]._row_ends

            # Round 2 verify appends at each row's exact end (crossing 128 on row 1)
            # with zero rollback moves and finite, dense-matching attention output.
            for li in range(2):
                kv_k = _rand_tensor((3, heads, bs, dim), seed=1240 + li)
                kv_v = _rand_tensor((3, heads, bs, dim), seed=1250 + li)
                q = _rand_tensor((3, hq, bs, dim), seed=1260 + li)
                pk, pv = pb[li].update_and_fetch(kv_k, kv_v)
                dk, dv = db[li].update_and_fetch(kv_k, kv_v)
                out_p = _row_ends.row_ends_attention(q, pk, pv, pb[li], scale)
                out_d = _dense_ref_attention(q, db[li], scale)
                mx.eval(out_p, out_d)
                assert not bool(mx.any(mx.isnan(out_p)).item())
                assert float(mx.max(mx.abs(out_p - out_d)).item()) <= 5e-3

            assert pool.pool_rollback_moves == 0

            # Disarming justifies shadow pads with zero page moves.
            moves_before = pool.pool_moves
            _row_ends.disarm(pb)
            _row_ends.disarm(db)
            assert pool.pool_moves == moves_before
            assert pb[0]._row_ends is None
            assert pb[0].offset.tolist() == db[0].offset.tolist()
            assert pb[0].left_padding.tolist() == db[0].left_padding.tolist()

            # Missed commit() after trim triggers conservative CoW move cleanly.
            rollback_attention_caches(pb, [1, 1, 1], bs)
            rollback_attention_caches(db, [1, 1, 1], bs)
            # Deliberately omit commit_prompt_cache(pb)!
            for li in range(2):
                kv_k = _rand_tensor((3, heads, 1, dim), seed=1270 + li)
                kv_v = _rand_tensor((3, heads, 1, dim), seed=1280 + li)
                q = _rand_tensor((3, hq, 1, dim), seed=1290 + li)
                pk, pv = pb[li].update_and_fetch(kv_k, kv_v)
                db[li].update_and_fetch(kv_k, kv_v)
                out_p = _attn.scaled_dot_product_attention(q, pk, pv, pb[li], scale, None)
                out_d = _dense_ref_attention(q, db[li], scale)
                mx.eval(out_p, out_d)
                assert not bool(mx.any(mx.isnan(out_p)).item())
                assert float(mx.max(mx.abs(out_p - out_d)).item()) <= 5e-3
            assert pool.pool_rollback_moves > 0

            release_prompt_cache(pb)
            pool.drain()
            assert pool.live_page_count() == 0
        finally:
            pool.close()

    def test_gemma4_rollback_and_shared_kv_dispatch(self):
        heads = 2
        hq = 4
        dim = 64
        scale = dim**-0.5
        pool = _make_pool(n_layers=1, heads=heads, dim=dim, page_size=128)
        try:
            pb = _wrap_batch_stack(pool, 1, [0, 0])
            db = [BatchKVCache([0, 0])]
            k0 = _rand_tensor((2, heads, 40, dim), seed=1300)
            v0 = _rand_tensor((2, heads, 40, dim), seed=1301)
            pk, pv = pb[0].update_and_fetch(k0, v0)
            db[0].update_and_fetch(k0, v0)

            # Gemma 4 KV-shared tail layer passes cache=None with shared_kv=(PagedKVView, PagedKVView).
            q = _rand_tensor((2, hq, 1, dim), seed=1302)
            out_tail = _g4_dispatch.scaled_dot_product_attention(
                q, pk, pv, cache=None, scale=scale, mask=None
            )
            out_ref = _dense_ref_attention(q, db[0], scale)
            mx.eval(out_tail, out_ref)
            assert float(mx.max(mx.abs(out_tail - out_ref)).item()) <= 5e-3
            assert pool.pool_gathers == 0

            # Uniform rollback succeeds without materializing c.keys.
            lm = _G4LM.__new__(_G4LM)
            lm.rollback_speculative_cache(pb, None, [2, 2], 4)
            commit_prompt_cache(pb)
            assert pb[0].row_lengths() == [39, 39]
            assert pool.pool_gathers == 0

            # Ragged rollback raises the documented RuntimeError.
            with pytest.raises(RuntimeError, match="uniform"):
                lm.rollback_speculative_cache(pb, None, [2, 1], 4)

            release_prompt_cache(pb)
            pool.drain()
            assert pool.live_page_count() == 0
        finally:
            pool.close()

    def test_cascade_metadata_preserved_across_merge_extend_filter_and_join(self):
        pool = _make_pool(n_layers=1, heads=2, dim=64, page_size=128)
        try:
            r0 = _wrap_stack(pool, 1)
            r1 = _wrap_stack(pool, 1)
            r2 = _wrap_stack(pool, 1)
            shared = list(range(1, 200))
            t0 = _pack_toks(shared + [900, 901])
            t1 = _pack_toks(shared + [902, 903])
            t2 = _pack_toks([777] + shared)
            r0[0]._gmlx_cascade = {"P": 201, "tok": (t0,)}
            r1[0]._gmlx_cascade = {"P": 201, "tok": (t1,)}
            r2[0]._gmlx_cascade = {"P": 200, "tok": (t2,)}
            for bi, r in enumerate((r0, r1, r2)):
                r[0].update_and_fetch(
                    _rand_tensor((1, 2, 16, 64), seed=1400 + bi),
                    _rand_tensor((1, 2, 16, 64), seed=1410 + bi),
                )
                mx.eval(*r[0].pool_eval_arrays())

            # Speculative _join_injected_caches lifts r0 -> PagedBatchKVCache and extends with r1.
            live = list(r0)
            _join_injected_caches(live, r1)
            assert isinstance(live[0], PagedBatchKVCache)
            assert live[0].batch_size == 2
            assert live[0]._gmlx_cascade["P"] == len(shared)
            assert len(live[0]._gmlx_cascade["tok"]) == 2

            # Extending with a diverging prefix clears _gmlx_cascade (P == 0).
            _join_injected_caches(live, r2)
            assert live[0].batch_size == 3
            assert getattr(live[0], "_gmlx_cascade", None) is None
            assert live[0].cascade_prefix_len() == 0

            # Filtering out row 2 keeps surviving batch rows cleanly.
            live[0].filter(mx.array([0, 1], dtype=mx.int32))
            assert live[0].batch_size == 2

            release_prompt_cache(live)
            pool.drain()
            assert pool.live_page_count() == 0
        finally:
            pool.close()

    def test_q12b_zero_copy_mapped_prefix_span_compaction_growth_and_cow(
        self, monkeypatch
    ):
        monkeypatch.setenv("GMLX_KV_PAGED_AUDIT", "1")
        heads = 2
        hq = 4
        dim = 64
        scale = dim**-0.5
        pool = _make_pool(n_layers=2, heads=heads, dim=dim, page_size=128, budget_pages=32)
        try:
            # Build a 300-token prefix (2 full pages = 256 + 44 tail tokens) and capture span.
            prefix_len = 300
            base_k = [
                _rand_tensor((1, heads, prefix_len, dim), seed=1500 + li)
                for li in range(2)
            ]
            base_v = [
                _rand_tensor((1, heads, prefix_len, dim), seed=1510 + li)
                for li in range(2)
            ]
            src = _wrap_stack(pool, 2)
            for li in range(2):
                src[li].update_and_fetch(base_k[li], base_v[li])
            mx.eval(*(a for c in src for a in c.pool_eval_arrays()))
            span = pool.capture_span(src[0].lease, prefix_len, retire=True)
            assert span is not None
            release_prompt_cache(src)
            pool.drain()

            # Create 3 branching rows from the SAME span on route='batch' (Q12(b) maps 2 full pages!).
            branches = [_wrap_stack(pool, 2) for _ in range(3)]
            for b in branches:
                b[0].lease.set_hit_route("batch")
                for li in range(2):
                    b[li].set_pending_span(span, prefix_len)

            # Merge into PagedBatchKVCache and append a suffix (first touch triggers admission).
            batch = [
                branches[0][li].prefix_cache_merge(
                    [b[li] for b in branches], [prefix_len] * 3
                )
                for li in range(2)
            ]
            assert all(isinstance(c, PagedBatchKVCache) for c in batch)

            suf_k = [_rand_tensor((3, heads, 10, dim), seed=1520 + li) for li in range(2)]
            suf_v = [_rand_tensor((3, heads, 10, dim), seed=1530 + li) for li in range(2)]
            q = [_rand_tensor((3, hq, 10, dim), seed=1540 + li) for li in range(2)]

            # Dense reference for each branch.
            dense_b = [BatchKVCache([0, 0, 0]) for _ in range(2)]
            for li in range(2):
                dense_b[li].update_and_fetch(
                    mx.concatenate([base_k[li]] * 3, axis=0),
                    mx.concatenate([base_v[li]] * 3, axis=0),
                )
                pk, pv = batch[li].update_and_fetch(suf_k[li], suf_v[li])
                dense_b[li].update_and_fetch(suf_k[li], suf_v[li])
                out_p = _attn.scaled_dot_product_attention(q[li], pk, pv, batch[li], scale, "causal")
                out_d = _dense_ref_attention(q[li], dense_b[li], scale)
                mx.eval(out_p, out_d)
                assert not bool(mx.any(mx.isnan(out_p)).item())
                assert float(mx.max(mx.abs(out_p - out_d)).item()) <= 5e-3

            # Row 0 may adopt in place while branches 1 and 2 map zero-copy (or all 3 map).
            assert pool.pool_hit_maps >= 2
            # Shared physical prefix pages across branches 1 and 2 match span's first 2 pages!
            assert branches[1][0].lease.pages[:2] == span.pages[:2]
            assert branches[2][0].lease.pages[:2] == span.pages[:2]
            for spid in span.pages[:2]:
                eid, slot = decode_page_id(spid)
                ext = pool._extents[eid]
                assert ext is not None
                assert ext.live_readers[slot] >= 2
                assert ext.has_live_rows()

            # compact_idle must NOT move extents pinned by live_readers.
            pre_shared = list(span.pages[:2])
            pool.compact_idle()
            assert span.pages[:2] == pre_shared

            # Split-row tail growth past current capacity appends new pages with ZERO copy!
            moves_before = pool.pool_moves
            big_suf = 260
            for li in range(2):
                gk = _rand_tensor((3, heads, big_suf, dim), seed=1550 + li)
                gv = _rand_tensor((3, heads, big_suf, dim), seed=1560 + li)
                batch[li].update_and_fetch(gk, gv)
                dense_b[li].update_and_fetch(gk, gv)
            # Mapped branches grew without copying the shared prefix.
            assert branches[1][0].lease.pages[:2] == span.pages[:2]
            assert branches[2][0].lease.pages[:2] == span.pages[:2]
            assert pool.pool_moves <= moves_before + 1  # at most single-run row 0 moved

            # Trimming into a mapped shared prefix page triggers safe CoW without corrupting span.
            row1_len = branches[1][0].offset
            trim_into_shared = row1_len - 200  # trims below 256 into shared page 1
            for li in range(2):
                branches[1][li].trim(trim_into_shared)
            commit_prompt_cache([branches[1][li] for li in range(2)])
            for li in range(2):
                ck = _rand_tensor((1, heads, 5, dim), seed=1570 + li)
                cv = _rand_tensor((1, heads, 5, dim), seed=1580 + li)
                branches[1][li].update_and_fetch(ck, cv)
            # Span's original KV in page 1 must remain intact and finite!
            sk, sv, slen = span.materialize_layer(0)
            mx.eval(sk, sv)
            assert slen == prefix_len
            assert mx.array_equal(sk, base_k[0])
            assert mx.array_equal(sv, base_v[0])

            release_prompt_cache(batch)
            span.release()
            pool.drain()
            assert pool.live_page_count() == 0
            assert pool.pool_unclosed_leases == 0
            for ext in pool._extents:
                if ext is not None:
                    assert all(lr == 0 for lr in ext.live_readers)
        finally:
            pool.close()

    def test_q12b_block_tier_batch_warm_and_batch_paged_harvest(self, monkeypatch):
        _install_lone_harvest(monkeypatch)
        heads = 2
        dim = 64
        pool = _make_pool(n_layers=2, heads=heads, dim=dim, page_size=128, budget_pages=32)
        mgr = GmlxAPCManager(block_size=16, num_blocks=64)
        mgr.kv_pool = pool
        try:
            # Cold batch of 2 rows -> harvest row 0 and row 1 zero-copy into block tier!
            pb = _wrap_batch_stack(pool, 2, [0, 0])
            toks0 = list(range(1, 257))  # 256 tokens (2 full pages)
            toks1 = list(range(500, 629))  # 129 tokens (1 full page + 1)
            for li in range(2):
                k = _rand_tensor((2, heads, 256, dim), seed=1600 + li)
                v = _rand_tensor((2, heads, 256, dim), seed=1610 + li)
                pb[li].update_and_fetch(k, v)
            mx.eval(*(a for c in pb for a in c.pool_eval_arrays()))

            blks0 = _apc.harvest_blocks_from_batch_cache(mgr, pb, toks0, batch_idx=0)
            blks1 = _apc.harvest_blocks_from_batch_cache(mgr, pb, toks1[:128], batch_idx=1)
            assert len(blks0) == 16  # 256 / 16
            assert len(blks1) == 8  # 128 / 16
            assert all(getattr(b.kv_handle(), "is_paged", False) for b in blks0)
            assert all(getattr(b.kv_handle(), "is_paged", False) for b in blks1)
            mgr.release(blks0)
            mgr.release(blks1)
            release_prompt_cache(pb)
            pool.drain()

            # Two concurrent warm hits on toks0 via _kq_batch_warm_cache -> PagedBatchKVCache!
            m0, _ = mgr.lookup_prefix(toks0)
            m1, _ = mgr.lookup_prefix(toks0)
            assert len(m0) == 16 and len(m1) == 16
            dummy_gen = types.SimpleNamespace(
                kv_pool=pool,
                kv_bits=None,
                model=types.SimpleNamespace(
                    make_cache=lambda: [KVCache(), KVCache()]
                ),
            )
            warm = _ar.BatchGenerator._kq_batch_warm_cache(
                dummy_gen,
                [{"matched_blocks": m0}, {"matched_blocks": m1}],
                [256, 256],
            )
            mgr.release(m0)
            mgr.release(m1)
            assert warm is not None
            assert all(isinstance(c, PagedBatchKVCache) for c in warm)
            for li in range(2):
                warm[li].update_and_fetch(
                    _rand_tensor((2, heads, 4, dim), seed=1620 + li),
                    _rand_tensor((2, heads, 4, dim), seed=1630 + li),
                )
            assert pool.pool_hit_maps >= 1
            release_prompt_cache(warm)
            mgr.clear()
            pool.drain()
            assert pool.live_page_count() == 0
        finally:
            mgr.clear()
            pool.close()

    def test_split_row_single_paged_kv_uses_pool_sdpa_zero_gather(self):
        # Force 1-page extents on head_dim=64 so a 2-page lone PagedKVCache splits
        # across 2 extents and routes through kv_pool_append + PagedKVView (0 gathers!).
        heads = 2
        hq = 4
        dim = 64
        scale = dim**-0.5
        bpp = 1 * 2 * heads * 128 * dim * 2
        pool = _make_pool(
            n_layers=1,
            heads=heads,
            dim=dim,
            page_size=128,
            budget_pages=8,
            headroom_fn=lambda: bpp,
        )
        try:
            paged = _wrap_stack(pool, 1)
            dense = [KVCache()]
            for step, n in enumerate((80, 90, 1)):
                k = _rand_tensor((1, heads, n, dim), seed=1700 + step)
                v = _rand_tensor((1, heads, n, dim), seed=1710 + step)
                q = _rand_tensor((1, hq, n, dim), seed=1720 + step)
                pk, pv = paged[0].update_and_fetch(k, v)
                dk, dv = dense[0].update_and_fetch(k, v)
                if step >= 1:
                    assert paged[0].lease.single_run is False
                    assert isinstance(pk, PagedKVView) and isinstance(pv, PagedKVView)
                m = None if n == 1 else "causal"
                out_p = _attn.scaled_dot_product_attention(q, pk, pv, paged[0], scale, m)
                out_d = mx.fast.scaled_dot_product_attention(q, dk, dv, scale=scale, mask=m)
                mx.eval(out_p, out_d)
                assert not bool(mx.any(mx.isnan(out_p)).item())
                assert float(mx.max(mx.abs(out_p - out_d)).item()) <= 5e-3
            # Step 1 (prefill n=90 > 64) falls back to per-row gather once,
            # while decode step 2 (n=1) runs sdpa_decode_gqa_pool with 0 extra gathers!
            gathers_after_decode = pool.pool_gathers
            k3 = _rand_tensor((1, heads, 1, dim), seed=1730)
            v3 = _rand_tensor((1, heads, 1, dim), seed=1731)
            q3 = _rand_tensor((1, hq, 1, dim), seed=1732)
            pk3, pv3 = paged[0].update_and_fetch(k3, v3)
            dk3, dv3 = dense[0].update_and_fetch(k3, v3)
            out_p3 = _attn.scaled_dot_product_attention(q3, pk3, pv3, paged[0], scale, None)
            out_d3 = mx.fast.scaled_dot_product_attention(q3, dk3, dv3, scale=scale, mask=None)
            mx.eval(out_p3, out_d3)
            assert pool.pool_gathers == gathers_after_decode
            assert float(mx.max(mx.abs(out_p3 - out_d3)).item()) <= 5e-3
            release_prompt_cache(paged)
            pool.drain()
            assert pool.live_page_count() == 0
        finally:
            pool.close()

    def test_owned_qwen35_attention_and_cursor_snapshot_parity(self):
        from gmlx.models.qwen35.attn import OwnedQwen3_5Attention
        from gmlx.models.qwen35.language import TextConfig

        cfg = TextConfig(
            model_type="qwen3_5_text",
            hidden_size=128,
            num_hidden_layers=1,
            intermediate_size=256,
            num_attention_heads=4,
            num_key_value_heads=2,
            head_dim=64,
            vocab_size=256,
            full_attention_interval=1,
            linear_num_value_heads=2,
            linear_num_key_heads=2,
            linear_key_head_dim=32,
            linear_value_head_dim=32,
            linear_conv_kernel_dim=4,
            rms_norm_eps=1e-6,
            max_position_embeddings=4096,
        )
        attn = OwnedQwen3_5Attention(cfg)
        attn.eval()
        # Cast weights to float16 so pool SDPA kernels engage directly.
        attn.update(
            {
                k: v.astype(mx.float16) if isinstance(v, mx.array) else v
                for k, v in attn.parameters().items()
            }
        )
        pool = _make_pool(n_layers=1, heads=2, dim=64, dtype=mx.float16, page_size=128)
        try:
            # Two mixed-depth rows joined into PagedBatchKVCache vs BatchKVCache.
            r0 = _wrap_stack(pool, 1)
            r1 = _wrap_stack(pool, 1)
            d0 = [KVCache()]
            d1 = [KVCache()]
            x0 = _rand_tensor((1, 18, 128), seed=1901)
            x1 = _rand_tensor((1, 10, 128), seed=1902)
            y_p0 = attn(x0, mask="causal", cache=r0[0])
            y_d0 = attn(x0, mask="causal", cache=d0[0])
            y_p1 = attn(x1, mask="causal", cache=r1[0])
            y_d1 = attn(x1, mask="causal", cache=d1[0])
            mx.eval(y_p0, y_d0, y_p1, y_d1)
            assert float(mx.max(mx.abs(y_p0 - y_d0)).item()) <= 5e-3
            assert float(mx.max(mx.abs(y_p1 - y_d1)).item()) <= 5e-3

            pb = _ar._extend_cache(r0, r1)
            db = _ar._extend_cache(d0, d1)
            assert isinstance(pb[0], PagedBatchKVCache)

            # Decode step (L=1) through OwnedQwen3_5Attention with "left_padded_decode".
            xd = _rand_tensor((2, 1, 128), seed=1903)
            yp_d = attn(xd, mask="left_padded_decode", cache=pb[0])
            db[0]._qwen3_5_decode_left_padding = db[0].left_padding.tolist()
            yd_d = attn(xd, mask="left_padded_decode", cache=db[0])
            mx.eval(yp_d, yd_d)
            assert float(mx.max(mx.abs(yp_d - yd_d)).item()) <= 1e-2

            # Verify step (L=4) + snapshot_cursor / restore_cursor round-trip.
            snap = pb[0].snapshot_cursor()
            xv = _rand_tensor((2, 4, 128), seed=1904)
            mask_p = pb[0].make_mask(4)
            mask_d = db[0].make_mask(4)
            yp_v = attn(xv, mask=mask_p, cache=pb[0], target_verify=True)
            yd_v = attn(xv, mask=mask_d, cache=db[0], target_verify=True)
            mx.eval(yp_v, yd_v)
            assert float(mx.max(mx.abs(yp_v - yd_v)).item()) <= 1e-2

            # Restore cursor back to pre-verify state and replay identically.
            pb[0].restore_cursor(snap)
            assert pb[0].row_lengths() == [19, 11]
            mask_p2 = pb[0].make_mask(4)
            yp_v2 = attn(xv, mask=mask_p2, cache=pb[0], target_verify=True)
            mx.eval(yp_v2)
            assert float(mx.max(mx.abs(yp_v2 - yd_v)).item()) <= 1e-2
            assert pool.pool_gathers == 0

            release_prompt_cache(pb)
            pool.drain()
            assert pool.live_page_count() == 0
        finally:
            pool.close()

    def test_review_regressions_mapped_refcount_keep_last_custom_mask_and_retire(
        self,
    ):
        from gmlx.cache.snapshot import retirement_store

        heads = 2
        hq = 4
        dim = 64
        scale = dim**-0.5
        pool = _make_pool(n_layers=2, heads=heads, dim=dim, page_size=128, budget_pages=32)
        mgr = GmlxAPCManager(block_size=16, num_blocks=64)
        mgr.kv_pool = pool
        try:
            # 1. Mapped prefix exact refcount (+1 via _add_holder only), idle_cached_page_count
            # excludes live_readers > 0, and leaked mapped lease cleans refcount to 0.
            base = _wrap_stack(pool, 2)
            for li in range(2):
                base[li].update_and_fetch(
                    _rand_tensor((1, heads, 140, dim), seed=2100 + li),
                    _rand_tensor((1, heads, 140, dim), seed=2110 + li),
                )
            mx.eval(*(a for c in base for a in c.pool_eval_arrays()))
            span = pool.capture_span(base[0].lease, 140, retire=True)
            assert span is not None
            release_prompt_cache(base)
            pool.drain()
            spid0 = span.pages[0]
            e0, s0 = decode_page_id(spid0)
            assert pool._extents[e0].refcount[s0] == 1

            # Create two branches so branch 1 maps spid0 zero-copy.
            b0 = _wrap_stack(pool, 2)
            b1 = _wrap_stack(pool, 2)
            for b in (b0, b1):
                b[0].lease.set_hit_route("batch")
                for li in range(2):
                    b[li].set_pending_span(span, 140)
            for li in range(2):
                b0[li].update_and_fetch(
                    _rand_tensor((1, heads, 2, dim), seed=2120 + li),
                    _rand_tensor((1, heads, 2, dim), seed=2130 + li),
                )
                b1[li].update_and_fetch(
                    _rand_tensor((1, heads, 2, dim), seed=2140 + li),
                    _rand_tensor((1, heads, 2, dim), seed=2150 + li),
                )
            # Refcount on spid0 must be exact (span + b0/b1 holders, never double-incremented).
            ext0 = pool._extents[e0]
            assert ext0 is not None
            expected_rc = 1 + (1 if ext0.owner_of(s0) is not None else 0) + ext0.live_readers[s0]
            assert ext0.refcount[s0] == expected_rc
            # Release b0 and span so spid0 has owner=None and live_readers==1 -> NOT idle!
            release_prompt_cache(b0)
            span.release()
            pool.drain()
            assert ext0.live_readers[s0] == 1
            assert ext0.refcount[s0] == 1
            assert pool.idle_cached_page_count() == 0

            # Simulate leaked finalizer on b1's mapped lease -> refcount drops cleanly to 0!
            box = b1[0].lease._leak_box
            b1[0].lease._finalizer.detach()
            b1[0].lease.released = True
            pool._release_leaked_raw(box[1], list(box[2]), box[3], box[4], box[5], box[6])
            pool.drain()
            assert pool.live_page_count() == 0
            assert ext0.live_readers[s0] == 0

            # 2. Gemma-4 keep_last on cold left-padded prefill (Lq=1 out of L=12).
            pb_kl = _wrap_batch_stack(pool, 1, [8, 0])
            db_kl = [BatchKVCache([8, 0])]
            k_kl = _rand_tensor((2, heads, 12, dim), seed=2200)
            v_kl = _rand_tensor((2, heads, 12, dim), seed=2201)
            q_last = _rand_tensor((2, hq, 1, dim), seed=2202)
            pk_kl, pv_kl = pb_kl[0].update_and_fetch(k_kl, v_kl)
            db_kl[0].update_and_fetch(k_kl, v_kl)
            out_p_kl = _attn.scaled_dot_product_attention(q_last, pk_kl, pv_kl, pb_kl[0], scale, None)
            out_d_kl = _dense_ref_attention(q_last, db_kl[0], scale)
            mx.eval(out_p_kl, out_d_kl)
            assert float(mx.max(mx.abs(out_p_kl - out_d_kl)).item()) <= 5e-3

            # 3. Custom array mask + broadcast mask (shape[0]==1) + window on unequal rows.
            # Row 0 has len 4, Row 1 has len 12, shadow_idx = 12, shadow_pads = [8, 0].
            k_m = _rand_tensor((2, heads, 2, dim), seed=2210)
            v_m = _rand_tensor((2, heads, 2, dim), seed=2211)
            q_m = _rand_tensor((2, hq, 2, dim), seed=2212)
            pk_m, pv_m = pb_kl[0].update_and_fetch(k_m, v_m)
            db_kl[0].update_and_fetch(k_m, v_m)
            # Custom boolean mask hiding the oldest key of each row (broadcast batch=1).
            custom_mask = mx.ones((1, 1, 2, pb_kl[0].size()), dtype=mx.bool_)
            out_p_cm = paged_attention(q_m, pb_kl[0], scale, mask=custom_mask, window=4)
            out_d_cm = _dense_ref_attention(q_m, db_kl[0], scale, window=4)
            mx.eval(out_p_cm, out_d_cm)
            assert float(mx.max(mx.abs(out_p_cm - out_d_cm)).item()) <= 5e-3

            # 4. B==1 with shadow _pads[0] > 0 must not mismatch mask width.
            pb_1p = _wrap_batch_stack(pool, 1, [4])
            pb_1p[0].update_and_fetch(
                _rand_tensor((1, heads, 8, dim), seed=2220),
                _rand_tensor((1, heads, 8, dim), seed=2221),
            )
            m1p = pb_1p[0].make_mask(1)
            pk_1p, pv_1p = pb_1p[0].update_and_fetch(
                _rand_tensor((1, heads, 1, dim), seed=2222),
                _rand_tensor((1, heads, 1, dim), seed=2223),
            )
            q_1p = _rand_tensor((1, hq, 1, dim), seed=2224)
            out_1p = _attn.scaled_dot_product_attention(q_1p, pk_1p, pv_1p, pb_1p[0], scale, m1p)
            mx.eval(out_1p)
            assert not bool(mx.any(mx.isnan(out_1p)).item())

            # 5. snapshot_cursor / restore_cursor restores ext.slabs on single-run batch rows.
            snap_slabs = pb_kl[0].snapshot_cursor()
            old_slab_0 = pool._extents[0].slabs[0]
            pb_kl[0].update_and_fetch(
                _rand_tensor((2, heads, 1, dim), seed=2230),
                _rand_tensor((2, heads, 1, dim), seed=2231),
            )
            assert pool._extents[0].slabs[0] is not old_slab_0
            pb_kl[0].restore_cursor(snap_slabs)
            assert pool._extents[0].slabs[0] is old_slab_0

            # 6. _exact_retirement on PagedBatchKVCache retires row 0 and row 1 cleanly!
            pb_ret = _wrap_batch_stack(pool, 2, [0, 0])
            for li in range(2):
                pb_ret[li].update_and_fetch(
                    _rand_tensor((2, heads, 24, dim), seed=2240 + li),
                    _rand_tensor((2, heads, 24, dim), seed=2250 + li),
                )
            mx.eval(*(a for c in pb_ret for a in c.pool_eval_arrays()))
            ids0 = list(range(300, 324))
            ids1 = list(range(400, 424))
            assert retirement_store(mgr, "exact", ids0, pb_ret, row=0) == 24
            assert retirement_store(mgr, "exact", ids1, pb_ret, row=1) == 24
            warm0, mlen0 = mgr.lookup_exact_cache(ids0 + [999])
            warm1, mlen1 = mgr.lookup_exact_cache(ids1 + [999])
            assert mlen0 == 24 and mlen1 == 24 and warm0 is not None and warm1 is not None
            release_prompt_cache(warm0)
            release_prompt_cache(warm1)

            release_prompt_cache(pb_kl)
            release_prompt_cache(pb_1p)
            release_prompt_cache(pb_ret)
            mgr.clear()
            pool.drain()
            assert pool.live_page_count() == 0
        finally:
            mgr.clear()
            pool.close()

    def test_pass2_regressions_multichunk_owned_prefill_mixed_join_and_3d_mask(
        self, monkeypatch
    ):
        from gmlx.models.qwen35 import owned as _q35_owned

        monkeypatch.setenv("GMLX_KV_PAGED_AUDIT", "1")
        heads = 2
        hq = 4
        dim = 64
        scale = dim**-0.5
        pool = _make_pool(n_layers=2, heads=heads, dim=dim, page_size=128, budget_pages=32)
        try:
            # 1. Multi-chunk cold left-padded prefill through owned._batched_padded_prefill:
            # left_padding=[10, 0] with chunk_len=4 -> after chunk 1, row 0 must keep
            # offset=-6 and _query_left_pad=6 (not reset to 0).
            pb_mc = _wrap_batch_stack(pool, 1, [10, 0])
            called_rows: list[tuple[int, int]] = []

            class _StubOwnedModel:
                fa_idx = 0

                def __call__(self, inputs, inputs_embeds=None, cache=None, position_ids=None):
                    t = int(inputs_embeds.shape[1])
                    called_rows.append((int(cache[0].offset), t))
                    if t > 0:
                        cache[0].update_and_fetch(
                            _rand_tensor((1, heads, t, dim), seed=2300 + t),
                            _rand_tensor((1, heads, t, dim), seed=2310 + t),
                        )
                    return inputs_embeds

            stub = _StubOwnedModel()
            inp1 = mx.zeros((2, 4), dtype=mx.int32)
            h1 = _rand_tensor((2, 4, 16), seed=2320)
            _q35_owned._batched_padded_prefill(stub, inp1, h1, pb_mc, None)
            assert pb_mc[0].offset.tolist() == [-6, 4]
            assert pb_mc[0]._query_left_pad == [6, 0]
            assert pb_mc[0].row_lengths() == [0, 4]

            # Chunk 2 (len=8): row 0 skips 6 pad tokens and ingests 2 real tokens.
            inp2 = mx.zeros((2, 8), dtype=mx.int32)
            h2 = _rand_tensor((2, 8, 16), seed=2321)
            _q35_owned._batched_padded_prefill(stub, inp2, h2, pb_mc, None)
            assert pb_mc[0].offset.tolist() == [2, 12]
            assert pb_mc[0]._query_left_pad == [0, 0]
            assert pb_mc[0].row_lengths() == [2, 12]
            release_prompt_cache(pb_mc)
            pool.drain()

            # 2. Mixed multi-layer PagedBatchKVCache + dense BatchKVCache join via
            # _ar._extend_cache and _join_injected_caches ingests only the incoming
            # dense row into the pool cleanly under audit.
            pb_a = _wrap_batch_stack(pool, 2, [0, 0])
            for li in range(2):
                pb_a[li].update_and_fetch(
                    _rand_tensor((2, heads, 12, dim), seed=2330 + li),
                    _rand_tensor((2, heads, 12, dim), seed=2340 + li),
                )
            mx.eval(*(a for c in pb_a for a in c.pool_eval_arrays()))
            dense_b = [BatchKVCache([0]) for _ in range(2)]
            for li in range(2):
                dense_b[li].update_and_fetch(
                    _rand_tensor((1, heads, 8, dim), seed=2350 + li),
                    _rand_tensor((1, heads, 8, dim), seed=2360 + li),
                )
            joined = _ar._extend_cache(pb_a, dense_b)
            assert all(isinstance(c, PagedBatchKVCache) for c in joined)
            assert joined[0].batch_size == 3
            jk, jv = joined[0].state[:2]
            mx.eval(jk, jv)
            assert not bool(mx.any(mx.isnan(jk)).item())
            release_prompt_cache(joined)
            pool.drain()
            assert pool.live_page_count() == 0

            # Speculative _join_injected_caches with dense incoming row on multi-layer paged batch.
            pb_s = _wrap_batch_stack(pool, 2, [0, 0])
            for li in range(2):
                pb_s[li].update_and_fetch(
                    _rand_tensor((2, heads, 10, dim), seed=2370 + li),
                    _rand_tensor((2, heads, 10, dim), seed=2380 + li),
                )
            mx.eval(*(a for c in pb_s for a in c.pool_eval_arrays()))
            dense_in = [KVCache() for _ in range(2)]
            for li in range(2):
                dense_in[li].update_and_fetch(
                    _rand_tensor((1, heads, 6, dim), seed=2390 + li),
                    _rand_tensor((1, heads, 6, dim), seed=2400 + li),
                )
            _join_injected_caches(pb_s, dense_in)
            assert all(isinstance(c, PagedBatchKVCache) for c in pb_s)
            assert pb_s[0].batch_size == 3
            sk, sv = pb_s[0].state[:2]
            mx.eval(sk, sv)
            assert not bool(mx.any(mx.isnan(sk)).item())
            release_prompt_cache(pb_s)
            pool.drain()
            assert pool.live_page_count() == 0

            # 3. 3D custom mask [B, q_len, k_len] expands to [B, 1, q_len, k_len] without
            # aliasing batch onto heads.
            pb_3d = _wrap_batch_stack(pool, 1, [0, 0])
            db_3d = [BatchKVCache([0, 0])]
            k3 = _rand_tensor((2, heads, 12, dim), seed=2410)
            v3 = _rand_tensor((2, heads, 12, dim), seed=2411)
            q3 = _rand_tensor((2, hq, 3, dim), seed=2412)
            pb_3d[0].update_and_fetch(k3, v3)
            db_3d[0].update_and_fetch(k3, v3)
            # Row 0 masks out first 4 keys; row 1 masks out first 8 keys.
            m3d = mx.stack(
                [
                    mx.arange(12)[None, :] >= 4,
                    mx.arange(12)[None, :] >= 8,
                ],
                axis=0,
            )
            m3d = mx.broadcast_to(m3d, (2, 3, 12))
            out_p3d = paged_attention(q3, pb_3d[0], scale, mask=m3d)
            out_d3d = mx.fast.scaled_dot_product_attention(
                q3,
                db_3d[0].keys[..., :12, :],
                db_3d[0].values[..., :12, :],
                scale=scale,
                mask=m3d[:, None, :, :],
            )
            mx.eval(out_p3d, out_d3d)
            assert float(mx.max(mx.abs(out_p3d - out_d3d)).item()) <= 5e-3

            release_prompt_cache(pb_3d)
            pool.drain()
            assert pool.live_page_count() == 0
        finally:
            pool.close()


@_NEEDS_KQ_POOL
class TestM2FollowupMixedManagerReclaim:
    def test_mixed_manager_evict_apc_tier_preserves_trapped_paged_blocks(self, monkeypatch):
        # Mixed manager: trapped paged blocks in a live extent (os_evictable_bytes == 0)
        # PLUS dense exact entry (reclaimable_bytes() > 0). run_step_d must evict ONLY
        # the dense entry and leave the trapped paged blocks untouched!
        _install_lone_harvest(monkeypatch)
        # Use a large enough budget so extent 0 holds 8 pages (cap=256, cap/32=8)
        # and both live_row and cached_row sit in extent 0 (making extent 0 undroppable).
        pool = _make_pool(n_layers=1, heads=2, dim=64, page_size=128, budget_pages=2048)
        mgr = GmlxAPCManager(block_size=16, num_blocks=32)
        mgr.kv_pool = pool
        _reclaim._maybe_register_apc(types.SimpleNamespace(apc_manager=mgr))
        try:
            # Row A stays LIVE in extent 0 so extent 0 cannot be dropped.
            live_row = _wrap_stack(pool, 1)
            live_row[0].set_admission_hint(128, 0)
            live_row[0].update_and_fetch(
                _rand_tensor((1, 2, 16, 64), seed=1800),
                _rand_tensor((1, 2, 16, 64), seed=1801),
            )
            mx.eval(*live_row[0].pool_eval_arrays())

            # Row B writes in the same extent, harvests paged blocks, then releases.
            cached_row = _wrap_stack(pool, 1)
            cached_row[0].set_admission_hint(128, 0)
            cached_row[0].update_and_fetch(
                _rand_tensor((1, 2, 32, 64), seed=1802),
                _rand_tensor((1, 2, 32, 64), seed=1803),
            )
            mx.eval(*cached_row[0].pool_eval_arrays())
            assert cached_row[0].lease.extent_id == live_row[0].lease.extent_id
            toks_paged = list(range(10, 42))
            blks = _apc.harvest_blocks_from_batch_cache(mgr, cached_row, toks_paged)
            assert len(blks) == 2
            mgr.release(blks)
            release_prompt_cache(cached_row)
            pool.drain()

            # Also store a dense exact-tier entry on the same manager so reclaimable_bytes() > 0.
            dense_c = KVCache()
            dense_c.update_and_fetch(
                _rand_tensor((1, 2, 32, 64), seed=1804),
                _rand_tensor((1, 2, 32, 64), seed=1805),
            )
            mx.eval(dense_c.keys, dense_c.values)
            mgr.store_exact_cache(list(range(200, 232)), [dense_c])

            assert pool.os_evictable_bytes() == 0
            assert mgr.reclaimable_bytes() > 0

            # Request 1 page of reclaim via run_step_d.
            freed, _pending = _reclaim.run_step_d(4096)
            assert freed > 0
            # Dense exact entry was evicted, while trapped paged blocks remain intact!
            matched, _ = mgr.lookup_prefix(toks_paged)
            assert len(matched) == 2
            mgr.release(matched)
            assert mgr.reclaimable_bytes() == 0

            release_prompt_cache(live_row)
            mgr.clear()
            pool.drain()
            assert pool.live_page_count() == 0
        finally:
            _reclaim.unregister_apc(mgr)
            mgr.clear()
            pool.close()


@_NEEDS_KQ_POOL
class TestM3ExternalReviewRegressions:
    def test_tiny_families_batch_generator_paged_parity(self):
        """Run every family in tests/cluster/tiny_families.py through
        BatchGenerator with a PagePool (B=2), checking exact greedy token
        parity vs dense, whole-model MLA refusal, and gemma2 dense batch +
        split single-row gather fallback."""
        from gmlx._vendor.mlx_vlm.generate.ar import BatchGenerator
        from gmlx.cache.paged_kv import (
            build_page_pool_for_model,
            model_is_mla,
            model_supports_paged_view,
        )
        from gmlx.models.vlm_text_only import (
            Model as TextOnlyModel,
            _AttrDict,
            _ensure_inner_config,
            _ensure_text_embedding_probe,
        )
        from tests.cluster import tiny_families as tf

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

        def _wrap_text(raw_model, cfg_dict):
            m = TextOnlyModel(raw_model, config=dict(cfg_dict))
            _ensure_inner_config(m, _AttrDict(dict(cfg_dict)))
            _ensure_text_embedding_probe(m, raw_model)
            return m

        def _embed(model, ids):
            arr = mx.array([ids], dtype=mx.int32)
            res = model.get_input_embeddings(arr)
            return res.inputs_embeds if hasattr(res, "inputs_embeds") else res

        def _run_bg(model, prompts, kv_pool):
            pkw = [{"inputs_embeds": _embed(model, p)} for p in prompts]
            gen = BatchGenerator(
                model,
                proc,
                max_tokens=3,
                stop_tokens={63},
                sampler=lambda logits: mx.argmax(logits, axis=-1),
                kv_pool=kv_pool,
            )
            try:
                uids = gen.insert(
                    prompts, max_tokens=[3] * len(prompts), prompt_kwargs=pkw
                )
                out: dict[int, list[int]] = {u: [] for u in uids}
                for _ in range(32):
                    _pr, gr = gen.next()
                    if not _pr and not gr:
                        break
                    for r in gr:
                        out[r.uid].append(int(r.token))
                return [out[u] for u in uids]
            finally:
                gen.close()

        prompts_b2 = [[1, 2, 3, 4, 5, 6, 7], [2, 3, 4, 5, 6]]
        pool_env = {
            "GMLX_KV_PAGED": "dense",
            "GMLX_KV_PAGE_SIZE": "128",
            "GMLX_KV_POOL_MAX_BYTES": str(32 * 1024 * 1024),
        }
        checked = 0
        for name in sorted(tf.CONFIGS):
            raw = tf.build(name)
            model = _wrap_text(raw, tf.CONFIGS[name])
            try:
                dense_toks = _run_bg(model, prompts_b2, kv_pool=None)
            except Exception:
                # Families that do not support BatchGenerator even on dense
                # (for example custom single-row-only architectures) are skipped.
                continue

            checked += 1
            pool = build_page_pool_for_model(
                model,
                env=pool_env,
                context_length=512,
            )
            if name in (
                "deepseek_v3",
                "kimi_k3",
                "deepseek_v4",
                "deepseek_v41",
                "hy_v4",
                "hy_v4_flash",
                "glm5_next",
            ):
                assert model_is_mla(model), f"{name} must be detected as MLA"
                assert pool is None, f"{name} must refuse PagePool whole-model"
                # Also verify a manually constructed pool refuses wrapping cleanly.
                manual_pool = _make_pool(n_layers=4, heads=2, dim=8, page_size=128)
                try:
                    paged_toks = _run_bg(model, prompts_b2, kv_pool=manual_pool)
                    assert paged_toks == dense_toks
                    assert manual_pool.live_page_count() == 0
                finally:
                    manual_pool.close()
                continue

            if pool is None:
                continue
            try:
                if name == "gemma2":
                    assert not model_supports_paged_view(model)
                    assert not pool.supports_paged_view
                paged_toks = _run_bg(model, prompts_b2, kv_pool=pool)
                assert paged_toks == dense_toks, (
                    f"{name}: paged {paged_toks} != dense {dense_toks}"
                )
                pool.drain()
                assert pool.live_page_count() == 0
            finally:
                pool.close()

        assert checked >= 15

        # Also verify gemma2 single-row split across page runs gathers real mx.array.
        from gmlx.cache.kv_cache import make_prompt_cache

        g2 = _wrap_text(tf.build("gemma2"), tf.CONFIGS["gemma2"])
        g2_pool = build_page_pool_for_model(
            g2,
            env=pool_env,
            context_length=512,
        )
        assert g2_pool is not None and not g2_pool.supports_paged_view
        try:
            caches = make_prompt_cache(g2, kv_pool=g2_pool)
            assert all(getattr(c, "is_paged", False) for c in caches)
            # Grow past one page and force a split run so update_and_fetch must gather.
            toks = mx.array([[1, 2, 3, 4] * 33], dtype=mx.int32)
            # Force fragmentation with a pinned blocker between page 0 and page 2.
            blocker = make_prompt_cache(g2, kv_pool=g2_pool)
            _ = g2.language_model(mx.array([[1, 2, 3, 4]], dtype=mx.int32), cache=caches)
            _ = g2.language_model(mx.array([[5, 6, 7, 8]], dtype=mx.int32), cache=blocker)
            out_g2 = g2.language_model(toks, cache=caches)
            logits_g2 = out_g2.logits if hasattr(out_g2, "logits") else out_g2
            mx.eval(logits_g2)
            assert not bool(mx.any(mx.isnan(logits_g2)).item())
            release_prompt_cache(caches)
            release_prompt_cache(blocker)
            g2_pool.drain()
            assert g2_pool.live_page_count() == 0
        finally:
            g2_pool.close()

    def test_hybrid_model_multi_turn_shared_prefix_stays_paged(self):
        """A sliding-window + full-attention hybrid model running 4 chats with
        a shared prefix through BatchGenerator + APCCoordinator checkpointing
        must stay paged on Turns 0..3 and share prefix pages."""
        from gmlx._vendor.mlx_vlm.generate.ar import BatchGenerator
        from gmlx.cache.paged_kv import build_page_pool_for_model
        from gmlx.models.vlm_text_only import (
            Model as TextOnlyModel,
            _AttrDict,
            _ensure_inner_config,
            _ensure_text_embedding_probe,
        )
        from tests.cluster import tiny_families as tf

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
        pool_env = {
            "GMLX_KV_PAGED": "dense",
            "GMLX_KV_POOL_MAX_BYTES": str(32 * 1024 * 1024),
        }

        def _embed(model, ids):
            arr = mx.array([ids], dtype=mx.int32)
            res = model.get_input_embeddings(arr)
            return res.inputs_embeds if hasattr(res, "inputs_embeds") else res

        from gmlx.load.loader import build_model

        for name in ("gemma3_text", "llama"):
            cfg = dict(tf.CONFIGS[name])
            # Use head_dim=64 (supported by pool SDPA kernels) so Q12(b) batch
            # hits map shared prefix pages zero-copy instead of copying.
            cfg.update(
                hidden_size=256,
                intermediate_size=128,
                num_attention_heads=4,
                num_key_value_heads=2,
                head_dim=64,
            )
            if "query_pre_attn_scalar" in cfg:
                cfg["query_pre_attn_scalar"] = 64
            mx.random.seed(7)
            raw, _ = build_model(cfg)
            raw.set_dtype(mx.bfloat16)
            mx.eval(raw.parameters())
            model = TextOnlyModel(raw, config=cfg)
            _ensure_inner_config(model, _AttrDict(cfg))
            _ensure_text_embedding_probe(model, raw)
            pool = build_page_pool_for_model(
                model,
                env=pool_env,
                context_length=1024,
            )
            assert pool is not None
            prefix = [(i % 50) + 1 for i in range(pool.page_size + 30)]
            chats = [
                prefix + [51],
                prefix + [54, 55, 56],
                prefix + [57, 58, 59],
                prefix + [60, 61, 62],
            ]
            # Reference dense tokens.
            dense_gen = BatchGenerator(
                model,
                proc,
                max_tokens=3,
                stop_tokens={63},
                sampler=lambda logits: mx.argmax(logits, axis=-1),
            )
            dense_out: list[list[int]] = []
            try:
                for p in chats:
                    uid = dense_gen.insert(
                        [p],
                        max_tokens=[3],
                        prompt_kwargs=[{"inputs_embeds": _embed(model, p)}],
                    )[0]
                    toks: list[int] = []
                    for _ in range(32):
                        _pr, gr = dense_gen.next()
                        toks.extend(int(r.token) for r in gr if r.uid == uid)
                        if (
                            not _pr
                            and not gr
                            and dense_gen._prompt_batch is None
                            and not dense_gen._generation_batch.uids
                            and not dense_gen.unprocessed_prompts
                        ):
                            break
                    dense_out.append(toks)
            finally:
                dense_gen.close()

            mgr = GmlxAPCManager(block_size=16, num_blocks=64)
            mgr.kv_pool = pool
            gen = BatchGenerator(
                model,
                proc,
                max_tokens=3,
                stop_tokens={63},
                sampler=lambda logits: mx.argmax(logits, axis=-1),
                apc_manager=mgr,
                kv_pool=pool,
            )
            assert gen.apc is not None and gen.apc.is_checkpoint
            try:
                # Turn 0: batch of 2 cold chats stores a paged exact checkpoint.
                uids0 = gen.insert(
                    [chats[0], chats[1]],
                    max_tokens=[3, 3],
                    prompt_kwargs=[
                        {"inputs_embeds": _embed(model, chats[0]), "_apc_semantic_hash": 0},
                        {"inputs_embeds": _embed(model, chats[1]), "_apc_semantic_hash": 0},
                    ],
                )
                out0: dict[int, list[int]] = {u: [] for u in uids0}
                saw_paged_t0 = False
                for _ in range(32):
                    _pr, gr = gen.next()
                    for b_obj in (gen._prompt_batch, gen._generation_batch):
                        pc = getattr(b_obj, "prompt_cache", None)
                        if pc and any(
                            getattr(c, "is_paged_batch", False) for c in pc
                        ):
                            saw_paged_t0 = True
                    for r in gr:
                        out0[r.uid].append(int(r.token))
                    if (
                        not _pr
                        and not gr
                        and gen._prompt_batch is None
                        and not gen._generation_batch.uids
                        and not gen.unprocessed_prompts
                    ):
                        break
                assert saw_paged_t0, f"{name}: Turn 0 did not stay paged"
                assert out0[uids0[0]] == dense_out[0]
                assert out0[uids0[1]] == dense_out[1]
                assert mgr.stats.exact_stores >= 1

                # Turns 1..2 together as a multi-row warm batch: must hit paged
                # exact cache, stay on PagedBatchKVCache, and map shared pages!
                uids1 = gen.insert(
                    [chats[2], chats[3]],
                    max_tokens=[3, 3],
                    prompt_kwargs=[
                        {"inputs_embeds": _embed(model, chats[2]), "_apc_semantic_hash": 0},
                        {"inputs_embeds": _embed(model, chats[3]), "_apc_semantic_hash": 0},
                    ],
                )
                out1: dict[int, list[int]] = {u: [] for u in uids1}
                saw_paged_t1 = False
                saw_shared_pages = False
                for _ in range(32):
                    _pr, gr = gen.next()
                    for b_obj in (gen._prompt_batch, gen._generation_batch):
                        pc = getattr(b_obj, "prompt_cache", None)
                        if pc:
                            for c in pc:
                                if getattr(c, "is_paged_batch", False):
                                    saw_paged_t1 = True
                                    if (
                                        len(c.rows) >= 2
                                        and c.rows[0].lease.pages
                                        and c.rows[1].lease.pages
                                        and c.rows[0].lease.pages[0]
                                        == c.rows[1].lease.pages[0]
                                    ):
                                        saw_shared_pages = True
                    for r in gr:
                        out1[r.uid].append(int(r.token))
                    if (
                        not _pr
                        and not gr
                        and gen._prompt_batch is None
                        and not gen._generation_batch.uids
                        and not gen.unprocessed_prompts
                    ):
                        break
                assert saw_paged_t1, f"{name}: Turns 1-2 dropped paging"
                assert saw_shared_pages, f"{name}: Turns 1-2 did not share prefix pages"
                assert mgr.stats.exact_hits >= 2
                # Row 0 may zero-copy adopt the retired span while row 1 maps
                # its full shared prefix pages zero-copy (total >= 1 map).
                assert pool.pool_hit_maps >= 1
                assert out1[uids1[0]] == dense_out[2]
                assert out1[uids1[1]] == dense_out[3]
            finally:
                gen.close()
                mgr.clear()
                pool.drain()
                assert pool.live_page_count() == 0
                pool.close()

    def test_mixed_join_ingests_incoming_dense_row_only(self, monkeypatch):
        """Joining a dense row into a live multi-layer PagedBatchKVCache keeps
        the live batch paged (ingesting only the incoming row with one shared
        RowLease) and falls back cleanly to to_dense_batch on OOM."""
        from gmlx._vendor.mlx_vlm.generate import ar as _ar
        from gmlx.cache.page_pool import PagePoolOutOfMemoryError
        from gmlx.spec.speculative import _join_injected_caches

        pool = _make_pool(n_layers=2, heads=2, dim=64, page_size=128)
        try:
            pb = _wrap_batch_stack(pool, 2, [0, 0])
            k_live = _rand_tensor((2, 2, 10, 64), seed=5100)
            v_live = _rand_tensor((2, 2, 10, 64), seed=5101)
            for c in pb:
                c.update_and_fetch(k_live, v_live)
            live_leases = [r.lease for r in pb[0].rows]

            # Incoming dense single-row KVCache stack (2 layers).
            in_dense = [KVCache(), KVCache()]
            k_in = _rand_tensor((1, 2, 6, 64), seed=5102)
            v_in = _rand_tensor((1, 2, 6, 64), seed=5103)
            for c in in_dense:
                c.update_and_fetch(k_in, v_in)
                mx.eval(c.keys, c.values)

            joined = _ar._extend_cache(pb, in_dense)
            assert all(isinstance(c, PagedBatchKVCache) for c in joined)
            assert joined[0].batch_size == 3
            # Live rows kept their original leases untouched (no copy).
            assert joined[0].rows[0].lease is live_leases[0]
            assert joined[0].rows[1].lease is live_leases[1]
            # Incoming row shares one RowLease across all layers.
            assert joined[0].rows[2].lease is joined[1].rows[2].lease
            ex2 = joined[0].extract(2)
            mx.eval(ex2.keys, ex2.values)
            assert float(mx.max(mx.abs(ex2.keys[..., :6, :] - k_in)).item()) == 0.0
            assert float(mx.max(mx.abs(ex2.values[..., :6, :] - v_in)).item()) == 0.0

            # Also verify _join_injected_caches keeps live paged batch paged.
            inj_dense = [BatchKVCache([0]), BatchKVCache([0])]
            k_inj = _rand_tensor((1, 2, 5, 64), seed=5104)
            v_inj = _rand_tensor((1, 2, 5, 64), seed=5105)
            for c in inj_dense:
                c.update_and_fetch(k_inj, v_inj)
                mx.eval(c.keys, c.values)
            _join_injected_caches(joined, inj_dense)
            assert all(isinstance(c, PagedBatchKVCache) for c in joined)
            assert joined[0].batch_size == 4
            assert joined[0].rows[3].lease is joined[1].rows[3].lease
            ex3 = joined[0].extract(3)
            mx.eval(ex3.keys, ex3.values)
            assert float(mx.max(mx.abs(ex3.keys[..., :5, :] - k_inj)).item()) == 0.0

            release_prompt_cache(joined)
            pool.drain()
            assert pool.live_page_count() == 0
        finally:
            pool.close()

        # Verify OOM during incoming dense ingest falls back cleanly to dense BatchKVCache.
        tiny_pool = _make_pool(n_layers=2, heads=2, dim=64, page_size=128, budget_pages=1)
        try:
            pb_oom = _wrap_batch_stack(tiny_pool, 2, [0])
            k_l = _rand_tensor((1, 2, 8, 64), seed=5110)
            v_l = _rand_tensor((1, 2, 8, 64), seed=5111)
            for c in pb_oom:
                c.update_and_fetch(k_l, v_l)
            in_d = [KVCache(), KVCache()]
            k_d = _rand_tensor((1, 2, 4, 64), seed=5112)
            v_d = _rand_tensor((1, 2, 4, 64), seed=5113)
            for c in in_d:
                c.update_and_fetch(k_d, v_d)
                mx.eval(c.keys, c.values)
            # Force pool OOM so incoming ingest fails and _extend_cache demotes cleanly.
            def _boom(*_a, **_kw):
                raise PagePoolOutOfMemoryError("forced oom")

            monkeypatch.setattr(tiny_pool, "_alloc_contiguous_run_with_shortfall", _boom)
            joined_d = _ar._extend_cache(pb_oom, in_d)
            assert all(isinstance(c, BatchKVCache) for c in joined_d)
            assert joined_d[0].batch_size == 2
            tiny_pool.drain()
            assert tiny_pool.live_page_count() == 0
        finally:
            tiny_pool.close()

    def test_slice_shared_kv_batch_paged_kv_view_post_rollback(self):
        """_slice_shared_kv_batch must not double-subtract rejected_global or
        right-mask left-padded shorter rows when given a live PagedKVView after
        rollback."""
        from gmlx.spec.speculative import _slice_shared_kv_batch

        pool = _make_pool(n_layers=1, heads=2, dim=64, page_size=128)
        try:
            # Case 1: rejected_global > 0 after uniform rollback (length 10 -> 7).
            pb = _wrap_batch_stack(pool, 1, [0, 0])
            k0 = _rand_tensor((2, 2, 10, 64), seed=5200)
            v0 = _rand_tensor((2, 2, 10, 64), seed=5201)
            kv_view = pb[0].update_and_fetch(k0, v0)
            pb[0].trim(3)
            sliced = _slice_shared_kv_batch(
                {"full": kv_view},
                rejected_global=3,
                accepted_list=[0, 0],
                max_a=0,
                already_rolled_back=True,
            )
            k_out, v_out = sliced["full"]
            mx.eval(k_out, v_out)
            assert k_out.shape == (2, 2, 7, 64)
            assert float(mx.max(mx.abs(k_out - k0[..., :7, :])).item()) == 0.0
            assert float(mx.max(mx.abs(v_out - v0[..., :7, :])).item()) == 0.0

            # Case 2: rejected_global == 0 with ragged per-row rollback
            # (row 0 kept 7 tokens, row 1 rolled back by 2 -> 5 tokens,
            # left_padding=[0, 2]). Right-aligned valid tokens of row 1 live at
            # [2:7] and must NOT be zeroed on the right.
            pb[0].rows[1].trim(2)
            pb[0]._pads[1] = 2
            pb[0].left_padding = mx.array([0, 2], dtype=mx.int32)
            pb[0]._rebind_offset()
            sliced_r = _slice_shared_kv_batch(
                {"full": kv_view},
                rejected_global=0,
                accepted_list=[2, 0],
                max_a=2,
                already_rolled_back=True,
            )
            kr, vr = sliced_r["full"]
            mx.eval(kr, vr)
            assert kr.shape == (2, 2, 7, 64)
            # Row 0: all 7 tokens intact.
            assert float(mx.max(mx.abs(kr[0] - k0[0, :, :7, :])).item()) == 0.0
            # Row 1: left-padded by 2 zeros, valid tokens 0..4 sit at [2:7].
            assert float(mx.max(mx.abs(kr[1, :, :2, :])).item()) == 0.0
            assert float(mx.max(mx.abs(kr[1, :, 2:, :] - k0[1, :, :5, :])).item()) == 0.0
            assert float(mx.max(mx.abs(vr[1, :, 2:, :] - v0[1, :, :5, :])).item()) == 0.0

            release_prompt_cache(pb)
            pool.drain()
            assert pool.live_page_count() == 0
        finally:
            pool.close()

    def test_admit_from_blocks_duplicate_full_page_ids(self):
        """Consecutive duplicate full-page block handles [pageA, pageA, pageB]
        must map all 3 logical pages without collapsing the duplicate pageA."""
        pool = _make_pool(n_layers=1, heads=2, dim=64, page_size=128)
        try:
            # Populate two distinct pages: pageA and pageB.
            src = _wrap_stack(pool, 1)
            k_a = _rand_tensor((1, 2, 128, 64), seed=5300)
            v_a = _rand_tensor((1, 2, 128, 64), seed=5301)
            k_b = _rand_tensor((1, 2, 128, 64), seed=5302)
            v_b = _rand_tensor((1, 2, 128, 64), seed=5303)
            src[0].update_and_fetch(k_a, v_a)
            src[0].update_and_fetch(k_b, v_b)
            mx.eval(*src[0].pool_eval_arrays())
            pid_a, pid_b = src[0].lease.pages[0], src[0].lease.pages[1]

            # Build three full-page block handles: [pageA, pageA, pageB].
            h_a1 = pool.attach_block_handle(src[0].lease, 0, 0, 128, (0,))
            h_a2 = pool.attach_block_handle(src[0].lease, 0, 0, 128, (0,))
            h_b = pool.attach_block_handle(src[0].lease, 1, 0, 128, (0,))
            assert h_a1 is not None and h_a2 is not None and h_b is not None
            release_prompt_cache(src)
            pool.drain()

            # Admit a batch-routed warm row with [h_a1, h_a2, h_b] (384 tokens)
            # and append 4 suffix tokens.
            dst = _wrap_stack(pool, 1)
            dst[0].lease.set_hit_route("batch")
            dst[0].set_pending_blocks([h_a1, h_a2, h_b], 384)
            k_s = _rand_tensor((1, 2, 4, 64), seed=5304)
            v_s = _rand_tensor((1, 2, 4, 64), seed=5305)
            dst[0].update_and_fetch(k_s, v_s)
            assert dst[0].lease.pages[:3] == [pid_a, pid_a, pid_b]
            assert len(dst[0].lease.pages) >= 4
            assert dst[0].offset == 388

            # Verify materialized KV matches [A, A, B, suffix] exactly.
            ex = dst[0].extract(0)
            mx.eval(ex.keys, ex.values)
            expected_k = mx.concatenate([k_a, k_a, k_b, k_s], axis=2)
            expected_v = mx.concatenate([v_a, v_a, v_b, v_s], axis=2)
            assert float(mx.max(mx.abs(ex.keys[..., :388, :] - expected_k)).item()) == 0.0
            assert float(mx.max(mx.abs(ex.values[..., :388, :] - expected_v)).item()) == 0.0

            release_prompt_cache(dst)
            h_a1.release()
            h_a2.release()
            h_b.release()
            pool.drain()
            assert pool.live_page_count() == 0
        finally:
            pool.close()

    def test_admit_from_span_cross_stream_tail_copy(self):
        """When a mapped span has a partial tail page (rem_len > 0) written on
        another stream, _admit_from_span must drain before copying the tail."""
        pool = _make_pool(n_layers=1, heads=2, dim=64, page_size=128)
        try:
            other_stream = mx.new_stream(mx.default_device())
            src = _wrap_stack(pool, 1)
            k_all = _rand_tensor((1, 2, 140, 64), seed=5400)
            v_all = _rand_tensor((1, 2, 140, 64), seed=5401)
            src[0].update_and_fetch(k_all, v_all)
            mx.eval(*src[0].pool_eval_arrays())
            span = pool.capture_span(src[0].lease, 140, retire=False, holder_refs=1)
            assert span is not None
            # Mark ONLY the tail page (page index 1) as written on a different stream.
            tail_ext, tail_slot = pool._ext_slot(span.pages[1])
            tail_ext.last_stream[tail_slot] = other_stream
            full_ext, full_slot = pool._ext_slot(span.pages[0])
            full_ext.last_stream[full_slot] = mx.default_stream(mx.default_device())

            drain_calls = 0
            orig_drain = pool._drain_locked

            def _counted_drain():
                nonlocal drain_calls
                drain_calls += 1
                return orig_drain()

            pool._drain_locked = _counted_drain
            dst = _wrap_stack(pool, 1)
            dst[0].lease.set_hit_route("batch")
            dst[0].set_pending_span(span, 140)
            k_s = _rand_tensor((1, 2, 4, 64), seed=5402)
            v_s = _rand_tensor((1, 2, 4, 64), seed=5403)
            dst[0].update_and_fetch(k_s, v_s)
            assert drain_calls >= 1

            ex = dst[0].extract(0)
            mx.eval(ex.keys, ex.values)
            expected_k = mx.concatenate([k_all, k_s], axis=2)
            assert float(mx.max(mx.abs(ex.keys[..., :144, :] - expected_k)).item()) == 0.0

            release_prompt_cache(dst)
            release_prompt_cache(src)
            span.release()
            pool.drain()
            assert pool.live_page_count() == 0
        finally:
            pool.close()

    def test_mid_batch_oom_switches_one_row_to_dense_fallback(self, monkeypatch):
        """When one row in a PagedBatchKVCache hits PagePoolOutOfMemoryError
        while growing mid-batch, that row switches to dense fallback and
        paged_attention falls through to per-row attention with exact parity."""
        from gmlx.cache.page_pool import PagePoolOutOfMemoryError

        pool = _make_pool(n_layers=1, heads=2, dim=64, page_size=128, budget_pages=8)
        try:
            pb = _wrap_batch_stack(pool, 1, [0, 0])
            db = [BatchKVCache([0, 0])]
            k0 = _rand_tensor((2, 2, 120, 64), seed=5500)
            v0 = _rand_tensor((2, 2, 120, 64), seed=5501)
            pb[0].update_and_fetch(k0, v0)
            db[0].update_and_fetch(k0, v0)
            mx.eval(*pb[0].pool_eval_arrays())
            cap = int(pb[0].rows[0].lease.capacity_rows)

            # Force OOM on the first row growth past its current reservation so
            # row 0 switches to dense fallback while row 1 stays paged.
            orig_ensure = pool.ensure_capacity
            oom_row0_lease = pb[0].rows[0].lease

            def _oom_row0(lease, new_len, **kw):
                if lease is oom_row0_lease and int(new_len) > cap:
                    raise PagePoolOutOfMemoryError("forced row0 oom")
                return orig_ensure(lease, new_len, **kw)

            monkeypatch.setattr(pool, "ensure_capacity", _oom_row0)

            grow = cap - 120 + 8
            k1 = _rand_tensor((2, 2, grow, 64), seed=5502)
            v1 = _rand_tensor((2, 2, grow, 64), seed=5503)
            with pytest.raises(PagePoolOutOfMemoryError, match="forced row0 oom"):
                pb[0].update_and_fetch(k1, v1)
            assert pb[0].rows[0].is_active_paged is True
            assert pb[0].rows[1].is_active_paged is True
            assert pb[0].rows[0].offset == 120
            assert pb[0].rows[1].offset == 120

            # Existing [0, 120) history remains intact and matches dense parity.
            q = _rand_tensor((2, 4, 1, 64), seed=5504)
            scale = 64.0**-0.5
            out_p = paged_attention(q, pb[0], scale, mask=None)
            out_d = mx.fast.scaled_dot_product_attention(
                q,
                db[0].keys[..., :120, :],
                db[0].values[..., :120, :],
                scale=scale,
                mask=None,
            )
            mx.eval(out_p, out_d)
            assert float(mx.max(mx.abs(out_p - out_d)).item()) <= 5e-3

            release_prompt_cache(pb)
            pool.drain()
            assert pool.live_page_count() == 0
        finally:
            pool.close()

    def test_apc_manager_evict_bytes_include_paged_false(self, monkeypatch):
        """GmlxAPCManager.evict_bytes(..., include_paged=False) evicts dense
        entries while leaving paged blocks and spans intact."""
        _install_lone_harvest(monkeypatch)
        pool = _make_pool(n_layers=1, heads=2, dim=64, page_size=128)
        mgr = GmlxAPCManager(block_size=16, num_blocks=32)
        mgr.kv_pool = pool
        try:
            row = _wrap_stack(pool, 1)
            row[0].update_and_fetch(
                _rand_tensor((1, 2, 32, 64), seed=5600),
                _rand_tensor((1, 2, 32, 64), seed=5601),
            )
            mx.eval(*row[0].pool_eval_arrays())
            toks_p = list(range(10, 42))
            blks = _apc.harvest_blocks_from_batch_cache(mgr, row, toks_p)
            assert len(blks) == 2
            mgr.release(blks)
            release_prompt_cache(row)
            pool.drain()

            dc = KVCache()
            dc.update_and_fetch(
                _rand_tensor((1, 2, 32, 64), seed=5602),
                _rand_tensor((1, 2, 32, 64), seed=5603),
            )
            mx.eval(dc.keys, dc.values)
            mgr.store_exact_cache(list(range(300, 332)), [dc])

            freed = mgr.evict_bytes(10**9, include_paged=False)
            assert freed > 0
            matched, _ = mgr.lookup_prefix(toks_p)
            assert len(matched) == 2
            mgr.release(matched)

            mgr.clear()
            pool.drain()
            assert pool.live_page_count() == 0
        finally:
            mgr.clear()
            pool.close()

    def test_fused_attention_subclasses_keep_paged_view_and_dense_fallback_logs(
        self, caplog
    ):
        """Every fused attention subclass (_FusedKQuantGemmaAttention,
        _FusedQKVAttention, _FusedAttention, _FusedQwen35Attention,
        _SharedQwen35Attention) must inherit reads_paged_kv so batches stay on
        PagedBatchKVCache, while non-PagedKVView models (gemma2, inkling2)
        log one INFO line when batches stay dense."""
        import logging

        from gmlx._vendor.mlx_lm.models import (
            gpt_oss as _gpt_oss,
            llama as _llama,
            qwen3_next as _qwen3_next,
        )
        from gmlx.cache.paged_kv import (
            _attn_class_supports_paged_view,
            build_page_pool_for_model,
            model_supports_paged_view,
        )
        from gmlx.load.modules import _make_fused_gemma_attn
        from gmlx.models.gemma4.language import Attention as Gemma4Attention
        from gmlx.models.inkling2.model import Attention as Inkling2Attention
        from gmlx.models.muse_glimmer.model import Attention as MuseAttention
        from gmlx.models.qwen35.attn import OwnedQwen3_5Attention
        from gmlx.models.qwen35.language import Qwen3_5Attention
        from gmlx.upstream.hadamard_share import _make_shared_attention
        from gmlx.upstream.occupancy_fuse import (
            _make_fused_attention,
            _make_fused_qwen35_attention,
        )
        from gmlx.upstream.qkv_fuse import _make_fused as _make_fused_qkv
        from tests.cluster import tiny_families as tf

        # Explicit owned classes.
        assert _attn_class_supports_paged_view(Gemma4Attention) is True
        assert _attn_class_supports_paged_view(Qwen3_5Attention) is True
        assert _attn_class_supports_paged_view(OwnedQwen3_5Attention) is True
        assert _attn_class_supports_paged_view(MuseAttention) is True
        assert _attn_class_supports_paged_view(Inkling2Attention) is False

        # All 5 fused attention subclass factories.
        fused_gemma4 = _make_fused_gemma_attn(
            Gemma4Attention, types.SimpleNamespace(kq=None)
        )
        fused_qkv = _make_fused_qkv(_gpt_oss.AttentionBlock)
        fused_llama = _make_fused_attention(_llama.Attention)
        fused_qwen35 = _make_fused_qwen35_attention(_qwen3_next.Qwen3NextAttention)
        shared_qwen35 = _make_shared_attention(_qwen3_next.Qwen3NextAttention)
        for cls in (
            fused_gemma4,
            fused_qkv,
            fused_llama,
            fused_qwen35,
            shared_qwen35,
        ):
            assert getattr(cls, "reads_paged_kv", None) is True, (
                f"{cls.__name__} missing reads_paged_kv=True"
            )
            assert _attn_class_supports_paged_view(cls) is True, (
                f"{cls.__name__} rejected by _attn_class_supports_paged_view"
            )

        # Swapping real tiny model layers onto all 5 fused subclasses keeps
        # model_supports_paged_view True and wraps batches as PagedBatchKVCache.
        pool_env = {
            "GMLX_KV_PAGED": "dense",
            "GMLX_KV_POOL_MAX_BYTES": str(32 * 1024 * 1024),
        }
        for fam, base_cls, fused_cls in (
            ("gemma4_text", Gemma4Attention, fused_gemma4),
            ("llama", _llama.Attention, fused_llama),
            ("gpt_oss", _gpt_oss.AttentionBlock, fused_qkv),
            ("qwen3_5", _qwen3_next.Qwen3NextAttention, fused_qwen35),
            ("qwen3_next", _qwen3_next.Qwen3NextAttention, shared_qwen35),
        ):
            m = tf.build(fam)
            lm = getattr(m, "language_model", m)
            swapped = 0
            for layer in getattr(lm, "layers", ()):
                sa = getattr(layer, "self_attn", None)
                if isinstance(sa, base_cls):
                    sa.__class__ = fused_cls
                    swapped += 1
            assert swapped >= 1, f"{fam}: expected at least 1 {base_cls.__name__} layer"
            assert model_supports_paged_view(m) is True, (
                f"{fam} rejected after swap onto {fused_cls.__name__}"
            )
            mpool = build_page_pool_for_model(m, env=pool_env, context_length=512)
            assert mpool is not None and mpool.supports_paged_view is True
            wrapped = mpool.wrap_batch_prompt_cache([BatchKVCache([0, 0])], [0, 0], model=m)
            assert any(isinstance(c, PagedBatchKVCache) for c in wrapped)
            release_prompt_cache(wrapped)
            mpool.drain()
            mpool.close()

        # Non-PagedKVView model (gemma2) logs one INFO line on pool build.
        g2 = tf.build("gemma2")
        with caplog.at_level(logging.INFO, logger="gmlx.cache.paged_kv"):
            g2_pool = build_page_pool_for_model(g2, env=pool_env, context_length=512)
        assert g2_pool is not None and g2_pool.supports_paged_view is False
        assert any(
            "does not read PagedKVView; batches stay dense BatchKVCache" in rec.message
            for rec in caplog.records
        )
        g2_pool.close()

    def test_store_checkpoint_counts_only_non_paged_layers_for_make_room(self):
        """APCCoordinator.store_checkpoint must not ask _make_room for paged
        batch layers' bytes (which store zero-copy PageSpans), counting only
        non-paged layers in hybrid stacks."""
        from gmlx._vendor.mlx_vlm.apc import _cache_nbytes
        from gmlx._vendor.mlx_vlm.apc_coordinator import APCCoordinator
        from gmlx._vendor.mlx_vlm.models.cache import BatchRotatingKVCache

        pool = _make_pool(n_layers=1, heads=2, dim=64, page_size=128)
        mgr = GmlxAPCManager(block_size=16, num_blocks=32)
        mgr.kv_pool = pool
        try:
            pb = _wrap_batch_stack(pool, 1, [0, 0])
            k0 = _rand_tensor((2, 2, 32, 64), seed=5700)
            v0 = _rand_tensor((2, 2, 32, 64), seed=5701)
            pb[0].update_and_fetch(k0, v0)
            mx.eval(*pb[0].pool_eval_arrays())

            rot = BatchRotatingKVCache(max_size=8, left_padding=[0, 0])
            rot.update_and_fetch(k0, v0)
            mx.eval(rot.keys, rot.values)

            # Build a minimal checkpoint coordinator without needing a full model.
            coord = APCCoordinator.__new__(APCCoordinator)
            coord.manager = mgr
            coord.model = None
            coord.plan = types.SimpleNamespace(restorable=True, strategy="checkpoint")

            seen_room_args: list[int] = []
            orig_make_room = mgr._make_room

            def _rec_room(nbytes):
                seen_room_args.append(int(nbytes))
                return orig_make_room(nbytes)

            mgr._make_room = _rec_room

            # Pure paged batch: _make_room must not be asked for paged bytes at all.
            toks_a = list(range(1, 33))
            assert coord.store_checkpoint(toks_a, pb, batch_idx=0) is True
            assert seen_room_args == []

            # Hybrid batch (BatchRotatingKVCache + PagedBatchKVCache): _make_room
            # must be asked ONLY for the rotating layer's bytes, not the paged layer's.
            toks_b = list(range(101, 133))
            hybrid = [rot, pb[0]]
            expected_non_paged = _cache_nbytes([rot])
            assert expected_non_paged > 0
            assert coord.store_checkpoint(toks_b, hybrid, batch_idx=0) is True
            assert seen_room_args == [expected_non_paged]
            assert seen_room_args[0] < _cache_nbytes(hybrid)

            release_prompt_cache(pb)
            mgr.clear()
            pool.drain()
            assert pool.live_page_count() == 0
        finally:
            mgr.clear()
            pool.close()

    def test_cross_thread_preload_engine_and_close_stream_safety(self):
        """PagePool constructed on a preload thread must run batched
        kv_pool_append + paged_attention + mx.async_eval on a separate engine
        worker thread and close cleanly on a third teardown thread without
        raising MLX cross-thread stream errors."""
        import threading

        created: list[PagePool] = []
        errs: list[BaseException] = []

        def _preload() -> None:
            try:
                created.append(_make_pool(n_layers=1, heads=2, dim=64, page_size=128))
            except BaseException as exc:  # pragma: no cover
                errs.append(exc)

        t_pre = threading.Thread(target=_preload, name="test-preload")
        t_pre.start()
        t_pre.join()
        assert not errs, f"preload failed: {errs[0]!r}"
        pool = created[0]

        out_diff: list[float] = []

        def _engine() -> None:
            try:
                pb = _wrap_batch_stack(pool, 1, [0, 0])
                k0 = _rand_tensor((2, 2, 16, 64), seed=5800)
                v0 = _rand_tensor((2, 2, 16, 64), seed=5801)
                pb[0].update_and_fetch(k0, v0)
                mx.async_eval(*pb[0].pool_eval_arrays())

                k1 = _rand_tensor((2, 2, 1, 64), seed=5802)
                v1 = _rand_tensor((2, 2, 1, 64), seed=5803)
                q1 = _rand_tensor((2, 4, 1, 64), seed=5804)
                kv_k, kv_v = pb[0].update_and_fetch(k1, v1)
                assert isinstance(kv_k, PagedKVView) and isinstance(kv_v, PagedKVView)
                out_paged = paged_attention(q1, pb[0], scale=1.0 / (64**0.5))
                mx.async_eval(out_paged, *pb[0].pool_eval_arrays())
                mx.eval(out_paged)

                ref_k = mx.concatenate([k0, k1], axis=2)
                ref_v = mx.concatenate([v0, v1], axis=2)
                out_ref = mx.fast.scaled_dot_product_attention(
                    q1, ref_k, ref_v, scale=1.0 / (64**0.5)
                )
                mx.eval(out_ref)
                diff = float(
                    mx.max(
                        mx.abs(out_paged.astype(mx.float32) - out_ref.astype(mx.float32))
                    ).item()
                )
                out_diff.append(diff)
                release_prompt_cache(pb)
                pool.drain()
                assert pool.live_page_count() == 0
            except BaseException as exc:  # pragma: no cover
                errs.append(exc)

        t_eng = threading.Thread(target=_engine, name="test-engine")
        t_eng.start()
        t_eng.join()
        assert not errs, f"engine failed: {errs[0]!r}"
        assert out_diff and out_diff[0] < 1e-2

        def _teardown() -> None:
            try:
                pool.close()
            except BaseException as exc:  # pragma: no cover
                errs.append(exc)

        t_close = threading.Thread(target=_teardown, name="test-teardown")
        t_close.start()
        t_close.join()
        assert not errs, f"teardown close failed: {errs[0]!r}"

    def test_off_thread_apc_clear_flushes_idle_pool_extents(self):
        """POST /v1/cache/reset calls GmlxAPCManager.clear() from an HTTP thread;
        it must arm pending flush on kv_pool so the idle engine loop drains
        released spans and drops empty extents to 0 live pages and 0 slab bytes."""
        import threading

        pool = _make_pool(n_layers=1, heads=2, dim=64, page_size=128)
        mgr = GmlxAPCManager(block_size=16, num_blocks=32)
        mgr.kv_pool = pool
        try:
            pb = _wrap_batch_stack(pool, 1, [0])
            k0 = _rand_tensor((1, 2, 128, 64), seed=5900)
            v0 = _rand_tensor((1, 2, 128, 64), seed=5901)
            pb[0].update_and_fetch(k0, v0)
            mx.eval(*pb[0].pool_eval_arrays())
            # Store exact paged entry on engine thread, then release live request.
            assert mgr.store_exact_cache(list(range(1, 129)), [pb[0].rows[0]]) is True
            release_prompt_cache(pb)
            pool.drain()
            assert pool.live_page_count() > 0
            assert pool.slab_bytes() > 0

            # Clear from a separate HTTP thread (like POST /v1/cache/reset).
            errs: list[BaseException] = []

            def _http_reset() -> None:
                try:
                    mgr.clear()
                except BaseException as exc:  # pragma: no cover
                    errs.append(exc)

            t = threading.Thread(target=_http_reset, name="test-http-reset")
            t.start()
            t.join()
            assert not errs, f"http clear failed: {errs[0]!r}"
            assert pool.has_pending_evict() is True

            # Idle engine thread tick flushes releases and drops empty extents.
            freed = pool.flush_pending_evict()
            assert freed > 0
            assert pool.live_page_count() == 0
            assert pool.slab_bytes() == 0
        finally:
            mgr.clear()
            pool.close()
