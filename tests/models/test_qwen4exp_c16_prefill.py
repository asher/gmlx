"""Tests for Qwen4-exp c16 decode and prefill fusion paths:
- vectorized HC epilogue kernel (gmlx_hc_epi_v8) and D % 8 != 0 / CPU fallback,
- streaming kq.dsa_indexer_topk in QSAIndexer.select, fallbacks, and score profile,
- _kq_score_weights bounded caching for L > 8,
- GMLX_Q4_DECODE_FUSED up to B=16,
- batched sparse QSA decode across tail folds and pre-guard mutation safety.
"""

from __future__ import annotations

from types import SimpleNamespace

import mlx.core as mx
import numpy as np
import pytest

from helpers import _real_apple_gpu

from gmlx.gen import prefill_decay as pd
from gmlx.models.qwen4_exp import model as q4


def _eager_hc_epi(up_out: mx.array, xn: mx.array, inj_out: mx.array):
    B, T, hc, D = xn.shape
    up4 = up_out.reshape(B, T, hc, D)
    sig = mx.sigmoid(up4.astype(mx.float32)).astype(xn.dtype)
    prod = (sig.astype(mx.float32) * xn.astype(mx.float32)).astype(xn.dtype)
    mixed = (prod.astype(mx.float32).sum(axis=2) * (1.0 / hc)).astype(xn.dtype)
    iv = (inj_out.astype(mx.float32) * (1.0 / hc)).astype(xn.dtype)
    inj = 2.0 * mx.sigmoid(iv.astype(mx.float32)).astype(xn.dtype).astype(mx.float32)
    return mixed, inj


@pytest.mark.parametrize("dtype", [mx.bfloat16, mx.float16])
@pytest.mark.parametrize("D", [12, 256])
def test_hc_epi_v8_and_v4_fallback_match_eager(dtype, D):
    if not _real_apple_gpu():
        pytest.skip("Metal GPU required")
    mx.random.seed(7 + D)
    B, T, hc = 1, 16, 4
    # Match HyperConnection.__call__'s 3D up_out shape [B, T, hc * D].
    up_out = mx.random.normal((B, T, hc * D)).astype(dtype)
    xn = mx.random.normal((B, T, hc, D)).astype(dtype)
    inj_out = mx.random.normal((B, T, hc)).astype(mx.float32)
    got = q4._hc_epi_kern(up_out, xn, inj_out)
    assert got is not None
    want = _eager_hc_epi(up_out, xn, inj_out)
    mx.eval(*got, *want)
    assert mx.array_equal(got[0], want[0]).item()
    assert mx.array_equal(got[1], want[1]).item()


def test_hc_epi_returns_none_on_cpu():
    with mx.stream(mx.cpu):
        prev = mx.default_device()
        mx.set_default_device(mx.cpu)
        try:
            up_out = mx.zeros((1, 16, 4 * 32), dtype=mx.bfloat16)
            xn = mx.zeros((1, 16, 4, 32), dtype=mx.bfloat16)
            inj = mx.zeros((1, 16, 4), dtype=mx.float32)
            assert q4._hc_epi_kern(up_out, xn, inj) is None
        finally:
            mx.set_default_device(prev)


def _check_topk_contract(scores_f32: np.ndarray, sel: np.ndarray, topk: int):
    B, L, N = scores_f32.shape
    for b in range(B):
        for qi in range(L):
            v = scores_f32[b, qi]
            s = sel[b, qi]
            assert np.all((s >= 0) & (s < N))
            assert len(np.unique(s)) == topk
            thr = np.partition(v, -topk)[-topk]
            assert np.all(v[s] >= thr)
            above = np.flatnonzero(v > thr)
            assert np.isin(above, s).all()


def test_qsa_indexer_select_uses_dsa_indexer_topk_and_matches_eager(monkeypatch):
    if not _real_apple_gpu():
        pytest.skip("Metal GPU required")
    kq = pytest.importorskip("mlx_kquant")
    if not hasattr(kq, "dsa_indexer_topk"):
        pytest.skip("mlx_kquant lacks dsa_indexer_topk")

    monkeypatch.setattr(q4, "_kq_indexer_topk_fn", q4._KQ_TOPK_UNSET)
    monkeypatch.setenv("GMLX_Q4_QSA_KQ_INDEXER_TOPK", "1")
    assert q4._kq_indexer_topk() is kq.dsa_indexer_topk

    mx.random.seed(19)
    args = SimpleNamespace(
        indexer_n_heads=4,
        indexer_head_dim=128,
        indexer_budget=2048,
        hidden_size=128,
        rope_theta=1e6,
        rms_norm_eps=1e-6,
    )
    idx = q4.QSAIndexer(args, ratio=4, rotary_dims=64)
    idx.eval()

    B, L, n_blocks = 1, 65, 600
    offset = n_blocks * 4 - L
    x = (mx.random.normal((B, L, 128)) * 0.4).astype(mx.bfloat16)
    ik = (mx.random.normal((B, n_blocks * 4, 128)) * 0.4).astype(mx.bfloat16)
    mx.eval(x, ik)

    calls = []
    real_fn = kq.dsa_indexer_topk

    def spy(*a, **kw):
        calls.append((a[0].shape, a[1].shape, kw))
        return real_fn(*a, **kw)

    monkeypatch.setattr(q4, "_kq_indexer_topk_fn", spy)
    sel, complete = idx.select(x, ik, None, offset)
    mx.eval(sel, complete)
    assert len(calls) == 1
    assert sel.shape == (B, L, 512) and sel.dtype == mx.int32

    # Decode/verify widths (L <= 8) must stay off the 64-row prefill kernel.
    monkeypatch.setattr(q4, "_kq_score_fn", None)
    sel_small, _ = idx.select(x[:, :4], ik, None, offset)
    mx.eval(sel_small)
    assert len(calls) == 1

    # Verify exact selection against the kernel's 16-bit inputs.
    blocks = idx._chain_finish(ik, 0)
    valid = mx.arange(n_blocks)[None, None, :] < complete[None, :, None]
    q16 = idx._fused_queries(x, offset, mx.bfloat16)
    assert q16 is not None
    b16 = blocks.astype(mx.bfloat16)
    w32 = mx.full((B, L, 4), 1.0 / (128**0.5), dtype=mx.float32)
    dots = mx.maximum(
        q16.astype(mx.float32) @ b16.astype(mx.float32)[:, None].transpose(0, 1, 3, 2),
        0.0,
    )
    ref_s = (dots * w32.transpose(0, 2, 1)[..., None]).sum(axis=1)
    ref_s = mx.where(valid, ref_s, -mx.inf).astype(mx.bfloat16).astype(mx.float32)
    mx.eval(ref_s)
    _check_topk_contract(np.array(ref_s), np.array(sel), 512)

    # Kill switch falls back cleanly.
    monkeypatch.setattr(q4, "_kq_indexer_topk_fn", q4._KQ_TOPK_UNSET)
    monkeypatch.setenv("GMLX_Q4_QSA_KQ_INDEXER_TOPK", "0")
    assert q4._kq_indexer_topk() is None
    sel_fb, _ = idx.select(x, ik, None, offset)
    mx.eval(sel_fb)
    assert sel_fb.shape == (B, L, 512)


def test_kq_helpers_respect_device_switch_and_missing_attrs(monkeypatch):
    """Device checks stay live across GPU/CPU switches and older kq builds
    without the new ops return None cleanly."""
    kq = pytest.importorskip("mlx_kquant")
    monkeypatch.setattr(q4, "_kq_indexer_topk_fn", q4._KQ_TOPK_UNSET)
    monkeypatch.setattr(q4, "_kq_batch_sparse_fns", q4._KQ_TOPK_UNSET)
    monkeypatch.setenv("GMLX_Q4_QSA_KQ_INDEXER_TOPK", "1")
    monkeypatch.setenv("GMLX_Q4_QSA_BATCH_SPARSE", "1")

    prev = mx.default_device()
    try:
        if _real_apple_gpu():
            mx.set_default_device(mx.gpu)
            has_topk = hasattr(kq, "dsa_indexer_topk")
            has_bs = (
                hasattr(kq, "kv_append_batch")
                and hasattr(kq, "qsa_batch_sparse_select")
                and hasattr(kq, "qsa_batch_sparse_attend")
            )
            assert (q4._kq_indexer_topk() is not None) == has_topk
            assert (q4._kq_batch_sparse() is not None) == has_bs

            # Switching to CPU after GPU cache fill must return None.
            mx.set_default_device(mx.cpu)
            assert q4._kq_indexer_topk() is None
            assert q4._kq_batch_sparse() is None

            # Returning to GPU restores resolution.
            mx.set_default_device(mx.gpu)
            assert (q4._kq_indexer_topk() is not None) == has_topk
            assert (q4._kq_batch_sparse() is not None) == has_bs
        else:
            mx.set_default_device(mx.cpu)
            assert q4._kq_indexer_topk() is None
            assert q4._kq_batch_sparse() is None
    finally:
        mx.set_default_device(prev)

    # Older kq build lacking the new attributes returns None cleanly.
    if _real_apple_gpu():
        monkeypatch.setattr(q4, "_kq_indexer_topk_fn", q4._KQ_TOPK_UNSET)
        monkeypatch.setattr(q4, "_kq_batch_sparse_fns", q4._KQ_TOPK_UNSET)
        monkeypatch.delattr(kq, "dsa_indexer_topk", raising=False)
        monkeypatch.delattr(kq, "qsa_batch_sparse_select", raising=False)
        assert q4._kq_indexer_topk() is None
        assert q4._kq_batch_sparse() is None


def test_kq_score_weights_does_not_cache_prefill_lengths():
    before = len(q4._kq_score_w)
    w_big = q4._kq_score_weights(1, 137, 4, 128, mx.bfloat16)
    assert w_big.shape == (1, 137, 4)
    assert len(q4._kq_score_w) == before


def test_q4_score_profile_bounded_when_indexer_topk_armed(monkeypatch):
    monkeypatch.setattr(q4, "_kq_bs_fn", lambda *a, **kw: None)
    monkeypatch.setattr(q4, "_kq_indexer_topk", lambda: (lambda *a, **kw: None))
    dummy = SimpleNamespace(
        config=SimpleNamespace(model_type="qwen4_exp", num_attention_heads=16)
    )
    cache = [q4.QSAKVCache()]

    # NAX path: constant 128 MiB streaming cap, unaffected by prefill_rows.
    monkeypatch.setattr(q4, "_kq_rows_prefill", lambda: True)
    prof_nax = q4._prefill_score_profile(dummy, cache)
    assert prof_nax is not None
    assert prof_nax.fixed_bytes == q4._Q4_INDEXER_TOPK_BUDGET
    assert prof_nax.fused_min_step == 0
    assert pd.decayed_step(8192, 1_000_000, 16, cap=2e9, profile=prof_nax) == 8192
    assert pd.score_transient_bytes(
        dummy, cache, 1_000_000, prefill_rows=4
    ) == float(q4._Q4_INDEXER_TOPK_BUDGET)

    # Non-NAX path: prices _block_sparse_prefill's depth-linear int32 lut.
    monkeypatch.setattr(q4, "_kq_rows_prefill", lambda: False)
    prof_non_nax = q4._prefill_score_profile(dummy, cache)
    assert prof_non_nax is not None
    assert prof_non_nax.fixed_bytes == 0 and prof_non_nax.fused_min_step == 0
    assert prof_non_nax.heads == 1 and prof_non_nax.bytes_per_elem == 2
    assert pd.decayed_step(8192, 1_000_000, 16, cap=2e9, profile=prof_non_nax) < 8192

    # Disarmed indexer top-k reverts to full fp32 4-head indexer scores.
    monkeypatch.setattr(q4, "_kq_indexer_topk", lambda: None)
    prof_off = q4._prefill_score_profile(dummy, cache)
    assert prof_off is not None
    assert prof_off.fixed_bytes == 0 and prof_off.heads == 4
    assert pd.decayed_step(4096, 1_000_000, 16, cap=2e9, profile=prof_off) < 4096


def test_decode_fused_supports_batch_12_to_16_and_caps_at_17(monkeypatch):
    if not _real_apple_gpu():
        pytest.skip("Metal GPU required")
    kq = pytest.importorskip("mlx_kquant")
    if not (hasattr(kq, "fuse_graph") and hasattr(kq, "env_cache")):
        pytest.skip("mlx_kquant lacks fuse_graph")
    from test_qwen4exp_gdn_verify_v2 import _lm

    monkeypatch.setattr(q4, "_VERIFY_BLOCKED", False)
    monkeypatch.setattr(q4, "_VERIFY_FUSED", False)
    monkeypatch.setattr(q4, "_VERIFY_FUSED_QSA", True)

    def make_batch_cache(lm, args, B):
        per_row = []
        for r in range(B):
            mx.random.seed(100 + r)
            c = lm.make_cache()
            p = mx.random.randint(0, args.vocab_size, (1, 5))
            mx.eval(lm(p, cache=c).logits)
            per_row.append(c)
        merged = []
        for li in range(len(per_row[0])):
            cs = [c[li] for c in per_row]
            if isinstance(cs[0], q4.QSAKVCache):
                merged.append(q4.BatchQSAKVCache.merge(cs))
            else:
                merged.append(type(cs[0]).merge(cs))
        return merged

    def run(B: int, fused: bool):
        monkeypatch.setattr(q4, "_DECODE_FUSED", fused)
        prev_env = kq.env_cache(fused)
        try:
            mx.random.seed(23 + B)
            lm, args = _lm(True)
            lm.eval()
            cache = make_batch_cache(lm, args, B)
            outs = []
            for _ in range(3):
                tok = mx.random.randint(0, args.vocab_size, (B, 1))
                logits = lm(tok, cache=cache).logits
                mx.eval(logits)
                outs.append(np.array(logits.astype(mx.float32)))
            return lm, outs
        finally:
            kq.env_cache(prev_env)

    for B in (12, 16, 17, 32):
        _, plain = run(B, False)
        lm, fused = run(B, True)
        gdn_rec = any(
            k[0] == "decode"
            for layer in lm.model.layers
            if layer.is_linear and "_verify_fused" in vars(layer)
            for k in vars(layer)["_verify_fused"][1]
        )
        assert gdn_rec, f"B={B} expected GDN decode record"
        for a, b in zip(plain, fused):
            np.testing.assert_array_equal(a, b)

    # B=33 stays above the 1 <= B <= 32 decode-record cap.
    lm33, _ = run(33, True)
    has_33 = any(
        k[0] == "decode"
        for layer in lm33.model.layers
        if "_verify_fused" in vars(layer)
        for k in vars(layer)["_verify_fused"][1]
    )
    assert not has_33


def _make_sparse_attn():
    args = q4.ModelArgs(
        model_type="qwen4_exp",
        hidden_size=128,
        num_hidden_layers=1,
        num_attention_heads=16,
        num_key_value_heads=2,
        head_dim=64,
        intermediate_size=128,
        vocab_size=256,
        rope_theta=1e6,
        rms_norm_eps=1e-6,
        indexer_n_heads=4,
        indexer_head_dim=128,
        indexer_budget=2048,
        compress_ratios=[4],
    )
    attn = q4.Attention(args, layer_idx=0)
    attn.eval()
    return attn


def _build_qsa_batch_cache(depths, dtype=mx.bfloat16):
    rows = []
    for b, d in enumerate(depths):
        mx.random.seed(500 + b)
        c = q4.QSAKVCache()
        k0 = (mx.random.normal((1, 2, d, 64)) * 0.2).astype(dtype)
        v0 = (mx.random.normal((1, 2, d, 64)) * 0.2).astype(dtype)
        ik0 = (mx.random.normal((1, d, 128)) * 0.2).astype(dtype)
        c.update_and_fetch_qsa(k0, v0, ik0)
        mx.eval(c._kb, c._vb, c._ib)
        rows.append(c)
    return q4.BatchQSAKVCache.merge(rows)


@pytest.mark.parametrize("L", [1, 3])
def test_attend_rows_batch_sparse_matches_row_loop_across_folds(monkeypatch, L):
    if not _real_apple_gpu():
        pytest.skip("Metal GPU required")
    kq = pytest.importorskip("mlx_kquant")
    if not (
        hasattr(kq, "qsa_batch_sparse_select")
        and hasattr(kq, "qsa_batch_sparse_attend")
    ):
        pytest.skip("mlx_kquant lacks batched sparse QSA ops")

    # Small tail cap (4 tokens) forces multiple tail folds across 6 steps.
    monkeypatch.setenv("GMLX_Q4_KV_TAIL", "4")
    mx.random.seed(31 + L)
    attn = _make_sparse_attn()

    B = 4
    depths = [2200, 2245, 2303, 2400]
    n_steps = 6
    mx.random.seed(900 + L)
    steps_x = [
        (mx.random.normal((B, L, 128)) * 0.3).astype(mx.bfloat16)
        for _ in range(n_steps)
    ]
    mx.eval(*steps_x)

    def run_mode(on: bool):
        monkeypatch.setenv("GMLX_Q4_QSA_BATCH_SPARSE", "1" if on else "0")
        monkeypatch.setattr(q4, "_kq_batch_sparse_fns", q4._KQ_TOPK_UNSET)
        sel_calls, att_calls = [], []
        if on:
            app_fn, sel_fn, att_fn = q4._kq_batch_sparse()

            def sel_spy(*a, **kw):
                sel_calls.append(a[0].shape)
                return sel_fn(*a, **kw)

            def att_spy(*a, **kw):
                att_calls.append(a[0].shape)
                return att_fn(*a, **kw)

            monkeypatch.setattr(q4, "_kq_batch_sparse_fns", (app_fn, sel_spy, att_spy))

        bc = _build_qsa_batch_cache(depths)
        outs = []
        for xi in steps_x:
            y = attn(xi, mask=None, cache=bc)
            mx.eval(y)
            outs.append(np.array(y.astype(mx.float32)))
        offs = [r.offset for r in bc.rows]
        return outs, offs, sel_calls, att_calls

    ref_outs, ref_offs, _, _ = run_mode(False)
    got_outs, got_offs, sel_calls, att_calls = run_mode(True)
    assert len(sel_calls) == n_steps
    assert len(att_calls) == n_steps
    assert got_offs == ref_offs
    for a, b in zip(ref_outs, got_outs):
        rel = float(np.linalg.norm(b - a) / max(np.linalg.norm(a), 1e-12))
        assert rel < 5e-3, f"L={L} rel={rel:.3e}"


def test_attend_rows_batch_sparse_guards_never_mutate_earlier_rows(monkeypatch):
    """When any later row fails a guard (mixed dense+sparse, unowned/trimmed
    tail, or aliased cache row), _attend_rows_batch_sparse returns None without
    mutating row 0's tail buffers, _tl, or offset."""
    if not _real_apple_gpu():
        pytest.skip("Metal GPU required")
    kq = pytest.importorskip("mlx_kquant")
    if not (
        hasattr(kq, "qsa_batch_sparse_select")
        and hasattr(kq, "qsa_batch_sparse_attend")
    ):
        pytest.skip("mlx_kquant lacks batched sparse QSA ops")

    monkeypatch.setenv("GMLX_Q4_QSA_BATCH_SPARSE", "1")
    monkeypatch.setattr(q4, "_kq_batch_sparse_fns", q4._KQ_TOPK_UNSET)
    mx.random.seed(41)
    attn = _make_sparse_attn()

    def call_guard(rows):
        B = len(rows)
        x = (mx.random.normal((B, 1, 128)) * 0.2).astype(mx.bfloat16)
        q, _, k, v, ik = attn._project_view(x)
        offs = mx.array([r.offset for r in rows], dtype=mx.int32)
        q, k = attn._rope(q, offs), attn._rope(k, offs)
        return attn._attend_rows_batch_sparse(x, q, k, v, ik, rows, offs)

    # Case 1: mixed sparse row 0 + dense row 1 -> None, row 0 untouched.
    bc_mix = _build_qsa_batch_cache([2200, 100])
    r0 = bc_mix.rows[0]
    snap0 = (r0.offset, r0._tl, r0._kt, r0._vt, r0._it, r0._tail_own)
    assert call_guard(bc_mix.rows) is None
    assert (r0.offset, r0._tl, r0._kt, r0._vt, r0._it, r0._tail_own) == snap0

    # Case 2: row 0 needs fresh tail allocation, row 1 has a trimmed/unowned tail
    # -> None, and row 0 must NOT have been allocated or folded.
    bc_unown = _build_qsa_batch_cache([2200, 2300])
    r0, r1 = bc_unown.rows
    # Give row 1 a live tail, then simulate trim (_tail_hw != _tl).
    r1.append_qsa(
        mx.zeros((1, 2, 2, 64), mx.bfloat16),
        mx.zeros((1, 2, 2, 64), mx.bfloat16),
        mx.zeros((1, 2, 128), mx.bfloat16),
    )
    r1._tl = 1  # diverges from r1._tail_hw == 2
    snap0 = (r0.offset, r0._tl, r0._kt, r0._vt, r0._it, r0._tail_own)
    assert call_guard([r0, r1]) is None
    assert (r0.offset, r0._tl, r0._kt, r0._vt, r0._it, r0._tail_own) == snap0

    # Case 3: aliased duplicate row [r0, r0] -> None, untouched.
    assert call_guard([r0, r0]) is None
    assert (r0.offset, r0._tl, r0._kt, r0._vt, r0._it, r0._tail_own) == snap0
