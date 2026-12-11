"""Prefill fusion tests for qwen4_exp: vectorized/fused HC kernels, fold_prefill,
vectorized gdn_prep, gdn_scan NAX chunk dispatch, and SparseMoeBlock router topk.
"""

from __future__ import annotations

import mlx.core as mx
import mlx.nn as nn
import numpy as np
import pytest
from helpers import _real_apple_gpu

from gmlx.models.qwen4_exp import gdn_prep, gdn_scan
from gmlx.models.qwen4_exp import model as qm

GPU_AVAILABLE = _real_apple_gpu()


def _rel(a: mx.array, b: mx.array) -> float:
    af = a.astype(mx.float32)
    bf = b.astype(mx.float32)
    return float((mx.abs(af - bf).max() / (mx.abs(bf).max() + 1e-6)).item())


@pytest.mark.skipif(not GPU_AVAILABLE, reason="Metal kernels run on GPU only.")
@pytest.mark.parametrize("dtype", [mx.bfloat16, mx.float16])
@pytest.mark.parametrize("T", [17, 64])
def test_hc_prefill_fused_kernels_match_eager(dtype, T):
    B, hc, D, lr = 1, 4, 1024, 64
    rng = np.random.default_rng(100 + T)
    hc_mod = qm.HyperConnection(hidden=D, lowrank=lr, hc=hc, eps=1e-6)
    hc_mod.norm.weight = mx.array(
        (rng.standard_normal((hc * D,)) * 0.2 + 1.0).astype(np.float32)
    ).astype(dtype)
    hc_mod.down.weight = mx.array(
        (rng.standard_normal((lr, hc * D)) * 0.05).astype(np.float32)
    ).astype(dtype)
    hc_mod.up.weight = mx.array(
        (rng.standard_normal((hc * D, lr)) * 0.05).astype(np.float32)
    ).astype(dtype)
    hc_mod.inject.weight = mx.array(
        (rng.standard_normal((hc, hc * D)) * 0.05).astype(np.float32)
    )
    hc_mod.eval()

    h = mx.array((rng.standard_normal((B, T, hc, D)) * 0.5).astype(np.float32)).astype(dtype)
    out = mx.array((rng.standard_normal((B, T, D)) * 0.5).astype(np.float32)).astype(dtype)
    prev_inj = mx.array(rng.uniform(0.1, 1.9, size=(B, T, hc)).astype(np.float32))
    mx.eval(h, out, prev_inj, hc_mod.parameters())

    # 1. norm_inject fused kernel vs separate norm + inject kernels
    ni = qm._hc_norm_inject_kern(h, hc_mod.norm.weight, hc_mod.norm.eps, hc_mod.inject.weight)
    assert ni is not None
    xn_f, inj_f = ni
    xn_sep = qm._hc_norm_kern(h, hc_mod.norm.weight, hc_mod.norm.eps)
    inj_sep = qm._hc_inject_kern(xn_sep.reshape(B, T, hc * D), hc_mod.inject.weight)
    mx.eval(xn_f, inj_f, xn_sep, inj_sep)
    tol = 1e-2 if dtype == mx.bfloat16 else 2e-3
    assert _rel(xn_f, xn_sep) < tol
    assert _rel(inj_f, inj_sep) < tol

    # 2. combine_norm_inject + fold_prefill vs eager combine + HyperConnection
    folded = hc_mod.fold_prefill(h, out, prev_inj)
    assert folded is not None
    hn_f, mix_f, inj2_f = folded
    hn_ref = qm._hc_combine(h, out, prev_inj, kern=False)
    mix_ref, inj2_ref = hc_mod(hn_ref)
    mx.eval(hn_f, mix_f, inj2_f, hn_ref, mix_ref, inj2_ref)
    assert _rel(hn_f, hn_ref) < tol
    assert _rel(mix_f, mix_ref) < tol
    assert _rel(inj2_f, inj2_ref) < tol

    # 3. _hc_epi_kern + _hc_combine_kern guards on ineligible shapes
    assert qm._hc_combine_norm_inject_kern(
        h[:, :8], out[:, :8], prev_inj[:, :8],
        hc_mod.norm.weight, hc_mod.norm.eps, hc_mod.inject.weight
    ) is None
    assert qm._hc_combine_norm_inject_kern(
        h[:, :16], out[:, :16], prev_inj[:, :16],
        hc_mod.norm.weight, hc_mod.norm.eps, hc_mod.inject.weight
    ) is None
    assert qm._hc_norm_inject_kern(
        h, hc_mod.norm.weight[:D], hc_mod.norm.eps, hc_mod.inject.weight
    ) is None


@pytest.mark.skipif(not GPU_AVAILABLE, reason="Metal kernels run on GPU only.")
@pytest.mark.parametrize("dtype", [mx.bfloat16, mx.float16])
@pytest.mark.parametrize("hk,hv", [(2, 4), (4, 8)])
def test_gdn_prep_vectorized_matches_eager(dtype, hk, hv):
    T, K, D = 32, 4, 128
    C = (2 * hk + hv) * D
    rng = np.random.default_rng(200 + hv)
    conv_state = mx.array((rng.standard_normal((1, K - 1, C)) * 0.2).astype(np.float32)).astype(dtype)
    rows = mx.array((rng.standard_normal((1, T, C)) * 0.2).astype(np.float32)).astype(dtype)
    weight = mx.array((rng.standard_normal((C, K, 1)) * 0.2).astype(np.float32)).astype(dtype)
    mx.eval(conv_state, rows, weight)

    assert gdn_prep.prepare_supported(conv_state, rows, weight, D)
    q, k, v = gdn_prep.prepare(conv_state, rows, weight, hk, 1e-6, D**-0.5, 1.0, tile=hv // hk)

    # Eager reference
    x_cat = mx.concatenate([conv_state, rows], axis=1)
    # Depthwise conv over K
    conv_out = mx.zeros((1, T, C), dtype=mx.float32)
    for j in range(K):
        conv_out = conv_out + x_cat[:, j : j + T].astype(mx.float32) * weight[:, j, 0].astype(mx.float32)
    act = nn.silu(conv_out.astype(dtype))
    q_e = act[:, :, : hk * D].reshape(1, T, hk, D)
    k_e = act[:, :, hk * D : 2 * hk * D].reshape(1, T, hk, D)
    v_e = act[:, :, 2 * hk * D :].reshape(1, T, hv, D)
    q_e = mx.fast.rms_norm(q_e, None, 1e-6) * mx.array(D**-0.5, dtype=dtype)
    k_e = mx.fast.rms_norm(k_e, None, 1e-6) * mx.array(1.0, dtype=dtype)
    q_e = mx.tile(q_e, (1, 1, hv // hk, 1))
    k_e = mx.tile(k_e, (1, 1, hv // hk, 1))
    mx.eval(q, k, v, q_e, k_e, v_e)
    assert mx.array_equal(q, q_e).item()
    assert mx.array_equal(k, k_e).item()
    assert mx.array_equal(v, v_e).item()

    # gate()
    y = mx.array((rng.standard_normal((1, T, hv, D)) * 0.3).astype(np.float32)).astype(dtype)
    z = mx.array((rng.standard_normal((1, T, hv, D)) * 0.3).astype(np.float32)).astype(dtype)
    gw = mx.array((rng.standard_normal((D,)) * 0.2 + 1.0).astype(np.float32)).astype(dtype)
    mx.eval(y, z, gw)
    assert gdn_prep.gate_supported(y, z, gw)
    out = gdn_prep.gate(y, z, gw, 1e-6)
    out_e = mx.fast.rms_norm(y, gw, 1e-6) * mx.sigmoid(z)
    mx.eval(out, out_e)
    assert mx.array_equal(out, out_e).item()


@pytest.mark.skipif(not GPU_AVAILABLE, reason="Metal kernels run on GPU only.")
def test_gdn_scan_chunk_nax_routing_and_parity(monkeypatch):
    import mlx_kquant as kq

    B, T, Hk, Hv, D = 1, 140, 2, 4, 128
    rng = np.random.default_rng(301)
    q = mx.array((rng.standard_normal((B, T, Hk, D)) * (D**-0.5)).astype(np.float32)).astype(mx.bfloat16)
    k = mx.array(rng.standard_normal((B, T, Hk, D)).astype(np.float32))
    k = (k / mx.sqrt((k * k).sum(-1, keepdims=True) + 1e-6)).astype(mx.bfloat16)
    v = mx.array((rng.standard_normal((B, T, Hv, D)) * 0.5).astype(np.float32)).astype(mx.bfloat16)
    ba = mx.array((rng.standard_normal((B, T, 2 * Hv)) * 1.2).astype(np.float32)).astype(mx.bfloat16)
    a_log = mx.array((rng.standard_normal((Hv,)) * 0.5 - 1.0).astype(np.float32))
    dt_bias = mx.array((rng.standard_normal((Hv,)) * 0.5).astype(np.float32))
    state = mx.array((rng.standard_normal((B, Hv, D, D)) * 0.05).astype(np.float32))
    mx.eval(q, k, v, ba, a_log, dt_bias, state)

    monkeypatch.setenv("GMLX_GDN_CHUNK_NAX", "0")
    assert gdn_scan._chunk_gates_fn() is None
    y_staged, s_staged = gdn_scan.scan_staged_gates(q, k, v, ba, a_log, dt_bias, state, tiled=True)

    monkeypatch.setenv("GMLX_GDN_CHUNK_NAX", "1")
    y_nax, s_nax = gdn_scan.scan_staged_gates(q, k, v, ba, a_log, dt_bias, state, tiled=True)
    mx.eval(y_staged, s_staged, y_nax, s_nax)

    if (hasattr(kq, "gdn_chunk_gates") and hasattr(kq, "nax_available")
            and kq.nax_available()):
        assert gdn_scan._chunk_gates_fn() is kq.gdn_chunk_gates
    assert _rel(y_nax, y_staged) < 2e-2
    assert _rel(s_nax, s_staged) < 2e-2


@pytest.mark.parametrize("norm_topk", [True, False])
def test_sparse_moe_router_topk_matches_eager(monkeypatch, norm_topk):
    """Covers both GPU moe_router_topk and CPU/env fallback."""
    args = qm.ModelArgs(
        hidden_size=64,
        intermediate_size=64,
        moe_intermediate_size=32,
        shared_expert_intermediate_size=32,
        num_experts=16,
        num_experts_per_tok=4,
        norm_topk_prob=norm_topk,
    )
    block = qm.SparseMoeBlock(args)
    block.eval()
    rng = np.random.default_rng(401 + int(norm_topk))
    x = mx.array((rng.standard_normal((1, 80, 64)) * 0.3).astype(np.float32)).astype(mx.bfloat16)
    mx.eval(x, block.parameters())

    monkeypatch.setenv("GMLX_Q4_ROUTER_TOPK", "0")
    y_eager = block(x)
    monkeypatch.setenv("GMLX_Q4_ROUTER_TOPK", "1")
    y_fast = block(x)
    mx.eval(y_eager, y_fast)
    assert _rel(y_fast, y_eager) < 1e-2
