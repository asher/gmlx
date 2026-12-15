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


@pytest.mark.skipif(not GPU_AVAILABLE, reason="Metal kernels run on GPU only.")
@pytest.mark.parametrize("dtype", [mx.bfloat16, mx.float16])
@pytest.mark.parametrize("T", [25, 130])
def test_hc_prefill_nax_epilogue_and_sig_inj_parity(monkeypatch, dtype, T):
    """HyperConnection prefill NAX epilogue and SIG_INJ match GMLX_Q4_HC_EPI_NAX=0."""
    import mlx_kquant as kq
    from mlx_kquant.nn import KQuantLinear

    if not qm._kq_hc_epi_has_nax():
        pytest.skip("requires mlx-kquant with NAX hc_lowrank_epilogue")

    B, hc, D, lr = 1, 4, 1024, 64
    K = hc * D
    rng = np.random.default_rng(500 + T)
    mod = qm.HyperConnection(hidden=D, lowrank=lr, hc=hc, eps=1e-6)
    mod.norm.weight = mx.array(
        (rng.standard_normal((K,)) * 0.2 + 1.0).astype(np.float32)
    ).astype(dtype)
    down = KQuantLinear(K, lr, bias=False, codec="q8_0")
    down.weight = kq.quantize(
        mx.array((rng.standard_normal((lr, K)) * 0.05).astype(np.float32)), "q8_0"
    )[0]
    up = KQuantLinear(lr, K, bias=False, codec="q8_0")
    up.weight = kq.quantize(
        mx.array((rng.standard_normal((K, lr)) * 0.05).astype(np.float32)), "q8_0"
    )[0]
    mod.down, mod.up = down, up
    mod.inject.weight = mx.array(
        (rng.standard_normal((hc, K)) * 0.05).astype(np.float32)
    )
    mod.eval()

    h = mx.array((rng.standard_normal((B, T, hc, D)) * 0.5).astype(np.float32)).astype(dtype)
    out = mx.array((rng.standard_normal((B, T, D)) * 0.5).astype(np.float32)).astype(dtype)
    prev_inj = mx.array(rng.uniform(0.1, 1.9, size=(B, T, hc)).astype(np.float32))
    mx.eval(h, out, prev_inj, mod.parameters())

    # SIG_INJ parity on both fused norm+inject kernels.
    ni_raw = qm._hc_norm_inject_kern(
        h, mod.norm.weight, mod.norm.eps, mod.inject.weight, sig_inj=False
    )
    ni_sig = qm._hc_norm_inject_kern(
        h, mod.norm.weight, mod.norm.eps, mod.inject.weight, sig_inj=True
    )
    assert ni_raw is not None and ni_sig is not None
    mx.eval(ni_raw[0], ni_raw[1], ni_sig[0], ni_sig[1])
    assert mx.array_equal(ni_raw[0], ni_sig[0]).item()
    assert _rel(ni_sig[1], 2.0 * mx.sigmoid(ni_raw[1] * 0.25)) < 1e-5

    cni_raw = qm._hc_combine_norm_inject_kern(
        h, out, prev_inj, mod.norm.weight, mod.norm.eps, mod.inject.weight, sig_inj=False
    )
    cni_sig = qm._hc_combine_norm_inject_kern(
        h, out, prev_inj, mod.norm.weight, mod.norm.eps, mod.inject.weight, sig_inj=True
    )
    assert cni_raw is not None and cni_sig is not None
    mx.eval(cni_raw[0], cni_raw[1], cni_raw[2], cni_sig[0], cni_sig[1], cni_sig[2])
    assert mx.array_equal(cni_raw[0], cni_sig[0]).item()
    assert mx.array_equal(cni_raw[1], cni_sig[1]).item()
    assert _rel(cni_sig[2], 2.0 * mx.sigmoid(cni_raw[2] * 0.25)) < 1e-5

    # End-to-end HyperConnection.__call__ and fold_prefill parity (NAX vs non-NAX).
    monkeypatch.setenv("GMLX_Q4_HC_EPI_NAX", "0")
    assert not mod._hcepi_nax_ok(dtype)
    mix_off, inj_off = mod(h)
    fold_off = mod.fold_prefill(h, out, prev_inj)
    assert fold_off is not None

    monkeypatch.setenv("GMLX_Q4_HC_EPI_NAX", "1")
    assert mod._hcepi_nax_ok(dtype)
    mix_on, inj_on = mod(h)
    fold_on = mod.fold_prefill(h, out, prev_inj)
    assert fold_on is not None
    mx.eval(mix_off, inj_off, *fold_off, mix_on, inj_on, *fold_on)

    tol = 2.5e-2 if dtype == mx.bfloat16 else 5e-3
    assert _rel(mix_on, mix_off) < tol
    assert _rel(inj_on, inj_off) < 1e-2
    assert mx.array_equal(fold_on[0], fold_off[0]).item()
    assert _rel(fold_on[1], fold_off[1]) < tol
    assert _rel(fold_on[2], fold_off[2]) < 1e-2

    # Guard checks: float32 streams, non-64-aligned D or LR, and non-q8_0 up.
    assert not mod._hcepi_nax_ok(mx.float32)
    mod_plain = qm.HyperConnection(hidden=D, lowrank=lr, hc=hc, eps=1e-6)
    assert not mod_plain._hcepi_nax_ok(dtype)


@pytest.mark.parametrize("ratio", [4, 8])
@pytest.mark.parametrize("offset_s,Ls,key_len", [(64, 33, 97), (256, 70, 326), (0, 29, 29)])
def test_qsa_sparse_bool_mask_exact_vs_token_mask(ratio, offset_s, Ls, key_len):
    """_qsa_sparse_bool_mask matches _qsa_token_mask bit-for-bit on GPU and CPU,
    including non-contiguous B=2 slices."""
    rng = np.random.default_rng(600 + offset_s + Ls + ratio)
    nb = key_len // ratio
    topk = max(1, min(8, nb))
    if offset_s == 0:
        # Ensure all queries are sparse (complete > topk_check=0 in sparse helper).
        offset_s = topk * ratio + ratio
        key_len = offset_s + Ls
        nb = key_len // ratio
    B = 2
    sel_np = np.zeros((B, Ls + 4, topk), dtype=np.int32)
    for b in range(B):
        for r in range(Ls):
            comp = (offset_s + r + 1) // ratio
            hi = max(1, min(comp, nb))
            sel_np[b, r + 2] = rng.integers(0, hi, size=(topk,), dtype=np.int32)
    # Non-contiguous slice along axis=1 exercises ensure_row_contiguous=True.
    sel = mx.array(sel_np)[:, 2 : 2 + Ls, :]
    mx.eval(sel)

    got = qm._qsa_sparse_bool_mask(sel, offset_s, key_len, ratio)
    complete = qm._complete_blocks(offset_s, Ls, ratio)
    ref = qm._qsa_token_mask(sel, complete, offset_s, Ls, key_len, ratio, 0)
    mx.eval(got, ref)
    assert got.shape == (B, 1, Ls, key_len) and got.dtype == mx.bool_
    assert mx.array_equal(got, ref).item()


@pytest.mark.skipif(not GPU_AVAILABLE, reason="Metal kernels run on GPU only.")
def test_qsa_attention_bool_mask_prefill_parity_and_guards(monkeypatch):
    """QSA Attention bool-mask sparse prefill matches sdpa_paged_rows / dense
    reference across both _split_regime_prefill and all_sparse chunked prefill."""
    args = qm.ModelArgs(
        hidden_size=128,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=64,
        partial_rotary_factor=0.5,
        indexer_n_heads=4,
        indexer_head_dim=128,
        indexer_budget=64,
        compress_ratios=[4],
        rms_norm_eps=1e-6,
    )
    attn = qm.Attention(args, layer_idx=0)
    attn.eval()
    rng = np.random.default_rng(701)

    # 1. Mixed causal/sparse window (_split_regime_prefill): ratio=4, topk=16
    # -> causal prefix c = 4*(16+1)-1 = 67, sparse tail = 265 (>= 256).
    L1 = 332
    x1 = mx.array((rng.standard_normal((1, L1, 128)) * 0.25).astype(np.float32)).astype(
        mx.bfloat16
    )
    # 2. All-sparse chunked prefill continuation (_attend all_sparse, L2=260).
    L2 = 260
    x2 = mx.array((rng.standard_normal((1, L2, 128)) * 0.25).astype(np.float32)).astype(
        mx.bfloat16
    )
    mx.eval(x1, x2, attn.parameters())

    def _run(max_k: str):
        monkeypatch.setenv("GMLX_Q4_QSA_BOOL_MASK_MAX_K", max_k)
        c = qm.QSAKVCache(ratio=4)
        y1 = attn(x1, mask="causal", cache=c)
        y2 = attn(x2, mask="causal", cache=c)
        mx.eval(y1, y2)
        return y1, y2

    y1_off, y2_off = _run("0")
    y1_on, y2_on = _run("6144")
    assert _rel(y1_on, y1_off) < 2e-2
    assert _rel(y2_on, y2_off) < 2e-2

    # Guard checks on _bool_mask_sparse_ok.
    q_d = mx.zeros((1, 4, 256, 64), dtype=mx.bfloat16)
    k_d = mx.zeros((1, 2, 256, 64), dtype=mx.bfloat16)
    v_d = mx.zeros((1, 2, 256, 64), dtype=mx.bfloat16)
    monkeypatch.setenv("GMLX_Q4_QSA_BOOL_MASK_MAX_K", "0")
    assert not attn._bool_mask_sparse_ok(q_d, k_d, v_d, 256, 256)
    monkeypatch.setenv("GMLX_Q4_QSA_BOOL_MASK_MAX_K", "6144")
    assert not attn._bool_mask_sparse_ok(q_d, k_d, v_d, 255, 256)  # n_sparse < 256
    assert not attn._bool_mask_sparse_ok(q_d, k_d, v_d, 256, 6145)  # key_len > max_k
    assert not attn._bool_mask_sparse_ok(q_d, k_d, v_d, 256, 257)  # > 4*topk*r=256
    assert not attn._bool_mask_sparse_ok(q_d.astype(mx.float32), k_d, v_d, 256, 256)


@pytest.mark.skipif(not GPU_AVAILABLE, reason="Metal kernels run on GPU only.")
@pytest.mark.parametrize("B", [1, 4])
@pytest.mark.parametrize("state_dt", [mx.bfloat16, mx.float32], ids=["bf16_cs", "f32_cs"])
def test_gdn_qkvz_packed_decode_parity(B, state_dt):
    """GDN split decode with QKVZ_PACKED matches separate qkv/z at B=1, B>1,
    and when conv_state.dtype != qkv.dtype."""
    from gmlx.cache.kv_cache import ArraysCache
    from gmlx.upstream import gdn_patches as gp

    if gp._gdn_split_decode_kernels is None:
        pytest.skip("split GDN decode kernels unavailable")

    args = qm.ModelArgs(
        hidden_size=128,
        num_hidden_layers=1,
        layer_types=["linear_attention"],
        linear_num_key_heads=2,
        linear_num_value_heads=4,
        linear_key_head_dim=32,
        linear_value_head_dim=32,
        linear_conv_kernel_dim=4,
        rms_norm_eps=1e-6,
    )
    gdn = qm.GatedDeltaNet(args)
    gdn.eval()
    # Wire _qkvz_rows from concatenated in_proj_qkv + in_proj_z weights.
    w_qkv = gdn.in_proj_qkv.weight.astype(mx.bfloat16)
    w_z = gdn.in_proj_z.weight.astype(mx.bfloat16)
    gdn.in_proj_qkv.weight = w_qkv
    gdn.in_proj_z.weight = w_z
    gdn.conv1d.weight = gdn.conv1d.weight.astype(mx.bfloat16)
    gdn.norm.weight = gdn.norm.weight.astype(mx.bfloat16)
    gdn.out_proj.weight = gdn.out_proj.weight.astype(mx.bfloat16)
    fused = nn.Linear(128, w_qkv.shape[0] + w_z.shape[0], bias=False)
    fused.weight = mx.concatenate([w_qkv, w_z], axis=0)

    rng = np.random.default_rng(800 + B + (1 if state_dt == mx.float32 else 0))
    x = mx.array((rng.standard_normal((B, 1, 128)) * 0.25).astype(np.float32)).astype(
        mx.bfloat16
    )
    c0 = mx.array(
        (rng.standard_normal((B, 3, gdn.conv_dim)) * 0.2).astype(np.float32)
    ).astype(state_dt)
    s0 = mx.array(
        (rng.standard_normal((B, 4, 32, 32)) * 0.1).astype(np.float32)
    )
    mx.eval(x, c0, s0, gdn.parameters(), fused.parameters())

    # Reference without _qkvz_rows (separate projections, QKVZ_PACKED=0).
    cache_ref = ArraysCache(size=2)
    cache_ref[0] = mx.array(c0)
    cache_ref[1] = mx.array(s0)
    y_ref = gp._gdn_fused_decode_body(gdn, x, cache_ref)
    mx.eval(y_ref, cache_ref[0], cache_ref[1])

    # Packed _qkvz_rows path (QKVZ_PACKED=1).
    gdn.__dict__["_qkvz_rows"] = (
        fused, gdn.conv_dim, gdn.in_proj_qkv, gdn.in_proj_z, w_qkv, w_z
    )
    cache_got = ArraysCache(size=2)
    cache_got[0] = mx.array(c0)
    cache_got[1] = mx.array(s0)
    y_got = gp._gdn_fused_decode_body(gdn, x, cache_got)
    mx.eval(y_got, cache_got[0], cache_got[1])

    assert _rel(y_got, y_ref) < 2e-2
    assert _rel(cache_got[0], cache_ref[0]) < 2e-2
    assert _rel(cache_got[1], cache_ref[1]) < 2e-2


def _off_gpu_leaves_the_table(layer, call):
    """Until a layout is recorded, a call with the CPU as the default
    device takes the plain code and leaves the layer's record table as it
    was (a recorded layout replays wherever it is called)."""
    recs = vars(layer).get("_verify_fused")
    before = dict(recs[1]) if recs is not None else {}
    if any(isinstance(v, tuple) for v in before.values()):
        return
    dev = mx.default_device()
    mx.set_default_device(mx.cpu)
    try:
        assert call() is None
    finally:
        mx.set_default_device(dev)
    recs = vars(layer).get("_verify_fused")
    assert (dict(recs[1]) if recs is not None else {}) == before


@pytest.mark.skipif(not GPU_AVAILABLE, reason="Metal kernels run on GPU only.")
def test_hc_fold_kq_half_streams_and_fused_qsa_verify():
    """HyperConnection.fold_kq runs on half-float streams, rejects mismatched
    (half h, f32 out), and _fused_qsa_verify with pend=True matches DecoderLayer."""
    import mlx_kquant as kq
    from mlx_kquant.nn import KQuantLinear

    if not qm._kq_hc_mix_can_combine_half():
        pytest.skip("requires mlx-kquant with half-float combine hc_lowrank_mix")

    B, T, hc, D, lr = 5, 2, 4, 256, 64
    K = hc * D
    rng = np.random.default_rng(901)
    mod = qm.HyperConnection(hidden=D, lowrank=lr, hc=hc, eps=1e-6)
    mod.norm.weight = mx.array(
        (rng.standard_normal((K,)) * 0.2 + 1.0).astype(np.float32)
    ).astype(mx.bfloat16)
    down = KQuantLinear(K, lr, bias=False, codec="q8_0")
    down.weight = kq.quantize(
        mx.array((rng.standard_normal((lr, K)) * 0.05).astype(np.float32)), "q8_0"
    )[0]
    up = KQuantLinear(lr, K, bias=False, codec="q8_0")
    up.weight = kq.quantize(
        mx.array((rng.standard_normal((K, lr)) * 0.05).astype(np.float32)), "q8_0"
    )[0]
    mod.down, mod.up = down, up
    mod.inject.weight = mx.array(
        (rng.standard_normal((hc, K)) * 0.05).astype(np.float32)
    )
    mod.eval()

    h = mx.array((rng.standard_normal((B, T, hc, D)) * 0.4).astype(np.float32)).astype(
        mx.bfloat16
    )
    out = mx.array((rng.standard_normal((B, T, D)) * 0.4).astype(np.float32)).astype(
        mx.bfloat16
    )
    prev_inj = mx.array(rng.uniform(0.1, 1.9, size=(B, T, hc)).astype(np.float32))
    mx.eval(h, out, prev_inj, mod.parameters())

    # Half-float streams decline fold_kq for rows <= 8 (matching _hc_combine_ops)
    # and for mismatched (half h, float32 out).
    assert mod.fold_kq(h[:2], out[:2], prev_inj[:2]) is None
    assert mod.fold_kq(h, out.astype(mx.float32), prev_inj) is None

    # Half-float streams fold_kq for 9 <= rows <= 16 matches _hc_combine_kern + mod.
    got = mod.fold_kq(h, out, prev_inj)
    assert got is not None
    hn_g, mix_g, inj_g = got
    hn_r = qm._hc_combine(h, out, prev_inj, kern=True)
    mix_r, inj_r = mod(hn_r)
    mx.eval(hn_g, mix_g, inj_g, hn_r, mix_r, inj_r)
    assert hn_g.dtype == mx.bfloat16 and mix_g.dtype == mx.bfloat16
    assert _rel(hn_g, hn_r) < 1e-2
    assert _rel(mix_g, mix_r) < 2e-2
    assert _rel(inj_g, inj_r) < 1e-2

    # _fused_qsa_verify with pending combine (pend is not None) matches DecoderLayer.
    args = qm.ModelArgs(
        hidden_size=D,
        intermediate_size=256,
        num_hidden_layers=1,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=64,
        rms_norm_eps=1e-6,
        vocab_size=64,
        layer_types=["full_attention"],
        hc_count=hc,
        hc_lowrank=lr,
        num_experts=0,
        compress_ratios=[4],
        indexer_n_heads=2,
        indexer_head_dim=64,
        indexer_budget=16,
    )
    layer = qm.DecoderLayer(args, layer_idx=0)
    layer.hc_attn = mod
    layer.eval()
    mx.eval(layer.parameters())

    c_ref = qm.QSAKVCache(4)
    c_got = qm.QSAKVCache(4)
    h1 = h[:1].astype(mx.float32)
    out1 = out[:1]
    inj1 = prev_inj[:1]
    # 1st call warms table[key]=False, 2nd records, 3rd replays.
    for step_i in range(3):
        _off_gpu_leaves_the_table(layer, lambda: qm._fused_qsa_verify(
            layer, qm._Pending(h1, out1, inj1), c_got, "causal", None,
            pend=True, kq_fold=True,
        ))
        hn_in = qm._hc_combine(h1, out1, inj1)
        y_ref = layer(hn_in, None, mask="causal", cache=c_ref)
        y_got = qm._fused_qsa_verify(
            layer, qm._Pending(h1, out1, inj1), c_got, "causal", None,
            pend=True, kq_fold=True,
        )
        if step_i == 0:
            assert y_got is None
            y_got = layer(hn_in, None, mask="causal", cache=c_got)
        else:
            assert isinstance(y_got, qm._Pending)
            y_got = y_got.resolve()
        mx.eval(y_ref, y_got)
        assert _rel(y_got, y_ref) < 3e-2, f"step={step_i}"


@pytest.mark.skipif(not GPU_AVAILABLE, reason="Metal kernels run on GPU only.")
def test_hc_tiled_32_rows_and_batched_gdn_verify_fold(monkeypatch):
    """Tiled kq.hc_lowrank_mix (rows <= 32) enables HyperConnection.__call__,
    fold_kq, and _fused_gdn_verify at B=8, T=4 (32 verify rows)."""
    import mlx_kquant as kq
    from mlx_kquant.nn import KQuantLinear
    from gmlx.cache.kv_cache import ArraysCache

    if qm._kq_hc_mix_max_rows() < 32:
        pytest.skip("requires mlx-kquant with tiled hc_lowrank_mix (rows <= 256)")
    monkeypatch.setattr(qm, "_VERIFY_BLOCKED", False)
    monkeypatch.setattr(qm, "_FUSED_LIMITS", (4096, 256 << 20))

    B, T, hc, D, lr = 8, 4, 4, 256, 64
    K = hc * D
    rng = np.random.default_rng(932)

    def _mk_hc():
        mod = qm.HyperConnection(hidden=D, lowrank=lr, hc=hc, eps=1e-6)
        mod.norm.weight = mx.array(
            (rng.standard_normal((K,)) * 0.2 + 1.0).astype(np.float32)
        ).astype(mx.bfloat16)
        down = KQuantLinear(K, lr, bias=False, codec="q8_0")
        down.weight = kq.quantize(
            mx.array((rng.standard_normal((lr, K)) * 0.05).astype(np.float32)), "q8_0"
        )[0]
        up = KQuantLinear(lr, K, bias=False, codec="q8_0")
        up.weight = kq.quantize(
            mx.array((rng.standard_normal((K, lr)) * 0.05).astype(np.float32)), "q8_0"
        )[0]
        mod.down, mod.up = down, up
        mod.inject.weight = mx.array(
            (rng.standard_normal((hc, K)) * 0.05).astype(np.float32)
        )
        mod.eval()
        return mod

    hc_mod = _mk_hc()
    h = mx.array((rng.standard_normal((B, T, hc, D)) * 0.3).astype(np.float32))
    out = mx.array((rng.standard_normal((B, T, D)) * 0.3).astype(np.float32)).astype(
        mx.bfloat16
    )
    prev_inj = mx.array(rng.uniform(0.1, 1.9, size=(B, T, hc)).astype(np.float32))
    mx.eval(h, out, prev_inj, hc_mod.parameters())

    # fold_kq at B*T = 32 matches _hc_combine + plain HyperConnection.__call__
    # on both float32 and bfloat16 streams.
    for h_in in (h, h.astype(mx.bfloat16)):
        got = hc_mod.fold_kq(h_in, out, prev_inj)
        assert got is not None
        hn_g, mix_g, inj_g = got
        hn_r = qm._hc_combine(h_in, out, prev_inj, kern=True)
        mix_r, inj_r = hc_mod(hn_r)
        mx.eval(hn_g, mix_g, inj_g, hn_r, mix_r, inj_r)
        assert _rel(hn_g, hn_r) < 1e-2
        assert _rel(mix_g, mix_r) < 2e-2
        assert _rel(inj_g, inj_r) < 1e-2

    # _fused_gdn_verify at B=8, T=4 (32 rows) with pend=True + kq_fold=True.
    args = qm.ModelArgs(
        hidden_size=D,
        intermediate_size=256,
        num_hidden_layers=1,
        layer_types=["linear_attention"],
        linear_num_key_heads=2,
        linear_num_value_heads=4,
        linear_key_head_dim=128,
        linear_value_head_dim=128,
        linear_conv_kernel_dim=4,
        rms_norm_eps=1e-6,
        vocab_size=64,
        hc_count=hc,
        hc_lowrank=lr,
        num_experts=0,
    )
    layer = qm.DecoderLayer(args, layer_idx=0)
    layer.set_dtype(mx.bfloat16)
    layer.hc_attn = hc_mod
    layer.hc_ffn = _mk_hc()
    layer.linear_attn._fused_verify = True
    layer.linear_attn._verify_v2 = True
    layer.eval()
    mx.eval(layer.parameters())

    c_ref = ArraysCache(size=2)
    c_got = ArraysCache(size=2)
    # Seed conv + recurrent state (verify only records once cache is populated).
    seed_h = h[:, :1]
    mx.eval(
        layer(seed_h, None, mask=None, cache=c_ref),
        layer(seed_h, None, mask=None, cache=c_got),
    )
    pend_hits = 0
    for step_i in range(5):
        sink_r, sink_g = [], []
        _off_gpu_leaves_the_table(layer, lambda: qm._fused_gdn_verify(
            layer, qm._Pending(h, out, prev_inj), c_got, [],
            pend=True, kq_fold=True,
        ))
        hn_in = qm._hc_combine(h, out, prev_inj)
        y_ref = layer(hn_in, None, mask=None, cache=c_ref, gdn_sink=sink_r)
        y_got = qm._fused_gdn_verify(
            layer, qm._Pending(h, out, prev_inj), c_got, sink_g,
            pend=True, kq_fold=True,
        )
        if y_got is None:
            y_got = layer(hn_in, None, mask=None, cache=c_got, gdn_sink=sink_g)
        else:
            assert isinstance(y_got, qm._Pending)
            pend_hits += 1
            y_got = y_got.resolve()
        mx.eval(y_ref, y_got)
        assert _rel(y_got, y_ref) < 3e-2, f"step={step_i}"
    assert pend_hits >= 2
    recs = vars(layer).get("_verify_fused")
    assert recs is not None and any(isinstance(v, tuple) for v in recs[1].values())


@pytest.mark.skipif(not GPU_AVAILABLE, reason="Metal kernels run on GPU only.")
def test_bound_gdn_chain_runs_with_dflash_capture_ids(monkeypatch):
    """Non-empty cap_ids (e.g. DFlash2 parked plain decode) still runs the
    bound GDN chain on non-captured layers and preserves exact capture taps."""
    import mlx_kquant as kq
    from gmlx.cache.kv_cache import ArraysCache
    from gmlx.models.qwen4_exp import verify_bound as vb

    if not hasattr(kq, "bound_call_chain"):
        pytest.skip("requires mlx-kquant with bound_call_chain")

    args = qm.ModelArgs(
        hidden_size=128,
        intermediate_size=128,
        num_hidden_layers=4,
        layer_types=[
            "linear_attention",
            "linear_attention",
            "linear_attention",
            "full_attention",
        ],
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=64,
        partial_rotary_factor=0.5,
        mrope_section=[6, 5, 5],
        indexer_n_heads=2,
        indexer_head_dim=32,
        indexer_budget=64,
        compress_ratios=[0, 0, 0, 16],
        linear_num_key_heads=2,
        linear_num_value_heads=4,
        linear_key_head_dim=128,
        linear_value_head_dim=128,
        linear_conv_kernel_dim=4,
        rms_norm_eps=1e-6,
        vocab_size=64,
        hc_count=4,
        hc_lowrank=32,
        num_experts=0,
    )
    model = qm.Qwen4ExpModel(args)
    model.set_dtype(mx.bfloat16)
    for layer in model.layers:
        if layer.is_linear:
            layer.linear_attn._fused_decode = True
            layer.linear_attn._fused_verify = True
            layer.linear_attn._verify_v2 = True
    model.eval()
    mx.eval(model.parameters())

    B = 4
    c_ref = [
        ArraysCache(size=2),
        ArraysCache(size=2),
        ArraysCache(size=2),
        qm.BatchQSAKVCache([qm.QSAKVCache(ratio=16) for _ in range(B)]),
    ]
    c_got = [
        ArraysCache(size=2),
        ArraysCache(size=2),
        ArraysCache(size=2),
        qm.BatchQSAKVCache([qm.QSAKVCache(ratio=16) for _ in range(B)]),
    ]
    mx.random.seed(71)
    toks0 = mx.random.randint(0, 64, (B, 4), dtype=mx.int32)
    mx.eval(model(toks0, cache=c_ref), model(toks0, cache=c_got))

    chain_consumed = []
    real_chain = qm._try_bound_gdn_chain

    def spy_chain(*a, **k):
        res = real_chain(*a, **k)
        chain_consumed.append(res[0])
        return res

    monkeypatch.setattr(qm, "_VERIFY_BLOCKED", False)
    monkeypatch.setattr(qm, "_FUSED_LIMITS", (4096, 256 << 20))
    monkeypatch.setattr(vb, "_kq_mod", [None])
    monkeypatch.setattr(qm, "_try_bound_gdn_chain", spy_chain)
    monkeypatch.setattr(vb, "_DECODE_MODE", 1)
    monkeypatch.setenv("KQ_FUSED_DIRECT_ANY", "1")
    cap_ids = frozenset({2, 3})
    was_ec = kq.env_cache(True)
    try:
        for step in range(5):
            tok = mx.random.randint(0, 64, (B, 1), dtype=mx.int32)
            caps_ref, caps_got = [], []
            monkeypatch.setattr(qm, "_DECODE_FUSED", False)
            out_ref = model(tok, cache=c_ref, capture=(cap_ids, caps_ref))
            monkeypatch.setattr(qm, "_DECODE_FUSED", True)
            out_got = model(tok, cache=c_got, capture=(cap_ids, caps_got))
            vb.wait()
            mx.eval(out_ref, out_got, *caps_ref, *caps_got)
            assert len(caps_ref) == 2 and len(caps_got) == 2
            assert _rel(out_got, out_ref) < 2e-2, f"out step={step}"
            for ci in range(2):
                assert _rel(caps_got[ci], caps_ref[ci]) < 2e-2, f"cap={ci} step={step}"
    finally:
        vb.wait()
        kq.env_cache(was_ec)
    assert any(c >= 2 for c in chain_consumed)
