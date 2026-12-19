"""DeepSeek-V4.1 fused FFN-in Metal kernel: parity against lagged HC + RMSNorm
+ sqrtsoftplus router, direct Metal replay, and fallback guards."""

from __future__ import annotations

from types import SimpleNamespace

import mlx.core as mx
import mlx.nn as nn
import numpy as np
import pytest

from helpers import _real_apple_gpu
from gmlx.models.deepseek_v41 import ffn_in_kernel as ffn_in
from gmlx.models.deepseek_v41.model import Model, ModelArgs


def _layer(
    dtype=mx.bfloat16,
    hidden_size=256,
    n_experts=64,
    top_k=8,
    norm_dtype=None,
    gate_dtype=mx.float32,
):
    args = ModelArgs(
        vocab_size=32,
        hidden_size=hidden_size,
        moe_intermediate_size=64,
        num_hidden_layers=1,
        num_attention_heads=4,
        head_dim=64,
        q_lora_rank=64,
        qk_rope_head_dim=16,
        o_groups=2,
        o_lora_rank=32,
        n_routed_experts=n_experts,
        num_experts_per_tok=top_k,
        n_shared_experts=1,
        index_n_heads=2,
        index_head_dim=32,
        index_topk=4,
        sliding_window=8,
        hc_mult=4,
        rms_norm_eps=1e-6,
        compress_ratios=[0],
        kv_source_layers=[],
        index_key_layers=[],
        index_source_layers=[],
    )
    mx.random.seed(19)
    m = Model(args)
    layer = m.model.layers[0]
    nd = dtype if norm_dtype is None else norm_dtype
    layer.ffn_norm.update(
        {k: v.astype(nd) for k, v in layer.ffn_norm.items() if isinstance(v, mx.array)}
    )
    layer.ffn.gate.weight = (
        mx.random.normal(layer.ffn.gate.weight.shape) * 0.2
    ).astype(gate_dtype)
    layer.ffn.gate.e_score_correction_bias = (
        mx.random.normal(layer.ffn.gate.e_score_correction_bias.shape) * 0.1
    ).astype(mx.float32)
    layer.ffn_hc.fn = (mx.random.normal(layer.ffn_hc.fn.shape) * 0.05).astype(mx.float32)
    layer.ffn_hc.base = (mx.random.normal(layer.ffn_hc.base.shape) * 0.1).astype(mx.float32)
    layer.eval()
    mx.eval(layer.parameters())
    return layer


def _inputs(B: int, L: int, D: int, dtype):
    mx.random.seed(31 + B * 7 + L)
    x = (mx.random.normal((B, L, D)) * 0.5).astype(dtype)
    h = (mx.random.normal((B, L, 4, D)) * 0.5).astype(dtype)
    post = mx.random.normal((B, L, 4)).astype(mx.float32) * 0.2
    comb = mx.random.normal((B, L, 4, 4)).astype(mx.float32) * 0.2
    pre = mx.random.normal((B, L, 4)).astype(mx.float32) * 0.2
    mx.eval(x, h, post, comb, pre)
    return x, h, post, comb, pre


def _need_metal():
    if mx.default_device() != mx.gpu or not _real_apple_gpu():
        pytest.skip("Real Apple Metal GPU required for fused FFN-in kernel")


@pytest.mark.parametrize("B,L", [(1, 1), (1, 5), (1, 6), (2, 1), (2, 3)])
@pytest.mark.parametrize("dtype,tol", [(mx.bfloat16, 2.5e-2), (mx.float16, 5e-3)])
def test_ffn_in_fused_matches_separate_hc_and_router(B, L, dtype, tol):
    _need_metal()
    layer = _layer(dtype=dtype)
    x, h, post, comb, pre = _inputs(B, L, 256, dtype)
    assert ffn_in.ffn_in_fused_ok(layer, x, h, post, comb, pre)

    h_ref, (x_ref, pr_ref, po_ref, cb_ref) = layer.ffn_hc.fused_lag_expand(
        (x, h, post, comb), layer.ffn_norm.weight.astype(x.dtype), pre
    )
    inds_ref, scores_ref = layer.ffn.gate(x_ref)

    h_got, x_got, pr_got, po_got, cb_got, inds_got, scores_got = (
        ffn_in.run_ffn_in_fused(layer, x, h, post, comb, pre)
    )
    mx.eval(
        h_ref, x_ref, pr_ref, po_ref, cb_ref, inds_ref, scores_ref,
        h_got, x_got, pr_got, po_got, cb_got, inds_got, scores_got,
    )

    for ref, got, t in (
        (h_ref, h_got, tol),
        (x_ref, x_got, tol),
        (pr_ref, pr_got, 2e-3),
        (po_ref, po_got, 2e-3),
        (cb_ref, cb_got, 2e-3),
    ):
        err = float(
            np.abs(
                np.array(ref.astype(mx.float32)) - np.array(got.astype(mx.float32))
            ).max()
        )
        assert err < t, err

    # Router top-k sets and scores match closely.
    ir = np.array(inds_ref)
    ig = np.array(inds_got)
    sr = np.array(scores_ref.astype(mx.float32))
    sg = np.array(scores_got.astype(mx.float32))
    assert ir.shape == ig.shape
    for bi in range(B):
        for li in range(L):
            assert set(ir[bi, li].tolist()) == set(ig[bi, li].tolist())
            map_r = dict(zip(ir[bi, li].tolist(), sr[bi, li].tolist()))
            map_g = dict(zip(ig[bi, li].tolist(), sg[bi, li].tolist()))
            for k in map_r:
                assert abs(map_r[k] - map_g[k]) < 1e-2


def test_ffn_in_fused_direct_replay():
    _need_metal()
    import mlx_kquant as kq

    if not hasattr(kq, "fuse_graph"):
        pytest.skip("fuse_graph not available")
    layer = _layer(dtype=mx.bfloat16)
    ins0 = list(_inputs(1, 5, 256, mx.bfloat16))
    outs0 = list(ffn_in.run_ffn_in_fused(layer, *ins0))
    h = kq.fuse_graph(ins0, outs0, direct=True, level=2)
    old_lim = mx.set_cache_limit(0)
    prev_env = kq.env_cache(True)
    try:
        for step in range(4):
            ins = list(_inputs(1, 5, 256, mx.bfloat16))
            ins[0] = (ins[0] + mx.array(0.05 * step, dtype=mx.bfloat16)).astype(mx.bfloat16)
            mx.eval(*ins)
            got = kq.fused_call(h, ins)
            mx.eval(*got)
            ref = list(ffn_in.run_ffn_in_fused(layer, *ins))
            mx.eval(*ref)
            for g, r in zip(got, ref):
                assert mx.array_equal(g, r).item()
        assert kq.fused_direct_info(h)["state"] == "replay"
    finally:
        kq.env_cache(prev_env)
        mx.set_cache_limit(old_lim)
        kq.fuse_release(h)


def test_ffn_in_fused_guards(monkeypatch):
    """Every host guard on ffn_in_fused_ok declines cleanly."""
    layer = _layer(dtype=mx.bfloat16)
    x, h, post, comb, pre = _inputs(1, 2, 256, mx.bfloat16)
    on_gpu = mx.default_device() == mx.gpu and mx.metal.is_available()
    assert ffn_in.ffn_in_fused_ok(layer, x, h, post, comb, pre) is on_gpu

    monkeypatch.setenv("GMLX_DS41_FFN_IN_FUSED", "0")
    assert not ffn_in.ffn_in_fused_ok(layer, x, h, post, comb, pre)
    monkeypatch.delenv("GMLX_DS41_FFN_IN_FUSED", raising=False)

    monkeypatch.setenv("GMLX_DS41_HC_FUSED", "0")
    assert not ffn_in.ffn_in_fused_ok(layer, x, h, post, comb, pre)
    monkeypatch.delenv("GMLX_DS41_HC_FUSED", raising=False)

    monkeypatch.setenv("GMLX_V4_KQ_ROUTER", "0")
    assert not ffn_in.ffn_in_fused_ok(layer, x, h, post, comb, pre)
    monkeypatch.delenv("GMLX_V4_KQ_ROUTER", raising=False)

    # Image mask, training mode, and R > 6 decline.
    assert not ffn_in.ffn_in_fused_ok(
        layer, x, h, post, comb, pre, image_mask=mx.zeros((1, 2), dtype=mx.bool_)
    )
    layer.train()
    assert not ffn_in.ffn_in_fused_ok(layer, x, h, post, comb, pre)
    layer.eval()
    x7, h7, p7, c7, pr7 = _inputs(1, 7, 256, mx.bfloat16)
    assert not ffn_in.ffn_in_fused_ok(layer, x7, h7, p7, c7, pr7)

    # Dense FFN (no gate) declines without raising AttributeError.
    dense_layer = SimpleNamespace(
        training=False,
        ffn_hc=layer.ffn_hc,
        ffn_norm=layer.ffn_norm,
        ffn=nn.Linear(256, 256, bias=False),
    )
    assert not ffn_in.ffn_in_fused_ok(dense_layer, x, h, post, comb, pre)

    # Hash gate, non-sqrtsoftplus, LoRA gate, and expert controls decline.
    monkeypatch.setattr(layer.ffn.gate, "hash", True)
    assert not ffn_in.ffn_in_fused_ok(layer, x, h, post, comb, pre)
    monkeypatch.setattr(layer.ffn.gate, "hash", False)
    monkeypatch.setattr(layer.ffn.gate, "scoring_func", "sigmoid")
    assert not ffn_in.ffn_in_fused_ok(layer, x, h, post, comb, pre)
    monkeypatch.setattr(layer.ffn.gate, "scoring_func", "sqrtsoftplus")

    monkeypatch.setattr(layer.ffn.gate, "_kq_lora", object(), raising=False)
    assert not ffn_in.ffn_in_fused_ok(layer, x, h, post, comb, pre)
    monkeypatch.delattr(layer.ffn.gate, "_kq_lora")

    monkeypatch.setattr(layer.ffn, "_kq_expert_mass", 0.5, raising=False)
    assert not ffn_in.ffn_in_fused_ok(layer, x, h, post, comb, pre)
    monkeypatch.delattr(layer.ffn, "_kq_expert_mass")

    monkeypatch.setattr(layer.ffn.gate, "_kq_route_record", object(), raising=False)
    assert not ffn_in.ffn_in_fused_ok(layer, x, h, post, comb, pre)
    monkeypatch.delattr(layer.ffn.gate, "_kq_route_record")

    assert ffn_in.ffn_in_fused_ok(layer, x, h, post, comb, pre) is on_gpu


@pytest.mark.parametrize(
    "n_experts,norm_dtype,gate_dtype",
    [
        (32, mx.float32, mx.float32),
        (66, mx.bfloat16, mx.bfloat16),
    ],
)
def test_ffn_in_fused_expert_tail_and_mixed_dtypes(n_experts, norm_dtype, gate_dtype):
    """Covers KEXP=1 (E < 64), E % 4 != 0 tail (E=66), fp32 norm_w, and bf16
    gate.weight."""
    _need_metal()
    layer = _layer(
        dtype=mx.bfloat16,
        n_experts=n_experts,
        top_k=4,
        norm_dtype=norm_dtype,
        gate_dtype=gate_dtype,
    )
    x, h, post, comb, pre = _inputs(1, 3, 256, mx.bfloat16)
    assert ffn_in.ffn_in_fused_ok(layer, x, h, post, comb, pre)
    h_ref, (x_ref, pr_ref, po_ref, cb_ref) = layer.ffn_hc.fused_lag_expand(
        (x, h, post, comb), layer.ffn_norm.weight.astype(x.dtype), pre
    )
    inds_ref, scores_ref = layer.ffn.gate(x_ref)
    h_got, x_got, pr_got, po_got, cb_got, inds_got, scores_got = (
        ffn_in.run_ffn_in_fused(layer, x, h, post, comb, pre)
    )
    mx.eval(
        h_ref, x_ref, pr_ref, po_ref, cb_ref, inds_ref, scores_ref,
        h_got, x_got, pr_got, po_got, cb_got, inds_got, scores_got,
    )
    assert float(np.abs(np.array(x_ref.astype(mx.float32)) - np.array(x_got.astype(mx.float32))).max()) < 2.5e-2
    assert set(np.array(inds_ref)[0, 0].tolist()) == set(np.array(inds_got)[0, 0].tolist())
