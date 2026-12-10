#!/usr/bin/env python3
"""The b/a concat for the fused gated-delta decode step.

On k-quant files the z projection is quantized, so the zba merge can never
fire; b/a load as tiny plain bf16 Linears whose per-step matvecs fall onto
MLX's steel GEMM tile at batched decode (M>=2), costing ~70 us wall each
for ~1 MB of weights. `_gdn_try_cat_ba` concatenates them into one
[2*Hv, K] weight the decode body routes through the M-stationary head
kernel. The cat owns the rows and the original modules' weights become
row-slice views, so prefill and every stock path are untouched.
"""

from __future__ import annotations

import importlib
import os

import mlx.core as mx
import mlx.nn as nn
import pytest

from gmlx._vendor.mlx_lm.models.qwen3_5 import GatedDeltaNet

patches = importlib.import_module("gmlx.upstream.gdn_patches")


def _bare_gdn(dtype=mx.float32, hv=2, k=4):
    gdn = GatedDeltaNet.__new__(GatedDeltaNet)
    nn.Module.__init__(gdn)
    gdn.value_dim = hv * 4
    gdn.num_v_heads = hv
    gdn.in_proj_z = nn.Linear(k, hv * 4, bias=False)
    gdn.in_proj_b = nn.Linear(k, hv, bias=False)
    gdn.in_proj_a = nn.Linear(k, hv, bias=False)
    if dtype != mx.float32:
        gdn.in_proj_b.weight = gdn.in_proj_b.weight.astype(dtype)
        gdn.in_proj_a.weight = gdn.in_proj_a.weight.astype(dtype)
    return gdn


def test_cat_content_and_views():
    gdn = _bare_gdn()
    wb, wa = gdn.in_proj_b.weight, gdn.in_proj_a.weight
    assert patches._gdn_try_cat_ba(gdn)
    expect = mx.concatenate([wb, wa], axis=0)
    assert mx.array_equal(gdn._gdn_ba_weight, expect)
    # originals stay usable as row-slice views (stock paths untouched)
    assert mx.array_equal(gdn.in_proj_b.weight, wb)
    assert mx.array_equal(gdn.in_proj_a.weight, wa)


def test_cat_refuses_after_zba_merge():
    """A merged instance's b/a weights are already views into the zba
    weight; a second concat would duplicate rows."""
    gdn = _bare_gdn()
    assert patches._gdn_try_merge_zba(gdn)
    assert not patches._gdn_try_cat_ba(gdn)
    assert getattr(gdn, "_gdn_ba_weight", None) is None


def test_cat_refusals():
    gdn = _bare_gdn()
    gdn.in_proj_b = nn.Linear(4, 2, bias=True)
    assert not patches._gdn_try_cat_ba(gdn)  # bias

    gdn = _bare_gdn()
    gdn.in_proj_a.weight = gdn.in_proj_a.weight.astype(mx.bfloat16)
    assert not patches._gdn_try_cat_ba(gdn)  # dtype mismatch

    gdn = _bare_gdn()
    gdn.in_proj_b = nn.Linear(4, 3, bias=False)
    assert not patches._gdn_try_cat_ba(gdn)  # rows != num_v_heads

    class _Quantish(nn.Module):
        def __init__(self):
            super().__init__()
            self.weight = mx.zeros((2, 4))

    gdn = _bare_gdn()
    gdn.in_proj_b = _Quantish()
    assert not patches._gdn_try_cat_ba(gdn)  # not a plain nn.Linear


def test_cat_default_on_and_kill_switch(monkeypatch):
    if patches._gdn_fused_decode_kernel is None:
        pytest.skip("fused gdn decode kernel unavailable")
    saved_call = GatedDeltaNet.__call__
    saved_installed = patches._FUSED_DECODE_PATCH.installed
    saved_stock = patches._FUSED_DECODE_PATCH.stock
    catted = []
    monkeypatch.setattr(
        patches, "_gdn_try_cat_ba", lambda m: bool(catted.append(m)))
    gdn = GatedDeltaNet.__new__(GatedDeltaNet)

    class _One:
        def modules(self):
            return [gdn]

    try:
        monkeypatch.delenv("GMLX_GDN_ZBA", raising=False)
        monkeypatch.setenv("GMLX_GDN_BA_CAT", "0")
        patches._patch_gated_delta_fused_decode(_One())
        assert not catted  # kill switch
        monkeypatch.delenv("GMLX_GDN_BA_CAT", raising=False)
        patches._patch_gated_delta_fused_decode(_One())
        assert len(catted) == 1  # default on
    finally:
        GatedDeltaNet.__call__ = saved_call
        patches._FUSED_DECODE_PATCH.installed = saved_installed
        patches._FUSED_DECODE_PATCH.stock = saved_stock


def test_zba_merge_wins_over_cat(monkeypatch):
    """Per instance the two are exclusive: with the merge opted in, the cat
    branch must not run (its rows are inside the merged weight)."""
    if patches._gdn_fused_decode_kernel is None:
        pytest.skip("fused gdn decode kernel unavailable")
    saved_call = GatedDeltaNet.__call__
    saved_installed = patches._FUSED_DECODE_PATCH.installed
    saved_stock = patches._FUSED_DECODE_PATCH.stock
    calls = []
    monkeypatch.setattr(
        patches, "_gdn_try_merge_zba",
        lambda m: (calls.append("zba"), True)[1])
    monkeypatch.setattr(
        patches, "_gdn_try_cat_ba",
        lambda m: (calls.append("ba"), True)[1])
    gdn = GatedDeltaNet.__new__(GatedDeltaNet)

    class _One:
        def modules(self):
            return [gdn]

    try:
        monkeypatch.setenv("GMLX_GDN_ZBA", "1")
        monkeypatch.delenv("GMLX_GDN_BA_CAT", raising=False)
        patches._patch_gated_delta_fused_decode(_One())
        assert calls == ["zba"]
    finally:
        GatedDeltaNet.__call__ = saved_call
        patches._FUSED_DECODE_PATCH.installed = saved_installed
        patches._FUSED_DECODE_PATCH.stock = saved_stock


def test_verify_patcher_cats_vlm_instances(monkeypatch):
    from gmlx.models.qwen35.language import Qwen3_5GatedDeltaNet

    if patches._gdn_fused_verify_kernel is None:
        pytest.skip("fused gdn verify kernel unavailable")
    saved_call = Qwen3_5GatedDeltaNet.__call__
    saved_installed = patches._FUSED_VERIFY_PATCH.installed
    saved_stock = patches._FUSED_VERIFY_PATCH.stock
    catted = []
    monkeypatch.setattr(
        patches, "_gdn_try_cat_ba", lambda m: bool(catted.append(m)))
    gdn = Qwen3_5GatedDeltaNet.__new__(Qwen3_5GatedDeltaNet)

    class _One:
        def modules(self):
            return [gdn]

    try:
        monkeypatch.delenv("GMLX_GDN_BA_CAT", raising=False)
        patches._patch_gated_delta_fused_verify(_One())
        assert len(catted) == 1
        monkeypatch.setenv("GMLX_GDN_BA_CAT", "0")
        catted.clear()
        patches._patch_gated_delta_fused_verify(_One())
        assert not catted
    finally:
        Qwen3_5GatedDeltaNet.__call__ = saved_call
        patches._FUSED_VERIFY_PATCH.installed = saved_installed
        patches._FUSED_VERIFY_PATCH.stock = saved_stock


@pytest.mark.skipif(bool(os.environ.get("KQUANT_FORCE_CPU")),
                    reason="_f16_head_gemv is a Metal kernel")
@pytest.mark.parametrize("m", [2, 4, 8])
def test_head_gemv_route_parity(m):
    """The decode-body route: cat weight through _f16_head_gemv must match
    the two separate linears (f32-accum on both sides; bf16 storage)."""
    if patches._F16_HEAD_GEMV is None:
        pytest.skip("f16 head gemv kernel unavailable")
    k, hv = 256, 4
    gdn = _bare_gdn(dtype=mx.bfloat16, hv=hv, k=k)
    assert patches._gdn_try_cat_ba(gdn)
    x = mx.random.normal((m, 1, k)).astype(mx.bfloat16)
    got = patches._f16_head_gemv(
        x.reshape(1, m, k), gdn._gdn_ba_weight).reshape(m, 1, 2 * hv)
    b_ref = gdn.in_proj_b(x)
    a_ref = gdn.in_proj_a(x)
    ref = mx.concatenate([b_ref, a_ref], axis=-1)
    assert mx.allclose(got.astype(mx.float32), ref.astype(mx.float32),
                       atol=1e-2, rtol=1e-2)


def test_cat_matmul_fallback_parity():
    """The M>8 (or no-kernel) fallback: inputs @ cat.T equals the separate
    projections exactly up to matmul accumulation order."""
    gdn = _bare_gdn(dtype=mx.bfloat16, hv=4, k=256)
    assert patches._gdn_try_cat_ba(gdn)
    x = mx.random.normal((16, 1, 256)).astype(mx.bfloat16)
    got = x @ gdn._gdn_ba_weight.T
    ref = mx.concatenate([gdn.in_proj_b(x), gdn.in_proj_a(x)], axis=-1)
    assert mx.allclose(got.astype(mx.float32), ref.astype(mx.float32),
                       atol=1e-2, rtol=1e-2)


def _adapted_gdn(leaves, merge_zba=False):
    """A one-layer tree whose GatedDeltaNet was armed at load, then took a
    GGUF adapter on ``leaves``."""
    from gmlx._vendor.mlx_lm.models.qwen3_5 import TextModelArgs

    from gmlx.load.adapter import LoraAdapter, LoraModule
    from gmlx.load.modules import install_lora_adapter

    args = TextModelArgs(
        model_type="qwen3_5", hidden_size=64, intermediate_size=128,
        num_hidden_layers=1, num_attention_heads=2, num_key_value_heads=1,
        rms_norm_eps=1e-6, vocab_size=32, linear_num_value_heads=2,
        linear_num_key_heads=2, linear_key_head_dim=32,
        linear_value_head_dim=32, linear_conv_kernel_dim=4,
        full_attention_interval=4, head_dim=32, rope_theta=1e4,
        max_position_embeddings=128)

    class Root(nn.Module):
        def __init__(self):
            super().__init__()
            self.layers = [nn.Module()]
            self.layers[0].linear_attn = GatedDeltaNet(args)

    mx.random.seed(0)
    root = Root()
    gdn = root.layers[0].linear_attn
    mx.eval(root.parameters())
    object.__setattr__(gdn, "_test_root", root)
    if merge_zba is None:
        return gdn
    if merge_zba:
        assert patches._gdn_try_merge_zba(gdn)
    else:
        assert patches._gdn_try_cat_ba(gdn)
    r = 4
    modules = {}
    for leaf in leaves:
        path = f"layers.0.linear_attn.{leaf}"
        out = getattr(gdn, leaf).weight.shape[0]
        modules[path] = LoraModule(
            path, mx.random.normal((r, 64)) * 0.5,
            mx.random.normal((out, r)) * 0.5, r, 1.0)
    install_lora_adapter(root, LoraAdapter(alpha=float(r), arch="qwen35",
                                           modules=modules))
    return gdn


def _record_decode_kernel(monkeypatch, split):
    """Recorders in place of both decode kernels, the body held to the
    joined window or the split one; returns the dict a call fills with the
    kernel's a, b and z inputs."""
    seen = {}
    off = 1 if split else 0  # the split form takes conv_state and qkv

    def kernel(inputs, template, grid, threadgroup, output_shapes, output_dtypes):
        seen["a"], seen["b"], seen["z"] = (
            inputs[2 + off], inputs[3 + off], inputs[7 + off])
        return [mx.zeros(s, d) for s, d in zip(output_shapes, output_dtypes, strict=True)]

    monkeypatch.setattr(patches, "_gdn_fused_decode_kernel", kernel)
    monkeypatch.setattr(patches, "_gdn_split_decode_kernels", (kernel, kernel))
    monkeypatch.setattr(patches, "_gdn_split_conv_on", lambda: split)
    return seen


@pytest.mark.parametrize("split", [False, True])
@pytest.mark.parametrize("merge_zba,leaves", [
    (False, ("in_proj_b",)),
    (False, ("in_proj_a",)),
    (True, ("in_proj_z",)),
    (True, ("in_proj_b", "in_proj_a")),
])
def test_an_adapter_on_z_b_or_a_reaches_the_fused_decode(
        monkeypatch, merge_zba, leaves, split):
    """The cat and the merge are built at load. An adapter installed later
    on one of their members clears them, so decode calls the wrapper."""
    from gmlx._vendor.mlx_lm.models.cache import ArraysCache

    gdn = _adapted_gdn(leaves, merge_zba=merge_zba)
    assert getattr(gdn, "_gdn_ba_weight", None) is None
    assert getattr(gdn, "_gdn_zba_weight", None) is None
    seen = _record_decode_kernel(monkeypatch, split)
    x = mx.random.normal((1, 1, 64))
    cache = ArraysCache(size=2)
    cache[0] = mx.zeros((1, 3, gdn.conv_dim))
    cache[1] = mx.zeros((1, 2, 32, 32))
    patches._gdn_fused_decode_body(gdn, x, cache)
    assert mx.allclose(seen["b"], gdn.in_proj_b(x).reshape(seen["b"].shape))
    assert mx.allclose(seen["a"], gdn.in_proj_a(x).reshape(seen["a"].shape))
    assert mx.allclose(seen["z"], gdn.in_proj_z(x).reshape(seen["z"].shape))


def test_an_adapter_elsewhere_keeps_the_cat():
    gdn = _adapted_gdn(("in_proj_qkv",))
    assert getattr(gdn, "_gdn_ba_weight", None) is not None


def test_the_fused_verify_calls_adapted_b_a_and_out(monkeypatch):
    """The verify body reads each projection's weight for the head GEMV. A
    wrapper has none, so it is called instead."""
    gdn = _adapted_gdn(("in_proj_b", "in_proj_a", "out_proj"))
    seen = {}

    def kernel(inputs, template, grid, threadgroup, output_shapes, output_dtypes):
        seen["ba"] = inputs[2]
        return [mx.zeros(s, d) for s, d in zip(output_shapes, output_dtypes)]

    monkeypatch.setattr(patches, "_gdn_fused_verify_kernel", kernel)
    monkeypatch.setattr(patches, "_F16_HEAD_GEMV", object())
    monkeypatch.setattr(patches, "_f16_head_gemv", lambda x, w: x @ w.T)
    x = mx.random.normal((1, 3, 64))
    out = patches._gdn_fused_verify_body(gdn, x, None, None, [])
    want = mx.concatenate([gdn.in_proj_b(x), gdn.in_proj_a(x)], axis=-1)
    assert mx.allclose(seen["ba"], want)
    assert mx.allclose(out, gdn.out_proj(mx.zeros((1, 3, gdn.value_dim))))


def _kq_linear(rows, k, seed):
    import mlx_kquant as kq
    from mlx_kquant.nn import KQuantLinear

    mx.random.seed(seed)
    lin = KQuantLinear(k, rows, bias=False, codec="q4_0")
    lin.weight = kq.quantize(mx.random.normal((rows, k)) * 0.1, "q4_0")[0]
    return lin


def _kq_ba_gdn(k=64, hv=2):
    """The real-tree GatedDeltaNet with b and a stored in q4_0, as the
    Qwen3.6/3.8 GGUFs store ssm_beta and ssm_alpha."""
    gdn = _adapted_gdn((), merge_zba=None)
    gdn.in_proj_b = _kq_linear(hv, k, 1)
    gdn.in_proj_a = _kq_linear(hv, k, 2)
    return gdn


def _count_kq_calls(monkeypatch):
    from mlx_kquant.nn import KQuantLinear

    calls = []
    stock = KQuantLinear.__call__

    def counted(self, x, lora=None):
        calls.append(self.weight.shape[0])
        return stock(self, x, lora)

    monkeypatch.setattr(KQuantLinear, "__call__", counted)
    return calls


@pytest.mark.parametrize("m", [1, 6])
def test_a_kquant_b_a_pair_cats_bit_exact(m):
    gdn = _kq_ba_gdn()
    x = mx.random.normal((1, m, 64)).astype(mx.bfloat16)
    want = mx.concatenate([gdn.in_proj_b(x), gdn.in_proj_a(x)], axis=-1)
    assert patches._gdn_try_cat_ba(gdn)
    assert getattr(gdn, "_gdn_ba_weight", None) is None
    cat = patches._gdn_ba_kq(gdn)
    assert cat is not None
    assert mx.array_equal(cat(x), want)
    # b and a still serve their own rows, as views of the cat
    assert mx.array_equal(
        mx.concatenate([gdn.in_proj_b(x), gdn.in_proj_a(x)], axis=-1), want)
    assert not patches._gdn_try_cat_ba(gdn)  # already cat


def test_kquant_cat_refusals():
    gdn = _kq_ba_gdn()
    gdn.in_proj_a = _kq_linear(3, 64, 2)
    assert not patches._gdn_try_cat_ba(gdn)  # rows != num_v_heads
    gdn = _kq_ba_gdn()
    gdn.in_proj_a = nn.Linear(64, 2, bias=False)
    assert not patches._gdn_try_cat_ba(gdn)  # mixed kinds
    gdn = _kq_ba_gdn()
    gdn.in_proj_a.kquant_type = "q8_0"
    assert not patches._gdn_try_cat_ba(gdn)  # codec mismatch


@pytest.mark.parametrize("split", [False, True])
def test_the_decode_body_runs_one_kquant_matmul_for_b_and_a(monkeypatch, split):
    from gmlx._vendor.mlx_lm.models.cache import ArraysCache

    gdn = _kq_ba_gdn()
    x = mx.random.normal((1, 1, 64))
    want_b, want_a = gdn.in_proj_b(x), gdn.in_proj_a(x)
    assert patches._gdn_try_cat_ba(gdn)
    seen = _record_decode_kernel(monkeypatch, split)
    calls = _count_kq_calls(monkeypatch)
    cache = ArraysCache(size=2)
    cache[0] = mx.zeros((1, 3, gdn.conv_dim))
    cache[1] = mx.zeros((1, 2, 32, 32))
    patches._gdn_fused_decode_body(gdn, x, cache)
    assert calls == [4]
    assert mx.array_equal(seen["b"], want_b.reshape(seen["b"].shape))
    assert mx.array_equal(seen["a"], want_a.reshape(seen["a"].shape))


def test_the_fused_verify_runs_one_kquant_matmul_for_b_and_a(monkeypatch):
    gdn = _kq_ba_gdn()
    x = mx.random.normal((1, 3, 64))
    want = mx.concatenate([gdn.in_proj_b(x), gdn.in_proj_a(x)], axis=-1)
    assert patches._gdn_try_cat_ba(gdn)
    seen = {}

    def kernel(inputs, template, grid, threadgroup, output_shapes, output_dtypes):
        seen["ba"] = inputs[2]
        return [mx.zeros(s, d) for s, d in zip(output_shapes, output_dtypes)]

    monkeypatch.setattr(patches, "_gdn_fused_verify_kernel", kernel)
    calls = _count_kq_calls(monkeypatch)
    patches._gdn_fused_verify_body(gdn, x, None, None, [])
    assert calls == [4]
    assert mx.array_equal(seen["ba"], want)


def test_an_adapter_on_a_kquant_b_clears_its_cat():
    from gmlx.load.adapter import LoraAdapter, LoraModule
    from gmlx.load.modules import install_lora_adapter

    gdn = _kq_ba_gdn()
    assert patches._gdn_try_cat_ba(gdn)
    root = gdn._test_root
    install_lora_adapter(root, LoraAdapter(alpha=4.0, arch="qwen35", modules={
        "layers.0.linear_attn.in_proj_b": LoraModule(
            "layers.0.linear_attn.in_proj_b", mx.random.normal((4, 64)),
            mx.random.normal((2, 4)), 4, 1.0)}))
    assert getattr(gdn, "_gdn_ba_kq", None) is None
    assert patches._gdn_ba_kq(gdn) is None


def _kq_inputs(monkeypatch):
    """The activations the k-quant linears are called on."""
    from mlx_kquant.nn import KQuantLinear

    seen = []
    stock = KQuantLinear.__call__

    def recorded(self, x, lora=None):
        seen.append(x)
        return stock(self, x, lora)

    monkeypatch.setattr(KQuantLinear, "__call__", recorded)
    return seen


def _decode_ba(gdn, x, seen, **kw):
    from gmlx._vendor.mlx_lm.models.cache import ArraysCache

    cache = ArraysCache(size=2)
    cache[0] = mx.zeros((1, 3, gdn.conv_dim))
    cache[1] = mx.zeros((1, 2, 32, 32))
    patches._gdn_fused_decode_body(gdn, x, cache, **kw)
    return seen["b"], seen["a"]


@pytest.mark.parametrize("split", [False, True])
def test_the_decode_body_reads_b_and_a_from_a_served_16_bit_row(
        monkeypatch, split):
    """``x16``, the float32 row cast to bfloat16 by the kernel that wrote
    it, stands for the row at the k-quant b and a rows: same b and a,
    and the cast the matmul would add is gone."""
    gdn = _kq_ba_gdn()
    assert patches._gdn_try_cat_ba(gdn)
    x = mx.random.normal((1, 1, 64))
    x16 = x.astype(mx.bfloat16)
    seen = _record_decode_kernel(monkeypatch, split)
    inputs = _kq_inputs(monkeypatch)
    want = _decode_ba(gdn, x, seen)
    assert inputs[-1] is x
    got = _decode_ba(gdn, x, seen, x16=x16)
    assert inputs[-1] is x16
    assert all(mx.array_equal(g, w).item() and g.dtype == w.dtype
               for g, w in zip(got, want))
    # The rows read x16: another row gives another b.
    other = _decode_ba(gdn, x, seen, x16=(2.0 * x).astype(mx.bfloat16))
    assert not mx.array_equal(other[0], want[0]).item()


@pytest.mark.parametrize("why", ["float16", "shape", "half_inputs", "float32"])
def test_the_decode_body_keeps_its_inputs_for_a_row_x16_does_not_stand_for(
        monkeypatch, why):
    gdn = _kq_ba_gdn()
    assert patches._gdn_try_cat_ba(gdn)
    x = mx.random.normal((1, 1, 64))
    x16 = x.astype(mx.bfloat16)
    if why == "float16":
        x16 = x.astype(mx.float16)
    elif why == "shape":
        x16 = x16[..., :32]
    elif why == "half_inputs":
        x = x.astype(mx.float16)
    elif why == "float32":
        x16 = x * 2.0
    seen = _record_decode_kernel(monkeypatch, False)
    inputs = _kq_inputs(monkeypatch)
    want = _decode_ba(gdn, x, seen)
    got = _decode_ba(gdn, x, seen, x16=x16)
    assert inputs[-1] is x
    assert all(mx.array_equal(g, w).item() for g, w in zip(got, want))
