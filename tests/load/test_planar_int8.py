"""Unit tests for Planar INT8 GGUF preflight, layout split, modules, and MoE fusion."""

from __future__ import annotations

import os

import mlx.core as mx
import mlx.nn as nn
import numpy as np
import pytest

import mlx_kquant as kq
from gmlx._vendor.mlx_lm.models.switch_layers import SwitchGLU
from gmlx.load.gguf_layout import split_shared_input, take_joined_rows
from gmlx.load.modules import install_fused_moe_glu, install_kquant_modules
from gmlx.load.planar_int8 import (
    PLANAR_INT8_CODEC,
    KQuantInt8Embedding,
    KQuantInt8Linear,
    view_int8_rows,
)
from gmlx.load.preflight import preflight
from gmlx.load.wire import load_gguf_wire_bytes, remap_arrays

pytestmark = pytest.mark.skipif(
    not hasattr(kq, "planar_int8_matmul"),
    reason="requires mlx-kquant with planar_int8_* ops",
)


def _quant_np(rng, shape, group_size=0):
    w_f = rng.standard_normal(shape).astype(np.float32) * 0.08
    k = shape[-1]
    lead = shape[:-1]
    if group_size == 0:
        m = np.max(np.abs(w_f), axis=-1)
        sc = np.where(m > 0, np.maximum(m / 127.0, np.finfo(np.float32).tiny), 1.0 / 127.0).astype(np.float32)
        q = np.clip(np.rint(w_f / sc[..., None]), -127.0, 127.0).astype(np.int8)
        return mx.array(q), mx.array(sc), q.astype(np.float32) * sc[..., None]
    g = k // group_size
    wr = w_f.reshape(*lead, g, group_size)
    m = np.max(np.abs(wr), axis=-1)
    sc = np.where(m > 0, np.maximum(m / 127.0, np.finfo(np.float32).tiny), 1.0 / 127.0).astype(np.float16)
    sc_f = sc.astype(np.float32)
    q = np.clip(np.rint(wr / sc_f[..., None]), -127.0, 127.0).astype(np.int8)
    deq = (q.astype(np.float32) * sc_f[..., None]).reshape(shape)
    return mx.array(q.reshape(shape)), mx.array(sc), deq


def _rel(got: mx.array, ref: np.ndarray) -> float:
    g = np.array(got.astype(mx.float32), dtype=np.float32)
    return float(np.linalg.norm(g - ref) / (np.linalg.norm(ref) + 1e-6))


@pytest.mark.parametrize("group_size", [0, 128])
def test_planar_int8_linear_and_embedding(group_size):
    rng = np.random.default_rng(11 + group_size)
    w, qs, w_ref = _quant_np(rng, (64, 256), group_size)
    lin = KQuantInt8Linear(256, 64, bias=True, qscale_shape=tuple(qs.shape), qscale_dtype=qs.dtype)
    lin.weight = w
    lin.qscale = qs
    bias_np = rng.standard_normal((64,)).astype(np.float32) * 0.05
    lin.bias = mx.array(bias_np).astype(mx.bfloat16)
    mx.eval(lin.parameters())

    # bf16 decode + prefill + f32 promotion to bf16 (mirroring KQuantLinear).
    for m, dt in [(1, mx.bfloat16), (4, mx.float32), (32, mx.bfloat16)]:
        x = mx.array(rng.standard_normal((m, 256)).astype(np.float32)).astype(dt)
        mx.eval(x)
        y = lin(x)
        mx.eval(y)
        assert y.dtype == (mx.bfloat16 if dt == mx.float32 else dt)
        ref = np.array(x.astype(mx.float32)) @ w_ref.T + bias_np
        assert _rel(y, ref) < 3e-2

    emb = KQuantInt8Embedding(64, 256, qscale_shape=tuple(qs.shape), qscale_dtype=qs.dtype)
    emb.weight = w
    emb.qscale = qs
    ids = mx.array([0, 7, 63], dtype=mx.int32)
    out_e = emb(ids)
    mx.eval(out_e)
    assert _rel(out_e, w_ref[[0, 7, 63]]) < 2e-2
    # 0D scalar, empty, and 2D [B, T] indices.
    out_0d = emb(mx.array(7, dtype=mx.int32))
    out_2d = emb(mx.array([[0, 7], [63, 1]], dtype=mx.int32))
    out_empty = emb(mx.zeros((2, 0), dtype=mx.int32))
    mx.eval(out_0d, out_2d, out_empty)
    assert out_0d.shape == (256,)
    assert _rel(out_0d, w_ref[7]) < 2e-2
    assert out_2d.shape == (2, 2, 256)
    assert _rel(out_2d, w_ref[[[0, 7], [63, 1]]]) < 2e-2
    assert out_empty.shape == (2, 0, 256)
    x_e = mx.array(rng.standard_normal((3, 256)).astype(np.float32)).astype(mx.bfloat16)
    out_l = emb.as_linear(x_e)
    mx.eval(out_l)
    assert _rel(out_l, np.array(x_e.astype(mx.float32)) @ w_ref.T) < 2e-2


@pytest.mark.parametrize("group_size", [0, 128])
def test_planar_int8_moe_block_fusion_decode_and_prefill(group_size):
    rng = np.random.default_rng(22 + group_size)
    e, d_hid, d_int, top_k = 8, 256, 128, 2

    class _Shared(nn.Module):
        def __init__(self):
            super().__init__()
            self.gate_proj = nn.Linear(d_hid, d_int, bias=False)
            self.up_proj = nn.Linear(d_hid, d_int, bias=False)
            self.down_proj = nn.Linear(d_int, d_hid, bias=False)

        def __call__(self, x):
            return self.down_proj(nn.silu(self.gate_proj(x)) * self.up_proj(x))

    class _MoeBlock(nn.Module):
        def __init__(self):
            super().__init__()
            self.top_k = top_k
            self.norm_topk_prob = True
            self.gate = nn.Linear(d_hid, e, bias=False)
            self.switch_mlp = SwitchGLU(d_hid, d_int, e)
            self.shared_expert = _Shared()
            self.shared_expert_gate = nn.Linear(d_hid, 1, bias=False)

        def __call__(self, x):
            gates = mx.softmax(self.gate(x), axis=-1, precise=True)
            inds = mx.argpartition(gates, kth=-self.top_k, axis=-1)[..., -self.top_k :]
            scores = mx.take_along_axis(gates, inds, axis=-1)
            scores = scores / mx.sum(scores, axis=-1, keepdims=True)
            y = self.switch_mlp(x, inds)
            y = (y * scores[..., None]).sum(axis=-2)
            sh = mx.sigmoid(self.shared_expert_gate(x)) * self.shared_expert(x)
            return y + sh

    blk = _MoeBlock()
    meta = {
        "switch_mlp.gate_proj.weight": PLANAR_INT8_CODEC,
        "switch_mlp.up_proj.weight": PLANAR_INT8_CODEC,
        "switch_mlp.down_proj.weight": PLANAR_INT8_CODEC,
        "shared_expert.gate_proj.weight": PLANAR_INT8_CODEC,
        "shared_expert.up_proj.weight": PLANAR_INT8_CODEC,
        "shared_expert.down_proj.weight": PLANAR_INT8_CODEC,
    }
    wg, sg, wg_ref = _quant_np(rng, (e, d_int, d_hid), group_size)
    wu, su, wu_ref = _quant_np(rng, (e, d_int, d_hid), group_size)
    wd, sd, wd_ref = _quant_np(rng, (e, d_hid, d_int), group_size)
    swg, ssg, swg_ref = _quant_np(rng, (d_int, d_hid), group_size)
    swu, ssu, swu_ref = _quant_np(rng, (d_int, d_hid), group_size)
    swd, ssd, swd_ref = _quant_np(rng, (d_hid, d_int), group_size)
    weights = {
        "switch_mlp.gate_proj.weight": wg,
        "switch_mlp.gate_proj.qscale": sg,
        "switch_mlp.up_proj.weight": wu,
        "switch_mlp.up_proj.qscale": su,
        "switch_mlp.down_proj.weight": wd,
        "switch_mlp.down_proj.qscale": sd,
        "shared_expert.gate_proj.weight": swg,
        "shared_expert.gate_proj.qscale": ssg,
        "shared_expert.up_proj.weight": swu,
        "shared_expert.up_proj.qscale": ssu,
        "shared_expert.down_proj.weight": swd,
        "shared_expert.down_proj.qscale": ssd,
        "gate.weight": mx.array(rng.standard_normal((e, d_hid)).astype(np.float32) * 0.1),
        "shared_expert_gate.weight": mx.array(rng.standard_normal((1, d_hid)).astype(np.float32) * 0.1),
    }
    assert install_kquant_modules(blk, meta, hf_weights=weights) == 6
    blk.load_weights(list(weights.items()), strict=True)
    blk.eval()
    assert install_fused_moe_glu(blk) == 1
    # Second call must be idempotent and not stack another subclass.
    cls_after_first = type(blk)
    assert install_fused_moe_glu(blk) == 0
    assert type(blk) is cls_after_first

    # Reference float32 block with exact dequantized weights (runs on both GPU and CPU).
    ref_blk = _MoeBlock()
    ref_blk.gate.weight = weights["gate.weight"]
    ref_blk.shared_expert_gate.weight = weights["shared_expert_gate.weight"]
    ref_blk.switch_mlp.gate_proj.weight = mx.array(wg_ref, dtype=mx.float32)
    ref_blk.switch_mlp.up_proj.weight = mx.array(wu_ref, dtype=mx.float32)
    ref_blk.switch_mlp.down_proj.weight = mx.array(wd_ref, dtype=mx.float32)
    ref_blk.shared_expert.gate_proj.weight = mx.array(swg_ref, dtype=mx.float32)
    ref_blk.shared_expert.up_proj.weight = mx.array(swu_ref, dtype=mx.float32)
    ref_blk.shared_expert.down_proj.weight = mx.array(swd_ref, dtype=mx.float32)
    ref_blk.eval()

    for b, t in [(1, 1), (4, 1), (8, 1), (1, 40)]:
        x = mx.array(rng.standard_normal((b, t, d_hid)).astype(np.float32) * 0.5).astype(mx.bfloat16)
        mx.eval(x)
        got = blk(x)
        ref = ref_blk(x.astype(mx.float32))
        mx.eval(got, ref)
        assert got.shape == (b, t, d_hid)
        assert _rel(got, np.array(ref.astype(mx.float32))) < 3.5e-2, f"failed b={b} t={t}"


@pytest.mark.parametrize("group_size", [0, 128])
def test_split_shared_input_and_view_int8_rows(group_size):
    rng = np.random.default_rng(33 + group_size)
    w, qs, w_ref = _quant_np(rng, (96, 128), group_size)
    arrays = {
        "blk.0.attn_qkv_gate.weight": w,
        "blk.0.attn_qkv_gate.qscale": qs,
    }
    kq_meta = {"blk.0.attn_qkv_gate.weight": PLANAR_INT8_CODEC}
    meta = {"qwen4exp.ssm.inner_size": 32}
    qs_gguf_shape = [96] if group_size == 0 else [128 // group_size, 96]
    shapes = {
        "blk.0.attn_qkv_gate.weight": [128, 96],
        "blk.0.attn_qkv_gate.qscale": qs_gguf_shape,
    }
    assert split_shared_input(arrays, kq_meta, meta, shapes, "qwen4exp") == 1
    assert arrays["blk.0.attn_qkv.weight"].shape == (64, 128)
    assert arrays["blk.0.attn_gate.weight"].shape == (32, 128)
    want_qkv_qs = (64,) if group_size == 0 else (64, 128 // group_size)
    want_z_qs = (32,) if group_size == 0 else (32, 128 // group_size)
    assert arrays["blk.0.attn_qkv.qscale"].shape == want_qkv_qs
    assert arrays["blk.0.attn_gate.qscale"].shape == want_z_qs
    assert kq_meta["blk.0.attn_qkv.weight"] == PLANAR_INT8_CODEC
    assert kq_meta["blk.0.attn_gate.weight"] == PLANAR_INT8_CODEC

    m_qkv = KQuantInt8Linear(128, 64, qscale_shape=want_qkv_qs, qscale_dtype=qs.dtype)
    m_qkv.weight = arrays["blk.0.attn_qkv.weight"]
    m_qkv.qscale = arrays["blk.0.attn_qkv.qscale"]
    m_z = KQuantInt8Linear(128, 32, qscale_shape=want_z_qs, qscale_dtype=qs.dtype)
    m_z.weight = arrays["blk.0.attn_gate.weight"]
    m_z.qscale = arrays["blk.0.attn_gate.qscale"]

    joined_w = take_joined_rows(m_qkv.weight, m_z.weight)
    joined_qs = take_joined_rows(m_qkv.qscale, m_z.qscale)
    assert joined_w is w and joined_qs is qs
    fused = view_int8_rows((m_qkv, m_z), joined_w, joined_qs)
    assert isinstance(fused, KQuantInt8Linear)
    x = mx.array(rng.standard_normal((4, 128)).astype(np.float32)).astype(mx.bfloat16)
    y = fused(x)
    mx.eval(y)
    assert _rel(y, np.array(x.astype(mx.float32)) @ w_ref.T) < 2e-2


def test_preflight_and_wire_load_planar_int8_gguf(tmp_path):
    gguf = pytest.importorskip("gguf")
    rng = np.random.default_rng(44)

    # Valid planar INT8 GGUF.
    good = tmp_path / "good.gguf"
    w = gguf.GGUFWriter(str(good), "qwen4exp")
    w.add_custom_alignment(64)
    w.add_uint32("quantization.int8.version", 1)
    w.add_string("quantization.int8.layout", "planar")
    w.add_uint32("quantization.int8.group_size", 0)
    w.add_bool("quantization.int8.symmetric", True)
    q_np = rng.integers(-127, 128, size=(64, 128), dtype=np.int8)
    s_np = rng.uniform(0.01, 0.05, size=(64,)).astype(np.float32)
    w.add_tensor("blk.0.attn_q.weight", q_np, raw_dtype=gguf.GGMLQuantizationType.I8)
    w.add_tensor("blk.0.attn_q.qscale", s_np, raw_dtype=gguf.GGMLQuantizationType.F32)
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()

    pf = preflight(str(good))
    assert pf.codec_histogram == {"I8": 1, "F32": 1}
    arrays, kq_meta, arch, _, _ = load_gguf_wire_bytes(str(good), zero_copy=True)
    assert arch == "qwen4exp"
    assert kq_meta["blk.0.attn_q.weight"] == PLANAR_INT8_CODEC
    hf_w, hf_meta, _ = remap_arrays(arrays, kq_meta, arch)
    assert hf_meta["model.layers.0.self_attn.q_proj.weight"] == PLANAR_INT8_CODEC
    assert "model.layers.0.self_attn.q_proj.qscale" in hf_w

    # Missing .qscale must fail preflight loudly.
    bad = tmp_path / "bad.gguf"
    w2 = gguf.GGUFWriter(str(bad), "qwen4exp")
    w2.add_uint32("quantization.int8.version", 1)
    w2.add_string("quantization.int8.layout", "planar")
    w2.add_tensor("blk.0.attn_q.weight", q_np, raw_dtype=gguf.GGMLQuantizationType.I8)
    w2.write_header_to_file()
    w2.write_kv_data_to_file()
    w2.write_tensors_to_file()
    w2.close()
    with pytest.raises(ValueError, match="missing .qscale"):
        preflight(str(bad))


@pytest.mark.parametrize("group_size", [0, 64])
def test_spec_head_binding_and_dflash_skip_planar_int8(group_size):
    from gmlx.spec.dflash_drafter import head_rows
    from gmlx.spec.mtp_load import _patch_draft_head_quantized

    rng = np.random.default_rng(55 + group_size)
    w, qs, _ = _quant_np(rng, (128, 64), group_size)
    head = KQuantInt8Linear(64, 128, qscale_shape=tuple(qs.shape), qscale_dtype=qs.dtype)
    head.weight = w
    head.qscale = qs
    head.eval()

    # 1. Draft head quantizer must keep an int8 KQuantInt8Linear untouched
    #    rather than passing int8 weights to kq.quantize.
    class _FakeDrafter:
        def __init__(self):
            self._lm_head_fn = None

        def bind(self, target):
            self._lm_head_fn = target

    drafter = _FakeDrafter()
    _patch_draft_head_quantized(drafter, default="q8")
    drafter.bind(head)
    assert drafter._lm_head_fn is head

    # 2. DFlash2 head_rows skips [lo, hi) on KQuantInt8Linear with exact parity.
    x = mx.array(rng.standard_normal((2, 64)).astype(np.float32)).astype(mx.bfloat16)
    mx.eval(x)
    full = head(x)
    sliced = head_rows(head, x, 32, 96)
    assert sliced is not None
    mx.eval(full, sliced)
    want = mx.concatenate([full[:, :32], full[:, 96:]], axis=-1)
    mx.eval(want)
    assert _rel(sliced, np.array(want.astype(mx.float32))) < 2e-2


def test_switch_linear_standalone_and_transforms():
    from gmlx.load.planar_int8 import KQuantInt8SwitchLinear
    from gmlx.load.transforms import coalesce_split_experts, fuse_shexp_gate_up

    rng = np.random.default_rng(66)
    e, n, k = 8, 64, 128
    w, qs, w_ref = _quant_np(rng, (e, n, k), 0)
    sl = KQuantInt8SwitchLinear(e, n, k, bias=True, qscale_shape=tuple(qs.shape), qscale_dtype=qs.dtype)
    sl.weight = w
    sl.qscale = qs
    b_np = rng.standard_normal((e, n)).astype(np.float32) * 0.05
    sl.bias = mx.array(b_np).astype(mx.bfloat16)
    mx.eval(sl.parameters())

    # Empty rows, unsorted rows >= 64 (seg path on GPU, dequant fallback on CPU),
    # and sorted_indices=True.
    empty_y = sl(mx.zeros((0, 1, k), dtype=mx.bfloat16), mx.zeros((0,), dtype=mx.int32))
    mx.eval(empty_y)
    assert empty_y.shape == (0, 1, n)

    rows = 80
    idx_np = rng.integers(0, e, size=(rows,), dtype=np.int32)
    x_np = rng.standard_normal((rows, 1, k)).astype(np.float32) * 0.3
    x = mx.array(x_np).astype(mx.bfloat16)
    idx = mx.array(idx_np)
    y_unsorted = sl(x, idx, sorted_indices=False)
    order = np.argsort(idx_np)
    y_sorted = sl(mx.array(x_np[order]).astype(mx.bfloat16), mx.array(idx_np[order]), sorted_indices=True)
    mx.eval(y_unsorted, y_sorted)
    ref = np.einsum("rk,rnk->rn", x_np[:, 0, :], w_ref[idx_np]) + b_np[idx_np]
    assert _rel(y_unsorted.squeeze(-2), ref) < 3.5e-2
    assert _rel(y_sorted.squeeze(-2), ref[order]) < 3.5e-2

    # Transforms preserve .qscale for planar_i8 split experts and fused shared gate/up.
    split_arrs = {}
    split_meta = {}
    for ei in range(4):
        wi, qsi, _ = _quant_np(rng, (32, 64), 0)
        split_arrs[f"blk.0.ffn_gate.{ei}.weight"] = wi
        split_arrs[f"blk.0.ffn_gate.{ei}.qscale"] = qsi
        split_meta[f"blk.0.ffn_gate.{ei}.weight"] = PLANAR_INT8_CODEC
    out_arrs, out_meta, n_c = coalesce_split_experts(split_arrs, split_meta)
    assert n_c == 1
    assert out_arrs["blk.0.ffn_gate_exps.weight"].shape == (4, 32, 64)
    assert out_arrs["blk.0.ffn_gate_exps.qscale"].shape == (4, 32)
    assert out_meta["blk.0.ffn_gate_exps.weight"] == PLANAR_INT8_CODEC

    wg_sh, qg_sh, _ = _quant_np(rng, (32, 64), 0)
    wu_sh, qu_sh, _ = _quant_np(rng, (32, 64), 0)
    sh_arrs = {
        "blk.0.ffn_gate_shexp.weight": wg_sh,
        "blk.0.ffn_gate_shexp.qscale": qg_sh,
        "blk.0.ffn_up_shexp.weight": wu_sh,
        "blk.0.ffn_up_shexp.qscale": qu_sh,
    }
    sh_meta = {
        "blk.0.ffn_gate_shexp.weight": PLANAR_INT8_CODEC,
        "blk.0.ffn_up_shexp.weight": PLANAR_INT8_CODEC,
    }
    f_arrs, f_meta, n_f = fuse_shexp_gate_up(sh_arrs, sh_meta)
    assert n_f == 1
    assert f_arrs["blk.0.ffn_gate_up_shexp.weight"].shape == (64, 64)
    assert f_arrs["blk.0.ffn_gate_up_shexp.qscale"].shape == (64,)
    assert f_meta["blk.0.ffn_gate_up_shexp.weight"] == PLANAR_INT8_CODEC


def test_loader_preserves_qscale_zero_copy_under_fp32_cast(tmp_path):
    gguf = pytest.importorskip("gguf")
    from gmlx.load.loader import _install_and_load

    rng = np.random.default_rng(77)
    gguf_path = tmp_path / "zc.gguf"
    w = gguf.GGUFWriter(str(gguf_path), "qwen4exp")
    w.add_custom_alignment(64)
    w.add_uint32("quantization.int8.version", 1)
    w.add_string("quantization.int8.layout", "planar")
    w.add_uint32("quantization.int8.group_size", 64)
    w.add_bool("quantization.int8.symmetric", True)
    q_np = rng.integers(-127, 128, size=(32, 128), dtype=np.int8)
    s_np = rng.uniform(0.01, 0.05, size=(32, 2)).astype(np.float16)
    w.add_tensor("blk.0.attn_q.weight", q_np, raw_dtype=gguf.GGMLQuantizationType.I8)
    w.add_tensor("blk.0.attn_q.qscale", s_np, raw_dtype=gguf.GGMLQuantizationType.F16)
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()

    arrays, kq_meta, arch, _, _ = load_gguf_wire_bytes(str(gguf_path), zero_copy=True)
    hf_w, hf_meta, _ = remap_arrays(arrays, kq_meta, arch)

    class _Tiny(nn.Module):
        def __init__(self):
            super().__init__()
            self.vision_tower = nn.Linear(128, 32, bias=False)

    m = _Tiny()
    # Rename onto vision_tower.weight so fp32_cast=("vision_tower.",) matches it.
    renamed_w = {
        "vision_tower.weight": hf_w["model.layers.0.self_attn.q_proj.weight"],
        "vision_tower.qscale": hf_w["model.layers.0.self_attn.q_proj.qscale"],
    }
    renamed_meta = {"vision_tower.weight": hf_meta["model.layers.0.self_attn.q_proj.weight"]}
    _install_and_load(
        m,
        renamed_w,
        renamed_meta,
        fp32_cast=("vision_tower.",),
        act_dtype=mx.bfloat16,
        log=lambda _msg: None,
    )
    assert isinstance(m.vision_tower, KQuantInt8Linear)
    # .qscale must stay F16 (not cast to float32) and stay backed by the mmap.
    assert m.vision_tower.qscale.dtype == mx.float16
    assert m.vision_tower.weight.dtype == mx.int8
    if (
        hasattr(kq, "verify_zero_copy_views")
        and mx.metal.is_available()
        and not os.environ.get("KQUANT_FORCE_CPU")
    ):
        assert (
            kq.verify_zero_copy_views(
                [("w", m.vision_tower.weight), ("qs", m.vision_tower.qscale)]
            )
            == []
        )


def test_moe_fusion_rejects_unsupported_block_shapes():
    rng = np.random.default_rng(88)
    e, d_hid, d_int = 4, 128, 64

    class _BiasedOrExtraMoe(nn.Module):
        def __init__(self, extra_attr: str):
            super().__init__()
            self.top_k = 2
            self.norm_topk_prob = True
            self.gate = nn.Linear(d_hid, e, bias=(extra_attr == "gate_bias"))
            self.switch_mlp = SwitchGLU(d_hid, d_int, e)
            if extra_attr != "gate_bias":
                setattr(self, extra_attr, mx.zeros((e,)))

        def __call__(self, x):
            return x

    for extra in ("gate_bias", "expert_bias", "shared_experts", "routed_scaling_factor"):
        blk = _BiasedOrExtraMoe(extra)
        orig_cls = type(blk)
        wg, sg, _ = _quant_np(rng, (e, d_int, d_hid), 0)
        wu, su, _ = _quant_np(rng, (e, d_int, d_hid), 0)
        wd, sd, _ = _quant_np(rng, (e, d_hid, d_int), 0)
        meta = {
            "switch_mlp.gate_proj.weight": PLANAR_INT8_CODEC,
            "switch_mlp.up_proj.weight": PLANAR_INT8_CODEC,
            "switch_mlp.down_proj.weight": PLANAR_INT8_CODEC,
        }
        weights = {
            "switch_mlp.gate_proj.weight": wg,
            "switch_mlp.gate_proj.qscale": sg,
            "switch_mlp.up_proj.weight": wu,
            "switch_mlp.up_proj.qscale": su,
            "switch_mlp.down_proj.weight": wd,
            "switch_mlp.down_proj.qscale": sd,
        }
        install_kquant_modules(blk, meta, hf_weights=weights)
        install_fused_moe_glu(blk)
        # Pass 1 must NOT swap the outer MoE block; Pass 2 fuses switch_mlp alone.
        assert type(blk) is orig_cls
        assert getattr(blk.switch_mlp, "_is_fused_pi8", False) is True


@pytest.mark.parametrize("group_size", [0, 128])
def test_planar_int8_moe_prefill_fused_glu_and_fallback(monkeypatch, group_size):
    """Covers prefill fused planar_int8_gather_seg_glu + shared-x8 reuse into
    planar_int8_glu_matmul (rows >= 4096 and rows < 4096), plus graceful
    fallback when those newer kq ops are absent."""
    rng = np.random.default_rng(99 + group_size)
    e, d_hid, d_int, top_k = 8, 256, 128, 8

    class _Shared(nn.Module):
        def __init__(self):
            super().__init__()
            self.gate_proj = nn.Linear(d_hid, d_int, bias=False)
            self.up_proj = nn.Linear(d_hid, d_int, bias=False)
            self.down_proj = nn.Linear(d_int, d_hid, bias=False)

        def __call__(self, x):
            return self.down_proj(nn.silu(self.gate_proj(x)) * self.up_proj(x))

    class _MoeBlock(nn.Module):
        def __init__(self):
            super().__init__()
            self.top_k = top_k
            self.norm_topk_prob = True
            self.gate = nn.Linear(d_hid, e, bias=False)
            self.switch_mlp = SwitchGLU(d_hid, d_int, e)
            self.shared_expert = _Shared()
            self.shared_expert_gate = nn.Linear(d_hid, 1, bias=False)

        def __call__(self, x):
            gates = mx.softmax(self.gate(x), axis=-1, precise=True)
            inds = mx.argpartition(gates, kth=-self.top_k, axis=-1)[..., -self.top_k :]
            scores = mx.take_along_axis(gates, inds, axis=-1)
            scores = scores / mx.sum(scores, axis=-1, keepdims=True)
            y = self.switch_mlp(x, inds)
            y = (y * scores[..., None]).sum(axis=-2)
            sh = mx.sigmoid(self.shared_expert_gate(x)) * self.shared_expert(x)
            return y + sh

    blk = _MoeBlock()
    meta = {
        "switch_mlp.gate_proj.weight": PLANAR_INT8_CODEC,
        "switch_mlp.up_proj.weight": PLANAR_INT8_CODEC,
        "switch_mlp.down_proj.weight": PLANAR_INT8_CODEC,
        "shared_expert.gate_proj.weight": PLANAR_INT8_CODEC,
        "shared_expert.up_proj.weight": PLANAR_INT8_CODEC,
        "shared_expert.down_proj.weight": PLANAR_INT8_CODEC,
    }
    wg, sg, wg_ref = _quant_np(rng, (e, d_int, d_hid), group_size)
    wu, su, wu_ref = _quant_np(rng, (e, d_int, d_hid), group_size)
    wd, sd, wd_ref = _quant_np(rng, (e, d_hid, d_int), group_size)
    swg, ssg, swg_ref = _quant_np(rng, (d_int, d_hid), group_size)
    swu, ssu, swu_ref = _quant_np(rng, (d_int, d_hid), group_size)
    swd, ssd, swd_ref = _quant_np(rng, (d_hid, d_int), group_size)
    weights = {
        "switch_mlp.gate_proj.weight": wg,
        "switch_mlp.gate_proj.qscale": sg,
        "switch_mlp.up_proj.weight": wu,
        "switch_mlp.up_proj.qscale": su,
        "switch_mlp.down_proj.weight": wd,
        "switch_mlp.down_proj.qscale": sd,
        "shared_expert.gate_proj.weight": swg,
        "shared_expert.gate_proj.qscale": ssg,
        "shared_expert.up_proj.weight": swu,
        "shared_expert.up_proj.qscale": ssu,
        "shared_expert.down_proj.weight": swd,
        "shared_expert.down_proj.qscale": ssd,
        "gate.weight": mx.array(rng.standard_normal((e, d_hid)).astype(np.float32) * 0.1),
        "shared_expert_gate.weight": mx.array(rng.standard_normal((1, d_hid)).astype(np.float32) * 0.1),
    }
    assert install_kquant_modules(blk, meta, hf_weights=weights) == 6
    blk.load_weights(list(weights.items()), strict=True)
    blk.eval()
    assert install_fused_moe_glu(blk) == 1

    ref_blk = _MoeBlock()
    ref_blk.gate.weight = weights["gate.weight"]
    ref_blk.shared_expert_gate.weight = weights["shared_expert_gate.weight"]
    ref_blk.switch_mlp.gate_proj.weight = mx.array(wg_ref, dtype=mx.float32)
    ref_blk.switch_mlp.up_proj.weight = mx.array(wu_ref, dtype=mx.float32)
    ref_blk.switch_mlp.down_proj.weight = mx.array(wd_ref, dtype=mx.float32)
    ref_blk.shared_expert.gate_proj.weight = mx.array(swg_ref, dtype=mx.float32)
    ref_blk.shared_expert.up_proj.weight = mx.array(swu_ref, dtype=mx.float32)
    ref_blk.shared_expert.down_proj.weight = mx.array(swd_ref, dtype=mx.float32)
    ref_blk.eval()

    # t=32 hits the deduped verify path (rows=256 < 4096); t=512 hits single-quant shared-x8.
    for t in (32, 512):
        x = mx.array(rng.standard_normal((1, t, d_hid)).astype(np.float32) * 0.4).astype(mx.bfloat16)
        mx.eval(x)
        ref = ref_blk(x.astype(mx.float32))
        got = blk(x)
        mx.eval(got, ref)
        assert _rel(got, np.array(ref.astype(mx.float32))) < 4e-2, f"fused t={t}"

    # Verify T=16 dedup, T=64/128 tile_rows=16 packing, and older-kq fallback
    # when moe_pack_tiles / planar_int8_gather_seg_glu / glu_matmul are absent.
    for t_ver in (16, 64, 128):
        x_v = mx.array(
            rng.standard_normal((1, t_ver, d_hid)).astype(np.float32) * 0.4
        ).astype(mx.bfloat16)
        mx.eval(x_v)
        ref_v = ref_blk(x_v.astype(mx.float32))
        got_v = blk(x_v)
        mx.eval(got_v, ref_v)
        assert _rel(got_v, np.array(ref_v.astype(mx.float32))) < 4e-2, f"t={t_ver}"

    x_fb = mx.array(rng.standard_normal((1, 64, d_hid)).astype(np.float32) * 0.4).astype(mx.bfloat16)
    mx.eval(x_fb)
    ref_fb = ref_blk(x_fb.astype(mx.float32))
    monkeypatch.delattr(kq, "moe_pack_tiles", raising=False)
    got_nopack = blk(x_fb)
    mx.eval(got_nopack, ref_fb)
    assert _rel(got_nopack, np.array(ref_fb.astype(mx.float32))) < 4e-2
    monkeypatch.delattr(kq, "planar_int8_gather_seg_glu", raising=False)
    monkeypatch.delattr(kq, "planar_int8_glu_matmul", raising=False)
    got_fb = blk(x_fb)
    mx.eval(got_fb, ref_fb)
    assert _rel(got_fb, np.array(ref_fb.astype(mx.float32))) < 4e-2
