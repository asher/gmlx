# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Asher Feldman
"""Mistral NemoChonk model, cache, MTP, vision, remap, and tool parser tests."""

from __future__ import annotations

import os

import mlx.core as mx
import mlx.nn as nn
import mlx_kquant as kq
import numpy as np
import pytest
from helpers import _real_apple_gpu, generation_streams_on_cpu
from mlx.utils import tree_flatten

import gmlx.load.arch_table as arch_table
from gmlx.cache.kv_cache import ArraysCache
from gmlx.gen import profiles, thinking_budget
from gmlx.load.loader import (
    _FP32_KEEP_BY_MODEL_TYPE,
    _install_and_load,
    install_row_fusion,
    model_is_moe,
)
from gmlx.load.modules import _FUSED_CHILD_SLOTS, _drop_fused_wires
from gmlx.load.remap import RemapDecision, parse_gguf_name
from gmlx.load.vlm import (
    NEMOCHONK_VISION,
    _PixtralGgufImageProcessor,
    remap_vision_arrays,
    resolve_vlm_model_type,
)
from gmlx.load.wire import remap_arrays, strip_nextn_trunk_overflow
from gmlx.models.nemochonk.cache import BatchNemochonkAttnCache, NemochonkAttnCache
from gmlx.models.nemochonk.gdp_fused import gdp_decode_fused_block
from gmlx.models.nemochonk.hc_kernels import (
    hc_init_read2_norm,
    hc_init_read_norm,
    hc_read2_norm,
    hc_read_norm,
    hc_write,
    hc_write2_head_norm,
    hc_write2_read2_norm,
    hc_write2_read_norm,
    hc_write_head_norm,
    hc_write_read2_norm,
    hc_write_read_norm,
)
from gmlx.models.nemochonk.model import (
    FP32_KEEP,
    Model,
    ModelArgs,
    NemochonkGDP,
    NemochonkMoE,
    NemochonkMoEGate,
    NemochonkSparseMQA,
    NemochonkSwitchMLP,
    _SkinnyRowLinear,
    clamped_relu2,
    ensure_registered,
)
from gmlx.models.nemochonk.mtp import (
    NemochonkMTPConfig,
    NemochonkMTPDrafter,
    NemochonkSpecLM,
    default_block_size,
    draft_ladder,
    remap_nemochonk_mtp_arrays,
    rollback_verify_sink,
)
from gmlx.models.nemochonk.vision import VisionConfig, VisionModel
from gmlx.models.nemochonk.vlm_model import (
    Model as VLMModel,
    ModelConfig as VLMModelConfig,
    NemochonkPatchMerger,
)
from gmlx.serve import mem_preflight as mp
from gmlx.tui.reasoning import ReasoningFilter
from gmlx.tune.capture import _disable_fused_bypasses, _restore_fused_bypasses


@pytest.fixture(autouse=True)
def _on_cpu(monkeypatch):
    generation_streams_on_cpu(monkeypatch)
    prev = mx.default_device()
    mx.set_default_device(mx.cpu)
    yield
    mx.set_default_device(prev)


VOCAB = 64


def _tiny_args(**kw) -> ModelArgs:
    # 4 trunk blocks covering all 4 topologies:
    #   0: M- (GDP + dense FFN)
    #   1: M  (GDP + no FFN)
    #   2: ME (GDP + Shortcut Latent MoE)
    #   3: *E (Sparse MQA + Shortcut Latent MoE)
    base = dict(
        model_type="nemochonk",
        hidden_size=32,
        num_hidden_layers=4,
        num_attention_heads=4,
        num_key_value_heads=[0, 0, 0, 1],
        head_dim=16,
        v_head_dim=16,
        intermediate_size=[64, 0, 0, 0],
        moe_intermediate_size=[0, 0, 24, 24],
        moe_latent_size=16,
        num_experts=6,
        num_experts_per_tok=2,
        num_shared_experts=1,
        routed_scaling_factor=5.0,
        norm_topk_prob=True,
        router_bias_space="score",
        rms_norm_eps=1e-5,
        layer_norm_eps=1e-6,
        vocab_size=VOCAB,
        max_position_embeddings=1024,
        tie_word_embeddings=False,
        indexer_n_heads=2,
        indexer_head_dim=16,
        indexer_top_k=4,
        ssm_conv_kernel=4,
        ssm_state_size=8,
        ssm_n_group=2,
        ssm_time_step_rank=2,
        ssm_inner_size=32,
        ssm_decay_min=-5.0,
        ssm_householder_count=3,
        hyper_connection_count=3,
        relu_clamp=16.0,
        mtp_num_hidden_layers=1,
        mtp_num_key_value_heads=1,
        mtp_intermediate_size=0,
        mtp_moe_intermediate_size=24,
        mtp_has_pre_exp_norm=True,
    )
    base.update(kw)
    return ModelArgs(**base)


def _randomize_model(model: nn.Module, seed: int = 11) -> None:
    mx.random.seed(seed)
    params = dict(tree_flatten(model.parameters()))
    updates = []
    for k, v in params.items():
        if k.endswith(".ssm_a"):
            arr = -mx.abs(mx.random.uniform(0.05, 0.5, v.shape)).astype(v.dtype)
        else:
            arr = mx.random.normal(v.shape, scale=0.25).astype(v.dtype)
        updates.append((k, arr))
    model.load_weights(updates)
    mx.eval(model.parameters())


def _pack_mxfp4_wire_blocks(lead_shape: tuple[int, ...], k_dim: int, seed: int) -> tuple[mx.array, mx.array]:
    """Build deterministic ggml block_mxfp4 wire bytes (17 B / 32 values) + placeholder scales."""
    assert k_dim % 32 == 0
    rng = np.random.default_rng(seed)
    n_blocks = k_dim // 32
    # Scale byte 122 (E8M0 exponent -5 -> scale 1/32, giving realistic [-0.1875, 0.1875] weights).
    blocks = np.empty((*lead_shape, n_blocks, 17), dtype=np.uint8)
    blocks[..., 0] = 122
    blocks[..., 1:] = rng.integers(0, 256, size=(*lead_shape, n_blocks, 16), dtype=np.uint8)
    wire = mx.array(blocks.reshape(*lead_shape, n_blocks * 17))
    scales = mx.zeros((1,), dtype=mx.uint8)
    mx.eval(wire, scales)
    return wire, scales


def _synthetic_gguf_arrays(args: ModelArgs) -> tuple[dict[str, mx.array], dict]:
    """Build a complete GGUF-named float array dict for 4 trunk layers + 1 MTP block."""
    mx.random.seed(19)
    d = args.hidden_size
    n_hc = args.hyper_connection_count
    arrays: dict[str, mx.array] = {
        "token_embd.weight": mx.random.normal((args.vocab_size, d), scale=0.1),
        "output_norm.weight": mx.ones((d,)),
        "output.weight": mx.random.normal((args.vocab_size, d), scale=0.1),
        "hc_head_read.weight": mx.full((n_hc,), 1.0 / n_hc),
    }

    def add_gdp(b: int) -> None:
        h = args.ssm_n_group
        dk = args.ssm_state_size
        inner = args.ssm_inner_size
        r = args.ssm_householder_count
        conv_dim = (1 + r) * h * dk + r * inner
        arrays[f"blk.{b}.attn_norm.weight"] = mx.ones((d,))
        arrays[f"blk.{b}.attn_q.weight"] = mx.random.normal((h * dk, d), scale=0.1)
        arrays[f"blk.{b}.attn_k.weight"] = mx.random.normal((r * h * dk, d), scale=0.1)
        arrays[f"blk.{b}.attn_v.weight"] = mx.random.normal((r * inner, d), scale=0.1)
        arrays[f"blk.{b}.attn_gate.weight"] = mx.random.normal((inner, d), scale=0.1)
        arrays[f"blk.{b}.ssm_conv1d.weight"] = mx.random.normal((conv_dim, args.ssm_conv_kernel), scale=0.1)
        arrays[f"blk.{b}.ssm_alpha.weight"] = mx.random.normal((h, d), scale=0.1)
        arrays[f"blk.{b}.ssm_beta.weight"] = mx.random.normal((r * h, d), scale=0.1)
        arrays[f"blk.{b}.ssm_a.weight"] = -mx.ones((h,), dtype=mx.float32) * 0.1
        arrays[f"blk.{b}.ssm_dt.bias"] = mx.zeros((h,), dtype=mx.float32)
        arrays[f"blk.{b}.ssm_norm.weight"] = mx.ones((inner,))
        arrays[f"blk.{b}.attn_output.weight"] = mx.random.normal((d, inner), scale=0.1)

    def add_mqa(b: int) -> None:
        nq = args.num_attention_heads
        hd = args.head_dim
        vd = args.v_head_dim
        ih = args.indexer_n_heads
        idim = args.indexer_head_dim
        arrays[f"blk.{b}.attn_norm.weight"] = mx.ones((d,))
        arrays[f"blk.{b}.attn_q.weight"] = mx.random.normal((nq * hd, d), scale=0.1)
        arrays[f"blk.{b}.attn_k.weight"] = mx.random.normal((hd, d), scale=0.1)
        arrays[f"blk.{b}.attn_v.weight"] = mx.random.normal((vd, d), scale=0.1)
        arrays[f"blk.{b}.attn_output.weight"] = mx.random.normal((d, nq * vd), scale=0.1)
        arrays[f"blk.{b}.indexer.q_norm.weight"] = mx.ones((d,))
        arrays[f"blk.{b}.indexer.q_norm.bias"] = mx.zeros((d,))
        arrays[f"blk.{b}.indexer.k_norm.weight"] = mx.ones((idim,))
        arrays[f"blk.{b}.indexer.k_norm.bias"] = mx.zeros((idim,))
        arrays[f"blk.{b}.indexer.attn_q_b.weight"] = mx.random.normal((ih * idim, d), scale=0.1)
        arrays[f"blk.{b}.indexer.attn_k.weight"] = mx.random.normal((idim, d), scale=0.1)
        arrays[f"blk.{b}.indexer.proj.weight"] = mx.random.normal((ih, d), scale=0.1)

    def add_dense_ffn(b: int, ff: int) -> None:
        arrays[f"blk.{b}.ffn_norm.weight"] = mx.ones((d,))
        arrays[f"blk.{b}.ffn_up.weight"] = mx.random.normal((ff, d), scale=0.1)
        arrays[f"blk.{b}.ffn_down.weight"] = mx.random.normal((d, ff), scale=0.1)

    def add_moe(b: int, moe_ff: int) -> None:
        ne = args.num_experts
        lat = args.moe_latent_size
        arrays[f"blk.{b}.ffn_norm.weight"] = mx.ones((d,))
        arrays[f"blk.{b}.ffn_pre_exp_norm.weight"] = mx.ones((d,))
        arrays[f"blk.{b}.ffn_gate_inp.weight"] = mx.random.normal((ne, d), scale=0.1)
        arrays[f"blk.{b}.exp_probs_b.bias"] = mx.zeros((ne,), dtype=mx.float32)
        arrays[f"blk.{b}.ffn_latent_down.weight"] = mx.random.normal((lat, d), scale=0.1)
        arrays[f"blk.{b}.ffn_latent_up.weight"] = mx.random.normal((d, lat), scale=0.1)
        arrays[f"blk.{b}.ffn_routed_norm.weight"] = mx.ones((lat,))
        arrays[f"blk.{b}.ffn_up_exps.weight"] = mx.random.normal((ne, moe_ff, lat), scale=0.1)
        arrays[f"blk.{b}.ffn_down_exps.weight"] = mx.random.normal((ne, lat, moe_ff), scale=0.1)
        arrays[f"blk.{b}.ffn_up_shexp.weight"] = mx.random.normal((moe_ff, d), scale=0.1)
        arrays[f"blk.{b}.ffn_down_shexp.weight"] = mx.random.normal((d, moe_ff), scale=0.1)

    def add_hc(b: int, *, has_ffn: bool, has_moe: bool) -> None:
        arrays[f"blk.{b}.hc_attn_read.weight"] = mx.full((n_hc,), 1.0 / n_hc)
        arrays[f"blk.{b}.hc_attn_write.weight"] = mx.ones((n_hc,))
        arrays[f"blk.{b}.hc_attn_mix.weight"] = mx.eye(n_hc)
        if has_ffn:
            arrays[f"blk.{b}.hc_ffn_read.weight"] = mx.full((n_hc,), 1.0 / n_hc)
            arrays[f"blk.{b}.hc_ffn_write.weight"] = mx.ones((n_hc,))
            arrays[f"blk.{b}.hc_ffn_mix.weight"] = mx.eye(n_hc)
        if has_moe:
            arrays[f"blk.{b}.hc_moe_read.weight"] = mx.full((n_hc,), 1.0 / n_hc)

    add_gdp(0)
    add_dense_ffn(0, 64)
    add_hc(0, has_ffn=True, has_moe=False)

    add_gdp(1)
    add_hc(1, has_ffn=False, has_moe=False)

    add_gdp(2)
    add_moe(2, 24)
    add_hc(2, has_ffn=True, has_moe=True)

    add_mqa(3)
    add_moe(3, 24)
    add_hc(3, has_ffn=True, has_moe=True)

    # Trailing NextN/MTP block at blk.4 (single-stream: no hc_* weights)
    add_mqa(4)
    add_moe(4, 24)
    arrays["blk.4.nextn.enorm.weight"] = mx.ones((d,))
    arrays["blk.4.nextn.hnorm.weight"] = mx.ones((d,))
    arrays["blk.4.nextn.eh_proj.weight"] = mx.random.normal((d, 2 * d), scale=0.1)
    arrays["blk.4.nextn.shared_head_norm.weight"] = mx.ones((d,))

    meta = {
        "general.architecture": "nemochonk",
        "nemochonk.block_count": 5,
        "nemochonk.nextn_predict_layers": 1,
    }
    mx.eval(list(arrays.values()))
    return arrays, meta


def test_arch_gate_vlm_resolver_and_fail_closed_remap():
    entry = arch_table.gate("nemochonk")
    assert entry.model_type == "nemochonk"
    assert entry.remap_alias == "NEMOCHONK"
    assert arch_table.mtp_wired("nemochonk")
    assert resolve_vlm_model_type("nemochonk", {"clip.projector_type": "pixtral"}) == NEMOCHONK_VISION
    assert resolve_vlm_model_type("nemochonk", {"clip.vision.projector_type": "pixtral"}) == NEMOCHONK_VISION
    assert resolve_vlm_model_type("llama", {"clip.vision.projector_type": "pixtral"}) == "pixtral"

    # Crucial passthrough invariants: no Q/K rope permute, pre-folded ssm_a stays passthrough.
    for name, expected_hf, expected_tf in (
        ("blk.3.attn_q.weight", "model.layers.3.self_attn.q_proj.weight", "passthrough"),
        ("blk.3.attn_k.weight", "model.layers.3.self_attn.k_proj.weight", "passthrough"),
        ("blk.0.ssm_a.weight", "model.layers.0.self_attn.ssm_a", "passthrough"),
        ("blk.0.ssm_a", "model.layers.0.self_attn.ssm_a", "passthrough"),
        ("blk.0.ssm_conv1d.weight", "model.layers.0.self_attn.conv1d.weight", "conv1d_unsqueeze"),
        ("blk.3.indexer.attn_q_b.weight", "model.layers.3.self_attn.indexer.wq_b.weight", "passthrough"),
        ("blk.3.indexer.attn_k.weight", "model.layers.3.self_attn.indexer.wk.weight", "passthrough"),
        ("hc_head_read.weight", "model.hc_head_read", "passthrough"),
        ("blk.2.hc_moe_read.weight", "model.layers.2.hc.moe_read", "passthrough"),
    ):
        d = parse_gguf_name("nemochonk", name)
        assert d.kind == RemapDecision.KIND_MAP
        assert d.hf_name == expected_hf
        assert d.transform == expected_tf

    # NextN extras are dropped on trunk remap.
    assert parse_gguf_name("nemochonk", "blk.4.nextn.eh_proj.weight").kind == RemapDecision.KIND_SKIP
    # Unknown tensor names fail closed rather than falling through to CANONICAL_HF.
    bad = parse_gguf_name("nemochonk", "blk.0.mystery_tensor.weight")
    assert bad.kind == RemapDecision.KIND_FAIL


def test_full_wire_load_mxfp4_row_fusion_and_adapter_invalidation(monkeypatch):
    ensure_registered()
    args_fp4 = _tiny_args(moe_latent_size=32, moe_intermediate_size=[0, 0, 32, 32])
    arrays, meta = _synthetic_gguf_arrays(args_fp4)
    # Fix add_moe(2..4) ffn shapes to moe_ff=32 for K=32 MXFP4 blocks.
    for b in (2, 3, 4):
        arrays[f"blk.{b}.ffn_up_exps.weight"] = mx.random.normal((args_fp4.num_experts, 32, 32), scale=0.1)
        arrays[f"blk.{b}.ffn_down_exps.weight"] = mx.random.normal((args_fp4.num_experts, 32, 32), scale=0.1)
        arrays[f"blk.{b}.ffn_up_shexp.weight"] = mx.random.normal((32, args_fp4.hidden_size), scale=0.1)
        arrays[f"blk.{b}.ffn_down_shexp.weight"] = mx.random.normal((args_fp4.hidden_size, 32), scale=0.1)

    kquant_meta: dict[str, str] = {}
    qnames = (
        "blk.2.ffn_latent_down.weight",
        "blk.2.ffn_up_exps.weight",
        "blk.2.ffn_down_exps.weight",
        "blk.3.ffn_up_exps.weight",
        "blk.3.ffn_down_exps.weight",
    )
    for idx, qname in enumerate(qnames):
        src = arrays[qname]
        w_q, sc_q = _pack_mxfp4_wire_blocks(src.shape[:-1], src.shape[-1], seed=100 + idx)
        arrays[qname] = w_q
        arrays[qname[: -len(".weight")] + ".scales"] = sc_q
        kquant_meta[qname] = "mxfp4"

    models_by_mode = {}
    outs_by_mode = {}
    for fp_mode in ("wire", "packed"):
        monkeypatch.setenv("GMLX_NATIVE_FP", fp_mode)
        hf_w, hf_m, _ = remap_arrays(dict(arrays), dict(kquant_meta), "nemochonk")
        dropped = strip_nextn_trunk_overflow(hf_w, hf_m, meta, "nemochonk")
        assert dropped > 0
        assert not any(k.startswith("model.layers.4.") for k in hf_w)

        model = Model(args_fp4)
        _install_and_load(
            model,
            hf_w,
            hf_m,
            log=lambda _m: None,
            sanitize=False,
            act_dtype=mx.float32,
            fp32_keep=_FP32_KEEP_BY_MODEL_TYPE["nemochonk"],
        )
        assert model_is_moe(model)

        assert _FP32_KEEP_BY_MODEL_TYPE["nemochonk"] == FP32_KEEP
        for pname, pval in tree_flatten(model.parameters()):
            if pname in hf_m or pname.endswith(".scales"):
                continue
            if not model.cast_predicate(pname):
                assert pval.dtype == mx.float32, pname

        out_before = model(mx.array([[1, 2, 3]]))
        mx.eval(out_before)
        models_by_mode[fp_mode] = model
        outs_by_mode[fp_mode] = out_before

        n_fused = install_row_fusion(model, "nemochonk")
        assert n_fused >= 4
        out_after = model(mx.array([[1, 2, 3]]))
        mx.eval(out_after)
        assert mx.allclose(out_before, out_after, atol=1e-4).item()

        # Capture bypass temporarily hides _kvi_fused even for dotted member indexer.wk.
        wk_mod = model.model.layers[3].self_attn.indexer.wk
        assert model.model.layers[3].self_attn._kvi_fused is not None
        saved = _disable_fused_bypasses(model, {id(wk_mod)})
        assert model.model.layers[3].self_attn._kvi_fused is None
        _restore_fused_bypasses(saved)
        assert model.model.layers[3].self_attn._kvi_fused is not None

        # LoRA wrap invalidation clears _kvi_fused when dotted indexer.wk is wrapped.
        by_path = dict(model.named_modules())
        n_cleared = _drop_fused_wires(by_path, {"model.layers.3.self_attn.indexer.wk"})
        assert n_cleared == 1
        assert model.model.layers[3].self_attn._kvi_fused is None
        assert "_kvi_fused" in _FUSED_CHILD_SLOTS

    # Dequantized expert weights are bit-for-bit identical between wire and packed modes.
    w_fc1 = models_by_mode["wire"].model.layers[2].mlp.switch_mlp.fc1
    p_fc1 = models_by_mode["packed"].model.layers[2].mlp.switch_mlp.fc1
    dq_wire = kq.dequantize(w_fc1.weight, w_fc1.scales, "mxfp4", dtype=mx.float32)
    dq_pack = mx.dequantize(
        p_fc1.weight, p_fc1.scales, group_size=32, bits=4, mode="mxfp4", dtype=mx.float32
    )
    mx.eval(dq_wire, dq_pack)
    assert mx.array_equal(dq_wire, dq_pack).item()
    # On CPU, kq.gather_qmm uses Q8_0 activation dot products (matching test_native_fp 2e-2 tol).
    assert mx.allclose(outs_by_mode["wire"], outs_by_mode["packed"], atol=2e-2).item()

    # Also verify bfloat16 wire-mode load preserves FP32_KEEP pins through the bf16 cast.
    monkeypatch.setenv("GMLX_NATIVE_FP", "wire")
    hf_w_bf16, hf_m_bf16, _ = remap_arrays(dict(arrays), dict(kquant_meta), "nemochonk")
    strip_nextn_trunk_overflow(hf_w_bf16, hf_m_bf16, meta, "nemochonk")
    model_bf16 = Model(args_fp4)
    _install_and_load(
        model_bf16,
        hf_w_bf16,
        hf_m_bf16,
        log=lambda _m: None,
        sanitize=False,
        act_dtype=mx.bfloat16,
        fp32_keep=_FP32_KEEP_BY_MODEL_TYPE["nemochonk"],
    )
    for pname, pval in tree_flatten(model_bf16.parameters()):
        if pname in hf_m_bf16 or pname.endswith(".scales"):
            continue
        expected_dt = mx.bfloat16 if model_bf16.cast_predicate(pname) else mx.float32
        assert pval.dtype == expected_dt, pname
    out_bf16 = model_bf16(mx.array([[1, 2, 3]]))
    mx.eval(out_bf16)
    # CPU KQuantSwitchLinear uses Q8_0 activation dots on top of bf16 vs fp32.
    tol = 5e-2 if mx.default_device() == mx.gpu else 8e-2
    assert mx.allclose(out_bf16.astype(mx.float32), outs_by_mode["wire"], atol=tol).item()


def _gdp_fp32_reference(gdp: NemochonkGDP, x: mx.array) -> tuple[mx.array, np.ndarray]:
    """Step-by-step float32 reference of llama.cpp build_gdp (R=3 Householder)."""
    b, t, _ = x.shape
    r = gdp.num_householder
    h = gdp.num_heads
    dk = gdp.qk_head_dim
    dv = gdp.v_head_dim

    xq = np.array(gdp.q_proj(x).astype(mx.float32))
    xk = np.array(gdp.k_proj(x).astype(mx.float32))
    xv = np.array(gdp.v_proj(x).astype(mx.float32))
    z = np.array(nn.silu(gdp.gate_proj(x)).astype(mx.float32)).reshape(b, t, h, dv)
    alpha = np.array(gdp.alpha_proj(x).astype(mx.float32))
    b_logit = np.array(gdp.beta_proj(x).astype(mx.float32)).reshape(b, t, r, h)

    qkv = np.concatenate([xq, xk, xv], axis=-1)
    qkv_pad = np.concatenate(
        [np.zeros((b, gdp.conv_kernel - 1, gdp.conv_dim), dtype=np.float32), qkv],
        axis=1,
    )
    w_conv = np.array(gdp.conv1d.weight.squeeze(-1).astype(mx.float32))  # [C, K]
    conv_out = np.zeros_like(qkv)
    for ti in range(t):
        win = qkv_pad[:, ti : ti + gdp.conv_kernel, :]  # [B, K, C]
        lin = (win * w_conv.T[None, :, :]).sum(axis=1)
        conv_out[:, ti, :] = lin / (1.0 + np.exp(-lin))

    q_conv = conv_out[:, :, : gdp.q_dim].reshape(b, t, h, dk)
    k_conv = conv_out[:, :, gdp.q_dim : gdp.q_dim + gdp.k_dim].reshape(b, t, r, h, dk)
    v_conv = conv_out[:, :, gdp.q_dim + gdp.k_dim :].reshape(b, t, r, h, dv)

    def l2_norm(arr):
        return arr / np.sqrt((arr * arr).sum(axis=-1, keepdims=True) + gdp.l2_eps)

    q_norm = l2_norm(q_conv) * gdp.q_scale
    k_norm = l2_norm(k_conv)

    ssm_a = np.array(gdp.ssm_a.astype(mx.float32))
    dt_bias = np.array(gdp.dt_bias.astype(mx.float32))
    sp = np.log1p(np.exp(alpha + dt_bias[None, None, :]))
    log_g = sp * ssm_a[None, None, :]
    if gdp.decay_min < 0.0:
        log_g = np.clip(log_g, gdp.decay_min, 0.0)
    decay0 = np.exp(log_g)
    beta = 1.0 / (1.0 + np.exp(-b_logit))  # [B, T, R, H]

    state = np.zeros((b, h, dv, dk), dtype=np.float32)
    ys = np.zeros((b, t, h, dv), dtype=np.float32)
    for ti in range(t):
        for ri in range(r):
            if ri == 0:
                state = state * decay0[:, ti, :, None, None]
            kt = k_norm[:, ti, ri, :, :]        # [B, H, DK]
            vt = v_conv[:, ti, ri, :, :]        # [B, H, DV]
            bt = beta[:, ti, ri, :]             # [B, H]
            sk = (state * kt[:, :, None, :]).sum(axis=-1)
            delta = (vt - sk) * bt[:, :, None]
            state = state + delta[:, :, :, None] * kt[:, :, None, :]
        qt = q_norm[:, ti, :, :]
        ys[:, ti, :, :] = (state * qt[:, :, None, :]).sum(axis=-1)

    gated = ys * z
    rms = np.sqrt((gated * gated).mean(axis=-1, keepdims=True) + gdp.rms_norm_eps)
    norm_w = np.array(gdp.ssm_norm.weight.astype(mx.float32))
    normed = (gated / rms).reshape(b, t, h * dv) * norm_w[None, None, :]
    y_out = gdp.o_proj(mx.array(normed, dtype=x.dtype))
    mx.eval(y_out)
    return y_out, state


def test_gdp_matches_three_householder_fp32_reference():
    args = _tiny_args()
    gdp = NemochonkGDP(args)
    _randomize_model(gdp, seed=23)
    x = mx.random.normal((2, 7, args.hidden_size), dtype=mx.float32)

    ref_y, ref_s = _gdp_fp32_reference(gdp, x)
    cache = gdp_cache = ArraysCache(size=2)
    got_y = gdp(x, cache=gdp_cache)
    mx.eval(got_y, cache[0], cache[1])

    assert mx.allclose(got_y, ref_y, atol=1e-4).item()
    assert np.allclose(np.array(cache[1]), ref_s, atol=1e-4)


def test_hybrid_model_chunked_prefill_and_decode_matches_one_shot():
    ensure_registered()
    model = Model(_tiny_args(indexer_top_k=4))
    _randomize_model(model, seed=31)
    ids = [1, 5, 9, 12, 3, 7, 14, 2, 11, 6]

    full = model(mx.array([ids]))
    mx.eval(full)

    cache = model.make_cache()
    chunks = []
    for a, b in ((0, 3), (3, 4), (4, 8), (8, 9), (9, 10)):
        part = model(mx.array([ids[a:b]]), cache=cache)
        mx.eval(part)
        chunks.append(part)
    got = mx.concatenate(chunks, axis=1)
    mx.eval(got)
    assert mx.allclose(full, got, atol=1e-4).item()


def test_sparse_mqa_kq_kernels_cache_fold_trim_and_ragged_batch():
    # Real NemoChonk head geometry (Hq=16, Hkv=1, D=256, indexer 4x128) exercises
    # kq.qsa_batch_dense_attend and kq.qsa_batch_sparse_attend on the CPU path too.
    ensure_registered()
    args = _tiny_args(
        hidden_size=64,
        num_attention_heads=16,
        head_dim=256,
        v_head_dim=256,
        indexer_n_heads=4,
        indexer_head_dim=128,
        indexer_top_k=4,
    )
    attn = NemochonkSparseMQA(args)
    _randomize_model(attn, seed=41)

    x_seq = mx.random.normal((1, 9, 64), dtype=mx.float32)
    full = attn(x_seq, cache=None)
    mx.eval(full)

    c1 = NemochonkAttnCache(tail_cap=3)
    steps = []
    for t in range(9):
        y = attn(x_seq[:, t : t + 1, :], cache=c1)
        mx.eval(y)
        steps.append(y)
    stepped = mx.concatenate(steps, axis=1)
    assert mx.allclose(full, stepped, atol=1e-4).item()

    # Trim 4 tokens (crosses a tail fold boundary), then replay tokens 5..8.
    assert c1.is_trimmable()
    assert c1.trim(4) == 4
    assert c1.offset == 5
    replayed = [attn(x_seq[:, t : t + 1, :], cache=c1) for t in range(5, 9)]
    mx.eval(replayed)
    assert mx.allclose(mx.concatenate(replayed, axis=1), full[:, 5:9, :], atol=1e-4).item()

    # APC state / from_state round-trip preserves K, V, and indexer keys.
    snap = NemochonkAttnCache.from_state(c1.state, c1.meta_state)
    assert snap.offset == 9
    x_next = mx.random.normal((1, 1, 64), dtype=mx.float32)
    y_orig = attn(x_next, cache=c1)
    y_snap = attn(x_next, cache=snap)
    mx.eval(y_orig, y_snap)
    assert mx.allclose(y_orig, y_snap, atol=1e-5).item()

    # Ragged continuous batch (B=3): row 0 at len 2 (dense <= top_k=4),
    # row 1 at len 6 (sparse > 4), row 2 at len 8 (sparse > 4).
    seqs = [
        mx.random.normal((1, 2, 64), dtype=mx.float32),
        mx.random.normal((1, 6, 64), dtype=mx.float32),
        mx.random.normal((1, 8, 64), dtype=mx.float32),
    ]
    row_caches = []
    for s in seqs:
        rc = NemochonkAttnCache(tail_cap=4)
        mx.eval(attn(s, cache=rc))
        row_caches.append(rc)

    bcache = BatchNemochonkAttnCache.merge([
        NemochonkAttnCache.from_state(rc.state, rc.meta_state) for rc in row_caches
    ])
    x_step = mx.random.normal((3, 1, 64), dtype=mx.float32)
    y_batch = attn(x_step, cache=bcache)
    mx.eval(y_batch)

    for bi in range(3):
        yb_ref = attn(x_step[bi : bi + 1], cache=row_caches[bi])
        mx.eval(yb_ref)
        assert mx.allclose(y_batch[bi : bi + 1], yb_ref, atol=1e-4).item()

    for bi, expected_len in enumerate((3, 7, 9)):
        ext = bcache.extract(bi)
        assert ext.offset == expected_len


def test_shortcut_moe_bias_spaces_clamped_relu2_and_hc_fallbacks():
    # clamped_relu2(x, 16) = relu(16 * tanh(x / 16))^2, approaching 256 at +inf.
    x = mx.array([-5.0, 0.0, 3.0, 1000.0], dtype=mx.float32)
    got = np.array(clamped_relu2(x, limit=16.0))
    want_3 = (16.0 * np.tanh(3.0 / 16.0)) ** 2
    assert np.allclose(got, [0.0, 0.0, want_3, 256.0], atol=1e-4)

    # Shortcut MoE uses routed_x for routing + routed experts and shared_x for shared expert.
    for space in ("score", "logit"):
        moe = NemochonkMoE(_tiny_args(router_bias_space=space), layer_idx=2)
        _randomize_model(moe, seed=53)
        x_ffn = mx.random.normal((1, 3, 32), dtype=mx.float32)
        x_moe_a = mx.random.normal((1, 3, 32), dtype=mx.float32)
        x_moe_b = mx.random.normal((1, 3, 32), dtype=mx.float32)
        ya = moe(x_ffn, x_moe_a)
        yb = moe(x_ffn, x_moe_b)
        mx.eval(ya, yb)
        assert not mx.allclose(ya, yb, atol=1e-4).item()

    # 3-stream hyper-connection fused chain matches step-by-step write + read + norm.
    streams = (
        mx.random.normal((2, 4, 32), dtype=mx.float32),
        mx.random.normal((2, 4, 32), dtype=mx.float32),
        mx.random.normal((2, 4, 32), dtype=mx.float32),
    )
    sub = mx.random.normal((2, 4, 32), dtype=mx.float32)
    mix = mx.random.normal((3, 3), dtype=mx.float32)
    write_w = mx.random.normal((3,), dtype=mx.float32)
    read_w = mx.random.normal((3,), dtype=mx.float32)
    norm = nn.RMSNorm(32, eps=1e-5)
    norm.weight = mx.random.normal((32,), dtype=mx.float32)

    s_sep = hc_write(streams, mix, write_w, sub)
    x_sep = hc_read_norm(s_sep, read_w, norm, mx.bfloat16)
    s_fused, x_fused = hc_write_read_norm(streams, mix, write_w, sub, read_w, norm, mx.bfloat16)
    mx.eval(*s_sep, x_sep, *s_fused, x_fused)
    for a, b in zip(s_sep, s_fused):
        assert mx.allclose(a, b, atol=1e-5).item()
    assert mx.allclose(x_sep, x_fused, atol=1e-3).item()


def test_mtp_verify_rollback_and_drafter_remap():
    ensure_registered()
    args = _tiny_args()
    arrays, _ = _synthetic_gguf_arrays(args)

    # 1. Drafter remap covers blk.4 (23 block tensors + 4 nextn.* = 27) and fails closed.
    d_w, d_m, d_stats = remap_nemochonk_mtp_arrays(arrays, {}, first_mtp_block=4)
    assert d_stats["mapped"] == 27
    assert d_m == {}
    bad_arrays = dict(arrays)
    bad_arrays["blk.4.unknown_leaf.weight"] = mx.ones((4,))
    with pytest.raises(RuntimeError, match="unknown tensor"):
        remap_nemochonk_mtp_arrays(bad_arrays, {}, first_mtp_block=4)

    # 2. Target verify + rollback_speculative_cache matches fresh prefix forward
    #    for every acceptance depth (rejected = 3, 2, 1, 0 on a 4-token verify block).
    target = NemochonkSpecLM(args)
    _randomize_model(target, seed=61)
    prefix = [2, 7, 4, 9, 11]
    verify_block = [15, 3, 8, 12]
    next_tok = [[21]]

    for accepted in (0, 1, 2, 3):
        ref_cache = target.make_cache()
        mx.eval(target(mx.array([prefix + verify_block[: accepted + 1]]), cache=ref_cache).logits)
        ref_next = target(mx.array(next_tok), cache=ref_cache).logits
        mx.eval(ref_next)

        spec_cache = target.make_cache()
        mx.eval(target(mx.array([prefix]), cache=spec_cache).logits)
        vh, _, sink = target.speculative_verify_hidden(mx.array([verify_block]), spec_cache)
        mx.eval(vh)
        assert vh.shape == (1, 4, args.hidden_size)
        target.rollback_speculative_cache(spec_cache, sink, accepted, len(verify_block))
        got_next = target(mx.array(next_tok), cache=spec_cache).logits
        mx.eval(got_next)
        assert mx.allclose(got_next, ref_next, atol=1e-4).item(), f"accepted={accepted}"

    # 3. Drafter loads remapped weights cleanly with zero unfilled parameters.
    drafter = NemochonkMTPDrafter(NemochonkMTPConfig(text_config=args, block_size=4))
    _install_and_load(
        drafter,
        d_w,
        d_m,
        log=lambda _m: None,
        sanitize=False,
        fp32_keep=FP32_KEEP,
    )
    assert drafter._postnorm_feed is True
    dc = drafter.make_cache()
    assert isinstance(dc[0], NemochonkAttnCache)


def test_standalone_mtp_sidecar_loader_with_headless_trunk(tmp_path, monkeypatch):
    import gmlx.load.discovery as disc
    import gmlx.spec.mtp_load as mtp_load

    ensure_registered()
    args = _tiny_args(
        mtp_num_hidden_layers=0,
        mtp_moe_intermediate_size=0,
        mtp_has_pre_exp_norm=False,
    )
    all_arrays, _ = _synthetic_gguf_arrays(_tiny_args())
    # Keep only shared globals + blk.4.* as in Unsloth's standalone mtp-*.gguf sidecar.
    sidecar_arrays = {
        k: v
        for k, v in all_arrays.items()
        if k in ("token_embd.weight", "output.weight") or k.startswith("blk.4.")
    }
    # Give blk.4 a distinct MoE FFN width (48) so we prove sidecar_cfg wins over trunk's 0.
    sidecar_arrays["blk.4.ffn_up_exps.weight"] = mx.random.normal((6, 48, 16), scale=0.1)
    sidecar_arrays["blk.4.ffn_down_exps.weight"] = mx.random.normal((6, 16, 48), scale=0.1)
    sidecar_arrays["blk.4.ffn_up_shexp.weight"] = mx.random.normal((48, 32), scale=0.1)
    sidecar_arrays["blk.4.ffn_down_shexp.weight"] = mx.random.normal((32, 48), scale=0.1)
    mx.eval(list(sidecar_arrays.values()))
    sidecar_shapes = {k: tuple(reversed(v.shape)) for k, v in sidecar_arrays.items()}
    sidecar_meta = {
        "general.architecture": "nemochonk",
        "nemochonk.block_count": 5,
        "nemochonk.nextn_predict_layers": 1,
        "nemochonk.embedding_length": 32,
        "nemochonk.context_length": 1024,
        "nemochonk.vocab_size": VOCAB,
        "nemochonk.attention.head_count": 4,
        "nemochonk.attention.head_count_kv": [0, 0, 0, 1, 1],
        "nemochonk.attention.key_length": 16,
        "nemochonk.attention.value_length": 16,
        "nemochonk.attention.layer_norm_rms_epsilon": 1e-5,
        "nemochonk.attention.layer_norm_epsilon": 1e-6,
        "nemochonk.attention.indexer.head_count": 2,
        "nemochonk.attention.indexer.key_length": 16,
        "nemochonk.attention.indexer.top_k": 4,
        "nemochonk.feed_forward_length": [64, 0, 0, 0, 0],
        "nemochonk.expert_feed_forward_length": [0, 0, 24, 24, 48],
        "nemochonk.moe_latent_size": 16,
        "nemochonk.expert_count": 6,
        "nemochonk.expert_used_count": 2,
        "nemochonk.expert_shared_count": 1,
        "nemochonk.expert_weights_scale": 5.0,
        "nemochonk.expert_weights_norm": True,
        "nemochonk.ssm.conv_kernel": 4,
        "nemochonk.ssm.state_size": 8,
        "nemochonk.ssm.group_count": 2,
        "nemochonk.ssm.time_step_rank": 2,
        "nemochonk.ssm.inner_size": 32,
        "nemochonk.ssm.decay_min": -5.0,
        "nemochonk.ssm.householder_count": 3,
        "nemochonk.hyper_connection.count": 3,
    }
    sidecar_path = str(tmp_path / "mtp-NemoChonk-Q8_0.gguf")
    (tmp_path / "mtp-NemoChonk-Q8_0.gguf").write_bytes(b"GGUF")
    monkeypatch.setattr(
        disc, "header_meta", lambda p: {"arch": "nemochonk", "kind": "drafter"}
    )
    monkeypatch.setattr(
        mtp_load,
        "load_gguf_wire_bytes",
        lambda p, zero_copy=True: (
            dict(sidecar_arrays),
            {},
            "nemochonk",
            dict(sidecar_meta),
            dict(sidecar_shapes),
        ),
    )

    assert mtp_load._assistant_kind("nemochonk", sidecar_path) == "nemochonk"
    target = NemochonkSpecLM(args)
    _randomize_model(target, seed=67)
    target_cfg = {
        "model_type": "nemochonk",
        "num_hidden_layers": 4,
        "hidden_size": 32,
        "mtp_num_hidden_layers": 0,
        "mtp_moe_intermediate_size": 0,
    }
    drafter = mtp_load._load_assistant_drafter(
        sidecar_path, target, target_cfg, zero_copy=False, log=lambda _m: None
    )
    assert isinstance(drafter, NemochonkMTPDrafter)
    assert drafter.layers[0].has_moe is True
    assert drafter.layers[0].has_pre_exp_norm is True
    assert drafter.layers[0].mlp.shared_experts.up_proj.weight.shape == (48, 32)

    # Reset installs the quantized draft-side head copy and runs forward cleanly.
    drafter.reset(target)
    h_out = drafter._forward(
        mx.array([[3, 5]], dtype=mx.int32),
        mx.random.normal((1, 2, 32), dtype=mx.float32),
    )
    logits = drafter._lm_head_fn(drafter.norm(h_out))
    mx.eval(logits)
    assert logits.shape == (1, 2, VOCAB)

    with pytest.raises(ValueError, match="expected blk.6.nextn."):
        mtp_load._load_assistant_drafter(
            sidecar_path,
            target,
            {**target_cfg, "num_hidden_layers": 6},
            zero_copy=False,
            log=lambda _m: None,
        )
    with pytest.raises(ValueError, match="expected hidden_size 64"):
        mtp_load._load_assistant_drafter(
            sidecar_path,
            target,
            {**target_cfg, "hidden_size": 64},
            zero_copy=False,
            log=lambda _m: None,
        )


def test_opencv_bicubic_resize_patch_merger_and_vlm_forward():
    # 1. Exact parity against llama.cpp test_pixtral_resize_opencv (2x2 -> 4x4, unclipped /255).
    src_1d = np.array([[0, 255], [255, 0]], dtype=np.uint8)
    src_rgb = np.stack([src_1d, src_1d, src_1d], axis=-1)
    got = _PixtralGgufImageProcessor._resize_bicubic_opencv_u8(src_rgb, 4, 4)[:, :, 0]
    llama_ref = np.array(
        [-0.23318481, 0.16888428, 0.83111572, 1.23318481], dtype=np.float32
    )
    assert np.allclose(got[0], llama_ref, atol=1e-6)

    # Target size uses round-half-to-even + 28px (patch_size=14 * merge=2) alignment.
    proc = _PixtralGgufImageProcessor(
        image_mean=[0.5, 0.5, 0.5],
        image_std=[0.5, 0.5, 0.5],
        longest_edge=1540,
        patch_size=14,
        spatial_merge_size=2,
        resize_algo="bicubic_opencv",
    )
    h_out, w_out = proc._target_hw(2000, 1001)
    assert h_out == 1540 and w_out == 784
    assert h_out % 28 == 0 and w_out % 28 == 0

    # 2. Patch merger spatial 2x2 unfold order: [by, bx] block collects channel-major 2x2 window.
    vcfg = VisionConfig(
        hidden_size=8,
        intermediate_size=16,
        num_hidden_layers=2,
        num_attention_heads=2,
        head_dim=4,
        patch_size=2,
        image_size=16,
    )
    merger = NemochonkPatchMerger(8, 2, 2)
    # Probe all 32 unfolded elements by setting merging_layer to 4x [8, 32] identity slices.
    grid = np.arange(16 * 8, dtype=np.float32).reshape(4, 4, 8)
    flat_patches = mx.array(grid.reshape(1, 16, 8))
    want0 = grid[0:2, 0:2, :].transpose(2, 0, 1).reshape(32)
    want1 = grid[0:2, 2:4, :].transpose(2, 0, 1).reshape(32)
    for chunk_i in range(4):
        eye_slice = np.zeros((8, 32), dtype=np.float32)
        eye_slice[:, chunk_i * 8 : (chunk_i + 1) * 8] = np.eye(8, dtype=np.float32)
        merger.merging_layer.weight = mx.array(eye_slice)
        merged = np.array(merger(flat_patches, [(8, 8)]))
        assert np.allclose(merged[0], want0[chunk_i * 8 : (chunk_i + 1) * 8], atol=1e-6)
        assert np.allclose(merged[1], want1[chunk_i * 8 : (chunk_i + 1) * 8], atol=1e-6)

    # 3. Multi-image block-diagonal vision attention isolates images completely.
    vtower = VisionModel(vcfg)
    _randomize_model(vtower, seed=71)
    p1 = mx.random.normal((1, 4, 4, 3), dtype=mx.float32)
    p2a = mx.random.normal((1, 4, 4, 3), dtype=mx.float32)
    p2b = mx.random.normal((1, 4, 4, 3), dtype=mx.float32)
    _, hs_a = vtower(mx.concatenate([p1, p2a], axis=0), image_sizes=[(4, 4), (4, 4)], output_hidden_states=True)
    _, hs_b = vtower(mx.concatenate([p1, p2b], axis=0), image_sizes=[(4, 4), (4, 4)], output_hidden_states=True)
    mx.eval(hs_a[-1], hs_b[-1])
    assert mx.allclose(hs_a[-1][:, :4, :], hs_b[-1][:, :4, :], atol=1e-5).item()

    # 4. Full VLM container forward with [IMG]=10, [IMG_BREAK]=12, [IMG_END]=13.
    vlm_cfg = VLMModelConfig(
        text_config=_tiny_args(),
        vision_config=vcfg,
        image_token_index=10,
        image_token_id=10,
        image_break_token_id=12,
        image_end_token_id=13,
        spatial_merge_size=2,
        multimodal_projector_bias=True,
        has_img_break_embed=True,
    )
    vlm = VLMModel(vlm_cfg)
    _randomize_model(vlm, seed=73)
    pix = mx.random.normal((1, 3, 8, 8), dtype=mx.float32)
    prompt = mx.array([[1, 10, 10, 12, 10, 10, 13, 5]], dtype=mx.int32)
    cache = vlm.make_cache()
    out = vlm(prompt, pixel_values=pix, cache=cache, image_sizes=[(8, 8)])
    mx.eval(out.logits)
    assert out.logits.shape == (1, 8, VOCAB)
    out2 = vlm(mx.array([[6]], dtype=mx.int32), cache=cache)
    mx.eval(out2.logits)
    assert out2.logits.shape == (1, 1, VOCAB)

    # Vision mmproj remap fails closed on unrecognized tensors.
    with pytest.raises(Exception, match="has no place"):
        remap_vision_arrays({"v.unknown_extra.weight": mx.ones((4,))}, NEMOCHONK_VISION)

    # prompt_utils formats nemochonk_vl with an image block before text.
    from gmlx._vendor.mlx_vlm.prompt_utils import get_message_json

    msg = get_message_json(NEMOCHONK_VISION, "Describe this.", num_images=1)
    assert msg["role"] == "user"
    assert msg["content"][0] == {"type": "image"}
    assert msg["content"][1]["text"] == "Describe this."

    # 4-D GGML padding (Unsloth GGUFs) squeezes leading ones; normal files stay intact.
    from gmlx.load.gguf_layout import strip_ggml_4d_padding

    padded = {
        "token_embd.weight": mx.zeros((1, 1, 8, 4)),
        "output_norm.weight": mx.zeros((1, 1, 1, 4)),
        "blk.3.ffn_up_exps.weight": mx.zeros((1, 2, 8, 4)),
        "blk.3.ffn_up_exps.scales": mx.zeros((1,), dtype=mx.uint8),
    }
    padded_shapes = {
        "token_embd.weight": [4, 8, 1, 1],
        "output_norm.weight": [4, 1, 1, 1],
        "blk.3.ffn_up_exps.weight": [4, 8, 2, 1],
        "blk.0.extra_skip.weight": [4, 8, 1, 1],
    }
    assert strip_ggml_4d_padding(padded, padded_shapes) == 3
    assert padded["token_embd.weight"].shape == (8, 4)
    assert padded["output_norm.weight"].shape == (4,)
    assert padded["blk.3.ffn_up_exps.weight"].shape == (2, 8, 4)
    assert padded_shapes["output_norm.weight"] == [4]
    assert padded_shapes["blk.3.ffn_up_exps.weight"] == [4, 8, 2]
    assert padded_shapes["blk.0.extra_skip.weight"] == [4, 8]

    normal = {
        "one_row.weight": mx.zeros((1, 4)),
        "patch.weight": mx.zeros((1, 3, 2, 2)),
    }
    normal_shapes = {"one_row.weight": [4, 1], "patch.weight": [2, 2, 3, 1]}
    assert strip_ggml_4d_padding(normal, normal_shapes) == 0
    assert normal["one_row.weight"].shape == (1, 4)
    assert normal["patch.weight"].shape == (1, 3, 2, 2)


def test_thinking_markers_profile_preflight_and_mistral_multi_tool_calls():
    from gmlx._vendor.mlx_lm.tool_parsers import mistral as lm_mistral
    from gmlx._vendor.mlx_vlm.server.responses_state import ThinkingStreamState
    from gmlx._vendor.mlx_vlm.tools.extractor import process_tool_calls
    from gmlx._vendor.mlx_vlm.tools.parsers import mistral as vlm_mistral

    # 1. [THINK] / [/THINK] markers in template detection, TUI filter, and stream splitter.
    tmpl = "prefix [THINK]{{ thought }}[/THINK]{{ content }}"
    assert ("[THINK]", "[/THINK]") in thinking_budget.think_pairs_in(tmpl)

    rf = ReasoningFilter()
    spans = list(rf.feed("[THINK]step 1[/THINK]final answer")) + list(rf.flush())
    assert ("step 1", "reason") in spans
    assert ("final answer", "answer") in spans

    ts = ThinkingStreamState(enable_thinking=False)
    d1 = ts.feed("[THINK]plan")
    d2 = ts.feed(" more[/THINK]hello", last=True)
    assert (d1.reasoning or "") + (d2.reasoning or "") == "plan more"
    assert d2.content == "hello"

    # 2. Sampling profile matches NemoChonk HF model card + reasoning_effort intents.
    fam = profiles.detect_family("nemochonk")
    assert fam == "nemochonk"
    base = profiles.groups_for(fam)["sampling"]
    assert base["temperature"] == 1.0
    assert base["top_p"] == 1.0
    assert base["min_p"] == 0.005
    assert base["thinking_start_token"] == "[THINK]"
    assert base["thinking_end_token"] == "[/THINK]"
    assert profiles.groups_for(fam, "reasoning-max")["chat_template_kwargs"] == {
        "reasoning_effort": "max"
    }

    # 3. Mistral tool parser handles multiple same-line [TOOL_CALLS], nested braces,
    #    and hyphenated/dotted function names in both mlx_vlm and mlx_lm copies.
    multi = (
        'Let me check.[TOOL_CALLS]get-weather[ARGS]{"city": "Paris", "opts": {"unit": "C"}}'
        '[TOOL_CALLS]math.add[ARGS]{"a": 2, "b": 3}'
    )
    res = process_tool_calls(multi, vlm_mistral, tools=None)
    assert res.remaining_text == "Let me check."
    assert len(res.calls) == 2
    assert res.calls[0]["function"]["name"] == "get-weather"
    assert '"Paris"' in res.calls[0]["function"]["arguments"]
    assert res.calls[1]["function"]["name"] == "math.add"

    lm_parsed = lm_mistral.parse_tool_call(
        'get-weather[ARGS]{"city": "Paris"}[TOOL_CALLS]math.add[ARGS]{"a": 1}'
    )
    assert isinstance(lm_parsed, list) and len(lm_parsed) == 2
    assert lm_parsed[0]["name"] == "get-weather"
    assert lm_parsed[1]["name"] == "math.add"

    v3_res = process_tool_calls(
        '[TOOL_CALLS] [{"name": "lookup", "arguments": {"q": "mlx"}}]',
        vlm_mistral,
        tools=None,
    )
    assert len(v3_res.calls) == 1
    assert v3_res.calls[0]["function"]["name"] == "lookup"

    # 4. Serve mem_preflight prices NemoChonk's GDP states + MQA KV + indexer pools.
    ensure_registered()
    model = Model(_tiny_args())
    cfg_costs = mp.kv_layer_costs(model, bytes_per_elem=2.0)
    stack_geo = mp.stack_geometry(model, model.make_cache())
    stack_costs = mp.kv_layer_costs(model, bytes_per_elem=2.0, geometry=stack_geo)
    assert cfg_costs == stack_costs
    assert mp.per_token_bytes(cfg_costs) == 64.0 + 32.0


@pytest.mark.skipif(
    os.environ.get("KQUANT_FORCE_CPU") == "1" or not _real_apple_gpu(),
    reason="real Apple GPU required for Metal JIT kernel parity",
)
def test_metal_hc_and_gdp_fused_kernels_match_cpu_reference():
    prev = mx.default_device()
    try:
        args = _tiny_args(
            hidden_size=256,
            ssm_n_group=4,
            ssm_state_size=128,
            ssm_time_step_rank=4,
            ssm_inner_size=256,
            ssm_householder_count=3,
        )
        mx.set_default_device(mx.cpu)
        gdp = NemochonkGDP(args)
        _randomize_model(gdp, seed=83)
        x_step = mx.random.normal((2, 4, 256), dtype=mx.bfloat16)

        # CPU reference via NemochonkGDP.__call__ (eager conv + gdp_scan)
        cache_cpu = ArraysCache(size=2)
        y_cpu = gdp(x_step, cache=cache_cpu)
        mx.eval(y_cpu, cache_cpu[0], cache_cpu[1])

        # GPU fused 1-dispatch block kernel (T=4 verify + state_mid snapshot)
        mx.set_default_device(mx.gpu)
        xq, xk, xv = gdp._project_qkv(x_step)
        alpha, b_logit = gdp._project_ab(x_step)
        gate = gdp.gate_proj(x_step)
        y_raw_gpu, conv_gpu_out, state_gpu_out, state_mid = gdp_decode_fused_block(
            xq,
            xk,
            xv,
            None,
            gdp.conv1d.weight,
            alpha,
            gdp.dt_bias,
            gdp.ssm_a,
            b_logit,
            gate,
            None,
            gdp.ssm_norm.weight,
            decay_min=gdp.decay_min,
            q_scale=gdp.q_scale,
            l2_eps=gdp.l2_eps,
            norm_eps=gdp.rms_norm_eps,
            num_heads=gdp.num_heads,
            qk_head_dim=gdp.qk_head_dim,
            v_head_dim=gdp.v_head_dim,
            num_householder=gdp.num_householder,
            conv_kernel=gdp.conv_kernel,
        )
        y_gpu = gdp.o_proj(y_raw_gpu)
        mx.eval(y_gpu, conv_gpu_out, state_gpu_out, state_mid)
        assert mx.allclose(y_gpu.astype(mx.float32), y_cpu.astype(mx.float32), atol=2e-2).item()
        assert mx.allclose(state_gpu_out, cache_cpu[1], atol=1e-2).item()
        assert state_mid.shape == (3, 2, 4, 64, 128)

        # GPU 3-stream hc_kernels (all 11 variants at D=256 and D=3072, bf16 and f16)
        # vs compiled fp32 reference, plus guard fallback at D=128 (not a multiple of 256).
        for dim, dt in ((256, mx.bfloat16), (3072, mx.bfloat16), (256, mx.float16), (128, mx.bfloat16)):
            tol = 1e-2 if dt == mx.bfloat16 else 2e-3
            h_in = mx.random.normal((2, 3, dim), dtype=dt)
            streams = (
                mx.random.normal((2, 3, dim), dtype=mx.float32),
                mx.random.normal((2, 3, dim), dtype=mx.float32),
                mx.random.normal((2, 3, dim), dtype=mx.float32),
            )
            sub1 = mx.random.normal((2, 3, dim), dtype=dt)
            sub2 = mx.random.normal((2, 3, dim), dtype=dt)
            mix = mx.random.normal((3, 3), dtype=mx.float32)
            ww = mx.random.normal((3,), dtype=mx.float32)
            rw1 = mx.random.normal((3,), dtype=mx.float32)
            rw2 = mx.random.normal((3,), dtype=mx.float32)
            norm1 = nn.RMSNorm(dim, eps=1e-5)
            norm2 = nn.RMSNorm(dim, eps=1e-5)
            norm1.weight = mx.random.normal((dim,), dtype=dt)
            norm2.weight = mx.random.normal((dim,), dtype=dt)

            mx.set_default_device(mx.gpu)
            ir1_g = hc_init_read_norm(h_in, rw1, norm1, dt)
            ir2_g = hc_init_read2_norm(h_in, rw1, norm1, rw2, norm2, dt)
            r1_g = hc_read_norm(streams, rw1, norm1, dt)
            r2_g = hc_read2_norm(streams, rw1, norm1, rw2, norm2, dt)
            w_g = hc_write(streams, mix, ww, sub1)
            wr1_g = hc_write_read_norm(streams, mix, ww, sub1, rw1, norm1, dt)
            wr2_g = hc_write_read2_norm(streams, mix, ww, sub1, rw1, norm1, rw2, norm2, dt)
            w2r1_g = hc_write2_read_norm(streams, mix, ww, sub1, sub2, rw1, norm1, dt)
            w2r2_g = hc_write2_read2_norm(streams, mix, ww, sub1, sub2, rw1, norm1, rw2, norm2, dt)
            wh_g = hc_write_head_norm(streams, mix, ww, sub1, rw1, norm1, dt)
            w2h_g = hc_write2_head_norm(streams, mix, ww, sub1, sub2, rw1, norm1, dt)
            mx.eval(
                *ir1_g[0], ir1_g[1], *ir2_g[0], ir2_g[1], ir2_g[2], r1_g, *r2_g,
                *w_g, *wr1_g[0], wr1_g[1], *wr2_g[0], wr2_g[1], wr2_g[2],
                *w2r1_g[0], w2r1_g[1], *w2r2_g[0], w2r2_g[1], w2r2_g[2], wh_g, w2h_g,
            )

            mx.set_default_device(mx.cpu)
            ir1_c = hc_init_read_norm(h_in, rw1, norm1, dt)
            ir2_c = hc_init_read2_norm(h_in, rw1, norm1, rw2, norm2, dt)
            r1_c = hc_read_norm(streams, rw1, norm1, dt)
            r2_c = hc_read2_norm(streams, rw1, norm1, rw2, norm2, dt)
            w_c = hc_write(streams, mix, ww, sub1)
            wr1_c = hc_write_read_norm(streams, mix, ww, sub1, rw1, norm1, dt)
            wr2_c = hc_write_read2_norm(streams, mix, ww, sub1, rw1, norm1, rw2, norm2, dt)
            w2r1_c = hc_write2_read_norm(streams, mix, ww, sub1, sub2, rw1, norm1, dt)
            w2r2_c = hc_write2_read2_norm(streams, mix, ww, sub1, sub2, rw1, norm1, rw2, norm2, dt)
            wh_c = hc_write_head_norm(streams, mix, ww, sub1, rw1, norm1, dt)
            w2h_c = hc_write2_head_norm(streams, mix, ww, sub1, sub2, rw1, norm1, dt)
            mx.eval(
                *ir1_c[0], ir1_c[1], *ir2_c[0], ir2_c[1], ir2_c[2], r1_c, *r2_c,
                *w_c, *wr1_c[0], wr1_c[1], *wr2_c[0], wr2_c[1], wr2_c[2],
                *w2r1_c[0], w2r1_c[1], *w2r2_c[0], w2r2_c[1], w2r2_c[2], wh_c, w2h_c,
            )

            for gs, cs in (
                (ir1_g[0], ir1_c[0]),
                (ir2_g[0], ir2_c[0]),
                (w_g, w_c),
                (wr1_g[0], wr1_c[0]),
                (wr2_g[0], wr2_c[0]),
                (w2r1_g[0], w2r1_c[0]),
                (w2r2_g[0], w2r2_c[0]),
            ):
                for a, b in zip(gs, cs):
                    assert mx.allclose(a, b, atol=1e-4).item()
            for ga, ca in (
                (ir1_g[1], ir1_c[1]),
                (ir2_g[1], ir2_c[1]),
                (ir2_g[2], ir2_c[2]),
                (r1_g, r1_c),
                (r2_g[0], r2_c[0]),
                (r2_g[1], r2_c[1]),
                (wr1_g[1], wr1_c[1]),
                (wr2_g[1], wr2_c[1]),
                (wr2_g[2], wr2_c[2]),
                (w2r1_g[1], w2r1_c[1]),
                (w2r2_g[1], w2r2_c[1]),
                (w2r2_g[2], w2r2_c[2]),
                (wh_g, wh_c),
                (w2h_g, w2h_c),
            ):
                assert mx.allclose(ga.astype(mx.float32), ca.astype(mx.float32), atol=tol).item()

        # Lazy rollback_verify_sink parity against step-by-step single-token GDP
        # for every keep in 0..5, both from empty cache and pre-populated conv/ssm state.
        mx.set_default_device(mx.gpu)
        gdp_bf = NemochonkGDP(args)
        _randomize_model(gdp_bf, seed=85)
        gdp_bf.load_weights(
            [
                (
                    k,
                    v.astype(mx.bfloat16)
                    if not (k.endswith("ssm_a") or k.endswith("dt_bias"))
                    else v,
                )
                for k, v in tree_flatten(gdp_bf.parameters())
            ]
        )
        gdp_bf.eval()
        x_ver = mx.random.normal((1, 5, 256), dtype=mx.bfloat16)
        x_pre_gdp = mx.random.normal((1, 2, 256), dtype=mx.bfloat16)
        mx.eval(x_ver, x_pre_gdp, gdp_bf.parameters())
        for seed_pre in (False, True):
            c_init = ArraysCache(size=2)
            if seed_pre:
                mx.eval(gdp_bf(x_pre_gdp, cache=c_init), c_init[0], c_init[1])
            for keep in range(6):
                c_step = ArraysCache(size=2)
                c_roll = ArraysCache(size=2)
                if c_init[0] is not None:
                    c_step[0], c_step[1] = mx.array(c_init[0]), mx.array(c_init[1])
                    c_roll[0], c_roll[1] = mx.array(c_init[0]), mx.array(c_init[1])
                for j in range(keep):
                    mx.eval(gdp_bf(x_ver[:, j : j + 1], cache=c_step), c_step[0], c_step[1])
                sink: list = []
                y_v = gdp_bf(x_ver, cache=c_roll, ssm_verify_sink=sink)
                assert "fused" in sink[-1]
                rollback_verify_sink(sink, keep)
                mx.eval(y_v)
                if keep == 0 and not seed_pre:
                    assert c_roll[0] is None and c_roll[1] is None
                else:
                    mx.eval(c_roll[0], c_roll[1])
                    assert mx.allclose(
                        c_roll[0].astype(mx.float32),
                        c_step[0].astype(mx.float32),
                        atol=5e-2,
                    ).item()
                    assert mx.allclose(c_roll[1], c_step[1], atol=2e-2).item()

        # rollback_verify_sink restores ArraysCache._lengths_advance / _left_padding_advance.
        c_adv = ArraysCache(size=2)
        c_adv.lengths = mx.array([20], dtype=mx.int32)
        c_adv.left_padding = mx.array([4], dtype=mx.int32)
        c_adv._lengths_advance = 3
        c_adv._left_padding_advance = 1
        z_qkv = mx.zeros((1, 4, 4), dtype=mx.float32)
        fake_fused = (None, None, z_qkv, z_qkv, z_qkv, None, None, [None] * 4, 4, 3)
        for keep, exp in ((0, 0), (2, 2), (4, 4)):
            c_adv.advance(4)
            rollback_verify_sink(
                [{"cache": c_adv, "pre_adv": (3, 1), "fused": fake_fused}], keep
            )
            assert c_adv._lengths_advance == 3 + exp
            assert c_adv._left_padding_advance == 1 + exp
        c_adv.advance(4)
        rollback_verify_sink(
            [{"cache": c_adv, "pre_adv": (3, 1), "pre": (None, None), "states": [(None, None)] * 5}],
            2,
        )
        assert c_adv._lengths_advance == 5
        assert c_adv._left_padding_advance == 3
        c_adv.advance(4)
        rollback_verify_sink(
            [{"cache": c_adv, "pre_adv": (3, 1), "pre": (None, None), "inputs": mx.zeros((1, 4, 1)), "mask": None, "layer": lambda x, mask=None, cache=None: cache.advance(int(x.shape[1]))}],
            1,
        )
        assert c_adv._lengths_advance == 4
        assert c_adv._left_padding_advance == 2

        # GPU Sparse MQA past top_k=512 (exercises dsa_indexer_score_decode,
        # dsa_topk_indices, qsa_batch_sparse_select, and qsa_batch_sparse_attend).
        s_args = _tiny_args(
            hidden_size=256,
            num_attention_heads=4,
            head_dim=256,
            v_head_dim=256,
            indexer_n_heads=4,
            indexer_head_dim=128,
            indexer_top_k=512,
        )
        mx.set_default_device(mx.gpu)
        mqa = NemochonkSparseMQA(s_args)
        _randomize_model(mqa, seed=89)
        mqa.load_weights(
            [
                (k, v.astype(mx.bfloat16) if v.ndim >= 2 else v)
                for k, v in tree_flatten(mqa.parameters())
            ]
        )
        mqa.eval()
        mx.eval(mqa.parameters())
        c_gpu = NemochonkAttnCache()
        x_pre = mx.random.normal((1, 560, 256), dtype=mx.bfloat16)
        y_pre = mqa(x_pre, cache=c_gpu)
        x_dec = mx.random.normal((1, 1, 256), dtype=mx.bfloat16)
        y_dec = mqa(x_dec, cache=c_gpu)
        mx.eval(y_pre, y_dec)
        assert y_dec.shape == (1, 1, 256)
        assert bool(mx.all(mx.isfinite(y_dec)).item())

        # Numerical parity of GPU sparse MQA against CPU reference on identical cache state.
        c_cpu = NemochonkAttnCache.from_state(c_gpu.state, c_gpu.meta_state)
        c_cpu.trim(1)
        mx.set_default_device(mx.cpu)
        y_cpu_dec = mqa(x_dec, cache=c_cpu)
        mx.eval(y_cpu_dec)
        assert mx.allclose(
            y_dec.astype(mx.float32), y_cpu_dec.astype(mx.float32), atol=5e-2
        ).item()

        # Batched B=2 sparse decode past top_k=512 matches single-row decode.
        mx.set_default_device(mx.gpu)
        c_b0 = NemochonkAttnCache.from_state(c_gpu.state, c_gpu.meta_state)
        c_b1 = NemochonkAttnCache.from_state(c_gpu.state, c_gpu.meta_state)
        c_b0.trim(1)
        c_b1.trim(1)
        bc = BatchNemochonkAttnCache.merge([c_b0, c_b1])
        x_b = mx.concatenate([x_dec, x_dec], axis=0)
        y_b = mqa(x_b, cache=bc)
        mx.eval(y_b)
        assert y_b.shape == (2, 1, 256)
        assert bool(mx.all(mx.isfinite(y_b)).item())
        assert mx.allclose(
            y_b[0:1].astype(mx.float32), y_dec.astype(mx.float32), atol=2e-2
        ).item()
        assert mx.allclose(
            y_b[1:2].astype(mx.float32), y_dec.astype(mx.float32), atol=2e-2
        ).item()
    finally:
        mx.set_default_device(prev)


def test_nemochonk_skinny_linear_router_and_switch_guards(monkeypatch):
    # 1. _SkinnyRowLinear installation and guard fallbacks.
    args = _tiny_args()
    model = Model(args)
    _randomize_model(model, seed=101)
    model.load_weights(
        [
            (k, v.astype(mx.bfloat16) if model.cast_predicate(k) else v)
            for k, v in tree_flatten(model.parameters())
        ]
    )
    install_row_fusion(model, "nemochonk")
    assert isinstance(model.lm_head, _SkinnyRowLinear)
    assert isinstance(model.layers[0].self_attn.q_proj, _SkinnyRowLinear)
    assert isinstance(model.layers[0].self_attn._ab_fused, _SkinnyRowLinear)
    assert isinstance(model.layers[3].self_attn._kvi_fused, _SkinnyRowLinear)
    # fp32 weights_proj must stay nn.Linear (not half-precision).
    assert type(model.layers[3].self_attn.indexer.weights_proj) is nn.Linear

    # Test every _SkinnyRowLinear guard edge (K % 4 != 0, bias, dtype mismatch, rows > 1, training, env=0).
    lin = nn.Linear(32, 16, bias=False)
    lin.weight = mx.random.normal((16, 32), dtype=mx.bfloat16)
    lin.__class__ = _SkinnyRowLinear
    lin.eval()
    x1 = mx.random.normal((1, 1, 32), dtype=mx.bfloat16)
    x4 = mx.random.normal((1, 4, 32), dtype=mx.bfloat16)
    x_f32 = x1.astype(mx.float32)
    ref1 = x1 @ lin.weight.T
    ref4 = x4 @ lin.weight.T
    ref_f32 = x_f32 @ lin.weight.T
    y1 = lin(x1)
    y4 = lin(x4)
    y_f32 = lin(x_f32)
    monkeypatch.setenv("GMLX_KQ_SKINNY", "0")
    y_off = lin(x1)
    monkeypatch.delenv("GMLX_KQ_SKINNY")
    lin.train(True)
    y_tr = lin(x1)
    lin.eval()
    lin_odd = nn.Linear(30, 16, bias=False)
    lin_odd.weight = mx.random.normal((16, 30), dtype=mx.bfloat16)
    lin_odd.__class__ = _SkinnyRowLinear
    lin_odd.eval()
    x_odd = mx.random.normal((1, 1, 30), dtype=mx.bfloat16)
    y_odd = lin_odd(x_odd)
    lin_bias = nn.Linear(32, 16, bias=True)
    lin_bias.weight = mx.array(lin.weight)
    lin_bias.bias = mx.ones((16,), dtype=mx.bfloat16)
    lin_bias.__class__ = _SkinnyRowLinear
    lin_bias.eval()
    y_bias = lin_bias(x1)
    mx.eval(ref1, ref4, ref_f32, y1, y4, y_f32, y_off, y_tr, y_odd, y_bias)
    assert mx.allclose(y1.astype(mx.float32), ref1.astype(mx.float32), atol=2e-2).item()
    assert mx.allclose(y4.astype(mx.float32), ref4.astype(mx.float32), atol=2e-2).item()
    assert mx.allclose(y_f32, ref_f32, atol=2e-2).item()
    assert mx.allclose(y_off.astype(mx.float32), ref1.astype(mx.float32), atol=2e-2).item()
    assert mx.allclose(y_tr.astype(mx.float32), ref1.astype(mx.float32), atol=2e-2).item()
    assert mx.allclose(y_odd.astype(mx.float32), (x_odd @ lin_odd.weight.T).astype(mx.float32), atol=2e-2).item()
    assert mx.allclose(y_bias.astype(mx.float32), (ref1 + lin_bias.bias).astype(mx.float32), atol=2e-2).item()

    # 2. NemochonkMoEGate fused router (1..6 matmul_topk, 7..16 skinny+topk, >16 topk, logit-space fallback, scale=0/1/3.16).
    for bias_space in ("score", "logit"):
        for scale in (0.0, 1.0, 3.16):
            for t_rows in (1, 4, 6, 7, 8, 16, 20):
                g_args = _tiny_args(
                    hidden_size=32,
                    num_experts=16,
                    num_experts_per_tok=4,
                    router_bias_space=bias_space,
                    routed_scaling_factor=scale,
                )
                gate = NemochonkMoEGate(g_args)
                gate.eval()
                gate.weight = mx.random.normal((16, 32), key=mx.random.key(11), dtype=mx.float32) * 0.2
                gate.e_score_correction_bias = mx.random.normal((16,), key=mx.random.key(13), dtype=mx.float32) * 0.1
                gx = mx.random.normal((1, t_rows, 32), key=mx.random.key(17 + t_rows), dtype=mx.bfloat16)
                monkeypatch.setenv("GMLX_FUSED_MOE_ROUTER", "0")
                ref_i, ref_s = gate(gx)
                monkeypatch.setenv("GMLX_FUSED_MOE_ROUTER", "1")
                got_i, got_s = gate(gx)
                mx.eval(ref_i, ref_s, got_i, got_s)
                # Compare score sums over sorted expert selections (tie-safe order check).
                for r in range(t_rows):
                    rs = {int(i): float(s) for i, s in zip(ref_i[0, r].tolist(), ref_s[0, r].tolist())}
                    gs = {int(i): float(s) for i, s in zip(got_i[0, r].tolist(), got_s[0, r].tolist())}
                    assert set(rs) == set(gs)
                    for k_e in rs:
                        assert abs(rs[k_e] - gs[k_e]) < 5e-3

    # 3. NemochonkSwitchMLP fast qmv (< _FAST_QMV_MAX_PAIRS) vs sorted + tile_maps + gather_mix (>= _FAST_QMV_MAX_PAIRS).
    from mlx_kquant.nn import KQuantSwitchLinear
    from gmlx.models.nemochonk.model import _FAST_QMV_MAX_PAIRS

    w1_q, s1_q = _pack_mxfp4_wire_blocks((16, 64), 32, seed=21)
    w2_q, s2_q = _pack_mxfp4_wire_blocks((16, 32), 64, seed=23)
    sw = NemochonkSwitchMLP(32, 64, 16, activation=nn.ReLU(), bias=False)
    sw.fc1 = KQuantSwitchLinear(16, 64, 32, False, "mxfp4")
    sw.fc2 = KQuantSwitchLinear(16, 32, 64, False, "mxfp4")
    sw.fc1.weight, sw.fc1.scales = w1_q, s1_q
    sw.fc2.weight, sw.fc2.scales = w2_q, s2_q
    sw.eval()

    for t_rows in (4, 9, 10, 14, 24):  # 9*8=72 (<80), 10*8=80 (>=80), 14*8=112, 24*8=192
        sx = mx.random.normal((1, t_rows, 32), key=mx.random.key(29), dtype=mx.bfloat16)
        s_idx = mx.broadcast_to(mx.arange(8, dtype=mx.uint32)[None, None, :], (1, t_rows, 8))
        s_sc = mx.full((1, t_rows, 8), 0.125, dtype=mx.float32)
        monkeypatch.setenv("GMLX_FUSED_MOE", "1")
        y_fast = sw(sx, s_idx, s_sc)
        monkeypatch.setenv("GMLX_FUSED_MOE", "0")
        y_slow = sw(sx, s_idx, s_sc)
        mx.eval(y_fast, y_slow)
        assert mx.allclose(y_fast.astype(mx.float32), y_slow.astype(mx.float32), atol=3e-2).item()

    # GPU parity for _SkinnyRowLinear, NemochonkMoEGate, and NemochonkSwitchMLP when real GPU is available.
    if os.environ.get("KQUANT_FORCE_CPU") != "1" and _real_apple_gpu():
        prev = mx.default_device()
        try:
            mx.set_default_device(mx.gpu)
            y_gpu = lin(x1)
            mx.eval(y_gpu)
            assert mx.allclose(y_gpu.astype(mx.float32), ref1.astype(mx.float32), atol=2e-2).item()
            for t_rows in (1, 4, 6, 7, 8, 16, 20):
                gate_g = NemochonkMoEGate(
                    _tiny_args(hidden_size=32, num_experts=16, num_experts_per_tok=4)
                )
                gate_g.eval()
                gate_g.weight = mx.random.normal((16, 32), key=mx.random.key(31), dtype=mx.float32) * 0.2
                gate_g.e_score_correction_bias = mx.zeros((16,), dtype=mx.float32)
                gx_g = mx.random.normal((1, t_rows, 32), key=mx.random.key(33 + t_rows), dtype=mx.bfloat16)
                monkeypatch.setenv("GMLX_FUSED_MOE_ROUTER", "0")
                gi_ref, gs_ref = gate_g(gx_g)
                monkeypatch.setenv("GMLX_FUSED_MOE_ROUTER", "1")
                monkeypatch.setenv("GMLX_KQ_SKINNY", "1")
                gi_got, gs_got = gate_g(gx_g)
                mx.eval(gi_ref, gs_ref, gi_got, gs_got)
                for r in range(t_rows):
                    assert set(gi_ref[0, r].tolist()) == set(gi_got[0, r].tolist())
                    assert abs(float(gs_ref[0, r].sum().item()) - float(gs_got[0, r].sum().item())) < 1e-2
            # Verify GMLX_KQ_SKINNY=0 bypasses skinny_matmul on the 7..16 router branch.
            monkeypatch.setenv("GMLX_KQ_SKINNY", "0")
            from gmlx.models.nemochonk import model as _nc_mod

            orig_ops = dict(_nc_mod._KQ_OPS_CACHE)

            def _no_skinny(*_a, **_kw):
                raise AssertionError("skinny_matmul must not run when GMLX_KQ_SKINNY=0")

            monkeypatch.setattr(_nc_mod, "_KQ_OPS_CACHE", {**orig_ops, "skinny_matmul": _no_skinny})
            gate_8 = NemochonkMoEGate(
                _tiny_args(hidden_size=32, num_experts=16, num_experts_per_tok=4)
            )
            gate_8.eval()
            gx_8 = mx.random.normal((1, 8, 32), key=mx.random.key(99), dtype=mx.bfloat16)
            gi_8, gs_8 = gate_8(gx_8)
            mx.eval(gi_8, gs_8)
            monkeypatch.setattr(_nc_mod, "_KQ_OPS_CACHE", orig_ops)
            monkeypatch.setenv("GMLX_KQ_SKINNY", "1")
            for t_rows in (4, 9, 10, 14, 24):
                sx_g = mx.random.normal((1, t_rows, 32), key=mx.random.key(41 + t_rows), dtype=mx.bfloat16)
                si_g = mx.broadcast_to(mx.arange(8, dtype=mx.uint32)[None, None, :], (1, t_rows, 8))
                sc_g = mx.full((1, t_rows, 8), 0.125, dtype=mx.float32)
                monkeypatch.setenv("GMLX_FUSED_MOE", "1")
                assert sw._fast_qmv_ok(sx_g, si_g) is (t_rows * 8 < _FAST_QMV_MAX_PAIRS)
                yg_fast = sw(sx_g, si_g, sc_g)
                monkeypatch.setenv("GMLX_FUSED_MOE", "0")
                yg_slow = sw(sx_g, si_g, sc_g)
                mx.eval(yg_fast, yg_slow)
                assert mx.allclose(yg_fast.astype(mx.float32), yg_slow.astype(mx.float32), atol=3e-2).item()

            # Verify sorted gather_mix / gather_qmm_seg stay off when _kq_cpu_only is set.
            from gmlx.models.nemochonk import model as _m
            sx_big = mx.random.normal((1, 24, 32), key=mx.random.key(77), dtype=mx.bfloat16)
            si_big = mx.broadcast_to(mx.arange(8, dtype=mx.uint32)[None, None, :], (1, 24, 8))
            sc_big = mx.full((1, 24, 8), 0.125, dtype=mx.float32)
            called = {"sorted": False}
            orig_sorted = _m._sorted_rows
            def spy_sorted(*args, **kwargs):
                called["sorted"] = True
                return orig_sorted(*args, **kwargs)
            monkeypatch.setenv("GMLX_FUSED_MOE", "1")
            monkeypatch.setenv("GMLX_MOE_MIX_PREFILL", "1")
            monkeypatch.setattr(_m, "_sorted_rows", spy_sorted)
            sw._kq_cpu_only = True
            try:
                y_cpu_flag = sw(sx_big, si_big, sc_big)
                mx.eval(y_cpu_flag)
            finally:
                delattr(sw, "_kq_cpu_only")
            monkeypatch.setattr(_m, "_sorted_rows", orig_sorted)
            assert called["sorted"] is False

            # Fast-path guards on NemochonkSwitchMLP._fast_qmv_ok: _kq_cpu_only,
            # _kq_lora, _kq_arena_rows, _gmlx_site_name, out_scale, training.
            monkeypatch.setenv("GMLX_FUSED_MOE", "1")
            sx_small = mx.random.normal((1, 2, 32), dtype=mx.bfloat16)
            si_small = mx.broadcast_to(mx.arange(8, dtype=mx.uint32)[None, None, :], (1, 2, 8))
            assert sw._fast_qmv_ok(sx_small, si_small) is True
            sw._kq_cpu_only = True
            assert sw._fast_qmv_ok(sx_small, si_small) is False
            delattr(sw, "_kq_cpu_only")
            sw.fc1._kq_lora = object()
            assert sw._fast_qmv_ok(sx_small, si_small) is False
            delattr(sw.fc1, "_kq_lora")
            sw.fc1._gmlx_site_name = "site"
            assert sw._fast_qmv_ok(sx_small, si_small) is False
            delattr(sw.fc1, "_gmlx_site_name")
            sw.fc1["out_scale"] = mx.ones((1,), dtype=mx.float32)
            assert sw._fast_qmv_ok(sx_small, si_small) is False
            del sw.fc1["out_scale"]
            # Arena rows allow wide indices through _fast_qmv_ok and skip sorted gather_mix.
            si_wide = mx.broadcast_to(mx.arange(8, dtype=mx.uint32)[None, None, :], (1, 24, 8))
            assert sw._fast_qmv_ok(mx.zeros((1, 24, 32), dtype=mx.bfloat16), si_wide) is False
            sw._kq_arena_rows = True
            assert sw._fast_qmv_ok(mx.zeros((1, 24, 32), dtype=mx.bfloat16), si_wide) is True
            delattr(sw, "_kq_arena_rows")
            # HC JIT disable + mismatched norm eps + training fallback.
            monkeypatch.setenv("GMLX_NEMOCHONK_HC_JIT", "0")
            s3 = tuple(mx.random.normal((1, 2, 256), dtype=mx.float32) for _ in range(3))
            n_a, n_b = nn.RMSNorm(256, eps=1e-5), nn.RMSNorm(256, eps=1e-6)
            rw_t = mx.ones((3,), dtype=mx.float32) / 3.0
            o_off = hc_read2_norm(s3, rw_t, n_a, rw_t, n_b, mx.bfloat16)
            monkeypatch.delenv("GMLX_NEMOCHONK_HC_JIT")
            o_tr = hc_read2_norm(s3, rw_t, n_a, rw_t, n_a, mx.bfloat16, training=True)
            mx.eval(*o_off, *o_tr)
            assert o_off[0].shape == (1, 2, 256) and o_tr[0].shape == (1, 2, 256)
        finally:
            mx.set_default_device(prev)

    # NemochonkSwitchMLP._kq_mix_scores contract + NemochonkMoE unmixed fallback (streaming).
    assert NemochonkSwitchMLP._kq_mix_scores is True
    moe = NemochonkMoE(_tiny_args(), layer_idx=2)
    _randomize_model(moe, seed=107)
    moe.eval()
    # Simulate a _CPUOffload wrapper returning unmixed (B, T, k, latent).
    orig_sw = moe.switch_mlp
    moe.switch_mlp = lambda z, inds, scores=None: orig_sw(z, inds, scores=None)
    mx_in = mx.random.normal((1, 2, 32), dtype=mx.float32)
    sh_out, rt_out = moe._call_parts(mx_in, mx_in)
    mx.eval(sh_out, rt_out)
    assert sh_out.shape == (1, 2, 32) and rt_out.shape == (1, 2, 32)

    # Negative trim clamp and non-sync memory_profile on NemochonkAttnCache.
    c_neg = NemochonkAttnCache()
    c_neg.append(
        mx.zeros((1, 1, 4, 16), dtype=mx.bfloat16),
        mx.zeros((1, 1, 4, 16), dtype=mx.bfloat16),
        mx.zeros((1, 4, 16), dtype=mx.bfloat16),
    )
    assert c_neg.trim(-5) == 0 and c_neg.offset == 4
    assert c_neg.memory_profile() is None
    bc_neg = BatchNemochonkAttnCache([c_neg])
    assert bc_neg.trim(-3) == 0 and c_neg.offset == 4


def test_nemochonk_mtp_ladder_head_subset_and_accept_ahead(monkeypatch):
    import gmlx.spec.mtp_load as mtp_load

    assert "nemochonk" in arch_table.IMAGE_ROW_DRAFT_MODEL_TYPES

    # 1. Confidence ladder and default block size parsing.
    monkeypatch.delenv("GMLX_NEMOCHONK_MTP_BLOCK", raising=False)
    monkeypatch.delenv("GMLX_NEMOCHONK_MTP_LADDER", raising=False)
    assert draft_ladder() == ((0.9, 4), (0.5, 2), (0.0, 1))
    assert default_block_size() == 5
    monkeypatch.setenv("GMLX_NEMOCHONK_MTP_LADDER", "0")
    assert draft_ladder() == ()
    assert default_block_size() == 4
    monkeypatch.setenv("GMLX_NEMOCHONK_MTP_BLOCK", "3")
    assert default_block_size() == 3
    monkeypatch.delenv("GMLX_NEMOCHONK_MTP_BLOCK")
    monkeypatch.delenv("GMLX_NEMOCHONK_MTP_LADDER")

    # 2. Large-vocab synthetic target for head_subset, q4_0 _kq_head slicing,
    #    lazy draft_eval_state (no tail fold), accept_ahead hit/miss/drop.
    big_vocab = 512
    args = _tiny_args(vocab_size=big_vocab)
    target = NemochonkSpecLM(args)
    _randomize_model(target, seed=111)
    target.load_weights(
        [
            (k, v.astype(mx.bfloat16) if target.cast_predicate(k) else v)
            for k, v in tree_flatten(target.parameters())
        ]
    )
    install_row_fusion(target, "nemochonk")
    target.eval()
    drafter = NemochonkMTPDrafter(NemochonkMTPConfig(text_config=args, block_size=5))
    _randomize_model(drafter, seed=113)
    drafter.load_weights(
        [
            (k, v.astype(mx.bfloat16) if v.dtype == mx.float32 and v.ndim >= 2 else v)
            for k, v in tree_flatten(drafter.parameters())
        ]
    )
    drafter.eval()

    # Verify default="q4" attaches _kq_head with q4_0 codec and _head_rows_fast matches full head.
    monkeypatch.delenv("GMLX_DRAFT_HEAD", raising=False)
    mtp_load._patch_draft_head_quantized(drafter, default="q4")
    drafter.reset(target)
    kq_head = getattr(drafter._lm_head_fn, "_kq_head", None)
    assert kq_head is not None and kq_head[2] == "q4_0"
    assert drafter._head_vocab_size() == big_vocab

    h_probe = mx.random.normal((1, 1, args.hidden_size), dtype=mx.bfloat16)
    full_lg = drafter._lm_head_fn(h_probe)
    sliced_lg = drafter._head_rows_fast(drafter._lm_head_fn, h_probe, 128, 384)
    mx.eval(full_lg, sliced_lg)
    assert sliced_lg is not None and sliced_lg.shape == (1, 1, 256)
    assert mx.allclose(sliced_lg[..., :128], full_lg[..., :128], atol=1e-4).item()
    assert mx.allclose(sliced_lg[..., 128:], full_lg[..., 384:], atol=1e-4).item()

    # Also verify _head_rows_fast on _SkinnyRowLinear (unpatched BF16 lm_head).
    skinny_sliced = drafter._head_rows_fast(target.lm_head, h_probe, 128, 512)
    skinny_full = target.lm_head(h_probe)
    mx.eval(skinny_sliced, skinny_full)
    assert skinny_sliced is not None and skinny_sliced.shape == (1, 1, 128)
    assert mx.allclose(
        skinny_sliced.astype(mx.float32), skinny_full[..., :128].astype(mx.float32), atol=2e-2
    ).item()

    # Prefill with low-ID tokens -> _head_skip skips [128, 512), invalidated when token 200 arrives.
    prompt = mx.array([[1, 2, 3, 4]], dtype=mx.int32)
    hidden = mx.random.normal((1, 4, args.hidden_size), dtype=mx.bfloat16)
    drafter.prefill_from_target_hidden(prompt, hidden, 5, None, greedy=True)
    assert drafter._head_skip() == (128, 512)
    monkeypatch.setenv("GMLX_NEMOCHONK_MTP_HEAD_SUBSET", "0")
    assert drafter._head_skip() is None
    monkeypatch.delenv("GMLX_NEMOCHONK_MTP_HEAD_SUBSET")
    assert drafter._head_skip() == (128, 512)

    # Confidence ladder selects 4 / 2 / 1 drafts.
    assert drafter._draft_count(mx.array([0.95]), 5) == 4
    assert drafter._draft_count(mx.array([0.60]), 5) == 2
    assert drafter._draft_count(mx.array([0.20]), 5) == 1

    # draft_eval_state must not fold NemochonkAttnCache tail.
    drafts = drafter.draft_block(5, hidden[:, -1:, :], None, 5, None, greedy=True)
    mx.eval(drafts)
    # Trigger a tail write via accept_verified_tokens, then check draft_eval_state keeps tail_len > 0.
    vh = mx.random.normal((1, drafts.shape[1] + 1, args.hidden_size), dtype=mx.bfloat16)
    drafter.accept_verified_tokens(vh, drafts, 1, [int(drafts[0, 0].item()), 200], None, greedy=True)
    # Token 200 sat inside (128, 512), so occupancy invalidated and recomputed skip past block 1.
    assert drafter._head_skip() == (256, 512)
    tail_before = drafter._cache[0].tail_len
    assert tail_before > 0
    _ = drafter.draft_eval_state()
    assert drafter._cache[0].tail_len == tail_before

    # accept_ahead hit, miss, and drop.
    off_before = drafter._cache[0].offset
    d2 = drafter.draft_block(200, vh[:, -1:, :], None, 4, None, greedy=True)
    mx.eval(d2)
    rows = int(d2.shape[1]) + 1
    vh2 = mx.random.normal((1, rows, args.hidden_size), dtype=mx.bfloat16)
    emit_hit = mx.array([int(d2[0, i].item()) if i < rows - 1 else 7 for i in range(rows)], dtype=mx.int32)
    # Drop path rewinds cache offset back to pre-ahead.
    drafter.accept_ahead(emit_hit, vh2, d2, None, greedy=True)
    assert drafter._ahead is not None
    drafter.accept_ahead_drop()
    assert drafter._ahead is None
    assert drafter._cache[0].offset == off_before

    # Hit path commits accepted+1 rows and marks _seed_ready.
    drafter.accept_ahead(emit_hit, vh2, d2, None, greedy=True)
    drafter.accept_verified_tokens(vh2, d2, 1, [int(d2[0, 0].item()), int(emit_hit[1].item())], None, greedy=True)
    assert drafter._ahead is None
    assert drafter._seed_ready is True
    assert drafter.draft_eval_state() == []
    assert drafter._cache[0].offset == off_before + 2

    # Miss path trims ahead rows and falls back to super().accept_verified_tokens.
    off_m = drafter._cache[0].offset
    d3 = drafter.draft_block(7, vh2[:, -1:, :], None, 4, None, greedy=True)
    mx.eval(d3)
    rows3 = int(d3.shape[1]) + 1
    vh3 = mx.random.normal((1, rows3, args.hidden_size), dtype=mx.bfloat16)
    emit_miss = mx.array([99] * rows3, dtype=mx.int32)
    drafter.accept_ahead(emit_miss, vh3, d3, None, greedy=True)
    drafter.accept_verified_tokens(vh3, d3, 0, [42], None, greedy=True)
    assert drafter._ahead is None
    assert drafter._seed_ready is False
    assert drafter._cache[0].offset == off_m + 1

    # row_context_open / ingest / state / adopt clears any stale _ahead without
    # trimming the adopted row's cache.
    ctx = drafter.row_context_open(
        mx.array([[1, 2, 3]], dtype=mx.int32),
        mx.random.normal((1, 3, args.hidden_size), dtype=mx.bfloat16),
        4,
    )
    drafter.row_context_ingest(
        ctx,
        mx.random.normal((1, 2, args.hidden_size), dtype=mx.bfloat16),
        [5, 6],
        1,
    )
    ctx_off = ctx["kv"][0].offset
    assert drafter.row_context_state(ctx)
    # Arm a pending _ahead on the old cache, then adopt ctx.
    d4 = drafter.draft_block(42, vh3[:, -1:, :], None, 4, None, greedy=True)
    mx.eval(d4)
    rows4 = int(d4.shape[1]) + 1
    drafter.accept_ahead(
        mx.zeros((1, rows4), dtype=mx.int32),
        mx.random.normal((1, rows4, args.hidden_size), dtype=mx.bfloat16),
        d4,
        None,
        greedy=True,
    )
    assert drafter._ahead is not None
    drafter.row_context_adopt(ctx, None, greedy=True)
    assert drafter._ahead is None
    assert drafter._cache[0].offset == ctx_off


def test_nemochonk_sparse_score_profile_and_declaration(monkeypatch):
    from gmlx.cache.kv_cache import KVCache
    from gmlx.gen import prefill_decay
    from gmlx.models.nemochonk.cache import (
        BatchNemochonkAttnCache,
        NemochonkAttnCache,
    )
    from gmlx.models.nemochonk.model import (
        ModelArgs,
        _SPARSE_TRANSIENT_BYTES,
        _register_prefill_costs,
    )
    from gmlx.models.nemochonk.mtp import NemochonkMTPConfig, NemochonkMTPDrafter

    _register_prefill_costs()
    args = ModelArgs(num_hidden_layers=2, num_key_value_heads=[0, 1])
    vlm_cfg = VLMModelConfig(text_config=args, vision_config=VisionConfig())
    mtp_cfg = NemochonkMTPConfig(text_config=args)
    dict_cfg = {
        "model_type": "nemochonk",
        "head_dim": 256,
        "v_head_dim": 256,
        "indexer_head_dim": 128,
        "indexer_n_heads": 4,
        "indexer_top_k": 2048,
    }

    class _StubModel:
        def __init__(self, cfg):
            self.config = cfg

    m = _StubModel(args)
    vlm_stub = _StubModel(vlm_cfg)
    mtp_stub = _StubModel(mtp_cfg)
    single_cache = [NemochonkAttnCache()]
    batch_cache = [BatchNemochonkAttnCache([NemochonkAttnCache()])]
    plain_cache = [KVCache()]

    # _row_bytes resolves nested text_config fields for nemochonk_vl variants.
    wide_vlm = VLMModelConfig(
        text_config=ModelArgs(
            num_hidden_layers=2,
            num_key_value_heads=[0, 1],
            ssm_n_group=32,
            hidden_size=4096,
        ),
        vision_config=VisionConfig(),
    )
    assert prefill_decay.row_bytes(_StubModel(wide_vlm)) > prefill_decay.row_bytes(
        vlm_stub
    )

    # On CPU default device (active via _on_cpu), both profile and declaration disarm.
    assert mx.default_device() == mx.cpu
    assert prefill_decay.resolve_score_profile(m, single_cache) is None
    assert prefill_decay.transient_declaration(args) is None

    # Exercise GPU-armed profile, declaration, and every guard when Metal is live.
    has_kernels = hasattr(kq, "dsa_indexer_topk") and hasattr(
        kq, "qsa_batch_sparse_attend"
    )
    if (
        mx.metal.is_available()
        and not os.environ.get("KQUANT_FORCE_CPU")
        and has_kernels
    ):
        prev = mx.default_device()
        mx.set_default_device(mx.gpu)
        try:
            prof = prefill_decay.resolve_score_profile(m, single_cache)
            assert prof is not None
            assert prof.fixed_bytes == _SPARSE_TRANSIENT_BYTES
            assert (
                prefill_decay.decayed_step(4096, 131072, 16, cap=2e9, profile=prof)
                == 4096
            )
            assert prefill_decay.resolve_score_profile(vlm_stub, single_cache) == prof
            assert prefill_decay.resolve_score_profile(mtp_stub, single_cache) == prof

            for cfg_in in (args, vlm_cfg, dict_cfg):
                decl = prefill_decay.transient_declaration(cfg_in)
                assert decl is not None and decl.profile == prof

            # Batched cache, non-NemoChonk KV cache, and bad indexer geometry disarm on GPU.
            assert prefill_decay.resolve_score_profile(m, batch_cache) is None
            assert prefill_decay.resolve_score_profile(m, plain_cache) is None
            bad_args = ModelArgs(
                num_hidden_layers=2,
                num_key_value_heads=[0, 1],
                indexer_head_dim=64,
            )
            assert (
                prefill_decay.resolve_score_profile(_StubModel(bad_args), single_cache)
                is None
            )
            assert prefill_decay.transient_declaration(bad_args) is None

            # Synthetic fp32 live models and fp32 caches disarm sparse prefill profile;
            # half-precision live models arm it.
            fp32_args = _tiny_args(
                num_hidden_layers=2,
                num_key_value_heads=[0, 1],
                head_dim=256,
                v_head_dim=256,
                indexer_head_dim=128,
                indexer_n_heads=4,
                indexer_top_k=512,
            )
            live_model = Model(fp32_args)
            assert prefill_decay.resolve_score_profile(live_model, single_cache) is None
            assert (
                prefill_decay.transient_declaration(
                    dict(dict_cfg, torch_dtype="float32")
                )
                is None
            )

            live_model.set_dtype(mx.bfloat16)
            assert prefill_decay.resolve_score_profile(live_model, single_cache) == prof

            # Live fp32 NemochonkMTPDrafter also disarms until cast to half precision.
            fp32_drafter = NemochonkMTPDrafter(NemochonkMTPConfig(text_config=fp32_args))
            assert prefill_decay.resolve_score_profile(fp32_drafter, single_cache) is None
            fp32_drafter.set_dtype(mx.bfloat16)
            assert prefill_decay.resolve_score_profile(fp32_drafter, single_cache) == prof

            # GMLX_ACTIVATION_DTYPE=float32 disarms header-only declaration and profile.
            monkeypatch.setenv("GMLX_ACTIVATION_DTYPE", "float32")
            assert prefill_decay.transient_declaration(dict_cfg) is None
            assert prefill_decay.resolve_score_profile(m, single_cache) is None
            monkeypatch.delenv("GMLX_ACTIVATION_DTYPE", raising=False)

            fp32_cache = NemochonkAttnCache()
            fp32_cache.append(
                mx.zeros((1, 1, 2, 256), dtype=mx.float32),
                mx.zeros((1, 1, 2, 256), dtype=mx.float32),
                mx.zeros((1, 2, 128), dtype=mx.float32),
            )
            assert (
                prefill_decay.resolve_score_profile(live_model, [fp32_cache]) is None
            )
        finally:
            mx.set_default_device(prev)


def test_review_fixes_layout_cache_vision_parser_and_mtp(monkeypatch, caplog):
    import logging

    from gmlx._vendor.mlx_vlm.tools.extractor import process_tool_calls
    from gmlx._vendor.mlx_vlm.tools.parsers import mistral as vlm_mistral
    from gmlx.load.gguf_layout import normalize
    from gmlx.load.vlm import _PixtralGgufImageProcessor
    from gmlx.models.nemochonk import model as nc_model
    from gmlx.models.nemochonk import mtp as nc_mtp
    from gmlx.models.nemochonk.vision import _block_diagonal_mask

    # 1. normalize() squeezes 4-D GGML padding only for nemochonk non-adapters.
    def _make_4d():
        arrs = {
            "blk.0.ffn_gate_inp_shexp.weight": mx.zeros((1, 1, 1, 4)),
            "token_embd.weight": mx.zeros((1, 1, 8, 4)),
        }
        sh = {
            "blk.0.ffn_gate_inp_shexp.weight": [4, 1, 1, 1],
            "token_embd.weight": [4, 8, 1, 1],
        }
        return arrs, sh

    other_arrs, other_sh = _make_4d()
    normalize(other_arrs, {}, {}, other_sh, "qwen35moe")
    assert other_arrs["blk.0.ffn_gate_inp_shexp.weight"].shape == (1, 1, 1, 4)
    assert other_arrs["token_embd.weight"].shape == (1, 1, 8, 4)

    adapt_arrs, adapt_sh = _make_4d()
    normalize(adapt_arrs, {}, {"general.type": "adapter"}, adapt_sh, "nemochonk")
    assert adapt_arrs["blk.0.ffn_gate_inp_shexp.weight"].shape == (1, 1, 1, 4)

    nc_arrs, nc_sh = _make_4d()
    normalize(nc_arrs, {}, {}, nc_sh, "nemochonk")
    assert nc_arrs["blk.0.ffn_gate_inp_shexp.weight"].shape == (4,)
    assert nc_arrs["token_embd.weight"].shape == (8, 4)

    # 2. BatchNemochonkAttnCache.extract() detaches base handles so later folds
    #    on either cache never overwrite the other's rows.
    row = NemochonkAttnCache(tail_cap=4)
    row.append(
        mx.ones((1, 1, 10, 8), dtype=mx.float32),
        mx.full((1, 1, 10, 8), 2.0, dtype=mx.float32),
        mx.full((1, 10, 4), 3.0, dtype=mx.float32),
    )
    row.append(
        mx.full((1, 1, 2, 8), 4.0, dtype=mx.float32),
        mx.full((1, 1, 2, 8), 5.0, dtype=mx.float32),
        mx.full((1, 2, 4), 6.0, dtype=mx.float32),
    )
    mx.eval(row.lazy_arrays())
    bc = BatchNemochonkAttnCache([row])
    out = bc.extract(0)
    assert out._kb is not row._kb
    assert out._vb is not row._vb
    assert out._ib is not row._ib

    row.trim(4)
    row.append(
        mx.full((1, 1, 4, 8), 7.0, dtype=mx.float32),
        mx.full((1, 1, 4, 8), 8.0, dtype=mx.float32),
        mx.full((1, 4, 4), 9.0, dtype=mx.float32),
    )
    row._fold()
    mx.eval(row.lazy_arrays(), out.lazy_arrays())
    assert float(out._kb[0, 0, 10, 0].item()) == 4.0
    assert float(out._vb[0, 0, 10, 0].item()) == 5.0
    assert float(out._ib[0, 10, 0].item()) == 6.0
    assert float(row._kb[0, 0, 10, 0].item()) == 7.0

    out.trim(4)
    out.append(
        mx.full((1, 1, 4, 8), 11.0, dtype=mx.float32),
        mx.full((1, 1, 4, 8), 12.0, dtype=mx.float32),
        mx.full((1, 4, 4), 13.0, dtype=mx.float32),
    )
    out._fold()
    mx.eval(row.lazy_arrays(), out.lazy_arrays())
    assert float(row._kb[0, 0, 10, 0].item()) == 7.0
    assert float(out._kb[0, 0, 10, 0].item()) == 11.0

    # 4. Router capability probe checks moe_router_matmul_topk independently.
    def _bad_mm_topk(*_a, **_kw):
        """Legacy matmul topk without sigmoid support."""
        raise AssertionError("incompatible moe_router_matmul_topk must not run")

    monkeypatch.setattr(
        nc_model, "_KQ_OPS_CACHE", dict(nc_model._KQ_OPS_CACHE, moe_router_matmul_topk=_bad_mm_topk)
    )
    monkeypatch.setattr(nc_model, "_KQ_ROUTER_SIGMOID", {})
    assert not nc_model._kq_router_supports_sigmoid("moe_router_matmul_topk")

    # 6. MTP occupancy tracking skips lazy mx.array bonus_token (no host sync)
    #    while still recording Python int bonus tokens.
    mtp_args = _tiny_args(vocab_size=512, num_hidden_layers=2, num_key_value_heads=[0, 1])
    target = Model(mtp_args)
    drafter = nc_mtp.NemochonkMTPDrafter(nc_mtp.NemochonkMTPConfig(text_config=mtp_args))
    drafter.reset(target)

    noted_args = []
    orig_note = nc_mtp.NemochonkMTPDrafter._note_occ

    def _spy_note(cache_obj, tokens):
        noted_args.append(tokens)
        return orig_note(cache_obj, tokens)

    monkeypatch.setattr(nc_mtp.NemochonkMTPDrafter, "_note_occ", staticmethod(_spy_note))
    prompt_ids = mx.array([[1, 2, 3]], dtype=mx.int32)
    hid = mx.zeros((1, 3, mtp_args.hidden_size), dtype=mx.float32)
    lazy_bonus = mx.array([300], dtype=mx.int32) + mx.array([0], dtype=mx.int32)

    drafter.prefill_from_target_hidden(prompt_ids, hid, lazy_bonus, None, greedy=True)
    assert all(arg is not lazy_bonus for arg in noted_args)
    assert not bool(drafter._cache[0]._mtp_occ[300 // 128])

    noted_args.clear()
    ctx = drafter.row_context_open(prompt_ids, hid, lazy_bonus)
    assert all(arg is not lazy_bonus for arg in noted_args)
    assert not bool(ctx["kv"][0]._mtp_occ[300 // 128])

    drafter.reset(target)
    drafter.prefill_from_target_hidden(prompt_ids, hid, 300, None, greedy=True)
    assert bool(drafter._cache[0]._mtp_occ[300 // 128])
    ctx_int = drafter.row_context_open(prompt_ids, hid, 300)
    assert bool(ctx_int["kv"][0]._mtp_occ[300 // 128])

    # 7. Looped 4-tap bicubic resize matches explicit broadcast reference on
    #    both downscale and upscale shapes.
    rng = np.random.default_rng(19)
    for (hi, wi), (ho, wo) in (((19, 27), (11, 15)), ((5, 7), (13, 17))):
        img = rng.integers(0, 256, size=(hi, wi, 3), dtype=np.uint8)
        got = _PixtralGgufImageProcessor._resize_bicubic_opencv_u8(img, ho, wo)
        # Explicit 4-tap reference using Keys a=-0.75.
        def _ref_filt(ni, no):
            sc = float(ni) / float(no)
            pos = ((np.arange(no, dtype=np.float64) + 0.5) * sc - 0.5).astype(np.float32)
            base = np.floor(pos).astype(np.int32)
            x = (pos - base.astype(np.float32)).astype(np.float32)
            y = np.float32(1.0) - x
            a = np.float32(-0.75)
            w0 = (a * x * y * y).astype(np.float32)
            w1 = (((a + 2.0) * x - (a + 3.0)) * x * x + 1.0).astype(np.float32)
            w2 = (((a + 2.0) * y - (a + 3.0)) * y * y + 1.0).astype(np.float32)
            w3 = (1.0 - w0 - w1 - w2).astype(np.float32)
            idx = np.clip(base[:, None] + np.array([-1, 0, 1, 2], dtype=np.int32), 0, ni - 1)
            return idx, np.stack([w0, w1, w2, w3], axis=-1)

        ci, cw = _ref_filt(wi, wo)
        ri, rw = _ref_filt(hi, ho)
        s = img.astype(np.float32)
        ref_h = (s[:, ci, :] * cw[None, :, :, None]).sum(axis=2, dtype=np.float32)
        ref = (ref_h[ri, :, :] * rw[:, :, None, None]).sum(axis=1, dtype=np.float32) / np.float32(255.0)
        assert np.allclose(got, ref, atol=1e-6)

    # 8b. Vision block-diagonal mask uses exact -inf across fp16, bf16, and fp32.
    for dt in (mx.float16, mx.bfloat16, mx.float32):
        mask = _block_diagonal_mask([2, 3], dt)
        assert mask is not None and mask.dtype == dt and mask.shape == (1, 1, 5, 5)
        m_np = np.array(mask[0, 0].astype(mx.float32))
        assert np.all(m_np[:2, :2] == 0.0) and np.all(m_np[2:, 2:] == 0.0)
        assert np.all(np.isneginf(m_np[:2, 2:])) and np.all(np.isneginf(m_np[2:, :2]))
        qkv = mx.ones((1, 2, 5, 8), dtype=dt)
        sdpa_out = mx.fast.scaled_dot_product_attention(qkv, qkv, qkv, scale=0.25, mask=mask)
        assert bool(mx.all(mx.isfinite(sdpa_out)).item())

    # 8c. Malformed [TOOL_CALLS]name[ARGS]{bad} is reported as a span (so extractor
    #     logs a warning and does not leak raw markers) while prose stays intact.
    bad_then_good = '[TOOL_CALLS]bad_fn[ARGS]{not json}[TOOL_CALLS]good_fn[ARGS]{"x": 1}'
    spans = vlm_mistral.find_tool_calls(bad_then_good)
    assert len(spans) == 2
    assert bad_then_good[spans[0][0] : spans[0][1]] == "[TOOL_CALLS]bad_fn[ARGS]{not json}"
    assert bad_then_good[spans[1][0] : spans[1][1]] == '[TOOL_CALLS]good_fn[ARGS]{"x": 1}'

    with pytest.raises(ValueError, match="Could not parse tool call"):
        vlm_mistral.parse_tool_call(bad_then_good)

    with caplog.at_level(logging.WARNING, logger="gmlx._vendor.mlx_vlm.server"):
        res = process_tool_calls(bad_then_good, vlm_mistral, tools=None)
    assert len(res.calls) == 1 and res.calls[0]["function"]["name"] == "good_fn"
    assert res.remaining_text == ""
    assert any("Invalid tool call" in rec.message for rec in caplog.records)

    bad_with_prose = "[TOOL_CALLS]bad_fn[ARGS]{bad}\nFinal answer."
    res_prose = process_tool_calls(bad_with_prose, vlm_mistral, tools=None)
    assert res_prose.calls == []
    assert res_prose.remaining_text == "Final answer."

    literal_prose = 'See [TOOL_CALLS] docs.\n[TOOL_CALLS]good_fn[ARGS]{"x": 1}'
    res_lit = process_tool_calls(literal_prose, vlm_mistral, tools=None)
    assert len(res_lit.calls) == 1 and res_lit.calls[0]["function"]["name"] == "good_fn"
    assert res_lit.remaining_text == "See [TOOL_CALLS] docs."

    # Bare/duplicated [TOOL_CALLS], bracketed prose, and empty [ARGS]\nprose stay safe.
    for dup_text in (
        '[TOOL_CALLS][TOOL_CALLS]good_fn[ARGS]{"x": 1}',
        'Use [TOOL_CALLS] [TOOL_CALLS]good_fn[ARGS]{"x": 1}',
        'See [TOOL_CALLS]\n[TOOL_CALLS]good_fn[ARGS]{"x": 1}',
    ):
        res_dup = process_tool_calls(dup_text, vlm_mistral, tools=None)
        assert len(res_dup.calls) == 1 and res_dup.calls[0]["function"]["name"] == "good_fn"

    bracket_prose = "See [TOOL_CALLS] [docs] for details."
    res_br = process_tool_calls(bracket_prose, vlm_mistral, tools=None)
    assert res_br.calls == [] and res_br.remaining_text == bracket_prose

    empty_args_nl = "[TOOL_CALLS]bad_fn[ARGS]\nFinal answer."
    res_nl = process_tool_calls(empty_args_nl, vlm_mistral, tools=None)
    assert res_nl.calls == [] and res_nl.remaining_text == "Final answer."


@pytest.mark.skipif(
    os.environ.get("KQUANT_FORCE_CPU") == "1" or not _real_apple_gpu(),
    reason="real Apple GPU required for Metal kernel and cache review checks",
)
def test_review_fixes_gpu_gdp_hc_router_and_extract(monkeypatch):
    from gmlx.models.nemochonk import gdp_fused, hc_kernels
    from gmlx.models.nemochonk import model as nc_model

    prev = mx.default_device()
    mx.set_default_device(mx.gpu)
    try:
        # 2 (GPU + cache_limit=0): extract() CoW safety under GPU slice update.
        prev_lim = mx.set_cache_limit(0)
        try:
            r = NemochonkAttnCache(tail_cap=4)
            r.append(
                mx.ones((1, 1, 8, 8), dtype=mx.bfloat16),
                mx.full((1, 1, 8, 8), 2.0, dtype=mx.bfloat16),
                mx.full((1, 8, 4), 3.0, dtype=mx.bfloat16),
            )
            mx.eval(r.lazy_arrays())
            out = BatchNemochonkAttnCache([r]).extract(0)
            mx.eval(out.lazy_arrays())
            r.trim(4)
            r.append(
                mx.full((1, 1, 4, 8), 9.0, dtype=mx.bfloat16),
                mx.full((1, 1, 4, 8), 9.0, dtype=mx.bfloat16),
                mx.full((1, 4, 4), 9.0, dtype=mx.bfloat16),
            )
            r._fold()
            mx.eval(r.lazy_arrays(), out.lazy_arrays())
            assert float(out._kb[0, 0, 5, 0].item()) == 1.0
            assert float(r._kb[0, 0, 5, 0].item()) == 9.0
        finally:
            mx.set_cache_limit(prev_lim)

        # 3. gdp_decode_fused_block casts half dt_bias/ssm_a to fp32 and shares
        #    one sg_for() cache entry across batch sizes B=1 and B=4.
        H, DK, DV, R, KW = 4, 128, 64, 3, 4
        B, NT = 4, 3
        c_all = H * DK + R * H * (DK + DV)
        mx.random.seed(131)
        xq = mx.random.normal((B, NT, H * DK), dtype=mx.bfloat16) * 0.2
        xk = mx.random.normal((B, NT, R * H * DK), dtype=mx.bfloat16) * 0.2
        xv = mx.random.normal((B, NT, R * H * DV), dtype=mx.bfloat16) * 0.2
        conv_st = mx.random.normal((B, KW - 1, c_all), dtype=mx.bfloat16) * 0.1
        conv_w = mx.random.normal((c_all, KW, 1), dtype=mx.bfloat16) * 0.2
        alpha = mx.random.normal((B, NT, H), dtype=mx.bfloat16) * 0.2
        dt_bias_f32 = mx.random.normal((H,), dtype=mx.float32) * 0.3
        ssm_a_f32 = -mx.abs(mx.random.normal((H,), dtype=mx.float32)) - 0.1
        b_logit = mx.random.normal((B, NT, R * H), dtype=mx.bfloat16) * 0.2
        gate = mx.random.normal((B, NT, H * DV), dtype=mx.bfloat16) * 0.2
        ssm_st = mx.random.normal((B, H, DV, DK), dtype=mx.float32) * 0.05
        ssm_norm = mx.ones((H * DV,), dtype=mx.bfloat16)
        mx.eval(xq, xk, xv, conv_st, conv_w, alpha, dt_bias_f32, ssm_a_f32, b_logit, gate, ssm_st, ssm_norm)

        monkeypatch.setattr(gdp_fused, "_SG_FIT", {})
        dummy_cache = ArraysCache(size=2)
        assert gdp_fused.fused_ok(
            xq[:1], None, dummy_cache, num_heads=H, qk_head_dim=DK,
            v_head_dim=DV, num_householder=R, conv_kernel=KW, norm_dtype=mx.bfloat16,
        )
        n_entries = len(gdp_fused._SG_FIT)
        assert n_entries == 1
        assert gdp_fused.fused_ok(
            xq, None, dummy_cache, num_heads=H, qk_head_dim=DK,
            v_head_dim=DV, num_householder=R, conv_kernel=KW, norm_dtype=mx.bfloat16,
        )
        assert len(gdp_fused._SG_FIT) == n_entries

        y_ref, c_ref, st_ref, mid_ref = gdp_decode_fused_block(
            xq, xk, xv, conv_st, conv_w, alpha, dt_bias_f32, ssm_a_f32,
            b_logit, gate, ssm_st, ssm_norm,
            decay_min=-5.0, q_scale=DK**-0.5, l2_eps=1e-6, norm_eps=1e-6,
            num_heads=H, qk_head_dim=DK, v_head_dim=DV,
            num_householder=R, conv_kernel=KW,
        )
        for bad_dt in (mx.bfloat16, mx.float16):
            y_got, c_got, st_got, mid_got = gdp_decode_fused_block(
                xq, xk, xv, conv_st, conv_w, alpha,
                dt_bias_f32.astype(bad_dt), ssm_a_f32.astype(bad_dt),
                b_logit, gate, ssm_st, ssm_norm,
                decay_min=-5.0, q_scale=DK**-0.5, l2_eps=1e-6, norm_eps=1e-6,
                num_heads=H, qk_head_dim=DK, v_head_dim=DV,
                num_householder=R, conv_kernel=KW,
            )
            mx.eval(y_ref, c_ref, st_ref, mid_ref, y_got, c_got, st_got, mid_got)
            assert mx.allclose(y_got.astype(mx.float32), y_ref.astype(mx.float32), atol=2e-2).item()
            assert mx.allclose(st_got, st_ref, atol=2e-2).item()
            assert mx.allclose(mid_got, mid_ref, atol=2e-2).item()

        # Verify B=4 state_mid rows match independent B=1 runs.
        for bi in range(B):
            _, _, _, mid_b = gdp_decode_fused_block(
                xq[bi : bi + 1], xk[bi : bi + 1], xv[bi : bi + 1],
                conv_st[bi : bi + 1], conv_w, alpha[bi : bi + 1],
                dt_bias_f32, ssm_a_f32, b_logit[bi : bi + 1], gate[bi : bi + 1],
                ssm_st[bi : bi + 1], ssm_norm,
                decay_min=-5.0, q_scale=DK**-0.5, l2_eps=1e-6, norm_eps=1e-6,
                num_heads=H, qk_head_dim=DK, v_head_dim=DV,
                num_householder=R, conv_kernel=KW,
            )
            mx.eval(mid_b)
            assert mx.allclose(mid_ref[:, bi : bi + 1], mid_b, atol=1e-5).item()

        # 4 (GPU): incompatible moe_router_matmul_topk falls back cleanly in eval mode.
        r_args = _tiny_args(hidden_size=64, num_experts=8, num_experts_per_tok=2)
        router = nc_model.NemochonkMoEGate(r_args)
        router.eval()
        router.weight = mx.random.normal((8, 64), dtype=mx.float32) * 0.2
        router.e_score_correction_bias = mx.random.normal((8,), dtype=mx.float32) * 0.1
        rx = mx.random.normal((1, 1, 64), dtype=mx.bfloat16)
        mx.eval(rx, router.weight, router.e_score_correction_bias)
        ref_inds, ref_scores = nc_model._select_experts(
            nc_model.router_logits(rx, router.weight, False),
            router.e_score_correction_bias,
            router.top_k,
            router.bias_on_logits,
            router.norm_topk_prob,
            router.routed_scaling_factor,
        )
        mx.eval(ref_inds, ref_scores)

        def _legacy_mm(*_a, **_kw):
            """Legacy matmul topk."""
            raise AssertionError("legacy moe_router_matmul_topk must be skipped")

        monkeypatch.setattr(
            nc_model, "_KQ_OPS_CACHE", dict(nc_model._KQ_OPS_CACHE, moe_router_matmul_topk=_legacy_mm)
        )
        monkeypatch.setattr(nc_model, "_KQ_ROUTER_SIGMOID", {})
        assert not nc_model._kq_router_supports_sigmoid("moe_router_matmul_topk")
        got_inds, got_scores = router(rx)
        mx.eval(got_inds, got_scores)
        assert mx.array_equal(got_inds, ref_inds).item()
        assert mx.allclose(got_scores, ref_scores, atol=1e-5).item()

        # 8a. HC kernels probe threadgroup width, halve on pipeline limit, and
        #     fall back cleanly to compiled fp32 ops if no width launches.
        assert hc_kernels._initial_tg(64) == 64
        assert hc_kernels._initial_tg(128) == 128
        assert hc_kernels._initial_tg(192) == 128
        assert hc_kernels._initial_tg(768) == 256

        D = 1024
        mx.random.seed(137)
        streams = (
            mx.random.normal((1, 2, D), dtype=mx.float32),
            mx.random.normal((1, 2, D), dtype=mx.float32),
            mx.random.normal((1, 2, D), dtype=mx.float32),
        )
        mw = mx.random.normal((3, 3), dtype=mx.float32) * 0.3
        ww = mx.random.normal((3,), dtype=mx.float32) * 0.3
        rw1 = mx.random.normal((3,), dtype=mx.float32) * 0.3
        rw2 = mx.random.normal((3,), dtype=mx.float32) * 0.3
        u1 = mx.random.normal((1, 2, D), dtype=mx.bfloat16) * 0.2
        u2 = mx.random.normal((1, 2, D), dtype=mx.bfloat16) * 0.2
        n1 = nn.RMSNorm(D, eps=1e-6)
        n2 = nn.RMSNorm(D, eps=1e-6)
        n1.weight = mx.ones((D,), dtype=mx.bfloat16)
        n2.weight = mx.ones((D,), dtype=mx.bfloat16)
        mx.eval(*streams, mw, ww, rw1, rw2, u1, u2, n1.weight, n2.weight)

        monkeypatch.setenv("GMLX_NEMOCHONK_HC_JIT", "0")
        ref_st, ref_o1, ref_o2 = hc_kernels.hc_write2_read2_norm(
            streams, mw, ww, u1, u2, rw1, n1, rw2, n2, mx.bfloat16
        )
        ref_w = hc_kernels.hc_write(streams, mw, ww, u1)
        mx.eval(*ref_st, ref_o1, ref_o2, *ref_w)
        monkeypatch.delenv("GMLX_NEMOCHONK_HC_JIT")

        # Simulate maxTotalThreadsPerThreadgroup=128 by failing first probe (tg=256).
        monkeypatch.setattr(hc_kernels, "_TG_FIT", {})
        orig_guard_eval = hc_kernels.guard.eval
        calls = {"n": 0}

        def _fail_first_eval(arrs, **kw):
            calls["n"] += 1
            if calls["n"] == 1:
                raise RuntimeError("simulated threadgroup limit")
            return orig_guard_eval(arrs, **kw)

        monkeypatch.setattr(hc_kernels.guard, "eval", _fail_first_eval)
        got_st, got_o1, got_o2 = hc_kernels.hc_write2_read2_norm(
            streams, mw, ww, u1, u2, rw1, n1, rw2, n2, mx.bfloat16
        )
        mx.eval(*got_st, got_o1, got_o2)
        key_w2r2 = ("write2_read2", D, str(mx.bfloat16), str(mx.bfloat16), str(mx.bfloat16))
        assert hc_kernels._TG_FIT[key_w2r2] == 128
        for a, b in zip(got_st, ref_st):
            assert mx.allclose(a, b, atol=1e-5).item()
        assert mx.allclose(got_o1.astype(mx.float32), ref_o1.astype(mx.float32), atol=2e-2).item()
        assert mx.allclose(got_o2.astype(mx.float32), ref_o2.astype(mx.float32), atol=2e-2).item()

        # Simulate all threadgroup sizes failing -> caches None and falls back.
        monkeypatch.setattr(hc_kernels, "_TG_FIT", {})
        monkeypatch.setattr(
            hc_kernels.guard,
            "eval",
            lambda *_a, **_kw: (_ for _ in ()).throw(RuntimeError("no pipeline")),
        )
        fb_w = hc_kernels.hc_write(streams, mw, ww, u1)
        mx.eval(*fb_w)
        assert hc_kernels._TG_FIT[("write", D, str(mx.bfloat16))] is None
        for a, b in zip(fb_w, ref_w):
            assert mx.allclose(a, b, atol=1e-5).item()
    finally:
        mx.set_default_device(prev)


def test_nemochonk_attn_cache_memory_profile_accepts_token_count():
    from gmlx.models.nemochonk.cache import NemochonkAttnCache

    c = NemochonkAttnCache()
    assert c.memory_profile(128) is None
    assert c.memory_profile() is None


def test_nemochonk_dflash2_arch_table_wiring():
    from gmlx.load.arch_table import MTP_DRAFTER_ARCHES, container_serves_type

    assert "dflash" in MTP_DRAFTER_ARCHES["nemochonk"]
    assert container_serves_type("dflash2", "nemochonk")


def test_nemochonk_mtp_and_dflash_remap_planar_int8():
    from gmlx.load.planar_int8 import PLANAR_INT8_CODEC
    from gmlx.models.nemochonk.mtp import remap_nemochonk_mtp_arrays
    from gmlx.spec.mtp_load import remap_dflash_arrays

    w = mx.zeros((8, 16), dtype=mx.int8)
    qs = mx.ones((8,), dtype=mx.float32)
    arrays = {
        "blk.40.attn_q.weight": w,
        "blk.40.attn_q.qscale": qs,
    }
    km = {"blk.40.attn_q.weight": PLANAR_INT8_CODEC}
    hw, hm, _ = remap_nemochonk_mtp_arrays(arrays, km, first_mtp_block=40)
    assert hm["layers.0.self_attn.q_proj.weight"] == PLANAR_INT8_CODEC
    assert "layers.0.self_attn.q_proj.qscale" in hw
    with pytest.raises(RuntimeError, match="qscale"):
        remap_nemochonk_mtp_arrays({"blk.40.attn_q.weight": w}, km, first_mtp_block=40)

    df_arr = {
        "blk.0.attn_q.weight": w,
        "blk.0.attn_q.qscale": qs,
    }
    df_km = {"blk.0.attn_q.weight": PLANAR_INT8_CODEC}
    dw, dm, _ = remap_dflash_arrays(df_arr, df_km, "dflash2")
    assert dm["layers.0.self_attn.q_proj.weight"] == PLANAR_INT8_CODEC
    assert "layers.0.self_attn.q_proj.qscale" in dw
    with pytest.raises(RuntimeError, match="qscale"):
        remap_dflash_arrays({"blk.0.attn_q.weight": w}, df_km, "dflash2")


def test_nemochonk_dflash_capture_layers_and_pack():
    from gmlx.cache.kv_cache import make_prompt_cache
    from gmlx.models.nemochonk.model import ModelArgs
    from gmlx.models.nemochonk.mtp import NemochonkSpecLM

    args = ModelArgs(
        vocab_size=64,
        hidden_size=256,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=[0, 1],
        head_dim=64,
        ssm_n_group=2,
        ssm_state_size=128,
        ssm_inner_size=128,
        ssm_householder_count=3,
        ssm_conv_kernel=4,
        indexer_n_heads=4,
        indexer_head_dim=128,
        indexer_top_k=16,
        intermediate_size=[128, 0],
        moe_intermediate_size=[0, 0],
        num_experts=0,
        num_experts_per_tok=0,
        hyper_connection_count=3,
    )
    m = NemochonkSpecLM(args)
    m.eval()
    m.set_dflash_capture((0, 1))
    assert m._dflash_capture == (0, 1)
    pc = make_prompt_cache(m)
    inp = mx.array([[1, 2, 3, 4]], dtype=mx.int32)
    out = m(inp, cache=pc, return_hidden=True)
    mx.eval(out.hidden_states[0], out.logits)
    assert out.hidden_states[0].shape == (1, 4, 256 * 3)
    h, caps = m.model(inp, cache=make_prompt_cache(m), capture_layers=(0, 1))
    mx.eval(h, *caps)
    assert len(caps) == 2
    assert mx.allclose(caps[1], h, atol=1e-5).item()
    assert mx.allclose(m._dflash_trunk(out.hidden_states[0]), h, atol=1e-5).item()
    vh, _, _ = m.speculative_verify_hidden(
        mx.array([[5, 6]], dtype=mx.int32), pc
    )
    mx.eval(vh)
    assert vh.shape == (1, 2, 256 * 3)
    m.set_dflash_capture(())
    assert m._dflash_capture is None


def test_shortcut_preattn_routed_parity():
    from gmlx.cache.kv_cache import make_prompt_cache
    from gmlx.models.nemochonk.model import NemochonkBlock
    from gmlx.models.nemochonk.mtp import NemochonkSpecLM

    args = _tiny_args()
    mx.random.seed(71)
    lm = NemochonkSpecLM(args)
    _randomize_model(lm, seed=71)
    model = lm.model
    inp = mx.array([[1, 2, 3, 4, 5]], dtype=mx.int32)
    x_s = mx.random.normal((1, 5, args.hidden_size), dtype=mx.float32)
    x_r = mx.random.normal((1, 5, args.hidden_size), dtype=mx.float32)

    moe_layer = next(layer for layer in model.layers if layer.has_moe)
    moe_layer.mlp.eval()
    inds, scores, z = moe_layer.mlp._prepare_routed(x_r)
    so_p, ro_p = moe_layer.mlp._call_parts_prepared(x_s, inds, scores, z)
    so_r, ro_r = moe_layer.mlp._call_parts(x_s, x_r)
    mx.eval(so_p, ro_p, so_r, ro_r)
    assert mx.allclose(so_p, so_r, atol=1e-5).item()
    assert mx.allclose(ro_p, ro_r, atol=1e-5).item()

    # NemochonkBlock eval (pre-attention _prepare_routed) vs train (post-attention).
    assert isinstance(moe_layer, NemochonkBlock)
    h_in = tuple(
        mx.random.normal((1, 5, args.hidden_size), dtype=mx.float32)
        for _ in range(args.hyper_connection_count)
    )
    moe_layer.eval()
    y_eval = moe_layer(h_in, mx.float32, mask=None, cache=None)
    moe_layer.train()
    y_train = moe_layer(h_in, mx.float32, mask=None, cache=None)
    mx.eval(*y_eval, *y_train)
    for a, b in zip(y_eval, y_train):
        assert mx.allclose(a, b, atol=1e-5).item()

    # Full NemochonkModel eval (pre-attention _prepare_routed) vs train.
    model.eval()
    out_eval = model(inp, cache=make_prompt_cache(lm))
    model.train()
    out_train = model(inp, cache=make_prompt_cache(lm))
    mx.eval(out_eval, out_train)
    assert mx.allclose(out_eval, out_train, atol=1e-5).item()


def test_dense_mlp_pi8_relu2_fusion_parity(monkeypatch):
    from gmlx.load.planar_int8 import KQuantInt8Linear
    from gmlx.models.nemochonk.model import NemochonkDenseMLP

    if os.environ.get("KQUANT_FORCE_CPU") == "1" or not _real_apple_gpu():
        pytest.skip("requires real Apple GPU for planar int8 relu2 epilogue")

    prev = mx.default_device()
    try:
        mx.set_default_device(mx.gpu)
        mlp = NemochonkDenseMLP(64, 128, 16.0)
        up = KQuantInt8Linear(64, 128)
        up.weight = mx.random.randint(-127, 127, (128, 64), dtype=mx.int8)
        up.qscale = mx.full((128,), 0.01, dtype=mx.float32)
        mlp.up_proj = up
        mlp.down_proj.weight = mx.random.normal((64, 128), dtype=mx.bfloat16) * 0.05
        mlp.eval()
        for act_dt in (mx.bfloat16, mx.float16, mx.float32):
            for m in (1, 4, 8, 130):
                x = mx.random.normal((1, m, 64), dtype=act_dt) * 0.3
                mx.eval(x)
                monkeypatch.setenv("GMLX_PI8_RELU2_FUSE", "0")
                ref = mlp(x)
                monkeypatch.setenv("GMLX_PI8_RELU2_FUSE", "1")
                got = mlp(x)
                mx.eval(ref, got)
                tol = (5e-3, 1e-2) if act_dt == mx.float16 else (2e-2, 5e-2)
                assert mx.allclose(
                    ref.astype(mx.float32),
                    got.astype(mx.float32),
                    rtol=tol[0],
                    atol=tol[1],
                ).item()
        # limit=0.0, negative limit, train mode, bias, and missing __doc__ fall back cleanly.
        x1 = mx.random.normal((1, 1, 64), dtype=mx.bfloat16) * 0.3
        for lim in (0.0, -1.0):
            mlp_l = NemochonkDenseMLP(64, 128, lim)
            mlp_l.up_proj = up
            mlp_l.down_proj.weight = mlp.down_proj.weight
            mlp_l.eval()
            monkeypatch.setenv("GMLX_PI8_RELU2_FUSE", "1")
            got_l = mlp_l(x1)
            monkeypatch.setenv("GMLX_PI8_RELU2_FUSE", "0")
            ref_l = mlp_l(x1)
            mx.eval(got_l, ref_l)
            assert mx.allclose(
                got_l.astype(mx.float32), ref_l.astype(mx.float32), rtol=2e-2, atol=5e-2
            ).item()
        mlp.train()
        monkeypatch.setenv("GMLX_PI8_RELU2_FUSE", "1")
        got_tr = mlp(x1)
        mlp.eval()
        monkeypatch.setenv("GMLX_PI8_RELU2_FUSE", "0")
        ref_tr = mlp(x1)
        mx.eval(got_tr, ref_tr)
        assert mx.allclose(got_tr.astype(mx.float32), ref_tr.astype(mx.float32), atol=1e-3).item()

        from gmlx.models.nemochonk import model as nc_mod

        orig_kq_op = nc_mod._kq_op
        called_old = {"n": 0}

        def _old_op(name):
            if name == "planar_int8_matmul":
                def _stub(*a, **kw):
                    called_old["n"] += 1
                    raise AssertionError("should not call without relu2_limit doc")
                return _stub
            return orig_kq_op(name)

        monkeypatch.setattr(nc_mod, "_kq_op", _old_op)
        monkeypatch.setenv("GMLX_PI8_RELU2_FUSE", "1")
        mx.eval(mlp(x1))
        assert called_old["n"] == 0
        monkeypatch.setattr(nc_mod, "_kq_op", orig_kq_op)

        # Bias guard falls back cleanly.
        up.bias = mx.zeros((128,), dtype=mx.bfloat16)
        got_b = mlp(x1)
        monkeypatch.setenv("GMLX_PI8_RELU2_FUSE", "0")
        ref_b = mlp(x1)
        mx.eval(got_b, ref_b)
        assert mx.allclose(got_b.astype(mx.float32), ref_b.astype(mx.float32), atol=1e-3).item()
        del up.bias

        # Site hook, LoRA, CPU-only offload, and non-finite/subnormal limit bypass fusion.
        called_guard = {"n": 0, "limits": []}

        def _spy_pi8(name):
            if name == "planar_int8_matmul":
                def _stub(*a, **kw):
                    called_guard["n"] += 1
                    called_guard["limits"].append(kw.get("relu2_limit"))
                    return orig_kq_op(name)(*a, **kw)
                _stub.__doc__ = getattr(orig_kq_op(name), "__doc__", "")
                return _stub
            return orig_kq_op(name)

        monkeypatch.setattr(nc_mod, "_kq_op", _spy_pi8)
        monkeypatch.setenv("GMLX_PI8_RELU2_FUSE", "1")
        # Negative limit clamps to 0.0 when fused (only if kq supports relu2_limit).
        has_pi8_r2 = "relu2_limit" in (
            getattr(orig_kq_op("planar_int8_matmul"), "__doc__", "") or ""
        )
        mlp_neg = NemochonkDenseMLP(64, 128, -2.0)
        mlp_neg.up_proj = up
        mlp_neg.down_proj.weight = mlp.down_proj.weight
        mlp_neg.eval()
        mx.eval(mlp_neg(x1))
        assert called_guard["limits"] == ([0.0] if has_pi8_r2 else [])

        for bad_lim in (float("inf"), float("-inf"), float("nan"), 1e-42):
            called_guard["n"] = 0
            mlp_bad = NemochonkDenseMLP(64, 128, bad_lim)
            mlp_bad.up_proj = up
            mlp_bad.down_proj.weight = mlp.down_proj.weight
            mlp_bad.eval()
            mx.eval(mlp_bad(x1))
            assert called_guard["n"] == 0

        up._gmlx_site_name = "blk.0.ffn_up"
        called_guard["n"] = 0
        mx.eval(mlp(x1))
        assert called_guard["n"] == 0
        del up._gmlx_site_name

        up._kq_lora = object()
        called_guard["n"] = 0
        mx.eval(mlp(x1))
        assert called_guard["n"] == 0
        del up._kq_lora

        monkeypatch.setattr(nc_mod, "_kq_fused_device_ok", lambda *_a: False)
        called_guard["n"] = 0
        mx.eval(mlp(x1))
        assert called_guard["n"] == 0
        monkeypatch.setattr(nc_mod, "_kq_op", orig_kq_op)
    finally:
        mx.set_default_device(prev)


def test_nemochonk_switch_mlp_relu2_limit_clamp_and_guards(monkeypatch):
    from gmlx.models.nemochonk import model as nc_mod

    if nc_mod._KQuantSwitchLinear is None or not _real_apple_gpu():
        pytest.skip("Real Apple GPU and KQuantSwitchLinear required")

    prev = mx.default_device()
    mx.set_default_device(mx.gpu)
    try:
        sw = NemochonkSwitchMLP(32, 64, 4, activation=nc_mod.ClampedReLU2(16.0))
        wire, sc = _pack_mxfp4_wire_blocks((4, 64), 32, seed=21)
        fc1 = nc_mod._KQuantSwitchLinear(4, 64, 32, False, "mxfp4")
        fc1["weight"] = wire
        fc1["scales"] = sc
        wire2, sc2 = _pack_mxfp4_wire_blocks((4, 32), 64, seed=22)
        fc2 = nc_mod._KQuantSwitchLinear(4, 32, 64, False, "mxfp4")
        fc2["weight"] = wire2
        fc2["scales"] = sc2
        sw.fc1 = fc1
        sw.fc2 = fc2
        sw.eval()

        seen = []
        orig_kq_op = nc_mod._kq_op

        def _spy_op(name):
            if name == "gather_qmm_seg":
                def _stub(*a, **kw):
                    seen.append(kw.get("relu2_limit"))
                    return mx.zeros((a[0].shape[0] if kw.get("x_rows") is None else kw["x_rows"].shape[0], a[1].shape[1]), dtype=a[0].dtype)
                _stub.__doc__ = "relu2_limit"
                return _stub
            if name == "seg_nax_enabled":
                return lambda *_a: True
            return orig_kq_op(name)

        monkeypatch.setattr(nc_mod, "_kq_op", _spy_op)
        x = mx.random.normal((40, 32), dtype=mx.bfloat16) * 0.1
        idx = mx.tile(mx.arange(4, dtype=mx.uint32)[None, :], (40, 1))[:, :2]
        scores = mx.full((40, 2), 0.5, dtype=mx.float32)
        mx.eval(x, idx, scores)

        sw.activation.limit = -3.0
        mx.eval(sw(x, idx, scores))
        assert seen == [0.0]

        for bad_lim in (float("inf"), float("-inf"), float("nan"), 1e-42):
            seen.clear()
            sw.activation.limit = bad_lim
            mx.eval(sw(x, idx, scores))
            assert seen == []
    finally:
        mx.set_default_device(prev)
