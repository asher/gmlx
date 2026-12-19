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
    hc_read2_norm,
    hc_read_norm,
    hc_write,
    hc_write_read_norm,
)
from gmlx.models.nemochonk.model import (
    FP32_KEEP,
    Model,
    ModelArgs,
    NemochonkGDP,
    NemochonkMoE,
    NemochonkSparseMQA,
    clamped_relu2,
    ensure_registered,
)
from gmlx.models.nemochonk.mtp import (
    NemochonkMTPConfig,
    NemochonkMTPDrafter,
    NemochonkSpecLM,
    remap_nemochonk_mtp_arrays,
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
    assert mx.allclose(out_bf16.astype(mx.float32), outs_by_mode["wire"], atol=5e-2).item()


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

        # GPU 3-stream hc_kernels (D=256) vs CPU float32 reference
        streams = (
            mx.random.normal((2, 3, 256), dtype=mx.float32),
            mx.random.normal((2, 3, 256), dtype=mx.float32),
            mx.random.normal((2, 3, 256), dtype=mx.float32),
        )
        sub = mx.random.normal((2, 3, 256), dtype=mx.bfloat16)
        mix = mx.random.normal((3, 3), dtype=mx.float32)
        ww = mx.random.normal((3,), dtype=mx.float32)
        rw1 = mx.random.normal((3,), dtype=mx.float32)
        rw2 = mx.random.normal((3,), dtype=mx.float32)
        norm1 = nn.RMSNorm(256, eps=1e-5)
        norm2 = nn.RMSNorm(256, eps=1e-5)
        norm1.weight = mx.random.normal((256,), dtype=mx.bfloat16)
        norm2.weight = mx.random.normal((256,), dtype=mx.bfloat16)
        hg, xg = hc_write_read_norm(streams, mix, ww, sub, rw1, norm1, mx.bfloat16)
        x1g, x2g = hc_read2_norm(hg, rw1, norm1, rw2, norm2, mx.bfloat16)
        mx.eval(*hg, xg, x1g, x2g)

        mx.set_default_device(mx.cpu)
        hc, xc = hc_write_read_norm(streams, mix, ww, sub, rw1, norm1, mx.bfloat16)
        x1c, x2c = hc_read2_norm(hc, rw1, norm1, rw2, norm2, mx.bfloat16)
        mx.eval(*hc, xc, x1c, x2c)
        for a, b in zip(hg, hc):
            assert mx.allclose(a, b, atol=1e-4).item()
        assert mx.allclose(xg.astype(mx.float32), xc.astype(mx.float32), atol=1e-2).item()
        assert mx.allclose(x2g.astype(mx.float32), x2c.astype(mx.float32), atol=1e-2).item()
    finally:
        mx.set_default_device(prev)
