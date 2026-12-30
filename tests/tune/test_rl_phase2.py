"""Tests for Phase 2 RL features: --init-adapter, mixed-rank export, DPO/SimPO, and T != 1 rollouts."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import textwrap
from pathlib import Path

import gguf
import mlx.core as mx
import mlx.nn as nn
import numpy as np
import pytest
from f32_exact import f32_exact
from mlx.utils import tree_flatten

from gmlx._vendor.mlx_lm.models import gemma2, llama
from gmlx.commands import rl as rl_cli
from gmlx.gen.rollout import RolloutTrajectory, rollout_batch, validate_rollout_sampling
from gmlx.gen.sampling import RecordingPositionedSampler
from gmlx.load.adapter import apply_gguf_adapter, load_lora_adapter
from gmlx.tune import lora as lora_mod
from gmlx.tune import rl as rl_mod
from gmlx.tune import rl_ckpt, rl_reward
from gmlx.tune.head import (
    chunked_token_logprobs,
    chunked_token_logprobs_vjp,
    gather_positions,
    head_spec_from_model,
    trunk_hidden,
    trunk_surrogate,
)
from gmlx.tune.init_adapter import (
    prepare_lora_student_from_init,
    unstack_merged_pair,
)
from gmlx.tune.rl_losses import (
    PreferencePair,
    build_pair_microbatches,
    dpo_loss,
    select_online_pairs,
    simpo_loss,
)
from gmlx.tune.session import TrainingSession


class _SimpleTok:
    def __init__(self, eos_id=2):
        self._tokenizer = self
        self.eos_token_id = eos_id
        self.eos_token_ids = [eos_id]
        self.all_special_ids = [0, 1, eos_id]
        self.chat_template = ""

    def encode(self, text, add_special_tokens=True):
        ids = [3 + (ord(c) % 20) for c in text]
        return [1, *ids] if add_special_tokens else ids

    def decode(self, ids, skip_special_tokens=False):
        return "".join(chr(ord("a") + (int(i) % 26)) for i in ids)

    def apply_chat_template(self, messages, tokenize=False, add_generation_prompt=True, **_kw):
        return "|".join(m["content"] for m in messages)


def _tiny_dense(seed=0):
    args = llama.ModelArgs(
        model_type="llama",
        hidden_size=32,
        num_hidden_layers=2,
        intermediate_size=64,
        num_attention_heads=4,
        num_key_value_heads=2,
        rms_norm_eps=1e-5,
        vocab_size=48,
    )
    mx.random.seed(seed)
    m = llama.Model(args)
    mx.eval(m.parameters())
    return m, args


def _tiny_gemma2(seed=0):
    args = gemma2.ModelArgs(
        model_type="gemma2",
        hidden_size=32,
        num_hidden_layers=2,
        intermediate_size=64,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=8,
        rms_norm_eps=1e-6,
        vocab_size=48,
        final_logit_softcapping=30.0,
        attn_logit_softcapping=50.0,
    )
    mx.random.seed(seed)
    m = gemma2.Model(args)
    mx.eval(m.parameters())
    return m, args


def _tiny_gdn(seed=0):
    from gmlx.load.loader import build_model
    from tiny_train_archs import _conv_weights_at_full_fan_in

    cfg = dict(
        model_type="qwen3_5",
        hidden_size=64,
        intermediate_size=128,
        linear_num_value_heads=4,
        linear_num_key_heads=2,
        linear_key_head_dim=16,
        linear_value_head_dim=16,
        linear_conv_kernel_dim=4,
        num_hidden_layers=2,
        num_attention_heads=4,
        rms_norm_eps=1e-6,
        vocab_size=48,
        num_key_value_heads=2,
        max_position_embeddings=256,
        tie_word_embeddings=False,
        head_dim=16,
        rope_parameters={
            "type": "default",
            "mrope_section": [2, 1, 1],
            "rope_theta": 1e4,
            "partial_rotary_factor": 0.25,
        },
        full_attention_interval=2,
    )
    mx.random.seed(seed)
    m, _ = build_model(cfg)
    _conv_weights_at_full_fan_in(m, seed=seed)
    mx.eval(m.parameters())
    return m, cfg


def _cfg_dict(args) -> dict:
    if isinstance(args, dict):
        return args
    return dict(vars(args))


def _write_raw_adapter(path: Path, arch: str, alpha: float, tensors: dict[str, np.ndarray]) -> str:
    writer = gguf.GGUFWriter(str(path), arch)
    writer.add_type(gguf.GGUFType.ADAPTER)
    writer.add_string(gguf.Keys.Adapter.TYPE, "lora")
    writer.add_float32(gguf.Keys.Adapter.LORA_ALPHA, float(alpha))
    for name, arr in tensors.items():
        writer.add_tensor(name, np.asarray(arr, dtype=np.float32))
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()
    return str(path)


def _make_dense_sft_adapter(tmp_path: Path, name: str = "sft.gguf", *, num_layers: int = 2, rank: int = 3, alpha: float = 6.0) -> str:
    m, args = _tiny_dense(seed=0)
    lora_mod.prepare_lora_student(
        m, rank=rank, scale=None, alpha=alpha, dropout=0.0, num_layers=num_layers, keys=lora_mod.LORA_KEYS
    )
    rng = np.random.default_rng(123)
    for _k, mod in m.named_modules():
        if hasattr(mod, "lora_a") and hasattr(mod, "lora_b"):
            mod.lora_a = mx.array(rng.normal(0.0, 0.2, mod.lora_a.shape).astype(np.float32))
            mod.lora_b = mx.array(rng.normal(0.0, 0.2, mod.lora_b.shape).astype(np.float32))
    mx.eval(m.trainable_parameters())
    out = str(tmp_path / name)
    lora_mod.save_trained_adapter(
        m, _cfg_dict(args), base_arch="llama", out_path=out, scale=alpha / rank, rank=rank
    )
    return out


def _gdn_base_names() -> dict[str, tuple]:
    return {
        "blk.0.ssm_beta_alpha.weight": (
            ("blk.0.ssm_beta.weight", 4),
            ("blk.0.ssm_alpha.weight", 4),
        ),
        "blk.1.attn_q.weight": (("blk.1.attn_q.weight", None),),
        "blk.0.ffn_down.weight": (("blk.0.ffn_down.weight", None),),
    }


def _forward_logits(model, ids: mx.array) -> mx.array:
    out = model(ids)
    mx.eval(out)
    return out


@f32_exact
@pytest.mark.parametrize("sft_layers", [2, 1])
def test_init_adapter_reference_parity_dense_and_superset(tmp_path, sft_layers):
    sft_path = _make_dense_sft_adapter(tmp_path, f"sft_l{sft_layers}.gguf", num_layers=sft_layers, rank=3, alpha=6.0)
    ids = mx.array([[1, 4, 7, 10, 13]], dtype=mx.int32)

    m_ref, a_ref = _tiny_dense(seed=0)
    apply_gguf_adapter(m_ref, _cfg_dict(a_ref), sft_path, base_arch="llama")
    expected = _forward_logits(m_ref, ids)

    m_rl, a_rl = _tiny_dense(seed=0)
    info = prepare_lora_student_from_init(
        m_rl, _cfg_dict(a_rl), sft_path, base_arch="llama", num_layers=None, keys=lora_mod.LORA_KEYS
    )
    assert info.n_sft_modules == sft_layers * len(lora_mod.LORA_KEYS)
    assert info.n_modules == 2 * len(lora_mod.LORA_KEYS)

    with TrainingSession(
        m_rl, grad_checkpoint=False, rollout_batch_size=0, ref_factors=info.ref_factors
    ) as sess:
        with sess.reference():
            got_ref = _forward_logits(m_rl, ids)
        diff_ref = float(mx.abs(got_ref - expected).max().item())
        assert diff_ref < 1e-4

        # Perturb trainable LoRA weights and verify reference still matches SFT.
        for _k, mod in m_rl.named_modules():
            if hasattr(mod, "lora_b"):
                mod.lora_b = mod.lora_b + 0.5
        mx.eval(m_rl.trainable_parameters())
        got_pert = _forward_logits(m_rl, ids)
        assert float(mx.abs(got_pert - expected).max().item()) > 1e-2
        with sess.reference():
            got_ref_after = _forward_logits(m_rl, ids)
        assert float(mx.abs(got_ref_after - expected).max().item()) < 1e-4


@f32_exact
def test_init_adapter_gdn_ssm_beta_alpha_reference_and_roundtrip(tmp_path):
    rng = np.random.default_rng(7)
    r = 2
    in_dim = 64
    out_half = 4
    a0 = rng.normal(0.0, 0.2, (r, in_dim)).astype(np.float32)
    a1 = rng.normal(0.0, 0.2, (r, in_dim)).astype(np.float32)
    b0 = rng.normal(0.0, 0.2, (out_half, r)).astype(np.float32)
    b1 = rng.normal(0.0, 0.2, (out_half, r)).astype(np.float32)
    a_merged = np.concatenate([a0, a1], axis=0)
    b_merged = np.zeros((2 * out_half, 2 * r), dtype=np.float32)
    b_merged[:out_half, :r] = 2.0 * b0
    b_merged[out_half:, r:] = 2.0 * b1
    alpha = 4.0
    sft_path = _write_raw_adapter(
        tmp_path / "gdn_sft.gguf",
        "qwen35",
        alpha,
        {
            "blk.0.ssm_beta_alpha.weight.lora_a": a_merged,
            "blk.0.ssm_beta_alpha.weight.lora_b": b_merged,
        },
    )
    ids = mx.array([[1, 5, 9, 11]], dtype=mx.int32)

    m_ref, cfg_ref = _tiny_gdn(seed=0)
    apply_gguf_adapter(m_ref, cfg_ref, sft_path, base_arch="qwen35")
    expected = _forward_logits(m_ref, ids)

    m_rl, cfg_rl = _tiny_gdn(seed=0)
    info = prepare_lora_student_from_init(
        m_rl, cfg_rl, sft_path, base_arch="qwen35", num_layers=None, keys=()
    )
    assert info.modal_rank == r
    assert info.n_sft_modules == 2
    assert info.n_modules == 2
    with TrainingSession(
        m_rl, grad_checkpoint=False, rollout_batch_size=0, ref_factors=info.ref_factors
    ) as sess:
        with sess.reference():
            got = _forward_logits(m_rl, ids)
    assert float(mx.abs(got - expected).max().item()) < 1e-4

    # Export back and verify K=2 merged pair rank invariance.
    out_path = str(tmp_path / "gdn_out.gguf")
    lora_mod.save_trained_adapter(
        m_rl, cfg_rl, base_arch="qwen35", out_path=out_path, base_names=_gdn_base_names()
    )
    reloaded = load_lora_adapter(out_path, base_arch="qwen35")
    p_b = "model.layers.0.linear_attn.in_proj_b"
    assert reloaded.modules[p_b].a.shape == (2 * r, in_dim)
    assert reloaded.modules[p_b].b.shape == (2 * out_half, 2 * r)

    m_check, cfg_check = _tiny_gdn(seed=0)
    apply_gguf_adapter(m_check, cfg_check, out_path, base_arch="qwen35")
    got_reloaded = _forward_logits(m_check, ids)
    assert float(mx.abs(got_reloaded - expected).max().item()) < 1e-4


def test_merged_pair_unstack_all_cases():
    from gmlx.load.adapter import LoraModule

    def _mk(a, b, alpha):
        rank = int(a.shape[0])
        scale = alpha / rank if alpha else 1.0
        lm0 = LoraModule("p0", mx.array(a), mx.array(b[:4]), rank=rank, scale=scale)
        lm1 = LoraModule("p1", mx.array(a), mx.array(b[4:]), rank=rank, scale=scale)
        return lm0, lm1

    rng = np.random.default_rng(1)
    # 1. Step-0 both-zero with R_total == 2 * r_modal -> K=2 at r_modal.
    a4 = rng.normal(0.0, 0.1, (4, 8)).astype(np.float32)
    b0_z = np.zeros((8, 4), dtype=np.float32)
    act, sib = unstack_merged_pair("p0", "p1", *_mk(a4, b0_z, 8.0), alpha=8.0, r_modal=2)
    assert set(act) == {"p0", "p1"} and not sib
    assert act["p0"][2] == 2 and act["p1"][2] == 2
    assert act["p0"][3] == pytest.approx(4.0)

    # 1b. Step-0 both-zero with R_total != 2 * r_modal -> K=1 at R_total.
    act, sib = unstack_merged_pair("p0", "p1", *_mk(a4, b0_z, 8.0), alpha=8.0, r_modal=3)
    assert act["p0"][2] == 4 and act["p1"][2] == 4
    assert act["p0"][3] == pytest.approx(2.0)

    # 2. K=2 with zero-grad sibling (b1 == 0, b0[:, r:] == 0).
    b_zg = np.zeros((8, 4), dtype=np.float32)
    b_zg[:4, :2] = rng.normal(0.0, 0.2, (4, 2))
    act, sib = unstack_merged_pair("p0", "p1", *_mk(a4, b_zg, 8.0), alpha=8.0, r_modal=2)
    assert set(act) == {"p0", "p1"} and not sib
    assert act["p0"][2] == 2 and act["p1"][2] == 2
    assert act["p0"][3] == pytest.approx(4.0)

    # 3. K=1 single trained sibling (b0 dense across all 4 cols, b1 all zero).
    b_k1 = np.zeros((8, 4), dtype=np.float32)
    b_k1[:4, :] = rng.normal(0.0, 0.2, (4, 4))
    act, sib = unstack_merged_pair("p0", "p1", *_mk(a4, b_k1, 8.0), alpha=8.0, r_modal=2)
    assert list(act) == ["p0"] and sib == {"p1": 4}
    assert act["p0"][2] == 4 and act["p0"][3] == pytest.approx(2.0)

    # 4. Dense shared-a PEFT (both non-zero across all cols).
    b_dense = rng.normal(0.0, 0.2, (8, 4)).astype(np.float32)
    act, sib = unstack_merged_pair("p0", "p1", *_mk(a4, b_dense, 8.0), alpha=8.0, r_modal=2)
    assert set(act) == {"p0", "p1"} and not sib
    assert act["p0"][2] == 4 and act["p1"][2] == 4

    # 5. alpha == 0 keeps scale=1.0 and does not divide b by K.
    b_k2 = np.zeros((8, 4), dtype=np.float32)
    b_k2[:4, :2] = 3.0
    b_k2[4:, 2:] = 5.0
    act, sib = unstack_merged_pair("p0", "p1", *_mk(a4, b_k2, 0.0), alpha=0.0, r_modal=2)
    assert act["p0"][3] == pytest.approx(1.0)
    assert np.allclose(np.array(act["p0"][1]), 3.0)
    assert np.allclose(np.array(act["p1"][1]), 5.0)


@f32_exact
def test_mixed_rank_and_k1_sibling_roundtrip(tmp_path):
    rng = np.random.default_rng(11)
    # Build a GDN SFT adapter with a K=1 merged pair (rank 4) and a dense q_proj (rank 2).
    # qwen3_5 gated q_proj outputs 2 * num_attention_heads * head_dim = 128.
    a_m = rng.normal(0.0, 0.2, (4, 64)).astype(np.float32)
    b_m = np.zeros((8, 4), dtype=np.float32)
    b_m[:4, :] = rng.normal(0.0, 0.2, (4, 4))
    a_q = rng.normal(0.0, 0.2, (2, 64)).astype(np.float32)
    b_q = rng.normal(0.0, 0.2, (128, 2)).astype(np.float32)
    sft_path = _write_raw_adapter(
        tmp_path / "mixed.gguf",
        "qwen35",
        8.0,
        {
            "blk.0.ssm_beta_alpha.weight.lora_a": a_m,
            "blk.0.ssm_beta_alpha.weight.lora_b": b_m,
            "blk.1.attn_q.weight.lora_a": a_q,
            "blk.1.attn_q.weight.lora_b": b_q,
        },
    )

    m, cfg = _tiny_gdn(seed=0)
    # Targeting both merged siblings should force p1 to inherit rank 4.
    with pytest.raises(ValueError, match="conflicts"):
        prepare_lora_student_from_init(
            m,
            cfg,
            sft_path,
            base_arch="qwen35",
            rank=2,
            num_layers=None,
            keys=("linear_attn.in_proj_a", "linear_attn.in_proj_b", "self_attn.q_proj"),
        )

    m_rl, cfg_rl = _tiny_gdn(seed=0)
    info = prepare_lora_student_from_init(
        m_rl,
        cfg_rl,
        sft_path,
        base_arch="qwen35",
        num_layers=None,
        keys=("linear_attn.in_proj_a", "linear_attn.in_proj_b", "self_attn.q_proj"),
    )
    assert info.n_modules == 3
    # Perturb the untrained sibling (in_proj_a) so K=1 -> K=2 re-export is non-zero.
    sib_mod = dict(m_rl.named_modules())["language_model.model.layers.0.linear_attn.in_proj_a"]
    sib_mod.lora_b = mx.full(sib_mod.lora_b.shape, 0.15, dtype=mx.float32)
    mx.eval(sib_mod.lora_b)
    ids = mx.array([[1, 5, 9, 11]], dtype=mx.int32)
    expected = _forward_logits(m_rl, ids)

    out_path = str(tmp_path / "mixed_out.gguf")
    lora_mod.save_trained_adapter(
        m_rl, cfg_rl, base_arch="qwen35", out_path=out_path, base_names=_gdn_base_names()
    )
    m_reload, cfg_reload = _tiny_gdn(seed=0)
    apply_gguf_adapter(m_reload, cfg_reload, out_path, base_arch="qwen35")
    got = _forward_logits(m_reload, ids)
    assert float(mx.abs(got - expected).max().item()) < 1e-4

    # Passing rank= on a mixed-rank model must raise ValueError.
    with pytest.raises(ValueError, match="mixed-rank"):
        lora_mod.save_trained_adapter(
            m_rl, cfg_rl, base_arch="qwen35", out_path=str(tmp_path / "bad.gguf"), rank=2, base_names=_gdn_base_names()
        )


def test_init_adapter_refusals_and_rescale_init_scale(tmp_path):
    rng = np.random.default_rng(3)
    # 1. token_embd refusal
    emb_path = _write_raw_adapter(
        tmp_path / "emb.gguf",
        "llama",
        4.0,
        {
            "token_embd.weight.lora_a": rng.normal(0, 0.1, (48, 2)).astype(np.float32),
            "token_embd.weight.lora_b": rng.normal(0, 0.1, (32, 2)).astype(np.float32),
        },
    )
    m, args = _tiny_dense(seed=0)
    with pytest.raises(ValueError, match="token_embd"):
        prepare_lora_student_from_init(m, _cfg_dict(args), emb_path, base_arch="llama")

    # 2. lm_head / output.weight refusal
    head_path = _write_raw_adapter(
        tmp_path / "head.gguf",
        "llama",
        4.0,
        {
            "output.weight.lora_a": rng.normal(0, 0.1, (2, 32)).astype(np.float32),
            "output.weight.lora_b": rng.normal(0, 0.1, (48, 2)).astype(np.float32),
        },
    )
    with pytest.raises(ValueError, match="output head"):
        prepare_lora_student_from_init(m, _cfg_dict(args), head_path, base_arch="llama")

    # 3. 3D expert refusal
    exp_path = _write_raw_adapter(
        tmp_path / "exp.gguf",
        "qwen3moe",
        4.0,
        {
            "blk.0.ffn_down_exps.weight.lora_a": rng.normal(0, 0.1, (4, 2, 16)).astype(np.float32),
            "blk.0.ffn_down_exps.weight.lora_b": rng.normal(0, 0.1, (4, 32, 2)).astype(np.float32),
        },
    )
    with pytest.raises(ValueError, match="expert"):
        prepare_lora_student_from_init(m, _cfg_dict(args), exp_path, base_arch="qwen3moe")

    # 4. Conflicting rank and scale, plus --rescale-init-scale invariance
    sft_path = _make_dense_sft_adapter(tmp_path, "sft_r3.gguf", num_layers=2, rank=3, alpha=6.0)
    with pytest.raises(ValueError, match="conflicts"):
        prepare_lora_student_from_init(m, _cfg_dict(args), sft_path, base_arch="llama", rank=4)
    with pytest.raises(ValueError, match="rescale-init-scale"):
        prepare_lora_student_from_init(m, _cfg_dict(args), sft_path, base_arch="llama", scale=4.0)

    ids = mx.array([[1, 4, 7, 10]], dtype=mx.int32)
    m_base, a_base = _tiny_dense(seed=0)
    apply_gguf_adapter(m_base, _cfg_dict(a_base), sft_path, base_arch="llama")
    expected = _forward_logits(m_base, ids)

    m_res, a_res = _tiny_dense(seed=0)
    info = prepare_lora_student_from_init(
        m_res, _cfg_dict(a_res), sft_path, base_arch="llama", scale=4.0, rescale_init_scale=True
    )
    got = _forward_logits(m_res, ids)
    assert float(mx.abs(got - expected).max().item()) < 1e-4
    # ref_factors still holds original scale=2.0.
    for _a, _b, s in info.ref_factors.values():
        assert s == pytest.approx(2.0)


@f32_exact
def test_init_adapter_rlvr_step0_kl_and_resume(tmp_path):
    sft_path = _make_dense_sft_adapter(tmp_path, "sft_kl.gguf", num_layers=2, rank=2, alpha=4.0)
    tok = _SimpleTok(eos_id=99)
    prompts = [{"prompt": "alpha"}, {"prompt": "beta"}]
    reward_fn = lambda _m, t: float(t.sample_idx)
    base_kw = dict(
        algo="dr_grpo",
        steps=2,
        prompts_per_step=1,
        group_size=2,
        rollout_batch_size=2,
        micro_batch=1,
        max_completion_tokens=4,
        overlong_handling="keep",
        kl_beta=0.1,
        grad_checkpoint=False,
        init_adapter=sft_path,
        learning_rate=1e-2,
        seed=5,
    )
    m_full, a_full = _tiny_dense(seed=0)
    res_full = rl_mod.train_rl_model(
        m_full, tok, _cfg_dict(a_full), prompts=prompts, reward_fn=reward_fn,
        base_arch="llama", config=rl_mod.RLConfig(**base_kw),
    )
    assert res_full["metrics"][0]["kl"] < 1e-5
    assert res_full["metrics"][1]["kl"] > 0.0

    # Resume keeps SFT reference intact.
    ckpt_dir = tmp_path / "ckpt_init"
    hits = [0]

    def stop_one():
        hits[0] += 1
        return hits[0] >= 2

    m_part, a_part = _tiny_dense(seed=0)
    rl_mod.train_rl_model(
        m_part, tok, _cfg_dict(a_part), prompts=prompts, reward_fn=reward_fn,
        base_arch="llama", config=rl_mod.RLConfig(**base_kw, ckpt_dir=str(ckpt_dir), save_every=1),
        should_stop=stop_one,
    )
    m_res, a_res = _tiny_dense(seed=0)
    res_res = rl_mod.train_rl_model(
        m_res, tok, _cfg_dict(a_res), prompts=prompts, reward_fn=reward_fn,
        base_arch="llama", config=rl_mod.RLConfig(**base_kw, ckpt_dir=str(ckpt_dir), resume=True),
    )
    assert res_res["metrics"][1]["kl"] == pytest.approx(res_full["metrics"][1]["kl"], abs=1e-4)
    assert res_res["metrics"][1]["pg_loss"] == pytest.approx(res_full["metrics"][1]["pg_loss"], abs=1e-4)


@f32_exact
@pytest.mark.parametrize("algo", ["dpo", "simpo"])
@pytest.mark.parametrize("micro_batch", [1, 2])
def test_preference_two_stage_gradient_parity(algo, micro_batch):
    pairs = [
        PreferencePair(prompt_ids=[1, 4, 5], chosen_ids=[6, 7, 8], rejected_ids=[9, 10]),
        PreferencePair(prompt_ids=[1, 11], chosen_ids=[12, 13, 14, 15], rejected_ids=[16, 17, 18]),
    ]
    beta = 0.2
    gamma = 0.5
    m_a, _args = _tiny_dense(seed=0)
    m_b, _ = _tiny_dense(seed=0)
    for mdl in (m_a, m_b):
        mx.random.seed(1)
        lora_mod.prepare_lora_student(mdl, rank=2, scale=None, alpha=4.0, dropout=0.0, num_layers=2, keys=lora_mod.LORA_KEYS)
        for _k, mod in mdl.named_modules():
            if hasattr(mod, "lora_b"):
                mod.lora_b = mx.full(mod.lora_b.shape, 0.05, dtype=mx.float32)
        mx.eval(mdl.trainable_parameters())

    mbs = build_pair_microbatches(pairs, micro_batch=micro_batch)
    head_a = head_spec_from_model(m_a)
    head_b = head_spec_from_model(m_b)

    # Reference logprobs for DPO.
    ref_by_mb = []
    if algo == "dpo":
        with TrainingSession(m_a, grad_checkpoint=False, rollout_batch_size=0) as sess:
            with sess.reference():
                for mb in mbs:
                    h = trunk_hidden(m_a, mb.input_ids)
                    hg = gather_positions(h, mb.positions)
                    rlp, _ = chunked_token_logprobs(hg, head_a, mb.next_ids, C=4)
                    mx.eval(rlp)
                    ref_by_mb.append(mx.stop_gradient(rlp))

    # Naive full-logits grads.
    def _naive_loss(mdl):
        total = mx.array(0.0, dtype=mx.float32)
        for idx_mb, mb in enumerate(mbs):
            logits = mdl(mb.input_ids).astype(mx.float32)
            lsm = logits[:, :-1, :] - mx.logsumexp(logits[:, :-1, :], axis=-1, keepdims=True)
            flat = lsm.reshape(-1, lsm.shape[-1])
            picked = flat[mb.positions, mb.next_ids]
            if algo == "dpo":
                total = total + dpo_loss(
                    picked, ref_logp=ref_by_mb[idx_mb],
                    chosen_slices=mb.chosen_slices, rejected_slices=mb.rejected_slices,
                    n_pairs=len(pairs), beta=beta,
                )
            else:
                total = total + simpo_loss(
                    picked, chosen_slices=mb.chosen_slices, rejected_slices=mb.rejected_slices,
                    n_pairs=len(pairs), beta=beta, gamma=gamma,
                )
        return total

    with TrainingSession(m_a, grad_checkpoint=False, rollout_batch_size=0) as sess:
        with sess.train_step():
            loss_naive, grads_naive = nn.value_and_grad(m_a, _naive_loss)(m_a)
            mx.eval(loss_naive, grads_naive)

    # Two-stage chunked grads.
    from mlx.utils import tree_map

    acc_grads = None
    loss_chunked = 0.0
    with TrainingSession(m_b, grad_checkpoint=False, rollout_batch_size=0) as sess:
        with sess.train_step():
            for idx_mb, mb in enumerate(mbs):
                h = trunk_hidden(m_b, mb.input_ids)
                mx.eval(h)
                hg = gather_positions(h, mb.positions)
                lp, _ = chunked_token_logprobs(hg, head_b, mb.next_ids, C=4)
                if algo == "dpo":
                    def _fl(x, _r=ref_by_mb[idx_mb], _cw=mb.chosen_slices, _cl=mb.rejected_slices):
                        return dpo_loss(x, ref_logp=_r, chosen_slices=_cw, rejected_slices=_cl, n_pairs=len(pairs), beta=beta)
                else:
                    def _fl(x, _cw=mb.chosen_slices, _cl=mb.rejected_slices):
                        return simpo_loss(x, chosen_slices=_cw, rejected_slices=_cl, n_pairs=len(pairs), beta=beta, gamma=gamma)
                lv, dlp = mx.value_and_grad(_fl, argnums=0)(lp)
                mx.eval(lv, dlp)
                loss_chunked += float(lv.item())
                dh = chunked_token_logprobs_vjp(hg, head_b, mb.next_ids, d_logp=dlp, C=4)
                mx.eval(dh)

                def _tl(mdl, _i=mb.input_ids, _p=mb.positions, _l=lv, _dh=dh):
                    return trunk_surrogate(trunk_hidden(mdl, _i), _p, head_b, _l, _dh)

                _, gs = nn.value_and_grad(m_b, _tl)(m_b)
                mx.eval(gs)
                acc_grads = gs if acc_grads is None else tree_map(mx.add, acc_grads, gs)

    assert abs(loss_chunked - float(loss_naive.item())) < 1e-4
    gn = dict(tree_flatten(grads_naive))
    gc = dict(tree_flatten(acc_grads))
    assert set(gn) == set(gc)
    for k in gn:
        diff = float(np.abs(np.array(gn[k]) - np.array(gc[k])).max())
        assert diff < 1e-4, f"{algo} mb={micro_batch} grad mismatch on {k}: {diff}"


@f32_exact
def test_offline_dpo_simpo_and_online_dpo(tmp_path, monkeypatch):
    tok = _SimpleTok(eos_id=99)
    pairs = [
        {"prompt": "alpha", "chosen": "good", "rejected": "bad"},
        {"prompt": "beta", "chosen": "yes", "rejected": "no"},
    ]
    eval_pairs = [{"prompt": "gamma", "chosen": "right", "rejected": "wrong"}]

    # Offline DPO with eval + resume equivalence.
    dpo_kw = dict(
        algo="dpo",
        steps=2,
        prompts_per_step=2,
        micro_batch=1,
        dpo_beta=0.2,
        grad_checkpoint=False,
        rank=2,
        learning_rate=1e-2,
        eval_dpo_pairs=eval_pairs,
        eval_every=1,
        seed=3,
    )
    m_full, a_full = _tiny_dense(seed=0)
    res_full = rl_mod.train_rl_model(
        m_full, tok, _cfg_dict(a_full), dpo_pairs=pairs, config=rl_mod.RLConfig(**dpo_kw)
    )
    assert len(res_full["eval_metrics"]) == 3
    assert res_full["metrics"][0]["pg_loss"] == pytest.approx(float(np.log(2.0)), abs=1e-4)

    ckpt_dir = tmp_path / "dpo_ckpt"
    stop_flag = [False]
    orig_save_ckpt = rl_mod.save_rl_checkpoint

    def spy_save_ckpt(ckpt_d, mdl, opt_s, state_s, **kw):
        orig_save_ckpt(ckpt_d, mdl, opt_s, state_s, **kw)
        if int(state_s.get("next_step", 0)) >= 1:
            stop_flag[0] = True

    monkeypatch.setattr(rl_mod, "save_rl_checkpoint", spy_save_ckpt)
    m_p, a_p = _tiny_dense(seed=0)
    rl_mod.train_rl_model(
        m_p, tok, _cfg_dict(a_p), dpo_pairs=pairs,
        config=rl_mod.RLConfig(**dpo_kw, ckpt_dir=str(ckpt_dir), save_every=1),
        should_stop=lambda: stop_flag[0],
    )
    monkeypatch.setattr(rl_mod, "save_rl_checkpoint", orig_save_ckpt)
    m_r, a_r = _tiny_dense(seed=0)
    res_r = rl_mod.train_rl_model(
        m_r, tok, _cfg_dict(a_r), dpo_pairs=pairs,
        config=rl_mod.RLConfig(**dpo_kw, ckpt_dir=str(ckpt_dir), resume=True),
    )
    assert res_r["metrics"][1]["pg_loss"] == pytest.approx(res_full["metrics"][1]["pg_loss"], abs=1e-4)

    # Offline SimPO skips sess.reference() during training (only the pre-step-0
    # head_backward_gap check enters it once).
    ref_calls = [0]
    orig_ref = TrainingSession.reference

    def spy_ref(self):
        ref_calls[0] += 1
        return orig_ref(self)

    monkeypatch.setattr(TrainingSession, "reference", spy_ref)
    m_s, a_s = _tiny_dense(seed=0)
    res_s = rl_mod.train_rl_model(
        m_s, tok, _cfg_dict(a_s), dpo_pairs=pairs,
        config=rl_mod.RLConfig(
            algo="simpo", steps=2, prompts_per_step=2, micro_batch=1,
            dpo_beta=0.2, simpo_gamma=0.5, grad_checkpoint=False, rank=2,
            learning_rate=1e-2, seed=3,
        ),
    )
    assert ref_calls[0] == 1
    assert res_s["metrics"][0]["ref_s"] == 0.0
    assert res_s["metrics"][1]["ref_s"] == 0.0

    # Online DPO with zero-var group skip test.
    trajs = [
        RolloutTrajectory(0, 0, [1, 4], [5, 6], [1, 1], [0.0, 0.0], "stop", "a", "", "a", "p", {}),
        RolloutTrajectory(0, 1, [1, 4], [7, 8], [1, 1], [0.0, 0.0], "stop", "b", "", "b", "p", {}),
        RolloutTrajectory(1, 0, [1, 5], [9], [1], [0.0], "stop", "c", "", "c", "q", {}),
        RolloutTrajectory(1, 1, [1, 5], [10], [1], [0.0], "stop", "d", "", "d", "q", {}),
    ]
    sel, zv = select_online_pairs(trajs, [1.0, 0.0, 0.5, 0.5], [True, True, True, True], [0, 0, 1, 1])
    assert len(sel) == 1 and sel[0].chosen_ids == [5, 6] and sel[0].rejected_ids == [7, 8]
    assert zv == pytest.approx(0.5)

    m_on, a_on = _tiny_dense(seed=0)
    res_on = rl_mod.train_rl_model(
        m_on, tok, _cfg_dict(a_on),
        prompts=[{"prompt": "alpha"}],
        reward_fn=lambda _m, t: float(t.sample_idx),
        config=rl_mod.RLConfig(
            algo="dpo", steps=2, prompts_per_step=1, group_size=2,
            rollout_batch_size=2, max_completion_tokens=4, overlong_handling="keep",
            grad_checkpoint=False, rank=2, learning_rate=1e-2, seed=4,
        ),
    )
    assert len(res_on["metrics"]) == 2

    m_ons, a_ons = _tiny_dense(seed=0)
    res_ons = rl_mod.train_rl_model(
        m_ons, tok, _cfg_dict(a_ons),
        prompts=[{"prompt": "alpha"}],
        reward_fn=lambda _m, t: float(t.sample_idx),
        config=rl_mod.RLConfig(
            algo="simpo", steps=2, prompts_per_step=1, group_size=2,
            rollout_batch_size=2, max_completion_tokens=4, overlong_handling="keep",
            grad_checkpoint=False, rank=2, learning_rate=1e-2, seed=4,
        ),
    )
    assert len(res_ons["metrics"]) == 2
    assert res_ons["metrics"][0]["ref_s"] == 0.0


@f32_exact
@pytest.mark.parametrize("builder", [_tiny_dense, _tiny_gemma2])
@pytest.mark.parametrize("temperature", [0.7, 1.5])
def test_recording_sampler_temperature_logprob_parity(builder, temperature):
    model, args = builder(seed=0)
    tok = _SimpleTok(eos_id=99)
    prompts = [{"prompt": "hello"}, {"prompt": "world"}]
    with TrainingSession(model, grad_checkpoint=False, rollout_batch_size=2) as sess:
        with sess.rollout():
            trajs1, _ = rollout_batch(
                model, tok, args, prompts, group_size=2, max_completion_tokens=5,
                rollout_batch_size=2, seed=11, step=0, temperature=temperature,
            )
            trajs2, _ = rollout_batch(
                model, tok, args, prompts, group_size=2, max_completion_tokens=5,
                rollout_batch_size=2, seed=11, step=0, temperature=temperature,
            )
    assert [t.completion_ids for t in trajs1] == [t.completion_ids for t in trajs2]
    assert any(
        trajs1[2 * i].completion_ids != trajs1[2 * i + 1].completion_ids
        for i in range(len(prompts))
    )
    # Verify exact temperature-scaled logprob parity including t=0.
    head = head_spec_from_model(model)
    max_gap = 0.0
    for t in trajs1:
        seq = mx.array([t.prompt_ids + t.completion_ids], dtype=mx.int32)
        h = trunk_hidden(model, seq)
        pos = mx.arange(len(t.prompt_ids) - 1, len(t.prompt_ids) - 1 + len(t.completion_ids), dtype=mx.int32)
        nxt = mx.array(t.completion_ids, dtype=mx.int32)
        hg = gather_positions(h, pos)
        lp, _ = chunked_token_logprobs(hg, head, nxt, C=4, temperature=temperature)
        mx.eval(lp)
        gap = float(np.abs(np.array(lp) - np.array(t.rollout_logprobs, dtype=np.float32)).max())
        max_gap = max(max_gap, gap)
    assert max_gap < 1e-4, f"temp={temperature} max logprob gap={max_gap}"


def test_temperature_validation_and_truncation_refusals():
    for bad_t in (0.0, -1.0, float("nan"), float("inf")):
        with pytest.raises(ValueError, match="temperature"):
            validate_rollout_sampling(temperature=bad_t)
    with pytest.raises(ValueError, match="top_p"):
        validate_rollout_sampling(temperature=0.8, top_p=0.9)
    with pytest.raises(ValueError, match="truncation"):
        RecordingPositionedSampler(temperature=0.8, top_k=5)


@f32_exact
def test_rlvr_two_step_non_unit_temperature():
    model, args = _tiny_dense(seed=0)
    tok = _SimpleTok(eos_id=99)
    res = rl_mod.train_rl_model(
        model, tok, _cfg_dict(args),
        prompts=[{"prompt": "alpha"}],
        reward_fn=lambda _m, t: float(t.sample_idx),
        config=rl_mod.RLConfig(
            algo="dr_grpo", steps=2, prompts_per_step=1, group_size=2,
            rollout_batch_size=2, max_completion_tokens=4, overlong_handling="keep",
            temperature=0.8, grad_checkpoint=False, rank=2, learning_rate=1e-2, seed=9,
        ),
    )
    assert len(res["metrics"]) == 2
    assert res["metrics"][0]["rollout_learner_gap"] < 1e-3


def test_dpo_pairs_loader_and_cli_validation(tmp_path):
    p_file = tmp_path / "pairs.jsonl"
    p_file.write_text(
        "\n".join(
            [
                json.dumps({"prompt": "hi", "chosen": "ok", "rejected": "no"}),
                json.dumps({"prompt": "ev", "chosen": "yes", "rejected": "nope", "split": "eval"}),
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    tr, ev = rl_reward.load_dpo_pairs_jsonl(str(p_file))
    assert len(tr) == 1 and len(ev) == 1
    rl_reward.validate_dpo_pair_items(tr)
    with pytest.raises(ValueError, match="non-empty string"):
        rl_reward.validate_dpo_pair_items([{"prompt": "hi", "chosen": "", "rejected": "no"}])

    out = str(tmp_path / "out.gguf")
    model = str(tmp_path / "fake.gguf")
    pr = tmp_path / "prompts.jsonl"
    pr.write_text(json.dumps({"prompt": "hi"}) + "\n", encoding="utf-8")

    # Missing data for RLVR / DPO.
    assert rl_cli.cmd_rl([model, "--adapter-out", out]) == 2
    assert rl_cli.cmd_rl([model, "--prompts", str(pr), "--adapter-out", out]) == 2
    # Conflicting offline --dpo-data with --prompts / --reward.
    assert rl_cli.cmd_rl([model, "--algo", "dpo", "--dpo-data", str(p_file), "--prompts", str(pr), "--adapter-out", out]) == 2
    assert rl_cli.cmd_rl([model, "--algo", "dpo", "--dpo-data", str(p_file), "--reward", "m:f", "--adapter-out", out]) == 2
    # Orphan eval flags.
    assert rl_cli.cmd_rl([model, "--algo", "dpo", "--dpo-data", str(p_file), "--eval-prompts", str(pr), "--adapter-out", out]) == 2
    assert rl_cli.cmd_rl([model, "--prompts", str(pr), "--reward", "m:f", "--eval-dpo-data", str(p_file), "--adapter-out", out]) == 2
    # Bad hyperparams.
    assert rl_cli.cmd_rl([model, "--algo", "dpo", "--dpo-data", str(p_file), "--dpo-beta", "0", "--adapter-out", out]) == 2
    assert rl_cli.cmd_rl([model, "--algo", "dpo", "--dpo-data", str(p_file), "--temperature", "0", "--adapter-out", out]) == 2
    assert rl_ckpt.adapter_file_identity(None) is None

    # Fingerprint must distinguish --lora-alpha vs --scale under --init-adapter.
    cfg_a = rl_mod.RLConfig(init_adapter=str(p_file), lora_alpha=16.0, rescale_init_scale=True)
    cfg_s = rl_mod.RLConfig(init_adapter=str(p_file), scale=16.0, rescale_init_scale=True)
    fp_a = rl_ckpt.rl_fingerprint(
        cfg_a, lora_mult=rl_mod._fingerprint_lora_mult(cfg_a),
        model_ident={"arch": "llama"}, prompts_hash="p", rollout_batch_size=0,
    )
    fp_s = rl_ckpt.rl_fingerprint(
        cfg_s, lora_mult=rl_mod._fingerprint_lora_mult(cfg_s),
        model_ident={"arch": "llama"}, prompts_hash="p", rollout_batch_size=0,
    )
    assert fp_a != fp_s

    # Empty dpo_pairs, eval_prompts on offline dpo, and kl_beta > 0 on dpo are refused.
    tok = _SimpleTok(eos_id=99)
    m, a = _tiny_dense(seed=0)
    with pytest.raises(ValueError, match="non-empty"):
        rl_mod.train_rl_model(m, tok, _cfg_dict(a), dpo_pairs=[], config=rl_mod.RLConfig(algo="dpo"))
    with pytest.raises(ValueError, match="cannot be combined"):
        rl_mod.train_rl_model(
            m, tok, _cfg_dict(a), dpo_pairs=[], prompts=[{"prompt": "hi"}],
            reward_fn=lambda _m, _t: 1.0, config=rl_mod.RLConfig(algo="dpo"),
        )
    with pytest.raises(ValueError, match="kl_beta"):
        rl_mod.train_rl_model(
            m, tok, _cfg_dict(a), dpo_pairs=[{"prompt": "hi", "chosen": "a", "rejected": "b"}],
            config=rl_mod.RLConfig(algo="dpo", kl_beta=0.1),
        )
    with pytest.raises(ValueError, match="eval_prompts"):
        rl_mod.train_rl_model(
            m, tok, _cfg_dict(a), dpo_pairs=[{"prompt": "hi", "chosen": "a", "rejected": "b"}],
            config=rl_mod.RLConfig(algo="dpo", eval_prompts=[{"prompt": "ev"}]),
        )


def test_recording_rollout_import_isolation_child_process():
    script = textwrap.dedent(
        """
        import sys
        import mlx.core as mx
        mx.set_default_device(mx.cpu)
        from gmlx._vendor.mlx_lm.models import llama
        from gmlx.gen.rollout import rollout_batch
        from gmlx.tune.session import TrainingSession

        class Tok:
            def __init__(self):
                self._tokenizer = self
                self.eos_token_id = 99
                self.eos_token_ids = [99]
                self.all_special_ids = [0, 1, 99]
                self.chat_template = ""
            def encode(self, text, add_special_tokens=True):
                return [1, 4, 5] if add_special_tokens else [4, 5]
            def decode(self, ids, skip_special_tokens=False):
                return "x" * len(ids)
            def apply_chat_template(self, messages, tokenize=False, add_generation_prompt=True, **_kw):
                return "p"

        args = llama.ModelArgs(
            model_type="llama", hidden_size=16, num_hidden_layers=1,
            intermediate_size=32, num_attention_heads=2, num_key_value_heads=2,
            rms_norm_eps=1e-5, vocab_size=32,
        )
        m = llama.Model(args)
        mx.eval(m.parameters())
        with TrainingSession(m, grad_checkpoint=False, rollout_batch_size=2) as sess:
            with sess.rollout():
                rollout_batch(
                    m, Tok(), args, [{"prompt": "hi"}],
                    group_size=2, max_completion_tokens=3, rollout_batch_size=2,
                    temperature=0.8, seed=1,
                )
        forbidden = [
            "fastapi",
            "gmlx.serve.patches",
            "gmlx.serve.bridge_vlm",
            "gmlx.serve.server",
            "gmlx._vendor.mlx_vlm.server",
        ]
        loaded = [name for name in forbidden if name in sys.modules]
        assert not loaded, f"forbidden modules loaded: {loaded}"
        """
    )
    env = dict(os.environ)
    env["KQUANT_FORCE_CPU"] = "1"
    res = subprocess.run(
        [sys.executable, "-c", script],
        env=env,
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert res.returncode == 0, res.stderr


@f32_exact
def test_pr3_review_fixes(tmp_path, monkeypatch):
    from gmlx.tune import rl_preflight

    tok = _SimpleTok(eos_id=99)
    # 1. Offline DPO refuses temperature != 1.0.
    m, a = _tiny_dense(seed=0)
    with pytest.raises(ValueError, match="temperature=1.0"):
        rl_mod.train_rl_model(
            m, tok, _cfg_dict(a),
            dpo_pairs=[{"prompt": "hi", "chosen": "ok", "rejected": "no"}],
            config=rl_mod.RLConfig(algo="dpo", temperature=0.8),
        )

    # 2. Online DPO at temperature=0.8 scores preference logprobs at T=1.0.
    seen_lp_temps: list[float] = []
    seen_vjp_temps: list[float] = []
    orig_lp = rl_mod.chunked_token_logprobs
    orig_vjp = rl_mod.chunked_token_logprobs_vjp

    def spy_lp(*args, **kw):
        seen_lp_temps.append(float(kw.get("temperature", 1.0)))
        return orig_lp(*args, **kw)

    def spy_vjp(*args, **kw):
        seen_vjp_temps.append(float(kw.get("temperature", 1.0)))
        return orig_vjp(*args, **kw)

    monkeypatch.setattr(rl_mod, "chunked_token_logprobs", spy_lp)
    monkeypatch.setattr(rl_mod, "chunked_token_logprobs_vjp", spy_vjp)
    m_on, a_on = _tiny_dense(seed=0)
    rl_mod.train_rl_model(
        m_on, tok, _cfg_dict(a_on),
        prompts=[{"prompt": "alpha"}],
        reward_fn=lambda _m, t: float(t.sample_idx),
        config=rl_mod.RLConfig(
            algo="dpo", steps=1, prompts_per_step=1, group_size=2,
            rollout_batch_size=2, max_completion_tokens=4, overlong_handling="keep",
            temperature=0.8, grad_checkpoint=False, rank=2, learning_rate=1e-2, seed=4,
        ),
    )
    assert seen_lp_temps and all(t == 1.0 for t in seen_lp_temps)
    assert seen_vjp_temps and all(t == 1.0 for t in seen_vjp_temps)

    # 3. ~/ expansion in prepare_lora_student_from_init.
    _make_dense_sft_adapter(tmp_path, "sft_home.gguf", num_layers=2, rank=2, alpha=4.0)
    monkeypatch.setenv("HOME", str(tmp_path))
    m_h, a_h = _tiny_dense(seed=0)
    info_h = prepare_lora_student_from_init(
        m_h, _cfg_dict(a_h), "~/sft_home.gguf", base_arch="llama", keys=lora_mod.LORA_KEYS
    )
    assert info_h.n_sft_modules == 2 * len(lora_mod.LORA_KEYS)

    # 4. Factor-shape mismatch guard names module and shapes.
    rng = np.random.default_rng(5)
    bad_shape = _write_raw_adapter(
        tmp_path / "bad_shape.gguf",
        "llama",
        4.0,
        {
            "blk.0.attn_q.weight.lora_a": rng.normal(0, 0.1, (2, 16)).astype(np.float32),
            "blk.0.attn_q.weight.lora_b": rng.normal(0, 0.1, (32, 2)).astype(np.float32),
        },
    )
    m_bs, a_bs = _tiny_dense(seed=0)
    with pytest.raises(ValueError, match="shape mismatch.*q_proj"):
        prepare_lora_student_from_init(m_bs, _cfg_dict(a_bs), bad_shape, base_arch="llama", keys=())

    # 5. num_layers=0 aligns with prepare_lora_student (adapts all layers).
    m_nl, a_nl = _tiny_dense(seed=0)
    info_nl = prepare_lora_student_from_init(
        m_nl, _cfg_dict(a_nl), str(tmp_path / "sft_home.gguf"),
        base_arch="llama", num_layers=0, keys=lora_mod.LORA_KEYS,
    )
    assert info_nl.n_modules == 2 * len(lora_mod.LORA_KEYS)

    # 6. Unmatched ref_factors key raises RuntimeError.
    with TrainingSession(
        m_h, grad_checkpoint=False, rollout_batch_size=0,
        ref_factors={"does.not.exist": (mx.zeros((32, 2)), mx.zeros((2, 32)), 1.0)},
    ) as sess:
        with pytest.raises(RuntimeError, match="does.not.exist"):
            with sess.reference():
                pass

    # 7. Default rank=None and explicit rank=8 produce identical fingerprints.
    cfg_none = rl_mod.RLConfig(rank=None)
    cfg_8 = rl_mod.RLConfig(rank=8)
    fp_none = rl_ckpt.rl_fingerprint(
        cfg_none, lora_mult=rl_mod._fingerprint_lora_mult(cfg_none),
        model_ident={"arch": "llama"}, prompts_hash="p", rollout_batch_size=8,
    )
    fp_8 = rl_ckpt.rl_fingerprint(
        cfg_8, lora_mult=rl_mod._fingerprint_lora_mult(cfg_8),
        model_ident={"arch": "llama"}, prompts_hash="p", rollout_batch_size=8,
    )
    assert fp_none == fp_8

    # 8. Offline preflight refusal omits --max-completion-tokens.
    plan = rl_preflight.RLMemoryPlan(
        family="dense", calibrated=True, n_layers=2, hidden_size=32, vocab_size=48,
        has_softcap=False, max_total_tokens=128, micro_batch=2, grad_checkpoint=True,
        rollout_batch_size=0, effective_kv_bits=None, working_budget=1e9,
        base_bytes=0.5e9, lora_opt_bytes=0.1e9, head_cache_bytes=0.1e9,
        rollout_kv_bytes=0.0, est_train_peak_bytes=0.5e9, cache_limit_bytes=0.25e9,
        est_peak_bytes=1.45e9, exceeds_budget=True,
    )
    msg = rl_preflight.format_preflight_refusal(plan, can_suggest_kv_bits=False)
    assert "--max-completion-tokens" not in msg


@f32_exact
def test_recording_sampler_mid_batch_eos_parity():
    model, args = _tiny_dense(seed=0)
    # Pick a token that the model actually generates in one row so EOS fires mid-batch.
    probe_tok = _SimpleTok(eos_id=99)
    with TrainingSession(model, grad_checkpoint=False, rollout_batch_size=4) as sess:
        with sess.rollout():
            probe_trajs, _ = rollout_batch(
                model, probe_tok, args, [{"prompt": "hello"}, {"prompt": "world"}],
                group_size=2, max_completion_tokens=6, rollout_batch_size=4,
                seed=17, step=0, temperature=1.2,
            )
    eos_tok = int(probe_trajs[0].completion_ids[1])
    assert any(t.completion_ids[1] != eos_tok for t in probe_trajs[1:])
    tok = _SimpleTok(eos_id=eos_tok)
    with TrainingSession(model, grad_checkpoint=False, rollout_batch_size=4) as sess:
        with sess.rollout():
            trajs, _ = rollout_batch(
                model, tok, args, [{"prompt": "hello"}, {"prompt": "world"}],
                group_size=2, max_completion_tokens=6, rollout_batch_size=4,
                seed=17, step=0, temperature=1.2,
            )
    assert any(t.finish_reason == "stop" for t in trajs)
    assert any(t.finish_reason == "length" for t in trajs)
    head = head_spec_from_model(model)
    for t in trajs:
        if t.finish_reason == "stop":
            assert t.completion_ids[-1] == eos_tok
            assert t.loss_mask[-1] == 1
        seq = mx.array([t.prompt_ids + t.completion_ids], dtype=mx.int32)
        h = trunk_hidden(model, seq)
        pos = mx.arange(
            len(t.prompt_ids) - 1,
            len(t.prompt_ids) - 1 + len(t.completion_ids),
            dtype=mx.int32,
        )
        hg = gather_positions(h, pos)
        lp, _ = chunked_token_logprobs(
            hg, head, mx.array(t.completion_ids, dtype=mx.int32), C=4, temperature=1.2
        )
        mx.eval(lp)
        gap = float(np.abs(np.array(lp) - np.array(t.rollout_logprobs, dtype=np.float32)).max())
        assert gap < 1e-4


def test_offline_session_skips_kv_policy_and_runs_preflight(monkeypatch):
    from gmlx.tune import rl_preflight
    from gmlx.tune import session as sess_mod

    model, _args = _tiny_dense(seed=0)
    monkeypatch.setattr(
        sess_mod,
        "resolve_rollout_kv_policy",
        lambda *_a, **_kw: (_ for _ in ()).throw(
            AssertionError("resolve_rollout_kv_policy must not run offline")
        ),
    )
    monkeypatch.setattr(sess_mod, "cpu_default_device", lambda: False)
    monkeypatch.setattr(sess_mod.mx.metal, "is_available", lambda: True)
    monkeypatch.setattr(sess_mod.mx, "set_wired_limit", lambda _v: 0)
    monkeypatch.setattr(sess_mod.mx, "set_cache_limit", lambda _v: 0)
    monkeypatch.setattr(sess_mod.mem_ceiling, "working_set_bytes", lambda: 16e9)
    monkeypatch.setattr(sess_mod.mem_ceiling, "cap_applies", lambda: False)
    monkeypatch.setattr(sess_mod.mem_ceiling, "ceiling_bytes", lambda _ws, outside=0: 10e9)
    monkeypatch.setattr(sess_mod.mem_ceiling, "reserve_bytes", lambda _mem: 1e9)
    monkeypatch.setattr(sess_mod.kernel_vm, "wired_bytes", lambda: 1e9)
    monkeypatch.setattr(sess_mod.kernel_vm, "unwired_bytes", lambda: 12e9)
    monkeypatch.setattr(sess_mod, "metal_value", lambda _k: 16e9)

    with TrainingSession(
        model,
        grad_checkpoint=False,
        kv_bits=8,
        rollout_batch_size=0,
        max_total_tokens=16,
        outside_wired=1e9,
        unwired_pre=12e9,
        base_bytes=0.5e9,
        lora_opt_bytes=0.1e9,
        head_cache_bytes=0.1e9,
    ) as sess:
        assert sess.effective_kv_bits is None
        assert sess.kv_policy is None
        assert sess.kv_costs == []
        assert sess.memory_plan is not None
        assert sess.memory_plan.rollout_kv_bytes == 0.0

    # Refusal path on offline runs must also skip probing kv_bits=8.
    monkeypatch.setattr(sess_mod.mem_ceiling, "ceiling_bytes", lambda _ws, outside=0: 0.2e9)
    with pytest.raises(rl_preflight.RLMemoryRefused):
        with TrainingSession(
            model,
            grad_checkpoint=False,
            kv_bits=None,
            rollout_batch_size=0,
            max_total_tokens=16,
            outside_wired=1e9,
            unwired_pre=12e9,
            base_bytes=0.5e9,
            lora_opt_bytes=0.1e9,
            head_cache_bytes=0.1e9,
        ):
            pass


@pytest.mark.parametrize("algo", ["dpo", "simpo"])
def test_preference_mode_refuses_entropy_coef_and_offline_kv_bits(algo):
    pair = [{"prompt": "p", "chosen": "c", "rejected": "r"}]
    prompt = [{"prompt": "p"}]
    with pytest.raises(ValueError, match="entropy_coef"):
        rl_mod._validate_data_mode(
            rl_mod.RLConfig(algo=algo, entropy_coef=0.01),
            prompts=None,
            dpo_pairs=pair,
            has_reward=False,
        )
    with pytest.raises(ValueError, match="entropy_coef"):
        rl_mod._validate_data_mode(
            rl_mod.RLConfig(algo=algo, entropy_coef=0.01, group_size=2),
            prompts=prompt,
            dpo_pairs=None,
            has_reward=True,
        )
    with pytest.raises(ValueError, match="kv_bits"):
        rl_mod._validate_data_mode(
            rl_mod.RLConfig(algo=algo, kv_bits=8),
            prompts=None,
            dpo_pairs=pair,
            has_reward=False,
        )


def test_extreme_small_temperature_refused():
    with pytest.raises(ValueError, match="1/temperature"):
        rl_mod.validate_rl_config(rl_mod.RLConfig(temperature=1e-320))
    with pytest.raises(ValueError, match="1/temperature"):
        validate_rollout_sampling(temperature=1e-320)


def test_recording_sampler_skips_draw_lp_when_rows_unset(monkeypatch):
    sampler = RecordingPositionedSampler(temperature=1.0)
    monkeypatch.setattr(
        mx,
        "async_eval",
        lambda *_a, **_kw: (_ for _ in ()).throw(
            AssertionError("async_eval must not run when _kq_rows is unset")
        ),
    )
    toks = sampler.sample_target(
        mx.zeros((2, 8), dtype=mx.float32), row_ids=[0, 1], positions=[0, 0]
    )
    mx.eval(toks)
    assert toks.shape == (2,)
    assert sampler.recorded_logprobs == {}


def test_build_pair_microbatches_length_sorts():
    pairs = [
        PreferencePair(prompt_ids=[1, 2], chosen_ids=list(range(3, 15)), rejected_ids=[3, 4]),
        PreferencePair(prompt_ids=[1], chosen_ids=[2, 3], rejected_ids=[4]),
        PreferencePair(prompt_ids=[1, 2], chosen_ids=[3], rejected_ids=[4, 5]),
        PreferencePair(prompt_ids=[1, 2], chosen_ids=list(range(3, 13)), rejected_ids=[3]),
    ]
    mbs = build_pair_microbatches(pairs, micro_batch=2)
    assert len(mbs) == 2
    assert mbs[0].pair_indices == [1, 2]
    assert mbs[1].pair_indices == [3, 0]
    assert mbs[0].input_ids.shape == (4, 4)
    assert mbs[1].input_ids.shape == (4, 14)


def test_init_adapter_keys_none_wraps_custom_to_lora(tmp_path):
    class _CustomDense(nn.Module):
        def __init__(self):
            super().__init__()
            self.wrapped_with = None

        def to_lora(self, *, r, scale, dropout=0.0):
            out = nn.Linear(4, 4, bias=False)
            out.lora_r = r
            out.lora_scale = scale
            out.lora_dropout = dropout
            out.is_custom_lora = True
            return out

    adapter_path = _make_dense_sft_adapter(tmp_path, "sft_custom.gguf", num_layers=2, rank=2, alpha=4.0)
    model, args = _tiny_dense(seed=0)
    model.model.layers[0].custom_proj = _CustomDense()
    prepare_lora_student_from_init(
        model, _cfg_dict(args), adapter_path, base_arch="llama", keys=None
    )
    wrapped = model.model.layers[0].custom_proj
    assert getattr(wrapped, "is_custom_lora", False) is True
    assert wrapped.lora_r == 2

    from mlx_kquant.nn import KQuantEmbedding, KQuantSwitchLinear
    from gmlx.tune.init_adapter import _is_wrappable_dense

    assert _is_wrappable_dense(nn.Embedding(4, 4), (KQuantSwitchLinear,)) is False
    assert _is_wrappable_dense(KQuantEmbedding.__new__(KQuantEmbedding), (KQuantSwitchLinear,)) is False
    assert _is_wrappable_dense(nn.Linear(4, 4), (KQuantSwitchLinear,)) is True
    assert _is_wrappable_dense(_CustomDense(), (KQuantSwitchLinear,)) is True


def test_render_prompt_rejects_empty_and_duplicate_system():
    from gmlx.gen.rollout import render_prompt

    class _EmptyTok(_SimpleTok):
        def encode(self, text, add_special_tokens=True):
            return [3 + (ord(c) % 20) for c in text]

    tok = _EmptyTok()
    with pytest.raises(ValueError, match="zero tokens"):
        render_prompt({"prompt": ""}, tok, apply_chat_template=False)
    with pytest.raises(ValueError, match="system"):
        render_prompt(
            {"messages": [{"role": "system", "content": "s"}, {"role": "user", "content": "u"}]},
            tok,
            system_prompt="extra",
        )


def test_reward_worker_rejects_malformed_errors_field():
    traj = RolloutTrajectory(
        prompt_idx=0,
        sample_idx=0,
        prompt_id="p0",
        prompt_text="q",
        prompt_ids=[1, 2],
        completion_ids=[3],
        rollout_logprobs=[0.0],
        loss_mask=[1],
        text="a",
        answer_text="a",
        thinking_text="",
        finish_reason="stop",
        meta={},
    )
    for payload in (
        '{"rewards": [1.0], "errors": "bad"}',
        '{"rewards": [1.0], "errors": [null, null]}',
    ):
        script = (
            "import sys\n"
            "for _ in sys.stdin:\n"
            f"    sys.stdout.write({payload!r} + '\\n')\n"
            "    sys.stdout.flush()\n"
        )
        with rl_reward.RewardWorker([sys.executable, "-c", script], timeout=5.0) as worker:
            with pytest.raises(rl_reward.RewardWorkerError, match="errors"):
                worker.score_batch(0, [traj], on_reward_error="abort")


def test_simpo_init_adapter_skips_ref_factors(tmp_path, monkeypatch):
    adapter_path = _make_dense_sft_adapter(tmp_path, "sft_simpo.gguf", num_layers=2, rank=2, alpha=4.0)
    model, args = _tiny_dense(seed=0)
    tok = _SimpleTok(eos_id=2)
    seen: list[object] = []
    real_sess = rl_mod.TrainingSession

    def _capture_sess(*a, **kw):
        seen.append(kw.get("ref_factors"))
        return real_sess(*a, **kw)

    monkeypatch.setattr(rl_mod, "TrainingSession", _capture_sess)
    rl_mod.train_rl_model(
        model,
        tok,
        args,
        base_arch="llama",
        dpo_pairs=[{"prompt": "hi", "chosen": "ok", "rejected": "no"}],
        config=rl_mod.RLConfig(
            algo="simpo",
            init_adapter=str(adapter_path),
            steps=1,
            prompts_per_step=1,
            micro_batch=1,
            grad_checkpoint=False,
            learning_rate=1e-3,
            seed=0,
        ),
    )
    assert seen == [None]


def test_dpo_simpo_defaults_fingerprints_and_saturation_warning(monkeypatch):
    assert rl_mod._effective_dpo_beta(rl_mod.RLConfig(algo="dpo")) == 0.1
    assert rl_mod._effective_dpo_beta(rl_mod.RLConfig(algo="simpo")) == 2.0
    assert rl_mod._effective_learning_rate(rl_mod.RLConfig(algo="dr_grpo")) == 3e-5
    assert rl_mod._effective_learning_rate(rl_mod.RLConfig(algo="dpo")) == 1e-5
    assert rl_mod._effective_learning_rate(rl_mod.RLConfig(algo="simpo")) == 1e-5
    assert rl_mod._effective_steps(rl_mod.RLConfig(algo="dr_grpo"), offline_pref=False) == 100
    assert rl_mod._effective_steps(rl_mod.RLConfig(algo="dpo", prompts_per_step=4), offline_pref=True, n_pairs=4) == 1
    assert rl_mod._effective_steps(rl_mod.RLConfig(algo="dpo", prompts_per_step=4), offline_pref=True, n_pairs=8) == 2
    assert rl_mod._effective_steps(rl_mod.RLConfig(algo="dpo", prompts_per_step=4), offline_pref=True, n_pairs=9) == 3
    assert rl_mod._effective_steps(rl_mod.RLConfig(algo="simpo", prompts_per_step=4), offline_pref=True, n_pairs=200) == 50

    for algo, beta, lr in (("dpo", 0.1, 1e-5), ("simpo", 2.0, 1e-5)):
        c_def = rl_mod.RLConfig(algo=algo, prompts_per_step=4)
        c_exp = rl_mod.RLConfig(algo=algo, prompts_per_step=4, dpo_beta=beta, learning_rate=lr, steps=2)
        fp_def = rl_ckpt.rl_fingerprint(
            c_def, lora_mult=rl_mod._fingerprint_lora_mult(c_def),
            model_ident={"arch": "llama"}, prompts_hash="", rollout_batch_size=0,
            dpo_pairs_hash="dp", n_dpo_pairs=8,
        )
        fp_exp = rl_ckpt.rl_fingerprint(
            c_exp, lora_mult=rl_mod._fingerprint_lora_mult(c_exp),
            model_ident={"arch": "llama"}, prompts_hash="", rollout_batch_size=0,
            dpo_pairs_hash="dp", n_dpo_pairs=8,
        )
        assert fp_def == fp_exp

    monkeypatch.setattr(
        rl_mod,
        "_run_preference_microbatches",
        lambda *_a, **_kw: (0.0, 0.01, 0.005, 1.0, 6.0, 0.1),
    )
    model, args = _tiny_dense(seed=0)
    logs: list[str] = []
    rl_mod.train_rl_model(
        model,
        _SimpleTok(eos_id=2),
        args,
        dpo_pairs=[{"prompt": "hi", "chosen": "ok", "rejected": "no"}],
        config=rl_mod.RLConfig(
            algo="dpo", steps=2, prompts_per_step=1, micro_batch=1,
            grad_checkpoint=False, rank=2, seed=0,
        ),
        log_fn=logs.append,
    )
    sat_warns = [m for m in logs if "dropped below 0.01" in m]
    assert len(sat_warns) == 1
    assert "fewer --steps" in sat_warns[0]

    # Default offline steps logs pair count and step count (1 epoch).
    model_e, args_e = _tiny_dense(seed=0)
    logs_e: list[str] = []
    rl_mod.train_rl_model(
        model_e,
        _SimpleTok(eos_id=2),
        args_e,
        dpo_pairs=[{"prompt": f"p{i}", "chosen": "ok", "rejected": "no"} for i in range(8)],
        config=rl_mod.RLConfig(
            algo="dpo", prompts_per_step=4, micro_batch=1,
            grad_checkpoint=False, rank=2, seed=0,
        ),
        log_fn=logs_e.append,
    )
    assert any("8 pairs, 2 steps (1 epoch)" in m for m in logs_e)


def test_init_adapter_high_scale_warning_and_quiet_share_dims(tmp_path, capsys):
    # alpha = 40.0 with rank = 2 yields scale = 20.0 (matching gmlx train default).
    sft_high = _make_dense_sft_adapter(tmp_path, "sft_scale20.gguf", num_layers=2, rank=2, alpha=40.0)
    model, args = _tiny_dense(seed=0)
    logs: list[str] = []
    rl_mod.train_rl_model(
        model,
        _SimpleTok(eos_id=2),
        args,
        base_arch="llama",
        dpo_pairs=[{"prompt": "hi", "chosen": "ok", "rejected": "no"}],
        config=rl_mod.RLConfig(
            algo="simpo", init_adapter=str(sft_high), steps=1,
            prompts_per_step=1, micro_batch=1, grad_checkpoint=False, seed=0,
        ),
        log_fn=logs.append,
    )
    assert any("--scale 2 --rescale-init-scale" in m and "20" in m for m in logs)

    # Square (32, 32) factors trigger _infer_rank's share dims diagnostic under verbose=True,
    # which must stay silent during normal --init-adapter loading.
    rng = np.random.default_rng(1)
    sq_path = _write_raw_adapter(
        tmp_path / "sq.gguf",
        "llama",
        64.0,
        {
            "blk.0.attn_q.weight.lora_a": rng.normal(0, 0.01, (32, 32)).astype(np.float32),
            "blk.0.attn_q.weight.lora_b": rng.normal(0, 0.01, (32, 32)).astype(np.float32),
        },
    )
    m_sq, a_sq = _tiny_dense(seed=0)
    capsys.readouterr()
    prepare_lora_student_from_init(m_sq, _cfg_dict(a_sq), sq_path, base_arch="llama", keys=())
    assert "share dims" not in capsys.readouterr().out


def test_step_log_includes_novar_and_err():
    for algo in ("dr_grpo", "dpo"):
        model, args = _tiny_dense(seed=0)
        logs: list[str] = []
        rl_mod.train_rl_model(
            model,
            _SimpleTok(eos_id=99),
            args,
            prompts=[{"prompt": "alpha"}],
            reward_fn=lambda _m, t: float(t.sample_idx),
            config=rl_mod.RLConfig(
                algo=algo, steps=1, prompts_per_step=1, group_size=2,
                rollout_batch_size=2, max_completion_tokens=4,
                overlong_handling="keep", grad_checkpoint=False, rank=2, seed=4,
            ),
            log_fn=logs.append,
        )
        step_lines = [m for m in logs if m.startswith("[rl] step 0:")]
        assert len(step_lines) == 1
        assert "novar=" in step_lines[0]
        assert "err=" in step_lines[0]
