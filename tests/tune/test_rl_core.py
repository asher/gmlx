"""Tests for provisional Dr.GRPO core (gmlx.tune.rl and gmlx.tune.rl_losses)."""

from __future__ import annotations

import os

import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim
import numpy as np
import pytest
from f32_exact import f32_exact
from mlx.utils import tree_flatten, tree_map

from gmlx._vendor.mlx_lm.models import gemma2, llama, qwen3_moe
from gmlx.gen.rollout import RolloutTrajectory
from gmlx.tune import lora as lora_mod
from gmlx.tune import rl as rl_mod
from gmlx.tune.head import (
    chunked_token_logprobs,
    chunked_token_logprobs_vjp,
    gather_positions,
    head_spec_from_model,
    trunk_hidden,
    trunk_surrogate,
)
from gmlx.tune.rl_losses import build_microbatches, dr_grpo_advantages, dr_grpo_loss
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


def _tiny_dense():
    args = llama.ModelArgs(
        model_type="llama", hidden_size=32, num_hidden_layers=2,
        intermediate_size=64, num_attention_heads=4, num_key_value_heads=2,
        rms_norm_eps=1e-5, vocab_size=48,
    )
    mx.random.seed(0)
    m = llama.Model(args)
    mx.eval(m.parameters())
    return m, args


def _tiny_gemma2():
    args = gemma2.ModelArgs(
        model_type="gemma2", hidden_size=32, num_hidden_layers=2,
        intermediate_size=64, num_attention_heads=4, num_key_value_heads=2,
        head_dim=8, rms_norm_eps=1e-6, vocab_size=48,
        final_logit_softcapping=30.0, attn_logit_softcapping=50.0,
    )
    mx.random.seed(0)
    m = gemma2.Model(args)
    mx.eval(m.parameters())
    return m, args


def _tiny_moe():
    args = qwen3_moe.ModelArgs(
        model_type="qwen3_moe", hidden_size=32, num_hidden_layers=2,
        intermediate_size=64, moe_intermediate_size=32,
        num_attention_heads=4, num_key_value_heads=2, head_dim=8,
        num_experts=4, num_experts_per_tok=2, decoder_sparse_step=1,
        mlp_only_layers=[], rms_norm_eps=1e-6, vocab_size=48,
        rope_theta=1e6, tie_word_embeddings=False,
        max_position_embeddings=256, norm_topk_prob=True,
    )
    mx.random.seed(0)
    m = qwen3_moe.Model(args)
    mx.eval(m.parameters())
    return m, args


def _tiny_gdn():
    from gmlx.load.loader import build_model
    from tiny_train_archs import _conv_weights_at_full_fan_in

    cfg = dict(
        model_type="qwen3_5", hidden_size=64, intermediate_size=128,
        linear_num_value_heads=4, linear_num_key_heads=2,
        linear_key_head_dim=16, linear_value_head_dim=16,
        linear_conv_kernel_dim=4, num_hidden_layers=2,
        num_attention_heads=4, rms_norm_eps=1e-6, vocab_size=48,
        num_key_value_heads=2, max_position_embeddings=256,
        tie_word_embeddings=False, head_dim=16,
        rope_parameters={"type": "default", "mrope_section": [2, 1, 1], "rope_theta": 1e4, "partial_rotary_factor": 0.25},
        full_attention_interval=2,
    )
    mx.random.seed(0)
    m, _ = build_model(cfg)
    _conv_weights_at_full_fan_in(m, seed=0)
    mx.eval(m.parameters())
    return m, cfg


@pytest.mark.parametrize(
    "overrides",
    [
        {"algo": "grpo"},
        {"algo": "dapo"},
        {"kl_beta": 0.01},
        {"mu_steps": 2},
        {"overlong_handling": "soft_penalty"},
        {"overlong_handling": "keep"},
        {"eval_prompts": [{"prompt": "x"}]},
        {"tis_cap": 2.0},
        {"entropy_coef": 0.01},
        {"rslora": True},
        {"lora_plus_ratio": 2.0},
        {"reward_cmd": "echo hi"},
        {"ckpt_dir": "/tmp/ckpt"},
        {"resume": True},
        {"dropout": 0.1},
        {"keys": ("lm_head",)},
    ],
)
def test_pr1_refuses_every_deferred_or_invalid_config_field(overrides):
    cfg = rl_mod.RLConfig(**overrides)
    with pytest.raises(ValueError):
        rl_mod.validate_rl_config(cfg)


def test_dr_grpo_advantages_overlong_and_zero_var_preserve_n_kept():
    # Group 0: [1.0, 0.0, truncated]; Group 1: [1.0, 1.0] (zero-var, kept=True)
    rewards = [1.0, 0.0, 99.0, 1.0, 1.0]
    kept = [True, True, False, True, True]
    gids = [0, 0, 0, 1, 1]
    adv, n_kept, zv = dr_grpo_advantages(rewards, kept, gids)
    assert n_kept == 4
    assert adv == pytest.approx([0.5, -0.5, 0.0, 0.0, 0.0])
    assert zv == pytest.approx(0.5)


@f32_exact
@pytest.mark.parametrize("family", ["dense", "gemma2", "moe", "gdn"])
@pytest.mark.parametrize("micro_batch", [1, 2])
def test_two_stage_dr_grpo_gradient_parity_across_families(family, micro_batch, monkeypatch):
    from gmlx.tune.checkpoint import layer_list

    builders = {
        "dense": _tiny_dense,
        "gemma2": _tiny_gemma2,
        "moe": _tiny_moe,
        "gdn": _tiny_gdn,
    }
    model, _cfg = builders[family]()
    for cls in {type(layer) for layer in layer_list(model)}:
        monkeypatch.setattr(cls, "__call__", cls.__call__)
    lora_mod.prepare_lora_student(model, rank=2, scale=2.0, keys=None)
    # Non-zero lora_b so attention/MLP input grads flow on step 0.
    for _, m in model.named_modules():
        if hasattr(m, "lora_b"):
            m.lora_b = mx.ones_like(m.lora_b) * 0.05
    mx.eval(model.parameters())

    trajs = [
        RolloutTrajectory(0, 0, [1, 3, 4], [5, 6, 7], [1, 1, 1], [-1.0, -1.0, -1.0], "stop", "", "", "", "", {}),
        RolloutTrajectory(0, 1, [1, 3], [8, 9, 10, 11, 2], [1, 1, 1, 1, 1], [-1.0] * 5, "stop", "", "", "", "", {}),
        RolloutTrajectory(0, 2, [1, 3, 4], [12, 13], [1, 1], [-1.0, -1.0], "length", "", "", "", "", {}),
        RolloutTrajectory(1, 0, [1, 5], [6, 7], [1, 1], [-1.0, -1.0], "stop", "", "", "", "", {}),
        RolloutTrajectory(1, 1, [1, 5], [8, 9], [1, 1], [-1.0, -1.0], "stop", "", "", "", "", {}),
    ]
    rewards = [1.0, 0.0, 10.0, 1.0, 1.0]
    kept = [t.finish_reason != "length" for t in trajs]
    gids = [t.prompt_idx for t in trajs]
    adv, n_kept, _ = dr_grpo_advantages(rewards, kept, gids)
    max_comp = 5
    mbs = build_microbatches(trajs, adv, kept, micro_batch=micro_batch, skip_zero_adv=True)
    inner = getattr(model, "language_model", model)
    head = head_spec_from_model(inner)

    with TrainingSession(model, grad_checkpoint=True) as sess:
        with sess.train_step():
            # Reference naive full-logits gradient summed over active trajectories.
            def naive_loss(mdl):
                total = mx.array(0.0, dtype=mx.float32)
                for i, t in enumerate(trajs):
                    if not kept[i] or adv[i] == 0.0:
                        continue
                    ids = mx.array([t.prompt_ids + t.completion_ids], dtype=mx.int32)
                    out = getattr(mdl, "language_model", mdl)(ids)
                    logits = getattr(out, "logits", out)[0].astype(mx.float32)
                    p_len = len(t.prompt_ids)
                    c_len = len(t.completion_ids)
                    z = logits[p_len - 1 : p_len - 1 + c_len]
                    logZ = mx.logsumexp(z, axis=-1, keepdims=True)
                    nxt = mx.array(t.completion_ids, dtype=mx.int32)[:, None]
                    lp = mx.take_along_axis(z - logZ, nxt, axis=-1)[:, 0]
                    total = total + dr_grpo_loss(
                        lp, mx.full((c_len,), adv[i], dtype=mx.float32),
                        n_kept=n_kept, max_completion_tokens=max_comp,
                    )
                return total

            ref_val, ref_grads = nn.value_and_grad(model, naive_loss)(model)
            mx.eval(ref_val, ref_grads)

            acc_grads = None
            two_stage_val = 0.0
            for mb in mbs:
                hidden = trunk_hidden(inner, mb.input_ids)
                mx.eval(hidden)
                hg = gather_positions(hidden, mb.positions)
                logp, _ = chunked_token_logprobs(hg, head, mb.next_ids, C=2)
                loss, d_logp = mx.value_and_grad(
                    lambda lp, _a=mb.token_advantages: dr_grpo_loss(
                        lp, _a, n_kept=n_kept, max_completion_tokens=max_comp
                    )
                )(logp)
                mx.eval(loss, d_logp)
                two_stage_val += float(loss.item())
                dh = chunked_token_logprobs_vjp(hg, head, mb.next_ids, d_logp=d_logp, C=2)
                mx.eval(dh)

                def trunk_loss(mdl, _inp=mb.input_ids, _pos=mb.positions, _l=loss, _dh=dh):
                    h = trunk_hidden(getattr(mdl, "language_model", mdl), _inp)
                    return trunk_surrogate(h, _pos, head, _l, _dh)

                with sess.grad_checkpoint_enabled():
                    _, g = nn.value_and_grad(model, trunk_loss)(model)
                    mx.eval(g)
                acc_grads = g if acc_grads is None else tree_map(mx.add, acc_grads, g)

    assert abs(two_stage_val - float(ref_val.item())) < 1e-4
    ref_flat = dict(tree_flatten(ref_grads))
    for k, g in tree_flatten(acc_grads):
        np.testing.assert_allclose(np.array(g), np.array(ref_flat[k]), atol=1e-4, rtol=1e-3)


def test_all_truncated_step_advances_leaf_optimizer_step(monkeypatch):
    model, args = _tiny_dense()
    tok = _SimpleTok(eos_id=99)  # never stops -> all truncated
    cfg = rl_mod.RLConfig(
        steps=2,
        prompts_per_step=1,
        group_size=2,
        rollout_batch_size=2,
        max_completion_tokens=2,
        grad_checkpoint=False,
        keys=lora_mod.LORA_KEYS,
        rank=2,
    )
    seen_steps = []
    orig_advance = rl_mod._advance_skipped_step

    def spy_advance(opt, mdl, mu_steps):
        orig_advance(opt, mdl, mu_steps)
        seen_steps.append(int(opt.step.item()))

    monkeypatch.setattr(rl_mod, "_advance_skipped_step", spy_advance)
    res = rl_mod.train_rl_model(
        model,
        tok,
        args,
        prompts=[{"prompt": "hi"}],
        reward_fn=lambda _m, _t: 1.0,
        config=cfg,
    )
    assert res["steps_completed"] == 2
    assert all(m["all_truncated_step"] == 1 for m in res["metrics"])
    assert seen_steps == [1, 2]


def test_should_stop_and_on_reward_error_policies(monkeypatch):
    model, args = _tiny_dense()
    tok = _SimpleTok(eos_id=99)
    # should_stop after step 0
    hits = [0]

    def stop():
        hits[0] += 1
        return hits[0] >= 2

    cfg = rl_mod.RLConfig(
        steps=5,
        prompts_per_step=1,
        group_size=2,
        rollout_batch_size=2,
        max_completion_tokens=2,
        grad_checkpoint=False,
        keys=lora_mod.LORA_KEYS,
        rank=2,
    )
    res = rl_mod.train_rl_model(
        model,
        tok,
        args,
        prompts=[{"prompt": "hi"}],
        reward_fn=lambda _m, _t: 0.0,
        config=cfg,
        should_stop=stop,
    )
    assert res["stopped_early"] is True
    assert res["steps_completed"] == 1

    def boom(_m, _t):
        raise RuntimeError("bad verifier")

    with pytest.raises(RuntimeError, match="bad verifier"):
        rl_mod.train_rl_model(
            _tiny_dense()[0],
            tok,
            args,
            prompts=[{"prompt": "hi"}],
            reward_fn=boom,
            config=rl_mod.RLConfig(
                steps=1, prompts_per_step=1, group_size=2, rollout_batch_size=2,
                max_completion_tokens=2, grad_checkpoint=False, keys=lora_mod.LORA_KEYS,
                rank=2, on_reward_error="abort",
            ),
        )

    for policy in ("mask", "zero"):
        r = rl_mod.train_rl_model(
            _tiny_dense()[0],
            tok,
            args,
            prompts=[{"prompt": "hi"}],
            reward_fn=boom,
            config=rl_mod.RLConfig(
                steps=1, prompts_per_step=1, group_size=2, rollout_batch_size=2,
                max_completion_tokens=2, grad_checkpoint=False, keys=lora_mod.LORA_KEYS,
                rank=2, on_reward_error=policy,
            ),
        )
        assert r["metrics"][0]["reward_error_frac"] == pytest.approx(1.0)


@f32_exact
def test_deterministic_one_step_reward_sign_update():
    model, args = _tiny_dense()
    lora_mod.prepare_lora_student(model, rank=2, scale=2.0, keys=lora_mod.LORA_KEYS)
    inner = model
    head = head_spec_from_model(inner)
    # Two identical prompts: completion A gets reward 1, completion B gets reward 0.
    t_pos = RolloutTrajectory(0, 0, [1, 3], [5, 6], [1, 1], [0.0, 0.0], "stop", "", "", "", "", {})
    t_neg = RolloutTrajectory(0, 1, [1, 3], [9, 10], [1, 1], [0.0, 0.0], "stop", "", "", "", "", {})
    adv, n_kept, _ = dr_grpo_advantages([1.0, 0.0], [True, True], [0, 0])
    mbs = build_microbatches([t_pos, t_neg], adv, [True, True], micro_batch=1)

    def traj_lp(t):
        ids = mx.array([t.prompt_ids + t.completion_ids], dtype=mx.int32)
        h = trunk_hidden(inner, ids)
        pos = mx.array([len(t.prompt_ids) - 1 + k for k in range(len(t.completion_ids))], dtype=mx.int32)
        lp, _ = chunked_token_logprobs(gather_positions(h, pos), head, mx.array(t.completion_ids, dtype=mx.int32))
        return float(mx.sum(lp).item())

    before_pos, before_neg = traj_lp(t_pos), traj_lp(t_neg)
    opt = optim.AdamW(learning_rate=1e-2)
    with TrainingSession(model, grad_checkpoint=False) as sess:
        with sess.train_step():
            acc = None
            for mb in mbs:
                h = trunk_hidden(inner, mb.input_ids)
                mx.eval(h)
                hg = gather_positions(h, mb.positions)
                lp, _ = chunked_token_logprobs(hg, head, mb.next_ids)
                loss, d_lp = mx.value_and_grad(
                    lambda x, _a=mb.token_advantages: dr_grpo_loss(x, _a, n_kept=n_kept, max_completion_tokens=2)
                )(lp)
                dh = chunked_token_logprobs_vjp(hg, head, mb.next_ids, d_logp=d_lp)
                _, g = nn.value_and_grad(
                    model,
                    lambda mdl, _i=mb.input_ids, _p=mb.positions, _l=loss, _dh=dh: trunk_surrogate(
                        trunk_hidden(mdl, _i), _p, head, _l, _dh
                    ),
                )(model)
                mx.eval(g)
                acc = g if acc is None else tree_map(mx.add, acc, g)
            opt.update(model, acc)
            mx.eval(model.trainable_parameters(), opt.state)
    assert traj_lp(t_pos) > before_pos
    assert traj_lp(t_neg) < before_neg


_GPU = (
    os.environ.get("KQUANT_FORCE_CPU") != "1"
    and mx.metal.is_available()
    and mx.default_device() == mx.gpu
)


@pytest.mark.skipif(not _GPU, reason="K-quant gradient parity requires Metal GPU")
@pytest.mark.parametrize("name", ["qwen3_moe", "muse_glimmer", "qwen3_5"])
def test_two_stage_dr_grpo_gradient_parity_kquant_gpu(name, monkeypatch):
    from gmlx.tune.checkpoint import layer_list
    from tiny_train_archs import build

    model, _cfg, _case = build(name)
    for cls in {type(layer) for layer in layer_list(model)}:
        monkeypatch.setattr(cls, "__call__", cls.__call__)
    lora_mod.prepare_lora_student(model, rank=2, scale=2.0, keys=lora_mod.LORA_KEYS)
    for _, m in model.named_modules():
        if hasattr(m, "lora_b"):
            m.lora_b = mx.ones_like(m.lora_b) * 0.02
    mx.eval(model.parameters())

    trajs = [
        RolloutTrajectory(0, 0, [1, 3, 4], [5, 6, 7], [1, 1, 1], [-1.0] * 3, "stop", "", "", "", "", {}),
        RolloutTrajectory(0, 1, [1, 3], [8, 9, 10, 11], [1, 1, 1, 1], [-1.0] * 4, "stop", "", "", "", "", {}),
    ]
    adv, n_kept, _ = dr_grpo_advantages([1.0, 0.0], [True, True], [0, 0])
    mbs = build_microbatches(trajs, adv, [True, True], micro_batch=2, skip_zero_adv=True)
    inner = getattr(model, "language_model", model)
    head = head_spec_from_model(inner)

    with TrainingSession(model, grad_checkpoint=True) as sess:
        with sess.train_step():
            def naive_loss(mdl):
                total = mx.array(0.0, dtype=mx.float32)
                for i, t in enumerate(trajs):
                    ids = mx.array([t.prompt_ids + t.completion_ids], dtype=mx.int32)
                    out = getattr(mdl, "language_model", mdl)(ids)
                    logits = getattr(out, "logits", out)[0].astype(mx.float32)
                    p_len, c_len = len(t.prompt_ids), len(t.completion_ids)
                    z = logits[p_len - 1 : p_len - 1 + c_len]
                    logZ = mx.logsumexp(z, axis=-1, keepdims=True)
                    nxt = mx.array(t.completion_ids, dtype=mx.int32)[:, None]
                    lp = mx.take_along_axis(z - logZ, nxt, axis=-1)[:, 0]
                    total = total + dr_grpo_loss(
                        lp, mx.full((c_len,), adv[i], dtype=mx.float32),
                        n_kept=n_kept, max_completion_tokens=4,
                    )
                return total

            ref_val, ref_grads = nn.value_and_grad(model, naive_loss)(model)
            mx.eval(ref_val, ref_grads)

            acc_grads = None
            two_stage_val = 0.0
            for mb in mbs:
                hidden = trunk_hidden(inner, mb.input_ids)
                mx.eval(hidden)
                hg = gather_positions(hidden, mb.positions)
                logp, _ = chunked_token_logprobs(hg, head, mb.next_ids, C=4)
                loss, d_logp = mx.value_and_grad(
                    lambda lp, _a=mb.token_advantages: dr_grpo_loss(
                        lp, _a, n_kept=n_kept, max_completion_tokens=4
                    )
                )(logp)
                mx.eval(loss, d_logp)
                two_stage_val += float(loss.item())
                dh = chunked_token_logprobs_vjp(hg, head, mb.next_ids, d_logp=d_logp, C=4)
                mx.eval(dh)
                def _head_loss(hh, _ids=mb.next_ids, _a=mb.token_advantages):
                    z = head.fn(head.current(), hh).astype(mx.float32)
                    if head.softcap:
                        z = head.softcap * mx.tanh(z / head.softcap)
                    lp_h = mx.take_along_axis(
                        z - mx.logsumexp(z, axis=-1, keepdims=True),
                        _ids[:, None],
                        axis=-1,
                    )[:, 0]
                    return dr_grpo_loss(lp_h, _a, n_kept=n_kept, max_completion_tokens=4)

                _, dh_ref = mx.value_and_grad(_head_loss)(hg)
                mx.eval(dh_ref)
                dh_rel = float(
                    mx.abs(dh - dh_ref.astype(mx.float32)).max()
                    / mx.maximum(mx.abs(dh_ref.astype(mx.float32)).max(), 1e-6)
                )
                assert dh_rel < 2e-2

                def trunk_loss(mdl, _inp=mb.input_ids, _pos=mb.positions, _l=loss, _dh=dh):
                    h = trunk_hidden(getattr(mdl, "language_model", mdl), _inp)
                    return trunk_surrogate(h, _pos, head, _l, _dh)

                with sess.grad_checkpoint_enabled():
                    _, g = nn.value_and_grad(model, trunk_loss)(model)
                    mx.eval(g)
                acc_grads = g if acc_grads is None else tree_map(mx.add, acc_grads, g)

    # muse_glimmer applies output_multiplier in fp32 while head_spec_from_model
    # multiplies before the fp32 cast, so bf16 rounding amplifies slightly.
    # qwen3_moe K-quant MoE backward has ~1.3% per-call atomic-reduction jitter.
    grad_tol = 5e-2 if name in ("muse_glimmer", "qwen3_moe") else 2e-2
    assert abs(two_stage_val - float(ref_val.item())) < 2e-2
    ref_flat = dict(tree_flatten(ref_grads))
    for k, g in tree_flatten(acc_grads):
        a = np.array(g, dtype=np.float32)
        b = np.array(ref_flat[k], dtype=np.float32)
        denom = max(float(np.abs(b).max()), 1e-6)
        assert float(np.abs(a - b).max()) / denom < grad_tol, k


def test_train_rl_model_checks_head_inside_session_and_counts_existing_lora(monkeypatch):
    # 1. lm_head LoRA is rejected by TrainingSession.__enter__ before head_parity_gap runs.
    args = llama.ModelArgs(
        model_type="llama", hidden_size=32, num_hidden_layers=2,
        intermediate_size=64, num_attention_heads=4, num_key_value_heads=2,
        rms_norm_eps=1e-5, vocab_size=48, tie_word_embeddings=False,
    )
    mx.random.seed(0)
    model_bad = llama.Model(args)
    mx.eval(model_bad.parameters())
    tok = _SimpleTok(eos_id=99)
    lora_mod.prepare_lora_student(
        model_bad, rank=2, scale=1.0, keys=("self_attn.q_proj", "lm_head")
    )
    called = []
    orig_parity = rl_mod.head_parity_gap

    def spy_parity(*a, **kw):
        called.append(True)
        return orig_parity(*a, **kw)

    monkeypatch.setattr(rl_mod, "head_parity_gap", spy_parity)
    with pytest.raises(ValueError, match="lm_head"):
        rl_mod.train_rl_model(
            model_bad,
            tok,
            args,
            prompts=[{"prompt": "hi"}],
            reward_fn=lambda _m, _t: 1.0,
            config=rl_mod.RLConfig(
                steps=0, prompts_per_step=1, group_size=2, rollout_batch_size=2,
                max_completion_tokens=2, grad_checkpoint=False, keys=None, rank=2,
            ),
            prepare_lora=False,
        )
    assert called == []

    # 2. A model already in train() mode runs cleanly, and prepare_lora=False counts modules.
    monkeypatch.setattr(rl_mod, "head_parity_gap", orig_parity)
    model_ok, args_ok = _tiny_dense()
    n_expected = lora_mod.prepare_lora_student(
        model_ok, rank=2, scale=1.0, keys=lora_mod.LORA_KEYS
    )
    model_ok.train()
    res = rl_mod.train_rl_model(
        model_ok,
        tok,
        args_ok,
        prompts=[{"prompt": "hi"}],
        reward_fn=lambda _m, _t: 1.0,
        config=rl_mod.RLConfig(
            steps=1, prompts_per_step=1, group_size=2, rollout_batch_size=2,
            max_completion_tokens=2, grad_checkpoint=False, keys=lora_mod.LORA_KEYS,
            rank=2,
        ),
        prepare_lora=False,
    )
    assert res["n_modules"] == n_expected > 0


def test_advance_skipped_step_initializes_multi_optimizer():
    model, _args = _tiny_dense()
    lora_mod.prepare_lora_student(model, rank=2, scale=1.0, keys=lora_mod.LORA_KEYS)
    opt = optim.MultiOptimizer(
        [optim.AdamW(1e-3), optim.AdamW(2e-3)],
        [lambda p, _g: "lora_a" in p],
    )
    assert not any(
        set(sub.state) - {"step", "learning_rate"} for sub in opt.optimizers
    )
    rl_mod._advance_skipped_step(opt, model, 3)
    for sub in opt.optimizers:
        assert set(sub.state) - {"step", "learning_rate"}
        assert int(sub.step.item()) == 3


def test_lr_schedule_compiles_without_item_sync():
    sched = rl_mod._lr_schedule(1e-3, 10, 0.2)  # warmup_steps=2
    compiled = mx.compile(sched)
    vals = [float(compiled(mx.array(i, dtype=mx.int32)).item()) for i in range(11)]
    assert vals[0] == pytest.approx(5e-4, rel=1e-5)
    assert vals[1] == pytest.approx(1e-3, rel=1e-5)
    assert vals[2] == pytest.approx(1e-3, rel=1e-5)
    assert vals[6] == pytest.approx(5e-4, rel=1e-5)
    assert vals[10] == pytest.approx(0.0, abs=1e-7)
