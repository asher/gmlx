"""Tests for zeroth-order antithetic ES (--algo es), --stream-experts,
forward-only TrainingSession, refusal unlocks, streaming preflight, ES
checkpoints, and 4-D GGUF padding for hy_v4_flash.
"""

from __future__ import annotations

from dataclasses import replace
import json
import math
from types import SimpleNamespace

import cb_fake
import mlx.core as mx
import mlx.nn as nn
import numpy as np
import pytest
from f32_exact import f32_exact
from mlx.utils import tree_flatten

from gmlx._vendor.mlx_lm.models import llama
from gmlx.commands import rl as rl_cli
from gmlx.gen.rollout import RolloutStats, RolloutTrajectory
from gmlx.load import cvec as cvec_mod
from gmlx.load import cvec_runtime
from gmlx.load import gguf_layout
from gmlx.memory import limits as mem_limits
from gmlx.serve import cb_phase
from gmlx.stream import prefetch as stream_prefetch
from gmlx.tune import cvec_train
from gmlx.tune import rl as rl_mod
from gmlx.tune import rl_ckpt
from gmlx.tune import rl_es
from gmlx.tune import rl_preflight
from gmlx.tune.rl_env import EnvStepOutput
from gmlx.tune.session import TrainingSession
from gmlx.tune.tiny_lora import prepare_tinylora_student, tinylora_tie_groups


def _tiny_llama(layers: int = 2, hidden: int = 32, vocab: int = 64):
    args = llama.ModelArgs(
        model_type="llama",
        hidden_size=hidden,
        num_hidden_layers=layers,
        intermediate_size=hidden * 2,
        num_attention_heads=4,
        num_key_value_heads=2,
        rms_norm_eps=1e-5,
        vocab_size=vocab,
        tie_word_embeddings=True,
    )
    mx.random.seed(0)
    model = llama.Model(args)
    mx.eval(model.parameters())
    return model, args


class _ToyLinearModel(nn.Module):
    def __init__(self, dim: int = 6, dtype: mx.Dtype = mx.bfloat16):
        super().__init__()
        self.w = mx.zeros((dim,), dtype=dtype)
        self._kq_tables = {"cached": 1}
        self._tables = {"cached": 2}


# ---------------------------------------------------------------------------
# 1. Antithetic RGE math & convergence on a toy objective
# ---------------------------------------------------------------------------


@f32_exact
def test_es_advantages_formula_and_zero_std_skip():
    # Two pairs: [1.0, 0.0, 0.5, 0.5]
    pairs = [(11, 1.0, 0.0), (22, 0.5, 0.5)]
    advs, mean_r, std_r = rl_es.compute_es_advantages(pairs)
    vals = [1.0, 0.0, 0.5, 0.5]
    exp_mean = sum(vals) / 4.0
    exp_std = math.sqrt(sum((v - exp_mean) ** 2 for v in vals) / 4.0)
    assert math.isclose(mean_r, exp_mean, rel_tol=1e-12)
    assert math.isclose(std_r, exp_std, rel_tol=1e-12)
    assert len(advs) == 2
    assert advs[0][0] == 11
    assert math.isclose(advs[0][1], (1.0 - 0.0) / (2.0 * exp_std), rel_tol=1e-12)
    assert advs[1][0] == 22
    assert math.isclose(advs[1][1], 0.0, abs_tol=1e-12)

    # Identical rewards -> std == 0 -> empty advantages (skip update)
    advs0, mean0, std0 = rl_es.compute_es_advantages([(1, 1.0, 1.0), (2, 1.0, 1.0)])
    assert advs0 == []
    assert mean0 == 1.0
    assert std0 == 0.0


@f32_exact
def test_es_rge_converges_on_toy_quadratic_and_preserves_f32_master():
    model = _ToyLinearModel(dim=4, dtype=mx.bfloat16)
    state = rl_es.build_es_master_state(model)
    assert state.master_f32["w"].dtype == mx.float32
    assert state.live_dtypes["w"] == mx.bfloat16

    target = mx.array([0.8, -0.6, 0.5, -0.7], dtype=mx.float32)
    mx.eval(target)

    def _dist() -> float:
        diff = state.master_f32["w"] - target
        return float(mx.sqrt(mx.sum(diff * diff)).item())

    init_dist = _dist()

    def _eval_arm(_pair_idx: int, _sign: str, _rseed: int) -> rl_es.ESArmResult:
        # Clear caches check: _kq_tables / _tables were cleared on perturbation
        assert model._kq_tables == {}
        assert model._tables == {}
        model._kq_tables["stale"] = 1
        model._tables["stale"] = 2
        w_f32 = model.w.astype(mx.float32)
        diff = w_f32 - target
        r = -float(mx.sum(diff * diff).item())
        return rl_es.ESArmResult(adj_rewards=[r], kept=[True])

    for step in range(45):
        res = rl_es.run_es_step(
            model,
            state,
            step=step,
            run_seed=7,
            es_pop=8,
            es_sigma=1e-2,
            lr_step=0.05,
            eval_arm_fn=_eval_arm,
        )
        assert res.updated
        assert not res.stopped_early
        assert model._kq_tables == {}
        assert model._tables == {}

    final_dist = _dist()
    assert final_dist < init_dist * 0.25, f"expected convergence: {init_dist} -> {final_dist}"
    assert state.master_f32["w"].dtype == mx.float32
    assert model.w.dtype == mx.bfloat16

    # Reproducibility check with identical seed
    model2 = _ToyLinearModel(dim=4, dtype=mx.bfloat16)
    state2 = rl_es.build_es_master_state(model2)

    def _eval_arm2(_pair_idx: int, _sign: str, _rseed: int) -> rl_es.ESArmResult:
        w_f32 = model2.w.astype(mx.float32)
        diff = w_f32 - target
        r = -float(mx.sum(diff * diff).item())
        return rl_es.ESArmResult(adj_rewards=[r], kept=[True])

    for step in range(45):
        rl_es.run_es_step(
            model2,
            state2,
            step=step,
            run_seed=7,
            es_pop=8,
            es_sigma=1e-2,
            lr_step=0.05,
            eval_arm_fn=_eval_arm2,
        )
    assert mx.array_equal(state.master_f32["w"], state2.master_f32["w"]).item()


# ---------------------------------------------------------------------------
# 2. TinyLoRA tie-group perturbation and update equivalence
# ---------------------------------------------------------------------------


@f32_exact
def test_tinylora_tie_groups_receive_identical_perturbations_and_updates():
    model, _args = _tiny_llama(layers=2, hidden=32)
    n_mod, eff = prepare_tinylora_student(
        model,
        rank=2,
        u_dim=3,
        tie=2,
        scale=1.0,
        keys=("self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj", "self_attn.o_proj"),
        seed=42,
    )
    assert n_mod == 8
    tie_groups = tinylora_tie_groups(model)
    assert len(tie_groups) == 4
    state = rl_es.build_es_master_state(model, tie_groups=tie_groups)
    assert len(state.units) == 4
    assert state.effective_params == eff == 4 * 3

    observed_perturbed: list[dict[str, np.ndarray]] = []

    def _eval_arm(pair_idx: int, sign: str, _rseed: int) -> rl_es.ESArmResult:
        flat = dict(tree_flatten(model.trainable_parameters()))
        snap = {k: np.array(v.astype(mx.float32)) for k, v in flat.items()}
        observed_perturbed.append(snap)
        # Every tied group must have bit-for-bit identical .v during perturbation
        for paths in tie_groups.values():
            ref = flat[paths[0]]
            for p in paths[1:]:
                assert mx.array_equal(ref, flat[p]).item()
        # Different tie groups must receive distinct perturbations
        reps = [flat[paths[0]] for paths in tie_groups.values()]
        assert not mx.array_equal(reps[0], reps[1]).item()
        r = 1.0 if sign == "pos" else -0.5 + 0.1 * pair_idx
        return rl_es.ESArmResult(adj_rewards=[r], kept=[True])

    res = rl_es.run_es_step(
        model,
        state,
        step=0,
        run_seed=123,
        es_pop=4,
        es_sigma=1e-2,
        lr_step=0.1,
        eval_arm_fn=_eval_arm,
    )
    assert res.updated
    assert len(observed_perturbed) == 4

    # After update, all tied leaves in each group remain bit-for-bit identical
    flat_after = dict(tree_flatten(model.trainable_parameters()))
    for paths in tie_groups.values():
        ref_live = flat_after[paths[0]]
        ref_master = state.master_f32[paths[0]]
        assert not np.allclose(np.array(ref_master), 0.0)
        for p in paths[1:]:
            assert mx.array_equal(ref_live, flat_after[p]).item()
            assert mx.array_equal(ref_master, state.master_f32[p]).item()


# ---------------------------------------------------------------------------
# 3. Symmetric masking, mid-step should_stop(), and master restore on error
# ---------------------------------------------------------------------------


def test_symmetric_masking_drops_asymmetric_items_and_skips_empty_pair():
    # Item 0 kept in both, item 1 masked in pos only, item 2 masked in neg only, item 3 kept in both
    paired = rl_es.symmetric_pair_rewards(
        adj_pos=[1.0, 99.0, 2.0, 3.0],
        kept_pos=[True, False, True, True],
        adj_neg=[0.0, 5.0, -99.0, 1.0],
        kept_neg=[True, True, False, True],
    )
    assert paired is not None
    r_pos, r_neg, n_kept = paired
    assert n_kept == 2
    assert math.isclose(r_pos, (1.0 + 3.0) / 2.0)
    assert math.isclose(r_neg, (0.0 + 1.0) / 2.0)

    # Disjoint valid items -> no common surviving item -> pair skipped (None)
    skipped = rl_es.symmetric_pair_rewards(
        adj_pos=[1.0, 2.0],
        kept_pos=[True, False],
        adj_neg=[3.0, 4.0],
        kept_neg=[False, True],
    )
    assert skipped is None


@f32_exact
def test_es_should_stop_between_arms_restores_master_and_skips_update():
    model = _ToyLinearModel(dim=4, dtype=mx.float32)
    init_w = mx.array([0.25, -0.5, 0.75, -1.0], dtype=mx.float32)
    model.w = init_w
    mx.eval(model.w)
    state = rl_es.build_es_master_state(model)

    arms_seen: list[tuple[int, str]] = []
    stop_flag = {"stop": False}

    def _eval_arm(pair_idx: int, sign: str, _rseed: int) -> rl_es.ESArmResult:
        arms_seen.append((pair_idx, sign))
        # Live weights are perturbed while inside eval_arm
        assert not mx.array_equal(model.w, init_w).item()
        # Request stop right after the first +eps arm
        stop_flag["stop"] = True
        return rl_es.ESArmResult(adj_rewards=[1.0], kept=[True])

    res = rl_es.run_es_step(
        model,
        state,
        step=0,
        run_seed=5,
        es_pop=4,
        es_sigma=1e-2,
        lr_step=0.1,
        eval_arm_fn=_eval_arm,
        should_stop=lambda: stop_flag["stop"],
    )
    assert res.stopped_early
    assert not res.updated
    assert arms_seen == [(0, "pos")]
    assert mx.array_equal(model.w, init_w).item()
    assert mx.array_equal(state.master_f32["w"], init_w).item()


@pytest.mark.parametrize("exc_cls", [RuntimeError, KeyboardInterrupt])
@f32_exact
def test_es_restores_master_weights_on_error_or_interrupt(exc_cls):
    model = _ToyLinearModel(dim=4, dtype=mx.float32)
    init_w = mx.array([1.25, -2.5, 0.5, 3.0], dtype=mx.float32)
    model.w = init_w
    mx.eval(model.w)
    state = rl_es.build_es_master_state(model)

    def _boom(_pair_idx: int, _sign: str, _rseed: int) -> rl_es.ESArmResult:
        # Confirm weights are perturbed when the failure happens
        assert not mx.array_equal(model.w, init_w).item()
        raise exc_cls("simulated arm abort")

    with pytest.raises(exc_cls, match="simulated arm abort"):
        rl_es.run_es_step(
            model,
            state,
            step=0,
            run_seed=9,
            es_pop=4,
            es_sigma=1e-2,
            lr_step=0.1,
            eval_arm_fn=_boom,
        )

    assert mx.array_equal(model.w, init_w).item()
    assert mx.array_equal(state.master_f32["w"], init_w).item()


# ---------------------------------------------------------------------------
# 4. TrainingSession(forward_only=True), all 5 refusal unlocks, wired limit
# ---------------------------------------------------------------------------


def test_forward_only_session_skips_backprop_hooks_and_unlocks_checkpoint_refusal(
    monkeypatch,
):
    cb_fake.install(monkeypatch, cb_phase)
    model, _args = _tiny_llama()
    monkeypatch.setattr(
        llama.TransformerBlock,
        "_gmlx_checkpoint_refusal",
        "multi-stream hyper-connections",
        raising=False,
    )
    orig_attn = llama.Attention.__call__

    # Backprop session still refuses
    with pytest.raises(ValueError, match="grad_checkpoint=False"):
        with TrainingSession(model, grad_checkpoint=False, forward_only=False):
            pass

    # Forward-only session succeeds, leaves attention untouched, skips head/train peak
    with TrainingSession(
        model,
        grad_checkpoint=True,
        rollout_batch_size=2,
        max_total_tokens=64,
        base_bytes=1e6,
        lora_opt_bytes=64.0,
        head_cache_bytes=999999.0,  # forced to 0.0 under forward_only
        forward_only=True,
        stream_experts=True,
    ) as sess:
        assert llama.Attention.__call__ is orig_attn
        assert sess.head_cache_bytes == 0.0
        assert sess.grad_checkpoint is False
        if sess.memory_plan is not None:
            assert sess.memory_plan.forward_only is True
            assert sess.memory_plan.stream_experts is True
            assert sess.memory_plan.head_cache_bytes == 0.0
            assert sess.memory_plan.est_train_peak_bytes == 0.0
        with pytest.raises(RuntimeError, match="forward_only"):
            with sess.reference():
                pass
        with pytest.raises(RuntimeError, match="forward_only"):
            with sess.train_step():
                pass


def test_all_five_refusal_unlocks_for_es_cvec_and_checkpoint(monkeypatch):
    # Sites #3, #4, #5: kimi-k3 is inference-supported cvec but backprop-refused
    assert cvec_mod.cvec_arch_refusal("kimi-k3", training=True) is not None
    assert cvec_mod.cvec_arch_refusal("kimi-k3", training=False) is None
    # Multi-stream hyper-connection arch stays refused even in forward-only mode
    assert cvec_mod.cvec_arch_refusal("hy_v4_flash", training=False) is not None

    model, args = _tiny_llama(layers=3, hidden=32)
    # Site #4 & #5: prepare_cvec_student / install_trainable_cvec refuse kimi-k3 with training=True
    with pytest.raises(ValueError, match="kimi-k3"):
        cvec_train.prepare_cvec_student(model, base_arch="kimi-k3", config=args, training=True)
    with pytest.raises(ValueError, match="kimi-k3"):
        cvec_runtime.install_trainable_cvec(
            model,
            base_arch="kimi-k3",
            layer_indices=(1, 2),
            param_factory=cvec_train.ControlVectorParam,
            config=args,
            training=True,
        )

    # Unlocked when training=False (ES forward-only)
    n_steered, indices = cvec_train.prepare_cvec_student(
        model, base_arch="kimi-k3", config=args, training=False
    )
    assert n_steered == 2
    assert indices == (1, 2)


def test_hold_wired_limit_noops_when_streaming_pins_wired_limit(monkeypatch):
    cb_fake.install(monkeypatch, cb_phase)
    model, _args = _tiny_llama()
    # Save and restore module-level pinned state cleanly
    orig_pinned = mem_limits._PINNED
    orig_limit_now = mem_limits._LIMIT_NOW
    orig_raises = list(mem_limits._WIRED_RAISES)
    try:
        mem_limits._PINNED = True
        mem_limits._LIMIT_NOW = 0
        mem_limits._WIRED_RAISES.clear()
        assert mem_limits.wired_pinned() is True

        # Direct hold_wired_limit call returns 0 and never raises limit
        key = object()
        prev = mem_limits.hold_wired_limit(key, 64 * (1024**3), holder="test")
        assert prev == 0
        assert mem_limits.wired_limit_raised() is False
        assert mem_limits._WIRED_RAISES == []

        # TrainingSession(forward_only=True) entering under pinned streaming keeps it pinned
        with TrainingSession(
            model, rollout_batch_size=1, max_total_tokens=32, forward_only=True
        ) as sess:
            assert mem_limits.wired_pinned() is True
            assert mem_limits.wired_limit_raised() is False
            if sess._wired_hold_key is not None:
                assert sess._prev_wired == 0
    finally:
        mem_limits._PINNED = orig_pinned
        mem_limits._LIMIT_NOW = orig_limit_now
        mem_limits._WIRED_RAISES[:] = orig_raises


# ---------------------------------------------------------------------------
# 5. CLI default resolution, fail-fast refusals, streaming preflight
# ---------------------------------------------------------------------------


def test_single_point_default_resolution_cli_and_config():
    # Config level
    cfg_es = rl_mod.RLConfig(algo="es")
    assert cfg_es.adapter_type == "tinylora"
    assert cfg_es.group_size == 1
    assert cfg_es.grad_clip is None
    rl_mod.validate_rl_config(cfg_es)
    # dataclasses.replace preserves valid ES config
    rl_mod.validate_rl_config(replace(cfg_es, steps=5))

    cfg_bp = rl_mod.RLConfig(algo="dr_grpo")
    assert cfg_bp.adapter_type == "lora"
    assert cfg_bp.group_size == 8
    assert cfg_bp.grad_clip == 1.0
    rl_mod.validate_rl_config(cfg_bp)

    # CLI parser leaves defaults None so RLConfig resolves at single point
    parser = rl_cli._build_parser("gmlx rl")
    ns_es = parser.parse_args(
        ["model.gguf", "--adapter-out", "out.gguf", "--algo", "es"]
    )
    assert ns_es.adapter_type is None
    assert ns_es.group_size is None
    assert ns_es.grad_clip is None
    assert ns_es.es_sigma == 1e-3
    assert ns_es.es_pop == 8
    assert ns_es.stream_experts is False

    # Explicit --grad-clip (even 0.0 or 1.0) is refused with --algo es
    for gc in (0.0, 0.5, 1.0):
        with pytest.raises(ValueError, match="--grad-clip"):
            rl_mod.validate_rl_config(rl_mod.RLConfig(algo="es", grad_clip=gc))


@pytest.mark.parametrize("algo", ["dr_grpo", "grpo", "dapo", "dpo", "simpo"])
def test_stream_experts_refused_on_backprop_algos(algo):
    with pytest.raises(ValueError, match="--stream-experts"):
        rl_mod.validate_rl_config(rl_mod.RLConfig(algo=algo, stream_experts=True))


@pytest.mark.parametrize(
    "kwargs,match",
    [
        ({"adapter_type": "lora", "expert_lora": True, "stream_experts": True}, "--expert-lora"),
        ({"kl_beta": 0.01}, "--kl-beta"),
        ({"mu_steps": 2}, "--mu-steps"),
        ({"tis_cap": None}, "--tis-cap"),
        ({"tis_cap": 3.0}, "--tis-cap"),
        ({"clip_low": 0.1}, "--clip-low"),
        ({"clip_high": 0.35}, "--clip-high"),
        ({"entropy_coef": 0.01}, "--entropy-coef"),
        ({"grad_clip": 1.0}, "--grad-clip"),
        ({"adapter_type": "lora", "lora_plus_ratio": 2.0}, "--lora-plus-ratio"),
        ({"weight_decay": 0.01}, "--weight-decay"),
        ({"grad_checkpoint": False}, "--no-grad-checkpoint"),
        ({"norm_adv": True}, "--norm-adv"),
        ({"norm_adv": False}, "--norm-adv"),
        ({"micro_batch": 2}, "--micro-batch"),
        ({"es_sigma": 0.0}, "--es-sigma"),
        ({"es_sigma": -1e-3}, "--es-sigma"),
        ({"es_sigma": float("nan")}, "--es-sigma"),
        ({"es_sigma": float("inf")}, "--es-sigma"),
        ({"es_pop": 0}, "--es-pop"),
        ({"es_pop": 1}, "--es-pop"),
        ({"es_pop": 3}, "--es-pop"),
        ({"es_pop": 2.5}, "--es-pop"),
        ({"es_pop": True}, "--es-pop"),
    ],
)
def test_es_fail_fast_refusals(kwargs, match):
    with pytest.raises(ValueError, match=match):
        rl_mod.validate_rl_config(rl_mod.RLConfig(algo="es", **kwargs))


def test_es_refuses_dpo_data_and_non_es_refuses_es_knobs():
    with pytest.raises(ValueError, match="dpo_pairs"):
        rl_mod.validate_rl_inputs(
            rl_mod.RLConfig(algo="es"),
            dpo_pairs=[{"prompt": "hi", "chosen": "a", "rejected": "b"}],
            has_reward=False,
        )
    with pytest.raises(ValueError, match="--es-sigma"):
        rl_mod.validate_rl_config(rl_mod.RLConfig(algo="dr_grpo", es_sigma=2e-3))
    with pytest.raises(ValueError, match="--es-pop"):
        rl_mod.validate_rl_config(rl_mod.RLConfig(algo="dr_grpo", es_pop=4))


def test_streaming_preflight_uses_streaming_footprint(monkeypatch):
    calls: list[tuple[str, int]] = []

    def _fake_fp(model_path, file_bytes, env=None, held_bytes=0):
        calls.append((str(model_path), int(file_bytes)))
        return 42_000_000_000

    monkeypatch.setattr(
        "gmlx.serve.residency_footprint._streaming_footprint", _fake_fp
    )
    assert rl_preflight.resolve_base_bytes(
        "/tmp/fake.gguf", 160e9, stream_experts=False
    ) == 160e9
    assert calls == []

    streamed = rl_preflight.resolve_base_bytes(
        "/tmp/fake.gguf", 160e9, stream_experts=True
    )
    assert streamed == 42e9
    assert calls == [("/tmp/fake.gguf", int(160e9))]

    plan = rl_preflight.RLMemoryPlan(
        family="moe",
        calibrated=True,
        n_layers=4,
        hidden_size=32,
        vocab_size=64,
        has_softcap=False,
        max_total_tokens=128,
        micro_batch=1,
        grad_checkpoint=False,
        rollout_batch_size=4,
        effective_kv_bits=None,
        working_budget=10e9,
        base_bytes=9e9,
        lora_opt_bytes=4096.0,
        head_cache_bytes=0.0,
        rollout_kv_bytes=1e9,
        est_train_peak_bytes=0.0,
        cache_limit_bytes=1e9,
        est_peak_bytes=11e9,
        exceeds_budget=True,
        forward_only=True,
        stream_experts=True,
    )
    msg = rl_preflight.format_preflight_refusal(plan, can_suggest_kv_bits=False)
    assert "base weights (streamed)" in msg
    assert "ES master (f32)" in msg
    assert "--grad-checkpoint" not in msg


def test_stream_experts_session_preserves_expert_streaming_cache_limit(monkeypatch):
    cb_fake.install(monkeypatch, cb_phase)
    model, _args = _tiny_llama()
    if not mx.metal.is_available() or mx.default_device() != mx.gpu:
        pytest.skip("Metal GPU required for cache limit hold checks")

    stream_limit = 1024**3  # 1 GiB (e.g. GMLX_STREAM_CACHE_GB=1)
    with mem_limits.LIMIT_LOCK:
        mem_limits.hold_cache_limit(
            "expert_streaming", stream_limit, how="set", holder="expert_streaming"
        )
    try:
        assert mem_limits.cache_limit() == stream_limit

        # Without --cache-limit-gb, TrainingSession(stream_experts=True) must NOT
        # raise the active streamed cache limit above 1 GiB.
        with TrainingSession(
            model,
            rollout_batch_size=1,
            max_total_tokens=32,
            base_bytes=1e6,
            lora_opt_bytes=64.0,
            forward_only=True,
            stream_experts=True,
        ) as sess:
            assert mem_limits.cache_limit() == stream_limit
            assert sess.cache_limit_bytes == stream_limit
            if sess.memory_plan is not None:
                assert sess.memory_plan.cache_limit_bytes == float(stream_limit)

        # With a tighter --cache-limit-gb (0.5 GB < 1 GiB), how="lower" lowers it
        # and restores the 1 GiB streamed hold on exit.
        with TrainingSession(
            model,
            rollout_batch_size=1,
            max_total_tokens=32,
            base_bytes=1e6,
            lora_opt_bytes=64.0,
            cache_limit_gb=0.5,
            forward_only=True,
            stream_experts=True,
        ) as sess:
            assert mem_limits.cache_limit() == int(0.5e9)
            assert sess.cache_limit_bytes == int(0.5e9)

        assert mem_limits.cache_limit() == stream_limit
    finally:
        with mem_limits.LIMIT_LOCK:
            mem_limits.release_cache_limit("expert_streaming")


def test_stream_experts_refuses_dense_preload_and_backstop_and_tears_down(
    monkeypatch, tmp_path
):
    model, args = _tiny_llama()
    fake_gguf = tmp_path / "dense.gguf"
    fake_gguf.write_bytes(b"GGUF")
    out_path = tmp_path / "adapter.gguf"

    monkeypatch.setattr(
        rl_mod, "resolve_model_arg", lambda p, *_a, **_kw: (str(fake_gguf), None, None)
    )
    monkeypatch.setattr(
        "gmlx.load.preflight.preflight",
        lambda *_a, **_kw: SimpleNamespace(arch="llama", shards=[str(fake_gguf)]),
    )
    monkeypatch.setattr("gmlx.load.adapter.base_tensor_names", lambda *_a, **_kw: set())
    monkeypatch.setattr(
        "gmlx.serve.residency_footprint._streaming_footprint",
        lambda _p, b, **_kw: int(b),
    )

    # 1. Pre-load fail-fast refusal when GGUF has zero routed expert bytes
    #    (must fail before both _streaming_footprint and load_model)
    load_called = {"n": 0}
    fp_called = {"n": 0}
    monkeypatch.setattr(
        "gmlx.serve.residency_footprint._streaming_footprint",
        lambda _p, b, **_kw: (fp_called.__setitem__("n", fp_called["n"] + 1), int(b))[1],
    )
    monkeypatch.setattr(
        "gmlx.serve.capacity.streamed_expert_bytes", lambda _p: 0
    )
    monkeypatch.setattr(
        "gmlx.load.loader.load_model",
        lambda *_a, **_kw: (
            load_called.__setitem__("n", load_called["n"] + 1),
            (model, args, object()),
        )[1],
    )
    with pytest.raises(ValueError, match="none were found in this GGUF"):
        rl_mod.train_rl(
            str(fake_gguf),
            prompts=[{"prompt": "hi"}],
            reward_fn=lambda _item, _traj: 1.0,
            out_path=str(out_path),
            config=rl_mod.RLConfig(algo="es", stream_experts=True, steps=1),
        )
    assert load_called["n"] == 0
    assert fp_called["n"] == 0

    # 2. Post-load backstop (n == 0): verifies force_table_stream, table_install_follows,
    #    cb_phase.lift_load / end_lift, and installs.release cleanup.
    events: list[tuple] = []
    monkeypatch.setattr("gmlx.serve.capacity.streamed_expert_bytes", lambda _p: 1024)
    monkeypatch.setattr(
        "gmlx.stream.table_stream.force_table_stream",
        lambda on=True: events.append(("force_table", on)),
    )
    monkeypatch.setattr(
        "gmlx.stream.table_stream.table_install_follows",
        lambda path, on=True: events.append(("follows", on)),
    )
    monkeypatch.setattr(cb_phase, "lift_load", lambda: events.append(("lift_load",)))
    monkeypatch.setattr(cb_phase, "end_lift", lambda: events.append(("end_lift",)))
    monkeypatch.setattr("gmlx.load.loader.moe_streaming_active", lambda _m: False)
    monkeypatch.setattr(
        "gmlx.stream.expert_streaming.install_expert_streaming",
        lambda _m, **_kw: (0, 0),
    )
    monkeypatch.setattr(
        "gmlx.stream.installs.release", lambda _m: events.append(("release",))
    )

    with pytest.raises(ValueError, match="none were found on this model"):
        rl_mod.train_rl(
            str(fake_gguf),
            prompts=[{"prompt": "hi"}],
            reward_fn=lambda _item, _traj: 1.0,
            out_path=str(out_path),
            config=rl_mod.RLConfig(algo="es", stream_experts=True, steps=1),
        )
    assert events == [
        ("force_table", True),
        ("follows", True),
        ("lift_load",),
        ("release",),
        ("end_lift",),
        ("follows", False),
        ("force_table", False),
    ]

    # 3. Refusal if load_model unexpectedly installed streaming beforehand
    events.clear()
    monkeypatch.setattr("gmlx.load.loader.moe_streaming_active", lambda _m: True)
    with pytest.raises(RuntimeError, match="load_model installed expert streaming"):
        rl_mod.train_rl(
            str(fake_gguf),
            prompts=[{"prompt": "hi"}],
            reward_fn=lambda _item, _traj: 1.0,
            out_path=str(out_path),
            config=rl_mod.RLConfig(algo="es", stream_experts=True, steps=1),
        )
    assert ("end_lift",) in events
    assert ("force_table", False) in events
    assert ("follows", False) in events

    # 4. Successful streamed exit closes decode feeder, calls installs.release,
    #    and releases expert_streaming allocator holds when no other arenas are live.
    events.clear()
    monkeypatch.setattr("gmlx.load.loader.moe_streaming_active", lambda _m: False)
    monkeypatch.setattr(
        "gmlx.memory.limits.release_memory_limit",
        lambda key: events.append(("release_mem_limit", key)) or True,
    )
    monkeypatch.setattr(
        "gmlx.memory.limits.release_cache_limit",
        lambda key: events.append(("release_cache_limit", key)) or True,
    )
    monkeypatch.setattr("gmlx.stream.installs.live_arenas", lambda: [])
    monkeypatch.setattr("gmlx.stream.installs.live_wired_bytes", lambda: 0)

    class _FakeFeeder:
        def close(self, wait=True, report=True):
            events.append(("feeder_close", wait, report))

    def _install_ok(m, **_kw):
        object.__setattr__(m, "_kq_decode_feeder", _FakeFeeder())
        return (4, 1024)

    monkeypatch.setattr(
        "gmlx.stream.expert_streaming.install_expert_streaming", _install_ok
    )
    monkeypatch.setattr(
        rl_mod, "train_rl_model", lambda *_a, **_kw: {"n_modules": 4, "metrics": []}
    )
    out, n_mod = rl_mod.train_rl(
        str(fake_gguf),
        prompts=[{"prompt": "hi"}],
        reward_fn=lambda _item, _traj: 1.0,
        out_path=str(out_path),
        config=rl_mod.RLConfig(algo="es", stream_experts=True, steps=1),
    )
    assert out == str(out_path)
    assert n_mod == 4
    assert ("feeder_close", True, False) in events
    assert ("release",) in events
    assert ("release_mem_limit", "expert_streaming") in events
    assert ("release_cache_limit", "expert_streaming") in events


# ---------------------------------------------------------------------------
# 6. End-to-end ES (single-turn, multi-turn), checkpoints, & resident<->streamed
# ---------------------------------------------------------------------------


def _make_fake_rollout(model):
    """Deterministic fake rollout whose completion depends on live trainable params."""
    def _score_scalar() -> float:
        total = 0.0
        for _k, arr in tree_flatten(model.trainable_parameters()):
            total += float(mx.sum(arr.astype(mx.float32)).item())
        return total

    def _fake_rollout_batch(
        m, _tok, _cfg, prompt_items, *, group_size=1, seed=0, step=0, **_kw
    ):
        val = _score_scalar()
        trajs = []
        for p_idx, item in enumerate(prompt_items):
            for s_idx in range(group_size):
                # Deterministic text carrying seed + live param sum so reward reacts to perturbations
                txt = f"val={val:.6f}:seed={seed}:p={p_idx}:s={s_idx}"
                trajs.append(
                    RolloutTrajectory(
                        prompt_idx=p_idx,
                        sample_idx=s_idx,
                        prompt_ids=[1, 2, 3],
                        completion_ids=[4, 5],
                        loss_mask=[1, 1],
                        rollout_logprobs=[0.0, 0.0],
                        finish_reason="stop",
                        text=txt,
                        thinking_text="",
                        answer_text=txt,
                        prompt_text=str(item.get("prompt", "")),
                        meta=dict(item.get("meta") or {}),
                        prompt_id=item.get("id"),
                    )
                )
        return trajs, RolloutStats(
            prefill_s=0.01, decode_s=0.02, prompt_tokens=3 * len(trajs), completion_tokens=2 * len(trajs)
        )

    return _fake_rollout_batch


def _parse_val_reward(_item: dict, traj: RolloutTrajectory) -> float:
    part = traj.text.split(":", 1)[0]
    val = float(part.split("=", 1)[1])
    return -((val - 1.0) ** 2)


@f32_exact
def test_es_checkpoint_save_resume_equivalence_and_resident_streamed_compat(
    monkeypatch, tmp_path
):
    cb_fake.install(monkeypatch, cb_phase)
    monkeypatch.setattr(rl_mod, "_max_total_tokens", lambda *_a, **_kw: 32)
    prompts = [{"prompt": f"q{i}"} for i in range(4)]

    # 1. Fingerprint checks: includes es_sigma & es_pop, excludes stream_experts
    ident = {"arch": "llama", "size": 100, "sha256_head": "abc"}
    phash = rl_ckpt.prompts_digest(prompts)
    fp_res = rl_ckpt.rl_fingerprint(
        rl_mod.RLConfig(algo="es", stream_experts=False, es_sigma=1e-3, es_pop=4),
        lora_mult=1.0,
        model_ident=ident,
        prompts_hash=phash,
        rollout_batch_size=4,
    )
    fp_str = rl_ckpt.rl_fingerprint(
        rl_mod.RLConfig(algo="es", stream_experts=True, es_sigma=1e-3, es_pop=4),
        lora_mult=1.0,
        model_ident=ident,
        prompts_hash=phash,
        rollout_batch_size=4,
    )
    assert fp_res == fp_str
    assert fp_res["es_sigma"] == 1e-3
    assert fp_res["es_pop"] == 4
    assert "stream_experts" not in fp_res

    fp_sig = rl_ckpt.rl_fingerprint(
        rl_mod.RLConfig(algo="es", es_sigma=2e-3, es_pop=4),
        lora_mult=1.0,
        model_ident=ident,
        prompts_hash=phash,
        rollout_batch_size=4,
    )
    assert fp_sig != fp_res

    fp_pop = rl_ckpt.rl_fingerprint(
        rl_mod.RLConfig(algo="es", es_sigma=1e-3, es_pop=8),
        lora_mult=1.0,
        model_ident=ident,
        prompts_hash=phash,
        rollout_batch_size=4,
    )
    assert fp_pop != fp_res

    # 2. Uninterrupted 2-step run
    model_full, args_full = _tiny_llama()
    monkeypatch.setattr(rl_mod, "rollout_batch", _make_fake_rollout(model_full))
    res_full = rl_mod.train_rl_model(
        model_full,
        tokenizer=object(),
        model_config=args_full,
        prompts=prompts,
        reward_fn=_parse_val_reward,
        config=rl_mod.RLConfig(
            algo="es",
            adapter_type="tinylora",
            tinylora_u=2,
            tinylora_tie=0,
            es_pop=4,
            es_sigma=1e-2,
            learning_rate=0.05,
            warmup=0.0,
            steps=2,
            prompts_per_step=2,
            rollout_batch_size=2,
            seed=11,
            ckpt_dir=None,
        ),
        base_arch="llama",
    )
    assert res_full["steps_completed"] == 2
    full_params = dict(tree_flatten(model_full.trainable_parameters()))

    # 3. Split run: 1 step resident -> save checkpoint -> resume step 2 with stream_experts=True
    ckpt_dir = tmp_path / "es-ckpt"
    model_p1, args_p1 = _tiny_llama()
    monkeypatch.setattr(rl_mod, "rollout_batch", _make_fake_rollout(model_p1))
    # Stop cleanly after step 0 finishes
    stop_after = {"n": 0}

    def _stop_after_one() -> bool:
        return stop_after["n"] >= 1

    orig_eval = _parse_val_reward
    calls_p1 = {"c": 0}

    def _reward_p1(item, traj):
        calls_p1["c"] += 1
        # 2 pairs x 2 arms x 2 prompts = 8 reward calls in step 0
        if calls_p1["c"] >= 8:
            stop_after["n"] = 1
        return orig_eval(item, traj)

    res_p1 = rl_mod.train_rl_model(
        model_p1,
        tokenizer=object(),
        model_config=args_p1,
        prompts=prompts,
        reward_fn=_reward_p1,
        config=rl_mod.RLConfig(
            algo="es",
            stream_experts=False,
            adapter_type="tinylora",
            tinylora_u=2,
            tinylora_tie=0,
            es_pop=4,
            es_sigma=1e-2,
            learning_rate=0.05,
            warmup=0.0,
            steps=2,
            prompts_per_step=2,
            rollout_batch_size=2,
            seed=11,
            ckpt_dir=str(ckpt_dir),
            save_every=1,
        ),
        base_arch="llama",
        should_stop=_stop_after_one,
    )
    assert res_p1["steps_completed"] == 1
    assert res_p1["stopped_early"] is True
    last_dir = ckpt_dir / "last"
    assert (last_dir / "trainable.safetensors").is_file()
    assert not (last_dir / "optimizer.safetensors").exists()
    st_json = json.loads((last_dir / "state.json").read_text(encoding="utf-8"))
    assert st_json["algo"] == "es"
    assert st_json["next_step"] == 1
    assert st_json["es_rng"]["seed"] == 11

    # Resume with stream_experts=True (resident -> streamed compatibility!)
    model_p2, args_p2 = _tiny_llama()
    monkeypatch.setattr(rl_mod, "rollout_batch", _make_fake_rollout(model_p2))
    res_p2 = rl_mod.train_rl_model(
        model_p2,
        tokenizer=object(),
        model_config=args_p2,
        prompts=prompts,
        reward_fn=_parse_val_reward,
        config=rl_mod.RLConfig(
            algo="es",
            stream_experts=True,
            adapter_type="tinylora",
            tinylora_u=2,
            tinylora_tie=0,
            es_pop=4,
            es_sigma=1e-2,
            learning_rate=0.05,
            warmup=0.0,
            steps=2,
            prompts_per_step=2,
            rollout_batch_size=2,
            seed=11,
            ckpt_dir=str(ckpt_dir),
            save_every=1,
            resume=True,
        ),
        base_arch="llama",
    )
    assert res_p2["steps_completed"] == 2
    p2_params = dict(tree_flatten(model_p2.trainable_parameters()))
    assert set(full_params) == set(p2_params)
    for k in full_params:
        assert mx.array_equal(full_params[k], p2_params[k]).item(), f"mismatch at {k}"
    assert math.isclose(
        res_full["metrics"][-1]["reward_mean"],
        res_p2["metrics"][-1]["reward_mean"],
        rel_tol=1e-9,
    )

    # Unsupported es_rng scheme in checkpoint state.json is rejected BEFORE mutating model
    st_path = ckpt_dir / "last" / "state.json"
    st_bad = json.loads(st_path.read_text(encoding="utf-8"))
    st_bad["es_rng"]["scheme"] = "future-scheme-v99"
    st_path.write_text(json.dumps(st_bad), encoding="utf-8")
    model_bad, args_bad = _tiny_llama()
    with pytest.raises(ValueError, match="unsupported ES RNG scheme"):
        rl_mod.train_rl_model(
            model_bad,
            tokenizer=object(),
            model_config=args_bad,
            prompts=prompts,
            reward_fn=_parse_val_reward,
            config=rl_mod.RLConfig(
                algo="es",
                stream_experts=True,
                adapter_type="tinylora",
                tinylora_u=2,
                tinylora_tie=0,
                es_pop=4,
                es_sigma=1e-2,
                learning_rate=0.05,
                warmup=0.0,
                steps=2,
                prompts_per_step=2,
                rollout_batch_size=2,
                seed=11,
                ckpt_dir=str(ckpt_dir),
                save_every=1,
                resume=True,
            ),
            base_arch="llama",
        )
    # Live model trainable params stayed at fresh zero init (never mutated by bad checkpoint)
    for _k, v in tree_flatten(model_bad.trainable_parameters()):
        assert np.allclose(np.array(v.astype(mx.float32)), 0.0)


def test_es_multiturn_env_support_and_large_param_warning(monkeypatch):
    cb_fake.install(monkeypatch, cb_phase)
    monkeypatch.setattr(rl_mod, "_max_total_tokens", lambda *_a, **_kw: 32)
    monkeypatch.setattr(rl_mod, "build_multiturn_formatter", lambda *_a, **_kw: object())

    model, args = _tiny_llama(layers=2, hidden=32)
    # Unlock refusal site #2 as well
    monkeypatch.setattr(
        llama.TransformerBlock,
        "_gmlx_checkpoint_refusal",
        "custom block",
        raising=False,
    )
    seen_prefixes: list[str] = []

    def _fake_mt(
        m, _tok, _cfg, batch_prompts, env_cb, _fmt, *, group_size=1, episode_id_prefix="", **_kw
    ):
        seen_prefixes.append(episode_id_prefix)
        w_sum = sum(
            float(mx.sum(v.astype(mx.float32)).item())
            for _, v in tree_flatten(m.trainable_parameters())
        )
        trajs = [
            RolloutTrajectory(
                prompt_idx=i,
                sample_idx=0,
                prompt_ids=[1, 2],
                completion_ids=[3, 4],
                loss_mask=[1, 1],
                rollout_logprobs=[0.0, 0.0],
                finish_reason="stop",
                text=f"w={w_sum:.6f}",
                thinking_text="",
                answer_text=f"w={w_sum:.6f}",
                prompt_text=p["prompt"],
                meta={},
                num_turns=2,
            )
            for i, p in enumerate(batch_prompts)
        ]
        rewards = [w_sum for _ in trajs]
        valid = [True for _ in trajs]
        return (
            trajs,
            rewards,
            valid,
            0,
            RolloutStats(prefill_s=0.01, decode_s=0.02, prompt_tokens=4, completion_tokens=4),
            0.01,
        )

    monkeypatch.setattr(rl_mod, "rollout_multiturn_batch", _fake_mt)
    # Lower warning threshold to test warning emission cleanly on tiny model
    monkeypatch.setattr(rl_mod, "ES_LARGE_PARAM_WARN_THRESHOLD", 10)
    logs: list[str] = []

    res = rl_mod.train_rl_model(
        model,
        tokenizer=object(),
        model_config=args,
        prompts=[{"prompt": "p0"}, {"prompt": "p1"}],
        env_step_fn=lambda items: [EnvStepOutput(observation="", done=True, reward=0.0) for _ in items],
        config=rl_mod.RLConfig(
            algo="es",
            adapter_type="lora",
            rank=4,
            es_pop=4,
            es_sigma=1e-2,
            learning_rate=1e-2,
            warmup=0.0,
            steps=1,
            prompts_per_step=2,
            rollout_batch_size=2,
            max_turns=2,
            seed=3,
            ckpt_dir=None,
        ),
        base_arch="llama",
        log_fn=logs.append,
    )
    assert res["steps_completed"] == 1
    assert seen_prefixes == ["es:p0:pos:", "es:p0:neg:", "es:p1:pos:", "es:p1:neg:"]
    assert res["metrics"][0]["mean_turns"] == 2.0
    assert any("trainable parameters with es_pop=4" in msg for msg in logs)


def test_es_abort_checkpoint_saves_unperturbed_master_weights(monkeypatch, tmp_path):
    cb_fake.install(monkeypatch, cb_phase)
    monkeypatch.setattr(rl_mod, "_max_total_tokens", lambda *_a, **_kw: 32)
    ckpt_dir = tmp_path / "abort-ckpt"
    model, args = _tiny_llama()
    monkeypatch.setattr(rl_mod, "rollout_batch", _make_fake_rollout(model))

    step_calls = {"n": 0}
    perturbed_snap: dict[str, np.ndarray] = {}

    def _fail_on_step1(item, traj):
        step_calls["n"] += 1
        # Step 0 has 2 pairs * 2 arms * 1 prompt = 4 calls; fail on step 1 first arm
        if step_calls["n"] > 4:
            for k, v in tree_flatten(model.trainable_parameters()):
                perturbed_snap[k] = np.array(v.astype(mx.float32))
            raise RuntimeError("verifier exploded mid-arm")
        return _parse_val_reward(item, traj)

    with pytest.raises(rl_mod.RewardItemError, match="verifier exploded mid-arm"):
        rl_mod.train_rl_model(
            model,
            tokenizer=object(),
            model_config=args,
            prompts=[{"prompt": "p0"}],
            reward_fn=_fail_on_step1,
            config=rl_mod.RLConfig(
                algo="es",
                adapter_type="tinylora",
                tinylora_u=2,
                tinylora_tie=0,
                es_pop=4,
                es_sigma=0.5,  # huge sigma so any leaked perturbation is obvious
                learning_rate=0.05,
                warmup=0.0,
                steps=2,
                prompts_per_step=1,
                rollout_batch_size=1,
                seed=19,
                ckpt_dir=str(ckpt_dir),
                save_every=10,
            ),
            base_arch="llama",
        )

    # Both the restored live model and the emergency checkpoint must hold exact step-1
    # unperturbed master weights (non-zero from step 0, and distinct from step 1's perturbed arm).
    saved = mx.load(str(ckpt_dir / "last" / "trainable.safetensors"))
    live = dict(tree_flatten(model.trainable_parameters()))
    assert perturbed_snap
    for k in live:
        s_np = np.array(saved[k].astype(mx.float32))
        assert not np.allclose(s_np, 0.0), f"expected step-0 update at {k}"
        assert not np.allclose(s_np, perturbed_snap[k]), f"leaked perturbed arm at {k}"
        assert mx.array_equal(saved[k].astype(mx.float32), live[k].astype(mx.float32)).item()


def test_es_crn_seeding_graph_invalidation_cvec_and_masking_in_loop(monkeypatch):
    cb_fake.install(monkeypatch, cb_phase)
    monkeypatch.setattr(rl_mod, "_max_total_tokens", lambda *_a, **_kw: 32)
    invalidations = {"n": 0}
    monkeypatch.setattr(
        "gmlx.load.modules.invalidate_recorded_graphs",
        lambda: invalidations.__setitem__("n", invalidations["n"] + 1),
    )

    model, args = _tiny_llama(layers=3, hidden=32)
    seen_seeds: list[int] = []
    call_idx = {"n": 0}

    def _crn_rollout(m, _tok, _cfg, prompt_items, *, seed=0, **_kw):
        seen_seeds.append(int(seed))
        arm_no = call_idx["n"]
        call_idx["n"] += 1
        w_sum = sum(
            float(mx.sum(v.astype(mx.float32)).item())
            for _, v in tree_flatten(m.trainable_parameters())
        )
        trajs = []
        for p_idx, item in enumerate(prompt_items):
            # Truncate item 1 on arm 0 (+eps of pair 0) only -> symmetric mask drops item 1 from both arms
            fin = "length" if (arm_no == 0 and p_idx == 1) else "stop"
            trajs.append(
                RolloutTrajectory(
                    prompt_idx=p_idx,
                    sample_idx=0,
                    prompt_ids=[1, 2],
                    completion_ids=[3, 4],
                    loss_mask=[1, 1],
                    rollout_logprobs=[0.0, 0.0],
                    finish_reason=fin,
                    text=f"w={w_sum:.6f}:p={p_idx}",
                    thinking_text="",
                    answer_text=f"w={w_sum:.6f}:p={p_idx}",
                    prompt_text=item["prompt"],
                    meta={},
                )
            )
        return trajs, RolloutStats(
            prefill_s=0.01, decode_s=0.01, prompt_tokens=4, completion_tokens=4
        )

    monkeypatch.setattr(rl_mod, "rollout_batch", _crn_rollout)

    # Exercises cvec on kimi-k3 (unlocked by ES), CRN seeding, overlong mask,
    # on_reward_error mask, and recorded-graph invalidation.
    def _masked_reward(_item, traj):
        if traj.prompt_idx == 2:
            raise ValueError("bad prompt item")
        val = float(traj.text.split(":", 1)[0].split("=", 1)[1])
        return val

    res = rl_mod.train_rl_model(
        model,
        tokenizer=object(),
        model_config=args,
        prompts=[{"prompt": "p0"}, {"prompt": "p1"}, {"prompt": "p2"}],
        reward_fn=_masked_reward,
        config=rl_mod.RLConfig(
            algo="es",
            adapter_type="cvec",
            es_pop=4,
            es_sigma=1e-2,
            learning_rate=1e-2,
            warmup=0.0,
            steps=1,
            prompts_per_step=3,
            rollout_batch_size=3,
            overlong_handling="mask",
            on_reward_error="mask",
            seed=77,
            ckpt_dir=None,
        ),
        base_arch="kimi-k3",
    )
    assert res["steps_completed"] == 1
    assert res["metrics"][0]["valid_pairs"] == 2
    assert res["metrics"][0]["updated"] is True
    # CRN: +eps and -eps of pair 0 share seed; pair 1 shares its own distinct seed
    assert len(seen_seeds) == 4
    assert seen_seeds[0] == seen_seeds[1]
    assert seen_seeds[2] == seen_seeds[3]
    assert seen_seeds[0] != seen_seeds[2]
    assert invalidations["n"] >= 6

    # Constant reward -> std == 0 -> step skipped, weights unchanged
    before = {
        k: np.array(v.astype(mx.float32))
        for k, v in tree_flatten(model.trainable_parameters())
    }
    res_skip = rl_mod.train_rl_model(
        model,
        tokenizer=object(),
        model_config=args,
        prompts=[{"prompt": "p0"}],
        reward_fn=lambda _item, _traj: 1.0,
        config=rl_mod.RLConfig(
            algo="es",
            adapter_type="cvec",
            es_pop=4,
            es_sigma=1e-2,
            learning_rate=1e-2,
            warmup=0.0,
            steps=1,
            prompts_per_step=1,
            rollout_batch_size=1,
            seed=88,
            ckpt_dir=None,
        ),
        base_arch="kimi-k3",
        prepare_lora=False,
    )
    assert res_skip["metrics"][0]["updated"] is False
    assert res_skip["metrics"][0]["reward_std"] == 0.0
    for k, v in tree_flatten(model.trainable_parameters()):
        assert np.array_equal(before[k], np.array(v.astype(mx.float32)))


# ---------------------------------------------------------------------------
# 7. 4-D GGUF padding fix for hy_v4_flash and expert_offset_map
# ---------------------------------------------------------------------------


def test_hy_v4_flash_4d_padding_stripped_in_normalize():
    arrays = {
        "output.weight": mx.zeros((1, 1, 16, 8), dtype=mx.float32),
        "output_hc_scale.weight": mx.ones((1, 1, 1, 1), dtype=mx.float32),
        "blk.1.ffn_down_exps.weight": mx.zeros((1, 4, 8, 8), dtype=mx.float32),
    }
    shapes = {
        "output.weight": (8, 16, 1, 1),
        "output_hc_scale.weight": (1, 1, 1, 1),
        "blk.1.ffn_down_exps.weight": (8, 8, 4, 1),
        "per_layer_token_embd.weight": (96, 1024, 1, 1),  # shape-only skipped tensor
    }
    gguf_layout.normalize(arrays, {}, {"general.architecture": "hy_v4_flash"}, shapes, "hy_v4_flash")
    assert arrays["output.weight"].shape == (16, 8)
    assert arrays["output_hc_scale.weight"].shape == (1,)
    assert arrays["blk.1.ffn_down_exps.weight"].shape == (4, 8, 8)
    assert shapes["output.weight"] == (8, 16)
    assert shapes["output_hc_scale.weight"] == (1,)
    assert shapes["blk.1.ffn_down_exps.weight"] == (8, 8, 4)
    assert shapes["per_layer_token_embd.weight"] == (96, 1024)

    # Adapter GGUFs must not be stripped
    ad_arrs = {"blk.0.attn_output.weight.lora_a": mx.zeros((1, 1, 2, 8), dtype=mx.float32)}
    ad_shapes = {"blk.0.attn_output.weight.lora_a": (8, 2, 1, 1)}
    gguf_layout.normalize(
        ad_arrs,
        {},
        {"general.architecture": "hy_v4_flash", "general.type": "adapter"},
        ad_shapes,
        "hy_v4_flash",
    )
    assert ad_arrs["blk.0.attn_output.weight.lora_a"].shape == (1, 1, 2, 8)
    assert ad_shapes["blk.0.attn_output.weight.lora_a"] == (8, 2, 1, 1)

    # Standard unpadded hy_v4_flash GGUFs stay untouched
    norm_arrs = {"output.weight": mx.zeros((16, 8), dtype=mx.float32)}
    norm_shapes = {"output.weight": (8, 16)}
    gguf_layout.normalize(
        norm_arrs, {}, {"general.architecture": "hy_v4_flash"}, norm_shapes, "hy_v4_flash"
    )
    assert norm_arrs["output.weight"].shape == (16, 8)
    assert norm_shapes["output.weight"] == (8, 16)


def test_expert_offset_map_handles_4d_padded_expert_stacks(monkeypatch):
    fake_tensors = [
        SimpleNamespace(
            name="blk.1.ffn_down_exps.weight",
            shape=(1536, 1536, 512, 1),
            offset=4096,
            nbytes=512 * 1024,
        ),
        SimpleNamespace(
            name="blk.2.ffn_up_exps.weight",
            shape=(1536, 1536, 256),
            offset=8192,
            nbytes=256 * 1024,
        ),
        SimpleNamespace(
            name="blk.3.ffn_gate_exps.weight",
            shape=(1536, 1536, 1, 1),  # only 2-D after trimming trailing 1s -> n_exp == 0
            offset=12288,
            nbytes=1024,
        ),
    ]
    monkeypatch.setattr("gmlx.load.preflight.find_split_shards", lambda p: [p])
    monkeypatch.setattr(
        "gmlx.load.headerscan.scan_gguf",
        lambda _p, array_limit=0: SimpleNamespace(data_offset=1024, tensors=fake_tensors),
    )

    omap = stream_prefetch.expert_offset_map("/tmp/fake.gguf")
    assert omap[1] == [("/tmp/fake.gguf", 5120, 512 * 1024, 512, "down")]
    assert omap[2] == [("/tmp/fake.gguf", 9216, 256 * 1024, 256, "up")]
    assert omap[3] == [("/tmp/fake.gguf", 13312, 1024, 0, "gate")]
