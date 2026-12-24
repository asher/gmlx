"""Tests for ``gmlx rl --adapter-type cvec`` (control-vector RL training)."""

from __future__ import annotations

from pathlib import Path

import mlx.core as mx
import mlx.nn as nn
import numpy as np
import pytest
from mlx.utils import tree_flatten

from f32_exact import f32_exact
from gmlx.commands import rl as rl_cli
from gmlx.load.cvec import inspect_control_vector
from gmlx.load.cvec_runtime import (
    apply_gguf_control_vectors,
    cvec_active_for_model,
    cvec_state,
    remove_control_vectors,
)
from gmlx.tune import rl as rl_mod
from gmlx.tune import rl_ckpt
from gmlx.tune.checkpoint import checkpoint_layers, set_checkpointing
from gmlx.tune.cvec_train import (
    extract_cvec_layers,
    prepare_cvec_student,
)
from gmlx.tune.lora import LORA_KEYS
from gmlx.tune.session import TrainingSession
from tests.tune import tiny_train_archs as ta


class _TinyTokenizer:
    eos_token_id = 2
    bos_token_id = 1
    eos_token_ids = {2}
    chat_template = None

    def encode(self, text: str, add_special_tokens: bool = True) -> list[int]:
        del add_special_tokens
        ids = [((ord(ch) % 24) + 4) for ch in text[:16]]
        return ids or [4, 5]

    def decode(self, ids) -> str:
        return " ".join(str(int(x)) for x in ids)


def _build_qwen3_tiny(seed: int = 0):
    from gmlx.load.loader import build_model

    mx.random.seed(seed)
    cfg = dict(
        model_type="qwen3",
        hidden_size=32,
        num_hidden_layers=4,
        intermediate_size=64,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=8,
        rms_norm_eps=1e-6,
        vocab_size=32,
        rope_theta=10000.0,
        max_position_embeddings=128,
        tie_word_embeddings=False,
    )
    model, built_cfg = build_model(cfg)
    mx.eval(model.parameters())
    model.eval()
    return model, built_cfg


@f32_exact
def test_prepare_cvec_student_zero_init_trainable_params_and_refusals():
    model, cfg = _build_qwen3_tiny(seed=1)
    x = mx.array([[4, 5, 6, 7]], dtype=mx.int32)
    bare = model(x)
    mx.eval(bare)

    # Inference-only and unsupported arches are refused for training.
    with pytest.raises(ValueError, match="kimi-k3"):
        prepare_cvec_student(model, base_arch="kimi-k3", config=cfg)
    with pytest.raises(ValueError, match="deepseek41"):
        prepare_cvec_student(model, base_arch="deepseek41", config=cfg)
    # Block 0 and out-of-range layers are refused.
    with pytest.raises(ValueError, match="block 0"):
        prepare_cvec_student(model, base_arch="qwen3", config=cfg, cvec_layers="0-2")
    with pytest.raises(ValueError):
        prepare_cvec_student(model, base_arch="qwen3", config=cfg, cvec_layers="1-4")

    n_steered, steered = prepare_cvec_student(
        model, base_arch="qwen3", config=cfg, cvec_layers="1,3"
    )
    try:
        assert n_steered == 2
        assert steered == (1, 3)

        # Public layer.cvec attribute appears in trainable_parameters().
        trainable = dict(tree_flatten(model.trainable_parameters()))
        assert sorted(trainable) == [
            "model.layers.1.cvec.v",
            "model.layers.3.cvec.v",
        ]
        for v in trainable.values():
            assert v.shape == (32,)
            assert v.dtype == mx.float32
            assert float(mx.abs(v).max().item()) == 0.0

        # Exact zero delta at step 0.
        out0 = model(x)
        mx.eval(out0)
        np.testing.assert_allclose(
            np.asarray(out0.astype(mx.float32)),
            np.asarray(bare.astype(mx.float32)),
            atol=1e-6,
        )
    finally:
        remove_control_vectors(model)
    assert cvec_state(model) is None
    assert dict(tree_flatten(model.trainable_parameters())) == {}


@f32_exact
def test_cvec_gradients_order_a_fresh_class_before_checkpoint():
    """Verify Order A (normal single-run CLI order: prepare_cvec_student FIRST,
    checkpoint_layers SECOND -> checkpointed(steered_layer(orig))) on a fresh
    decoder-layer class that has not been checkpointed earlier in the process."""
    from gmlx.load.loader import build_model

    mx.random.seed(17)
    cfg = dict(
        model_type="llama",
        hidden_size=32,
        num_hidden_layers=4,
        intermediate_size=64,
        num_attention_heads=4,
        num_key_value_heads=2,
        rms_norm_eps=1e-6,
        vocab_size=32,
        rope_theta=10000.0,
        max_position_embeddings=128,
        tie_word_embeddings=False,
    )
    model, built_cfg = build_model(cfg)
    mx.eval(model.parameters())
    model.eval()

    prepare_cvec_student(model, base_arch="llama", config=built_cfg, cvec_layers="1-3")
    x = mx.array([[4, 5, 6, 7]], dtype=mx.int32)
    target_w = mx.cos(mx.arange(32, dtype=mx.float32))
    for k in (1, 2, 3):
        model.model.layers[k].cvec.v = mx.linspace(-0.15, 0.15, 32, dtype=mx.float32) * k
    mx.eval(model.trainable_parameters())

    def loss_fn(mdl):
        logits = mdl(x).astype(mx.float32)
        return mx.mean(logits * target_w)

    try:
        val_plain, grads_plain = nn.value_and_grad(model, loss_fn)(model)
        mx.eval(val_plain, grads_plain)
        g_plain = {
            k: np.asarray(v.astype(mx.float32))
            for k, v in tree_flatten(grads_plain)
        }

        checkpoint_layers(model)
        set_checkpointing(model, True)
        val_ckpt, grads_ckpt = nn.value_and_grad(model, loss_fn)(model)
        mx.eval(val_ckpt, grads_ckpt)
        g_ckpt = {
            k: np.asarray(v.astype(mx.float32))
            for k, v in tree_flatten(grads_ckpt)
        }
        set_checkpointing(model, False)

        assert abs(float(val_plain.item()) - float(val_ckpt.item())) < 1e-5
        for key in g_plain:
            assert np.linalg.norm(g_plain[key]) > 1e-4, f"zero gradient on {key}"
            np.testing.assert_allclose(g_ckpt[key], g_plain[key], rtol=1e-3, atol=1e-4)

        eps = 1e-3
        for layer_idx, coord in ((1, 3), (3, 19)):
            key = f"model.layers.{layer_idx}.cvec.v"
            param = model.model.layers[layer_idx].cvec
            orig = mx.array(param.v)
            unit = mx.zeros_like(orig)
            unit[coord] = eps

            param.v = orig + unit
            mx.eval(param.v)
            lp = float(loss_fn(model).item())

            param.v = orig - unit
            mx.eval(param.v)
            lm = float(loss_fn(model).item())

            param.v = orig
            mx.eval(param.v)

            fd = (lp - lm) / (2.0 * eps)
            assert abs(g_ckpt[key][coord] - fd) < 2e-3, (
                f"Order A layer {layer_idx}[{coord}]: analytic={g_ckpt[key][coord]} fd={fd}"
            )
    finally:
        set_checkpointing(model, False)
        remove_control_vectors(model)


@f32_exact
def test_cvec_gradients_match_finite_diff_and_checkpoint_ordering():
    """Verify exact gradient parity vs central finite differences both with
    grad_checkpoint=False/True and when checkpoint_layers ran earlier in the
    same process on another model of the same class."""
    # Pre-checkpoint a separate model of the same decoder layer class FIRST so
    # cls.__call__ already carries _gmlx_checkpointed before prepare_cvec_student.
    dummy, _ = _build_qwen3_tiny(seed=99)
    checkpoint_layers(dummy)
    set_checkpointing(dummy, False)

    model, cfg = _build_qwen3_tiny(seed=2)
    prepare_cvec_student(model, base_arch="qwen3", config=cfg, cvec_layers="1-3")
    x = mx.array([[4, 5, 6, 7, 8]], dtype=mx.int32)
    target_w = mx.sin(mx.arange(32, dtype=mx.float32))

    # Give non-zero initial vectors so gradients pass through active residuals.
    for k in (1, 2, 3):
        model.model.layers[k].cvec.v = mx.linspace(-0.2, 0.2, 32, dtype=mx.float32) * k
    mx.eval(model.trainable_parameters())

    def loss_fn(mdl):
        logits = mdl(x).astype(mx.float32)
        return mx.mean(logits * target_w)

    try:
        # Uncheckpointed analytic gradients.
        set_checkpointing(model, False)
        val_plain, grads_plain = nn.value_and_grad(model, loss_fn)(model)
        mx.eval(val_plain, grads_plain)
        g_plain = {
            k: np.asarray(v.astype(mx.float32))
            for k, v in tree_flatten(grads_plain)
        }

        # Checkpointed analytic gradients (with checkpoint_layers called first).
        checkpoint_layers(model)
        set_checkpointing(model, True)
        val_ckpt, grads_ckpt = nn.value_and_grad(model, loss_fn)(model)
        mx.eval(val_ckpt, grads_ckpt)
        g_ckpt = {
            k: np.asarray(v.astype(mx.float32))
            for k, v in tree_flatten(grads_ckpt)
        }
        set_checkpointing(model, False)

        assert abs(float(val_plain.item()) - float(val_ckpt.item())) < 1e-5
        for key in g_plain:
            assert np.linalg.norm(g_plain[key]) > 1e-4, f"zero gradient on {key}"
            np.testing.assert_allclose(g_ckpt[key], g_plain[key], rtol=1e-3, atol=1e-4)

        # Central finite-difference check on 4 coordinates across layers 1..3.
        eps = 1e-3
        for layer_idx, coord in ((1, 0), (2, 7), (3, 15), (3, 31)):
            key = f"model.layers.{layer_idx}.cvec.v"
            param = model.model.layers[layer_idx].cvec
            orig = mx.array(param.v)
            unit = mx.zeros_like(orig)
            unit[coord] = eps

            param.v = orig + unit
            mx.eval(param.v)
            lp = float(loss_fn(model).item())

            param.v = orig - unit
            mx.eval(param.v)
            lm = float(loss_fn(model).item())

            param.v = orig
            mx.eval(param.v)

            fd = (lp - lm) / (2.0 * eps)
            assert abs(g_ckpt[key][coord] - fd) < 2e-3, (
                f"layer {layer_idx}[{coord}]: analytic={g_ckpt[key][coord]} fd={fd}"
            )
    finally:
        set_checkpointing(model, False)
        remove_control_vectors(model)


@f32_exact
def test_session_reference_disables_cvec_and_muse_glimmer_bypasses_fast_path():
    """TrainingSession.reference() gives exact base logits, and muse_glimmer
    bypasses forward_handoff/records during eval rollouts when cvec is active."""
    model, cfg, _case = ta.build("muse_glimmer")
    x = mx.array([[1, 2, 3, 4]], dtype=mx.int32)
    model.eval()
    bare_cache = model.make_cache()
    bare_eval = ta.logits_of(model(x, cache=bare_cache))
    bare_steps = [
        ta.logits_of(model(mx.array([[5 + i]], dtype=mx.int32), cache=bare_cache))
        for i in range(4)
    ]
    mx.eval(bare_eval, *bare_steps)

    prepare_cvec_student(model, base_arch="muse-glimmer", config=cfg)
    try:
        with TrainingSession(
            model, grad_checkpoint=True, rollout_batch_size=0, base_arch="muse-glimmer"
        ) as sess:
            with sess.train_step():
                # At step 0 (v == 0), training-mode forward is the exact base policy.
                base_train = ta.logits_of(model(x))
                mx.eval(base_train)

            layers = list(model.model.layers)
            for k in range(1, len(layers)):
                layers[k].cvec.v = mx.ones_like(layers[k].cvec.v) * 0.5
            mx.eval(model.trainable_parameters())

            with sess.rollout():
                assert cvec_active_for_model(model)
                cache = model.make_cache()
                s_pre = ta.logits_of(model(x, cache=cache))
                # Run 4 decode steps (past records warm -> record -> replay).
                s_steps = [
                    ta.logits_of(model(mx.array([[5 + i]], dtype=mx.int32), cache=cache))
                    for i in range(4)
                ]
                mx.eval(s_pre, *s_steps)
                assert not np.allclose(
                    np.asarray(s_pre.astype(mx.float32)),
                    np.asarray(bare_eval.astype(mx.float32)),
                )
                assert not np.allclose(
                    np.asarray(s_steps[-1].astype(mx.float32)),
                    np.asarray(bare_steps[-1].astype(mx.float32)),
                )

            with sess.reference():
                assert not cvec_active_for_model(model)
                ref_out = ta.logits_of(model(x))
                mx.eval(ref_out)
                np.testing.assert_allclose(
                    np.asarray(ref_out.astype(mx.float32)),
                    np.asarray(base_train.astype(mx.float32)),
                    atol=1e-5,
                )
    finally:
        remove_control_vectors(model)


@f32_exact
@pytest.mark.parametrize("algo", ["dr_grpo", "dpo", "simpo"])
def test_cvec_rl_training_export_and_reload_exact_logit_parity(tmp_path: Path, algo: str):
    """Train cvec under RLVR (with kl_beta > 0), DPO, and SimPO; export to
    controlvector GGUF; reload on a fresh identical base and verify exact
    logit parity."""
    model, cfg = _build_qwen3_tiny(seed=11)
    tok = _TinyTokenizer()
    out_cv = tmp_path / f"{algo}.cvec.gguf"

    if algo == "dr_grpo":
        prompts = [
            {"prompt": "alpha beta", "meta": {"target": "4"}},
            {"prompt": "gamma delta", "meta": {"target": "5"}},
        ]

        def reward_fn(_meta, traj):
            return 1.0 if (traj.completion_ids and traj.completion_ids[0] % 2 == 0) else -1.0

        rl_cfg = rl_mod.RLConfig(
            algo="dr_grpo",
            adapter_type="cvec",
            cvec_layers="1-3",
            steps=2,
            prompts_per_step=2,
            group_size=4,
            rollout_batch_size=4,
            max_completion_tokens=4,
            overlong_handling="keep",
            kl_beta=0.05,
            learning_rate=5e-2,
            grad_checkpoint=True,
            apply_chat_template=False,
            seed=7,
        )
        res = rl_mod.train_rl_model(
            model,
            tok,
            cfg,
            prompts=prompts,
            reward_fn=reward_fn,
            config=rl_cfg,
            out_path=str(out_cv),
            base_arch="qwen3",
        )
    else:
        pairs = [
            {"prompt": "hello world", "chosen": "yes ok", "rejected": "no bad"},
            {"prompt": "foo bar", "chosen": "good one", "rejected": "bad two"},
        ]
        rl_cfg = rl_mod.RLConfig(
            algo=algo,
            adapter_type="cvec",
            cvec_layers="1-3",
            steps=3,
            prompts_per_step=2,
            learning_rate=5e-2,
            grad_checkpoint=True,
            apply_chat_template=False,
            seed=7,
        )
        res = rl_mod.train_rl_model(
            model,
            tok,
            cfg,
            dpo_pairs=pairs,
            config=rl_cfg,
            out_path=str(out_cv),
            base_arch="qwen3",
        )

    assert res["n_modules"] == 3
    assert out_cv.is_file()
    info = inspect_control_vector(str(out_cv))
    assert info["model_hint"] == "qwen3"
    assert info["layer_count"] == 3
    assert [row["layer"] for row in info["layers"]] == [1, 2, 3]
    # Vectors actually moved from zero.
    assert any(row["norm"] > 1e-4 for row in info["layers"])

    # Exact logit parity between trained model and reloaded controlvector GGUF.
    probe = mx.array([[4, 5, 6, 7, 8]], dtype=mx.int32)
    model.eval()
    trained_logits = model(probe)
    mx.eval(trained_logits)

    fresh, fresh_cfg = _build_qwen3_tiny(seed=11)
    apply_gguf_control_vectors(
        fresh, fresh_cfg, [(str(out_cv), 1.0)], base_arch="qwen3", mode="static"
    )
    try:
        reloaded_logits = fresh(probe)
        mx.eval(reloaded_logits)
        np.testing.assert_allclose(
            np.asarray(reloaded_logits.astype(mx.float32)),
            np.asarray(trained_logits.astype(mx.float32)),
            atol=1e-5,
            rtol=1e-5,
        )
    finally:
        remove_control_vectors(fresh)
        remove_control_vectors(model)


@f32_exact
def test_cvec_checkpoint_resume_matches_uninterrupted(tmp_path: Path):
    """Resuming a cvec DPO run from checkpoint matches an uninterrupted run."""
    tok = _TinyTokenizer()
    pairs = [
        {"prompt": "hello world", "chosen": "yes ok", "rejected": "no bad"},
        {"prompt": "foo bar", "chosen": "good one", "rejected": "bad two"},
    ]

    # Full 4-step run.
    m_full, cfg_full = _build_qwen3_tiny(seed=21)
    out_full = tmp_path / "full.cvec.gguf"
    rl_mod.train_rl_model(
        m_full,
        tok,
        cfg_full,
        dpo_pairs=pairs,
        config=rl_mod.RLConfig(
            algo="dpo",
            adapter_type="cvec",
            cvec_layers="1-3",
            steps=4,
            prompts_per_step=2,
            learning_rate=2e-2,
            apply_chat_template=False,
            seed=3,
        ),
        out_path=str(out_full),
        base_arch="qwen3",
    )
    full_vecs = extract_cvec_layers(m_full)
    remove_control_vectors(m_full)

    # Split: 2 steps (stopped early after step 1), then resume to 4.
    ckpt_dir = tmp_path / "ckpt"
    m_part1, cfg_p1 = _build_qwen3_tiny(seed=21)
    calls = {"n": 0}

    def stop_after_two() -> bool:
        calls["n"] += 1
        # Checked at loop top (step 0, 1) and in _finish_step (after step 0, 1).
        return calls["n"] >= 4

    rl_mod.train_rl_model(
        m_part1,
        tok,
        cfg_p1,
        dpo_pairs=pairs,
        config=rl_mod.RLConfig(
            algo="dpo",
            adapter_type="cvec",
            cvec_layers="1-3",
            steps=4,
            prompts_per_step=2,
            learning_rate=2e-2,
            ckpt_dir=str(ckpt_dir),
            save_every=2,
            apply_chat_template=False,
            seed=3,
        ),
        should_stop=stop_after_two,
        base_arch="qwen3",
    )
    remove_control_vectors(m_part1)

    m_part2, cfg_p2 = _build_qwen3_tiny(seed=21)
    out_res = tmp_path / "resumed.cvec.gguf"
    rl_mod.train_rl_model(
        m_part2,
        tok,
        cfg_p2,
        dpo_pairs=pairs,
        config=rl_mod.RLConfig(
            algo="dpo",
            adapter_type="cvec",
            cvec_layers="1-3",
            steps=4,
            prompts_per_step=2,
            learning_rate=2e-2,
            ckpt_dir=str(ckpt_dir),
            save_every=2,
            resume=True,
            apply_chat_template=False,
            seed=3,
        ),
        out_path=str(out_res),
        base_arch="qwen3",
    )
    res_vecs = extract_cvec_layers(m_part2)
    remove_control_vectors(m_part2)

    assert sorted(full_vecs) == sorted(res_vecs) == [1, 2, 3]
    for k in (1, 2, 3):
        np.testing.assert_allclose(
            np.asarray(res_vecs[k]), np.asarray(full_vecs[k]), atol=1e-5, rtol=1e-5
        )


def test_cvec_config_refusals_fingerprint_cli_and_preload_fail_fast(
    tmp_path: Path, monkeypatch
):
    """All LoRA/VeRA/TinyLoRA-only flags are refused with --adapter-type cvec,
    rl_fingerprint records clean cvec fields, and train_rl refuses unsupported
    architectures before starting RewardWorker or loading the model."""
    dummy_sft = tmp_path / "sft.gguf"
    dummy_sft.write_bytes(b"GGUF")

    # Default cvec learning rates by algorithm (conservative 1e-5 across all).
    assert rl_ckpt.effective_learning_rate(
        rl_mod.RLConfig(algo="dr_grpo", adapter_type="cvec")
    ) == 1e-5
    assert rl_ckpt.effective_learning_rate(
        rl_mod.RLConfig(algo="dpo", adapter_type="cvec")
    ) == 1e-5
    assert rl_ckpt.effective_learning_rate(
        rl_mod.RLConfig(algo="simpo", adapter_type="cvec")
    ) == 1e-5

    # Valid default cvec config passes validation.
    rl_mod.validate_rl_config(rl_mod.RLConfig(adapter_type="cvec"))
    rl_mod.validate_rl_config(
        rl_mod.RLConfig(adapter_type="cvec", cvec_layers="1-4,8")
    )

    # Every incompatible flag is refused.
    refused_kwargs = [
        {"init_adapter": str(dummy_sft)},
        {"init_adapter": str(dummy_sft), "stack_init_adapter": True},
        {"init_adapter": str(dummy_sft), "stack_init_adapter": True, "export_delta_only": True},
        {"rescale_init_scale": True},
        {"expert_lora": True},
        {"expert_lora": True, "expert_rank": 4},
        {"rank": 8},
        {"lora_alpha": 16.0},
        {"scale": 2.0},
        {"rslora": True},
        {"lora_plus_ratio": 4.0},
        {"num_layers": 4},
        {"keys": ("self_attn.q_proj",)},
        {"keys": None},
        {"vera_d_init": 0.2},
        {"tinylora_u": 2},
        {"tinylora_tie": 0},
        {"cvec_layers": "0-2"},
        {"cvec_layers": ""},
    ]
    for kw in refused_kwargs:
        with pytest.raises(ValueError):
            rl_mod.validate_rl_config(rl_mod.RLConfig(adapter_type="cvec", **kw))

    # Standalone incompatible flags name --adapter-type cvec directly.
    for kw in (
        {"expert_rank": 4},
        {"stack_init_adapter": True},
        {"export_delta_only": True},
    ):
        with pytest.raises(ValueError, match="--adapter-type cvec"):
            rl_mod.validate_rl_config(rl_mod.RLConfig(adapter_type="cvec", **kw))

    # --cvec-layers refused on non-cvec adapter types.
    for other in ("lora", "vera", "tinylora"):
        with pytest.raises(ValueError, match="--cvec-layers"):
            rl_mod.validate_rl_config(
                rl_mod.RLConfig(adapter_type=other, cvec_layers="1-3")
            )

    # Fingerprint shape for cvec.
    fp_all = rl_ckpt.rl_fingerprint(
        rl_mod.RLConfig(adapter_type="cvec"),
        lora_mult=1.0,
        model_ident={"arch": "qwen3"},
        prompts_hash="abc",
    )
    assert fp_all["adapter_type"] == "cvec"
    assert fp_all["rank"] is None
    assert fp_all["keys"] is None
    assert fp_all["num_layers"] is None
    assert fp_all["lora_scale"] == 1.0
    assert fp_all["cvec_layers"] is None

    fp_sub = rl_ckpt.rl_fingerprint(
        rl_mod.RLConfig(adapter_type="cvec", cvec_layers="2-4"),
        lora_mult=1.0,
        model_ident={"arch": "qwen3"},
        prompts_hash="abc",
    )
    assert fp_sub["cvec_layers"] == "2-4"
    assert fp_sub != fp_all

    # Huge range syntax must validate without expanding range() / OOMing.
    rl_mod.validate_rl_config(
        rl_mod.RLConfig(adapter_type="cvec", cvec_layers="1-999999999")
    )

    # CLI refuses explicit --keys even when equal to LORA_KEYS.
    prompts_file = tmp_path / "p.jsonl"
    prompts_file.write_text('{"prompt": "hi"}\n')
    rc_keys = rl_cli.cmd_rl([
        str(dummy_sft),
        "--prompts", str(prompts_file),
        "--reward-cmd", "python -c pass",
        "--adapter-type", "cvec",
        "--keys", ",".join(LORA_KEYS),
        "--adapter-out", str(tmp_path / "out.gguf"),
        "--no-ckpt",
    ])
    assert rc_keys == 2

    # train_rl fails fast on kimi-k3 (inference-only) BEFORE starting
    # RewardWorker or calling load_model.
    import gguf

    kimi_gguf = tmp_path / "kimi.gguf"
    w = gguf.GGUFWriter(str(kimi_gguf), "kimi-k3", use_temp_file=False)
    w.add_uint32("kimi-k3.block_count", 4)
    w.add_uint32("kimi-k3.embedding_length", 16)
    w.add_tensor("token_embd.weight", np.zeros((16, 16), dtype=np.float32))
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()

    started = {"worker": False, "loader": False}

    def _no_worker(*_a, **_kw):
        started["worker"] = True
        raise AssertionError("RewardWorker should not start before arch check")

    def _no_load(*_a, **_kw):
        started["loader"] = True
        raise AssertionError("load_model should not run before arch check")

    monkeypatch.setattr(rl_mod, "RewardWorker", _no_worker)
    import gmlx.load.loader as loader_mod

    monkeypatch.setattr(loader_mod, "load_model", _no_load)
    with pytest.raises(ValueError, match="kimi-k3"):
        rl_mod.train_rl(
            str(kimi_gguf),
            prompts=[{"prompt": "hi"}],
            out_path=str(tmp_path / "out_kimi.gguf"),
            config=rl_mod.RLConfig(
                adapter_type="cvec",
                reward_cmd="python -c pass",
                ckpt_dir=None,
            ),
        )
    assert started == {"worker": False, "loader": False}

    # Also fail fast when --cvec-layers exceeds GGUF block_count - nextn
    # (5 blocks minus 1 nextn layer leaves only steerable blocks 1..3).
    q3_gguf = tmp_path / "q3.gguf"
    w2 = gguf.GGUFWriter(str(q3_gguf), "qwen3", use_temp_file=False)
    w2.add_uint32("qwen3.block_count", 5)
    w2.add_uint32("qwen3.nextn_predict_layers", 1)
    w2.add_uint32("qwen3.embedding_length", 16)
    w2.add_tensor("token_embd.weight", np.zeros((16, 16), dtype=np.float32))
    w2.write_header_to_file()
    w2.write_kv_data_to_file()
    w2.write_tensors_to_file()
    w2.close()

    with pytest.raises(ValueError, match="exceeds last steerable block 3"):
        rl_mod.train_rl(
            str(q3_gguf),
            prompts=[{"prompt": "hi"}],
            out_path=str(tmp_path / "out_q3.gguf"),
            config=rl_mod.RLConfig(
                adapter_type="cvec",
                cvec_layers="1-4",
                reward_cmd="python -c pass",
                ckpt_dir=None,
            ),
        )
    assert started == {"worker": False, "loader": False}


def test_cvec_cli_happy_path_and_prepare_lora_false(
    tmp_path: Path, monkeypatch, capsys
):
    """Verify cmd_rl parses --adapter-type cvec --cvec-layers and logs control
    vector output cleanly, and prepare_lora=False checks mode == 'train'."""
    dummy_model = tmp_path / "m.gguf"
    dummy_model.write_bytes(b"GGUF")
    pairs_file = tmp_path / "pairs.jsonl"
    pairs_file.write_text('{"prompt": "hi", "chosen": "a", "rejected": "b"}\n')
    out_cv = tmp_path / "out.cvec.gguf"

    seen: dict = {}

    def _fake_train_rl(model_path, *, config, out_path, **_kw):
        seen["adapter_type"] = config.adapter_type
        seen["cvec_layers"] = config.cvec_layers
        return out_path, 4

    monkeypatch.setattr(rl_cli, "train_rl", _fake_train_rl)
    rc = rl_cli.cmd_rl([
        str(dummy_model),
        "--algo", "dpo",
        "--dpo-data", str(pairs_file),
        "--adapter-type", "cvec",
        "--cvec-layers", "2-5",
        "--adapter-out", str(out_cv),
        "--no-ckpt",
    ])
    assert rc == 0
    assert seen == {"adapter_type": "cvec", "cvec_layers": "2-5"}
    stdout = capsys.readouterr().out
    assert "wrote 4-layer control vector ->" in stdout

    # prepare_lora=False refuses when prepare_cvec_student was not called.
    model, cfg = _build_qwen3_tiny(seed=31)
    tok = _TinyTokenizer()
    pairs = [{"prompt": "hi", "chosen": "yes", "rejected": "no"}]
    with pytest.raises(ValueError, match="prepare_cvec_student"):
        rl_mod.train_rl_model(
            model,
            tok,
            cfg,
            dpo_pairs=pairs,
            config=rl_mod.RLConfig(
                algo="dpo",
                adapter_type="cvec",
                steps=1,
                prompts_per_step=1,
                apply_chat_template=False,
            ),
            prepare_lora=False,
            base_arch="qwen3",
        )

    # prepare_lora=False verifies cvec_layers matches installed layers, and
    # succeeds when aligned.
    prepare_cvec_student(model, base_arch="qwen3", config=cfg, cvec_layers="1-2")
    try:
        with pytest.raises(ValueError, match="does not match installed trainable layers"):
            rl_mod.train_rl_model(
                model,
                tok,
                cfg,
                dpo_pairs=pairs,
                config=rl_mod.RLConfig(
                    algo="dpo",
                    adapter_type="cvec",
                    cvec_layers="2-3",
                    steps=1,
                    prompts_per_step=1,
                    apply_chat_template=False,
                ),
                prepare_lora=False,
                base_arch="qwen3",
            )
        res = rl_mod.train_rl_model(
            model,
            tok,
            cfg,
            dpo_pairs=pairs,
            config=rl_mod.RLConfig(
                algo="dpo",
                adapter_type="cvec",
                cvec_layers="1-2",
                steps=1,
                prompts_per_step=1,
                apply_chat_template=False,
            ),
            out_path=str(tmp_path / "prepped.cvec.gguf"),
            prepare_lora=False,
            base_arch="qwen3",
        )
        assert res["n_modules"] == 2
        assert (tmp_path / "prepped.cvec.gguf").is_file()
    finally:
        remove_control_vectors(model)
