"""Tests for TrainingSession, checkpoint gaps, switch-leaf filter, and KV policy."""

from __future__ import annotations

from gmlx.memory import policy as _mp
import os
from types import SimpleNamespace

import cb_fake
import mlx.core as mx
import mlx.nn as nn
import numpy as np
import pytest
from mlx.utils import tree_flatten

from gmlx._vendor.mlx_lm.models import llama
from gmlx._vendor.mlx_lm.models.switch_layers import SwitchLinear
from gmlx._vendor.mlx_lm.tuner.lora import LoRALinear
from gmlx.cache import kv_cache as kvc
from gmlx.models import kq_levers
from gmlx.serve import cb_phase
from gmlx.serve.kv_policy import _config_head_dim
from gmlx.tune import checkpoint as ckpt_mod
from gmlx.tune import indices as idx_mod
from gmlx.tune import lora as lora_mod
from gmlx.tune import session as sess_mod
from gmlx.tune.session import TrainingSession, resolve_rollout_kv_policy

_GPU = (
    os.environ.get("KQUANT_FORCE_CPU") != "1"
    and mx.metal.is_available()
    and mx.default_device() == mx.gpu
)


def _tiny_llama(layers=2, hidden=32, head_dim=None, tie_word_embeddings=True):
    args = llama.ModelArgs(
        model_type="llama",
        hidden_size=hidden,
        num_hidden_layers=layers,
        intermediate_size=hidden * 2,
        num_attention_heads=4,
        num_key_value_heads=2,
        rms_norm_eps=1e-5,
        vocab_size=64,
        head_dim=head_dim,
        tie_word_embeddings=tie_word_embeddings,
    )
    mx.random.seed(0)
    model = llama.Model(args)
    mx.eval(model.parameters())
    return model


def test_direct_checkpoint_refusals_on_excluded_architectures():
    from gmlx.models.deepseek_v41 import model as ds41
    from gmlx.models.hy_v4 import model as hy4
    from gmlx.models.hy_v4_flash import model as hy4f
    from gmlx.models.inkling2 import model as ink2
    from gmlx.models.nemochonk import model as nchk

    assert getattr(ink2.Layer, "_gmlx_checkpoint_refusal", None)
    assert getattr(hy4.HyV4DecoderLayer, "_gmlx_checkpoint_refusal", None)
    assert getattr(hy4f.HyV4FlashDecoderLayer, "_gmlx_checkpoint_refusal", None)
    assert getattr(nchk.NemochonkBlock, "_gmlx_checkpoint_refusal", None)
    assert any(
        getattr(v, "_gmlx_checkpoint_refusal", None)
        for v in vars(ds41).values()
        if isinstance(v, type)
    )


def test_unconditional_checkpoint_refusal_leaks_nothing(monkeypatch):
    fake = cb_fake.install(monkeypatch, cb_phase)
    model = _tiny_llama()
    monkeypatch.setattr(
        llama.TransformerBlock,
        "_gmlx_checkpoint_refusal",
        "shared bank",
        raising=False,
    )
    orig_attn = llama.Attention.__call__
    with pytest.raises(ValueError, match="grad_checkpoint=False"):
        with TrainingSession(model, grad_checkpoint=False):
            pass
    assert llama.Attention.__call__ is orig_attn
    assert fake.writes == []


def test_checkpointed_then_uncheckpointed_session_keeps_ckpt_off(monkeypatch):
    cb_fake.install(monkeypatch, cb_phase)
    model = _tiny_llama()
    for cls in {type(layer) for layer in ckpt_mod.layer_list(model)}:
        monkeypatch.setattr(cls, "__call__", cls.__call__)
    lora_mod.prepare_lora_student(model, rank=2, scale=1.0, keys=lora_mod.LORA_KEYS)
    with TrainingSession(model, grad_checkpoint=True) as s1:
        assert all(not getattr(layer, "_gmlx_ckpt", False) for layer in model.layers)
        with s1.train_step():
            with s1.grad_checkpoint_enabled():
                assert all(layer._gmlx_ckpt for layer in model.layers)
            assert all(not layer._gmlx_ckpt for layer in model.layers)

    with TrainingSession(model, grad_checkpoint=False) as s2:
        assert all(not layer._gmlx_ckpt for layer in model.layers)
        with s2.train_step():
            with s2.grad_checkpoint_enabled():
                assert all(not layer._gmlx_ckpt for layer in model.layers)


def test_cb_phase_limits_attention_indices_and_gemm_restore(monkeypatch):
    fake = cb_fake.install(monkeypatch, cb_phase)
    monkeypatch.setattr(cb_phase, "_live", lambda: True)
    model = _tiny_llama()
    orig_attn = llama.Attention.__call__
    orig_argmax = mx.argmax
    orig_gemm = os.environ.get("KQ_SWITCH_GEMM_MIN_ROWS")

    calls = []
    if _GPU:
        prev_w = mx.set_wired_limit(0)
        mx.set_wired_limit(prev_w)
        prev_c = mx.set_cache_limit(123456789)
        orig_set_wired = mx.set_wired_limit
        orig_set_cache = mx.set_cache_limit

        def spy_wired(v):
            calls.append(("wired", v))
            return orig_set_wired(v)

        def spy_cache(v):
            calls.append(("cache", v))
            return orig_set_cache(v)

        monkeypatch.setattr(mx, "set_wired_limit", spy_wired)
        monkeypatch.setattr(mx, "set_cache_limit", spy_cache)

    try:
        with TrainingSession(model, grad_checkpoint=False, cache_limit_gb=0.5) as sess:
            with sess.rollout():
                assert mx.argmax is orig_argmax
                assert os.environ.get("KQ_SWITCH_GEMM_MIN_ROWS") == orig_gemm
            assert fake.log[-1][0] == "thread"
            assert fake.log[-1][1] == cb_phase.FINE

            with sess.train_step():
                assert getattr(mx.argmax, "_gmlx_index_stop_gradient", False)
                assert os.environ.get("KQ_SWITCH_GEMM_MIN_ROWS") == "0"
            assert mx.argmax is orig_argmax
            assert os.environ.get("KQ_SWITCH_GEMM_MIN_ROWS") == orig_gemm
        session_calls = list(calls)
    finally:
        if _GPU:
            mx.set_cache_limit(prev_c)

    assert llama.Attention.__call__ is orig_attn
    assert not any(
        getattr(getattr(mx, n), "_gmlx_index_stop_gradient", False)
        for n in idx_mod._NAMES
    )
    assert os.environ.get("KQ_SWITCH_GEMM_MIN_ROWS") == orig_gemm
    assert ("clear", None) in fake.log
    if _GPU:
        cache_calls = [v for k, v in session_calls if k == "cache"]
        wired_calls = [v for k, v in session_calls if k == "wired"]
        assert cache_calls and cache_calls[-1] == 123456789
        assert wired_calls and wired_calls[-1] == prev_w


def test_standalone_memory_none_guard_and_own_wired_credit(monkeypatch):
    from gmlx.memory import ceiling as mem_ceiling

    model = _tiny_llama()
    sess = TrainingSession(model, grad_checkpoint=False)
    monkeypatch.setattr(mem_ceiling, "_OUTSIDE_WIRED", None)
    assert sess._resolve_standalone_memory(None, 1000, 0) == (0.0, None)
    assert sess._resolve_standalone_memory(1000, None, 0) == (0.0, None)
    assert sess._resolve_standalone_memory(500, 1500, 0) == (500.0, 1500.0)
    monkeypatch.setattr(mem_ceiling, "own_wired_bytes", lambda: 200.0)
    assert sess._resolve_standalone_memory(500, 1500, 1024) == (300.0, 1700.0)


def test_unwrapped_mlx_lm_config_and_kv_costs():
    model = _tiny_llama()
    assert getattr(model, "config", None) is None
    assert _config_head_dim(model) == 8
    costs = _mp.scoring_kv_costs(model)
    assert costs is not None and len(costs) == 2


def test_unified_kv_policy_drops_and_errors(monkeypatch):
    model = _tiny_llama(hidden=256)  # head_dim = 64
    monkeypatch.setattr(sess_mod, "attention_kv_decline", lambda _m: "no qkv quant")
    eff, pol, costs = resolve_rollout_kv_policy(model, 8)
    assert eff is None and pol is not None and pol.verdict == "dropped"
    assert costs is not None

    monkeypatch.setattr(sess_mod, "attention_kv_decline", lambda _m: None)
    monkeypatch.setattr(sess_mod, "model_has_pools", lambda _m: True)
    eff, pol, costs = resolve_rollout_kv_policy(model, 8)
    assert eff is None and pol is not None and pol.verdict == "dropped"
    assert costs is not None

    monkeypatch.setattr(sess_mod, "model_has_pools", lambda _m: False)
    rot_stack = [kvc.CacheList(kvc.KVCache(), kvc.RotatingKVCache(max_size=64, keep=4))]
    monkeypatch.setattr(sess_mod, "_probe_stack", lambda _m: rot_stack)
    eff, pol, costs = resolve_rollout_kv_policy(model, 8)
    assert eff is None and pol is not None and pol.verdict == "dropped"
    assert costs is not None

    from gmlx.models.deepseek_v4.cache import DS4PoolingCache
    from gmlx.models.nemochonk.cache import NemochonkAttnCache

    monkeypatch.setattr(sess_mod, "_probe_stack", lambda _m: [NemochonkAttnCache()])
    eff, pol, costs = resolve_rollout_kv_policy(model, 8)
    assert eff is None and pol is not None and pol.verdict == "dropped"
    assert costs is not None

    # Direct DS4PoolingCache exercising real model_has_pools(model)
    pool_model = SimpleNamespace(
        args=SimpleNamespace(
            model_type="deepseek_v4",
            hidden_size=256,
            num_hidden_layers=1,
            num_attention_heads=4,
            num_key_value_heads=4,
            head_dim=64,
        ),
        make_cache=lambda: [DS4PoolingCache(ratio=4)],
    )
    from gmlx.cache.apc_pooling import model_has_pools as _real_has_pools
    monkeypatch.setattr(sess_mod, "model_has_pools", _real_has_pools)
    monkeypatch.setattr(sess_mod, "_probe_stack", lambda m: m.make_cache())
    eff, pol, costs = resolve_rollout_kv_policy(pool_model, 8)
    assert eff is None and pol is not None and pol.verdict == "dropped"

    # head_dim % 64 != 0 -> error refused
    bad_hd = _tiny_llama(hidden=32)  # head_dim = 8
    monkeypatch.setattr(sess_mod, "_probe_stack", lambda _m: [kvc.KVCache()])
    with pytest.raises(ValueError):
        resolve_rollout_kv_policy(bad_hd, 8)

    # Invalid bit width -> error refused
    with pytest.raises(ValueError):
        resolve_rollout_kv_policy(model, 7)


def test_prepare_lora_prefilters_switch_leaves(monkeypatch):
    from gmlx._vendor.mlx_lm.tuner import lora as vend_lora

    class _MoeBlock(nn.Module):
        def __init__(self):
            super().__init__()
            self.gate_proj = SwitchLinear(8, 8, 4)
            self.down_proj = nn.Linear(8, 8)

    class _DenseBlock(nn.Module):
        def __init__(self):
            super().__init__()
            self.gate_proj = nn.Linear(8, 8)
            self.down_proj = nn.Linear(8, 8)

    class _Layer(nn.Module):
        def __init__(self, mlp):
            super().__init__()
            self.mlp = mlp

    class _MoeModel(nn.Module):
        def __init__(self):
            super().__init__()
            # Layer 0 has dense gate_proj, layer 1 has switch gate_proj:
            # tests mixed dense/MoE filtering on a shared path name.
            self.layers = [_Layer(_DenseBlock()), _Layer(_MoeBlock())]

    def _boom(*_a, **_kw):
        raise AssertionError("LoRASwitchLinear must not be constructed")

    monkeypatch.setattr(vend_lora.LoRASwitchLinear, "from_base", classmethod(_boom))
    mdl = _MoeModel()
    n = lora_mod.prepare_lora_student(mdl, rank=2, scale=1.0, keys=None, expert_lora=False)
    assert n == 3
    assert isinstance(mdl.layers[0].mlp.gate_proj, LoRALinear)
    assert isinstance(mdl.layers[0].mlp.down_proj, LoRALinear)
    assert isinstance(mdl.layers[1].mlp.down_proj, LoRALinear)
    assert isinstance(mdl.layers[1].mlp.gate_proj, SwitchLinear)


def test_lm_head_lora_refused():
    from gmlx._vendor.mlx_lm.tuner.lora import LoRAEmbedding

    model = _tiny_llama(tie_word_embeddings=False)
    model.lm_head = LoRALinear.from_base(model.lm_head, r=2, scale=1.0)
    with pytest.raises(ValueError, match="lm_head"):
        with TrainingSession(model, grad_checkpoint=False):
            pass

    tied = _tiny_llama(tie_word_embeddings=True)
    tied.model.embed_tokens = LoRAEmbedding.from_base(
        tied.model.embed_tokens, r=2, scale=1.0
    )
    with pytest.raises(ValueError, match="lm_head"):
        with TrainingSession(tied, grad_checkpoint=False):
            pass


def test_has_lora_recognizes_training_wrappers():
    class _Wrap(nn.Module):
        def __init__(self):
            super().__init__()
            self.proj = LoRALinear.from_base(nn.Linear(8, 8), r=2, scale=1.0)

    assert kq_levers.has_lora(_Wrap())


@pytest.mark.skipif(not _GPU, reason="K-quant arch audit requires Metal GPU")
def test_cross_arch_checkpoint_audit(monkeypatch):
    from tiny_train_archs import CONFIGS, build

    refusing = {"kimi_k3", "inkling2", "hy_v4", "hy_v4_flash"}
    for name in sorted(CONFIGS):
        model, _cfg, _case = build(name)
        for cls in {type(layer) for layer in ckpt_mod.layer_list(model)}:
            monkeypatch.setattr(cls, "__call__", cls.__call__)
        if name in refusing:
            with pytest.raises(ValueError):
                ckpt_mod.checkpoint_layers(model)
            continue
        lora_mod.prepare_lora_student(model, rank=2, scale=1.0, keys=None)
        with TrainingSession(model, grad_checkpoint=True) as sess:
            ids = mx.array([[1, 2, 3, 4, 5, 6]], dtype=mx.int32)
            with sess.train_step():
                def loss_fn(m):
                    out = getattr(m, "language_model", m)(ids[:, :-1])
                    logits = getattr(out, "logits", out)
                    return nn.losses.cross_entropy(logits, ids[:, 1:]).mean()

                with sess.grad_checkpoint_enabled():
                    loss, grads = nn.value_and_grad(model, loss_fn)(model)
                    mx.eval(loss, grads)
                assert any(
                    float(mx.abs(g).max().item()) > 0
                    for k, g in tree_flatten(grads)
                    if k.endswith(".lora_b")
                ), name


@pytest.mark.skipif(not _GPU, reason="muse_glimmer recorded graph test requires Metal GPU")
def test_muse_glimmer_has_lora_prevents_stale_records():
    from gmlx.models.muse_glimmer import model as mg
    from gmlx.models.muse_glimmer import records as mg_rec
    from gmlx.models.muse_glimmer.mtp import MuseGlimmerSpecLM

    def _build_lm(seed: int):
        mx.random.seed(seed)
        args = mg.ModelArgs(
            model_type="muse_glimmer",
            hidden_size=256,
            num_hidden_layers=4,
            intermediate_size=512,
            num_attention_heads=8,
            num_key_value_heads=2,
            head_dim=64,
            rms_norm_eps=1e-6,
            vocab_size=128,
            max_position_embeddings=256,
            rope_theta=10000.0,
            sliding_window=16,
            layer_types=[
                "sliding_attention",
                "sliding_attention",
                "sliding_attention",
                "full_attention",
            ],
            tie_word_embeddings=False,
            final_logit_softcapping=30.0,
            output_multiplier=1.0,
        )
        lm = MuseGlimmerSpecLM(args)
        lm.set_dtype(mx.bfloat16)
        lm.eval()
        mx.eval(lm.parameters())
        return lm, args

    def _make_batch_cache(args):
        return [
            kvc.BatchRotatingKVCache(args.sliding_window, left_padding=[0] * 8)
            if lt == "sliding_attention"
            else kvc.BatchKVCache(left_padding=[0] * 8)
            for lt in args.layer_types
        ]

    def _run_decode(lm, args):
        cache = _make_batch_cache(args)
        prompt = mx.array([[1, 2, 3, 4]] * 8, dtype=mx.int32)
        out = lm(prompt, cache=cache)
        mx.eval(out.logits)
        last = None
        for tok in (5, 6, 7, 8, 9):
            step_in = mx.full((8, 1), tok, dtype=mx.int32)
            o = lm(step_in, cache=cache)
            mx.eval(o.logits)
            last = o.logits
        return last

    prev_kq = mg._KQ_FUSED_ENV
    prev_rec = mg_rec._ON[0]
    try:
        mg._KQ_FUSED_ENV = True
        mg_rec._ON[0] = True
        mg_rec.invalidate()

        # Control: without LoRA, cached B=8 decode records graphs.
        ctrl, ctrl_args = _build_lm(seed=17)
        rec_ctrl0 = mg_rec.STATS["recorded"]
        _run_decode(ctrl, ctrl_args)
        assert mg_rec.STATS["recorded"] > rec_ctrl0

        # LoRA: cached B=8 decode must not record and must reflect updated lora_b.
        model, args = _build_lm(seed=17)
        lora_mod.prepare_lora_student(model, rank=2, scale=1.0, keys=lora_mod.LORA_KEYS)
        assert kq_levers.has_lora(model)
        model.eval()
        mg_rec.invalidate()
        rec_before = mg_rec.STATS["recorded"]
        out0 = _run_decode(model, args)
        assert mg_rec.STATS["recorded"] == rec_before

        for m in model.modules():
            if isinstance(m, LoRALinear):
                m.lora_b = mx.ones_like(m.lora_b) * 0.25
        mx.eval(model.parameters())
        out1 = _run_decode(model, args)
        assert mg_rec.STATS["recorded"] == rec_before
        assert (
            float(
                mx.abs(out1.astype(mx.float32) - out0.astype(mx.float32)).max().item()
            )
            > 1e-2
        )
    finally:
        mg._KQ_FUSED_ENV = prev_kq
        mg_rec._ON[0] = prev_rec
        mg_rec.invalidate()


def test_install_lora_adapter_invalidates_muse_glimmer_records():
    from gmlx.load import adapter, modules
    from gmlx.models.muse_glimmer import records as mg_rec

    class _OneLinear(nn.Module):
        def __init__(self):
            super().__init__()
            self.proj = nn.Linear(8, 8, bias=False)

    m = _OneLinear()
    plan = adapter.LoraAdapter(
        alpha=2.0,
        arch="muse-glimmer",
        modules={
            "proj": adapter.LoraModule(
                module_path="proj",
                a=mx.zeros((2, 8)),
                b=mx.zeros((8, 2)),
                rank=2,
                scale=1.0,
                transform="passthrough",
            )
        },
    )
    epoch_before = mg_rec._EPOCH[0]
    assert modules.install_lora_adapter(m, plan) == 1
    assert mg_rec._EPOCH[0] == epoch_before + 1


@pytest.mark.skipif(not _GPU, reason="MLX 0.32.5 GPU attention backward guards")
def test_session_train_step_short_rows_and_frozen_sinks(monkeypatch):
    from test_training_short_rows import _tiny_llama as _short_llama
    from test_training_sinks import _tiny_gpt_oss

    monkeypatch.setenv("GMLX_TRAIN_BLOCKED_ATTN", "0")
    sm = _short_llama()
    sids = mx.array([[1, 2, 3, 4, 5]], dtype=mx.int32)
    with TrainingSession(sm, grad_checkpoint=False) as sess:
        with sess.train_step():
            loss, grads = nn.value_and_grad(
                sm, lambda m: nn.losses.cross_entropy(m(sids[:, :-1]), sids[:, 1:]).mean()
            )(sm)
            mx.eval(loss, grads)
            assert np.isfinite(float(loss.item()))

    gm = _tiny_gpt_oss()
    gm.freeze(keys=["sinks"])
    gids = mx.array(np.random.default_rng(1).integers(0, 64, (2, 13)))
    with TrainingSession(gm, grad_checkpoint=False) as sess:
        with sess.train_step():
            loss, grads = nn.value_and_grad(
                gm, lambda m: nn.losses.cross_entropy(m(gids[:, :-1]), gids[:, 1:]).mean()
            )(gm)
            mx.eval(loss, grads)
            assert np.isfinite(float(loss.item()))
