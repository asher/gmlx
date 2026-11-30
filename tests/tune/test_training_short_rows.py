"""A training step whose longest row has 8 tokens or fewer, with
GMLX_TRAIN_BLOCKED_ATTN=0, on the GPU. mlx 0.32.5 runs those attention
calls on its vector kernels, which give no log-sum-exp, and its backward
raises, sinks or not. The training scope and the owned qwen3.5 attention
send them to the unfused ops. The gradients match the stock step on the
CPU, where mlx takes its unfused path."""
from __future__ import annotations

import os
from types import SimpleNamespace

import mlx.core as mx
import mlx.nn as nn
import numpy as np
import pytest
from mlx.utils import tree_flatten

from gmlx.tune.attention import install_training_attention

pytestmark = pytest.mark.skipif(
    os.environ.get("KQUANT_FORCE_CPU") == "1" or not mx.metal.is_available()
    or mx.default_device() != mx.gpu, reason="the vector kernels run on the GPU only")

# The GPU runs float32 matmuls at TF32 by default: the gradients measured
# 3.7e-3 to 4.9e-3 of their max off the CPU step (under 2e-6 with
# MLX_ENABLE_TF32=0).
TOL = 2e-2


def _tiny_llama():
    from gmlx._vendor.mlx_lm.models import llama

    args = llama.ModelArgs(
        model_type="llama", hidden_size=256, num_hidden_layers=2,
        intermediate_size=128, num_attention_heads=4, num_key_value_heads=2,
        rms_norm_eps=1e-5, vocab_size=64)
    mx.random.seed(0)
    model = llama.Model(args)
    mx.eval(model.parameters())
    return model


def _tiny_qwen35():
    """A qwen3.5 text model of full attention layers only (head dim 64), on
    the stock attention class."""
    from gmlx._vendor.mlx_vlm.models.qwen3_5.config import TextConfig
    from gmlx.models.qwen35.language import LanguageModel

    cfg = TextConfig(
        model_type="qwen3_5", hidden_size=256, intermediate_size=128,
        linear_num_value_heads=4, linear_num_key_heads=2, linear_key_head_dim=32,
        linear_value_head_dim=32, linear_conv_kernel_dim=4, num_hidden_layers=2,
        num_attention_heads=4, rms_norm_eps=1e-6, vocab_size=64,
        num_key_value_heads=2, max_position_embeddings=4096,
        tie_word_embeddings=True, head_dim=64,
        rope_parameters={"type": "default", "mrope_section": [2, 1, 1],
                         "rope_theta": 100000, "partial_rotary_factor": 0.25},
        full_attention_interval=1)
    top = SimpleNamespace(vision_config=SimpleNamespace(spatial_merge_size=2),
                          image_token_id=60, video_token_id=61,
                          vision_start_token_id=62)
    mx.random.seed(0)
    model = LanguageModel(cfg, top)
    mx.eval(model.parameters())
    return model


def _logits(out):
    return getattr(out, "logits", out)


def _loss(model, ids):
    logits = _logits(model(ids[:, :-1]))
    return nn.losses.cross_entropy(logits, ids[:, 1:]).mean()


def _matches(loss, grads, ref_loss, ref):
    assert abs(loss.item() - ref_loss.item()) < TOL * abs(ref_loss.item())
    ref = dict(tree_flatten(ref))
    names = [n for n, _ in tree_flatten(grads)]
    assert names and names == list(ref)
    for name, g in tree_flatten(grads):
        a, b = np.array(g), np.array(ref[name])
        assert np.abs(b).max() > 0, name
        assert np.allclose(a, b, atol=TOL * np.abs(b).max()), name


@pytest.mark.parametrize("tokens", [3, 8])
def test_a_short_step_through_the_scope_trains_and_matches_the_cpu(tokens, monkeypatch):
    monkeypatch.setenv("GMLX_TRAIN_BLOCKED_ATTN", "0")
    model = _tiny_llama()
    ids = mx.array(np.random.default_rng(1).integers(0, 64, (2, tokens + 1)))
    step = nn.value_and_grad(model, _loss)
    model.train()
    with mx.stream(mx.cpu):
        ref_loss, ref = step(model, ids)
        mx.eval(ref_loss, ref)
    restore = install_training_attention(model)
    try:
        assert restore.count >= 1
        loss, grads = step(model, ids)
        mx.eval(loss, grads)
    finally:
        restore()
    _matches(loss, grads, ref_loss, ref)


@pytest.mark.parametrize("tokens", [3, 8])
def test_a_short_owned_qwen35_step_trains_and_matches_the_cpu(tokens, monkeypatch):
    from gmlx.models.qwen35.attn import rebind_attn

    monkeypatch.setenv("GMLX_TRAIN_BLOCKED_ATTN", "0")
    model = _tiny_qwen35()
    ids = mx.array(np.random.default_rng(2).integers(0, 60, (2, tokens + 1)))
    step = nn.value_and_grad(model, _loss)
    model.train()
    # The stock step: the stock attention class on the CPU.
    with mx.stream(mx.cpu):
        ref_loss, ref = step(model, ids)
        mx.eval(ref_loss, ref)
    # The same weights on the owned attention class, which does not go
    # through the training scope's helper.
    assert rebind_attn(model) == 2
    loss, grads = step(model, ids)
    mx.eval(loss, grads)
    _matches(loss, grads, ref_loss, ref)
