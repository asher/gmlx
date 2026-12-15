"""A training step through attention with sinks on the GPU. mlx 0.32.5
picks its fused GPU backward of scaled_dot_product_attention by dtype
alone when no gradient of the sinks is asked for, as with frozen base
weights, and that backward raises on sinks. The training scope sends calls
with sinks to the unfused ops. The gradients match the stock step on the
CPU, where mlx takes its unfused path."""
from __future__ import annotations

import os

import mlx.core as mx
import mlx.nn as nn
import numpy as np
import pytest
from mlx.utils import tree_flatten

from gmlx.tune.attention import install_training_attention
from gmlx.tune.indices import install_index_stop_gradient

pytestmark = pytest.mark.skipif(
    os.environ.get("KQUANT_FORCE_CPU") == "1" or not mx.metal.is_available()
    or mx.default_device() != mx.gpu, reason="the fused backward runs on the GPU only")


def _tiny_gpt_oss():
    from gmlx._vendor.mlx_lm.models import gpt_oss

    args = gpt_oss.ModelArgs(
        num_hidden_layers=2, num_local_experts=4, num_experts_per_tok=2,
        vocab_size=64, hidden_size=64, intermediate_size=64, head_dim=64,
        num_attention_heads=4, num_key_value_heads=2, sliding_window=4,
        layer_types=["sliding_attention", "full_attention"])
    mx.random.seed(0)
    model = gpt_oss.Model(args)
    r = np.random.default_rng(0)
    for layer in model.model.layers:
        layer.self_attn.sinks = mx.array(r.standard_normal(4).astype(np.float32))
    mx.eval(model.parameters())
    return model


def _loss(model, ids):
    logits = model(ids[:, :-1])
    return nn.losses.cross_entropy(logits, ids[:, 1:]).mean()


def test_a_gpt_oss_step_with_frozen_sinks_trains_and_matches_the_cpu():
    model = _tiny_gpt_oss()
    # Base weights stay as they are in an adapter run; the sinks are base.
    model.freeze(keys=["sinks"])
    ids = mx.array(np.random.default_rng(1).integers(0, 64, (2, 13)))
    step = nn.value_and_grad(model, _loss)
    model.train()
    # The router's top-k ids carry no gradient, as in a training run.
    detach = install_index_stop_gradient()
    try:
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
    finally:
        detach()
    # The GPU runs float32 matmuls at TF32 by default: the gradients measured
    # 4.8e-3 of their max off the CPU step (1.3e-6 with MLX_ENABLE_TF32=0).
    tol = 2e-2
    assert abs(loss.item() - ref_loss.item()) < tol * abs(ref_loss.item())
    ref = dict(tree_flatten(ref))
    names = [n for n, _ in tree_flatten(grads)]
    assert names and not any(n.endswith("sinks") for n in names)
    for name, g in tree_flatten(grads):
        a, b = np.array(g), np.array(ref[name])
        assert np.allclose(a, b, atol=tol * max(np.abs(b).max(), 1e-6)), name
