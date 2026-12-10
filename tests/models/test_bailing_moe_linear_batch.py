"""Bailing linear (both copies): a decode batch against each row alone.

The model reads the attention layer's offset once and hands it to every
layer, and the linear layers rotate at it. Each row prefills alone, the
caches merge into the decode batch, and the same forced tokens go into
each row alone and into the batch. CPU, float32."""

import importlib

import mlx.core as mx
import mlx.nn as nn
import pytest

from gmlx._vendor.mlx_lm.generate import _merge_caches

_CFG = dict(
    model_type="bailing_moe_linear", hidden_size=32, intermediate_size=48,
    max_position_embeddings=512, moe_intermediate_size=16, num_experts=4,
    num_shared_experts=1, norm_topk_prob=True, num_attention_heads=4,
    num_experts_per_tok=2, num_hidden_layers=4, num_key_value_heads=2,
    rms_norm_eps=1e-6, rope_theta=10000.0, vocab_size=64,
    first_k_dense_replace=1, layer_group_size=2, group_norm_size=1,
)


def _lm(copy):
    if copy == "gmlx._vendor.mlx_lm":
        mod = importlib.import_module(
            "gmlx._vendor.mlx_lm.models.bailing_moe_linear")
        m = mod.Model(mod.ModelArgs.from_dict(_CFG))
    else:
        mod = importlib.import_module(
            "gmlx._vendor.mlx_vlm.models.bailing_moe_linear.language")
        cfg = importlib.import_module(
            "gmlx._vendor.mlx_vlm.models.bailing_moe_linear.config")
        m = mod.LanguageModel(cfg.ModelConfig.from_dict(_CFG))
    mx.random.seed(0)
    m.update(nn.utils.tree_unflatten([
        (k, mx.random.normal(v.shape) * 0.2)
        for k, v in nn.utils.tree_flatten(m.parameters())]))
    mx.eval(m.parameters())
    return m


def _logits(m, ids, cache):
    out = m(mx.array(ids), cache=cache)
    return getattr(out, "logits", out)[:, -1].astype(mx.float32)


@pytest.fixture(autouse=True)
def _cpu():
    prev = mx.default_device()
    mx.set_default_device(mx.cpu)
    yield
    mx.set_default_device(prev)


@pytest.mark.parametrize("copy", ["gmlx._vendor.mlx_lm", "gmlx._vendor.mlx_vlm"])
def test_a_batched_row_decodes_as_it_does_alone(copy):
    m = _lm(copy)
    prompts = [[(7 * i + 3) % 61 + 1 for i in range(11)],
               [(5 * i + 2) % 61 + 1 for i in range(6)]]
    forced = [[4, 9, 13], [21, 8, 30]]

    def prefill(p):
        cache = m.make_cache()
        _logits(m, [p], cache)
        return cache

    alone = []
    for p, f in zip(prompts, forced):
        cache = prefill(p)
        alone.append([_logits(m, [[t]], cache)[0] for t in f])
    batch = _merge_caches([prefill(p) for p in prompts])
    for step, toks in enumerate(zip(*forced)):
        got = _logits(m, [[t] for t in toks], batch)
        for row in range(2):
            gap = float(mx.abs(got[row] - alone[row][step]).max())
            assert gap < 1e-4, (row, step, gap)
