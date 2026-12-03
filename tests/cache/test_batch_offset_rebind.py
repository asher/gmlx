"""A batch cache rebinds its offset and left padding on every change.

A layer holds the step's offset array across its own update: its rope
runs before the update, then an indexer, a pool or the layers after it
read the same array. An add in place moved that array to the next step's
positions, where a single-row cache, whose offset is an int, keeps the
step's. Each model test runs a request alone and on a one-row batch, as
serve runs it."""

from __future__ import annotations

import types

import mlx.core as mx
import mlx.nn as nn
import numpy as np
import pytest
from mlx.utils import tree_flatten

from gmlx._vendor.mlx_vlm.turboquant import BatchTurboQuantKVCache
from gmlx.cache.kv_cache import (
    BatchKVCache,
    BatchQuantizedKVCache,
    BatchRotatingKVCache,
    KVCache,
)


def _kv(rows, n, dim=64):
    return (mx.random.normal((rows, 2, n, dim)),
            mx.random.normal((rows, 2, n, dim)))


_CACHES = [
    pytest.param(lambda: BatchKVCache([2, 0]), id="kv"),
    pytest.param(lambda: BatchRotatingKVCache(4, [2, 0]), id="rotating"),
    pytest.param(lambda: BatchQuantizedKVCache([2, 0], bits=8), id="quantized"),
    pytest.param(lambda: BatchTurboQuantKVCache([2, 0], bits=4),
                 id="turboquant"),
]


@pytest.mark.parametrize("make", _CACHES)
def test_an_update_leaves_the_held_offset_at_the_step(make):
    """A prompt chunk, then decode steps past a rotating cache's window,
    where its in-place path moves the left padding too, then a trim."""
    cache = make()
    steps = [5, 1, 1, 1, 1, 1]
    for n in steps:
        offset, pads = cache.offset, cache.left_padding
        want = offset.tolist(), pads.tolist()
        cache.update_and_fetch(*_kv(2, n))
        assert (offset.tolist(), pads.tolist()) == want
        assert cache.offset.tolist() == [o + n for o in want[0]]
    if cache.is_trimmable():
        offset = cache.offset
        want = offset.tolist()
        cache.trim(1)
        assert offset.tolist() == want


def _random(model, seed=7):
    mx.random.seed(seed)
    params = tree_flatten(model.parameters())
    model.load_weights([(k, mx.random.normal(v.shape, scale=0.5).astype(v.dtype))
                        for k, v in params])
    mx.eval(model.parameters())
    return model


_BAILING = dict(
    model_type="bailing_moe_linear", hidden_size=64, intermediate_size=96,
    max_position_embeddings=512, moe_intermediate_size=32, num_experts=4,
    num_shared_experts=1, norm_topk_prob=True, num_attention_heads=4,
    num_experts_per_tok=2, num_hidden_layers=4, num_key_value_heads=2,
    rms_norm_eps=1e-5, rope_theta=10000.0, vocab_size=97,
    first_k_dense_replace=1, layer_group_size=2, group_norm_size=1,
    head_dim=16,
)


def _bailing_lm():
    from gmlx._vendor.mlx_lm.models import bailing_moe_linear as m

    return _random(m.Model(m.ModelArgs(**_BAILING)))


def _bailing_vlm():
    from gmlx._vendor.mlx_vlm.models.bailing_moe_linear.config import (
        ModelConfig,
    )
    from gmlx._vendor.mlx_vlm.models.bailing_moe_linear.language import (
        LanguageModel,
    )

    return _random(LanguageModel(ModelConfig.from_dict(_BAILING)))


def _logits(out):
    return getattr(out, "logits", out)


@pytest.mark.parametrize("build", [_bailing_lm, _bailing_vlm],
                         ids=["mlx-lm", "mlx-vlm"])
def test_bailing_linear_layers_after_the_attention_take_the_step_position(
        build):
    """The model reads the attention layer's offset once and hands it to
    every layer. The linear attention layers after that layer roped one
    step ahead on a batch, so a served request wrote other text."""
    model = build()
    ids = mx.array([[int(v) for v in
                     np.random.default_rng(1).integers(0, 97, 20)]])

    def decode(lift):
        cache = model.make_cache()
        logits = _logits(model(ids, cache=cache))
        if lift:
            cache = [type(c).merge([c]) for c in cache]
            assert any(isinstance(c, BatchKVCache) for c in cache)
        out = []
        for _ in range(4):
            tok = mx.argmax(logits[:, -1], axis=-1)[:, None]
            logits = _logits(model(tok, cache=cache))
            out.append(logits[0, -1])
        return mx.stack(out)

    alone, served = decode(False), decode(True)
    assert mx.allclose(alone, served, atol=1e-4, rtol=1e-4).item()


def _indexer_selections(indexer, cache, x, qr, steps=4):
    """Sorted top-k key indices of a prompt chunk, then of decode steps."""
    n = x.shape[1] - steps
    causal = mx.tril(mx.ones((n, n), dtype=mx.bool_))
    sel = [indexer(x[:, :n], qr[:, :n], causal, cache)]
    for j in range(n, n + steps):
        sel.append(indexer(x[:, j:j + 1], qr[:, j:j + 1], None, cache))
    return [np.sort(np.array(s), axis=-1).tolist() for s in sel]


def _indexer_inputs(dim, q_rank, n=40):
    mx.random.seed(3)
    return mx.random.normal((1, n, dim)), mx.random.normal((1, n, q_rank))


def test_the_longcat_indexer_forces_the_local_keys_of_the_step():
    """A LongCat-Flash sparse checkpoint with index_local_tokens keeps the
    keys up to each query's position; the window sat one step ahead."""
    from gmlx._vendor.mlx_vlm.models.longcat_flash_sparse.language import (
        Indexer,
    )

    args = types.SimpleNamespace(
        hidden_size=32, index_n_heads=2, index_head_dim=16, index_topk=8,
        index_init_tokens=2, index_local_tokens=6, q_lora_rank=16,
        index_k_norm_type="rms", rms_norm_eps=1e-5, qk_rope_head_dim=16,
        rope_theta=10000.0, indexer_rope_interleave=False,
        max_position_embeddings=512, rope_scaling=None,
    )
    indexer = _random(Indexer(args))
    x, qr = _indexer_inputs(32, 16)
    alone = _indexer_selections(indexer, KVCache(), x, qr)
    served = _indexer_selections(indexer, BatchKVCache([0]), x, qr)
    assert served == alone


def test_the_dsv32_sparse_indexer_forces_the_local_keys_of_the_step(
        monkeypatch):
    """GMLX_DSV32_SPARSE keeps a sink and a local window per query; on a
    batch cache the window sat one step ahead of the query."""
    from gmlx._vendor.mlx_lm.models.deepseek_v32 import Indexer
    from gmlx.upstream.dsv32_patches import _patch_dsv32_indexer_fp32

    monkeypatch.setenv("GMLX_DSV32_SINK", "2")
    monkeypatch.setenv("GMLX_DSV32_LOCAL", "6")
    args = types.SimpleNamespace(
        hidden_size=32, index_n_heads=2, index_head_dim=16,
        qk_rope_head_dim=16, index_topk=8, q_lora_rank=16,
        rope_theta=10000.0, max_position_embeddings=512, rope_scaling=None,
    )
    holder = nn.Module()
    holder.indexer = _random(Indexer(args))
    _patch_dsv32_indexer_fp32(holder)
    assert holder.indexer._dsv32_local == 6
    x, qr = _indexer_inputs(32, 16)
    alone = _indexer_selections(holder.indexer, KVCache(), x, qr)
    served = _indexer_selections(holder.indexer, BatchKVCache([0]), x, qr)
    assert served == alone
