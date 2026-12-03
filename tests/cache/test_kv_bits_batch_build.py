"""What the batch constructor builds with KV bits on, beside layers whose
rows keep their own state.

With KV bits on, mlx-vlm's batch constructor (``ar._make_cache``) builds
the cache of every request, one alone included: the single-row build is
skipped. It raised on MSAKVCache, QSAKVCache and HyV4KVCache layers, and
on the copied MiniMaxM3KVCache, so MiniMax-M3 failed every request. The
layers that opt out of KV quantization now build fp16 while the plain
layers pack, and one row of a layer that keeps its own rows is the cache
itself, as the single-row build makes it.
"""

from __future__ import annotations

import types

import mlx.core as mx
import pytest

from gmlx._vendor.mlx_vlm.generate import ar
from gmlx.cache.kv_cache import (ArraysCache, BatchKVCache,
                                 BatchQuantizedKVCache, CacheList, KVCache,
                                 kv_policy_flags)
from gmlx.cache.kv_policy import resolve_kv_quant_policy


def _build(stack, left_padding, kv_bits=8):
    model = types.SimpleNamespace(make_cache=lambda: stack)
    return ar._make_cache(model, left_padding, kv_bits=kv_bits,
                          kv_group_size=64)


def _row_state_stack():
    from gmlx.models.hy_v4.model import HyV4KVCache
    from gmlx.models.minimax_m3 import MSAKVCache
    from gmlx.models.qwen4_exp.model import QSAKVCache

    return [KVCache(), MSAKVCache(), CacheList(HyV4KVCache(), KVCache()),
            (MSAKVCache(), KVCache()), QSAKVCache(4), KVCache(), KVCache()]


@pytest.mark.parametrize("kv_bits", [8, None])
def test_one_row_packs_the_plain_layers_and_keeps_the_rest_as_built(kv_bits):
    stack = _row_state_stack()
    assert kv_policy_flags(stack) == [True, False, False, False, False, True,
                                      False]
    out = _build(stack, [0], kv_bits)
    plain = BatchQuantizedKVCache if kv_bits else BatchKVCache
    assert type(out[0]) is plain and type(out[5]) is plain
    # The last layer of a deep stack stays fp16.
    assert type(out[6]) is BatchKVCache
    # MSA, a Hy4 list with its indexer cache, a tuple holding MSA, QSA:
    # the entries make_cache built, whole.
    for i in (1, 2, 3, 4):
        assert out[i] is stack[i]


@pytest.mark.parametrize("left_padding", [[0, 0], [2]])
def test_rows_that_keep_their_state_take_no_prompt_batch(left_padding):
    """A prompt batch of such a model holds one row with no padding
    (apc_pooling.refuses_prompt_batch); anything else still raises."""
    with pytest.raises(ValueError, match="does not yet support batching"):
        _build(_row_state_stack(), left_padding)


def test_a_list_without_row_state_takes_the_layer_flag():
    """Members of a list build their batch forms with the layer's flag, so
    the last layer of a deep stack stays fp16, as the policy prices it."""
    stack = [CacheList(ArraysCache(size=2), KVCache()) for _ in range(3)]
    out = _build(stack, [0, 0])
    assert [type(c.caches[1]) for c in out] == [
        BatchQuantizedKVCache, BatchQuantizedKVCache, BatchKVCache]


def _vendored_minimax(head_dim=64):
    from gmlx._vendor.mlx_vlm.models.minimax_m3_vl import language as vl
    from gmlx._vendor.mlx_vlm.models.minimax_m3_vl.config import TextConfig

    mx.random.seed(0)
    cfg = TextConfig(
        hidden_size=64, intermediate_size=32, dense_intermediate_size=48,
        shared_intermediate_size=32, num_attention_heads=4,
        num_key_value_heads=2, head_dim=head_dim, num_hidden_layers=3,
        vocab_size=100, num_local_experts=4, num_experts_per_tok=2,
        mlp_layer_types=["dense", "sparse", "sparse"],
        layer_types=["minimax_m3_full", "minimax_m3_sparse",
                     "minimax_m3_sparse"],
        # The indexer rope turns head_dim / 2 of its own head.
        index_n_heads=2, index_head_dim=32 if head_dim == 64 else head_dim,
        index_topk_blocks=2, index_block_size=8, index_local_blocks=1)
    lm = vl.LanguageModel(cfg)
    mx.eval(lm.parameters())
    return lm


def _prompts(rows):
    return [[(r * 7 + 3 * j) % 98 + 1 for j in range(40)] for r in range(rows)]


def _greedy(lm, cache, prompts, steps=3):
    logits = lm(mx.array(prompts), cache=cache).logits
    out = []
    for _ in range(steps):
        t = mx.argmax(logits[:, -1, :], axis=-1)
        out.append(t)
        logits = lm(t[:, None], cache=cache).logits
    mx.eval(logits)
    return mx.stack(out, axis=1).tolist()


@pytest.mark.parametrize("rows", [1, 2])
def test_copied_minimax_m3_vl_decodes_on_packed_plain_layers(rows):
    """mlx-vlm's minimax_m3_vl: the batch constructor refused its index
    stream cache under KV bits, and its dense layers then raised on a
    packed cache. The stream layers now batch fp16 and the plain layer
    packs."""
    lm = _vendored_minimax()
    policy = resolve_kv_quant_policy(lm.make_cache(), kv_bits=8,
                                     mode="batched", head_dim=64)
    assert policy.verdict == "partial"
    assert [p.quantize for p in policy.per_layer] == [True, False, False]
    cache = _build(lm.make_cache(), [0] * rows)
    assert [type(c).__name__ for c in cache] == [
        "BatchQuantizedKVCache", "MiniMaxM3BatchKVCache",
        "MiniMaxM3BatchKVCache"]
    x = mx.array([[(r * 7 + 3 * j) % 98 + 1 for j in range(40)]
                  for r in range(rows)])
    logits = lm(x, cache=cache).logits
    for _ in range(3):
        t = mx.argmax(logits[:, -1, :], axis=-1)
        logits = lm(t[:, None], cache=cache).logits
    mx.eval(logits)
    assert logits.shape == (rows, 1, 100)
    assert mx.isfinite(logits).all().item()
    assert cache[0].keys[0].dtype == mx.uint32
    assert cache[0].offset.tolist() == [43] * rows


@pytest.mark.parametrize("rows", [1, 2])
def test_copied_minimax_m3_vl_batch_rows_decode_as_each_row_alone(rows):
    """mlx-vlm's minimax_m3_vl on its batch cache, which every request
    takes under KV bits: the cache adds to its offset array in place, and
    the sparse indexer read that array after the update, so it turned the
    index stream by the next step's positions and decode left the tokens
    of the single cache."""
    lm = _vendored_minimax()
    prompts = _prompts(rows)
    alone = [_greedy(lm, lm.make_cache(), [p], steps=5)[0] for p in prompts]
    cache = _build(lm.make_cache(), [0] * rows, kv_bits=None)
    assert type(cache[1]).__name__ == "MiniMaxM3BatchKVCache"
    assert _greedy(lm, cache, prompts, steps=5) == alone


@pytest.mark.needs_kvarn_ops
@pytest.mark.parametrize("rows", [None, 1, 2])
def test_copied_minimax_m3_vl_decodes_on_kvarn_plain_layers(rows, monkeypatch):
    """mlx-vlm's minimax_m3_vl at head dim 128, as MiniMax-M3 ships, under
    --kv-quant-scheme kvarn: the plain layer takes a kvarn cache, which
    hands its attention a view, and the dense layers read the key count
    off that view, failing every request. ``rows`` None is the CLI's
    single stream, 1 and 2 the serve batch build. The tokens are the fp16
    run's: the prompt sits inside the precision tail."""
    from gmlx.cache.kv_policy import quantize_stack
    from gmlx.cache.kvarn_cache import ensure_registered, kvarn_resolve_kwargs
    from gmlx.cache.kvarn_serve import (_serve_widths_and_tail,
                                        kvarn_batch_policy,
                                        kvarn_convert_batch_stack)

    ensure_registered()
    monkeypatch.setenv("KV_BITS", "6")
    lm = _vendored_minimax(head_dim=128)
    prompts = _prompts(rows or 1)
    if rows is None:
        want = _greedy(lm, lm.make_cache(), prompts)
        cache = lm.make_cache()
        policy = resolve_kv_quant_policy(cache, mode="single",
                                         **kvarn_resolve_kwargs(lm, 6))
        quantize_stack(cache, policy)
        layer0 = "KVarNKVCache"
    else:
        lp = [0] * rows
        want = _greedy(lm, _build(lm.make_cache(), lp, kv_bits=None), prompts)
        cache = _build(lm.make_cache(), lp, kv_bits=None)
        k_bits, v_bits, tail = _serve_widths_and_tail(lm)
        policy = kvarn_batch_policy(lm, cache, k_bits, v_bits, tail)
        assert kvarn_convert_batch_stack(cache, policy, lp, k_bits, v_bits,
                                         tail) == 1
        layer0 = "BatchKVarNKVCache"
    assert policy.verdict == "partial"
    assert [p.quantize for p in policy.per_layer] == [True, False, False]
    assert type(cache[0]).__name__ == layer0
    assert _greedy(lm, cache, prompts) == want
