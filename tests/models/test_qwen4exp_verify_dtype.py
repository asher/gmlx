"""Batched verifies past 8 rows after decode steps, tiny qwen4exp in bf16
with the hc inject kept float32 as the GGUF ships it and the kernel
routes a load arms.

Decode runs the hc residual float32 and leaves the GDN conv states
float32. A verify of more than 8 rows runs its streams bf16 from the
embedding, and the hc prefill kernels take only 16-bit streams. The fused
verify reads the conv state in its rows' dtype, as the plain call does
(_conv_state_in), so the GDN output and every stream after it stay bf16.

A prompt of 8 tokens or fewer prefills float32 too, and its QSA keys keep
that dtype. A verify reads them in its 16-bit query's dtype.

The hc prefill kernels and the fused GDN verify are Metal only."""

from __future__ import annotations

import mlx.core as mx
import mlx.nn as nn
import pytest

from helpers import _real_apple_gpu
from test_qwen4exp_mtp import _args, _served_batch

import gmlx.models.qwen4_exp.model as q4
from gmlx.models.qwen4_exp.mtp import Qwen4ExpSpecLM

pytestmark = pytest.mark.skipif(
    not _real_apple_gpu(), reason="the hc prefill kernels are Metal only")


@pytest.fixture(scope="module")
def lm():
    m = Qwen4ExpSpecLM(_args())
    mx.random.seed(0)
    m.load_weights([(k, (mx.random.normal(v.shape) * 0.1).astype(v.dtype))
                    for k, v in nn.utils.tree_flatten(m.parameters())],
                   strict=False)
    m.set_dtype(mx.bfloat16)
    for layer in m.model.layers:
        for hc in (layer.hc_attn, layer.hc_ffn):
            hc.inject.weight = hc.inject.weight.astype(mx.float32)
    m.eval()
    mx.eval(m.parameters())
    # The kernel routes a load arms: the fused GDN verify, and the bf16
    # projections that return float32 rows for float32 rows.
    q4.prepare_runtime(m)
    return m


def _decoded_batch(lm, lengths):
    V = lm.args.vocab_size
    mx.random.seed(5)
    cache = _served_batch(
        lm, [mx.random.randint(3, V, (1, n)) for n in lengths])
    for _ in range(2):
        out = lm(mx.random.randint(3, V, (len(lengths), 1)), cache=cache)
        mx.eval(out.logits, [c.state for c in cache])
    return cache


# The served batched MTP shapes past 8 rows: 4 rows of 3 and 8 rows of 2.
@pytest.mark.parametrize("rows, block", [(4, 3), (8, 2)])
def test_a_wide_verify_after_decode_keeps_its_streams_bf16(lm, rows, block):
    cache = _decoded_batch(lm, (40, 33, 28, 36, 31, 25, 38, 29)[:rows])
    gdn = [c for layer, c in zip(lm.model.layers, cache) if layer.is_linear]
    assert any(c[0].dtype == mx.float32 for c in gdn)

    hidden, _, _ = lm.speculative_verify_hidden(
        mx.random.randint(3, lm.args.vocab_size, (rows, block)), cache)
    mx.eval(hidden)
    assert hidden.dtype == mx.bfloat16


def test_a_wide_verify_reads_the_float32_keys_of_a_short_prompt(lm):
    cache = _decoded_batch(lm, (9, 5, 7, 6))
    qsa = [c for layer, c in zip(lm.model.layers, cache) if not layer.is_linear]
    assert any(r._kb.dtype == mx.float32 for c in qsa for r in c.rows)

    for _ in range(2):
        hidden, _, sink = lm.speculative_verify_hidden(
            mx.random.randint(3, lm.args.vocab_size, (4, 3)), cache)
        mx.eval(hidden)
        assert mx.isfinite(hidden).all().item()
        lm.rollback_speculative_cache(cache, sink, 2, 3)
