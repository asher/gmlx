"""PLE n-gram row hash: fused kernel vs eager op chain."""

from __future__ import annotations

import dataclasses
import os

import mlx.core as mx
import numpy as np
import pytest

from helpers import _real_apple_gpu

import gmlx.models.qwen4_exp.model as q4
from gmlx.models.qwen4_exp.model import ModelArgs, PLEEmbedding

_EOS = 248044
_PLE_KW = dict(
    ple_ngram_size=3,
    ple_heads_per_ngram=8,
    ple_eos_token_id=_EOS,
    ple_embed_dim=160,
    ple_layer_multipliers=[23703573157769, 20109073645365, 8052911324071],
    ple_head_vocab_sizes=[
        20000003, 20000023, 20000033, 20000047, 20000059, 20000063,
        20000069, 20000077, 20000081, 20000093, 20000107, 20000147,
        20000153, 20000159, 20000161, 20000171,
    ],
    ple_head_offsets=[
        0, 20000003, 40000026, 60000059, 80000106, 100000165, 120000228,
        140000297, 160000374, 180000455, 200000548, 220000655, 240000802,
        260000955, 280001114, 300001275,
    ],
)


def _ple():
    flds = {f.name for f in dataclasses.fields(ModelArgs)}
    return PLEEmbedding(ModelArgs(
        **{k: v for k, v in _PLE_KW.items() if k in flds}))


def _rows(ple, ids, prev, fused):
    if fused:
        os.environ.pop("GMLX_Q4_PLE_FUSED_HASH", None)
    else:
        os.environ["GMLX_Q4_PLE_FUSED_HASH"] = "0"
    q4._ple_hash_kernel = None
    try:
        out = ple.row_ids(mx.array(ids), None, prev=mx.array(prev))
        mx.eval(out)
    finally:
        os.environ.pop("GMLX_Q4_PLE_FUSED_HASH", None)
        q4._ple_hash_kernel = None
    return np.array(out)


@pytest.mark.skipif(not _real_apple_gpu(),
                    reason="fused PLE hash is a Metal kernel")
@pytest.mark.parametrize("shape", [(1, 1), (1, 2), (3, 1), (2, 7), (2, 63)])
def test_ple_hash_fused_matches_eager(shape):
    B, T = shape
    ple = _ple()
    rng = np.random.default_rng(B * 100 + T)
    ids = rng.integers(0, 248000, size=(B, T))
    ids[rng.random((B, T)) < 0.15] = _EOS
    prev = rng.integers(0, 248000, size=(B, 2))
    prev[rng.random((B, 2)) < 0.3] = _EOS
    eager = _rows(ple, ids.astype(np.int64), prev.astype(np.int64), False)
    fused = _rows(ple, ids.astype(np.int64), prev.astype(np.int64), True)
    assert (eager == fused).all()


def test_ple_hash_gate_off_on_cpu():
    # KQUANT_FORCE_CPU streams run the eager chain; the gate must not
    # hand back a Metal kernel there.
    if _real_apple_gpu():
        pytest.skip("CPU-stream-only check")
    q4._ple_hash_kernel = None
    try:
        assert q4._ple_hash() is None
    finally:
        q4._ple_hash_kernel = None


@pytest.mark.parametrize("shape", [(1, 1), (2, 7), (2, 63)])
def test_the_host_hash_reads_the_rows_the_model_reads(shape):
    # The table read-ahead hashes a prompt's rows on the host before its
    # chunk runs: the rows the model's own hash gives, EOS cuts included.
    B, T = shape
    ple = _ple()
    rng = np.random.default_rng(B * 100 + T + 1)
    ids = rng.integers(0, 248000, size=(B, T))
    ids[rng.random((B, T)) < 0.15] = _EOS
    prev = rng.integers(0, 248000, size=(B, 2))
    prev[rng.random((B, 2)) < 0.3] = _EOS
    want = _rows(ple, ids.astype(np.int64), prev.astype(np.int64),
                 _real_apple_gpu())
    got = ple.host_hash()(np.concatenate([prev, ids], axis=1))
    assert got.shape == want.shape and (got == want).all()


def _tiny_ple_layer():
    import mlx.nn as nn

    args = ModelArgs(
        hidden_size=16,
        hc_count=4,
        rms_norm_eps=1e-6,
        ple_ngram_size=2,
        ple_heads_per_ngram=2,
        ple_eos_token_id=0,
        ple_embed_dim=8,
        ple_conv_kernel=2,
        ple_layer_multipliers=[13, 29],
        ple_head_vocab_sizes=[17, 19],
        ple_head_offsets=[0, 17],
    )
    layer = q4.PLELayer(args)
    mx.random.seed(3)
    layer.load_weights(
        [(k, (mx.random.normal(v.shape) * 0.1).astype(v.dtype))
         for k, v in nn.utils.tree_flatten(layer.parameters())],
        strict=False,
    )
    table = nn.Embedding(36, 8)
    table.weight = (mx.random.normal((36, 8)) * 0.1).astype(mx.float16)
    return layer, table


def test_ple_f16_cast_keeps_bf16_weights_in_float16_with_opt_out(monkeypatch):
    """BF16 PLE weights in a float16 graph narrow values back to float16 by
    default across both __call__ and _math; GMLX_Q4_PLE_F16_CAST=0 restores
    the float32 promotion, while bfloat16 and float32 streams are untouched."""
    layer, table = _tiny_ple_layer()
    layer.set_dtype(mx.float16)
    layer.key_proj.weight = layer.key_proj.weight.astype(mx.bfloat16)
    layer.value_proj.weight = layer.value_proj.weight.astype(mx.bfloat16)
    layer.eval()
    mx.eval(layer.parameters(), table.parameters())

    B, T, hc, D = 1, 6, 4, 16
    mx.random.seed(4)
    h_f16 = (mx.random.normal((B, T, hc, D)) * 0.2).astype(mx.float16)
    ids = mx.array([[1, 2, 3, 4, 5, 6]], dtype=mx.int32)
    emb = (mx.random.normal((B, T, 16)) * 0.2).astype(mx.float16)
    state = mx.zeros((B, layer.conv_state_len, hc * D), dtype=mx.float16)

    monkeypatch.delenv("GMLX_Q4_PLE_F16_CAST", raising=False)
    out_call = layer(h_f16, ids, None, table)
    out_math, _, _ = layer._math(h_f16, emb, state)
    mx.eval(out_call, out_math)
    assert out_call.dtype == mx.float16 and mx.isfinite(out_call).all().item()
    assert out_math.dtype == mx.float16 and mx.isfinite(out_math).all().item()

    monkeypatch.setenv("GMLX_Q4_PLE_F16_CAST", "0")
    out_call_off = layer(h_f16, ids, None, table)
    out_math_off, _, _ = layer._math(h_f16, emb, state)
    mx.eval(out_call_off, out_math_off)
    assert out_call_off.dtype == mx.float32
    assert out_math_off.dtype == mx.float32
    assert np.allclose(
        np.array(out_call.astype(mx.float32)),
        np.array(out_call_off),
        rtol=2e-2, atol=2e-2,
    )
    assert np.allclose(
        np.array(out_math.astype(mx.float32)),
        np.array(out_math_off),
        rtol=2e-2, atol=2e-2,
    )

    # bfloat16 and float32 streams are never narrowed by the float16 rule.
    monkeypatch.delenv("GMLX_Q4_PLE_F16_CAST", raising=False)
    layer_bf, table_bf = _tiny_ple_layer()
    layer_bf.set_dtype(mx.bfloat16)
    layer_bf.eval()
    table_bf.weight = table_bf.weight.astype(mx.bfloat16)
    mx.eval(layer_bf.parameters(), table_bf.parameters())
    out_bf = layer_bf(h_f16.astype(mx.bfloat16), ids, None, table_bf)
    out_f32 = layer(h_f16.astype(mx.float32), ids, None, table)
    mx.eval(out_bf, out_f32)
    assert out_bf.dtype == mx.bfloat16
    assert out_f32.dtype == mx.float32
