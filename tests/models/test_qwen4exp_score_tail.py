"""The ops after the QSA indexer's head matmul in one kernel
(indexer_jit.score_tail): relu, the sum over the heads, the scale, the
visibility mask and the 16-bit cast must have the bits of the ops, the
kernel must decline what it does not read, and a prefill window of the
attention module must select the same blocks through it."""
from __future__ import annotations

import functools
import math
import os

import mlx.core as mx
import numpy as np
import pytest

import gmlx.models.qwen4_exp.indexer_jit as ij
import gmlx.models.qwen4_exp.model as q4
from gmlx.models.qwen4_exp.model import Attention, ModelArgs, QSAKVCache

if os.environ.get("KQUANT_FORCE_CPU") or not mx.metal.is_available():
    pytest.skip("the kernel needs a real GPU and a GPU default device",
                allow_module_level=True)

SCALE = 1.0 / math.sqrt(128)


def _ops(s, complete, scale, dtype):
    nb = s.shape[3]
    r = mx.maximum(s, 0).sum(axis=1) * scale
    valid = mx.arange(nb)[None, None, :] < complete[None, :, None]
    return mx.where(valid, r, -mx.inf).astype(dtype)


def _same(a, b):
    """Bit equality: the top-k reads the 16-bit patterns."""
    return (a is not None and a.shape == b.shape and a.dtype == b.dtype
            and np.array_equal(np.array(a.view(mx.uint16)),
                               np.array(b.view(mx.uint16))))


def _head_scores(B, heads, L, nb, seed, dtype=mx.bfloat16, D=128):
    """Head scores as the indexer makes them: a float32 matmul of 16-bit
    queries and block keys."""
    rng = np.random.default_rng(seed)
    q = mx.array(rng.standard_normal((B, heads, L, D)).astype(np.float32))
    k = mx.array(rng.standard_normal((B, nb, D)).astype(np.float32))
    q, k = q.astype(dtype), k.astype(dtype)
    return q.astype(mx.float32) @ k.astype(mx.float32)[:, None].transpose(
        0, 1, 3, 2)


def _complete(L, nb, seed):
    rng = np.random.default_rng(seed)
    c = rng.integers(0, nb + 3, L)
    c[0] = 0
    c[-1] = nb + 2
    return mx.array(c.astype(np.int32))


@pytest.mark.parametrize("dtype", [mx.bfloat16, mx.float16])
@pytest.mark.parametrize("shape", [
    (1, 4, 17, 600), (1, 4, 300, 2049), (2, 4, 33, 515), (1, 1, 9, 513),
    (1, 8, 64, 1000), (1, 3, 5, 7), (3, 2, 1, 1), (1, 4, 2048, 4096),
])
def test_the_kernel_has_the_bits_of_the_ops(dtype, shape):
    B, heads, L, nb = shape
    s = _head_scores(B, heads, L, nb, seed=sum(shape), dtype=dtype)
    c = _complete(L, nb, seed=L)
    got = ij.score_tail(s, c, SCALE, dtype)
    assert _same(got, _ops(s, c, SCALE, dtype))
    # the heads differ and are summed: no head alone gives these bits
    if heads > 1 and nb > 100:
        assert not _same(got, _ops(s[:, :1], c, SCALE, dtype))


@pytest.mark.parametrize("dtype", [mx.bfloat16, mx.float16])
def test_the_sum_follows_the_reduce_s_order(dtype):
    """Heads of very different sizes, where the order of the adds shows in
    the rounded sum, plus zeros of both signs and exact ties."""
    rng = np.random.default_rng(5)
    L, nb = 40, 700
    s = rng.standard_normal((1, 4, L, nb)).astype(np.float32)
    s *= np.float32(10.0) ** rng.integers(-6, 7, (1, 4, L, nb)).astype(
        np.float32)
    s[0, :, 3, :50] = -0.0
    s[0, :, 4, :50] = 0.0
    s[0, 1, 5, :50] = -0.0
    s[0, :, 6, :] = s[0, :, 7, :]
    s = mx.array(s)
    c = _complete(L, nb, seed=1)
    assert _same(ij.score_tail(s, c, SCALE, dtype), _ops(s, c, SCALE, dtype))


def test_values_that_are_not_finite_follow_the_ops():
    s = np.array(_head_scores(1, 4, 6, 520, seed=2))
    s[0, 1, 0, 3] = np.nan
    s[0, 0, 4, 7] = np.nan
    s[0, 0, 1, 4] = np.inf
    s[0, 3, 2, 5] = -np.inf
    s[0, 2, 3, 6] = 3e38
    s[0, 3, 3, 6] = 3e38
    s = mx.array(s)
    c = mx.array(np.full(6, 520, dtype=np.int32))
    got = ij.score_tail(s, c, SCALE, mx.bfloat16)
    want = _ops(s, c, SCALE, mx.bfloat16)
    assert _same(got, want)
    g = np.array(got.astype(mx.float32))
    assert np.isnan(g[0, 0, 3]) and np.isposinf(g[0, 1, 4])
    assert np.isnan(g[0, 4, 7])
    assert np.isfinite(g[0, 2, 5]) and np.isposinf(g[0, 3, 6])


def test_a_block_past_the_complete_count_is_masked():
    s = _head_scores(1, 4, 3, 600, seed=3)
    c = mx.array(np.array([0, 17, 600], dtype=np.int32))
    g = np.array(ij.score_tail(s, c, SCALE, mx.bfloat16).astype(mx.float32))
    assert np.isneginf(g[0, 0]).all()
    assert np.isfinite(g[0, 1, :17]).all() and np.isneginf(g[0, 1, 17:]).all()
    assert np.isfinite(g[0, 2]).all()


def test_inputs_the_kernel_does_not_read_are_declined(monkeypatch):
    s = _head_scores(1, 4, 9, 520, seed=4)
    c = _complete(9, 520, seed=4)
    assert ij.score_tail(s, c, SCALE, mx.bfloat16) is not None
    assert ij.score_tail(s.astype(mx.float16), c, SCALE, mx.bfloat16) is None
    assert ij.score_tail(s, c, SCALE, mx.float32) is None
    assert ij.score_tail(s[0], c, SCALE, mx.bfloat16) is None
    assert ij.score_tail(s, c.astype(mx.int64), SCALE, mx.bfloat16) is None
    assert ij.score_tail(s, c[:-1], SCALE, mx.bfloat16) is None
    assert ij.score_tail(s, c[:, None], SCALE, mx.bfloat16) is None
    # nine heads: MLX's reduce no longer gives each head its own lane
    nine = _head_scores(1, 9, 9, 520, seed=4)
    assert ij.score_tail(nine, c, SCALE, mx.bfloat16) is None
    assert ij.score_tail(nine[:, :8], c, SCALE, mx.bfloat16) is not None
    monkeypatch.setenv("GMLX_Q4_SCORE_TAIL", "0")
    assert ij.score_tail(s, c, SCALE, mx.bfloat16) is None


def test_a_cpu_default_device_is_declined():
    s = _head_scores(1, 4, 9, 520, seed=4)
    c = _complete(9, 520, seed=4)
    mx.set_default_device(mx.cpu)
    try:
        assert ij.score_tail(s, c, SCALE, mx.bfloat16) is None
    finally:
        mx.set_default_device(mx.gpu)


def _layer(dtype=mx.bfloat16):
    args = ModelArgs(hidden_size=128, num_hidden_layers=1,
                     num_attention_heads=16, num_key_value_heads=2,
                     head_dim=256, indexer_budget=2048,
                     compress_ratios=[4], layer_types=["full_attention"])
    mx.random.seed(13)
    layer = Attention(args, 0)
    layer.set_dtype(dtype)
    for lin in (layer.q_proj, layer.k_proj, layer.v_proj, layer.o_proj,
                layer.indexer.q_proj, layer.indexer.k_proj):
        lin.weight = (mx.random.normal(lin.weight.shape) * 0.05).astype(dtype)
    return layer


@pytest.fixture
def tails(monkeypatch):
    real, calls = ij.score_tail, []

    @functools.wraps(real)
    def spy(*args, **kw):
        out = real(*args, **kw)
        calls.append(None if out is None else out.shape)
        return out

    monkeypatch.setattr(q4, "_kq_indexer_topk_fn", None)
    monkeypatch.setattr(ij, "score_tail", spy)
    return calls


@pytest.fixture
def selections(monkeypatch):
    real, sels = q4.QSAIndexer.select, []

    def spy(self, *args, **kw):
        out = real(self, *args, **kw)
        sels.append(out)
        return out

    monkeypatch.setattr(q4.QSAIndexer, "select", spy)
    return sels


def _prefill(layer, chunks, dtype=mx.bfloat16, cache=True):
    mx.random.seed(37)
    c = QSAKVCache(ratio=4) if cache else None
    outs = [layer(mx.random.normal((1, n, 128)).astype(dtype),
                  mask="causal", cache=c) for n in chunks]
    mx.eval(*outs)
    return outs


@pytest.mark.parametrize("dtype", [mx.bfloat16, mx.float16])
def test_a_prefill_window_selects_the_same_blocks(monkeypatch, tails,
                                                  selections, dtype):
    if q4._kq_topk() is None:
        pytest.skip("kq top-k unavailable")
    layer = _layer(dtype)
    chunks = [2301, 213, 64, 37]
    got = _prefill(layer, chunks, dtype)
    # every window with a selection: [B, L, n_blocks] of its key count
    assert tails == [(1, 2301, 575), (1, 213, 628), (1, 64, 644),
                     (1, 37, 653)]
    sel = [np.sort(np.array(s[0]), axis=-1) for s in selections]
    tails.clear(), selections.clear()
    monkeypatch.setenv("GMLX_Q4_SCORE_TAIL", "0")
    ref = _prefill(layer, chunks, dtype)
    assert tails == [None] * 4
    for a, b in zip(sel, selections):
        assert np.array_equal(a, np.sort(np.array(b[0]), axis=-1))
    for a, b in zip(got, ref):
        assert mx.array_equal(a, b).item()


def test_windows_the_kernel_does_not_serve_keep_the_ops(tails):
    if q4._kq_topk() is None:
        pytest.skip("kq top-k unavailable")
    layer = _layer()
    # a window with no selection yet, then decode and verify widths: the
    # fused scorer or the ops
    cache = QSAKVCache(ratio=4)
    mx.random.seed(3)
    mx.eval(layer(mx.random.normal((1, 2040, 128)).astype(mx.bfloat16),
                  mask="causal", cache=cache))
    for w in (1, 4, 8, 1, 1, 1, 1, 1):
        mx.eval(layer(mx.random.normal((1, w, 128)).astype(mx.bfloat16),
                      mask=None if w == 1 else "causal", cache=cache))
    assert tails == []
    # float32 rows: the 16-bit top-k is not theirs
    f32 = _layer(mx.float32)
    _prefill(f32, [2301], mx.float32)
    assert tails == []
    # a training forward with no cache keeps the ops (no backward here)
    _prefill(layer, [2301], cache=False)
    assert tails == []
    layer.eval()
    _prefill(layer, [2301], cache=False)
    # Split-regime eval prefill slices off the causal prefix before indexing.
    exp_q = (2301 - layer._split_causal(0, 2301)
             if (q4._qsa_split_rows() and q4._kq_rows_prefill()
                 and q4._kq_paged_rows() is not None) else 2301)
    assert tails == [(1, exp_q, 575)]
