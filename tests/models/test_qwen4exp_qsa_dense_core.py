"""QSA decode attention below the sparse boundary, read in place from
the cache segments (qsa_core.qsa_dense_attend): the kernels must give the
bits of sdpa over a float32 copy of every cache row, decline what they do
not read, and serve the float32 decode row of the attention module."""
from __future__ import annotations

import functools
import os
import subprocess
import sys
from pathlib import Path

import mlx.core as mx
import numpy as np
import pytest

import gmlx.models.qwen4_exp.qsa_core as qc
from gmlx.models.qwen4_exp.model import Attention, ModelArgs, QSAKVCache

if os.environ.get("KQUANT_FORCE_CPU") or not mx.metal.is_available():
    pytest.skip("the kernels need a real GPU and a GPU default device",
                allow_module_level=True)

two_pass = pytest.mark.skipif(
    qc._two_pass_blocks(8, 1024) is None,
    reason="MLX's vector sdpa is one pass on this GPU")


def _case(N=500, tail_rows=7, dtype=mx.bfloat16, B=1, Hkv=2, G=8, D=256,
          slack=5, seed=0):
    """A cache of ``N`` rows, the last ``tail_rows`` of them in the tail
    segment (no tail segment at 0), with rows past the live ones in both
    segments, and one query a batch row."""
    rng = np.random.default_rng(seed)
    bl = N - tail_rows

    def seg(rows):
        return mx.array(rng.standard_normal(
            (B, Hkv, rows, D)).astype(np.float32)).astype(dtype)

    kb, vb = seg(bl + slack), seg(bl + slack)
    kt, vt = (seg(tail_rows + 3), seg(tail_rows + 3)) if tail_rows else (
        None, None)
    q = mx.array((2.0 * rng.standard_normal(
        (B, Hkv * G, 1, D))).astype(np.float32))
    args = [q, kb, kt, vb, vt, bl, N, D ** -0.5]
    mx.eval([a for a in args[:5] if a is not None])
    return args


def _sdpa(q, kb, kt, vb, vt, bl, N, scale):
    """sdpa over a float32 copy of the rows, as the layer made it."""
    k, v = kb[:, :, :bl], vb[:, :, :bl]
    if N > bl:
        k = mx.concatenate([k, kt[:, :, :N - bl]], axis=2)
        v = mx.concatenate([v, vt[:, :, :N - bl]], axis=2)
    return mx.fast.scaled_dot_product_attention(
        q, k.astype(mx.float32), v.astype(mx.float32), scale=scale, mask=None)


def _same(a, b):
    return (a is not None and a.shape == b.shape and a.dtype == b.dtype
            and mx.array_equal(a, b).item())


@pytest.mark.parametrize("dtype", [mx.bfloat16, mx.float16])
@pytest.mark.parametrize("N", [1, 2, 31, 32, 33, 100, 500, 1023])
@pytest.mark.parametrize("tail_rows", [0, 1, 7])
def test_one_pass_gives_the_bits_of_sdpa(dtype, N, tail_rows):
    if tail_rows > N:
        pytest.skip("more tail rows than keys")
    args = _case(N=N, tail_rows=tail_rows, dtype=dtype, seed=N + tail_rows)
    assert _same(qc.qsa_dense_attend(*args), _sdpa(*args))


@two_pass
@pytest.mark.parametrize("dtype", [mx.bfloat16, mx.float16])
@pytest.mark.parametrize("N", [1024, 1025, 1500, 2051, 2052, 3333, 4096])
@pytest.mark.parametrize("tail_rows", [0, 1, 37])
def test_two_passes_give_the_bits_of_sdpa(dtype, N, tail_rows):
    args = _case(N=N, tail_rows=tail_rows, dtype=dtype, seed=N + tail_rows)
    assert _same(qc.qsa_dense_attend(*args), _sdpa(*args))


@pytest.mark.parametrize("N", [300, 1700, 4096])
@pytest.mark.parametrize("shape", [
    dict(Hkv=1, G=8), dict(Hkv=4, G=4), dict(Hkv=2, G=1), dict(Hkv=2, G=2),
    dict(Hkv=1, G=16), dict(D=128), dict(D=128, Hkv=3, G=5), dict(B=2),
    dict(B=3, Hkv=1, G=4), dict(D=128, Hkv=1, G=1), dict(D=128, Hkv=2, G=4),
])
def test_other_head_layouts_and_batches(N, shape):
    if N >= 1024 and qc._two_pass_blocks(8, 1024) is None:
        pytest.skip("MLX's vector sdpa is one pass on this GPU")
    args = _case(N=N, seed=3, **shape)
    assert _same(qc.qsa_dense_attend(*args), _sdpa(*args))


@pytest.mark.parametrize("N", [40, 900, 1300])
@pytest.mark.parametrize("tail_rows", ["all", "all_but_one", 2, 33])
def test_rows_in_either_segment(N, tail_rows):
    if N >= 1024 and qc._two_pass_blocks(8, 1024) is None:
        pytest.skip("MLX's vector sdpa is one pass on this GPU")
    tl = {"all": N, "all_but_one": N - 1}.get(tail_rows, tail_rows)
    args = _case(N=N, tail_rows=tl, seed=N)
    assert _same(qc.qsa_dense_attend(*args), _sdpa(*args))


@pytest.mark.parametrize("N", [77, 1100])
def test_every_live_row_is_read_and_no_other(N):
    if N >= 1024 and qc._two_pass_blocks(8, 1024) is None:
        pytest.skip("MLX's vector sdpa is one pass on this GPU")
    args = _case(N=N, tail_rows=9, seed=5)
    ref = qc.qsa_dense_attend(*args)
    mx.eval(ref)
    q, kb, kt, vb, vt, bl, _, _ = args

    def with_row(i, row, value):
        new = list(args)
        a = mx.array(np.array(args[i].astype(mx.float32)))
        a[:, :, row] = value
        new[i] = a.astype(args[i].dtype)
        return qc.qsa_dense_attend(*new)

    # a row past the live ones, in each segment: not read
    for i, row in ((1, bl), (3, bl + 2), (2, 9), (4, 11)):
        assert mx.array_equal(with_row(i, row, 3.0), ref).item()
    # a live row of each segment, keys and values: read
    for i, row in ((1, 0), (1, bl - 1), (3, bl // 2), (2, 0), (2, 8),
                   (4, 4)):
        assert not mx.array_equal(with_row(i, row, 3.0), ref).item()


# A child per override: MLX reads MLX_SDPA_BLOCKS from the environment
# once, at its first sdpa, as the kernels do, and a later change of the
# variable moves neither. An mx.config update or scoped update moves both.
_OVERRIDE_CHILD = r"""
import os
import sys

import mlx.core as mx

sys.path.insert(0, sys.argv[1])
import test_qwen4exp_qsa_dense_core as t


def check(step):
    for N in (700, 1900):
        args = t._case(N=N, seed=11)
        if not t._same(t.qc.qsa_dense_attend(*args), t._sdpa(*args)):
            sys.exit(f"{step}: MLX_SDPA_BLOCKS="
                     f"{mx.config.get('MLX_SDPA_BLOCKS', 0)} N={N}")


check("environment")
os.environ["MLX_SDPA_BLOCKS"] = "96"
check("environment changed")
mx.config.update("MLX_SDPA_BLOCKS", 160)
check("update")
with mx.config.scoped_update(MLX_SDPA_BLOCKS=96):
    check("scoped update")
check("scope left")
"""


@two_pass
@pytest.mark.parametrize("blocks", ["64", "200"])
def test_the_mlx_block_override_is_followed(blocks):
    env = {**os.environ, "MLX_SDPA_BLOCKS": blocks}
    r = subprocess.run(
        [sys.executable, "-c", _OVERRIDE_CHILD, str(Path(__file__).parent)],
        env=env, capture_output=True, text=True, timeout=600)
    assert r.returncode == 0, r.stderr[-3000:]


def test_inputs_the_kernels_do_not_read_are_declined(monkeypatch):
    names = ["q", "kb", "kt", "vb", "vt", "bl", "N"]

    def declined(keys=500, **change):
        args = _case(N=keys, seed=1)
        for k, f in change.items():
            i = names.index(k)
            args[i] = f(args[i])
        return qc.qsa_dense_attend(*args) is None

    assert not declined()
    assert not declined(q=lambda a: a.astype(mx.bfloat16))
    assert not declined(q=lambda a: a.astype(mx.float16))
    assert declined(q=lambda a: a.astype(mx.int32))
    assert declined(q=lambda a: mx.concatenate([a, a], axis=2))
    assert declined(q=lambda a: mx.concatenate([a, a], axis=0))
    assert declined(q=lambda a: a[0])
    assert declined(kt=lambda a: None)
    assert declined(kt=lambda a: a.astype(mx.float16))
    assert declined(vb=lambda a: a.astype(mx.float16))
    assert declined(vt=lambda a: a.astype(mx.float16))
    assert declined(vb=lambda a: a[:, :, :-1])
    assert declined(vt=lambda a: a[:, :, :-1])
    assert declined(kt=lambda a: a[:, :1], vt=lambda a: a[:, :1])
    assert declined(kb=lambda a: a.astype(mx.float32),
                    kt=lambda a: a.astype(mx.float32),
                    vb=lambda a: a.astype(mx.float32),
                    vt=lambda a: a.astype(mx.float32))
    # more live rows than a segment holds, no key at all
    assert declined(bl=lambda b: b + 6)
    assert declined(bl=lambda b: b - 4)
    assert declined(bl=lambda b: -1)
    assert declined(N=lambda n: 0, bl=lambda b: 0)
    # fewer keys than the base's live rows (the base has room for them)
    assert declined(N=lambda n: n - 10)
    # a negative base on a tail with room for one more row
    args = _case(N=40, tail_rows=40, seed=1)
    assert qc.qsa_dense_attend(*args) is not None
    args[5] = -1
    assert qc.qsa_dense_attend(*args) is None
    # two queries over a base of one batch row and a tail of two
    two = lambda a: mx.concatenate([a, a], axis=0)  # noqa: E731
    assert declined(q=two, kt=two, vt=two)
    # a head dim and a grouping MLX's vector kernels do not take
    assert qc.qsa_dense_attend(*_case(D=64)) is None
    assert qc.qsa_dense_attend(*_case(Hkv=1, G=32, D=128)) is None
    # past the key counts the two passes were matched at
    assert qc.qsa_dense_attend(*_case(N=4096)) is not None
    assert qc.qsa_dense_attend(*_case(N=4097)) is None
    # a GPU class whose kernel choice past 1023 keys is not followed here
    monkeypatch.setattr(qc, "_arch", "g")
    assert not declined()
    assert declined(keys=1024)
    assert declined(keys=4096)


def test_a_cpu_default_device_is_declined():
    args = _case(seed=2)
    mx.set_default_device(mx.cpu)
    try:
        assert qc.qsa_dense_attend(*args) is None
    finally:
        mx.set_default_device(mx.gpu)


def test_the_lever_keeps_sdpa(monkeypatch):
    monkeypatch.setenv("GMLX_Q4_QSA_CORE", "0")
    assert qc.qsa_dense_attend(*_case(seed=2)) is None


def _layer():
    args = ModelArgs(hidden_size=128, num_hidden_layers=1,
                     num_attention_heads=16, num_key_value_heads=2,
                     head_dim=256, indexer_budget=2048,
                     compress_ratios=[4], layer_types=["full_attention"])
    mx.random.seed(13)
    layer = Attention(args, 0)
    layer.set_dtype(mx.bfloat16)
    for lin in (layer.q_proj, layer.k_proj, layer.v_proj, layer.o_proj,
                layer.indexer.q_proj, layer.indexer.k_proj):
        lin.weight = (mx.random.normal(lin.weight.shape) * 0.05).astype(
            mx.bfloat16)
    return layer


def _decode(layer, prefill, widths, monkeypatch, core: bool, cap=8,
            dtype=mx.float32, mask=None, prefill_dtype=mx.bfloat16):
    """A 16-bit prefill below the sparse boundary, then decode and
    verify-width steps with rollbacks, on a tail of ``cap`` rows."""
    monkeypatch.setenv("GMLX_Q4_KV_TAIL", str(cap))
    monkeypatch.setenv("GMLX_Q4_QSA_CORE", "1" if core else "0")
    mx.random.seed(31)
    cache = QSAKVCache(ratio=4)
    layer(mx.random.normal((1, prefill, 128)).astype(prefill_dtype),
          mask="causal", cache=cache)
    outs = []
    for w in widths:
        m = mask(cache.offset + w) if mask is not None and w == 1 else (
            None if w == 1 else "causal")
        outs.append(layer(mx.random.normal((1, w, 128)).astype(dtype),
                          mask=m, cache=cache))
        mx.eval(outs[-1])
        if w > 1:
            cache.trim(w - 1)
    return outs


@pytest.fixture
def served(monkeypatch):
    real, calls = qc.qsa_dense_attend, []

    @functools.wraps(real)
    def spy(*args, **kw):
        out = real(*args, **kw)
        calls.append(out is not None)
        return out

    monkeypatch.setattr(qc, "qsa_dense_attend", spy)
    return calls


@pytest.mark.parametrize("prefill,cap", [(700, 8), (700, 0), (1018, 8),
                                         (1018, 3), (33, 8)])
def test_the_attention_module_takes_the_kernels_with_sdpa_s_output(
        monkeypatch, served, prefill, cap):
    """Decode rows and verify blocks on either side of 1024 keys: the one
    row steps are served, the blocks keep sdpa, and the bits are sdpa's."""
    if prefill > 1000 and qc._two_pass_blocks(8, 1024) is None:
        pytest.skip("MLX's vector sdpa is one pass on this GPU")
    layer = _layer()
    widths = [1, 1, 3, 1, 4, 1, 1, 2, 1, 8, 1, 1, 1, 1, 1, 1, 1, 1]
    ones = widths.count(1)
    got = _decode(layer, prefill, widths, monkeypatch, True, cap=cap)
    assert len(served) == ones and all(served)
    served.clear()
    ref = _decode(layer, prefill, widths, monkeypatch, False, cap=cap)
    assert len(served) == ones and not any(served)
    for a, b in zip(got, ref):
        assert a.dtype == mx.float32 and mx.array_equal(a, b).item()


@pytest.mark.parametrize("q_dtype", [mx.bfloat16, mx.float16])
def test_the_attention_module_serves_half_query_bit_exact(
        monkeypatch, served, q_dtype):
    """Half-precision queries below 1024 keys take qsa_dense_attend with zero
    KV concat copies and match SDPA bit-for-bit."""
    layer = _layer()
    if q_dtype == mx.float16:
        layer.set_dtype(mx.float16)
    got = _decode(layer, 300, [1, 1, 1], monkeypatch, True, dtype=q_dtype,
                  prefill_dtype=q_dtype)
    assert len(served) == 3 and all(served)
    served.clear()
    ref = _decode(layer, 300, [1, 1, 1], monkeypatch, False, dtype=q_dtype,
                  prefill_dtype=q_dtype)
    assert len(served) == 3 and not any(served)
    for a, b in zip(got, ref):
        assert a.dtype == b.dtype and mx.array_equal(a, b).item()


@two_pass
@pytest.mark.parametrize("q_dtype", [mx.bfloat16, mx.float16])
@pytest.mark.parametrize("n_keys", [1024, 1500])
def test_half_query_past_1024_keys_matches_f64_reference(q_dtype, n_keys):
    """Half-precision queries at >= 1024 keys run the two-pass dense kernel
    with float32 partial sums, staying as close or closer to float64 than
    stock SDPA."""
    args = _case(N=n_keys, dtype=q_dtype, seed=41 + n_keys)
    q_f32 = args[0]
    q_h = q_f32.astype(q_dtype)
    args_h = [q_h, *args[1:]]
    got = qc.qsa_dense_attend(*args_h)
    assert got is not None and got.dtype == q_dtype
    kb, kt, vb, vt, bl, n, scale = args[1:]
    k_full = mx.concatenate([kb[:, :, :bl], kt[:, :, : n - bl]], axis=2)
    v_full = mx.concatenate([vb[:, :, :bl], vt[:, :, : n - bl]], axis=2)
    stock = mx.fast.scaled_dot_product_attention(
        q_h, k_full, v_full, scale=scale)
    mx.eval(got, stock, q_h, k_full, v_full)
    # True float64 attention reference in NumPy (GQA repeat across groups).
    q64 = np.array(q_h.astype(mx.float32), dtype=np.float64)
    k64 = np.array(k_full.astype(mx.float32), dtype=np.float64)
    v64 = np.array(v_full.astype(mx.float32), dtype=np.float64)
    reps = q64.shape[1] // k64.shape[1]
    k64 = np.repeat(k64, reps, axis=1)
    v64 = np.repeat(v64, reps, axis=1)
    scores = np.matmul(q64, np.swapaxes(k64, -1, -2)) * float(scale)
    scores -= scores.max(axis=-1, keepdims=True)
    probs = np.exp(scores)
    probs /= probs.sum(axis=-1, keepdims=True)
    ref_f64 = np.matmul(probs, v64)

    got64 = np.array(got.astype(mx.float32), dtype=np.float64)
    stock64 = np.array(stock.astype(mx.float32), dtype=np.float64)
    err_got = float(np.abs(got64 - ref_f64).max())
    err_stock = float(np.abs(stock64 - ref_f64).max())
    eps = 1e-2 if q_dtype == mx.bfloat16 else 2e-3
    assert err_got <= max(err_stock, eps)


def test_the_attention_module_keeps_sdpa_for_what_the_kernels_do_not_read(
        monkeypatch, served):
    layer = _layer()
    outs = _decode(layer, 300, [1, 1, 1], monkeypatch, True,
                   mask=lambda n: mx.zeros((1, 1, 1, n)))
    assert served == [] and len(outs) == 3
