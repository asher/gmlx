"""The qwen4exp stream mixer with float down and up weights runs as fused
kernels at decode width. They must agree with the eager op chain to within
its own rounding, in its dtypes."""
from __future__ import annotations

import functools
import os

import mlx.core as mx
import numpy as np
import pytest

import gmlx.models.qwen4_exp.model as q4

if os.environ.get("KQUANT_FORCE_CPU") or not mx.metal.is_available():
    pytest.skip("the kernels need a real GPU and a GPU default device", allow_module_level=True)
if q4._kq_hc() is None:
    pytest.skip("needs the kq hyper-connection norm", allow_module_level=True)


def _mixer(D, LR, half, inject_dtype, seed=0):
    mx.random.seed(seed)
    m = q4.HyperConnection(D, 4, LR, 1e-6)
    K = 4 * D
    m.norm.weight = (1.0 + 0.1 * mx.random.normal((K,))).astype(half)
    m.down.weight = (0.02 * mx.random.normal((LR, K))).astype(half)
    m.up.weight = (0.05 * mx.random.normal((K, LR))).astype(half)
    m.inject.weight = (0.02 * mx.random.normal((4, K))).astype(inject_dtype)
    m.eval()
    mx.eval(m.parameters())
    return m


def _reference(m, h):
    f = lambda a: np.array(a.astype(mx.float32)).astype(np.float64)
    hh = f(h)
    D = hh.shape[-1]
    xn = hh / np.sqrt((hh ** 2).mean(-1, keepdims=True) + m.norm.eps) * f(m.norm.weight).reshape(4, D)
    xf = xn.reshape(*hh.shape[:2], 4 * D)
    t = xf @ f(m.down.weight).T * 0.25
    lo = t / (1 + np.exp(-t))
    gate = 1 / (1 + np.exp(-(lo @ f(m.up.weight).T))).reshape(xn.shape)
    inj = 2 / (1 + np.exp(-(xf @ f(m.inject.weight).T) * 0.25))
    return (gate * xn).mean(axis=2), inj


def _eager(m, h, monkeypatch):
    with monkeypatch.context() as mp:
        mp.setattr(q4, "_hc_float_kerns_cache", False)
        out = m(h)
        mx.eval(out)
    return out


def _err(got, ref):
    return float(np.abs(np.array(got.astype(mx.float32)) - ref).max() / np.abs(ref).max())


@pytest.mark.parametrize("rows", [1, 2, 4, 8])
@pytest.mark.parametrize("half", [mx.bfloat16, mx.float16])
@pytest.mark.parametrize("inject_f32", [False, True])
@pytest.mark.parametrize("h_f32", [False, True])
def test_fused_mixer_agrees_with_the_eager_chain(monkeypatch, rows, half, inject_f32, h_f32):
    m = _mixer(128, 32, half, mx.float32 if inject_f32 else half)
    h = mx.random.normal((1, rows, 4, 128)).astype(mx.float32 if h_f32 else half)
    assert m._hcfl_ok(h.dtype)
    mixed, inj = m(h)
    e_mixed, e_inj = _eager(m, h, monkeypatch)
    assert mixed.dtype == e_mixed.dtype and inj.dtype == e_inj.dtype
    assert mixed.shape == e_mixed.shape and inj.shape == e_inj.shape
    r_mixed, r_inj = _reference(m, h)
    assert _err(mixed, r_mixed) <= 2 * _err(e_mixed, r_mixed) + 1e-5
    assert _err(inj, r_inj) <= 2 * _err(e_inj, r_inj) + 1e-5


def test_fused_mixer_at_the_model_shape(monkeypatch):
    m = _mixer(2560, 320, mx.bfloat16, mx.bfloat16)
    h = mx.random.normal((1, 4, 4, 2560)).astype(mx.bfloat16)
    mixed, inj = m(h)
    e_mixed, e_inj = _eager(m, h, monkeypatch)
    r_mixed, r_inj = _reference(m, h)
    assert _err(mixed, r_mixed) <= 2 * _err(e_mixed, r_mixed) + 1e-5
    assert _err(inj, r_inj) <= 2 * _err(e_inj, r_inj) + 1e-5


def test_rows_batched_match_rows_alone():
    """A row's result does not depend on the rows beside it."""
    m = _mixer(128, 32, mx.bfloat16, mx.bfloat16)
    h = mx.random.normal((1, 4, 4, 128)).astype(mx.bfloat16)
    mixed, inj = m(h)
    for r in range(4):
        one_mixed, one_inj = m(h[:, r:r + 1])
        assert mx.array_equal(one_mixed[0, 0], mixed[0, r]).item()
        assert mx.array_equal(one_inj[0, 0], inj[0, r]).item()


def test_prefill_width_and_odd_shapes_keep_the_eager_chain(monkeypatch):
    m = _mixer(128, 32, mx.bfloat16, mx.bfloat16)
    calls = []
    monkeypatch.setattr(q4, "_hc_float_mix", lambda *a: calls.append(1))
    m(mx.random.normal((1, 9, 4, 128)).astype(mx.bfloat16))
    odd = _mixer(128, 30, mx.bfloat16, mx.bfloat16)
    assert not odd._hcfl_ok(mx.bfloat16)
    odd(mx.random.normal((1, 1, 4, 128)).astype(mx.bfloat16))
    assert not calls


def test_env_switch_turns_the_route_off(monkeypatch):
    monkeypatch.setenv("GMLX_Q4_HC_FLOAT_KERN", "0")
    monkeypatch.setattr(q4, "_hc_float_kerns_cache", None)
    m = _mixer(128, 32, mx.bfloat16, mx.bfloat16)
    assert q4._hc_float_kerns() is None
    assert not m._hcfl_ok(mx.bfloat16)
    mixed, _ = m(mx.random.normal((1, 1, 4, 128)).astype(mx.bfloat16))
    assert mixed.shape == (1, 1, 128)


def _spy_one_op(monkeypatch):
    real, shapes = q4._kq_hc_mix(), []

    @functools.wraps(real)
    def mix(h, *args, **kwargs):
        shapes.append(h.shape)
        return real(h, *args, **kwargs)

    monkeypatch.setattr(q4, "_kq_hc_mix", lambda: mix)
    return shapes


@pytest.mark.parametrize("rows", [8, 9, 16])
def test_a_decode_batch_takes_the_one_op_mixer_up_to_16_rows(monkeypatch, rows):
    """Each row of the batch gets what it gets alone."""
    m = _mixer(128, 32, mx.bfloat16, mx.float32)
    if q4._kq_hc_mix() is None or m._hcmix_types(mx.bfloat16) is None:
        pytest.skip("needs the kq one-op mixer for float weights")
    shapes = _spy_one_op(monkeypatch)
    h = mx.random.normal((rows, 1, 4, 128)).astype(mx.bfloat16)
    mixed, inj = m(h)
    assert shapes == [h.shape]
    for r in (0, rows - 1):
        one_mixed, one_inj = m(h[r:r + 1])
        assert mx.array_equal(one_mixed[0], mixed[r]).item()
        assert mx.array_equal(one_inj[0], inj[r]).item()


def _q8_mixer(D, LR, seed=0):
    """The mixer of a quantized file: q8_0 down and up, float32 inject,
    bf16 norm gain."""
    import mlx_kquant as kq
    from mlx_kquant.nn import KQuantLinear

    mx.random.seed(seed)
    m = q4.HyperConnection(D, 4, LR, 1e-6)
    K = 4 * D
    m.norm.weight = (1.0 + 0.1 * mx.random.normal((K,))).astype(mx.bfloat16)
    for name, (o, i), scale in (("down", (LR, K), 0.02), ("up", (K, LR), 0.05)):
        lin = KQuantLinear(i, o, bias=False, codec="q8_0")
        lin.weight = kq.quantize(scale * mx.random.normal((o, i)), "q8_0")[0]
        setattr(m, name, lin)
    m.inject.weight = 0.02 * mx.random.normal((4, K))
    m.eval()
    mx.eval(m.parameters())
    return m


@pytest.mark.parametrize("rows", [9, 16])
@pytest.mark.parametrize("shape", [(128, 32), (128, 64), (2048, 320)])
def test_a_quantized_decode_batch_agrees_with_the_three_ops(monkeypatch, rows,
                                                            shape):
    """Float32 streams over q8_0 weights, as a quantized file decodes: the
    one op at 9 to 16 rows against the norm, front and epilogue ops a row
    at a time. A rank that 64 divides (320 in the model) takes another
    epilogue kernel in the batch than a row alone. The mixed row is kept
    float32 here; its narrowing has its own test."""
    monkeypatch.setenv("GMLX_Q4_HC_MIX_NARROW", "0")
    m = _q8_mixer(*shape)
    if q4._kq_hc_mix() is None or m._hcmix_types(mx.float32) is None:
        pytest.skip("needs the kq one-op mixer")
    assert m._hclr_ok(mx.float32)
    shapes = _spy_one_op(monkeypatch)
    h = mx.random.normal((rows, 1, 4, shape[0]))
    mixed, inj = m(h)
    mx.eval(mixed, inj)
    assert shapes == [h.shape]
    norm, front, epi = q4._kq_hc()
    for r in range(rows):
        xn = norm(h[r:r + 1], m.norm.weight, m.norm.eps)
        lo, want_inj = front(xn, m.down.weight, m.inject.weight,
                             m.norm.weight.dtype)
        want = epi(lo, m.up.weight, xn)
        assert mixed[r].dtype == want.dtype and inj[r].dtype == want_inj.dtype
        for got, ref in ((mixed[r], want[0]), (inj[r], want_inj[0])):
            g = np.array(got.astype(mx.float32))
            w = np.array(ref.astype(mx.float32))
            assert np.abs(g - w).max() <= 1e-5 * np.abs(w).max()


def _read_by_casts(m):
    """Mark a mixer outside a layer as one whose readers all cast a
    float32 row to bfloat16."""
    m.__dict__["_hcmix_readers"] = (q4._VERIFY_EPOCH, True)
    return m


@pytest.mark.parametrize("rows", [1, 4, 16])
def test_a_mixer_narrows_the_mixed_row_of_float32_streams(monkeypatch, rows):
    """Where every reader casts: the row is the float32 row narrowed, and
    the inject scale is the same. GMLX_Q4_HC_MIX_NARROW=0 keeps the float32
    row, and so do a mixer outside a prepared layer and a float16 norm
    gain."""
    m = _read_by_casts(_q8_mixer(128, 64))
    if (q4._kq_hc_mix() is None or m._hcmix_types(mx.float32) is None
            or not q4._hc_mix_narrow()):
        pytest.skip("needs the kq one-op mixer with mixed_dtype")
    h = mx.random.normal((rows, 1, 4, 128))
    mixed, inj = m(h)
    assert mixed.dtype == mx.bfloat16 and inj.dtype == mx.float32
    monkeypatch.setenv("GMLX_Q4_HC_MIX_NARROW", "0")
    wide, wide_inj = m(h)
    assert wide.dtype == mx.float32
    assert mx.array_equal(mixed, wide.astype(mx.bfloat16)).item()
    assert mx.array_equal(inj, wide_inj).item()
    monkeypatch.delenv("GMLX_Q4_HC_MIX_NARROW")
    # bf16 streams (a prefill) keep their dtype either way
    assert m(h.astype(mx.bfloat16))[0].dtype == mx.bfloat16
    assert _q8_mixer(128, 64)(h)[0].dtype == mx.float32
    # The readers cast a float32 row to bfloat16, never float16.
    g = _read_by_casts(_q8_mixer(128, 64))
    g.norm.weight = g.norm.weight.astype(mx.float16)
    assert g._hcmix_types(mx.float32) is not None
    assert g(h)[0].dtype == mx.float32


@pytest.mark.parametrize("kind", ["batch", "seq", "grid"])
def test_wider_batches_and_verify_blocks_keep_their_path(monkeypatch, kind):
    m = _mixer(128, 32, mx.bfloat16, mx.float32)
    if q4._kq_hc_mix() is None or m._hcmix_types(mx.bfloat16) is None:
        pytest.skip("needs the kq one-op mixer for float weights")
    cap = q4._kq_hc_mix_max_rows()
    shape = (
        (cap + 1, 1)
        if kind == "batch"
        else ((1, cap + 1) if kind == "seq" else (3, cap // 3 + 1))
    )
    shapes = _spy_one_op(monkeypatch)
    mixed, _ = m(mx.random.normal((*shape, 4, 128)).astype(mx.bfloat16))
    mx.eval(mixed)
    assert not shapes and mixed.shape == (*shape, 128)
