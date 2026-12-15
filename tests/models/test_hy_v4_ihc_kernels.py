#!/usr/bin/env python3
"""The fused iHC route against the ops path it replaces.

The kernels are not bit-identical: the reduction order differs and the
folded sublayer norm rounds once where the ops path rounds twice. Both
differences move toward the fp32 reference, so the gate is that the kernel
is no further from that reference than the ops path is.
"""

from __future__ import annotations

import mlx.core as mx
import mlx.nn as nn
import numpy as np
import pytest

from gmlx.models.hy_v4 import ihc_kernels
from gmlx.models.hy_v4.model import IndependentHyperConnection, ModelArgs

D = 512
HC = 4
EPS = 1e-6
NEPS = 1e-5
MAG = 2.0


def _args(**kw):
    base = dict(
        model_type="hy_v4", vocab_size=32, hidden_size=D, intermediate_size=8,
        moe_intermediate_size=8, num_hidden_layers=2, num_attention_heads=4,
        q_lora_rank=8, kv_lora_rank=8, qk_nope_head_dim=4, qk_rope_head_dim=4,
        v_head_dim=4, n_routed_experts=4, num_experts_per_tok=2,
        n_shared_experts=1, first_k_dense_replace=1, rms_norm_eps=NEPS,
        hc_mult=HC, hc_eps=EPS, hc_magnitude=MAG)
    base.update(kw)
    return ModelArgs(**base)


def _make_hc_and_norm(width=D):
    mx.random.seed(4)
    hc = IndependentHyperConnection(_args(hidden_size=width))
    hc.fn = mx.random.normal((2 * HC, HC * width)) * 0.02
    hc.base = mx.random.normal((2 * HC,)) * 0.1
    hc.scale = mx.random.uniform(0.5, 1.5, (2,))
    norm = nn.RMSNorm(width, eps=NEPS)
    norm.weight = mx.random.uniform(0.5, 1.5, (width,))
    mx.eval(hc.parameters(), norm.parameters())
    hc.eval()  # the kernels serve inference only, as after a load
    return hc, norm


@pytest.fixture
def hc_and_norm():
    return _make_hc_and_norm()


def _reference(x, fn, base, scale, w):
    """The cycle in float64: collapse, then the sublayer norm."""
    y = np.array(x.astype(mx.float32)).astype(np.float64)
    flat = y.reshape(*y.shape[:-2], -1)
    z = flat / np.sqrt((flat ** 2).mean(-1, keepdims=True) + NEPS)
    m = z @ np.array(fn).astype(np.float64).T
    b, s = np.array(base).astype(np.float64), np.array(scale).astype(
        np.float64)
    pre = 1 / (1 + np.exp(-(m[..., :HC] * s[0] + b[:HC]))) + EPS
    post = MAG / (1 + np.exp(-(m[..., HC:] * s[1] + b[HC:]))) + EPS
    c = (pre[..., None] * y).sum(-2)
    c = c / np.sqrt((c ** 2).mean(-1, keepdims=True) + NEPS)
    return c * np.array(w).astype(np.float64), post


@pytest.mark.parametrize("length", [1, 7, 64])
def test_fused_collapse_is_no_worse_than_the_ops_path(hc_and_norm, length):
    hc, norm = hc_and_norm
    x = (mx.random.normal((1, length, HC, D)) * 0.5).astype(mx.bfloat16)
    mx.eval(x)
    if not ihc_kernels.eligible(x, HC):
        pytest.skip("fused iHC route unavailable on this device")

    kc, kp = hc.pre_norm(x, norm)
    oc, op = hc.pre(x)
    oc = norm(oc)
    mx.eval(kc, kp, oc, op)
    ref_c, ref_p = _reference(x, hc.fn, hc.base, hc.scale, norm.weight)

    k_err = np.abs(np.array(kc.astype(mx.float32)) - ref_c).max()
    o_err = np.abs(np.array(oc.astype(mx.float32)) - ref_c).max()
    assert k_err <= o_err * 1.5 + 1e-3, (
        f"fused collapse drifted from the reference: {k_err:.3e} vs the "
        f"ops path's {o_err:.3e}")
    assert np.abs(np.array(kp) - ref_p).max() < 1e-5


@pytest.mark.parametrize("length", [1, 7, 64])
def test_fused_expand_is_no_worse_than_the_ops_path(hc_and_norm, length):
    hc, _ = hc_and_norm
    resid = (mx.random.normal((1, length, HC, D)) * 0.5).astype(mx.bfloat16)
    y = (mx.random.normal((1, length, D)) * 0.5).astype(mx.bfloat16)
    post = mx.random.uniform(0.0, 2.0, (1, length, HC))
    mx.eval(resid, y, post)
    if not ihc_kernels.eligible(resid, HC):
        pytest.skip("fused iHC route unavailable on this device")

    fused = ihc_kernels.expand(y, resid, post)
    ops = (resid.astype(mx.float32)
           + post[..., None] * y.astype(mx.float32)[..., None, :]
           ).astype(resid.dtype)
    mx.eval(fused, ops)
    # The kernel fuses the multiply and the add, so it rounds once where the
    # ops path rounds twice and a few results land one ulp apart.
    ref = (np.array(resid.astype(mx.float32)).astype(np.float64)
           + np.array(post).astype(np.float64)[..., None]
           * np.array(y.astype(mx.float32)).astype(np.float64)[..., None, :])
    k_err = np.abs(np.array(fused.astype(mx.float32)) - ref).max()
    o_err = np.abs(np.array(ops.astype(mx.float32)) - ref).max()
    assert k_err <= o_err


def test_a_float32_sublayer_output_on_bf16_streams_takes_the_ops_path(
        hc_and_norm):
    """An FFN left in float32 under bf16 streams: the expand kernel reads
    the streams in the output's type, so the ops path takes it."""
    hc, _ = hc_and_norm
    resid = (mx.random.normal((1, 3, HC, D)) * 0.5).astype(mx.bfloat16)
    y = mx.random.normal((1, 3, D)) * 0.5
    post = mx.random.uniform(0.0, 2.0, (1, 3, HC))
    if not ihc_kernels.eligible(resid, HC):
        pytest.skip("no Metal device")
    got = hc.expand(y, resid, post)
    want = (resid.astype(mx.float32)
            + post[..., None] * y[..., None, :]).astype(resid.dtype)
    assert got.dtype == resid.dtype
    assert mx.array_equal(got, want).item()


def test_a_mix_stored_in_16_bits_takes_the_ops_path(hc_and_norm):
    """The collapses read the mix ``fn`` as float32: one a file stores in
    a 16-bit type takes the ops path."""
    hc, norm = hc_and_norm
    hc.fn = hc.fn.astype(mx.bfloat16)
    resid = (mx.random.normal((1, 3, HC, D)) * 0.5).astype(mx.bfloat16)
    y = (mx.random.normal((1, 3, D)) * 0.5).astype(mx.bfloat16)
    post = mx.random.uniform(0.0, 2.0, (1, 3, HC))
    if not ihc_kernels.eligible(resid, HC):
        pytest.skip("no Metal device")
    for x, (c, p) in ((resid, hc.pre_norm(resid, norm)),
                      (None, hc.expand_pre_norm(y, resid, post, norm)[1:])):
        x = hc.expand(y, resid, post) if x is None else x
        ref_c, ref_p = _reference(x, hc.fn.astype(mx.float32), hc.base,
                                  hc.scale, norm.weight)
        oc, op = hc.pre(x)
        o_err = np.abs(np.array(norm(oc).astype(mx.float32)) - ref_c).max()
        err = np.abs(np.array(c.astype(mx.float32)) - ref_c).max()
        assert err <= o_err * 1.5 + 1e-3, (err, o_err)
        o_err = np.abs(np.array(op) - ref_p).max()
        err = np.abs(np.array(p) - ref_p).max()
        assert err <= o_err * 1.5 + 1e-5, (err, o_err)


def test_the_env_flag_returns_the_ops_path(monkeypatch, hc_and_norm):
    hc, norm = hc_and_norm
    x = (mx.random.normal((1, 4, HC, D)) * 0.5).astype(mx.bfloat16)
    mx.eval(x)
    monkeypatch.setattr(ihc_kernels, "_HC_ENABLED", False)
    assert not ihc_kernels.eligible(x, HC)
    collapsed, post = hc.pre_norm(x, norm)
    ref_c, _ = hc.pre(x)
    mx.eval(collapsed, post, ref_c)
    assert mx.array_equal(collapsed, norm(ref_c))


@pytest.mark.parametrize("dtype", [mx.float16, mx.bfloat16])
def test_a_mixer_cast_off_float32_takes_the_ops(hc_and_norm, dtype):
    """set_dtype casts the mixer's fn, base and scale with the rest of a
    model. The collapse kernels read them as float32, past the end of fn,
    and the collapsed input moved from run to run."""
    hc, norm = hc_and_norm
    hc.set_dtype(dtype)
    assert hc.fn.dtype == hc.base.dtype == hc.scale.dtype == dtype
    x = (mx.random.normal((1, 7, HC, D)) * 0.5).astype(mx.float16)
    y = (mx.random.normal((1, 7, D)) * 0.5).astype(mx.float16)
    post = mx.random.uniform(0.0, 2.0, (1, 7, HC))
    mx.eval(x, y, post)
    if not ihc_kernels.eligible(x, HC):
        pytest.skip("fused iHC route unavailable on this device")

    collapsed, got_post = hc.pre_norm(x, norm)
    ref_c, ref_p = hc.pre(x)
    assert mx.array_equal(collapsed, norm(ref_c)).item()
    assert mx.array_equal(got_post, ref_p).item()

    h, collapsed, got_post = hc.expand_pre_norm(y, x, post, norm)
    ref_c, ref_p = hc.pre(h)
    assert mx.array_equal(collapsed, norm(ref_c)).item()
    assert mx.array_equal(got_post, ref_p).item()
    assert not ihc_kernels.eligible(x, HC, hc._mixer())


@pytest.mark.parametrize("dtype", [mx.float32, mx.int8])
def test_only_half_precision_streams_take_the_kernel(dtype):
    x = mx.zeros((1, 2, HC, D), dtype=dtype)
    assert not ihc_kernels.eligible(x, HC)


def test_other_stream_counts_take_the_ops_path():
    # The kernels unroll four streams by name (p0..p3, x_row0..3).
    x = mx.zeros((1, 2, 2, D), dtype=mx.bfloat16)
    assert not ihc_kernels.eligible(x, 2)


def test_a_width_the_float4_loads_cannot_cover_is_declined():
    x = mx.zeros((1, 2, HC, 12), dtype=mx.bfloat16)
    assert not ihc_kernels.eligible(x, HC)


@pytest.mark.parametrize("length", [1, 37])
@pytest.mark.parametrize("dtype", [mx.bfloat16, mx.float16])
def test_expand_and_collapse_in_one_dispatch_give_the_two_kernels_bits(
        hc_and_norm, length, dtype):
    hc, norm = hc_and_norm
    resid = mx.random.normal((2, length, HC, D)).astype(dtype)
    y = mx.random.normal((2, length, D)).astype(dtype)
    post = mx.random.uniform(0.0, 2.0, (2, length, HC))
    if not ihc_kernels.eligible(resid, HC):
        pytest.skip("no Metal device")
    h = hc.expand(y, resid, post)
    x, post_next = hc.pre_norm(h, norm)
    got = hc.expand_pre_norm(y, resid, post, norm)
    for a, b in zip(got, (h, x, post_next)):
        assert a.dtype == b.dtype and a.shape == b.shape
        assert mx.array_equal(a, b).item()


@pytest.mark.parametrize("width", [D, 6144])  # 6144 is full Hy4's width
@pytest.mark.parametrize("length", [1, 4, 8])
@pytest.mark.parametrize("dtype", [mx.bfloat16, mx.float16])
def test_a_few_rows_staged_match_the_one_dispatch_form(
        monkeypatch, width, length, dtype):
    """Up to 8 rows run as two dispatches spread over threadgroups. The
    streams keep their bits; the collapse and the gates part from the
    one-dispatch form by the order of their sums alone."""
    hc, norm = _make_hc_and_norm(width)
    resid = (mx.random.normal((1, length, HC, width)) * 0.5).astype(dtype)
    y = (mx.random.normal((1, length, width)) * 0.5).astype(dtype)
    post = mx.random.uniform(0.0, 2.0, (1, length, HC))
    mx.eval(resid, y, post)
    if not ihc_kernels.eligible(resid, HC):
        pytest.skip("no Metal device")
    assert ihc_kernels._staged(1, length, HC, width)
    assert not ihc_kernels._staged(1, 9, HC, width)
    staged = hc.expand_pre_norm(y, resid, post, norm)
    mx.eval(*staged)
    monkeypatch.setenv("GMLX_HY4_IHC_STAGED", "0")
    assert not ihc_kernels._staged(1, length, HC, width)
    single = hc.expand_pre_norm(y, resid, post, norm)
    mx.eval(*single)

    assert mx.array_equal(staged[0], single[0]).item()
    assert np.abs(np.array(staged[2]) - np.array(single[2])).max() < 1e-5
    ref_c, ref_p = _reference(
        single[0], hc.fn, hc.base, hc.scale, norm.weight)
    s_err = np.abs(np.array(staged[1].astype(mx.float32)) - ref_c).max()
    o_err = np.abs(np.array(single[1].astype(mx.float32)) - ref_c).max()
    assert s_err <= o_err * 1.25 + 1e-4, (s_err, o_err)
    assert np.abs(np.array(staged[2]) - ref_p).max() < 1e-5


@pytest.mark.parametrize("dtype", [mx.bfloat16, mx.float16])
def test_staged_norm_holds_when_the_streams_nearly_cancel(monkeypatch, dtype):
    """The staged form takes the collapsed row's sum of squares from the
    stream Gram terms. Streams in opposed pairs leave a collapse far
    smaller than each stream, the case where those terms cancel."""
    hc, norm = _make_hc_and_norm(6144)
    a = mx.random.normal((1, 1, 1, 6144))
    b = mx.random.normal((1, 1, 1, 6144))
    n = mx.random.normal((1, 1, HC, 6144)) * 0.01
    x = (mx.concatenate([a, -a, b, -b], axis=2) + n).astype(dtype)
    mx.eval(x)
    if not ihc_kernels.eligible(x, HC):
        pytest.skip("no Metal device")
    assert ihc_kernels._staged(1, 1, HC, 6144)
    staged = hc.pre_norm(x, norm)
    mx.eval(*staged)
    monkeypatch.setenv("GMLX_HY4_IHC_STAGED", "0")
    single = hc.pre_norm(x, norm)
    mx.eval(*single)

    ref_c, _ = _reference(x, hc.fn, hc.base, hc.scale, norm.weight)
    s_err = np.abs(np.array(staged[0].astype(mx.float32)) - ref_c).max()
    o_err = np.abs(np.array(single[0].astype(mx.float32)) - ref_c).max()
    assert s_err <= o_err * 1.25 + 1e-4, (s_err, o_err)
