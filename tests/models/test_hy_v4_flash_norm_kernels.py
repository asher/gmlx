"""Hy4-flash's norm kernels against the ops they replace: the add-norm
kernel (a MoE block's shared add, and the DFly2 drafter's residual adds,
in the norm's dispatch) bit for bit, and the trunk's last expand with the
head's mix and the final norm in the iHC dispatches, which fold the norm
into one rounding: no further from a float64 reference than the ops."""
from __future__ import annotations

import mlx.core as mx
import mlx.nn as nn
import numpy as np
import pytest

from gmlx.models.deepseek_v4.hyper_connection import HyperHead
from gmlx.models.hy_v4 import ihc_kernels
from gmlx.models.hy_v4 import model as hy4
from gmlx.models.hy_v4.model import IndependentHyperConnection
from gmlx.models.hy_v4_flash import model as hm
from gmlx.models.hy_v4_flash import norm_kernels
from test_hy_v4_flash_draft_kernels import READS, _bound
from test_hy_v4_flash_records import VOCAB, _model
from test_hy_v4_ihc_kernels import _args

HC, EPS, NEPS, MAG = 4, 1e-6, 1e-5, 2.0


@pytest.fixture(autouse=True)
def _on_gpu():
    if not mx.metal.is_available() or norm_kernels._kernel(False,
                                                           False) is None:
        pytest.skip("Metal kernels unavailable")
    prev = mx.default_device()
    mx.set_default_device(mx.gpu)
    yield
    mx.set_default_device(prev)


def _u(a) -> np.ndarray:
    return np.array(a.view(mx.uint16))


def _norm(d, dtype, eps=NEPS):
    norm = nn.RMSNorm(d, eps=eps)
    norm.weight = mx.random.uniform(0.5, 1.5, (d,)).astype(dtype)
    norm.eval()
    return norm


def _spy_kernel(monkeypatch):
    """Counts the calls that take the kernel."""
    took = []
    real = norm_kernels._eligible

    def spy(*a):
        ok = real(*a)
        took.append(ok)
        return ok
    monkeypatch.setattr(norm_kernels, "_eligible", spy)
    return took


@pytest.mark.parametrize("dtype", [mx.bfloat16, mx.float16])
@pytest.mark.parametrize("d,rows", [
    *((3072, n) for n in (1, 2, 3, 4, 5, 6, 7, 8, 33, 512)),
    (4096, 6), (1000, 6), (30, 6)])
def test_add_norm_gives_the_ops_bits(dtype, d, rows):
    # The deployed width at a decode step, each verify and draft block
    # width, and prefill chunks; the widest one threadgroup takes, widths
    # whose last thread holds part of a run of four. The MoE block's
    # routed and shared outputs, the drafter's residual, at a few eps,
    # against mx.fast.rms_norm and the add ops.
    mx.random.seed(d + rows)
    a = (mx.random.normal((1, rows, d)) * 0.7).astype(dtype)
    b = (mx.random.normal((1, rows, d)) * 0.3).astype(dtype)
    r = (mx.random.normal((1, rows, d)) * 2.0).astype(dtype)
    for eps in (1e-5, 1e-6):
        norm = _norm(d, dtype, eps)
        w = norm.weight

        def rms(x, w=w, eps=eps):
            return mx.fast.rms_norm(x, w, eps)

        for got, want in (
                (norm_kernels.add_norm(norm, a, b), rms(a + b)),
                (norm_kernels.add_norm(norm, a, b, resid=r), r + rms(a + b)),
                (norm_kernels.add_norm(norm, a, resid=r), r + rms(a))):
            assert got.shape == want.shape and got.dtype == want.dtype
            np.testing.assert_array_equal(_u(got), _u(want))


def test_add_norm_takes_the_ops_off_its_terms(monkeypatch):
    # The switch, a float32 weight (a norm the loader kept wide), unlike
    # shapes, a width past one threadgroup, a training norm.
    took = _spy_kernel(monkeypatch)
    a = mx.random.normal((1, 2, 64)).astype(mx.bfloat16)
    norm = _norm(64, mx.bfloat16)
    norm_kernels.add_norm(norm, a, a)
    assert took == [True]
    monkeypatch.setenv("GMLX_HY4_ADD_NORM", "0")
    norm_kernels.add_norm(norm, a, a)
    monkeypatch.delenv("GMLX_HY4_ADD_NORM")
    norm_kernels.add_norm(_norm(64, mx.float32), a, a)
    norm_kernels.add_norm(norm, a, a[:, :1])
    wide = mx.zeros((1, 1, 4100), dtype=mx.bfloat16)
    norm_kernels.add_norm(_norm(4100, mx.bfloat16), wide, wide)
    norm.train()
    norm_kernels.add_norm(norm, a, a)
    assert took == [True, False, False, False, False, False]


def _head(d, seed=5):
    mx.random.seed(seed)
    args = _args(hidden_size=d)
    hc = IndependentHyperConnection(args)
    hc.fn = mx.random.normal((2 * HC, HC * d)) * 0.02
    hc.base = mx.random.normal((2 * HC,)) * 0.1
    hc.scale = mx.random.uniform(0.5, 1.5, (2,))
    head = HyperHead(args)
    head.fn = mx.random.normal((HC, HC * d)) * 0.02
    head.base = mx.random.normal((HC,)) * 0.1
    head.scale = mx.random.uniform(0.5, 1.5, (1,))
    norm = _norm(d, mx.bfloat16)
    mx.eval(hc.parameters(), head.parameters(), norm.parameters())
    hc.eval()
    head.eval()
    return hc, head, norm


def _head_reference(h, head, w):
    """The head's mix and the final norm in float64 on streams ``h``."""
    y = np.array(h.astype(mx.float32)).astype(np.float64)
    flat = y.reshape(*y.shape[:-2], -1)
    z = flat / np.sqrt((flat ** 2).mean(-1, keepdims=True) + NEPS)
    m = z @ np.array(head.fn).astype(np.float64).T
    pre = 1 / (1 + np.exp(-(m * float(head.scale[0])
                            + np.array(head.base).astype(np.float64)))) + EPS
    c = (pre[..., None] * y).sum(-2)
    c = c / np.sqrt((c ** 2).mean(-1, keepdims=True) + NEPS)
    return c * np.array(w.astype(mx.float32)).astype(np.float64)


@pytest.mark.parametrize("rows", [1, 6, 40])
@pytest.mark.parametrize("d", [512, 64])
def test_the_close_with_the_head_is_no_worse_than_the_ops(rows, d):
    # A few rows staged and a prefill chunk's in one dispatch (512), and a
    # width the staged form does not tile (64).
    hc, head, norm = _head(d)
    resid = (mx.random.normal((1, rows, HC, d)) * 0.5).astype(mx.bfloat16)
    y = (mx.random.normal((1, rows, d)) * 0.5).astype(mx.bfloat16)
    post = mx.random.uniform(0.1, 2.0, (1, rows, HC))
    if not ihc_kernels.eligible(resid, HC, head.fn):
        pytest.skip("fused iHC route unavailable on this device")
    got = hc.expand_head(y, resid, post, head, norm)
    h = hc.expand(y, resid, post)
    ops = norm(head(h))
    mx.eval(got, h, ops)
    assert got.shape == ops.shape and got.dtype == ops.dtype
    ref = _head_reference(h, head, norm.weight)
    k_err = np.abs(np.array(got.astype(mx.float32)) - ref).max()
    o_err = np.abs(np.array(ops.astype(mx.float32)) - ref).max()
    assert k_err <= o_err * 1.5 + 1e-3, (k_err, o_err)


def test_the_head_switch_and_its_terms_take_the_ops(monkeypatch):
    hc, head, norm = _head(512)
    resid = (mx.random.normal((1, 3, HC, 512)) * 0.5).astype(mx.bfloat16)
    y = (mx.random.normal((1, 3, 512)) * 0.5).astype(mx.bfloat16)
    post = mx.random.uniform(0.1, 2.0, (1, 3, HC))
    calls = []
    real = ihc_kernels.expand_front_collapse
    monkeypatch.setattr(ihc_kernels, "expand_front_collapse",
                        lambda *a: (calls.append(a), real(*a))[1])
    hc.expand_head(y, resid, post, head, norm)
    assert len(calls) == 1
    # The head's mix padded with zero rows, its post half unread.
    fn_t, scale, base = calls[0][3:6]
    assert fn_t.shape == (HC * 512, 2 * HC)
    assert np.array_equal(np.array(fn_t[:, :HC]), np.array(head.fn.T))
    assert not np.array(fn_t[:, HC:]).any()
    assert float(scale[0]) == float(head.scale[0])
    np.testing.assert_array_equal(np.array(base[:HC]), np.array(head.base))
    # The switch and the iHC fuse switch; a float32 final norm (its output
    # float32 on the ops); a final norm at another eps than the head's mix.
    for env, other in (("GMLX_HY4_HEAD_KERNEL", norm),
                       ("GMLX_HY4_IHC_FUSE", norm),
                       (None, _norm(512, mx.float32)),
                       (None, _norm(512, mx.bfloat16, eps=1e-6))):
        if env:
            monkeypatch.setenv(env, "0")
        got = hc.expand_head(y, resid, post, head, other)
        if env:
            monkeypatch.delenv(env)
        want = other(head(hc.expand(y, resid, post)))
        assert len(calls) == 1
        assert got.dtype == want.dtype
        np.testing.assert_array_equal(np.array(got.astype(mx.float32)),
                                      np.array(want.astype(mx.float32)))


def test_the_head_mix_follows_its_arrays():
    hc, head, _ = _head(64)
    first = hy4._head_mix(head)
    assert hy4._head_mix(head)[0] is first[0]
    head.fn = head.fn * 2
    again = hy4._head_mix(head)
    assert again[0] is not first[0]
    np.testing.assert_array_equal(np.array(again[0][:, :HC]),
                                  np.array(head.fn.T))


def _forward(model, ids):
    cache = model.make_cache()
    out = model(mx.array([ids[:12]]), cache)
    outs = [out]
    for a in range(12, len(ids), 3):
        outs.append(model(mx.array([ids[a:a + 3]]), cache))
    mx.eval(outs)
    return [np.array(o.astype(mx.float32)) for o in outs]


def test_the_trunk_adds_each_moe_in_its_norm_and_ends_in_the_head(
        monkeypatch):
    model = _model()
    ids = [int(v) for v in np.random.default_rng(5).integers(0, VOCAB - 1,
                                                              18)]
    layers = model.model.layers
    moe = sum(isinstance(layer.mlp, hm.HyV4FlashMoE) for layer in layers)
    took = _spy_kernel(monkeypatch)
    heads = []
    real = IndependentHyperConnection.expand_head
    monkeypatch.setattr(IndependentHyperConnection, "expand_head",
                        lambda *a: (heads.append(1), real(*a))[1])
    got = _forward(model, ids)
    # A prefill chunk and two verify blocks: each MoE layer's norm takes
    # the kernel, and each call ends in the head's close.
    assert took == [True] * (3 * moe) and len(heads) == 3
    monkeypatch.setenv("GMLX_HY4_ADD_NORM", "0")
    want = _forward(model, ids)
    for g, w in zip(got, want):
        assert np.isfinite(g).all()
        np.testing.assert_array_equal(g, w)


def test_a_wrapped_moe_call_runs_whole(monkeypatch):
    # A wrap of the MoE block's call on the class (a spy, a LoRA hook) is
    # not the block's own call: the trunk runs it and norms its output.
    model = _model()
    ids = [int(v) for v in np.random.default_rng(6).integers(0, VOCAB - 1,
                                                              15)]
    moe = sum(isinstance(layer.mlp, hm.HyV4FlashMoE)
              for layer in model.model.layers)
    want = _forward(model, ids)
    took = _spy_kernel(monkeypatch)
    calls = []
    real = hm.HyV4FlashMoE.__call__

    def wrapped(self, x):
        calls.append(1)
        return real(self, x)
    monkeypatch.setattr(hm.HyV4FlashMoE, "__call__", wrapped)
    got = _forward(model, ids)
    assert len(calls) == 2 * moe and took == []
    for g, w in zip(got, want):
        np.testing.assert_array_equal(g, w)


def test_a_draft_block_adds_in_its_norms(monkeypatch):
    lm, drafter, cache = _bound()
    took = _spy_kernel(monkeypatch)
    mx.random.seed(4)
    h_prev = mx.random.normal((1, 1, lm.args.hidden_size)).astype(
        mx.bfloat16)
    anchor_tok = mx.array([5], dtype=mx.int32)

    def block():
        anchor = drafter._anchor()
        ctxs = [drafter._context(i, anchor) for i in range(len(READS))]
        h = drafter.block_hidden(anchor_tok, h_prev, ctxs, anchor)
        mx.eval(h)
        return np.array(h.astype(mx.float32))

    got = block()
    # The attention's residual add and the MoE's two adds, each layer.
    assert took == [True] * (2 * len(READS))
    monkeypatch.setenv("GMLX_HY4_ADD_NORM", "0")
    np.testing.assert_array_equal(got, block())


def _ihc(d):
    mx.random.seed(5)
    hc = IndependentHyperConnection(_args(hidden_size=d))
    hc.fn = mx.random.normal((2 * HC, HC * d)) * 0.02
    hc.base = mx.random.normal((2 * HC,)) * 0.1
    hc.scale = mx.random.uniform(0.5, 1.5, (2,))
    mx.eval(hc.parameters())
    hc.eval()
    return hc


def _staged_spy(monkeypatch):
    """Counts the calls of the staged expand kernel that norms y."""
    calls = []
    ks = ihc_kernels._staged_kernels
    real = ks[3]
    monkeypatch.setattr(ihc_kernels, "_staged_kernels", (
        *ks[:3], lambda **kw: (calls.append(1), real(**kw))[1]))
    return calls


@pytest.mark.parametrize("dtype", [mx.bfloat16, mx.float16])
@pytest.mark.parametrize("d,rows", [
    *((3072, n) for n in (1, 2, 3, 4, 5, 6, 8)),
    (4096, 1), (1152, 3), (128, 2)])
def test_the_attention_norm_in_the_expand_gives_the_ops_bits(
        monkeypatch, dtype, d, rows):
    # The attention's post_norm in the staged expand's first dispatch:
    # the streams, the normed collapse and the gates are the bits of the
    # norm's own dispatch then the expand. The deployed width at a decode
    # step and each verify width; the widest a norm takes in one
    # threadgroup; widths whose runs of 128 the two simdgroups split
    # unevenly, and a width of one run.
    hc = _ihc(d)
    calls = _staged_spy(monkeypatch)
    mx.random.seed(d + rows)
    resid = (mx.random.normal((1, rows, HC, d)) * 0.5).astype(dtype)
    a = (mx.random.normal((1, rows, d)) * 3.0).astype(dtype)
    post = mx.random.uniform(0.1, 2.0, (1, rows, HC))
    norm = _norm(d, dtype)
    for eps in (1e-5, 1e-6):
        pn = _norm(d, dtype, eps)
        got = hc.expand_pre_norm(a, resid, post, norm, y_norm=pn)
        want = hc.expand_pre_norm(pn(a), resid, post, norm)
        mx.eval(*got, *want)
        for g, w in zip(got, want):
            assert g.shape == w.shape and g.dtype == w.dtype
            assert mx.array_equal(g, w).item()
    assert len(calls) == 2


def test_the_attention_norm_sums_the_row_as_mlx_does(monkeypatch):
    # One summation order off mlx's (lanes reading strided, the simdgroup
    # sums added in a loop) moves the normed row by an ulp of float32,
    # which flips a 16-bit rounding of the output on about one seed in
    # three to seven at 8 rows of 3072: 64 seeds see it.
    hc = _ihc(3072)
    calls = _staged_spy(monkeypatch)
    norm = _norm(3072, mx.float16)
    for seed in range(64):
        mx.random.seed(seed)
        resid = (mx.random.normal((1, 8, HC, 3072)) * 0.5).astype(mx.float16)
        a = (mx.random.normal((1, 8, 3072)) * 3.0).astype(mx.float16)
        post = mx.random.uniform(0.1, 2.0, (1, 8, HC))
        pn = _norm(3072, mx.float16, 1e-6)
        got = hc.expand_pre_norm(a, resid, post, norm, y_norm=pn)
        want = hc.expand_pre_norm(pn(a), resid, post, norm)
        for g, w in zip(got, want):
            assert mx.array_equal(g, w).item(), seed
    assert len(calls) == 64


def test_the_attention_norm_takes_its_dispatch_off_its_terms(monkeypatch):
    # The switch, the iHC fuse switch, more rows than the staged form
    # takes, a width the staged form does not tile, a float32 weight, a
    # training norm: the norm's own dispatch, the same bits.
    calls = _staged_spy(monkeypatch)

    def check(d, rows, pn_dtype=mx.bfloat16, train=False):
        hc = _ihc(d)
        resid = (mx.random.normal((1, rows, HC, d)) * 0.5).astype(
            mx.bfloat16)
        a = mx.random.normal((1, rows, d)).astype(mx.bfloat16)
        post = mx.random.uniform(0.1, 2.0, (1, rows, HC))
        norm, pn = _norm(d, mx.bfloat16), _norm(d, pn_dtype)
        if train:
            pn.train()
        got = hc.expand_pre_norm(a, resid, post, norm, y_norm=pn)
        want = hc.expand_pre_norm(pn(a), resid, post, norm)
        for g, w in zip(got, want):
            assert g.dtype == w.dtype and mx.array_equal(g, w).item()

    check(512, 2)
    assert len(calls) == 1
    for env in ("GMLX_HY4_POST_NORM_FOLD", "GMLX_HY4_IHC_FUSE"):
        monkeypatch.setenv(env, "0")
        check(512, 2)
        monkeypatch.delenv(env)
    check(512, 9)
    check(64, 2)
    check(512, 2, pn_dtype=mx.float32)
    check(512, 2, train=True)
    assert len(calls) == 1


def test_a_decode_step_norms_the_attention_in_the_expand(monkeypatch):
    # Each layer's post_norm leaves its own dispatch at a decode step and
    # a verify block; a prefill chunk keeps it. The logits keep their bits.
    # The records tests' model at a width the staged iHC form tiles.
    import dataclasses

    import test_hy_v4_flash_records as rec

    args = rec._args
    monkeypatch.setattr(rec, "_args", lambda: dataclasses.replace(
        args(), hidden_size=128))
    model = rec._model()
    ids = [int(v) for v in np.random.default_rng(8).integers(0, VOCAB - 1,
                                                              16)]
    post_norms = {id(layer.self_attn.post_norm)
                  for layer in model.model.layers}
    normed = []
    real = nn.RMSNorm.__call__
    monkeypatch.setattr(nn.RMSNorm, "__call__", lambda self, x: (
        normed.append(id(self) in post_norms), real(self, x))[1])
    calls = _staged_spy(monkeypatch)

    def run():
        cache = model.make_cache()
        outs = [model(mx.array([ids[:12]]), cache)]
        outs.append(model(mx.array([ids[12:13]]), cache))
        outs.append(model(mx.array([ids[13:16]]), cache))
        mx.eval(outs)
        return [np.array(o.astype(mx.float32)) for o in outs]

    n = len(model.model.layers)
    got = run()
    assert sum(normed) == n and len(calls) == 2 * n
    normed.clear()
    monkeypatch.setenv("GMLX_HY4_POST_NORM_FOLD", "0")
    want = run()
    assert sum(normed) == 3 * n and len(calls) == 2 * n
    for g, w in zip(got, want):
        assert np.isfinite(g).all()
        np.testing.assert_array_equal(g, w)
