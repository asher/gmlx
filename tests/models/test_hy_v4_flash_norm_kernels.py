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
    if not ihc_kernels.eligible(resid, HC, (head.fn,)):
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
    # A loaded scale or base, with fn the same array, rebuilds it too.
    head.scale = head.scale * 2
    scaled = hy4._head_mix(head)
    assert float(scaled[1][0]) == float(head.scale[0])
    head.base = head.base + 1
    based = hy4._head_mix(head)
    np.testing.assert_array_equal(np.array(based[2][:HC]),
                                  np.array(head.base))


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


def _kq_proj(k, n, codec="q8_0", seed=0):
    kq = pytest.importorskip("mlx_kquant")
    if not hasattr(kq, "quantized_matmul_rms_norm"):
        pytest.skip("kq has no quantized_matmul_rms_norm")
    from mlx_kquant.nn import KQuantLinear

    rng = np.random.default_rng(seed + n + k)
    w, _ = kq.quantize(mx.array(
        (rng.standard_normal((n, k)) * 0.05).astype(np.float32)), codec)
    proj = KQuantLinear(k, n, False, codec)
    proj.weight = w
    return proj


def _proj_spy(monkeypatch):
    """Counts the calls that take kq's op."""
    took = []
    op, cls = norm_kernels._proj_norm_op()

    def spy(*a):
        took.append((a[0].size // a[0].shape[-1], a[0].dtype))
        return op(*a)
    monkeypatch.setattr(norm_kernels, "_proj_norm_op", lambda: (spy, cls))
    return took


def _kq_kernels(fn):
    kq = pytest.importorskip("mlx_kquant")
    mx.eval(fn())
    mx.synchronize()
    kq.encoder_trace_begin()
    y = fn()
    mx.async_eval(y)
    lines = kq.encoder_trace_end()
    mx.eval(y)
    return [ln[4:] for ln in lines if ln.startswith("pso ")]


@pytest.mark.parametrize("dtype", [mx.bfloat16, mx.float16])
@pytest.mark.parametrize("k,n", [(4096, 1024), (512, 32), (256, 130)])
def test_the_query_norm_in_the_projection_gives_the_ops_bits(dtype, k, n):
    # The deployed query projection (4096 to 1024), the test model's, and
    # a row whose last run of 128 is partial; one row and three.
    proj = _kq_proj(k, n)
    for eps in (1e-6, 1e-5):
        norm = _norm(n, dtype, eps)
        for seed, shape in ((1, (1, 1, k)), (2, (1, 3, k)), (3, (1, k))):
            x = mx.random.normal(shape, key=mx.random.key(seed)).astype(dtype)
            got = norm_kernels.proj_norm(proj, norm, x)
            want = norm(proj(x))
            mx.eval(got, want)
            assert got.dtype == want.dtype and got.shape == want.shape
            assert (_u(got) == _u(want)).all(), (eps, shape)
    x = mx.random.normal((1, 1, k), key=mx.random.key(4)).astype(dtype)
    names = _kq_kernels(lambda: norm_kernels.proj_norm(proj, norm, x))
    assert len(names) == 1 and "qmv_splitk_norm" in names[0], names


def test_the_query_norm_sums_the_row_as_mlx_does():
    # An order off rms_single_row's flips a 16-bit rounding on a few seeds
    # in a hundred.
    proj = _kq_proj(4096, 1024)
    norm = _norm(1024, mx.float16, 1e-6)
    for seed in range(64):
        x = mx.random.normal((1, 1, 4096),
                             key=mx.random.key(seed)).astype(mx.float16)
        got = norm_kernels.proj_norm(proj, norm, x)
        want = norm(proj(x))
        mx.eval(got, want)
        assert (_u(got) == _u(want)).all(), seed


def test_the_query_norm_takes_the_ops_off_its_terms(monkeypatch):
    took = _proj_spy(monkeypatch)
    x = mx.random.normal((1, 1, 512), key=mx.random.key(5))

    def check(proj, norm, xt=mx.bfloat16, train=False):
        if train:
            norm.train()
        got = norm_kernels.proj_norm(proj, norm, x.astype(xt))
        want = norm(proj(x.astype(xt)))
        mx.eval(got, want)
        np.testing.assert_array_equal(np.array(got.astype(mx.float32)),
                                      np.array(want.astype(mx.float32)))

    check(_kq_proj(512, 32), _norm(32, mx.bfloat16))
    assert len(took) == 1
    took.clear()
    lin = nn.Linear(512, 32, bias=False)
    lin.weight = lin.weight.astype(mx.bfloat16)
    check(lin, _norm(32, mx.bfloat16))
    check(_kq_proj(512, 32, "q4_k"), _norm(32, mx.bfloat16))
    biased = _kq_proj(512, 32)
    biased.bias = mx.zeros((32,), mx.bfloat16)
    check(biased, _norm(32, mx.bfloat16))
    check(_kq_proj(512, 32), _norm(32, mx.float32))
    check(_kq_proj(512, 32), _norm(32, mx.float32), xt=mx.float32)
    check(_kq_proj(512, 32), _norm(32, mx.bfloat16), train=True)
    monkeypatch.setenv("GMLX_HY4_QA_NORM_FOLD", "0")
    check(_kq_proj(512, 32), _norm(32, mx.bfloat16))
    assert took == []


def test_a_decode_step_norms_the_query_in_its_projection(monkeypatch):
    # With each layer's query projection in q8_0, every call takes kq's op,
    # which runs one row (a decode step) as one dispatch (the test above)
    # and more rows as its two ops. The logits keep their bits.
    import dataclasses

    import test_hy_v4_flash_records as rec

    args = rec._args
    monkeypatch.setattr(rec, "_args", lambda: dataclasses.replace(
        args(), hidden_size=256))
    model = rec._model()
    for i, layer in enumerate(model.model.layers):
        attn = layer.self_attn
        attn.q_a_proj = _kq_proj(256, attn.q_a_layernorm.weight.shape[0],
                                 seed=i)
    took = _proj_spy(monkeypatch)
    ids = [int(v) for v in np.random.default_rng(9).integers(0, VOCAB - 1,
                                                              16)]

    def run():
        cache = model.make_cache()
        outs = [model(mx.array([ids[:12]]), cache)]
        outs.append(model(mx.array([ids[12:13]]), cache))
        outs.append(model(mx.array([ids[13:16]]), cache))
        mx.eval(outs)
        return [np.array(o.astype(mx.float32)) for o in outs]

    n = len(model.model.layers)
    got = run()
    assert len(took) == 3 * n
    assert sorted(set(took), key=str) == sorted(
        {(12, mx.bfloat16), (1, mx.bfloat16), (3, mx.bfloat16)}, key=str)
    assert sum(rows == 1 for rows, _ in took) == n
    took.clear()
    monkeypatch.setenv("GMLX_HY4_QA_NORM_FOLD", "0")
    want = run()
    assert took == []
    for g, w in zip(got, want):
        assert np.isfinite(g).all()
        np.testing.assert_array_equal(g, w)


def _pair_spy(monkeypatch):
    """Counts the calls that take kq's pair op."""
    kq = pytest.importorskip("mlx_kquant")
    if not hasattr(kq, "quantized_matmul_rms_norm_pair"):
        pytest.skip("kq has no quantized_matmul_rms_norm_pair")
    took = []
    op, cls = norm_kernels._proj_norm_pair_op()

    def spy(*a):
        took.append(a[0].size // a[0].shape[-1])
        return op(*a)
    monkeypatch.setattr(norm_kernels, "_proj_norm_pair_op",
                        lambda: (spy, cls))
    return took


@pytest.mark.parametrize("dtype", [mx.bfloat16, mx.float16])
@pytest.mark.parametrize("k,n,n2", [(4096, 1024, 576), (512, 32, 34)])
def test_the_query_and_key_rows_in_one_dispatch_give_the_ops_bits(
        monkeypatch, dtype, k, n, n2):
    # The deployed q_a and kv_a projections (4096 to 1024 and 576) and a
    # small pair: one row is one dispatch with the bits of proj_norm and
    # kv_a's matmul; two rows take the two ops, with the same bits.
    took = _pair_spy(monkeypatch)
    proj, proj2 = _kq_proj(k, n), _kq_proj(k, n2, seed=1)
    norm = _norm(n, dtype, 1e-6)
    for seed, shape in ((1, (1, 1, k)), (2, (1, 2, k))):
        x = mx.random.normal(shape, key=mx.random.key(seed)).astype(dtype)
        got = norm_kernels.proj_norm_pair(proj, norm, proj2, x)
        want = (norm(proj(x)), proj2(x))
        mx.eval(got, want)
        for g, w in zip(got, want):
            assert g.dtype == w.dtype and g.shape == w.shape
            assert (_u(g) == _u(w)).all(), shape
    assert took == [1, 2]
    x = mx.random.normal((1, 1, k), key=mx.random.key(3)).astype(dtype)
    one = _kq_kernels(
        lambda: norm_kernels.proj_norm_pair(proj, norm, proj2, x))
    assert len(one) == 1, one
    x = mx.random.normal((1, 2, k), key=mx.random.key(4)).astype(dtype)
    two = _kq_kernels(
        lambda: norm_kernels.proj_norm_pair(proj, norm, proj2, x))
    assert len(two) > 1 and one[0] not in two, two


def test_the_query_and_key_pair_takes_the_ops_off_its_terms(monkeypatch):
    took = _pair_spy(monkeypatch)
    x = mx.random.normal((1, 1, 512), key=mx.random.key(6))

    def check(proj, proj2, norm=None):
        norm = norm or _norm(32, mx.bfloat16)
        xb = x.astype(mx.bfloat16)
        got = norm_kernels.proj_norm_pair(proj, norm, proj2, xb)
        want = (norm(proj(xb)), proj2(xb))
        mx.eval(got, want)
        for g, w in zip(got, want):
            np.testing.assert_array_equal(np.array(g.astype(mx.float32)),
                                          np.array(w.astype(mx.float32)))

    check(_kq_proj(512, 32), _kq_proj(512, 34, seed=1))
    assert took == [1]
    took.clear()
    check(_kq_proj(512, 32), _kq_proj(512, 34, "q4_k", seed=1))
    check(_kq_proj(512, 32, "q4_k"), _kq_proj(512, 34, seed=1))
    check(_kq_proj(512, 32), _kq_proj(512, 34, seed=1),
          _norm(32, mx.float32))
    monkeypatch.setenv("GMLX_HY4_QKVA_PAIR", "0")
    check(_kq_proj(512, 32), _kq_proj(512, 34, seed=1))
    monkeypatch.delenv("GMLX_HY4_QKVA_PAIR")
    monkeypatch.setenv("GMLX_HY4_QA_NORM_FOLD", "0")
    check(_kq_proj(512, 32), _kq_proj(512, 34, seed=1))
    assert took == []
