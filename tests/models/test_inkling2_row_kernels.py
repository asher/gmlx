"""Inkling 2 row kernels: the one-dispatch L2 clip and float32 RMS norm
against the ops they replace.

The kernels sum a row in a different order, so float32 results match to
rounding. A bfloat16 norm output is bit-equal on these inputs.
"""
from __future__ import annotations

import mlx.core as mx
import numpy as np
import pytest

import gmlx.models.inkling2.model as M
from gmlx.image.float32 import f32_products_exact
from gmlx.models.inkling2 import row_kernels

pytestmark = pytest.mark.skipif(
    not row_kernels.enabled(), reason="the row kernels run on the GPU")


def _f32_tol(tol):
    """``tol`` for a float32 result whose ops path multiplies float32
    matrices. On an M5-class GPU MLX multiplies them at TF32 unless
    MLX_ENABLE_TF32=0, which the kernels do not: measured on M5 Max, the
    ops path then differs by up to 3.5e-3 of 1 + |value|."""
    return tol if f32_products_exact() else 1e-2


@pytest.fixture
def ops_path(monkeypatch):
    def run(fn, *args):
        monkeypatch.setenv("GMLX_INKLING2_ROW_KERNEL", "0")
        out = fn(*args)
        mx.eval(out)
        monkeypatch.delenv("GMLX_INKLING2_ROW_KERNEL")
        return out
    return run


def _f32(a):
    return np.array(a.astype(mx.float32))


@pytest.mark.parametrize("shape", [(1, 1, 32, 128), (2, 5, 4, 16)])
@pytest.mark.parametrize("scaled", [False, True])
@pytest.mark.parametrize("tau_rows", [0, 1, 2])
@pytest.mark.parametrize("dtype", [mx.float32, mx.bfloat16])
def test_the_clip_matches_the_ops_path(shape, scaled, tau_rows, dtype,
                                       ops_path):
    B, L, H, D = shape
    mx.random.seed(1)
    # Rows sliced out of a wider buffer, as a row-fused projection gives
    # them: the kernel reads them through their strides.
    wide = mx.random.normal((B, L, H * D + 24)) * 3
    x = wide[..., 8:8 + H * D].reshape(B, L, H, D).astype(mx.bfloat16)
    scale = mx.random.uniform(shape=(H, D)) + 0.5 if scaled else None
    tau = (mx.random.uniform(shape=(min(tau_rows, B), L, 1, 1)) + 1
           if tau_rows else None)
    assert row_kernels.clip_eligible(x, scale, tau)
    got = M.clip(x, scale, 8.0, tau, dtype)
    want = ops_path(M.clip, x, scale, 8.0, tau, dtype)
    assert got.dtype == dtype
    tol = 1e-6 if dtype == mx.float32 else 1e-2
    np.testing.assert_allclose(_f32(got), _f32(want), rtol=tol, atol=tol)


@pytest.mark.parametrize("dtype", [mx.float32, mx.bfloat16])
def test_the_norm_matches_the_ops_path(dtype, ops_path):
    mx.random.seed(2)
    norm = M._Norm(2304)
    norm.weight = mx.random.normal((2304,))
    x = (mx.random.normal((2, 3, 2304)) * 2).astype(dtype)
    got, want = norm(x), ops_path(norm, x)
    assert got.dtype == dtype
    np.testing.assert_allclose(_f32(got), _f32(want), rtol=1e-6, atol=1e-6)
    np.testing.assert_allclose(_f32(M._rms(x)), _f32(ops_path(M._rms, x)),
                               rtol=1e-6, atol=1e-6)


def test_gradients_come_from_the_ops_path(ops_path):
    # A kernel has no VJP; training reads the ops path's gradient.
    mx.random.seed(3)
    x = mx.random.normal((1, 3, 4, 16))
    scale = mx.random.uniform(shape=(4, 16)) + 0.5
    tau = mx.random.uniform(shape=(1, 3, 1, 1)) + 1
    norm = M._Norm(512)
    norm.weight = mx.random.normal((512,))
    y = mx.random.normal((2, 512))

    def grads():
        return (mx.grad(lambda x: M.clip(x, scale, 2.0, tau).sum())(x),
                mx.grad(lambda y: norm(y).sum())(y))

    for got, want in zip(grads(), ops_path(grads)):
        np.testing.assert_allclose(np.array(got), np.array(want),
                                   rtol=1e-5, atol=1e-6)


@pytest.mark.parametrize("biased", [False, True])
@pytest.mark.parametrize("rows", [1, 7])
@pytest.mark.parametrize("dtype", [mx.float32, mx.bfloat16])
def test_the_router_picks_the_ops_paths_experts(biased, rows, dtype):
    mx.random.seed(4)
    E, k, scale = 128, 8, 8.0
    logits = mx.random.normal((1, rows, E)) * 3
    bias = mx.random.normal((E,)) * 0.1 if biased else None
    inds, weights = row_kernels.router(logits, bias, k, scale, dtype)
    want_i, want_w = M._router(k, scale, biased, dtype)(logits, bias)
    got_i, got_w = np.array(inds), _f32(weights)
    want_i, want_w = np.array(want_i), _f32(want_w)
    # Same experts and the weight of each; the kernel lists them by score.
    for r in range(rows):
        go, wo = np.argsort(got_i[0, r]), np.argsort(want_i[0, r])
        np.testing.assert_array_equal(got_i[0, r][go], want_i[0, r][wo])
        tol = 1e-6 if dtype == mx.float32 else 1e-2
        np.testing.assert_allclose(got_w[0, r][go], want_w[0, r][wo],
                                   rtol=tol, atol=tol)
    sel = np.array(mx.sigmoid(logits)) + (np.array(bias) if biased else 0)
    picked = np.take_along_axis(sel, got_i.astype(np.int64), -1)
    assert (np.diff(picked, axis=-1) <= 0).all()


def test_the_router_writes_float32_weights_with_the_dtypes_bits():
    # A kq score mix reads float32: the weights rounded to the model dtype
    # first, as a cast after the router gives them.
    mx.random.seed(4)
    logits = mx.random.normal((1, 4, 128)) * 3
    bias = mx.random.normal((128,)) * 0.1
    inds, weights = row_kernels.router(logits, bias, 8, 8.0, mx.bfloat16)
    inds32, weights32 = row_kernels.router(logits, bias, 8, 8.0, mx.bfloat16,
                                           mx.float32)
    assert weights32.dtype == mx.float32
    np.testing.assert_array_equal(np.array(inds32), np.array(inds))
    np.testing.assert_array_equal(np.array(weights32),
                                  np.array(weights.astype(mx.float32)))


def test_the_router_gradient_comes_from_the_ops_path():
    mx.random.seed(5)
    logits = mx.random.normal((1, 3, 128))
    probe = mx.random.normal((1, 3, 8))

    def loss(fn):
        def run(x):
            inds, w = fn(x)
            order = mx.argsort(inds, axis=-1)  # compare in id order
            return (mx.take_along_axis(w, order, axis=-1) * probe).sum()
        return mx.grad(run)(logits)

    got = loss(lambda x: row_kernels.router(x, None, 8, 8.0, mx.float32))
    want = loss(lambda x: M._router(8, 8.0, False, mx.float32)(x, None))
    np.testing.assert_allclose(np.array(got), np.array(want), rtol=1e-5,
                               atol=1e-6)


@pytest.mark.parametrize("n_blocks", [0, 1, 7])
@pytest.mark.parametrize("nq", [1, 3])
@pytest.mark.parametrize("dtype", [mx.float32, mx.bfloat16])
def test_the_depth_mix_matches_the_ops_path(n_blocks, nq, dtype, ops_path):
    mx.random.seed(6)
    shape = (2, 3, 512)
    blocks = [M._rms(mx.random.normal(shape) * 2) for _ in range(n_blocks)]
    cur = (mx.random.normal(shape) * 3).astype(dtype)
    query = mx.random.normal((nq, 512))
    assert row_kernels.mix_eligible(blocks, cur, query)
    got = M.depth_mix(blocks, cur, query)
    want = ops_path(M.depth_mix, blocks, cur, query)
    assert got.shape == (2, 3, nq, 512) and got.dtype == mx.float32
    tol = _f32_tol(1e-5)
    np.testing.assert_allclose(_f32(got), _f32(want), rtol=tol, atol=tol)


def test_the_depth_mix_gradient_comes_from_the_ops_path(ops_path):
    mx.random.seed(7)
    blocks = [M._rms(mx.random.normal((1, 2, 256))) for _ in range(3)]
    cur = mx.random.normal((1, 2, 256))
    query = mx.random.normal((2, 256))

    def grads():
        return mx.grad(lambda c, q: M.depth_mix(blocks, c, q).sum(),
                       argnums=(0, 1))(cur, query)

    for got, want in zip(grads(), ops_path(grads)):
        np.testing.assert_allclose(np.array(got), np.array(want),
                                   rtol=1e-4, atol=1e-5)


def _norms(nq, dim, seed):
    mx.random.seed(seed)
    out = []
    for _ in range(nq):
        n = M._Norm(dim, eps=1e-6)
        n.weight = 1.0 + 0.1 * mx.random.normal((dim,))
        out.append(n)
    return tuple(out)


@pytest.mark.parametrize("n_blocks", [1, 7])
@pytest.mark.parametrize("nq", [1, 3])
@pytest.mark.parametrize("L", [1, 4])
@pytest.mark.parametrize("dtype", [mx.float32, mx.bfloat16])
def test_the_mix_norm_has_the_bits_of_the_two_kernels(n_blocks, nq, L,
                                                      dtype, monkeypatch):
    """One dispatch for the depth mix and the input norms gives each query
    row the bits the mix kernel and then the norm kernel give it."""
    mx.random.seed(8)
    shape = (2, L, 2304)
    blocks = [M._rms(mx.random.normal(shape) * 2) for _ in range(n_blocks)]
    cur = (mx.random.normal(shape) * 3).astype(dtype)
    query = mx.random.normal((nq, 2304)) * 0.05
    norms = _norms(nq, 2304, 9)
    monkeypatch.setattr(M, "_MIX_NORM", True)
    got = M._mix_norms(blocks, cur, query, norms, dtype)
    assert got is not None and len(got) == nq
    mixed = M.mix_rows(blocks, cur, query, dtype)
    want = [norms[j](mixed[j]) for j in range(nq)]
    mx.eval(got, want)
    for g, w in zip(got, want):
        assert g.shape == shape and g.dtype == dtype
        assert mx.array_equal(g, w).item()


def test_the_mix_norm_steps_aside_where_it_does_not_apply(monkeypatch):
    mx.random.seed(10)
    blocks = [M._rms(mx.random.normal((1, 1, 2304)))]
    cur = mx.random.normal((1, 1, 2304)).astype(mx.bfloat16)
    query = mx.random.normal((1, 2304))
    monkeypatch.setattr(M, "_MIX_NORM", True)
    assert M._mix_norms(blocks, cur, query, _norms(1, 2304, 11),
                        mx.float32) is None
    two_eps = (M._Norm(2304, eps=1e-6), M._Norm(2304, eps=1e-5))
    assert M._mix_norms(blocks, cur, mx.random.normal((2, 2304)), two_eps,
                        mx.bfloat16) is None
    monkeypatch.setattr(M, "_MIX_NORM", False)
    assert M._mix_norms(blocks, cur, query, _norms(1, 2304, 11),
                        mx.bfloat16) is None


def test_the_mix_norm_gradient_comes_from_the_ops_path(monkeypatch):
    mx.random.seed(12)
    blocks = [M._rms(mx.random.normal((1, 2, 512))) for _ in range(3)]
    cur = mx.random.normal((1, 2, 512))
    query = mx.random.normal((2, 512)) * 0.1
    norms = _norms(2, 512, 13)
    monkeypatch.setattr(M, "_MIX_NORM", True)

    def fused(c, q):
        return sum(x.sum() for x in M._mix_norms(blocks, c, q, norms,
                                                  mx.float32))

    def ops(c, q):
        m = M._depth_mix(tuple(blocks), c, q)
        return sum(mx.fast.rms_norm(m[:, :, j], norms[j].weight, 1e-6).sum()
                   for j in range(2))

    got = mx.grad(fused, argnums=(0, 1))(cur, query)
    want = mx.grad(ops, argnums=(0, 1))(cur, query)
    for g, w in zip(got, want):
        np.testing.assert_allclose(np.array(g), np.array(w), rtol=1e-4,
                                   atol=1e-5)


@pytest.mark.parametrize("rows", [1, 4])
@pytest.mark.parametrize("dtype", [mx.float32, mx.bfloat16])
def test_the_controller_matches_the_ops_path(rows, dtype, ops_path):
    mx.random.seed(8)
    ctrl = M.Controller(512, 64)
    ctrl.update({"down": {"weight": mx.random.normal((64, 1024)) * 0.05},
                 "gain": {"weight": mx.random.normal((512, 64)) * 0.1},
                 "forget": {"weight": mx.random.normal((512, 64)) * 0.1}})
    cur = (mx.random.normal((1, rows, 512)) * 2).astype(dtype)
    msg = mx.random.normal((1, rows, 512))
    w = (ctrl.down.weight, ctrl.gain.weight, ctrl.forget.weight)
    assert row_kernels.control_eligible(cur, msg, *w)
    got, want = ctrl(cur, msg), ops_path(ctrl, cur, msg)
    assert got.dtype == dtype
    tol = _f32_tol(1e-5) if dtype == mx.float32 else 1e-2
    np.testing.assert_allclose(_f32(got), _f32(want), rtol=tol, atol=tol)


def test_the_controller_gradient_comes_from_the_ops_path(ops_path):
    mx.random.seed(9)
    ctrl = M.Controller(256, 32)
    ctrl.update({"down": {"weight": mx.random.normal((32, 512)) * 0.05},
                 "gain": {"weight": mx.random.normal((256, 32)) * 0.1},
                 "forget": {"weight": mx.random.normal((256, 32)) * 0.1}})
    cur = mx.random.normal((1, 2, 256))
    msg = mx.random.normal((1, 2, 256))

    def grads():
        return mx.grad(lambda c, m: ctrl(c, m).sum(), argnums=(0, 1))(cur, msg)

    for got, want in zip(grads(), ops_path(grads)):
        np.testing.assert_allclose(np.array(got), np.array(want),
                                   rtol=1e-4, atol=1e-5)


@pytest.mark.parametrize("L", [1, 4])
@pytest.mark.parametrize("dynamic", [False, True])
@pytest.mark.parametrize("dtype", [mx.float32, mx.bfloat16])
def test_the_short_conv_matches_the_ops_path(L, dynamic, dtype):
    mx.random.seed(10)
    B, C, width, heads = 2, 64, 4, 8
    state = mx.random.normal((B, width - 1, C))
    x = mx.random.normal((B, L, C)).astype(dtype)
    w = mx.random.normal((C, width))
    dyn = (mx.random.normal((B, L, heads * width)).astype(dtype)
           if dynamic else None)
    assert row_kernels.conv_eligible(state, x, w, dyn)
    ops = M._conv_dynamic if dynamic else M._conv_static
    out, kept, window = row_kernels.conv(state, x, w, dyn, True, ops)
    want_window, want = ops(state, x, w, *([dyn] if dynamic else []))
    tol = 1e-5 if dtype == mx.float32 else 1e-2
    np.testing.assert_allclose(_f32(out), _f32(want), rtol=tol, atol=tol)
    np.testing.assert_array_equal(np.array(window), np.array(want_window))
    np.testing.assert_array_equal(np.array(kept),
                                  np.array(want_window[:, L:]))


@pytest.mark.parametrize("dynamic", [False, True])
def test_the_short_conv_adds_a_residual_with_its_bits(dynamic):
    # The residual form gives the bits of _residual after the plain kernel,
    # and its gradient passes straight to the residual.
    mx.random.seed(12)
    B, L, C, width = 1, 4, 64, 4
    state = mx.random.normal((B, width - 1, C))
    x = mx.random.normal((B, L, C)).astype(mx.bfloat16)
    res = (mx.random.normal((B, L, C)) * 4).astype(mx.bfloat16)
    w = mx.random.normal((C, width))
    dyn = (mx.random.normal((B, L, 4 * width)).astype(mx.bfloat16)
           if dynamic else None)
    ops = M._conv_dynamic if dynamic else M._conv_static
    out, kept = row_kernels.conv(state, x, w, dyn, False, ops)
    got, got_kept = row_kernels.conv(state, x, w, dyn, False, ops, res)
    want = M._residual(res, out)
    np.testing.assert_array_equal(np.array(got.view(mx.uint16)),
                                  np.array(want.view(mx.uint16)))
    np.testing.assert_array_equal(np.array(got_kept), np.array(kept))
    g = mx.grad(lambda r: row_kernels.conv(
        state, x, w, dyn, False, ops, r)[0].astype(mx.float32).sum())(res)
    np.testing.assert_array_equal(_f32(g), np.ones((B, L, C), np.float32))


def test_the_short_conv_gradient_comes_from_the_ops_path():
    mx.random.seed(11)
    state = mx.random.normal((1, 3, 32))
    x = mx.random.normal((1, 2, 32))
    w = mx.random.normal((32, 4))
    dyn = mx.random.normal((1, 2, 16))

    def loss(x, d):
        out, kept = row_kernels.conv(state, x, w, d, False, M._conv_dynamic)
        return out.sum() + kept.sum()

    def ref(x, d):
        window, out = M._conv_dynamic(state, x, w, d)
        return out.sum() + window[:, 2:].sum()

    got = mx.grad(loss, argnums=(0, 1))(x, dyn)
    want = mx.grad(ref, argnums=(0, 1))(x, dyn)
    for g, r in zip(got, want):
        np.testing.assert_allclose(np.array(g), np.array(r), rtol=1e-5,
                                   atol=1e-6)


@pytest.mark.parametrize("ring", [None, "mid", "start", "end"])
@pytest.mark.parametrize("L", [1, 4])
@pytest.mark.parametrize("window", [None, 6])
@pytest.mark.parametrize("B,K", [(1, 13), (2, 300)])
def test_the_bias_mask_matches_the_ops_path(ring, L, window, B, K):
    mx.random.seed(12)
    H, RL, extent = 4, 16, 8
    r = mx.random.normal((B, L, H, RL))
    sink = mx.random.normal((B, L, H))
    table = mx.pad(mx.random.normal((extent, RL)), [(0, 1), (0, 0)])
    keys = mx.zeros((B, 2, K, 8))
    # The ring's newest key: mid-buffer, the first slot, the last slot.
    idx = {None: None, "mid": 5, "start": 1, "end": K}[ring]
    ring = ring is not None
    got = row_kernels.bias_mask(r, sink, table, keys, window, idx,
                                mx.float32)
    want = row_kernels._mask_ops(r, sink, table, mx.array([K, idx or 0]),
                                 K, window or 0, ring, mx.float32)
    g, w = np.array(got), np.array(want)
    np.testing.assert_array_equal(np.isinf(g), np.isinf(w))
    fin = ~np.isinf(w)
    tol = _f32_tol(1e-5)
    np.testing.assert_allclose(g[fin], w[fin], rtol=tol, atol=tol)
    # Distances past the table take the pad row: the bias is -sink alone.
    assert fin.any()


def test_the_bias_mask_gradient_comes_from_the_ops_path():
    mx.random.seed(13)
    r = mx.random.normal((1, 2, 2, 16))
    sink = mx.random.normal((1, 2, 2))
    table = mx.pad(mx.random.normal((8, 16)), [(0, 1), (0, 0)])
    keys = mx.zeros((1, 1, 10, 8))
    probe = mx.random.normal((1, 2, 2, 10))
    params = mx.array([10, 0])

    def loss(fn):
        def run(r, s):
            m = fn(r, s)
            return mx.where(mx.isinf(m), 0, m * probe).sum()
        return mx.grad(run, argnums=(0, 1))(r, sink)

    got = loss(lambda r, s: row_kernels.bias_mask(r, s, table, keys, None,
                                                  None, mx.float32))
    want = loss(lambda r, s: row_kernels._mask_ops(r, s, table, params, 10, 0,
                                                   False, mx.float32))
    for g, w in zip(got, want):
        np.testing.assert_allclose(np.array(g), np.array(w), rtol=1e-5,
                                   atol=1e-6)


@pytest.mark.parametrize("L", [1, 4])
@pytest.mark.parametrize("dtype", [mx.float32, mx.bfloat16])
def test_the_output_gate_matches_the_ops_path(L, dtype):
    mx.random.seed(14)
    B, H, D = 1, 4, 16
    attn = mx.random.normal((B, H, L, D)).astype(dtype)
    # The gate is a slice of a row-fused projection, as the model has it.
    wide = mx.random.normal((B, L, H * D + 24)).astype(dtype)
    g = wide[..., 8:8 + H * D]
    assert row_kernels.gate_eligible(attn, g)
    got = row_kernels.gate(attn, g, M._gate)
    want = M._gate(attn.transpose(0, 2, 1, 3).reshape(B, L, -1), g)
    np.testing.assert_array_equal(_f32(got), _f32(want))


@pytest.mark.parametrize("ring", [None, "mid", "start", "end"])
@pytest.mark.parametrize("L", [2, 4])
@pytest.mark.parametrize("window", [None, 6])
@pytest.mark.parametrize("B,H,KVH,K", [(1, 24, 8, 13), (2, 4, 2, 300),
                                       (1, 24, 8, 3000)])
@pytest.mark.parametrize("dtype", [mx.bfloat16, mx.float16])
def test_the_fused_attention_matches_the_masked_path(ring, L, window, B, H,
                                                     KVH, K, dtype):
    # One chunk, chunks merged in a second pass, and every ring position.
    mx.random.seed(15)
    D, RL, extent = 128, 16, 8
    q = (mx.random.normal((B, L, H, D)) * 0.5).astype(dtype).transpose(
        0, 2, 1, 3)
    # Cache views: the buffer holds more slots than the keys in use.
    kbuf = (mx.random.normal((B, KVH, K + 7, D)) * 0.5).astype(dtype)
    vbuf = mx.random.normal((B, KVH, K + 7, D)).astype(dtype)
    k, v = kbuf[:, :, :K], vbuf[:, :, :K]
    r = mx.random.normal((B, L, H, RL))
    sink = mx.random.normal((B, L, H))
    table = mx.pad(mx.random.normal((extent, RL)), [(0, 1), (0, 0)])
    idx = {None: None, "mid": K // 2 + 1, "start": 1, "end": K}[ring]
    assert row_kernels.attend_eligible(q, k, v, r)
    got = row_kernels.attend(q, k, v, r, sink, table, window, idx, D ** -0.5)
    f32 = [a.astype(mx.float32) for a in (q, k, v)]
    want = row_kernels._attend_ops(*f32, r, sink, table,
                                   mx.array([K, idx or 0]), window or 0,
                                   ring is not None, D ** -0.5)
    np.testing.assert_allclose(_f32(got), np.array(want), atol=1e-2,
                               rtol=1e-2)


@pytest.mark.parametrize("layout", ["transposed", "odd_rows"])
def test_the_fused_attention_refuses_views_it_cannot_read(layout):
    # Keys and values are read in words, as cache views allow. A strided
    # head dim, or rows off a word boundary, must not give plausible
    # numbers.
    mx.random.seed(17)
    B, H, KVH, L, K, D = 1, 24, 8, 4, 300, 128
    q = (mx.random.normal((B, H, L, D)) * 0.5).astype(mx.bfloat16)
    if layout == "transposed":
        kbuf = mx.random.normal((B, KVH, D, K)).astype(mx.bfloat16)
        vbuf = mx.random.normal((B, KVH, D, K)).astype(mx.bfloat16)
        k, v = kbuf.transpose(0, 1, 3, 2), vbuf.transpose(0, 1, 3, 2)
    else:
        kbuf = mx.random.normal((B, KVH, K, D + 1)).astype(mx.bfloat16)
        vbuf = mx.random.normal((B, KVH, K, D + 1)).astype(mx.bfloat16)
        k, v = kbuf[..., 1:], vbuf[..., 1:]
    r = mx.random.normal((B, L, H, 16))
    sink = mx.random.normal((B, L, H))
    table = mx.pad(mx.random.normal((8, 16)), [(0, 1), (0, 0)])
    got = row_kernels.attend(q, k, v, r, sink, table, None, None, D ** -0.5)
    assert np.isnan(_f32(got)).all()


def test_the_fused_attention_gradient_comes_from_the_ops_path():
    mx.random.seed(16)
    B, H, KVH, L, K, D = 1, 4, 2, 2, 10, 128
    q = mx.random.normal((B, H, L, D)).astype(mx.bfloat16)
    k = mx.random.normal((B, KVH, K, D)).astype(mx.bfloat16)
    v = mx.random.normal((B, KVH, K, D)).astype(mx.bfloat16)
    r = mx.random.normal((B, L, H, 16))
    sink = mx.random.normal((B, L, H))
    table = mx.pad(mx.random.normal((8, 16)), [(0, 1), (0, 0)])
    probe = mx.random.normal((B, H, L, D))
    params = mx.array([K, 3])

    def grads(fn):
        def run(q, k, v, r, s):
            return (fn(q, k, v, r, s).astype(mx.float32) * probe).sum()
        return mx.grad(run, argnums=(0, 1, 2, 3, 4))(q, k, v, r, sink)

    got = grads(lambda *a: row_kernels.attend(*a, table, 6, 3, D ** -0.5))
    want = grads(lambda *a: row_kernels._attend_ops(*a, table, params, 6,
                                                    True, D ** -0.5))
    for g, w in zip(got, want):
        np.testing.assert_allclose(_f32(g), _f32(w), rtol=1e-5, atol=1e-6)


def _wide_layers():
    """A sliding and a full layer at D 256, where the fused depth mix and
    norm applies, with random parameters."""
    from mlx.utils import tree_flatten, tree_unflatten

    args = M.ModelArgs(
        model_type="inkling2", hidden_size=256, num_hidden_layers=3,
        num_attention_heads=4, num_key_value_heads=2, head_dim=32,
        vocab_size=64, unpadded_vocab_size=64,
        layer_types=[M.SLIDING, M.SLIDING, M.FULL], sliding_window=16,
        rel_length=4, rel_extent=16, attn_res_block_size=2, num_experts=8,
        num_experts_per_tok=2, moe_intermediate_size=32)
    mx.random.seed(15)
    layers = []
    for i in (1, 2):
        layer = M.Layer(args, i)
        params = [(k, mx.random.normal(v.shape) * 0.1 + (1.0 if "norm" in k else 0.0))
                  for k, v in tree_flatten(layer.parameters())]
        layer.update(tree_unflatten(params))
        layers.append(layer)
    return layers


@pytest.mark.parametrize("L", [1, 3])
def test_the_layer_call_sites_give_the_same_bits_fused_or_not(L, monkeypatch):
    """attn_inputs and tail of a sliding and a full layer at a width where
    the fused mix and norm runs: the same outputs with it on and off."""
    calls = []
    real = row_kernels.mix_norm

    def spy(*args, **kw):
        calls.append(1)
        return real(*args, **kw)

    monkeypatch.setattr(row_kernels, "mix_norm", spy)
    mx.random.seed(16)
    h = mx.random.normal((1, L, 256)).astype(mx.bfloat16)
    blocks = [M._rms(mx.random.normal((1, L, 256))) for _ in range(3)]
    positions = mx.arange(5, 5 + L)[None]
    for layer in _wide_layers():
        outs = {}
        for on in (True, False):
            monkeypatch.setattr(M, "_MIX_NORM", on)
            n0 = len(calls)
            q, k, v, r, sink, gate = layer.attn_inputs(
                h, list(blocks), None, None, positions, None, None)
            att = mx.random.normal(q.shape, key=mx.random.key(17)).astype(q.dtype)
            out = layer.tail(h, 1, list(blocks), att, gate, None, None, None,
                             None)
            outs[on] = [q, k, v, r, sink, gate, out]
            mx.eval(outs[on])
            assert (len(calls) > n0) == on
        for x, y in zip(outs[True], outs[False]):
            assert x.shape == y.shape and mx.array_equal(x, y).item()


@pytest.mark.parametrize("sliding", [False, True])
@pytest.mark.parametrize("batch_size", [1, 2])
def test_unpadded_batch_cache_matches_solo_cache_and_takes_one_mask(
        sliding, batch_size, monkeypatch):
    """Unpadded BatchKVCache / BatchRotatingKVCache rows take _attend_one_mask
    and match KVCache / RotatingKVCache bit-for-bit across single-token and
    multi-token updates, before and after wrap."""
    from gmlx.cache.kv_cache import (
        BatchKVCache,
        BatchRotatingKVCache,
        KVCache,
        RotatingKVCache,
    )

    layers = _wide_layers()
    layer = layers[0] if sliding else layers[1]
    assert layer.is_sliding == sliding
    window = layer.self_attn.window
    solos = [RotatingKVCache(max_size=window) if sliding else KVCache()
             for _ in range(batch_size)]
    batch = (BatchRotatingKVCache(max_size=window, left_padding=[0] * batch_size)
             if sliding else BatchKVCache(left_padding=[0] * batch_size))
    calls = []
    real_mask = row_kernels.bias_mask

    def spy(*args, **kw):
        calls.append(1)
        return real_mask(*args, **kw)

    monkeypatch.setattr(row_kernels, "bias_mask", spy)
    mx.random.seed(21)
    H, KVH, D, RL = (layer.n_heads, layer.n_kv_heads, layer.head_dim,
                     layer.self_attn.rel_length)
    # 3-token prompt, 18 single-token steps past window=16 wrap, then a 3-token
    # verify step on the rotated ring and one more single-token step.
    for t, L in enumerate([3] + [1] * 18 + [3, 1]):
        q = mx.random.normal((batch_size, H, L, D)).astype(mx.bfloat16)
        k = mx.random.normal((batch_size, KVH, L, D)).astype(mx.bfloat16)
        v = mx.random.normal((batch_size, KVH, L, D)).astype(mx.bfloat16)
        r = mx.random.normal((batch_size, L, H, RL))
        sink = mx.random.normal((batch_size, L, H))
        assert M._pad_key_mask(batch, L) is None
        solo_outs = [
            layer.attn_core(q[b:b + 1], k[b:b + 1], v[b:b + 1],
                            r[b:b + 1], sink[b:b + 1], solos[b])
            for b in range(batch_size)
        ]
        n0 = len(calls)
        ob = layer.attn_core(q, k, v, r, sink, batch)
        n1 = len(calls)
        os_ = mx.concatenate(solo_outs, axis=0)
        mx.eval(os_, ob)
        assert n1 == n0 + 1
        assert mx.array_equal(os_, ob).item(), f"step {t} (L={L}) diverged"


def test_padded_or_armed_batch_caches_keep_pad_key_mask():
    """A batch cache with left padding, right padding, or uneven row ends
    still builds a pad key mask and skips _attend_one_mask."""
    from gmlx.cache.kv_cache import BatchKVCache, BatchRotatingKVCache

    pad_kv = BatchKVCache(left_padding=[2, 0])
    assert M._pad_key_mask(pad_kv, 1) is not None

    uneven = BatchKVCache(left_padding=[0, 0])
    uneven._row_ends = [4, 2]
    assert M._pad_key_mask(uneven, 1) is not None

    rpad = BatchKVCache(left_padding=[0, 0])
    rpad._right_padding = mx.array([0, 2])
    assert M._pad_key_mask(rpad, 1) is not None

    pad_rot = BatchRotatingKVCache(max_size=16, left_padding=[2, 0])
    assert M._pad_key_mask(pad_rot, 1) is not None

    len_rot = BatchRotatingKVCache(max_size=16, left_padding=[0, 0])
    len_rot._lengths = mx.array([4, 2])
    assert M._pad_key_mask(len_rot, 1) is not None
