"""Ratio-4 overlap compressor cross-call lookback parity.

The overlap compressor pools each window's b-half with the PREVIOUS
window's a-half. A one-shot prefill computes that linkage inside a single
call; decode and chunked prefill hand windows over one call at a time, so
DS4PoolingCache must carry the previous completed window's raw projections
across calls. Without it every first-window-of-a-call pooled row had its
a-half lanes forced to -inf (rows diverged from the one-shot pool by ~3.0).
"""
import types

import mlx.core as mx
import numpy as np

from gmlx.models.deepseek_v4.cache import (
    DS4BatchPoolingCache,
    DS4PoolingCache,
    dense_pool_keys,
)
from gmlx.models.deepseek_v4.model import Compressor

D_MODEL = 64
HEAD = 32
# Not 1e-5: MLX dispatches f32 GEMM through the tensor cores at TF32
# precision where available, while a 1-row GEMV stays full f32, so decode
# and one-shot prefill projections legitimately differ by ~1e-3. The bug
# these tests pin (a-half lanes forced to -inf) diverges by ~3.0; 1e-2
# keeps the suite on production numerics with margin on both sides.
TOL = 1e-2


def _mk_compressor():
    cfg = types.SimpleNamespace(
        hidden_size=D_MODEL,
        qk_rope_head_dim=16,
        compress_rope_theta=10000.0,
        rope_scaling=None,
        max_position_embeddings=4096,
        rms_norm_eps=1e-6,
        head_dim=-1,          # sidestep the fp8/fp4 QAT round-trips
        index_head_dim=-2,
    )
    return Compressor(cfg, compress_ratio=4, head_dim=HEAD)


def _x(n, seed=0, b=1):
    mx.random.seed(seed)
    return mx.random.normal((b, n, D_MODEL)).astype(mx.float32)


def _maxdiff(a, b):
    assert a.shape == b.shape, f"{a.shape} vs {b.shape}"
    return mx.abs(a - b).max().item()


def test_decode_matches_oneshot():
    comp = _mk_compressor()
    x = _x(12)
    ref = comp(x, DS4PoolingCache(4), 0)
    c = DS4PoolingCache(4)
    out = None
    for t in range(12):
        out = comp(x[:, t : t + 1], c, t)
    assert ref.shape == (1, 3, HEAD)
    assert _maxdiff(ref, out) < TOL


def test_chunked_prefill_matches_oneshot():
    comp = _mk_compressor()
    x = _x(13)
    ref = comp(x, DS4PoolingCache(4), 0)
    c = DS4PoolingCache(4)
    comp(x[:, :5], c, 0)
    out = comp(x[:, 5:], c, 5)
    assert _maxdiff(ref, out) < TOL


def test_prefill_then_decode_matches_oneshot():
    comp = _mk_compressor()
    x = _x(15)
    ref = comp(x[:, :12], DS4PoolingCache(4), 0)
    c = DS4PoolingCache(4)
    comp(x[:, :7], c, 0)
    out = None
    for t in range(7, 15):
        out = comp(x[:, t : t + 1], c, t)
    assert _maxdiff(ref, out) < TOL


def test_state_roundtrip_preserves_lookback():
    comp = _mk_compressor()
    x = _x(14)
    c = DS4PoolingCache(4)
    for t in range(10):
        comp(x[:, t : t + 1], c, t)
    c2 = DS4PoolingCache(4)
    c2.meta_state = c.meta_state
    c2.state = c.state
    out = None
    for t in range(10, 14):
        out = comp(x[:, t : t + 1], c2, t)
    ref = comp(x[:, :12], DS4PoolingCache(4), 0)
    assert _maxdiff(ref, out) < TOL


def test_trim_restores_lookback():
    comp = _mk_compressor()
    x = _x(14)
    c = DS4PoolingCache(4)
    for t in range(11):
        comp(x[:, t : t + 1], c, t)     # 2 windows + remainder 3
    # MTP-verify-style 2-wide update that completes window 3, then a full
    # rejection: the lookback must roll back to window 2's rows.
    comp(x[:, 11:13], c, 11)
    assert c.trim(2) == 2
    out = None
    for t in range(11, 14):
        out = comp(x[:, t : t + 1], c, t)
    ref = comp(x[:, :12], DS4PoolingCache(4), 0)
    assert _maxdiff(ref, out) < TOL


def test_batch_matches_scalar():
    comp = _mk_compressor()
    xa = _x(18, seed=1)
    xb = _x(18, seed=2)

    ra = rb = None
    ca, cb = DS4PoolingCache(4), DS4PoolingCache(4)
    for t in range(14):
        ra = comp(xa[:, t : t + 1], ca, t)
        rb = comp(xb[:, t : t + 1], cb, t)

    # Run each row scalar to t=6 (past one window), merge, continue batched.
    c1, c2 = DS4PoolingCache(4), DS4PoolingCache(4)
    for t in range(6):
        comp(xa[:, t : t + 1], c1, t)
        comp(xb[:, t : t + 1], c2, t)
    bc = DS4BatchPoolingCache.merge([c1, c2])
    xab = mx.concatenate([xa, xb], axis=0)
    out = None
    for t in range(6, 14):
        out = comp(xab[:, t : t + 1], bc, mx.array([t, t]))
    assert _maxdiff(out[0:1], ra) < TOL
    assert _maxdiff(out[1:2], rb) < TOL

    # And back out to scalar caches with the lookback intact.
    e0 = bc.extract(0)
    c3 = DS4PoolingCache(4)
    c3.meta_state = e0.meta_state
    c3.state = e0.state
    out3 = None
    for t in range(14, 18):
        out3 = comp(xa[:, t : t + 1], c3, t)
    ref3 = comp(xa[:, :16], DS4PoolingCache(4), 0)
    assert _maxdiff(ref3, out3) < TOL


def test_batch_filter_and_extend_carry_lookback():
    comp = _mk_compressor()
    xa = _x(12, seed=3)
    xb = _x(12, seed=4)
    ref_b = comp(xb, DS4PoolingCache(4), 0)

    c1, c2 = DS4PoolingCache(4), DS4PoolingCache(4)
    for t in range(6):
        comp(xa[:, t : t + 1], c1, t)
        comp(xb[:, t : t + 1], c2, t)
    bc = DS4BatchPoolingCache.merge([c1])
    bc.extend(DS4BatchPoolingCache.merge([c2]))
    bc.filter(mx.array([1], dtype=mx.int32))   # keep only row b
    out = None
    for t in range(6, 12):
        out = comp(xb[:, t : t + 1], bc, mx.array([t]))
    assert _maxdiff(ref_b, out) < TOL


def test_a_batch_pool_buffer_grown_in_steps_holds_the_same_pools():
    # A batch's pool buffer grew by a concatenate, a copy of every pool,
    # each time its longest row completed a pool. Grown a step of pools at
    # a time, it holds the same pools at the same width (pooled) through
    # decode, a verify-width update and its rollback, a join, a filter and
    # an extract; the buffer past the width holds zeros.
    comp = _mk_compressor()
    xs = [_x(40, seed=s) for s in (5, 6, 7)]

    def run(step):
        c1, c2 = DS4PoolingCache(4), DS4PoolingCache(4)
        for t in range(6):
            comp(xs[0][:, t : t + 1], c1, t)
        for t in range(9):
            comp(xs[1][:, t : t + 1], c2, t)
        bc = DS4BatchPoolingCache.merge([c1, c2])
        bc.grow_step = step
        at = [6, 9]
        seen, caps = [], []

        def tick(rows, n=1):
            x = mx.concatenate(
                [xs[r][:, a : a + n] for r, a in zip(rows, at)], axis=0)
            out = comp(x, bc, mx.array(at))
            # Host copies: a slice write updates the buffer object in place.
            seen.append((np.array(out), np.array(bc.pooled),
                         list(bc._pool_lengths)))
            if bc.buffer is not None:
                caps.append(bc.buffer.shape[1])
            for i in range(len(at)):
                at[i] += n

        rows = [0, 1]
        for _ in range(9):
            tick(rows)
        tick(rows, 2)
        assert bc.trim(2) == 2
        at[:] = [a - 2 for a in at]
        for _ in range(3):
            tick(rows)
        c3 = DS4PoolingCache(4)
        for t in range(13):
            comp(xs[2][:, t : t + 1], c3, t)
        bc.extend(DS4BatchPoolingCache.merge([c3]))
        rows.append(2)
        at.append(13)
        for _ in range(6):
            tick(rows)
        bc.filter(mx.array([0, 2], dtype=mx.int32))
        rows = [0, 2]
        at[:] = [at[0], at[2]]
        for _ in range(9):
            tick(rows)
        ex = bc.extract(1)
        return seen, caps, (ex.pooled, ex.meta_state)

    want, _, ex_want = run(1)
    got, caps, ex_got = run(8)
    assert len(got) == len(want)
    for (o1, p1, l1), (o2, p2, l2) in zip(want, got):
        assert l1 == l2
        np.testing.assert_array_equal(p1, p2)
        np.testing.assert_array_equal(o1, o2)
    np.testing.assert_array_equal(np.array(ex_want[0]), np.array(ex_got[0]))
    assert ex_want[1] == ex_got[1]
    # The buffer grew in whole steps past its rows' pools, not each pool.
    grown = [c for c in caps if c % 8 == 0]
    assert len(grown) > len(caps) // 2 and len(set(caps)) < len(caps) // 2


def test_a_batch_pool_narrows_to_the_rows_left():
    # The pool kept the width of its widest row after that row left the
    # batch or a verify update was rolled back, so the rows left stayed
    # masked and the dense or top-k choice followed a row no longer there.
    comp = _mk_compressor()
    xa, xb, xw = _x(16, seed=8), _x(16, seed=9), _x(40, seed=10)
    ca, cb, cw = DS4PoolingCache(4), DS4PoolingCache(4), DS4PoolingCache(4)
    for t in range(9):
        comp(xa[:, t : t + 1], ca, t)
        comp(xb[:, t : t + 1], cb, t)
    for t in range(30):
        comp(xw[:, t : t + 1], cw, t)
    bc = DS4BatchPoolingCache.merge([ca, cw, cb])
    assert bc.pooled.shape[1] == 7
    bc.filter(mx.array([0, 2], dtype=mx.int32))
    assert bc.pooled.shape[1] == max(bc._pool_lengths) == 2
    assert bc.make_mask(1) is None
    xab = mx.concatenate([xa, xb], axis=0)
    out = None
    for t in range(9, 16):
        out = comp(xab[:, t : t + 1], bc, mx.array([t, t]))
        assert bc.pooled.shape[1] == max(bc._pool_lengths)
    assert _maxdiff(out[0:1], comp(xa, DS4PoolingCache(4), 0)) < TOL
    assert _maxdiff(out[1:2], comp(xb, DS4PoolingCache(4), 0)) < TOL

    # A 2-wide update completes a window for one row only; rolled back, the
    # pool goes back to the rows' width.
    c1, c2 = DS4PoolingCache(4), DS4PoolingCache(4)
    for t in range(7):
        comp(xa[:, t : t + 1], c1, t)
    for t in range(5):
        comp(xb[:, t : t + 1], c2, t)
    bc = DS4BatchPoolingCache.merge([c1, c2])
    assert bc.pooled.shape[1] == 1
    comp(mx.concatenate([xa[:, 7:9], xb[:, 5:7]], axis=0), bc,
         mx.array([7, 5]))
    assert bc._pool_lengths == [2, 1]
    assert bc.trim(2) == 2
    assert bc.pooled.shape[1] == max(bc._pool_lengths) == 1
    assert bc.make_mask(1) is None
    for t in range(2):
        out = comp(mx.concatenate([xa[:, 7 + t : 8 + t], xb[:, 5 + t : 6 + t]],
                                  axis=0), bc, mx.array([7 + t, 5 + t]))
    assert bc._pool_lengths == [2, 1]
    assert _maxdiff(out[0:1], comp(xa[:, :9], DS4PoolingCache(4), 0)) < TOL
    assert _maxdiff(out[1:2, :1], comp(xb[:, :7], DS4PoolingCache(4), 0)) < TOL

    # Every row back at zero pools: no pooled columns at all.
    c1, c2 = DS4PoolingCache(4), DS4PoolingCache(4)
    for t in range(3):
        comp(xa[:, t : t + 1], c1, t)
        comp(xb[:, t : t + 1], c2, t)
    bc = DS4BatchPoolingCache.merge([c1, c2])
    comp(mx.concatenate([xa[:, 3:5], xb[:, 3:5]], axis=0), bc,
         mx.array([3, 3]))
    assert bc.pooled.shape[1] == 1
    assert bc.trim(2) == 2
    assert bc.pooled is None and bc.make_mask(1) is None


def _held(comp, x, n):
    c = DS4PoolingCache(4)
    comp(x[:, :n], c, 0)
    return c


def _steps(comp, bc, xs, at, n):
    out = None
    for _ in range(n):
        x = mx.concatenate([x[:, a : a + 1] for x, a in zip(xs, at)], axis=0)
        out = comp(x, bc, mx.array(at))
        at[:] = [a + 1 for a in at]
    return out


def _rows_alone(comp, bc, out, xs, at):
    for i, (x, a) in enumerate(zip(xs, at)):
        ref = comp(x[:, :a], DS4PoolingCache(4), 0)
        pl = ref.shape[1]
        assert bc._pool_lengths[i] == pl
        assert _maxdiff(out[i : i + 1, :pl], ref) < TOL


def test_a_narrowed_batch_pool_grows_into_its_columns():
    # After the widest row left, the narrowed buffer kept no columns past
    # the rows left, so each pool they completed copied the whole buffer.
    comp = _mk_compressor()
    xs = [_x(170, seed=s) for s in (11, 12)]
    xw = _x(400, seed=13)
    for step in (1, 64):
        bc = DS4BatchPoolingCache.merge(
            [_held(comp, xs[0], 40), _held(comp, xs[1], 44),
             _held(comp, xw, 400)])
        bc.grow_step = step
        bc.filter(mx.array([0, 1], dtype=mx.int32))
        at = [40, 44]
        assert bc.pooled.shape[1] == max(bc._pool_lengths) == 11
        held, replaced, out = bc.buffer, 0, None
        for _ in range(120):
            out = _steps(comp, bc, xs, at, 1)
            if bc.buffer is not held:
                held, replaced = bc.buffer, replaced + 1
            P = max(bc._pool_lengths)
            assert bc.pooled.shape[1] == out.shape[1] == P
            assert bc.buffer.shape[1] >= P
            assert (bc.make_mask(1) is None) == (min(bc._pool_lengths) == P)
        assert bc._pool_lengths == [40, 41]
        assert replaced == 0
        np.testing.assert_array_equal(np.array(bc.buffer[:, :41]),
                                      np.array(bc.pooled))
        _rows_alone(comp, bc, out, xs, at)


def test_a_batch_pool_restored_wider_than_its_rows_narrows():
    # A state whose pool is wider than its rows' pools (one saved before
    # the narrowing) narrows to its rows at the next completed pool.
    comp = _mk_compressor()
    xs = [_x(24, seed=14), _x(24, seed=15)]
    bc = DS4BatchPoolingCache.merge([_held(comp, x, 8) for x in xs])
    st = list(bc.state)
    st[2] = mx.concatenate([bc.pooled, mx.zeros((2, 7, HEAD))], axis=1)
    r = DS4BatchPoolingCache.from_state(tuple(st), bc.meta_state)
    assert r.pooled.shape[1] == 9
    at = [8, 8]
    out = _steps(comp, r, xs, at, 4)
    assert r._pool_lengths == [3, 3]
    assert r.pooled.shape[1] == out.shape[1] == 3
    assert r.make_mask(1) is None
    _rows_alone(comp, r, out, xs, at)


def test_an_emptied_batch_pool_adopts_a_row():
    comp = _mk_compressor()
    xa, xb, xc = _x(80, seed=16), _x(20, seed=17), _x(30, seed=18)
    bc = DS4BatchPoolingCache.merge([_held(comp, xa, 80),
                                     _held(comp, xb, 20)])
    bc.filter(mx.array([], dtype=mx.int32))
    assert bc.pooled is None and bc._pool_lengths == []
    bc.extend(DS4BatchPoolingCache.merge([_held(comp, xc, 13)]))
    assert bc.pooled.shape[1] == bc._pool_lengths[0] == 3
    assert bc.make_mask(1) is None
    at = [13]
    out = _steps(comp, bc, [xc], at, 8)
    assert bc.pooled.shape[1] == 5 and bc.make_mask(1) is None
    _rows_alone(comp, bc, out, [xc], at)


def test_a_one_row_batch_pool_rolls_back():
    comp = _mk_compressor()
    x = _x(20, seed=19)
    for keep in (0, 1):
        bc = DS4BatchPoolingCache.merge([_held(comp, x, 7)])
        comp(x[:, 7:9], bc, mx.array([7]))
        assert bc._pool_lengths == [2]
        assert bc.trim(2 - keep) == 2 - keep
        at = [7 + keep]
        assert bc._pool_lengths == [1 + keep]
        assert bc.pooled.shape[1] == 1 + keep
        out = _steps(comp, bc, [x], at, 20 - at[0])
        assert bc.pooled.shape[1] == 5
        _rows_alone(comp, bc, out, [x], at)


def test_a_narrowed_batch_pool_hands_kernels_its_dense_buffer():
    # A kernel that steps batches densely copies a narrowed prefix whole on
    # each call; such readers take the buffer and slice their scores back.
    comp = _mk_compressor()
    xs = [_x(40, seed=s) for s in (20, 21, 22)]
    bc = DS4BatchPoolingCache.merge(
        [_held(comp, x, n) for x, n in zip(xs, (40, 24, 20))])
    p = bc.pooled
    assert dense_pool_keys(bc, p) is p
    bc.filter(mx.array([1, 2], dtype=mx.int32))
    assert bc.pooled.shape[1] == 6 and bc.buffer.shape[1] == 10
    assert dense_pool_keys(bc, bc.pooled) is bc.buffer
    one = DS4BatchPoolingCache.merge([_held(comp, x, n) for x, n in
                                      zip(xs, (40, 24))])
    one.filter(mx.array([1], dtype=mx.int32))
    # One row: the kernel reads a prefix without a copy.
    p = one.pooled
    assert dense_pool_keys(one, p) is p
    assert dense_pool_keys(DS4PoolingCache(4), p) is p
