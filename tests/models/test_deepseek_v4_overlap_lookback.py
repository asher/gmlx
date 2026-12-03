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

from gmlx.models.deepseek_v4.cache import DS4BatchPoolingCache, DS4PoolingCache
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


def test_a_batch_s_windows_and_pools_are_each_row_s_own():
    # The batch cache wrote each row's remainder, windows, lookback and
    # pools by a loop over its rows, a dispatch a row and buffer. Written by
    # one scatter or gather a buffer, each row's windows (with its prev
    # window ahead), bases and pools are still a scalar cache's for that
    # row, bit for bit, with the rows at different phases through decode,
    # verify widths, a rollback, a ragged update, a join and a filter.
    D1, D2 = 24, 40
    rng = np.random.default_rng(11)

    def rows(n):
        kv = mx.array(rng.standard_normal((1, n, D1)).astype(np.float32))
        gate = mx.array(rng.standard_normal((1, n, D2)).astype(np.float32))
        return kv, gate

    def step(c, kv, gate, at):
        r_kv, r_gate, base = c.accumulate_windows(kv, gate, at)
        n = r_kv.shape[1] // 4 - (1 if r_kv.shape[1] else 0)
        px = mx.array(rng.standard_normal((1, max(n, 0), HEAD))
                      .astype(np.float32))
        return r_kv, r_gate, base, px

    solo = [DS4PoolingCache(4) for _ in range(3)]
    at = [0, 0, 0]
    for c, n, i in zip(solo, (6, 9, 13), range(3)):
        kv, gate = rows(n)
        _, _, _, px = step(c, kv, gate, 0)
        c.update_and_fetch(px)
        at[i] = n
    bc = DS4BatchPoolingCache.merge(solo[:2])
    live = [0, 1]

    def tick(L, valid=None):
        valid = valid or [L] * len(live)
        if valid != [L] * len(live):
            bc.prepare(lengths=valid)
        ins = [rows(L) for _ in live]
        want = [step(solo[r], kv[:, :v], g[:, :v], at[r])
                for r, (kv, g), v in zip(live, ins, valid)]
        kv = mx.concatenate([k for k, _ in ins], axis=0)
        gate = mx.concatenate([g for _, g in ins], axis=0)
        r_kv, r_gate, base = bc.accumulate_windows(
            kv, gate, mx.array([at[r] for r in live]))
        wide = max(p.shape[1] for *_, p in want)
        px = mx.zeros((len(live), wide, HEAD))
        for i, (*_, p) in enumerate(want):
            if p.shape[1]:
                px[i, : p.shape[1]] = p[0]
        pooled = bc.update_and_fetch(px) if wide else bc.pooled
        for i, (r, (w_kv, w_gate, w_base, p)) in enumerate(zip(live, want)):
            n = w_kv.shape[1]
            np.testing.assert_array_equal(np.array(r_kv[i, :n]), np.array(w_kv[0]))
            np.testing.assert_array_equal(
                np.array(r_gate[i, :n]), np.array(w_gate[0]))
            if r_kv.shape[1]:
                # Past a row's own windows (its prev window where it has
                # none): zeros.
                own = max(n, 4)
                assert not np.array(r_kv[i, own:]).any()
                assert not np.array(r_gate[i, own:]).any()
            if n:
                assert int(np.array(base)[i]) == int(np.array(w_base).reshape(-1)[0])
            s = solo[r].update_and_fetch(p)
            np.testing.assert_array_equal(
                np.array(pooled[i, : s.shape[1]]), np.array(s[0]))
            assert bc._pool_lengths[i] == s.shape[1]
        if valid != [L] * len(live):
            bc.finalize()
        for r, v in zip(live, valid):
            at[r] += v

    for _ in range(5):
        tick(1)
    tick(2)
    assert bc.trim(2) == 2
    for r in live:
        assert solo[r].trim(2) == 2
        at[r] -= 2
    tick(3)
    tick(3, [3, 1])
    for _ in range(3):
        tick(1)
    bc.extend(DS4BatchPoolingCache.merge([solo[2]]))
    live.append(2)
    for _ in range(6):
        tick(1)
    tick(2)
    bc.filter(mx.array([0, 2], dtype=mx.int32))
    live[:] = [0, 2]
    for _ in range(5):
        tick(1)
