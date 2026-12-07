"""Hy4-flash pooled indexer: the kq routes of a decode step and of a
prefill chunk against a fp32 reference.

The route stores its scores in 16 bits, so it may part from the fp32 top
set on pools that tie at the threshold in 16 bits. The gate is that every
pick is within that rounding of the threshold and nothing clearly above
it is missed.
"""
from __future__ import annotations

import mlx.core as mx
import numpy as np
import pytest
from mlx.utils import tree_flatten

from gmlx.models.hy_v4_flash import model as flash
from gmlx.models.hy_v4_flash.model import HyV4FlashIndexer, ModelArgs

KPOOL, TOPK = 4, 2048
SELECT = TOPK // KPOOL - 1
HIDDEN, RANK = 64, 32


def _args(hidden: int = HIDDEN) -> ModelArgs:
    return ModelArgs(
        model_type="hy_v4_flash", vocab_size=32, hidden_size=hidden,
        intermediate_size=8, moe_intermediate_size=8, num_hidden_layers=1,
        num_attention_heads=[2], q_lora_rank=RANK, kv_lora_rank=8,
        qk_nope_head_dim=4, qk_rope_head_dim=64, v_head_dim=4,
        n_routed_experts=4, num_experts_per_tok=2, n_shared_experts=1,
        first_k_dense_replace=1, rms_norm_eps=1e-5, hc_mult=4, hc_eps=1e-6,
        hc_magnitude=2.0, sliding_window=8, sliding_window_pattern=[False],
        rope_theta=1e7, rope_theta_swa=1e4, moe_latent_size=8,
        index_n_heads=16, index_head_dim=128, index_topk=TOPK,
        index_kpool=KPOOL, index_select_tail=True, index_types=[True],
        engram_layer_ids=[], engram_max_ngram_size=3, engram_n_heads=2,
        engram_head_dim=8, engram_multipliers=[], engram_primes=[],
        engram_offsets=[], engram_pad_id=0, engram_token_map=[],
        engram_table_rows=0)


def _indexer(dtype, hidden: int = HIDDEN) -> HyV4FlashIndexer:
    mx.random.seed(3)
    idx = HyV4FlashIndexer(_args(hidden), 1e7)
    upd = []
    for k, v in tree_flatten(idx.parameters()):
        keep32 = k in ("weights_proj.weight", "ape")
        upd.append((k, mx.random.normal(v.shape, scale=0.3).astype(
            mx.float32 if keep32 else dtype)))
    idx.load_weights(upd)
    mx.eval(idx.parameters())
    return idx


def _ref_scores(idx, x, qr, pooled, offset, exact_w=False):
    """fp64 scores [L, P] of the queries the indexer builds from ``qr``;
    ``exact_w`` takes the head weights in fp64 too."""
    B, L, _ = x.shape
    q = idx.wq_b(qr).reshape(B, L, idx.n_heads, idx.head_dim)
    q = q.transpose(0, 2, 1, 3)
    nope, pe = mx.split(q, [idx.nope_head_dim], axis=-1)
    q = mx.concatenate([nope, idx.rope(pe, offset)], axis=-1)
    # The head weights as the route forms them at HIDDEN, too narrow for
    # the row kernel: a fp32 matmul of several rows runs at reduced
    # precision on a tensor-op GPU, and the two groupings of the scale
    # then round apart by more than a 16-bit score.
    wt = (idx.weights_proj.weight.astype(mx.float32) * idx._w_scale).T
    qf = np.array(q.astype(mx.float32))[0].astype(np.float64)
    kf = np.array(pooled.astype(mx.float32))[0].astype(np.float64)
    if exact_w:
        wf = (np.array(x.astype(mx.float32))[0].astype(np.float64)
              @ np.array(wt).astype(np.float64))
    else:
        wf = np.array(x.astype(mx.float32) @ wt)[0].astype(np.float64)
    dots = np.maximum(np.einsum("hjd,pd->hjp", qf, kf), 0.0)
    return np.einsum("jh,hjp->jp", wf, dots)


@pytest.mark.parametrize("dtype", [mx.bfloat16, mx.float16])
@pytest.mark.parametrize("length", [1, 3, 6, 8])
def test_the_kernel_route_picks_the_fp32_top_pools(dtype, length):
    if (mx.default_device().type != mx.DeviceType.gpu
            or flash._kq_indexer_kernels() is None):
        pytest.skip("kq indexer kernels unavailable")
    idx = _indexer(dtype)
    pool = flash.DS4PoolingCache(KPOOL, lookback=False)
    mx.random.seed(5)
    # A prefill that leaves a partial group, then steps that complete it.
    n0 = 3 * TOPK + 2
    x0 = mx.random.normal((1, n0, HIDDEN)).astype(dtype)
    qr0 = mx.random.normal((1, n0, RANK)).astype(dtype)
    idx(x0, qr0, pool, 0)
    offset = n0
    for step in range(6):
        x = mx.random.normal((1, length, HIDDEN)).astype(dtype)
        qr = mx.random.normal((1, length, RANK)).astype(dtype)
        sel = idx(x, qr, pool, offset)
        mx.eval(sel)
        assert sel.shape == (1, length, SELECT) and sel.dtype == mx.int32
        pooled = pool.pooled
        assert pooled.dtype == mx.float16
        ref = _ref_scores(idx, x, qr, pooled, offset)
        got = np.array(sel)[0]
        for j in range(length):
            visible = (offset + j) // KPOOL
            picks = got[j]
            assert len(set(picks.tolist())) == SELECT
            assert picks.min() >= 0 and picks.max() < visible
            row = ref[j, :visible]
            thr = np.partition(row, -SELECT)[-SELECT]
            # A 16-bit score keeps 11 bits; the head sum adds fp32 noise.
            tol = abs(thr) * 2.0 ** -9 + 1e-4
            assert row[picks].min() >= thr - tol, (step, j)
            clear = np.flatnonzero(row > thr + tol)
            assert np.isin(clear, picks).all(), (step, j)
        offset += length


@pytest.mark.parametrize("dtype", [mx.bfloat16, mx.float16])
def test_a_prefill_chunk_picks_the_fp32_top_pools(dtype):
    """Two chunks: the first starts with rows that see fewer pools than
    they pick, the second has a ragged length over a ragged pool count."""
    if (mx.default_device().type != mx.DeviceType.gpu
            or flash._kq_indexer_kernels() is None
            or flash._kq_indexer_chunk_kernel() is None):
        pytest.skip("kq indexer kernels unavailable")
    idx = _indexer(dtype)
    pool = flash.DS4PoolingCache(KPOOL, lookback=False)
    mx.random.seed(7)
    offset = 0
    for length in (TOPK + 300, 333):
        x = mx.random.normal((1, length, HIDDEN)).astype(dtype)
        qr = mx.random.normal((1, length, RANK)).astype(dtype)
        sel = idx(x, qr, pool, offset)
        mx.eval(sel)
        assert sel.shape == (1, length, SELECT) and sel.dtype == mx.int32
        pooled = pool.pooled
        n_pool = pooled.shape[1]
        assert n_pool == (offset + length) // KPOOL
        ref = _ref_scores(idx, x, qr, pooled, offset)
        got = np.array(sel)[0]
        assert got.min() >= 0 and got.max() < n_pool
        for j in range(length):
            visible = (offset + j) // KPOOL
            picks = got[j][got[j] < visible]
            assert len(set(picks.tolist())) == len(picks)
            if visible <= SELECT:
                # Every pool the row sees, the rest of the list unseen.
                assert len(picks) == visible, j
                continue
            assert len(picks) == SELECT, j
            row = ref[j, :visible]
            thr = np.partition(row, -SELECT)[-SELECT]
            tol = abs(thr) * 2.0 ** -9 + 1e-4
            assert row[picks].min() >= thr - tol, j
            clear = np.flatnonzero(row > thr + tol)
            assert np.isin(clear, picks).all(), j
        offset += length


@pytest.mark.parametrize("dtype", [mx.bfloat16, mx.float16])
def test_a_verify_block_takes_its_head_weights_in_fp32(monkeypatch, dtype):
    """At 1 to 8 rows the head weights run on the router's row kernel, in
    fp32 (a fp32 matmul of a few rows runs short of it on a tensor-op
    GPU), and the picks are the fp64 top pools. GMLX_HY4_IDX_W_ROWS=0
    keeps the matmul."""
    if (mx.default_device().type != mx.DeviceType.gpu
            or flash._kq_indexer_kernels() is None
            or flash.row_kernels._router_kernel() is None):
        pytest.skip("kq indexer kernels unavailable")
    hidden = 512
    calls = []
    real = flash.row_kernels.router_logits

    def spy(x, w):
        calls.append(int(x.shape[1]))
        return real(x, w)

    monkeypatch.setattr(flash.row_kernels, "router_logits", spy)
    idx = _indexer(dtype, hidden)
    pool = flash.DS4PoolingCache(KPOOL, lookback=False)
    mx.random.seed(13)
    n0 = 3 * TOPK + 2
    idx(mx.random.normal((1, n0, hidden)).astype(dtype),
        mx.random.normal((1, n0, RANK)).astype(dtype), pool, 0)
    offset = n0
    for length in (1, 2, 5, 8):
        calls.clear()
        x = mx.random.normal((1, length, hidden)).astype(dtype)
        qr = mx.random.normal((1, length, RANK)).astype(dtype)
        sel = idx(x, qr, pool, offset)
        mx.eval(sel)
        assert calls == [length]
        ref = _ref_scores(idx, x, qr, pool.pooled, offset, exact_w=True)
        got = np.array(sel)[0]
        for j in range(length):
            visible = (offset + j) // KPOOL
            row = ref[j, :visible]
            thr = np.partition(row, -SELECT)[-SELECT]
            tol = abs(thr) * 2.0 ** -9 + 1e-4
            assert row[got[j]].min() >= thr - tol, (length, j)
            assert np.isin(np.flatnonzero(row > thr + tol), got[j]).all()
        offset += length
    monkeypatch.setenv("GMLX_HY4_IDX_W_ROWS", "0")
    calls.clear()
    sel = idx(mx.random.normal((1, 4, hidden)).astype(dtype),
              mx.random.normal((1, 4, RANK)).astype(dtype), pool, offset)
    mx.eval(sel)
    assert calls == []


def _routed(monkeypatch, dtype, limit, length, offset):
    """The selection of one call of ``length`` rows at ``offset`` with the
    decode-width route taken up to ``limit`` rows (None: the module's
    limit), and which routes ran. The patches last for the call only."""
    ran = []
    real_chunk = HyV4FlashIndexer._select_chunk
    score, select = flash._kq_indexer_kernels()

    def chunk(self, *a, **kw):
        ran.append("chunk")
        return real_chunk(self, *a, **kw)

    def decode(*a, **kw):
        ran.append("decode")
        return score(*a, **kw)

    with monkeypatch.context() as mp:
        if limit is not None:
            mp.setattr(flash, "_IDX_KQ_MAX_L", limit)
        mp.setattr(HyV4FlashIndexer, "_select_chunk", chunk)
        mp.setattr(flash, "_kq_indexer_kernels", lambda: (decode, select))
        idx = _indexer(dtype)
        pool = flash.DS4PoolingCache(KPOOL, lookback=False)
        mx.random.seed(11)
        # Ahead of the call the selection does not bind: no route runs.
        assert idx(mx.random.normal((1, offset, HIDDEN)).astype(dtype),
                   mx.random.normal((1, offset, RANK)).astype(dtype),
                   pool, 0) is None
        ran.clear()
        x = mx.random.normal((1, length, HIDDEN)).astype(dtype)
        qr = mx.random.normal((1, length, RANK)).astype(dtype)
        sel = idx(x, qr, pool, offset)
        mx.eval(sel)
    return np.array(sel)[0], ran, int(pool.pooled.shape[1])


@pytest.mark.parametrize("dtype", [mx.bfloat16, mx.float16])
@pytest.mark.parametrize("length,offset", [(6, 2043), (8, 2041), (8, 2042),
                                           (8, 2043)])
def test_a_verify_block_picks_what_the_chunk_route_picks(
        monkeypatch, dtype, length, offset):
    """A verify block whose first rows see fewer pools than they pick
    (offsets 2041 to 2043) takes the decode-width route, and picks what
    the chunk route picks: every pool a row sees on both, and the same set
    on the rows that see more."""
    if (mx.default_device().type != mx.DeviceType.gpu
            or flash._kq_indexer_kernels() is None
            or flash._kq_indexer_chunk_kernel() is None):
        pytest.skip("kq indexer kernels unavailable")
    got, ran, n_pool = _routed(monkeypatch, dtype, None, length, offset)
    want, ran_chunk, _ = _routed(monkeypatch, dtype, 4, length, offset)
    assert ran == ["decode"] and ran_chunk == ["chunk"]
    assert got.shape == want.shape == (length, SELECT)
    short = 0
    for j in range(length):
        visible = (offset + j) // KPOOL
        g, w = got[j], want[j]
        assert len(set(g.tolist())) == SELECT, j
        assert g.min() >= 0 and g.max() < n_pool, j
        assert set(g[g < visible].tolist()) == set(w[w < visible].tolist()), j
        if visible < SELECT:
            # Every pool the row sees, and the rest of the list one it
            # cannot see, which the attention masks.
            short += 1
            assert sorted(g[g < visible].tolist()) == list(range(visible)), j
        else:
            assert sorted(g.tolist()) == sorted(w.tolist()), j
    assert short == max(0, 4 * SELECT - offset)


def test_the_switch_restores_the_fp32_selection(monkeypatch):
    if (mx.default_device().type != mx.DeviceType.gpu
            or flash._kq_indexer_kernels() is None):
        pytest.skip("kq indexer kernels unavailable")
    monkeypatch.setenv("GMLX_HY4_IDX_KQ", "0")
    idx = _indexer(mx.bfloat16)
    pool = flash.DS4PoolingCache(KPOOL, lookback=False)
    mx.random.seed(6)
    n0 = TOPK + 400
    idx(mx.random.normal((1, n0, HIDDEN)).astype(mx.bfloat16),
        mx.random.normal((1, n0, RANK)).astype(mx.bfloat16), pool, 0)
    x = mx.random.normal((1, 1, HIDDEN)).astype(mx.bfloat16)
    qr = mx.random.normal((1, 1, RANK)).astype(mx.bfloat16)
    sel = idx(x, qr, pool, n0)
    ref = _ref_scores(idx, x, qr, pool.pooled, n0)[0, :n0 // KPOOL]
    want = np.argpartition(-ref, SELECT - 1)[:SELECT]
    # fp32 against fp64 can part on a tie: allow one pool.
    assert len(set(np.array(sel)[0, 0].tolist()) ^ set(want.tolist())) <= 2


@pytest.mark.parametrize("dtype", [mx.bfloat16, mx.float16])
def test_a_decode_width_query_takes_one_dispatch_with_the_same_picks(
        monkeypatch, dtype):
    """At 1 to 8 rows on the kq route the query's rope, join and cast run
    as one kernel (row_kernels.idx_q) and the picks are those of the ops'
    query, bit for bit; GMLX_HY4_IDX_Q_KERNEL=0 keeps the ops."""
    if (mx.default_device().type != mx.DeviceType.gpu
            or flash._kq_indexer_kernels() is None
            or flash.row_kernels._idx_q_kernel() is None):
        pytest.skip("kq indexer kernels unavailable")
    took = []
    real = flash.row_kernels.idx_q

    def spy(*a, **kw):
        took.append(int(a[0].shape[1]))
        return real(*a, **kw)

    monkeypatch.setattr(flash.row_kernels, "idx_q", spy)
    idx = _indexer(dtype)
    pools = []
    for _ in range(2):
        mx.random.seed(15)
        n0 = TOPK + 401
        pool = flash.DS4PoolingCache(KPOOL, lookback=False)
        idx(mx.random.normal((1, n0, HIDDEN)).astype(dtype),
            mx.random.normal((1, n0, RANK)).astype(dtype), pool, 0)
        pools.append(pool)
    offset = n0
    for length in (1, 3, 8):
        took.clear()
        x = mx.random.normal((1, length, HIDDEN)).astype(dtype)
        qr = mx.random.normal((1, length, RANK)).astype(dtype)
        got = idx(x, qr, pools[0], offset)
        monkeypatch.setenv("GMLX_HY4_IDX_Q_KERNEL", "0")
        want = idx(x, qr, pools[1], offset)
        monkeypatch.delenv("GMLX_HY4_IDX_Q_KERNEL")
        assert took == [length]
        assert got.dtype == want.dtype == mx.int32
        np.testing.assert_array_equal(np.array(got), np.array(want))
        offset += length


@pytest.mark.parametrize("dtype", [mx.bfloat16, mx.float16])
def test_a_decode_step_scores_its_pools_as_its_row_of_a_decode_batch(
        monkeypatch, dtype):
    """A request's decode step alone and its row of a decode batch
    (select_rows) score the pools with the same query, keys and head
    weights, bit for bit, and so pick the same pools. The step alone took
    its head weights on the one-row gemv and the batch row on the row
    kernel; the two sums round apart, and a pool tied in 16 bits at the
    threshold went one way alone and the other in the batch."""
    if (mx.default_device().type != mx.DeviceType.gpu
            or flash._kq_indexer_kernels() is None
            or flash.row_kernels._router_kernel() is None):
        pytest.skip("kq indexer kernels unavailable")
    hidden = 512
    seen = []
    score, select = flash._kq_indexer_kernels()

    def rec(q, keys, w, *a, **kw):
        seen.append((q, keys, w))
        return score(q, keys, w, *a, **kw)

    monkeypatch.setattr(flash, "_kq_indexer_kernels", lambda: (rec, select))
    idx = _indexer(dtype, hidden)
    pools = []
    for _ in range(2):
        mx.random.seed(17)
        n0 = TOPK + 401
        pool = flash.DS4PoolingCache(KPOOL, lookback=False)
        idx(mx.random.normal((1, n0, hidden)).astype(dtype),
            mx.random.normal((1, n0, RANK)).astype(dtype), pool, 0)
        pools.append(pool)
    batch = type(pools[1]).merge([pools[1]])
    offset = n0
    # Past two pool groups, so the batch's own pooled keys are read too.
    for step in range(2 * KPOOL + 1):
        x = mx.random.normal((1, 1, hidden)).astype(dtype)
        qr = mx.random.normal((1, 1, RANK)).astype(dtype)
        seen.clear()
        alone = idx(x, qr, pools[0], offset)
        row, binds = idx.select_rows(x, qr, batch, (offset,))
        mx.eval(alone, row)
        assert binds == [True] and len(seen) == 2
        # The batch row scores its whole pool buffer, its own group's pool
        # past the ones it sees as hidden: the keys alone are its prefix.
        (qa, ka, wa), (qb, kb, wb) = seen
        assert kb is batch.buffer and ka.shape[1] <= kb.shape[1]
        kb = kb[:, :ka.shape[1]]
        for a, b in ((qa, qb), (ka, kb), (wa, wb)):
            assert a.shape == b.shape and a.dtype == b.dtype
            assert mx.array_equal(a, b).item(), step
        np.testing.assert_array_equal(np.array(alone), np.array(row))
        offset += 1


@pytest.mark.parametrize("dtype", [mx.bfloat16, mx.float16])
def test_a_decode_batch_scores_its_pool_buffer_without_a_copy(
        monkeypatch, dtype):
    """A decode batch's rows score the batch's pool buffer itself. The
    route passed the first pools every row sees, a slice kq copied whole
    on every step of every indexed layer. The buffer grows a step of pools
    at a time; a row's pools past its own and the columns past every
    row's are hidden and never picked, and each row picks its fp32 top
    pools."""
    if (mx.default_device().type != mx.DeviceType.gpu
            or flash._kq_indexer_kernels() is None
            or flash.row_kernels._router_kernel() is None):
        pytest.skip("kq indexer kernels unavailable")
    hidden = 512
    seen = []
    score, select = flash._kq_indexer_kernels()

    def rec(q, keys, w, *a, **kw):
        seen.append(keys)
        return score(q, keys, w, *a, **kw)

    monkeypatch.setattr(flash, "_kq_indexer_kernels", lambda: (rec, select))
    idx = _indexer(dtype, hidden)
    mx.random.seed(23)
    pools, offsets = [], []
    for n0 in (TOPK + 401, 3 * TOPK + 2):
        pool = flash.DS4PoolingCache(KPOOL, lookback=False)
        idx(mx.random.normal((1, n0, hidden)).astype(dtype),
            mx.random.normal((1, n0, RANK)).astype(dtype), pool, 0)
        pools.append(pool)
        offsets.append(n0)
    batch = type(pools[0]).merge(pools)
    for step in range(2 * KPOOL + 1):
        x = mx.random.normal((2, 1, hidden)).astype(dtype)
        qr = mx.random.normal((2, 1, RANK)).astype(dtype)
        seen.clear()
        sel, binds = idx.select_rows(x, qr, batch, tuple(offsets))
        mx.eval(sel)
        assert binds == [True, True] and len(seen) == 1
        assert seen[0] is batch.buffer
        assert batch.buffer.shape[1] % flash._POOL_GROW == 0
        got = np.array(sel)
        for r, offset in enumerate(offsets):
            visible = offset // KPOOL
            picks = got[r, 0]
            assert len(set(picks.tolist())) == SELECT
            assert picks.min() >= 0 and picks.max() < visible, (step, r)
            ref = _ref_scores(idx, x[r:r + 1], qr[r:r + 1],
                              batch.pooled[r:r + 1], offset)[0, :visible]
            thr = np.partition(ref, -SELECT)[-SELECT]
            tol = abs(thr) * 2.0 ** -9 + 1e-4
            assert ref[picks].min() >= thr - tol, (step, r)
            clear = np.flatnonzero(ref > thr + tol)
            assert np.isin(clear, picks).all(), (step, r)
        offsets = [o + 1 for o in offsets]


@pytest.mark.parametrize("switch", ["GMLX_HY4_IDX_W_ROWS",
                                    "GMLX_HY4_ROUTER_SPLIT",
                                    "GMLX_HY4_IDX_KQ"])
def test_a_batch_row_scores_as_alone_under_each_switch_off(monkeypatch,
                                                           switch):
    """Each row of a decode batch takes its head weights as its step
    alone does under every lever setting, so its pool scores are its
    scores alone, bit for bit. The batch rows followed
    GMLX_HY4_ROUTER_SPLIT on the row kernel or the skinny kernel where a
    step alone follows GMLX_HY4_IDX_W_ROWS, or on the ops route takes
    the float32 GEMV."""
    if (mx.default_device().type != mx.DeviceType.gpu
            or flash._kq_indexer_kernels() is None
            or flash.row_kernels._router_kernel() is None):
        pytest.skip("kq indexer kernels unavailable")
    monkeypatch.setenv(switch, "0")
    dtype, hidden = mx.bfloat16, 512
    seen = []
    score, select = flash._kq_indexer_kernels()

    def rec(q, keys, w, *a, **kw):
        out = score(q, keys, w, *a, **kw)
        seen.append(out)
        return out

    part = mx.argpartition

    def rec_part(a, *args, **kw):
        seen.append(-a)
        return part(a, *args, **kw)

    monkeypatch.setattr(flash, "_kq_indexer_kernels", lambda: (rec, select))
    monkeypatch.setattr(mx, "argpartition", rec_part)
    idx = _indexer(dtype, hidden)
    mx.random.seed(29)
    lengths = (TOPK + 401, 3 * TOPK + 2)
    prompts = [(mx.random.normal((1, n, hidden)).astype(dtype),
                mx.random.normal((1, n, RANK)).astype(dtype))
               for n in lengths]
    alone, rows = [], []
    for (x0, q0) in prompts:
        for keep in (alone, rows):
            pool = flash.DS4PoolingCache(KPOOL, lookback=False)
            idx(x0, q0, pool, 0)
            keep.append(pool)
    batch = type(rows[0]).merge(rows)
    offsets = list(lengths)
    for step in range(KPOOL + 1):
        x = mx.random.normal((2, 1, hidden)).astype(dtype)
        qr = mx.random.normal((2, 1, RANK)).astype(dtype)
        seen.clear()
        solo = [idx(x[r:r + 1], qr[r:r + 1], alone[r], offsets[r])
                for r in range(2)]
        sel, binds = idx.select_rows(x, qr, batch, tuple(offsets))
        mx.eval(solo, sel)
        assert binds == [True, True] and len(seen) == 3
        for r in range(2):
            visible = offsets[r] // KPOOL
            a = seen[r].reshape(-1)[:visible]
            b = seen[2][r].reshape(-1)[:visible]
            assert mx.array_equal(a, b).item(), (step, r)
            np.testing.assert_array_equal(np.sort(np.array(solo[r])),
                                          np.sort(np.array(sel[r:r + 1])))
        offsets = [o + 1 for o in offsets]
