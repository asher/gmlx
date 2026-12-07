"""Hy4-flash row kernels: the fused key row and query rows of a decode
step against the ops they replace (RMSNorm, rope, the join).

The kernels repeat the arithmetic of mx.fast.rms_norm and mx.fast.rope,
so the gate is equal bits.
"""
from __future__ import annotations

import mlx.core as mx
import mlx.nn as nn
import numpy as np
import pytest

from gmlx.models.hy_v4_flash import model as flash
from gmlx.models.hy_v4_flash import row_kernels
from test_hy_v4_flash_indexer_kq import _args as _idx_args

LATENT, ROPE = row_kernels.LATENT, row_kernels.ROPE
HEADS, NOPE = 16, 128
# The indexer's head: 64 values beside its 64-wide rope half.
IDX_DIM = 128


def _gpu() -> bool:
    return (mx.default_device().type == mx.DeviceType.gpu
            and row_kernels._kernels() is not None)


def _bits(a: mx.array) -> np.ndarray:
    return np.array(a.view(mx.uint16))


def _norm(dtype) -> nn.RMSNorm:
    norm = nn.RMSNorm(LATENT, eps=1e-5)
    norm.weight = mx.random.normal((LATENT,)).astype(dtype)
    return norm


def _ops_kv(compressed, norm, rope, offset):
    B, L, _ = compressed.shape
    lat, pe = mx.split(compressed, [LATENT], axis=-1)
    pe = pe.reshape(B, L, 1, ROPE).transpose(0, 2, 1, 3)
    lat = mx.expand_dims(norm(lat), axis=1)
    return mx.concatenate([lat, rope(pe, offset)], axis=-1)


def _ops_q(emb, q_flat, rope, offset):
    B, H, L, _ = emb.shape
    q = q_flat.reshape(B, L, H, -1).transpose(0, 2, 1, 3)
    _, pe = mx.split(q, [NOPE], axis=-1)
    return mx.concatenate([emb, rope(pe, offset)], axis=-1)


@pytest.mark.parametrize("dtype", [mx.bfloat16, mx.float16])
@pytest.mark.parametrize("theta", [1e7, 1e4])
@pytest.mark.parametrize("batch,length", [(1, 1), (1, 4), (2, 1), (3, 8)])
@pytest.mark.parametrize("traditional", [True, False])
def test_the_rows_carry_the_ops_bits(dtype, theta, batch, length,
                                     traditional):
    # Hy4-flash rotates consecutive pairs; the full Hy4 file rotates the
    # NeoX halves.
    if not _gpu():
        pytest.skip("Metal row kernels unavailable")
    mx.random.seed(11)
    norm = _norm(dtype)
    rope = nn.RoPE(ROPE, traditional=traditional, base=theta)
    for offset in (0, 1, 511, 16385, 131071, 1048577):
        # Rows of mixed size, one near zero where eps carries the norm.
        scale = mx.array([[[3.0]], [[1e-3]], [[40.0]]])[:batch]
        compressed = (mx.random.normal((batch, length, LATENT + ROPE))
                      * scale).astype(dtype)
        assert row_kernels.eligible(compressed, norm, rope, LATENT, ROPE)
        got = row_kernels.kv_row(compressed, norm, rope, offset)
        want = _ops_kv(compressed, norm, rope, offset)
        assert got.shape == want.shape and got.dtype == dtype
        np.testing.assert_array_equal(_bits(got), _bits(want))

        emb = mx.random.normal((batch, HEADS, length, LATENT)).astype(dtype)
        q_flat = mx.random.normal(
            (batch, length, HEADS * (NOPE + ROPE))).astype(dtype)
        got = row_kernels.q_row(emb, q_flat, rope, offset)
        want = _ops_q(emb, q_flat, rope, offset)
        assert got.shape == want.shape and got.dtype == dtype
        np.testing.assert_array_equal(_bits(got), _bits(want))


@pytest.mark.parametrize("dtype", [mx.bfloat16, mx.float16])
@pytest.mark.parametrize("batch", [2, 4, 8])
@pytest.mark.parametrize("traditional", [True, False])
def test_a_decode_batch_s_rows_carry_each_row_s_bits_alone(
        dtype, batch, traditional):
    # A decode batch built its key row, query rows and indexer query with
    # ops, ten dispatches a layer, where a row's step alone takes a kernel
    # each. The kernels now take each row's own position, and each row of
    # the batch's call is the row's call alone, bit for bit.
    if not _gpu():
        pytest.skip("Metal row kernels unavailable")
    mx.random.seed(13)
    norm = _norm(dtype)
    rope = nn.RoPE(ROPE, traditional=traditional, base=1e7)
    at = (0, 16385, 1, 131071, 511, 4093, 1048577, 7)[:batch]
    pos = row_kernels.batch_positions(at)
    compressed = (mx.random.normal((batch, 1, LATENT + ROPE)) * 3).astype(dtype)
    emb = mx.random.normal((batch, HEADS, 1, LATENT)).astype(dtype)
    q_flat = mx.random.normal((batch, 1, HEADS * (NOPE + ROPE))).astype(dtype)
    q_lin = (mx.random.normal((batch, 1, HEADS * IDX_DIM)) * 4).astype(dtype)
    got = (row_kernels.kv_row(compressed, norm, rope, pos, rows=True),
           row_kernels.q_row(emb, q_flat, rope, pos, rows=True),
           row_kernels.idx_q(q_lin, rope, pos, HEADS, mx.float16, rows=True))
    for b, p in enumerate(at):
        alone = (row_kernels.kv_row(compressed[b:b + 1], norm, rope, p),
                 row_kernels.q_row(emb[b:b + 1], q_flat[b:b + 1], rope, p),
                 row_kernels.idx_q(q_lin[b:b + 1], rope, p, HEADS,
                                   mx.float16))
        for g, a in zip(got, alone):
            assert g[b:b + 1].shape == a.shape and g.dtype == a.dtype
            np.testing.assert_array_equal(_bits(g[b:b + 1]), _bits(a))


def _ops_idx_q(q_lin, rope, offset, heads, out_dtype):
    B, L, _ = q_lin.shape
    q = q_lin.reshape(B, L, heads, -1).transpose(0, 2, 1, 3)
    nope, pe = mx.split(q, [q.shape[-1] - ROPE], axis=-1)
    q = mx.concatenate([nope, rope(pe, offset)], axis=-1)
    return q.astype(out_dtype)


@pytest.mark.parametrize("dtype,out", [(mx.bfloat16, mx.float16),
                                       (mx.float16, mx.float16),
                                       (mx.bfloat16, mx.bfloat16)])
@pytest.mark.parametrize("batch,length", [(1, 1), (1, 3), (2, 6), (1, 8)])
@pytest.mark.parametrize("traditional", [True, False])
def test_the_indexer_query_carries_the_ops_bits(dtype, out, batch, length,
                                                traditional):
    # The indexer's 16 heads of 128 (64 rotated) from its projection, in
    # the pool's type as the kq score reads it: the rope rounds to the
    # projection's type before the cast, as on the ops.
    if not _gpu():
        pytest.skip("Metal row kernels unavailable")
    mx.random.seed(12)
    rope = nn.RoPE(ROPE, traditional=traditional, base=1e7)
    for offset in (0, 7, 16385, 1048577):
        q_lin = (mx.random.normal((batch, length, HEADS * IDX_DIM)) * 4
                 ).astype(dtype)
        assert row_kernels.idx_q_eligible(q_lin, rope, HEADS, IDX_DIM, out)
        got = row_kernels.idx_q(q_lin, rope, offset, HEADS, out)
        want = _ops_idx_q(q_lin, rope, offset, HEADS, out)
        assert got.shape == want.shape and got.dtype == out
        np.testing.assert_array_equal(_bits(got), _bits(want))


def test_the_indexer_query_leaves_other_shapes_to_the_ops(monkeypatch):
    if not _gpu():
        pytest.skip("Metal row kernels unavailable")
    rope = nn.RoPE(ROPE, traditional=True, base=1e7)
    x = mx.zeros((1, 3, HEADS * IDX_DIM), dtype=mx.bfloat16)
    assert row_kernels.idx_q_eligible(x, rope, HEADS, IDX_DIM, mx.float16)
    # A prefill chunk, fp32 rows or query, another rope width, a scaled
    # rope, a head no wider than its rope half.
    wide = mx.zeros((1, row_kernels.MAX_ROWS + 1, HEADS * IDX_DIM),
                    dtype=mx.bfloat16)
    assert not row_kernels.idx_q_eligible(wide, rope, HEADS, IDX_DIM,
                                          mx.float16)
    assert not row_kernels.idx_q_eligible(x.astype(mx.float32), rope, HEADS,
                                          IDX_DIM, mx.float16)
    assert not row_kernels.idx_q_eligible(x, rope, HEADS, IDX_DIM, mx.float32)
    assert not row_kernels.idx_q_eligible(
        x, nn.RoPE(32, traditional=True, base=1e7), HEADS, IDX_DIM, mx.float16)
    assert not row_kernels.idx_q_eligible(
        x, nn.RoPE(ROPE, traditional=True, base=1e7, scale=0.5), HEADS,
        IDX_DIM, mx.float16)
    assert not row_kernels.idx_q_eligible(
        mx.zeros((1, 3, HEADS * ROPE), dtype=mx.bfloat16), rope, HEADS,
        ROPE, mx.float16)
    monkeypatch.setenv("GMLX_HY4_IDX_Q_KERNEL", "0")
    assert not row_kernels.idx_q_eligible(x, rope, HEADS, IDX_DIM, mx.float16)


def test_the_kernels_leave_other_shapes_to_the_ops(monkeypatch):
    if not _gpu():
        pytest.skip("Metal row kernels unavailable")
    norm = _norm(mx.bfloat16)
    rope = nn.RoPE(ROPE, traditional=True, base=1e4)
    x = mx.zeros((1, 1, LATENT + ROPE), dtype=mx.bfloat16)
    assert row_kernels.eligible(x, norm, rope, LATENT, ROPE)
    # A prefill chunk, fp32 rows, another rank, a scaled rope.
    wide = mx.zeros((1, row_kernels.MAX_ROWS + 1, LATENT + ROPE),
                    dtype=mx.bfloat16)
    assert not row_kernels.eligible(wide, norm, rope, LATENT, ROPE)
    assert not row_kernels.eligible(
        x.astype(mx.float32), norm, rope, LATENT, ROPE)
    assert not row_kernels.eligible(x, norm, rope, 256, ROPE)
    assert not row_kernels.eligible(
        x, norm, nn.RoPE(ROPE, traditional=True, base=1e4, scale=0.5),
        LATENT, ROPE)
    monkeypatch.setenv("GMLX_HY4_ROW_KERNEL", "0")
    assert not row_kernels.eligible(x, norm, rope, LATENT, ROPE)


@pytest.mark.parametrize("dtype", [mx.bfloat16, mx.float16])
@pytest.mark.parametrize("rows", [1, 3])
def test_router_logits_are_the_fp32_products(dtype, rows, monkeypatch):
    if not _gpu():
        pytest.skip("Metal row kernels unavailable")
    mx.random.seed(5)
    experts, width = 24, 512
    w = mx.random.normal((experts, width)) * 0.05
    x = mx.random.normal((1, rows, width)).astype(dtype)
    assert row_kernels.router_eligible(x, w)
    got = np.array(row_kernels.router_logits(x, w))
    want = (np.array(x.astype(mx.float32)).astype(np.float64)
            @ np.array(w).astype(np.float64).T)
    assert got.shape == (1, rows, experts)
    np.testing.assert_allclose(
        got, want, rtol=0, atol=1e-5 * np.abs(want).max())
    # A prefill chunk, a width that does not split, fp32 rows, the switch.
    wide = mx.zeros((1, row_kernels.MAX_ROWS + 1, width), dtype=dtype)
    assert not row_kernels.router_eligible(wide, w)
    assert not row_kernels.router_eligible(x[..., :500], w[:, :500])
    assert not row_kernels.router_eligible(x.astype(mx.float32), w)
    # A caller's own switch: the indexer's head weights keep theirs.
    monkeypatch.setenv("GMLX_HY4_ROUTER_SPLIT", "0")
    assert not row_kernels.router_eligible(x, w)
    assert row_kernels.router_eligible(x, w, "GMLX_HY4_IDX_W_ROWS")
    monkeypatch.setenv("GMLX_HY4_IDX_W_ROWS", "0")
    assert not row_kernels.router_eligible(x, w, "GMLX_HY4_IDX_W_ROWS")


def _ops_picked(sel, own, r):
    B, L, _ = sel.shape
    pos = (sel[..., None] * r + mx.arange(r)).reshape(B, L, -1)
    seen = mx.broadcast_to(
        (sel < own)[..., None], sel.shape + (r,)).reshape(B, L, -1)
    return mx.where(seen, pos, -1).astype(mx.int32)


@pytest.mark.parametrize("batch,length,picks", [
    (1, 2, 511),     # a verify block at the released model's selection
    (1, 8, 511),
    (2, 5, 7),
    (1, 300, 7),     # a prefill chunk
])
def test_picked_rows_are_the_ops_rows(batch, length, picks, monkeypatch):
    if not _gpu():
        pytest.skip("Metal row kernels unavailable")
    r, offset = 4, 4093
    rng = np.random.default_rng(length)
    own = ((offset + np.arange(length)) // r).astype(np.int32)
    # Picks on both sides of each row's group, its edge among them.
    sel = rng.integers(0, own.max() + 3, (batch, length, picks))
    sel[..., 0] = own - 1
    sel[..., -1] = own
    sel = mx.array(sel.astype(np.int32))
    own = mx.array(own.reshape(1, length, 1))
    assert row_kernels.picked_eligible(sel, own)
    got = row_kernels.picked_rows(sel, own, r)
    want = _ops_picked(sel, own, r)
    assert got.shape == want.shape == (batch, length, picks * r)
    assert got.dtype == mx.int32
    np.testing.assert_array_equal(np.array(got), np.array(want))
    assert not row_kernels.picked_eligible(sel.astype(mx.uint32), own)
    # No picks: no kernel launch of zero threads.
    assert not row_kernels.picked_eligible(sel[..., :0], own)
    monkeypatch.setenv("GMLX_HY4_PICKED_KERNEL", "0")
    assert not row_kernels.picked_eligible(sel, own)


@pytest.mark.parametrize("batch,picks", [(2, 511), (4, 511), (3, 7)])
def test_a_decode_batch_s_picked_rows_are_the_ops_rows(batch, picks,
                                                       monkeypatch):
    # A decode batch's row list: each row's picks past its left padding,
    # -1s for a row whose selection does not bind (picks of -1), and for a
    # pick at or past the row's own group.
    if not _gpu():
        pytest.skip("Metal row kernels unavailable")
    r = 4
    rng = np.random.default_rng(batch)
    own = rng.integers(600, 5000, batch).astype(np.int32)
    pads = rng.integers(0, 9, batch).astype(np.int32)
    sel = np.stack([rng.integers(0, o, picks) for o in own])[:, None]
    sel[0, 0, -1] = own[0]
    sel[-1] = -1
    own[-1] = -1
    sel = mx.array(sel.astype(np.int32))
    own_m = mx.array(own.reshape(batch, 1, 1))
    base = mx.array(pads)
    assert row_kernels.picked_batch_eligible(sel)
    got = row_kernels.picked_rows_batch(sel, own_m, base, r)
    s = sel[..., None]
    rows = s * r + mx.arange(r) + base[:, None, None, None]
    want = mx.where((s >= 0) & (s < own_m[..., None]), rows, -1)
    want = want.reshape(batch, 1, -1).astype(mx.int32)
    assert got.shape == want.shape == (batch, 1, picks * r)
    assert got.dtype == mx.int32
    np.testing.assert_array_equal(np.array(got), np.array(want))
    assert not row_kernels.picked_batch_eligible(sel.astype(mx.uint32))
    assert not row_kernels.picked_batch_eligible(sel[..., :0])
    monkeypatch.setenv("GMLX_HY4_PICKED_KERNEL", "0")
    assert not row_kernels.picked_batch_eligible(sel)


def _u32(a: mx.array) -> np.ndarray:
    return np.array(a.view(mx.uint32))


# The gates router_logits serves: Hy4-flash's MoE gate, the indexer's head
# weights, its DFly2 drafter's gate, Hy4's gate, and a small one.
_GATES = [(512, 3072), (16, 3072), (128, 3072), (256, 6144), (24, 512)]


@pytest.mark.parametrize("dtype", [mx.bfloat16, mx.float16])
@pytest.mark.parametrize("experts,width", _GATES)
def test_a_verify_block_s_router_logits_are_each_row_s_bits(
        dtype, experts, width, monkeypatch):
    # The rows kernel reads the gate once for every row of the block, each
    # row's sums in the one-row kernel's order: its bits, row by row, at
    # every width, whichever kernel router_logits picks for the gate.
    if not _gpu():
        pytest.skip("Metal row kernels unavailable")
    mx.random.seed(9)
    w = mx.random.normal((experts, width)) * 0.05
    shapes = [(1, rows, width) for rows in range(2, row_kernels.MAX_ROWS + 1)]
    for shape in shapes + [(2, 3, width)]:
        x = mx.random.normal(shape).astype(dtype)
        flat = x.reshape(-1, 1, width)
        want = mx.concatenate(
            [row_kernels.router_logits(flat[j], w)
             for j in range(flat.shape[0])]).reshape(shape[:-1] + (experts,))
        for got in (row_kernels._router_rows(x, w),
                    row_kernels.router_logits(x, w)):
            assert got.shape == want.shape
            np.testing.assert_array_equal(_u32(got), _u32(want))
    monkeypatch.setenv("GMLX_HY4_ROUTER_ROWS", "0")
    np.testing.assert_array_equal(_u32(row_kernels.router_logits(x, w)),
                                  _u32(want))


def _count_rows_kernel(monkeypatch):
    calls = []
    real = row_kernels._router_rows

    def spy(x, w):
        calls.append(x.size // x.shape[-1])
        return real(x, w)
    monkeypatch.setattr(row_kernels, "_router_rows", spy)
    return calls


@pytest.mark.parametrize("experts,width,most", [
    (512, 3072, 8), (512, 6144, 2), (256, 6144, 2), (128, 3072, 2),
    (16, 3072, 1), (64, 3072, 1)])
def test_a_gate_takes_the_rows_kernel_where_it_was_timed_ahead(
        experts, width, most, monkeypatch):
    # 2 to ``most`` rows take the rows kernel; more, one row, or a call of
    # more than MAX_ROWS rows (a prefill chunk) the one-row kernel.
    if not _gpu():
        pytest.skip("Metal row kernels unavailable")
    calls = _count_rows_kernel(monkeypatch)
    assert row_kernels.rows_kernel_rows(experts, width) == most
    w = mx.zeros((experts, width))
    for rows in range(1, row_kernels.MAX_ROWS + 2):
        mx.eval(row_kernels.router_logits(
            mx.zeros((1, rows, width), dtype=mx.bfloat16), w))
    assert calls == list(range(2, most + 1))


def test_a_call_past_max_rows_keeps_the_one_row_kernel(monkeypatch):
    if not _gpu():
        pytest.skip("Metal row kernels unavailable")
    calls = _count_rows_kernel(monkeypatch)
    monkeypatch.setattr(row_kernels, "rows_kernel_rows", lambda e, k: 64)
    w = mx.zeros((512, 3072))
    mx.eval(row_kernels.router_logits(
        mx.zeros((1, row_kernels.MAX_ROWS + 1, 3072), dtype=mx.bfloat16), w))
    assert calls == []


class _Gate(nn.Module):
    def __init__(self, experts, width):
        super().__init__()
        self.weight = mx.zeros((experts, width))
        self.e_score_correction_bias = mx.zeros((experts,))


def test_the_load_builds_each_width_a_gate_takes(monkeypatch):
    # Every rows-kernel width of each gate shape once, for the rows'
    # dtype; a gate the rows kernel never takes and a wide fp32 linear
    # with no correction bias build none. Either router switch off builds
    # none.
    if not _gpu():
        pytest.skip("Metal row kernels unavailable")
    calls = _count_rows_kernel(monkeypatch)
    model = nn.Module()
    model.layers = [_Gate(512, 3072), _Gate(512, 3072), _Gate(512, 6144),
                    _Gate(128, 3072), _Gate(16, 3072)]
    model.proj = nn.Linear(3072, 1024, bias=False)
    assert row_kernels.warm_router_rows(model, mx.bfloat16) == 9
    assert sorted(calls) == [2, 2, 2, 3, 4, 5, 6, 7, 8]
    assert row_kernels.warm_router_rows(model, mx.float32) == 0
    for switch in ("GMLX_HY4_ROUTER_ROWS", "GMLX_HY4_ROUTER_SPLIT"):
        with monkeypatch.context() as m:
            m.setenv(switch, "0")
            assert row_kernels.warm_router_rows(model, mx.bfloat16) == 0
    assert len(calls) == 9


def test_a_failed_build_logs_one_line_at_load(monkeypatch, capsys):
    # The widths before the failure are built, the rest are left to their
    # first call, and the load says so in one line.
    if not _gpu():
        pytest.skip("Metal row kernels unavailable")
    built, real = [], row_kernels._router_rows

    def fails_third(x, w):
        if len(built) == 2:
            raise RuntimeError("Unable to build metal library\nline two")
        built.append(x.size // x.shape[-1])
        return real(x, w)
    monkeypatch.setattr(row_kernels, "_router_rows", fails_third)
    model = nn.Module()
    model.layers = [_Gate(512, 3072)]
    capsys.readouterr()
    assert row_kernels.warm_router_rows(model, mx.bfloat16) == 2
    err = capsys.readouterr().err.splitlines()
    assert len(err) == 1, err
    assert "Unable to build metal library" in err[0] and "after 2" in err[0]


def _warm_model(dtype=mx.bfloat16):
    """Two attentions of the row kernels' shape (heads 4 and 2, consecutive
    pairs), one of another latent width, and an indexer on kq's route."""
    model = nn.Module()
    model.layers = []
    for heads, latent in ((4, LATENT), (2, LATENT), (4, 256)):
        attn = nn.Module()
        attn.kv_a_layernorm = nn.RMSNorm(latent)
        attn.kv_a_layernorm.weight = mx.ones((latent,), dtype=dtype)
        attn.rope = nn.RoPE(ROPE, traditional=True, base=1e7)
        attn.num_heads, attn.q_head_dim = heads, NOPE + ROPE
        attn.kv_lora_rank, attn.qk_rope_head_dim = latent, ROPE
        model.layers.append(attn)
    idx = flash.HyV4FlashIndexer(_idx_args(), 1e7)
    assert idx.kq_route and (idx.n_heads, idx.head_dim) == (HEADS, IDX_DIM)
    model.layers.append(idx)
    return model


def test_the_load_builds_each_decode_width_of_the_row_kernels(monkeypatch):
    # Each width 1 to MAX_ROWS of each kernel the model runs is its own
    # pipeline: the key row once for the rope order the two row-kernel
    # attentions share (its kernel has no heads), the query rows of each
    # (not the one of another latent width), the indexer's query in the
    # pool's type, fp16 for bf16 activations as the indexer runs it.
    if not _gpu():
        pytest.skip("Metal row kernels unavailable")
    seen = []
    for name in ("kv_row", "q_row", "idx_q"):
        real = getattr(row_kernels, name)

        def spy(*a, _r=real, _n=name, **kw):
            out = _r(*a, **kw)
            seen.append((_n, out.shape, out.dtype))
            return out
        monkeypatch.setattr(row_kernels, name, spy)
    # Each width of a step or verify block, then a decode batch's step
    # (each row at its own position), its own kernel at width 1.
    widths = list(range(1, row_kernels.MAX_ROWS + 1)) + [1]
    on_kq = flash._kq_indexer_kernels() is not None
    model = _warm_model()
    bf = mx.bfloat16
    want = ([("kv_row", (1, 1, L, LATENT + ROPE), bf) for L in widths]
            + [("q_row", (1, h, L, LATENT + ROPE), bf)
               for h in (2, 4) for L in widths]
            + [("idx_q", (1, HEADS, L, IDX_DIM), mx.float16)
               for L in widths if on_kq])
    assert row_kernels.warm_row_kernels(model, bf) == len(want)
    assert sorted(seen, key=str) == sorted(want, key=str)
    # The switches leave their kernels unbuilt; fp32 activations build none.
    idx_n = len(widths) if on_kq else 0
    monkeypatch.setenv("GMLX_HY4_IDX_KQ", "0")
    assert row_kernels.warm_row_kernels(model, bf) == len(want) - idx_n
    monkeypatch.delenv("GMLX_HY4_IDX_KQ")
    monkeypatch.setenv("GMLX_HY4_ROW_KERNEL", "0")
    assert row_kernels.warm_row_kernels(model, bf) == idx_n
    monkeypatch.setenv("GMLX_HY4_IDX_Q_KERNEL", "0")
    assert row_kernels.warm_row_kernels(model, bf) == 0
    monkeypatch.delenv("GMLX_HY4_ROW_KERNEL")
    monkeypatch.delenv("GMLX_HY4_IDX_Q_KERNEL")
    assert row_kernels.warm_row_kernels(model, mx.float32) == 0
