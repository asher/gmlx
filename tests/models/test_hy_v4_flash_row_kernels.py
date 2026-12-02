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

from gmlx.models.hy_v4_flash import row_kernels

LATENT, ROPE = row_kernels.LATENT, row_kernels.ROPE
HEADS, NOPE = 16, 128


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


@pytest.mark.parametrize("dtype", [mx.bfloat16, mx.float16])
@pytest.mark.parametrize("experts,width", [(512, 3072), (24, 512)])
def test_a_verify_block_s_router_logits_are_each_row_s_bits(
        dtype, experts, width, monkeypatch):
    # The gate read once for every row of the block, each row's sums in
    # the one-row kernel's order: its bits, row by row.
    if not _gpu():
        pytest.skip("Metal row kernels unavailable")
    mx.random.seed(9)
    w = mx.random.normal((experts, width)) * 0.05
    for rows in range(2, row_kernels.MAX_ROWS + 1):
        x = mx.random.normal((1, rows, width)).astype(dtype)
        got = row_kernels.router_logits(x, w)
        want = mx.concatenate(
            [row_kernels.router_logits(x[:, j:j + 1], w)
             for j in range(rows)], axis=1)
        assert got.shape == want.shape == (1, rows, experts)
        np.testing.assert_array_equal(np.array(got.view(mx.uint32)),
                                      np.array(want.view(mx.uint32)))
    monkeypatch.setenv("GMLX_HY4_ROUTER_ROWS", "0")
    np.testing.assert_array_equal(
        np.array(row_kernels.router_logits(x, w).view(mx.uint32)),
        np.array(want.view(mx.uint32)))
