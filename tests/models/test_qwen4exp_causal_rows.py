"""A causal verify block too wide for mlx's vector attention kernel (rows
times the query heads of a key head over 32) runs as row chunks the kernel
takes, so a wide block keeps the bits of the narrower blocks' rows."""

import mlx.core as mx
import numpy as np
import pytest

from helpers import _real_apple_gpu

import gmlx.models.qwen4_exp.model as M

pytestmark = pytest.mark.skipif(
    not _real_apple_gpu(), reason="needs a real Apple GPU")

D = 256
SCALE = D ** -0.5


def _qkv(H, Hkv, L, N, seed=0):
    # The verify query is float32 (float32 streams); the cache is bf16.
    rng = np.random.default_rng(seed)
    q = mx.array(rng.standard_normal((1, H, L, D)).astype(np.float32))
    k = mx.array(rng.standard_normal((1, Hkv, N, D)).astype(np.float32))
    v = mx.array(rng.standard_normal((1, Hkv, N, D)).astype(np.float32))
    return q, k.astype(mx.bfloat16), v.astype(mx.bfloat16)


def _sdpa(q, k, v, n):
    return mx.fast.scaled_dot_product_attention(
        q, k[:, :, :n], v[:, :, :n], scale=SCALE, mask="causal")


@pytest.mark.parametrize("H,Hkv", [(16, 2), (12, 2)])
@pytest.mark.parametrize("L", [5, 6, 7, 8])
@pytest.mark.parametrize("N", [40, 600, 1023])
def test_each_row_of_a_wide_block_is_the_row_alone(H, Hkv, L, N):
    # Below 1024 keys the kernel walks the keys in strides that do not
    # depend on their count: a row has the bits of its one-row call.
    q, k, v = _qkv(H, Hkv, L, N)
    out = M._causal_rows_sdpa(q, k, v, None, SCALE, "causal")
    mx.eval(out)
    for r in range(L):
        one = _sdpa(q[:, :, r:r + 1], k, v, N - L + r + 1)
        assert np.array_equal(np.array(out[:, :, r]), np.array(one[:, :, 0])), r


@pytest.mark.parametrize("L", [5, 6, 7, 8])
@pytest.mark.parametrize("N", [600, 1500, 2040])
def test_a_wide_block_keeps_the_rows_of_a_four_row_block(L, N):
    # At any depth the first four rows of a wider verify carry the bits
    # of a four row verify over the keys they see.
    q, k, v = _qkv(16, 2, L, N, seed=1)
    out = M._causal_rows_sdpa(q, k, v, None, SCALE, "causal")
    four = _sdpa(q[:, :, :4], k, v, N - L + 4)
    assert np.array_equal(np.array(out[:, :, :4]), np.array(four))


@pytest.mark.parametrize("H,Hkv,L,c", [(16, 2, 4, 0), (16, 2, 5, 4),
                                       (16, 2, 8, 4), (16, 2, 9, 0),
                                       (12, 2, 5, 0), (12, 2, 6, 5),
                                       (64, 1, 2, 0), (16, 4, 8, 0)])
def test_chunk_widths(H, Hkv, L, c):
    # 0: one call (the kernel takes the block, or no chunk would help).
    assert M._vec_chunk(H, Hkv, L) == c


def test_other_masks_and_widths_stay_one_call(monkeypatch):
    calls = []

    def spy(q, k, v, cache, scale, mask):
        calls.append((q.shape[2], k.shape[2], mask))
        return mx.zeros_like(q)

    monkeypatch.setattr(M, "scaled_dot_product_attention", spy)
    q, k, v = _qkv(16, 2, 6, 64)
    M._causal_rows_sdpa(q, k, v, None, SCALE, None)
    M._causal_rows_sdpa(q[:, :, :4], k, v, None, SCALE, "causal")
    assert calls == [(6, 64, None), (4, 64, "causal")]
    calls.clear()
    M._causal_rows_sdpa(q, k, v, None, SCALE, "causal")
    assert calls == [(4, 62, "causal"), (2, 64, "causal")]


def test_a_quantized_cache_stays_one_call(monkeypatch):
    # A quantized cache hands its keys and values packed, not as arrays.
    calls = []

    def spy(q, k, v, cache, scale, mask):
        calls.append((q.shape[2], isinstance(k, mx.array), mask))
        return mx.zeros_like(q)

    monkeypatch.setattr(M, "scaled_dot_product_attention", spy)
    q, k, v = _qkv(16, 2, 6, 64)
    packed = mx.quantize(k, group_size=64, bits=8)
    for L in (6, 2):
        M._causal_rows_sdpa(q[:, :, :L], packed, packed, None, SCALE, "causal")
    assert calls == [(6, False, "causal"), (2, False, "causal")]
