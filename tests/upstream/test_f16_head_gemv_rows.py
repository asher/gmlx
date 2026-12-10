"""The head gemv's row-pass kernel keeps the sums of the first kernel.

``_f16_head_gemv`` takes K in whole 8-input loads with the M rows split
into passes across the grid; every row's sums are the first kernel's, so
its bits are too, at every width, dtype and shape.
"""

from __future__ import annotations

import importlib

import mlx.core as mx
import pytest

from helpers import _real_apple_gpu

gp = importlib.import_module("gmlx.upstream.gdn_patches")

gpu_only = pytest.mark.skipif(
    not _real_apple_gpu(), reason="needs a real Apple GPU")


def _first_kernel(x, w):
    B, M, K = x.shape
    N = w.shape[0]
    return gp._F16_HEAD_GEMV(
        inputs=[mx.contiguous(x), w],
        template=[("TX", x.dtype), ("TW", w.dtype), ("VERIFY_T", M),
                  ("K", K), ("N_SIZE", N)],
        grid=(32, 2 * ((N + 7) // 8), B), threadgroup=(32, 2, 1),
        output_shapes=[(B, M, N)], output_dtypes=[x.dtype])[0]


@gpu_only
@pytest.mark.parametrize("xdt,wdt", [(mx.float32, mx.bfloat16),
                                     (mx.float32, mx.float16),
                                     (mx.bfloat16, mx.bfloat16)])
@pytest.mark.parametrize("K,N", [(64, 13), (72, 6), (512, 96), (2048, 260),
                                 (2048, 8192)])
@pytest.mark.parametrize("B", [1, 2])
def test_row_passes_have_the_first_kernels_bits(B, K, N, xdt, wdt):
    """Every width the plan splits differently (1 to 16 rows), K short of
    a whole 64-input step, N off the 4-row tile, and N wide enough for
    one pass at 5 to 8 rows."""
    for M in range(1, 17):
        mx.random.seed(M * 31 + K)
        x = mx.random.normal((B, M, K)).astype(xdt)
        w = (mx.random.normal((N, K)) * 0.05).astype(wdt)
        got = gp._f16_head_gemv(x, w)
        assert got.dtype == xdt and got.shape == (B, M, N)
        assert mx.array_equal(got, _first_kernel(x, w)), (B, M, K, N)


def _count(monkeypatch):
    seen = []
    for name in ("_F16_HEAD_ROWS", "_F16_HEAD_GEMV"):
        def kern(*args, _name=name, **kwargs):
            seen.append(_name)
            spec = kwargs["output_shapes"][0]
            return [mx.zeros(spec, kwargs["output_dtypes"][0])]
        monkeypatch.setattr(gp, name, kern)
    monkeypatch.setattr(gp, "gpu_active", lambda: True)
    return seen


@pytest.mark.parametrize("K,lever,want", [(64, True, "_F16_HEAD_ROWS"),
                                          (68, True, "_F16_HEAD_GEMV"),
                                          (64, False, "_F16_HEAD_GEMV")])
def test_the_first_kernel_keeps_k_off_eight_and_the_lever(monkeypatch, K,
                                                          lever, want):
    seen = _count(monkeypatch)
    monkeypatch.setattr(gp, "_HEAD_ROWS_ON", lever)
    y = gp._f16_head_gemv(mx.zeros((1, 3, K)), mx.zeros((5, K), mx.bfloat16))
    assert y.shape == (1, 3, 5)
    assert seen == [want]


@pytest.mark.parametrize("M,N,plan", [
    (1, 512, (1, 2, 4)), (4, 8192, (4, 2, 4)), (5, 2048, (3, 2, 4)),
    (6, 4096, (3, 2, 4)), (7, 2048, (2, 2, 4)), (8, 2048, (4, 2, 4)),
    (5, 8192, (5, 1, 2)), (8, 8192, (8, 1, 2)), (9, 8192, (8, 1, 2)),
    (16, 512, (8, 1, 2))])
def test_row_pass_plan(M, N, plan):
    assert gp._head_rows_plan(M, N) == plan
