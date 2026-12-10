"""The QSA gather kernels copy K and V rows by plain assignment, which
Metal makes into the same type, into float from either 16-bit type and
into half from float, and no other way. QSAKVCache.gather_kv and
gather_kv_sel read a base whose dtype the query's does not match (a short
prompt's float32 keys under a bf16 verify) through the op path exactly
where the copy fails to compile. Metal only."""

from __future__ import annotations

import mlx.core as mx
import pytest

from helpers import _real_apple_gpu

import gmlx.models.qwen4_exp.model as q4

pytestmark = pytest.mark.skipif(
    not _real_apple_gpu(), reason="the gather kernels are Metal only")


def _probe_gather(kern_of, src, dst):
    """Whether a gather kernel's copy from ``src`` into ``dst`` compiles,
    on a small call: a base of 2 blocks of 4 rows and a tail of 4."""
    B, H, D, R, bl, T = 1, 2, 32, 4, 8, 4
    mx.random.seed(0)
    kb = mx.random.normal((B, H, bl, D)).astype(src)
    kt = mx.random.normal((B, H, T, D)).astype(src)
    meta = mx.array([bl], dtype=mx.int32)
    if kern_of == "rows":
        rows = mx.array([[0, 3, 7, 8, 9, 11]], dtype=mx.int32)
        inputs, n = [kb, kt, kb, kt, rows, meta], rows.shape[1]
        kern = q4._make_kv_gather_kernel()
    else:
        sel = mx.array([[[0, 1], [1, 0]]], dtype=mx.int32)
        tail = mx.array([[8, 9, 10, 11], [8, 9, 10, 11]], dtype=mx.int32)
        inputs, n = [kb, kt, kb, kt, sel, tail, meta], 2 * 3 * R
        kern = q4._make_kv_gather_sel_kernel()
    total = B * H * n * (D // 16)
    try:
        ko, vo = kern(inputs=inputs, grid=(total, 1, 1),
                      threadgroup=(total, 1, 1),
                      output_shapes=[(B, H, n, D)] * 2,
                      output_dtypes=[dst, dst])
        mx.eval(ko, vo)
    except RuntimeError:
        return False, kb
    return True, kb


@pytest.mark.parametrize("kern_of", ["rows", "sel"])
def test_the_gather_guard_matches_what_compiles(kern_of):
    """Over all nine dtype pairs: QSAKVCache sends a read to the op path
    exactly where the kernel's copy fails to compile."""
    types = (mx.float32, mx.bfloat16, mx.float16)
    for src in types:
        for dst in types:
            ok, kb = _probe_gather(kern_of, src, dst)
            assert q4._kv_copy_fails(dst, kb) == (not ok), (src, dst)
