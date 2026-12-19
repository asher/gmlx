# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Asher Feldman
"""Fused 3-stream wide-residual (hyper-connection) ops and Metal JIT kernels.

NemoChonk carries three fp32 residual streams across the trunk. Each read
forms a weighted sum of the three streams and applies RMSNorm; each write
applies a 3x3 stream retention matrix plus a per-stream scaled branch update.
The GGUF converter resolves the sigmoids and diagonal retention factors into
plain float32 weights ahead of time.

On Metal GPUs with D divisible by 256, three small JIT kernels fuse adjacent
stream operations into single dispatches:
  - ``hc_read_norm``: 3-stream weighted sum + RMSNorm (1 dispatch).
  - ``hc_read2_norm``: two independent 3-stream reads + RMSNorms from the same
    streams, used at the start of Shortcut MoE blocks (1 dispatch).
  - ``hc_write_read_norm``: 3-stream mix/write + next sublayer's 3-stream read
    and RMSNorm, used between attention and FFN/MoE (1 dispatch).
  - ``hc_write``: 3-stream mix/write (1 dispatch).

On CPU or unsupported widths, compiled elementwise float32 helpers compute the
exact same unrolled arithmetic without float32 matmul (avoiding TF32 rounding).
``GMLX_NEMOCHONK_HC_JIT=0`` forces the compiled op path.
"""

from __future__ import annotations

from functools import lru_cache
from typing import Tuple

import mlx.core as mx
import mlx.nn as nn

from gmlx.envflags import env_bool

Streams = Tuple[mx.array, mx.array, mx.array]

_HEADER = """
#include <metal_simdgroup>
using namespace metal;
"""

# 256 threads per threadgroup (8 simdgroups), one threadgroup per token row.
# Thread tid owns D / 256 elements strided by 256.
_READ1_SRC = """
    const uint tid = thread_index_in_threadgroup;
    const uint lane = thread_index_in_simdgroup;
    const uint sg = simdgroup_index_in_threadgroup;
    const size_t row = size_t(threadgroup_position_in_grid.y) * size_t(D);

    const float r0 = rw[0], r1 = rw[1], r2 = rw[2];
    const float eps_v = eps[0];
    threadgroup float part[8];

    constexpr int N = D / 256;
    float vals[N];
    float ssq = 0.0f;
    #pragma unroll
    for (int j = 0; j < N; ++j) {
        const size_t idx = row + size_t(j * 256) + tid;
        const float v = fma(r0, s0[idx], fma(r1, s1[idx], r2 * s2[idx]));
        vals[j] = v;
        ssq = fma(v, v, ssq);
    }
    ssq = simd_sum(ssq);
    if (lane == 0) part[sg] = ssq;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float tot = 0.0f;
    #pragma unroll
    for (int i = 0; i < 8; ++i) tot += part[i];
    const float inv = metal::precise::rsqrt(tot / float(D) + eps_v);

    #pragma unroll
    for (int j = 0; j < N; ++j) {
        const uint col = uint(j * 256) + tid;
        out[row + col] = OutT(vals[j] * inv * float(nw[col]));
    }
"""

_READ2_SRC = """
    const uint tid = thread_index_in_threadgroup;
    const uint lane = thread_index_in_simdgroup;
    const uint sg = simdgroup_index_in_threadgroup;
    const size_t row = size_t(threadgroup_position_in_grid.y) * size_t(D);

    const float a0 = rw1[0], a1 = rw1[1], a2 = rw1[2];
    const float b0 = rw2[0], b1 = rw2[1], b2 = rw2[2];
    const float eps_v = eps[0];
    threadgroup float part1[8];
    threadgroup float part2[8];

    constexpr int N = D / 256;
    float v1[N];
    float v2[N];
    float ssq1 = 0.0f;
    float ssq2 = 0.0f;
    #pragma unroll
    for (int j = 0; j < N; ++j) {
        const size_t idx = row + size_t(j * 256) + tid;
        const float x0 = s0[idx], x1 = s1[idx], x2 = s2[idx];
        const float y1 = fma(a0, x0, fma(a1, x1, a2 * x2));
        const float y2 = fma(b0, x0, fma(b1, x1, b2 * x2));
        v1[j] = y1;
        v2[j] = y2;
        ssq1 = fma(y1, y1, ssq1);
        ssq2 = fma(y2, y2, ssq2);
    }
    ssq1 = simd_sum(ssq1);
    ssq2 = simd_sum(ssq2);
    if (lane == 0) {
        part1[sg] = ssq1;
        part2[sg] = ssq2;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float tot1 = 0.0f, tot2 = 0.0f;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        tot1 += part1[i];
        tot2 += part2[i];
    }
    const float inv1 = metal::precise::rsqrt(tot1 / float(D) + eps_v);
    const float inv2 = metal::precise::rsqrt(tot2 / float(D) + eps_v);

    #pragma unroll
    for (int j = 0; j < N; ++j) {
        const uint col = uint(j * 256) + tid;
        out1[row + col] = OutT(v1[j] * inv1 * float(nw1[col]));
        out2[row + col] = OutT(v2[j] * inv2 * float(nw2[col]));
    }
"""

_WRITE_READ_SRC = """
    const uint tid = thread_index_in_threadgroup;
    const uint lane = thread_index_in_simdgroup;
    const uint sg = simdgroup_index_in_threadgroup;
    const size_t row = size_t(threadgroup_position_in_grid.y) * size_t(D);

    const float m00 = mw[0], m01 = mw[1], m02 = mw[2];
    const float m10 = mw[3], m11 = mw[4], m12 = mw[5];
    const float m20 = mw[6], m21 = mw[7], m22 = mw[8];
    const float w0 = ww[0], w1 = ww[1], w2 = ww[2];
    const float r0 = rw[0], r1 = rw[1], r2 = rw[2];
    const float eps_v = eps[0];
    threadgroup float part[8];

    constexpr int N = D / 256;
    float vals[N];
    float ssq = 0.0f;
    #pragma unroll
    for (int j = 0; j < N; ++j) {
        const size_t idx = row + size_t(j * 256) + tid;
        const float x0 = s0[idx], x1 = s1[idx], x2 = s2[idx];
        const float u = float(upd[idx]);
        const float n0 = fma(m00, x0, fma(m01, x1, fma(m02, x2, w0 * u)));
        const float n1 = fma(m10, x0, fma(m11, x1, fma(m12, x2, w1 * u)));
        const float n2 = fma(m20, x0, fma(m21, x1, fma(m22, x2, w2 * u)));
        ns0[idx] = n0;
        ns1[idx] = n1;
        ns2[idx] = n2;
        const float v = fma(r0, n0, fma(r1, n1, r2 * n2));
        vals[j] = v;
        ssq = fma(v, v, ssq);
    }
    ssq = simd_sum(ssq);
    if (lane == 0) part[sg] = ssq;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float tot = 0.0f;
    #pragma unroll
    for (int i = 0; i < 8; ++i) tot += part[i];
    const float inv = metal::precise::rsqrt(tot / float(D) + eps_v);

    #pragma unroll
    for (int j = 0; j < N; ++j) {
        const uint col = uint(j * 256) + tid;
        out[row + col] = OutT(vals[j] * inv * float(nw[col]));
    }
"""

_WRITE_SRC = """
    const size_t idx = size_t(thread_position_in_grid.y) * size_t(D)
                     + size_t(thread_position_in_grid.x);
    const float x0 = s0[idx], x1 = s1[idx], x2 = s2[idx];
    const float u = float(upd[idx]);
    ns0[idx] = fma(mw[0], x0, fma(mw[1], x1, fma(mw[2], x2, ww[0] * u)));
    ns1[idx] = fma(mw[3], x0, fma(mw[4], x1, fma(mw[5], x2, ww[1] * u)));
    ns2[idx] = fma(mw[6], x0, fma(mw[7], x1, fma(mw[8], x2, ww[2] * u)));
"""

_EPS_CACHE: dict[float, mx.array] = {}


def _eps_arr(eps: float) -> mx.array:
    arr = _EPS_CACHE.get(eps)
    if arr is None:
        arr = _EPS_CACHE[eps] = mx.array([eps], dtype=mx.float32)
    return arr


@lru_cache(maxsize=1)
def _jit_kernels():
    if not mx.metal.is_available():
        return None
    k_read1 = mx.fast.metal_kernel(
        name="gmlx_nemochonk_hc_read1",
        input_names=["s0", "s1", "s2", "rw", "nw", "eps"],
        output_names=["out"],
        source=_READ1_SRC,
        header=_HEADER,
    )
    k_read2 = mx.fast.metal_kernel(
        name="gmlx_nemochonk_hc_read2",
        input_names=["s0", "s1", "s2", "rw1", "nw1", "rw2", "nw2", "eps"],
        output_names=["out1", "out2"],
        source=_READ2_SRC,
        header=_HEADER,
    )
    k_write_read = mx.fast.metal_kernel(
        name="gmlx_nemochonk_hc_write_read",
        input_names=["s0", "s1", "s2", "mw", "ww", "upd", "rw", "nw", "eps"],
        output_names=["ns0", "ns1", "ns2", "out"],
        source=_WRITE_READ_SRC,
        header=_HEADER,
    )
    k_write = mx.fast.metal_kernel(
        name="gmlx_nemochonk_hc_write",
        input_names=["s0", "s1", "s2", "mw", "ww", "upd"],
        output_names=["ns0", "ns1", "ns2"],
        source=_WRITE_SRC,
        header=_HEADER,
    )
    return k_read1, k_read2, k_write_read, k_write


def _jit_ok(s0: mx.array, out_dtype: mx.Dtype) -> bool:
    if (
        not env_bool("GMLX_NEMOCHONK_HC_JIT", True)
        or mx.default_device() != mx.gpu
        or not mx.metal.is_available()
        or s0.dtype != mx.float32
        or out_dtype not in (mx.bfloat16, mx.float16, mx.float32)
    ):
        return False
    d = s0.shape[-1]
    return 256 <= d <= 8192 and d % 256 == 0 and s0.size > 0


@mx.compile
def _read_sum_op(s0: mx.array, s1: mx.array, s2: mx.array, rw: mx.array) -> mx.array:
    return rw[0] * s0 + rw[1] * s1 + rw[2] * s2


@mx.compile
def _write_op(
    s0: mx.array,
    s1: mx.array,
    s2: mx.array,
    mw: mx.array,
    ww: mx.array,
    upd: mx.array,
) -> Streams:
    u = upd.astype(mx.float32)
    n0 = mw[0, 0] * s0 + mw[0, 1] * s1 + mw[0, 2] * s2 + ww[0] * u
    n1 = mw[1, 0] * s0 + mw[1, 1] * s1 + mw[1, 2] * s2 + ww[1] * u
    n2 = mw[2, 0] * s0 + mw[2, 1] * s1 + mw[2, 2] * s2 + ww[2] * u
    return n0, n1, n2


def hc_init(x: mx.array) -> Streams:
    """Replicate embeddings ``x`` [B, T, D] across three fp32 streams."""
    xf = x.astype(mx.float32)
    return (xf, xf, xf)


def hc_read_norm(
    streams: Streams,
    read_w: mx.array,
    norm: nn.RMSNorm,
    out_dtype: mx.Dtype,
) -> mx.array:
    """Weighted sum of ``streams`` followed by ``norm``, cast to ``out_dtype``."""
    s0, s1, s2 = streams
    if _jit_ok(s0, out_dtype):
        kerns = _jit_kernels()
        if kerns is not None:
            d = s0.shape[-1]
            rows = s0.size // d
            (out,) = kerns[0](
                inputs=[s0, s1, s2, read_w, norm.weight, _eps_arr(norm.eps)],
                template=[("D", d), ("NW", norm.weight.dtype), ("OutT", out_dtype)],
                grid=(256, rows, 1),
                threadgroup=(256, 1, 1),
                output_shapes=[s0.shape],
                output_dtypes=[out_dtype],
            )
            return out
    h = _read_sum_op(s0, s1, s2, read_w)
    return mx.fast.rms_norm(h, norm.weight.astype(mx.float32), norm.eps).astype(out_dtype)


def hc_read2_norm(
    streams: Streams,
    read_w1: mx.array,
    norm1: nn.RMSNorm,
    read_w2: mx.array,
    norm2: nn.RMSNorm,
    out_dtype: mx.Dtype,
) -> Tuple[mx.array, mx.array]:
    """Two independent stream reads + RMSNorms from the same ``streams``."""
    s0, s1, s2 = streams
    if _jit_ok(s0, out_dtype) and norm1.eps == norm2.eps and norm1.weight.dtype == norm2.weight.dtype:
        kerns = _jit_kernels()
        if kerns is not None:
            d = s0.shape[-1]
            rows = s0.size // d
            out1, out2 = kerns[1](
                inputs=[
                    s0, s1, s2,
                    read_w1, norm1.weight,
                    read_w2, norm2.weight,
                    _eps_arr(norm1.eps),
                ],
                template=[("D", d), ("NW", norm1.weight.dtype), ("OutT", out_dtype)],
                grid=(256, rows, 1),
                threadgroup=(256, 1, 1),
                output_shapes=[s0.shape, s0.shape],
                output_dtypes=[out_dtype, out_dtype],
            )
            return out1, out2
    return (
        hc_read_norm(streams, read_w1, norm1, out_dtype),
        hc_read_norm(streams, read_w2, norm2, out_dtype),
    )


def hc_write(
    streams: Streams,
    mix_w: mx.array,
    write_w: mx.array,
    update: mx.array,
) -> Streams:
    """Update ``streams`` with ``mix_w @ streams + write_w * update``."""
    s0, s1, s2 = streams
    if _jit_ok(s0, update.dtype):
        kerns = _jit_kernels()
        if kerns is not None:
            d = s0.shape[-1]
            rows = s0.size // d
            ns0, ns1, ns2 = kerns[3](
                inputs=[s0, s1, s2, mix_w, write_w, update],
                template=[("D", d), ("UpdT", update.dtype)],
                grid=(d, rows, 1),
                threadgroup=(256, 1, 1),
                output_shapes=[s0.shape, s0.shape, s0.shape],
                output_dtypes=[mx.float32, mx.float32, mx.float32],
            )
            return (ns0, ns1, ns2)
    return _write_op(s0, s1, s2, mix_w, write_w, update)


def hc_write_read_norm(
    streams: Streams,
    mix_w: mx.array,
    write_w: mx.array,
    update: mx.array,
    read_w: mx.array,
    norm: nn.RMSNorm,
    out_dtype: mx.Dtype,
) -> Tuple[Streams, mx.array]:
    """Fused ``hc_write`` followed immediately by ``hc_read_norm``."""
    s0, s1, s2 = streams
    if _jit_ok(s0, out_dtype) and update.dtype in (mx.bfloat16, mx.float16, mx.float32):
        kerns = _jit_kernels()
        if kerns is not None:
            d = s0.shape[-1]
            rows = s0.size // d
            ns0, ns1, ns2, out = kerns[2](
                inputs=[
                    s0, s1, s2,
                    mix_w, write_w, update,
                    read_w, norm.weight, _eps_arr(norm.eps),
                ],
                template=[
                    ("D", d),
                    ("UpdT", update.dtype),
                    ("NW", norm.weight.dtype),
                    ("OutT", out_dtype),
                ],
                grid=(256, rows, 1),
                threadgroup=(256, 1, 1),
                output_shapes=[s0.shape, s0.shape, s0.shape, s0.shape],
                output_dtypes=[mx.float32, mx.float32, mx.float32, out_dtype],
            )
            return (ns0, ns1, ns2), out
    new_streams = hc_write(streams, mix_w, write_w, update)
    return new_streams, hc_read_norm(new_streams, read_w, norm, out_dtype)
