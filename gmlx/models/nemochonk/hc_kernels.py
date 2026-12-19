# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Asher Feldman
"""Fused 3-stream wide-residual (hyper-connection) ops and Metal JIT kernels.

NemoChonk carries three fp32 residual streams across the trunk. Each read
forms a weighted sum of the three streams and applies RMSNorm; each write
applies a 3x3 stream retention matrix plus a per-stream scaled branch update.
The GGUF converter resolves the sigmoids and diagonal retention factors into
plain float32 weights ahead of time.

On Metal GPUs with D divisible by 256, fused JIT kernels collapse adjacent
stream operations across sublayer and layer boundaries into single dispatches
with coalesced 4-wide vector loads and stores:
  - ``hc_init_read_norm`` / ``hc_init_read2_norm``: embed cast + layer 0 read.
  - ``hc_read_norm`` / ``hc_read2_norm``: standalone 1- or 2-way stream read.
  - ``hc_write``: standalone 3-stream mix/write.
  - ``hc_write_read_norm`` / ``hc_write_read2_norm``: write + next 1 or 2 reads.
  - ``hc_write2_read_norm`` / ``hc_write2_read2_norm``: dual-update write
    (shared + routed MoE branches added in fp32) + next 1 or 2 reads.
  - ``hc_write_head_norm`` / ``hc_write2_head_norm``: final-layer write +
    head collapse + final RMSNorm without writing dead output streams.

On CPU or unsupported widths, compiled elementwise float32 helpers compute the
matching unrolled arithmetic without float32 matmul (avoiding TF32 rounding).
``GMLX_NEMOCHONK_HC_JIT=0`` forces the compiled op path.
"""

from __future__ import annotations

import os
from functools import lru_cache
from typing import Any, Optional, Tuple

import mlx.core as mx
import mlx.nn as nn

from gmlx.eval_guard import guard

Streams = Tuple[mx.array, mx.array, mx.array]

_HEADER = """
#include <metal_simdgroup>
using namespace metal;
"""

# Up to 256 threads per threadgroup (SG = TG / 32 simdgroups), one threadgroup
# per token row. Each thread processes N4 = ceil((D / 4) / TG) float4 vectors.
_INIT_READ1_SRC = """
    const uint tid = thread_index_in_threadgroup;
    const uint lane = thread_index_in_simdgroup;
    const uint sg = simdgroup_index_in_threadgroup;
    constexpr uint VEC_D = D / 4;
    constexpr int SG = TG / 32;
    constexpr int N4 = (VEC_D + TG - 1) / TG;
    const size_t row4 = size_t(threadgroup_position_in_grid.y) * size_t(VEC_D);

    const float r0 = rw[0], r1 = rw[1], r2 = rw[2];
    const float rsum = r0 + r1 + r2;
    const float eps_v = eps[0];
    threadgroup float part[SG];

    const device vec<InT, 4>* hv = reinterpret_cast<const device vec<InT, 4>*>(h) + row4;
    device float4* sfv = reinterpret_cast<device float4*>(sf) + row4;
    const device vec<NW, 4>* nwv = reinterpret_cast<const device vec<NW, 4>*>(nw);
    device vec<OutT, 4>* outv = reinterpret_cast<device vec<OutT, 4>*>(out) + row4;

    float4 vals[N4];
    float ssq = 0.0f;
    #pragma unroll
    for (int j = 0; j < N4; ++j) {
        const uint col4 = uint(j * TG) + tid;
        if (col4 < VEC_D) {
            const float4 x = float4(hv[col4]);
            sfv[col4] = x;
            const float4 v = x * rsum;
            vals[j] = v;
            ssq += dot(v, v);
        }
    }
    ssq = simd_sum(ssq);
    if (lane == 0) part[sg] = ssq;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float tot = 0.0f;
    #pragma unroll
    for (int i = 0; i < SG; ++i) tot += part[i];
    const float inv = metal::precise::rsqrt(tot / float(D) + eps_v);

    #pragma unroll
    for (int j = 0; j < N4; ++j) {
        const uint col4 = uint(j * TG) + tid;
        if (col4 < VEC_D) {
            outv[col4] = vec<OutT, 4>(vals[j] * inv * float4(nwv[col4]));
        }
    }
"""

_INIT_READ2_SRC = """
    const uint tid = thread_index_in_threadgroup;
    const uint lane = thread_index_in_simdgroup;
    const uint sg = simdgroup_index_in_threadgroup;
    constexpr uint VEC_D = D / 4;
    constexpr int SG = TG / 32;
    constexpr int N4 = (VEC_D + TG - 1) / TG;
    const size_t row4 = size_t(threadgroup_position_in_grid.y) * size_t(VEC_D);

    const float rsum1 = rw1[0] + rw1[1] + rw1[2];
    const float rsum2 = rw2[0] + rw2[1] + rw2[2];
    const float eps_v = eps[0];
    threadgroup float part1[SG];
    threadgroup float part2[SG];

    const device vec<InT, 4>* hv = reinterpret_cast<const device vec<InT, 4>*>(h) + row4;
    device float4* sfv = reinterpret_cast<device float4*>(sf) + row4;
    const device vec<NW, 4>* nw1v = reinterpret_cast<const device vec<NW, 4>*>(nw1);
    const device vec<NW, 4>* nw2v = reinterpret_cast<const device vec<NW, 4>*>(nw2);
    device vec<OutT, 4>* out1v = reinterpret_cast<device vec<OutT, 4>*>(out1) + row4;
    device vec<OutT, 4>* out2v = reinterpret_cast<device vec<OutT, 4>*>(out2) + row4;

    float4 v1[N4];
    float4 v2[N4];
    float ssq1 = 0.0f;
    float ssq2 = 0.0f;
    #pragma unroll
    for (int j = 0; j < N4; ++j) {
        const uint col4 = uint(j * TG) + tid;
        if (col4 < VEC_D) {
            const float4 x = float4(hv[col4]);
            sfv[col4] = x;
            const float4 y1 = x * rsum1;
            const float4 y2 = x * rsum2;
            v1[j] = y1;
            v2[j] = y2;
            ssq1 += dot(y1, y1);
            ssq2 += dot(y2, y2);
        }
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
    for (int i = 0; i < SG; ++i) {
        tot1 += part1[i];
        tot2 += part2[i];
    }
    const float inv1 = metal::precise::rsqrt(tot1 / float(D) + eps_v);
    const float inv2 = metal::precise::rsqrt(tot2 / float(D) + eps_v);

    #pragma unroll
    for (int j = 0; j < N4; ++j) {
        const uint col4 = uint(j * TG) + tid;
        if (col4 < VEC_D) {
            out1v[col4] = vec<OutT, 4>(v1[j] * inv1 * float4(nw1v[col4]));
            out2v[col4] = vec<OutT, 4>(v2[j] * inv2 * float4(nw2v[col4]));
        }
    }
"""

_READ1_SRC = """
    const uint tid = thread_index_in_threadgroup;
    const uint lane = thread_index_in_simdgroup;
    const uint sg = simdgroup_index_in_threadgroup;
    constexpr uint VEC_D = D / 4;
    constexpr int SG = TG / 32;
    constexpr int N4 = (VEC_D + TG - 1) / TG;
    const size_t row4 = size_t(threadgroup_position_in_grid.y) * size_t(VEC_D);

    const float r0 = rw[0], r1 = rw[1], r2 = rw[2];
    const float eps_v = eps[0];
    threadgroup float part[SG];

    const device float4* s0v = reinterpret_cast<const device float4*>(s0) + row4;
    const device float4* s1v = reinterpret_cast<const device float4*>(s1) + row4;
    const device float4* s2v = reinterpret_cast<const device float4*>(s2) + row4;
    const device vec<NW, 4>* nwv = reinterpret_cast<const device vec<NW, 4>*>(nw);
    device vec<OutT, 4>* outv = reinterpret_cast<device vec<OutT, 4>*>(out) + row4;

    float4 vals[N4];
    float ssq = 0.0f;
    #pragma unroll
    for (int j = 0; j < N4; ++j) {
        const uint col4 = uint(j * TG) + tid;
        if (col4 < VEC_D) {
            const float4 v = fma(r0, s0v[col4], fma(r1, s1v[col4], r2 * s2v[col4]));
            vals[j] = v;
            ssq += dot(v, v);
        }
    }
    ssq = simd_sum(ssq);
    if (lane == 0) part[sg] = ssq;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float tot = 0.0f;
    #pragma unroll
    for (int i = 0; i < SG; ++i) tot += part[i];
    const float inv = metal::precise::rsqrt(tot / float(D) + eps_v);

    #pragma unroll
    for (int j = 0; j < N4; ++j) {
        const uint col4 = uint(j * TG) + tid;
        if (col4 < VEC_D) {
            outv[col4] = vec<OutT, 4>(vals[j] * inv * float4(nwv[col4]));
        }
    }
"""

_READ2_SRC = """
    const uint tid = thread_index_in_threadgroup;
    const uint lane = thread_index_in_simdgroup;
    const uint sg = simdgroup_index_in_threadgroup;
    constexpr uint VEC_D = D / 4;
    constexpr int SG = TG / 32;
    constexpr int N4 = (VEC_D + TG - 1) / TG;
    const size_t row4 = size_t(threadgroup_position_in_grid.y) * size_t(VEC_D);

    const float a0 = rw1[0], a1 = rw1[1], a2 = rw1[2];
    const float b0 = rw2[0], b1 = rw2[1], b2 = rw2[2];
    const float eps_v = eps[0];
    threadgroup float part1[SG];
    threadgroup float part2[SG];

    const device float4* s0v = reinterpret_cast<const device float4*>(s0) + row4;
    const device float4* s1v = reinterpret_cast<const device float4*>(s1) + row4;
    const device float4* s2v = reinterpret_cast<const device float4*>(s2) + row4;
    const device vec<NW, 4>* nw1v = reinterpret_cast<const device vec<NW, 4>*>(nw1);
    const device vec<NW, 4>* nw2v = reinterpret_cast<const device vec<NW, 4>*>(nw2);
    device vec<OutT, 4>* out1v = reinterpret_cast<device vec<OutT, 4>*>(out1) + row4;
    device vec<OutT, 4>* out2v = reinterpret_cast<device vec<OutT, 4>*>(out2) + row4;

    float4 v1[N4];
    float4 v2[N4];
    float ssq1 = 0.0f;
    float ssq2 = 0.0f;
    #pragma unroll
    for (int j = 0; j < N4; ++j) {
        const uint col4 = uint(j * TG) + tid;
        if (col4 < VEC_D) {
            const float4 x0 = s0v[col4], x1 = s1v[col4], x2 = s2v[col4];
            const float4 y1 = fma(a0, x0, fma(a1, x1, a2 * x2));
            const float4 y2 = fma(b0, x0, fma(b1, x1, b2 * x2));
            v1[j] = y1;
            v2[j] = y2;
            ssq1 += dot(y1, y1);
            ssq2 += dot(y2, y2);
        }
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
    for (int i = 0; i < SG; ++i) {
        tot1 += part1[i];
        tot2 += part2[i];
    }
    const float inv1 = metal::precise::rsqrt(tot1 / float(D) + eps_v);
    const float inv2 = metal::precise::rsqrt(tot2 / float(D) + eps_v);

    #pragma unroll
    for (int j = 0; j < N4; ++j) {
        const uint col4 = uint(j * TG) + tid;
        if (col4 < VEC_D) {
            out1v[col4] = vec<OutT, 4>(v1[j] * inv1 * float4(nw1v[col4]));
            out2v[col4] = vec<OutT, 4>(v2[j] * inv2 * float4(nw2v[col4]));
        }
    }
"""

_WRITE_READ1_SRC = """
    const uint tid = thread_index_in_threadgroup;
    const uint lane = thread_index_in_simdgroup;
    const uint sg = simdgroup_index_in_threadgroup;
    constexpr uint VEC_D = D / 4;
    constexpr int SG = TG / 32;
    constexpr int N4 = (VEC_D + TG - 1) / TG;
    const size_t row4 = size_t(threadgroup_position_in_grid.y) * size_t(VEC_D);

    const float m00 = mw[0], m01 = mw[1], m02 = mw[2];
    const float m10 = mw[3], m11 = mw[4], m12 = mw[5];
    const float m20 = mw[6], m21 = mw[7], m22 = mw[8];
    const float w0 = ww[0], w1 = ww[1], w2 = ww[2];
    const float r0 = rw[0], r1 = rw[1], r2 = rw[2];
    const float eps_v = eps[0];
    threadgroup float part[SG];

    const device float4* s0v = reinterpret_cast<const device float4*>(s0) + row4;
    const device float4* s1v = reinterpret_cast<const device float4*>(s1) + row4;
    const device float4* s2v = reinterpret_cast<const device float4*>(s2) + row4;
    const device vec<UpdT, 4>* updv = reinterpret_cast<const device vec<UpdT, 4>*>(upd) + row4;
    device float4* ns0v = reinterpret_cast<device float4*>(ns0) + row4;
    device float4* ns1v = reinterpret_cast<device float4*>(ns1) + row4;
    device float4* ns2v = reinterpret_cast<device float4*>(ns2) + row4;
    const device vec<NW, 4>* nwv = reinterpret_cast<const device vec<NW, 4>*>(nw);
    device vec<OutT, 4>* outv = reinterpret_cast<device vec<OutT, 4>*>(out) + row4;

    float4 vals[N4];
    float ssq = 0.0f;
    #pragma unroll
    for (int j = 0; j < N4; ++j) {
        const uint col4 = uint(j * TG) + tid;
        if (col4 < VEC_D) {
            const float4 x0 = s0v[col4], x1 = s1v[col4], x2 = s2v[col4];
            const float4 u = float4(updv[col4]);
            const float4 n0 = fma(m00, x0, fma(m01, x1, fma(m02, x2, w0 * u)));
            const float4 n1 = fma(m10, x0, fma(m11, x1, fma(m12, x2, w1 * u)));
            const float4 n2 = fma(m20, x0, fma(m21, x1, fma(m22, x2, w2 * u)));
            ns0v[col4] = n0;
            ns1v[col4] = n1;
            ns2v[col4] = n2;
            const float4 v = fma(r0, n0, fma(r1, n1, r2 * n2));
            vals[j] = v;
            ssq += dot(v, v);
        }
    }
    ssq = simd_sum(ssq);
    if (lane == 0) part[sg] = ssq;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float tot = 0.0f;
    #pragma unroll
    for (int i = 0; i < SG; ++i) tot += part[i];
    const float inv = metal::precise::rsqrt(tot / float(D) + eps_v);

    #pragma unroll
    for (int j = 0; j < N4; ++j) {
        const uint col4 = uint(j * TG) + tid;
        if (col4 < VEC_D) {
            outv[col4] = vec<OutT, 4>(vals[j] * inv * float4(nwv[col4]));
        }
    }
"""

_WRITE_READ2_SRC = """
    const uint tid = thread_index_in_threadgroup;
    const uint lane = thread_index_in_simdgroup;
    const uint sg = simdgroup_index_in_threadgroup;
    constexpr uint VEC_D = D / 4;
    constexpr int SG = TG / 32;
    constexpr int N4 = (VEC_D + TG - 1) / TG;
    const size_t row4 = size_t(threadgroup_position_in_grid.y) * size_t(VEC_D);

    const float m00 = mw[0], m01 = mw[1], m02 = mw[2];
    const float m10 = mw[3], m11 = mw[4], m12 = mw[5];
    const float m20 = mw[6], m21 = mw[7], m22 = mw[8];
    const float w0 = ww[0], w1 = ww[1], w2 = ww[2];
    const float a0 = rw1[0], a1 = rw1[1], a2 = rw1[2];
    const float b0 = rw2[0], b1 = rw2[1], b2 = rw2[2];
    const float eps_v = eps[0];
    threadgroup float part1[SG];
    threadgroup float part2[SG];

    const device float4* s0v = reinterpret_cast<const device float4*>(s0) + row4;
    const device float4* s1v = reinterpret_cast<const device float4*>(s1) + row4;
    const device float4* s2v = reinterpret_cast<const device float4*>(s2) + row4;
    const device vec<UpdT, 4>* updv = reinterpret_cast<const device vec<UpdT, 4>*>(upd) + row4;
    device float4* ns0v = reinterpret_cast<device float4*>(ns0) + row4;
    device float4* ns1v = reinterpret_cast<device float4*>(ns1) + row4;
    device float4* ns2v = reinterpret_cast<device float4*>(ns2) + row4;
    const device vec<NW, 4>* nw1v = reinterpret_cast<const device vec<NW, 4>*>(nw1);
    const device vec<NW, 4>* nw2v = reinterpret_cast<const device vec<NW, 4>*>(nw2);
    device vec<OutT, 4>* out1v = reinterpret_cast<device vec<OutT, 4>*>(out1) + row4;
    device vec<OutT, 4>* out2v = reinterpret_cast<device vec<OutT, 4>*>(out2) + row4;

    float4 v1[N4];
    float4 v2[N4];
    float ssq1 = 0.0f;
    float ssq2 = 0.0f;
    #pragma unroll
    for (int j = 0; j < N4; ++j) {
        const uint col4 = uint(j * TG) + tid;
        if (col4 < VEC_D) {
            const float4 x0 = s0v[col4], x1 = s1v[col4], x2 = s2v[col4];
            const float4 u = float4(updv[col4]);
            const float4 n0 = fma(m00, x0, fma(m01, x1, fma(m02, x2, w0 * u)));
            const float4 n1 = fma(m10, x0, fma(m11, x1, fma(m12, x2, w1 * u)));
            const float4 n2 = fma(m20, x0, fma(m21, x1, fma(m22, x2, w2 * u)));
            ns0v[col4] = n0;
            ns1v[col4] = n1;
            ns2v[col4] = n2;
            const float4 y1 = fma(a0, n0, fma(a1, n1, a2 * n2));
            const float4 y2 = fma(b0, n0, fma(b1, n1, b2 * n2));
            v1[j] = y1;
            v2[j] = y2;
            ssq1 += dot(y1, y1);
            ssq2 += dot(y2, y2);
        }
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
    for (int i = 0; i < SG; ++i) {
        tot1 += part1[i];
        tot2 += part2[i];
    }
    const float inv1 = metal::precise::rsqrt(tot1 / float(D) + eps_v);
    const float inv2 = metal::precise::rsqrt(tot2 / float(D) + eps_v);

    #pragma unroll
    for (int j = 0; j < N4; ++j) {
        const uint col4 = uint(j * TG) + tid;
        if (col4 < VEC_D) {
            out1v[col4] = vec<OutT, 4>(v1[j] * inv1 * float4(nw1v[col4]));
            out2v[col4] = vec<OutT, 4>(v2[j] * inv2 * float4(nw2v[col4]));
        }
    }
"""

_WRITE2_READ1_SRC = """
    const uint tid = thread_index_in_threadgroup;
    const uint lane = thread_index_in_simdgroup;
    const uint sg = simdgroup_index_in_threadgroup;
    constexpr uint VEC_D = D / 4;
    constexpr int SG = TG / 32;
    constexpr int N4 = (VEC_D + TG - 1) / TG;
    const size_t row4 = size_t(threadgroup_position_in_grid.y) * size_t(VEC_D);

    const float m00 = mw[0], m01 = mw[1], m02 = mw[2];
    const float m10 = mw[3], m11 = mw[4], m12 = mw[5];
    const float m20 = mw[6], m21 = mw[7], m22 = mw[8];
    const float w0 = ww[0], w1 = ww[1], w2 = ww[2];
    const float r0 = rw[0], r1 = rw[1], r2 = rw[2];
    const float eps_v = eps[0];
    threadgroup float part[SG];

    const device float4* s0v = reinterpret_cast<const device float4*>(s0) + row4;
    const device float4* s1v = reinterpret_cast<const device float4*>(s1) + row4;
    const device float4* s2v = reinterpret_cast<const device float4*>(s2) + row4;
    const device vec<UpdT, 4>* u1v = reinterpret_cast<const device vec<UpdT, 4>*>(upd1) + row4;
    const device vec<UpdT, 4>* u2v = reinterpret_cast<const device vec<UpdT, 4>*>(upd2) + row4;
    device float4* ns0v = reinterpret_cast<device float4*>(ns0) + row4;
    device float4* ns1v = reinterpret_cast<device float4*>(ns1) + row4;
    device float4* ns2v = reinterpret_cast<device float4*>(ns2) + row4;
    const device vec<NW, 4>* nwv = reinterpret_cast<const device vec<NW, 4>*>(nw);
    device vec<OutT, 4>* outv = reinterpret_cast<device vec<OutT, 4>*>(out) + row4;

    float4 vals[N4];
    float ssq = 0.0f;
    #pragma unroll
    for (int j = 0; j < N4; ++j) {
        const uint col4 = uint(j * TG) + tid;
        if (col4 < VEC_D) {
            const float4 x0 = s0v[col4], x1 = s1v[col4], x2 = s2v[col4];
            const float4 u = float4(u1v[col4]) + float4(u2v[col4]);
            const float4 n0 = fma(m00, x0, fma(m01, x1, fma(m02, x2, w0 * u)));
            const float4 n1 = fma(m10, x0, fma(m11, x1, fma(m12, x2, w1 * u)));
            const float4 n2 = fma(m20, x0, fma(m21, x1, fma(m22, x2, w2 * u)));
            ns0v[col4] = n0;
            ns1v[col4] = n1;
            ns2v[col4] = n2;
            const float4 v = fma(r0, n0, fma(r1, n1, r2 * n2));
            vals[j] = v;
            ssq += dot(v, v);
        }
    }
    ssq = simd_sum(ssq);
    if (lane == 0) part[sg] = ssq;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float tot = 0.0f;
    #pragma unroll
    for (int i = 0; i < SG; ++i) tot += part[i];
    const float inv = metal::precise::rsqrt(tot / float(D) + eps_v);

    #pragma unroll
    for (int j = 0; j < N4; ++j) {
        const uint col4 = uint(j * TG) + tid;
        if (col4 < VEC_D) {
            outv[col4] = vec<OutT, 4>(vals[j] * inv * float4(nwv[col4]));
        }
    }
"""

_WRITE2_READ2_SRC = """
    const uint tid = thread_index_in_threadgroup;
    const uint lane = thread_index_in_simdgroup;
    const uint sg = simdgroup_index_in_threadgroup;
    constexpr uint VEC_D = D / 4;
    constexpr int SG = TG / 32;
    constexpr int N4 = (VEC_D + TG - 1) / TG;
    const size_t row4 = size_t(threadgroup_position_in_grid.y) * size_t(VEC_D);

    const float m00 = mw[0], m01 = mw[1], m02 = mw[2];
    const float m10 = mw[3], m11 = mw[4], m12 = mw[5];
    const float m20 = mw[6], m21 = mw[7], m22 = mw[8];
    const float w0 = ww[0], w1 = ww[1], w2 = ww[2];
    const float a0 = rw1[0], a1 = rw1[1], a2 = rw1[2];
    const float b0 = rw2[0], b1 = rw2[1], b2 = rw2[2];
    const float eps_v = eps[0];
    threadgroup float part1[SG];
    threadgroup float part2[SG];

    const device float4* s0v = reinterpret_cast<const device float4*>(s0) + row4;
    const device float4* s1v = reinterpret_cast<const device float4*>(s1) + row4;
    const device float4* s2v = reinterpret_cast<const device float4*>(s2) + row4;
    const device vec<UpdT, 4>* u1v = reinterpret_cast<const device vec<UpdT, 4>*>(upd1) + row4;
    const device vec<UpdT, 4>* u2v = reinterpret_cast<const device vec<UpdT, 4>*>(upd2) + row4;
    device float4* ns0v = reinterpret_cast<device float4*>(ns0) + row4;
    device float4* ns1v = reinterpret_cast<device float4*>(ns1) + row4;
    device float4* ns2v = reinterpret_cast<device float4*>(ns2) + row4;
    const device vec<NW, 4>* nw1v = reinterpret_cast<const device vec<NW, 4>*>(nw1);
    const device vec<NW, 4>* nw2v = reinterpret_cast<const device vec<NW, 4>*>(nw2);
    device vec<OutT, 4>* out1v = reinterpret_cast<device vec<OutT, 4>*>(out1) + row4;
    device vec<OutT, 4>* out2v = reinterpret_cast<device vec<OutT, 4>*>(out2) + row4;

    float4 v1[N4];
    float4 v2[N4];
    float ssq1 = 0.0f;
    float ssq2 = 0.0f;
    #pragma unroll
    for (int j = 0; j < N4; ++j) {
        const uint col4 = uint(j * TG) + tid;
        if (col4 < VEC_D) {
            const float4 x0 = s0v[col4], x1 = s1v[col4], x2 = s2v[col4];
            const float4 u = float4(u1v[col4]) + float4(u2v[col4]);
            const float4 n0 = fma(m00, x0, fma(m01, x1, fma(m02, x2, w0 * u)));
            const float4 n1 = fma(m10, x0, fma(m11, x1, fma(m12, x2, w1 * u)));
            const float4 n2 = fma(m20, x0, fma(m21, x1, fma(m22, x2, w2 * u)));
            ns0v[col4] = n0;
            ns1v[col4] = n1;
            ns2v[col4] = n2;
            const float4 y1 = fma(a0, n0, fma(a1, n1, a2 * n2));
            const float4 y2 = fma(b0, n0, fma(b1, n1, b2 * n2));
            v1[j] = y1;
            v2[j] = y2;
            ssq1 += dot(y1, y1);
            ssq2 += dot(y2, y2);
        }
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
    for (int i = 0; i < SG; ++i) {
        tot1 += part1[i];
        tot2 += part2[i];
    }
    const float inv1 = metal::precise::rsqrt(tot1 / float(D) + eps_v);
    const float inv2 = metal::precise::rsqrt(tot2 / float(D) + eps_v);

    #pragma unroll
    for (int j = 0; j < N4; ++j) {
        const uint col4 = uint(j * TG) + tid;
        if (col4 < VEC_D) {
            out1v[col4] = vec<OutT, 4>(v1[j] * inv1 * float4(nw1v[col4]));
            out2v[col4] = vec<OutT, 4>(v2[j] * inv2 * float4(nw2v[col4]));
        }
    }
"""

_WRITE_HEAD_SRC = """
    const uint tid = thread_index_in_threadgroup;
    const uint lane = thread_index_in_simdgroup;
    const uint sg = simdgroup_index_in_threadgroup;
    constexpr uint VEC_D = D / 4;
    constexpr int SG = TG / 32;
    constexpr int N4 = (VEC_D + TG - 1) / TG;
    const size_t row4 = size_t(threadgroup_position_in_grid.y) * size_t(VEC_D);

    const float m00 = mw[0], m01 = mw[1], m02 = mw[2];
    const float m10 = mw[3], m11 = mw[4], m12 = mw[5];
    const float m20 = mw[6], m21 = mw[7], m22 = mw[8];
    const float w0 = ww[0], w1 = ww[1], w2 = ww[2];
    const float r0 = rw[0], r1 = rw[1], r2 = rw[2];
    const float eps_v = eps[0];
    threadgroup float part[SG];

    const device float4* s0v = reinterpret_cast<const device float4*>(s0) + row4;
    const device float4* s1v = reinterpret_cast<const device float4*>(s1) + row4;
    const device float4* s2v = reinterpret_cast<const device float4*>(s2) + row4;
    const device vec<UpdT, 4>* updv = reinterpret_cast<const device vec<UpdT, 4>*>(upd) + row4;
    const device vec<NW, 4>* nwv = reinterpret_cast<const device vec<NW, 4>*>(nw);
    device vec<OutT, 4>* outv = reinterpret_cast<device vec<OutT, 4>*>(out) + row4;

    float4 vals[N4];
    float ssq = 0.0f;
    #pragma unroll
    for (int j = 0; j < N4; ++j) {
        const uint col4 = uint(j * TG) + tid;
        if (col4 < VEC_D) {
            const float4 x0 = s0v[col4], x1 = s1v[col4], x2 = s2v[col4];
            const float4 u = float4(updv[col4]);
            const float4 n0 = fma(m00, x0, fma(m01, x1, fma(m02, x2, w0 * u)));
            const float4 n1 = fma(m10, x0, fma(m11, x1, fma(m12, x2, w1 * u)));
            const float4 n2 = fma(m20, x0, fma(m21, x1, fma(m22, x2, w2 * u)));
            const float4 v = fma(r0, n0, fma(r1, n1, r2 * n2));
            vals[j] = v;
            ssq += dot(v, v);
        }
    }
    ssq = simd_sum(ssq);
    if (lane == 0) part[sg] = ssq;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float tot = 0.0f;
    #pragma unroll
    for (int i = 0; i < SG; ++i) tot += part[i];
    const float inv = metal::precise::rsqrt(tot / float(D) + eps_v);

    #pragma unroll
    for (int j = 0; j < N4; ++j) {
        const uint col4 = uint(j * TG) + tid;
        if (col4 < VEC_D) {
            outv[col4] = vec<OutT, 4>(vals[j] * inv * float4(nwv[col4]));
        }
    }
"""

_WRITE2_HEAD_SRC = """
    const uint tid = thread_index_in_threadgroup;
    const uint lane = thread_index_in_simdgroup;
    const uint sg = simdgroup_index_in_threadgroup;
    constexpr uint VEC_D = D / 4;
    constexpr int SG = TG / 32;
    constexpr int N4 = (VEC_D + TG - 1) / TG;
    const size_t row4 = size_t(threadgroup_position_in_grid.y) * size_t(VEC_D);

    const float m00 = mw[0], m01 = mw[1], m02 = mw[2];
    const float m10 = mw[3], m11 = mw[4], m12 = mw[5];
    const float m20 = mw[6], m21 = mw[7], m22 = mw[8];
    const float w0 = ww[0], w1 = ww[1], w2 = ww[2];
    const float r0 = rw[0], r1 = rw[1], r2 = rw[2];
    const float eps_v = eps[0];
    threadgroup float part[SG];

    const device float4* s0v = reinterpret_cast<const device float4*>(s0) + row4;
    const device float4* s1v = reinterpret_cast<const device float4*>(s1) + row4;
    const device float4* s2v = reinterpret_cast<const device float4*>(s2) + row4;
    const device vec<UpdT, 4>* u1v = reinterpret_cast<const device vec<UpdT, 4>*>(upd1) + row4;
    const device vec<UpdT, 4>* u2v = reinterpret_cast<const device vec<UpdT, 4>*>(upd2) + row4;
    const device vec<NW, 4>* nwv = reinterpret_cast<const device vec<NW, 4>*>(nw);
    device vec<OutT, 4>* outv = reinterpret_cast<device vec<OutT, 4>*>(out) + row4;

    float4 vals[N4];
    float ssq = 0.0f;
    #pragma unroll
    for (int j = 0; j < N4; ++j) {
        const uint col4 = uint(j * TG) + tid;
        if (col4 < VEC_D) {
            const float4 x0 = s0v[col4], x1 = s1v[col4], x2 = s2v[col4];
            const float4 u = float4(u1v[col4]) + float4(u2v[col4]);
            const float4 n0 = fma(m00, x0, fma(m01, x1, fma(m02, x2, w0 * u)));
            const float4 n1 = fma(m10, x0, fma(m11, x1, fma(m12, x2, w1 * u)));
            const float4 n2 = fma(m20, x0, fma(m21, x1, fma(m22, x2, w2 * u)));
            const float4 v = fma(r0, n0, fma(r1, n1, r2 * n2));
            vals[j] = v;
            ssq += dot(v, v);
        }
    }
    ssq = simd_sum(ssq);
    if (lane == 0) part[sg] = ssq;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float tot = 0.0f;
    #pragma unroll
    for (int i = 0; i < SG; ++i) tot += part[i];
    const float inv = metal::precise::rsqrt(tot / float(D) + eps_v);

    #pragma unroll
    for (int j = 0; j < N4; ++j) {
        const uint col4 = uint(j * TG) + tid;
        if (col4 < VEC_D) {
            outv[col4] = vec<OutT, 4>(vals[j] * inv * float4(nwv[col4]));
        }
    }
"""

_WRITE_SRC = """
    const uint col4 = thread_position_in_grid.x;
    constexpr uint VEC_D = D / 4;
    if (col4 >= VEC_D) return;
    const size_t idx4 = size_t(thread_position_in_grid.y) * size_t(VEC_D) + size_t(col4);
    const float4 x0 = reinterpret_cast<const device float4*>(s0)[idx4];
    const float4 x1 = reinterpret_cast<const device float4*>(s1)[idx4];
    const float4 x2 = reinterpret_cast<const device float4*>(s2)[idx4];
    const float4 u = float4(reinterpret_cast<const device vec<UpdT, 4>*>(upd)[idx4]);
    reinterpret_cast<device float4*>(ns0)[idx4] =
        fma(mw[0], x0, fma(mw[1], x1, fma(mw[2], x2, ww[0] * u)));
    reinterpret_cast<device float4*>(ns1)[idx4] =
        fma(mw[3], x0, fma(mw[4], x1, fma(mw[5], x2, ww[1] * u)));
    reinterpret_cast<device float4*>(ns2)[idx4] =
        fma(mw[6], x0, fma(mw[7], x1, fma(mw[8], x2, ww[2] * u)));
"""

_EPS_CACHE: dict[float, mx.array] = {}
_TG_FIT: dict = {}
_UNSET = object()
_HALF_OR_F32 = (mx.bfloat16, mx.float16, mx.float32)


def _eps_arr(eps: float) -> mx.array:
    arr = _EPS_CACHE.get(eps)
    if arr is None:
        arr = _EPS_CACHE[eps] = mx.array([eps], dtype=mx.float32)
    return arr


def _initial_tg(vec_d: int) -> int:
    tg = 256
    while tg > vec_d and tg > 32:
        tg //= 2
    return tg


def _probe_tg(key, vec_d: int, launch_fn) -> Optional[int]:
    cached = _TG_FIT.get(key, _UNSET)
    if cached is not _UNSET:
        return cached
    tg = _initial_tg(vec_d)
    fit = None
    while tg >= 32:
        try:
            guard.eval(
                launch_fn(tg),
                site="nemochonk.hc_kernels._probe_tg",
                owner="scratch",
            )
            fit = tg
            break
        except Exception:  # noqa: BLE001
            tg //= 2
    _TG_FIT[key] = fit
    return fit


def _run_reduce(
    name: str,
    d: int,
    rows: int,
    inputs: list[mx.array],
    tmpl_rest: list[tuple[str, Any]],
    out_shapes: list[tuple[int, ...]],
    out_dtypes: list[mx.Dtype],
):
    kerns = _jit_kernels()
    if kerns is None:
        return None
    kern = kerns[name]
    key = (name, d, *(str(v) for _, v in tmpl_rest))
    tg = _TG_FIT.get(key, _UNSET)
    if tg is _UNSET:
        probe_in = [
            mx.zeros((1, d), dtype=a.dtype)
            if a.ndim >= 2 and a.shape[-1] == d
            else mx.zeros(a.shape, dtype=a.dtype)
            for a in inputs
        ]
        probe_shapes = [(1, d) for _ in out_shapes]
        tg = _probe_tg(
            key,
            d // 4,
            lambda t: kern(
                inputs=probe_in,
                template=[("D", d), ("TG", t), *tmpl_rest],
                grid=(t, 1, 1),
                threadgroup=(t, 1, 1),
                output_shapes=probe_shapes,
                output_dtypes=out_dtypes,
            ),
        )
    if tg is None:
        return None
    return kern(
        inputs=inputs,
        template=[("D", d), ("TG", tg), *tmpl_rest],
        grid=(tg, rows, 1),
        threadgroup=(tg, 1, 1),
        output_shapes=out_shapes,
        output_dtypes=out_dtypes,
    )


@lru_cache(maxsize=1)
def _jit_kernels():
    if not mx.metal.is_available():
        return None
    return {
        "init_read1": mx.fast.metal_kernel(
            name="gmlx_nemochonk_hc_init_read1",
            input_names=["h", "rw", "nw", "eps"],
            output_names=["sf", "out"],
            source=_INIT_READ1_SRC,
            header=_HEADER,
            ensure_row_contiguous=True,
        ),
        "init_read2": mx.fast.metal_kernel(
            name="gmlx_nemochonk_hc_init_read2",
            input_names=["h", "rw1", "nw1", "rw2", "nw2", "eps"],
            output_names=["sf", "out1", "out2"],
            source=_INIT_READ2_SRC,
            header=_HEADER,
            ensure_row_contiguous=True,
        ),
        "read1": mx.fast.metal_kernel(
            name="gmlx_nemochonk_hc_read1_v4",
            input_names=["s0", "s1", "s2", "rw", "nw", "eps"],
            output_names=["out"],
            source=_READ1_SRC,
            header=_HEADER,
            ensure_row_contiguous=True,
        ),
        "read2": mx.fast.metal_kernel(
            name="gmlx_nemochonk_hc_read2_v4",
            input_names=["s0", "s1", "s2", "rw1", "nw1", "rw2", "nw2", "eps"],
            output_names=["out1", "out2"],
            source=_READ2_SRC,
            header=_HEADER,
            ensure_row_contiguous=True,
        ),
        "write_read1": mx.fast.metal_kernel(
            name="gmlx_nemochonk_hc_write_read1_v4",
            input_names=["s0", "s1", "s2", "mw", "ww", "upd", "rw", "nw", "eps"],
            output_names=["ns0", "ns1", "ns2", "out"],
            source=_WRITE_READ1_SRC,
            header=_HEADER,
            ensure_row_contiguous=True,
        ),
        "write_read2": mx.fast.metal_kernel(
            name="gmlx_nemochonk_hc_write_read2_v4",
            input_names=[
                "s0", "s1", "s2", "mw", "ww", "upd",
                "rw1", "nw1", "rw2", "nw2", "eps",
            ],
            output_names=["ns0", "ns1", "ns2", "out1", "out2"],
            source=_WRITE_READ2_SRC,
            header=_HEADER,
            ensure_row_contiguous=True,
        ),
        "write2_read1": mx.fast.metal_kernel(
            name="gmlx_nemochonk_hc_write2_read1_v4",
            input_names=[
                "s0", "s1", "s2", "mw", "ww", "upd1", "upd2",
                "rw", "nw", "eps",
            ],
            output_names=["ns0", "ns1", "ns2", "out"],
            source=_WRITE2_READ1_SRC,
            header=_HEADER,
            ensure_row_contiguous=True,
        ),
        "write2_read2": mx.fast.metal_kernel(
            name="gmlx_nemochonk_hc_write2_read2_v4",
            input_names=[
                "s0", "s1", "s2", "mw", "ww", "upd1", "upd2",
                "rw1", "nw1", "rw2", "nw2", "eps",
            ],
            output_names=["ns0", "ns1", "ns2", "out1", "out2"],
            source=_WRITE2_READ2_SRC,
            header=_HEADER,
            ensure_row_contiguous=True,
        ),
        "write_head": mx.fast.metal_kernel(
            name="gmlx_nemochonk_hc_write_head_v4",
            input_names=["s0", "s1", "s2", "mw", "ww", "upd", "rw", "nw", "eps"],
            output_names=["out"],
            source=_WRITE_HEAD_SRC,
            header=_HEADER,
            ensure_row_contiguous=True,
        ),
        "write2_head": mx.fast.metal_kernel(
            name="gmlx_nemochonk_hc_write2_head_v4",
            input_names=[
                "s0", "s1", "s2", "mw", "ww", "upd1", "upd2",
                "rw", "nw", "eps",
            ],
            output_names=["out"],
            source=_WRITE2_HEAD_SRC,
            header=_HEADER,
            ensure_row_contiguous=True,
        ),
        "write": mx.fast.metal_kernel(
            name="gmlx_nemochonk_hc_write_v4",
            input_names=["s0", "s1", "s2", "mw", "ww", "upd"],
            output_names=["ns0", "ns1", "ns2"],
            source=_WRITE_SRC,
            header=_HEADER,
            ensure_row_contiguous=True,
        ),
    }


def _jit_enabled() -> bool:
    v = os.environ.get("GMLX_NEMOCHONK_HC_JIT")
    return v is None or v.strip().lower() not in ("0", "false", "no", "off")


def _jit_ok(
    s0: mx.array,
    out_dtype: mx.Dtype,
    require_f32: bool = True,
    training: bool = False,
) -> bool:
    if (
        training
        or not _jit_enabled()
        or mx.default_device() != mx.gpu
        or not mx.metal.is_available()
        or (require_f32 and s0.dtype != mx.float32)
        or (not require_f32 and s0.dtype not in _HALF_OR_F32)
        or out_dtype not in _HALF_OR_F32
    ):
        return False
    d = s0.shape[-1]
    return 256 <= d <= 4096 and d % 256 == 0 and s0.size > 0


def _streams_ok(streams: Streams) -> bool:
    s0, s1, s2 = streams
    return (
        s0.dtype == mx.float32
        and s1.dtype == mx.float32
        and s2.dtype == mx.float32
        and s1.shape == s0.shape
        and s2.shape == s0.shape
    )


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


@mx.compile
def _write2_op(
    s0: mx.array,
    s1: mx.array,
    s2: mx.array,
    mw: mx.array,
    ww: mx.array,
    upd1: mx.array,
    upd2: mx.array,
) -> Streams:
    u = upd1.astype(mx.float32) + upd2.astype(mx.float32)
    n0 = mw[0, 0] * s0 + mw[0, 1] * s1 + mw[0, 2] * s2 + ww[0] * u
    n1 = mw[1, 0] * s0 + mw[1, 1] * s1 + mw[1, 2] * s2 + ww[1] * u
    n2 = mw[2, 0] * s0 + mw[2, 1] * s1 + mw[2, 2] * s2 + ww[2] * u
    return n0, n1, n2


def hc_init(x: mx.array) -> Streams:
    """Replicate embeddings ``x`` [B, T, D] across three fp32 streams."""
    xf = x.astype(mx.float32)
    return (xf, xf, xf)


def hc_init_read_norm(
    h: mx.array,
    read_w: mx.array,
    norm: nn.RMSNorm,
    out_dtype: mx.Dtype,
    *,
    training: bool = False,
) -> Tuple[Streams, mx.array]:
    """Fused ``hc_init`` followed immediately by ``hc_read_norm``."""
    if (
        _jit_ok(h, out_dtype, require_f32=False, training=training)
        and read_w.dtype == mx.float32
        and norm.weight.dtype in _HALF_OR_F32
    ):
        d = h.shape[-1]
        res = _run_reduce(
            "init_read1",
            d,
            h.size // d,
            [h, read_w, norm.weight, _eps_arr(norm.eps)],
            [("InT", h.dtype), ("NW", norm.weight.dtype), ("OutT", out_dtype)],
            [h.shape, h.shape],
            [mx.float32, out_dtype],
        )
        if res is not None:
            sf, out = res
            return (sf, sf, sf), out
    streams = hc_init(h)
    return streams, hc_read_norm(streams, read_w, norm, out_dtype, training=training)


def hc_init_read2_norm(
    h: mx.array,
    read_w1: mx.array,
    norm1: nn.RMSNorm,
    read_w2: mx.array,
    norm2: nn.RMSNorm,
    out_dtype: mx.Dtype,
    *,
    training: bool = False,
) -> Tuple[Streams, mx.array, mx.array]:
    """Fused ``hc_init`` followed immediately by ``hc_read2_norm``."""
    if (
        _jit_ok(h, out_dtype, require_f32=False, training=training)
        and read_w1.dtype == mx.float32
        and read_w2.dtype == mx.float32
        and norm1.eps == norm2.eps
        and norm1.weight.dtype in _HALF_OR_F32
        and norm1.weight.dtype == norm2.weight.dtype
    ):
        d = h.shape[-1]
        res = _run_reduce(
            "init_read2",
            d,
            h.size // d,
            [
                h,
                read_w1, norm1.weight,
                read_w2, norm2.weight,
                _eps_arr(norm1.eps),
            ],
            [("InT", h.dtype), ("NW", norm1.weight.dtype), ("OutT", out_dtype)],
            [h.shape, h.shape, h.shape],
            [mx.float32, out_dtype, out_dtype],
        )
        if res is not None:
            sf, out1, out2 = res
            return (sf, sf, sf), out1, out2
    streams = hc_init(h)
    out1, out2 = hc_read2_norm(
        streams, read_w1, norm1, read_w2, norm2, out_dtype, training=training
    )
    return streams, out1, out2


def hc_read_norm(
    streams: Streams,
    read_w: mx.array,
    norm: nn.RMSNorm,
    out_dtype: mx.Dtype,
    *,
    training: bool = False,
) -> mx.array:
    """Weighted sum of ``streams`` followed by ``norm``, cast to ``out_dtype``."""
    s0, s1, s2 = streams
    if (
        _jit_ok(s0, out_dtype, training=training)
        and _streams_ok(streams)
        and read_w.dtype == mx.float32
        and norm.weight.dtype in _HALF_OR_F32
    ):
        d = s0.shape[-1]
        res = _run_reduce(
            "read1",
            d,
            s0.size // d,
            [s0, s1, s2, read_w, norm.weight, _eps_arr(norm.eps)],
            [("NW", norm.weight.dtype), ("OutT", out_dtype)],
            [s0.shape],
            [out_dtype],
        )
        if res is not None:
            (out,) = res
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
    *,
    training: bool = False,
) -> Tuple[mx.array, mx.array]:
    """Two independent stream reads + RMSNorms from the same ``streams``."""
    s0, s1, s2 = streams
    if (
        _jit_ok(s0, out_dtype, training=training)
        and _streams_ok(streams)
        and read_w1.dtype == mx.float32
        and read_w2.dtype == mx.float32
        and norm1.eps == norm2.eps
        and norm1.weight.dtype in _HALF_OR_F32
        and norm1.weight.dtype == norm2.weight.dtype
    ):
        d = s0.shape[-1]
        res = _run_reduce(
            "read2",
            d,
            s0.size // d,
            [
                s0, s1, s2,
                read_w1, norm1.weight,
                read_w2, norm2.weight,
                _eps_arr(norm1.eps),
            ],
            [("NW", norm1.weight.dtype), ("OutT", out_dtype)],
            [s0.shape, s0.shape],
            [out_dtype, out_dtype],
        )
        if res is not None:
            out1, out2 = res
            return out1, out2
    return (
        hc_read_norm(streams, read_w1, norm1, out_dtype, training=training),
        hc_read_norm(streams, read_w2, norm2, out_dtype, training=training),
    )


def hc_write(
    streams: Streams,
    mix_w: mx.array,
    write_w: mx.array,
    update: mx.array,
    *,
    training: bool = False,
) -> Streams:
    """Update ``streams`` with ``mix_w @ streams + write_w * update``."""
    s0, s1, s2 = streams
    if (
        _jit_ok(s0, update.dtype, training=training)
        and _streams_ok(streams)
        and update.shape == s0.shape
        and mix_w.dtype == mx.float32
        and write_w.dtype == mx.float32
    ):
        kerns = _jit_kernels()
        if kerns is not None:
            d = s0.shape[-1]
            vec_d = d // 4
            key = ("write", d, str(update.dtype))
            tg_x = _TG_FIT.get(key, _UNSET)
            if tg_x is _UNSET:
                tg_x = _probe_tg(
                    key,
                    vec_d,
                    lambda t: kerns["write"](
                        inputs=[
                            mx.zeros((1, d), dtype=mx.float32),
                            mx.zeros((1, d), dtype=mx.float32),
                            mx.zeros((1, d), dtype=mx.float32),
                            mx.zeros((3, 3), dtype=mx.float32),
                            mx.zeros((3,), dtype=mx.float32),
                            mx.zeros((1, d), dtype=update.dtype),
                        ],
                        template=[("D", d), ("UpdT", update.dtype)],
                        grid=(vec_d, 1, 1),
                        threadgroup=(t, 1, 1),
                        output_shapes=[(1, d), (1, d), (1, d)],
                        output_dtypes=[mx.float32, mx.float32, mx.float32],
                    ),
                )
            if tg_x is not None:
                rows = s0.size // d
                ns0, ns1, ns2 = kerns["write"](
                    inputs=[s0, s1, s2, mix_w, write_w, update],
                    template=[("D", d), ("UpdT", update.dtype)],
                    grid=(vec_d, rows, 1),
                    threadgroup=(tg_x, 1, 1),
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
    *,
    training: bool = False,
) -> Tuple[Streams, mx.array]:
    """Fused ``hc_write`` followed immediately by ``hc_read_norm``."""
    s0, s1, s2 = streams
    if (
        _jit_ok(s0, out_dtype, training=training)
        and _streams_ok(streams)
        and update.shape == s0.shape
        and update.dtype in _HALF_OR_F32
        and mix_w.dtype == mx.float32
        and write_w.dtype == mx.float32
        and read_w.dtype == mx.float32
        and norm.weight.dtype in _HALF_OR_F32
    ):
        d = s0.shape[-1]
        res = _run_reduce(
            "write_read1",
            d,
            s0.size // d,
            [
                s0, s1, s2,
                mix_w, write_w, update,
                read_w, norm.weight, _eps_arr(norm.eps),
            ],
            [("UpdT", update.dtype), ("NW", norm.weight.dtype), ("OutT", out_dtype)],
            [s0.shape, s0.shape, s0.shape, s0.shape],
            [mx.float32, mx.float32, mx.float32, out_dtype],
        )
        if res is not None:
            ns0, ns1, ns2, out = res
            return (ns0, ns1, ns2), out
    new_streams = hc_write(streams, mix_w, write_w, update, training=training)
    return new_streams, hc_read_norm(new_streams, read_w, norm, out_dtype, training=training)


def hc_write_read2_norm(
    streams: Streams,
    mix_w: mx.array,
    write_w: mx.array,
    update: mx.array,
    read_w1: mx.array,
    norm1: nn.RMSNorm,
    read_w2: mx.array,
    norm2: nn.RMSNorm,
    out_dtype: mx.Dtype,
    *,
    training: bool = False,
) -> Tuple[Streams, mx.array, mx.array]:
    """Fused ``hc_write`` followed immediately by ``hc_read2_norm``."""
    s0, s1, s2 = streams
    if (
        _jit_ok(s0, out_dtype, training=training)
        and _streams_ok(streams)
        and update.shape == s0.shape
        and update.dtype in _HALF_OR_F32
        and mix_w.dtype == mx.float32
        and write_w.dtype == mx.float32
        and read_w1.dtype == mx.float32
        and read_w2.dtype == mx.float32
        and norm1.eps == norm2.eps
        and norm1.weight.dtype in _HALF_OR_F32
        and norm1.weight.dtype == norm2.weight.dtype
    ):
        d = s0.shape[-1]
        res = _run_reduce(
            "write_read2",
            d,
            s0.size // d,
            [
                s0, s1, s2,
                mix_w, write_w, update,
                read_w1, norm1.weight,
                read_w2, norm2.weight,
                _eps_arr(norm1.eps),
            ],
            [("UpdT", update.dtype), ("NW", norm1.weight.dtype), ("OutT", out_dtype)],
            [s0.shape, s0.shape, s0.shape, s0.shape, s0.shape],
            [mx.float32, mx.float32, mx.float32, out_dtype, out_dtype],
        )
        if res is not None:
            ns0, ns1, ns2, out1, out2 = res
            return (ns0, ns1, ns2), out1, out2
    new_streams = hc_write(streams, mix_w, write_w, update, training=training)
    out1, out2 = hc_read2_norm(
        new_streams, read_w1, norm1, read_w2, norm2, out_dtype, training=training
    )
    return new_streams, out1, out2


def hc_write2_read_norm(
    streams: Streams,
    mix_w: mx.array,
    write_w: mx.array,
    upd1: mx.array,
    upd2: mx.array,
    read_w: mx.array,
    norm: nn.RMSNorm,
    out_dtype: mx.Dtype,
    *,
    training: bool = False,
) -> Tuple[Streams, mx.array]:
    """Fused dual-branch ``hc_write(upd1 + upd2)`` + ``hc_read_norm``."""
    s0, s1, s2 = streams
    if (
        _jit_ok(s0, out_dtype, training=training)
        and _streams_ok(streams)
        and upd1.shape == s0.shape
        and upd2.shape == s0.shape
        and upd1.dtype in _HALF_OR_F32
        and upd2.dtype == upd1.dtype
        and mix_w.dtype == mx.float32
        and write_w.dtype == mx.float32
        and read_w.dtype == mx.float32
        and norm.weight.dtype in _HALF_OR_F32
    ):
        d = s0.shape[-1]
        res = _run_reduce(
            "write2_read1",
            d,
            s0.size // d,
            [
                s0, s1, s2,
                mix_w, write_w, upd1, upd2,
                read_w, norm.weight, _eps_arr(norm.eps),
            ],
            [("UpdT", upd1.dtype), ("NW", norm.weight.dtype), ("OutT", out_dtype)],
            [s0.shape, s0.shape, s0.shape, s0.shape],
            [mx.float32, mx.float32, mx.float32, out_dtype],
        )
        if res is not None:
            ns0, ns1, ns2, out = res
            return (ns0, ns1, ns2), out
    new_streams = _write2_op(s0, s1, s2, mix_w, write_w, upd1, upd2)
    return new_streams, hc_read_norm(new_streams, read_w, norm, out_dtype, training=training)


def hc_write2_read2_norm(
    streams: Streams,
    mix_w: mx.array,
    write_w: mx.array,
    upd1: mx.array,
    upd2: mx.array,
    read_w1: mx.array,
    norm1: nn.RMSNorm,
    read_w2: mx.array,
    norm2: nn.RMSNorm,
    out_dtype: mx.Dtype,
    *,
    training: bool = False,
) -> Tuple[Streams, mx.array, mx.array]:
    """Fused dual-branch ``hc_write(upd1 + upd2)`` + ``hc_read2_norm``."""
    s0, s1, s2 = streams
    if (
        _jit_ok(s0, out_dtype, training=training)
        and _streams_ok(streams)
        and upd1.shape == s0.shape
        and upd2.shape == s0.shape
        and upd1.dtype in _HALF_OR_F32
        and upd2.dtype == upd1.dtype
        and mix_w.dtype == mx.float32
        and write_w.dtype == mx.float32
        and read_w1.dtype == mx.float32
        and read_w2.dtype == mx.float32
        and norm1.eps == norm2.eps
        and norm1.weight.dtype in _HALF_OR_F32
        and norm1.weight.dtype == norm2.weight.dtype
    ):
        d = s0.shape[-1]
        res = _run_reduce(
            "write2_read2",
            d,
            s0.size // d,
            [
                s0, s1, s2,
                mix_w, write_w, upd1, upd2,
                read_w1, norm1.weight,
                read_w2, norm2.weight,
                _eps_arr(norm1.eps),
            ],
            [("UpdT", upd1.dtype), ("NW", norm1.weight.dtype), ("OutT", out_dtype)],
            [s0.shape, s0.shape, s0.shape, s0.shape, s0.shape],
            [mx.float32, mx.float32, mx.float32, out_dtype, out_dtype],
        )
        if res is not None:
            ns0, ns1, ns2, out1, out2 = res
            return (ns0, ns1, ns2), out1, out2
    new_streams = _write2_op(s0, s1, s2, mix_w, write_w, upd1, upd2)
    out1, out2 = hc_read2_norm(
        new_streams, read_w1, norm1, read_w2, norm2, out_dtype, training=training
    )
    return new_streams, out1, out2


def hc_write_head_norm(
    streams: Streams,
    mix_w: mx.array,
    write_w: mx.array,
    update: mx.array,
    read_w: mx.array,
    norm: nn.RMSNorm,
    out_dtype: mx.Dtype,
    *,
    training: bool = False,
) -> mx.array:
    """Fused final-layer ``hc_write`` + ``hc_read_norm`` dropping output streams."""
    s0, s1, s2 = streams
    if (
        _jit_ok(s0, out_dtype, training=training)
        and _streams_ok(streams)
        and update.shape == s0.shape
        and update.dtype in _HALF_OR_F32
        and mix_w.dtype == mx.float32
        and write_w.dtype == mx.float32
        and read_w.dtype == mx.float32
        and norm.weight.dtype in _HALF_OR_F32
    ):
        d = s0.shape[-1]
        res = _run_reduce(
            "write_head",
            d,
            s0.size // d,
            [
                s0, s1, s2,
                mix_w, write_w, update,
                read_w, norm.weight, _eps_arr(norm.eps),
            ],
            [("UpdT", update.dtype), ("NW", norm.weight.dtype), ("OutT", out_dtype)],
            [s0.shape],
            [out_dtype],
        )
        if res is not None:
            (out,) = res
            return out
    new_streams = hc_write(streams, mix_w, write_w, update, training=training)
    return hc_read_norm(new_streams, read_w, norm, out_dtype, training=training)


def hc_write2_head_norm(
    streams: Streams,
    mix_w: mx.array,
    write_w: mx.array,
    upd1: mx.array,
    upd2: mx.array,
    read_w: mx.array,
    norm: nn.RMSNorm,
    out_dtype: mx.Dtype,
    *,
    training: bool = False,
) -> mx.array:
    """Fused dual-branch final-layer write + head collapse + RMSNorm."""
    s0, s1, s2 = streams
    if (
        _jit_ok(s0, out_dtype, training=training)
        and _streams_ok(streams)
        and upd1.shape == s0.shape
        and upd2.shape == s0.shape
        and upd1.dtype in _HALF_OR_F32
        and upd2.dtype == upd1.dtype
        and mix_w.dtype == mx.float32
        and write_w.dtype == mx.float32
        and read_w.dtype == mx.float32
        and norm.weight.dtype in _HALF_OR_F32
    ):
        d = s0.shape[-1]
        res = _run_reduce(
            "write2_head",
            d,
            s0.size // d,
            [
                s0, s1, s2,
                mix_w, write_w, upd1, upd2,
                read_w, norm.weight, _eps_arr(norm.eps),
            ],
            [("UpdT", upd1.dtype), ("NW", norm.weight.dtype), ("OutT", out_dtype)],
            [s0.shape],
            [out_dtype],
        )
        if res is not None:
            (out,) = res
            return out
    new_streams = _write2_op(s0, s1, s2, mix_w, write_w, upd1, upd2)
    return hc_read_norm(new_streams, read_w, norm, out_dtype, training=training)
