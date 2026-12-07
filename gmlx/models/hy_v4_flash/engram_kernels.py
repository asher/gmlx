# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Asher Feldman
# Portions copyright (c) 2024 Apple Inc. (mlx rms_single_row and
# row_reduce_simple, MIT).
"""Hy4-flash's engram write in two Metal kernels around its projection.

The ops take about 30 dispatches a layer: the lookup rows' norm, and after
the ``wkv`` projection the bias, five norms, the gate's dot, its signed
root and sigmoid, the value's scale and the masked add to the streams.
``lookup`` runs the first in one dispatch and ``write`` the rest in one, a
threadgroup a token. Each norm sums as mlx's ``rms_single_row`` does and
the gate's dot as its ``row_reduce_simple`` does at a width past 1024 (the
two lay a row out alike there), and every step rounds in float32 as the
ops do (the gate's terms and the streams' deltas are kept from fusing
into the adds that take them), so the streams carry the ops' bits;
``tests/models/test_hy_v4_flash_engram_kernels.py`` holds it to that.

``GMLX_HY4_ENGRAM_KERNELS=0`` restores the ops.
"""

import functools
import struct

import mlx.core as mx

from gmlx.envflags import env_bool

_REDUCE = """
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (int q = 0; q < @N@; q++) {
            @ACC@[q] = simd_sum(@ACC@[q]);
        }
        if (sg == 0) {
            for (int q = 0; q < @N@; q++) {
                sums[q * SIMD_SIZE + lane] = 0;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (lane == 0) {
            for (int q = 0; q < @N@; q++) {
                sums[q * SIMD_SIZE + sg] = @ACC@[q];
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
"""

_HEAD = """
        constexpr int SIMD_SIZE = 32;
        constexpr int N_READS = 4;
        uint gid = threadgroup_position_in_grid.x;
        uint lid = thread_position_in_threadgroup.x;
        uint lane = thread_index_in_simdgroup;
        uint sg = simdgroup_index_in_threadgroup;
        const float eps = as_type<float>(uint(EPS_BITS));
        const uint e0 = lid * N_READS;
        const bool whole = e0 + N_READS <= uint(D);
"""

# One threadgroup a lookup row (token, column): its float32 norm, the
# column's scale, the row's type. The rows may be a strided slice.
_LOOKUP = _HEAD + """
        threadgroup float sums[SIMD_SIZE];
        threadgroup float inv[1];
        const int64_t at = elem_to_loc<int64_t>(
            int64_t(gid) * D, rows_shape, rows_strides, rows_ndim);
        const int64_t st = rows_strides[rows_ndim - 1];
        const uint col = gid % uint(COLS);
        float xs[N_READS];
        float acc[1] = {0};
        for (int i = 0; i < N_READS; i++) {
            if (whole || e0 + i < uint(D)) {
                xs[i] = static_cast<float>(rows[at + int64_t(e0 + i) * st]);
                acc[0] += xs[i] * xs[i];
            }
        }
""" + _REDUCE.replace("@N@", "1").replace("@ACC@", "acc") + """
        if (sg == 0) {
            float s = simd_sum(sums[lane]);
            if (lane == 0) {
                inv[0] = metal::precise::rsqrt(s / uint(D) + eps);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (int i = 0; i < N_READS; i++) {
            uint e = e0 + i;
            if (whole || e < uint(D)) {
                out[size_t(gid) * D + e] = static_cast<T>(
                    (xs[i] * inv[0]) * scale[col * D + e]);
            }
        }
"""

# One threadgroup a token: HC stream keys and the value off the
# projection with its bias, the streams' and keys' norms, each stream's
# gate from its normed dot with its key, the value's norm and scale, and
# the masked write to every stream.
_WRITE = _HEAD + """
        constexpr int NQ = 2 * HC + 1;
        threadgroup float sums[NQ * SIMD_SIZE];
        threadgroup float inv[NQ];
        threadgroup float gates[HC];
        // A zero the host passes, which the compiler cannot fold: a
        // product passed through it rounds on its own, as the ops round
        // it in a kernel before the add that takes it, not fused into it.
        const uint z = zero[0];
        const size_t kv_at = size_t(gid) * (HC + 1) * D;
        const size_t h_at = size_t(gid) * HC * D;
        float kf[HC + 1][N_READS];
        float hf[HC][N_READS];
        float acc[NQ];
        for (int q = 0; q < NQ; q++) {
            acc[q] = 0;
        }
        for (int i = 0; i < N_READS; i++) {
            uint e = e0 + i;
            if (whole || e < uint(D)) {
                for (int v = 0; v <= HC; v++) {
                    kf[v][i] = static_cast<float>(kv[kv_at + v * D + e])
                        + bias[v * D + e];
                }
                for (int j = 0; j < HC; j++) {
                    hf[j][i] = static_cast<float>(h[h_at + j * D + e]);
                    acc[j] += hf[j][i] * hf[j][i];
                    acc[HC + j] += kf[j][i] * kf[j][i];
                }
                acc[2 * HC] += kf[HC][i] * kf[HC][i];
            }
        }
""" + _REDUCE.replace("@N@", "NQ").replace("@ACC@", "acc") + """
        if (sg == 0) {
            for (int q = 0; q < NQ; q++) {
                float s = simd_sum(sums[q * SIMD_SIZE + lane]);
                if (lane == 0) {
                    inv[q] = metal::precise::rsqrt(s / uint(D) + eps);
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float dp[HC];
        for (int j = 0; j < HC; j++) {
            dp[j] = 0;
        }
        for (int i = 0; i < N_READS; i++) {
            uint e = e0 + i;
            if (whole || e < uint(D)) {
                for (int j = 0; j < HC; j++) {
                    float nn = (hf[j][i] * inv[j]) * (kf[j][i] * inv[HC + j]);
                    dp[j] += as_type<float>(
                        as_type<uint>(nn * gate_w[j * D + e]) ^ z);
                }
            }
        }
""" + _REDUCE.replace("@N@", "HC").replace("@ACC@", "dp") + """
        if (sg == 0) {
            for (int j = 0; j < HC; j++) {
                float s = simd_sum(sums[j * SIMD_SIZE + lane]);
                if (lane == 0) {
                    float ds = s * as_type<float>(uint(SCALE_BITS));
                    float ad = metal::abs(ds);
                    float lo = as_type<float>(uint(MIN_BITS));
                    float m = metal::isnan(ad) ? ad : (ad > lo ? ad : lo);
                    float mag = metal::precise::sqrt(m);
                    float sv = ds < 0 ? -mag : mag;
                    float y = 1 / (1 + metal::precise::exp(metal::abs(sv)));
                    gates[j] = sv < 0 ? y : 1 - y;
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const bool on = live[gid];
        for (int i = 0; i < N_READS; i++) {
            uint e = e0 + i;
            if (whole || e < uint(D)) {
                float sig = (kf[HC][i] * inv[2 * HC]) * pre_gamma[e];
                for (int j = 0; j < HC; j++) {
                    float dl = on ? as_type<float>(as_type<uint>(
                        sig * (gates[j] + hc_scale[j * D + e])) ^ z) : 0.0f;
                    out[h_at + j * D + e] = static_cast<T>(hf[j][i] + dl);
                }
            }
        }
"""


def _bits(x: float) -> int:
    return struct.unpack("<I", struct.pack("<f", x))[0]


def _on() -> bool:
    return (mx.default_device() == mx.gpu and mx.metal.is_available()
            and env_bool("GMLX_HY4_ENGRAM_KERNELS", True))


@functools.cache
def _lookup_kernel():
    if not mx.metal.is_available():
        return None
    return mx.fast.metal_kernel(
        name="hy4_flash_engram_lookup",
        input_names=["rows", "scale"],
        output_names=["out"],
        source=_LOOKUP,
        ensure_row_contiguous=False,
    )


@functools.cache
def _write_kernel():
    if not mx.metal.is_available():
        return None
    return mx.fast.metal_kernel(
        name="hy4_flash_engram_write",
        input_names=["kv", "h", "live", "bias", "gate_w", "pre_gamma",
                     "hc_scale", "zero"],
        output_names=["out"],
        source=_WRITE,
        ensure_row_contiguous=True,
    )


_ACT = (mx.float16, mx.bfloat16)


@functools.cache
def _zero() -> mx.array:
    """The write kernel's zero, read from a buffer so the compiler cannot
    fold it."""
    z = mx.zeros((1,), dtype=mx.uint32)
    mx.eval(z)
    return z


def lookup(rows: mx.array, scale: mx.array, eps: float):
    """``(rms_norm(rows in float32) * scale)`` in ``rows``' type, flat
    over the columns: [B, L, cols * head_dim]. None where the kernel does
    not apply."""
    if rows.ndim != 4 or not _on():
        return None
    B, L, C, D = rows.shape
    if (rows.dtype not in (*_ACT, mx.float32) or not 0 < D <= 4096
            or scale.shape != (C, D) or scale.dtype != mx.float32
            or _lookup_kernel() is None):
        return None
    tg = 32 * ((D + 4 * 32 - 1) // (4 * 32))
    return _lookup_kernel()(
        inputs=[rows, mx.contiguous(scale)],
        template=[("T", rows.dtype), ("D", D), ("COLS", C),
                  ("EPS_BITS", _bits(eps))],
        grid=(B * L * C * tg, 1, 1),
        threadgroup=(tg, 1, 1),
        output_shapes=[(B, L, C * D)],
        output_dtypes=[rows.dtype],
    )[0]


def write(engram, h: mx.array, kv: mx.array, live: mx.array, eps: float):
    """The engram's write to the streams ``h`` [B, L, hc, D] from its
    projection ``kv`` [B, L, (hc + 1) * D]. None where the kernel does not
    apply: a width the two reductions lay out apart (1024 or less), past
    one threadgroup (4096), other than 16-bit streams and projection,
    float32 parameters, or a module in training."""
    if h.ndim != 4 or not _on() or getattr(engram, "training", False):
        return None
    B, L, hc, D = h.shape
    p = (engram.kv_bias, engram.gate_weight, engram.pre_gamma,
         engram.hc_scale)
    if (not 1024 < D <= 4096 or hc > 8
            or h.dtype not in _ACT or kv.dtype not in _ACT
            or kv.shape != (B, L, (hc + 1) * D)
            or live.shape != (B, L) or live.dtype != mx.bool_
            or any(x.dtype != mx.float32 for x in p)
            or p[0].shape != (hc + 1, D) or p[1].shape != (hc, D)
            or p[2].shape != (D,) or p[3].shape != (hc, D)
            or _write_kernel() is None):
        return None
    tg = 32 * ((D + 4 * 32 - 1) // (4 * 32))
    return _write_kernel()(
        inputs=[kv, h, live, *p, _zero()],
        template=[("T", h.dtype), ("D", D), ("HC", hc),
                  ("EPS_BITS", _bits(eps)), ("SCALE_BITS", _bits(D ** -0.5)),
                  ("MIN_BITS", _bits(1e-6))],
        grid=(B * L * tg, 1, 1),
        threadgroup=(tg, 1, 1),
        output_shapes=[h.shape],
        output_dtypes=[h.dtype],
    )[0]
