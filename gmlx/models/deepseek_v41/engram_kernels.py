# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Asher Feldman
"""DeepSeek-V4.1 engram write in one Metal kernel after wkv.

Replaces the float32 slice, casts, norms, weighted dot, signed sqrt,
sigmoid, mask, and residual add with one dispatch, one 256-thread
threadgroup per token.

``GMLX_DS41_ENGRAM_KERNELS=0`` restores the ops.
"""

import functools
import struct

import mlx.core as mx

from gmlx.envflags import env_bool

_WRITE = """
        constexpr int SIMD_SIZE = 32;
        constexpr int N_SG = 8;
        constexpr int N_READS = 4;
        constexpr int STRIDE = 256 * N_READS;
        uint gid = threadgroup_position_in_grid.x;
        uint lid = thread_position_in_threadgroup.x;
        uint lane = thread_index_in_simdgroup;
        uint sg = simdgroup_index_in_threadgroup;
        const float eps = as_type<float>(uint(EPS_BITS));
        const size_t kv_at = size_t(gid) * size_t(HC + 1) * size_t(D);
        const size_t h_at = size_t(gid) * size_t(HC) * size_t(D);
        const bool on = (HAS_MASK == 0) ? true : mask[gid];

        if (!on) {
            for (uint e0 = lid * N_READS; e0 < uint(D); e0 += STRIDE) {
                const bool whole = e0 + N_READS <= uint(D);
                for (int j = 0; j < HC; j++) {
                    const size_t ho = h_at + size_t(j) * size_t(D) + e0;
                    if (whole) {
                        for (int i = 0; i < N_READS; i++) {
                            out[ho + i] = h[ho + i];
                        }
                    } else {
                        for (int i = 0; i < N_READS; i++) {
                            if (e0 + i < uint(D)) {
                                out[ho + i] = h[ho + i];
                            }
                        }
                    }
                }
            }
            return;
        }

        threadgroup float sums[3 * HC * N_SG];
        threadgroup float gates[HC];

        float acc_h[HC];
        float acc_k[HC];
        float acc_d[HC];
        for (int j = 0; j < HC; j++) {
            acc_h[j] = 0.0f;
            acc_k[j] = 0.0f;
            acc_d[j] = 0.0f;
        }

        for (uint e0 = lid * N_READS; e0 < uint(D); e0 += STRIDE) {
            const bool whole = e0 + N_READS <= uint(D);
            for (int j = 0; j < HC; j++) {
                const size_t ho = h_at + size_t(j) * size_t(D) + e0;
                const size_t ko = kv_at + size_t(j) * size_t(D) + e0;
                const size_t wo = size_t(j) * size_t(D) + e0;
                if (whole) {
                    for (int i = 0; i < N_READS; i++) {
                        float hf = static_cast<float>(h[ho + i]);
                        float kf = static_cast<float>(kv[ko + i]);
                        float wf = weight[wo + i];
                        acc_h[j] += hf * hf;
                        acc_k[j] += kf * kf;
                        acc_d[j] += (hf * wf) * kf;
                    }
                } else {
                    for (int i = 0; i < N_READS; i++) {
                        if (e0 + i < uint(D)) {
                            float hf = static_cast<float>(h[ho + i]);
                            float kf = static_cast<float>(kv[ko + i]);
                            float wf = weight[wo + i];
                            acc_h[j] += hf * hf;
                            acc_k[j] += kf * kf;
                            acc_d[j] += (hf * wf) * kf;
                        }
                    }
                }
            }
        }

        for (int j = 0; j < HC; j++) {
            acc_h[j] = simd_sum(acc_h[j]);
            acc_k[j] = simd_sum(acc_k[j]);
            acc_d[j] = simd_sum(acc_d[j]);
        }
        if (lane == 0) {
            for (int j = 0; j < HC; j++) {
                sums[(j * 3 + 0) * N_SG + sg] = acc_h[j];
                sums[(j * 3 + 1) * N_SG + sg] = acc_k[j];
                sums[(j * 3 + 2) * N_SG + sg] = acc_d[j];
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (sg == 0) {
            for (int j = 0; j < HC; j++) {
                float sh = simd_sum(lane < N_SG ? sums[(j * 3 + 0) * N_SG + lane] : 0.0f);
                float sk = simd_sum(lane < N_SG ? sums[(j * 3 + 1) * N_SG + lane] : 0.0f);
                float sd = simd_sum(lane < N_SG ? sums[(j * 3 + 2) * N_SG + lane] : 0.0f);
                if (lane == 0) {
                    float rstd = metal::precise::rsqrt(sh / float(D) + eps)
                               * metal::precise::rsqrt(sk / float(D) + eps);
                    float ds = sd * rstd * as_type<float>(uint(SCALE_BITS));
                    float ad = metal::abs(ds);
                    float lo = as_type<float>(uint(MIN_BITS));
                    float m = metal::isnan(ad) ? ad : (ad > lo ? ad : lo);
                    float mag = metal::precise::sqrt(m);
                    float sv = ds < 0.0f ? -mag : mag;
                    float y = 1.0f / (1.0f + metal::precise::exp(metal::abs(sv)));
                    gates[j] = sv < 0.0f ? y : 1.0f - y;
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint e0 = lid * N_READS; e0 < uint(D); e0 += STRIDE) {
            const bool whole = e0 + N_READS <= uint(D);
            const size_t vo = kv_at + size_t(HC) * size_t(D) + e0;
            float vf[N_READS];
            if (whole) {
                for (int i = 0; i < N_READS; i++) {
                    vf[i] = static_cast<float>(kv[vo + i]);
                }
                for (int j = 0; j < HC; j++) {
                    const size_t ho = h_at + size_t(j) * size_t(D) + e0;
                    const float g = gates[j];
                    for (int i = 0; i < N_READS; i++) {
                        out[ho + i] = static_cast<T>(
                            static_cast<float>(h[ho + i]) + g * vf[i]);
                    }
                }
            } else {
                for (int i = 0; i < N_READS; i++) {
                    if (e0 + i < uint(D)) {
                        vf[i] = static_cast<float>(kv[vo + i]);
                    }
                }
                for (int j = 0; j < HC; j++) {
                    const size_t ho = h_at + size_t(j) * size_t(D) + e0;
                    const float g = gates[j];
                    for (int i = 0; i < N_READS; i++) {
                        if (e0 + i < uint(D)) {
                            out[ho + i] = static_cast<T>(
                                static_cast<float>(h[ho + i]) + g * vf[i]);
                        }
                    }
                }
            }
        }
"""

_ACT = (mx.float16, mx.bfloat16)


def _bits(x: float) -> int:
    return struct.unpack("<I", struct.pack("<f", x))[0]


def _on() -> bool:
    return (mx.default_device() == mx.gpu and mx.metal.is_available()
            and env_bool("GMLX_DS41_ENGRAM_KERNELS", True))


@functools.cache
def _write_kernel():
    if not mx.metal.is_available():
        return None
    return mx.fast.metal_kernel(
        name="ds41_engram_write",
        input_names=["kv", "h", "weight", "mask"],
        output_names=["out"],
        source=_WRITE,
        ensure_row_contiguous=True,
    )


@functools.cache
def _dummy_mask() -> mx.array:
    return mx.array([True], dtype=mx.bool_)


def write(engram, h: mx.array, kv: mx.array, token_mask=None):
    """Fused engram write to streams ``h`` [B, L, hc, D] from ``kv``
    [B, L, (hc + 1) * D]. Returns None where the kernel does not apply."""
    if h.ndim != 4 or not _on() or getattr(engram, "training", False):
        return None
    B, L, hc, D = h.shape
    if (B * L == 0 or D <= 0 or not 1 <= hc <= 8
            or h.dtype not in _ACT or kv.dtype != h.dtype
            or kv.shape != (B, L, (hc + 1) * D)
            or _write_kernel() is None):
        return None
    if "gate_weight" in engram:
        weight = engram.gate_weight.astype(mx.float32)
    else:
        weight = (engram.q_weight.astype(mx.float32)
                  * engram.k_weight.astype(mx.float32))
    if weight.shape != (hc, D):
        return None
    has_mask = 0
    mask = _dummy_mask()
    if token_mask is not None:
        if token_mask.shape != (B, L) or token_mask.dtype != mx.bool_:
            return None
        has_mask = 1
        mask = token_mask
    tg = 256
    return _write_kernel()(
        inputs=[kv, h, weight, mask],
        template=[
            ("T", h.dtype),
            ("D", D),
            ("HC", hc),
            ("HAS_MASK", has_mask),
            ("EPS_BITS", _bits(engram.eps)),
            ("SCALE_BITS", _bits(D ** -0.5)),
            ("MIN_BITS", _bits(engram.clamp_value)),
        ],
        grid=(B * L * tg, 1, 1),
        threadgroup=(tg, 1, 1),
        output_shapes=[h.shape],
        output_dtypes=[h.dtype],
    )[0]
