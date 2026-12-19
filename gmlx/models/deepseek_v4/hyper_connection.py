# Copyright (c) 2026 Apple Inc.
#
# Manifold-constrained hyper-connections for DeepSeek V4 (vendored).
# Copied near-verbatim from mlx-lm PR 1192 by way of omlx's
# patches/deepseek_v4/hyper_connection.py port (fused Metal
# sinkhorn+collapse kernel via mx.fast.metal_kernel with a compiled
# pure-ops fallback for CPU/training).

import os
from typing import Tuple

import mlx.core as mx
import mlx.nn as nn

# Prefer the mlx-kquant C++ ports of the M=1 glue kernels when the
# installed kq has them: same kernels, bit-exact, ~5x cheaper per call on
# the host. GMLX_HC_KQ=0 forces the in-repo JIT kernels for A/Bs.
try:
    import mlx_kquant as _kq

    _KQ_HC = hasattr(_kq, "hc_front_reduce") and os.environ.get(
        "GMLX_HC_KQ", "1") != "0"
    _KQ_HC_CYCLE = _KQ_HC and hasattr(_kq, "hc_front_expand_collapse")
    _KQ_HC_LAG = _KQ_HC and hasattr(_kq, "hc_sinkhorn_collapse_lag")
    _KQ_HC_LAG_CYCLE = _KQ_HC and hasattr(_kq, "hc_front_expand_collapse_lag")
except ImportError:
    _kq = None
    _KQ_HC = False
    _KQ_HC_CYCLE = False
    _KQ_HC_LAG = False
    _KQ_HC_LAG_CYCLE = False


def _hc_fused_cycle() -> bool:
    """Gate for the one-dispatch hyper-connection cycle, off by default:
    the two-kernel pair is faster at every row count on mlx-kquant 0.5.
    Read on every call, never cached, so a toggle harness can flip it
    mid-process."""
    return os.environ.get("GMLX_HC_FUSED_CYCLE", "0") == "1"


def _hc_fused_lag_cycle() -> bool:
    """Gate for the single-dispatch lagged hyper-connection cycle,
    on by default when kq provides hc_front_expand_collapse_lag. Setting
    GMLX_HC_FUSED_LAG_CYCLE=0 forces the two-kernel pair."""
    return os.environ.get("GMLX_HC_FUSED_LAG_CYCLE", "1") != "0"


def _make_hc_sinkhorn_collapse_kernel():
    """Fused rmsnorm + mixes matmul + sinkhorn + collapse.

    One dispatch per HC cycle. The front (fp32 cast, rms_norm over the
    flattened HC*D row, z @ fn_t) is computed in-kernel: rms_norm commutes
    with the matmul (mixes = rrms * (y @ fn_t)), so one pass over the row
    accumulates sum-of-squares and the MIX dot products together. This
    replaces an M x 16384 x 24 fp32 GEMM that falls off the GEMV fast path
    at M >= 2 (46us vs 7us on M5 Max) plus two more dispatches.

    1. ONE-PASS FRONT: 256 threads stride the HC*D row; each accumulates
       ssq + MIX fma partials from coalesced float4 fn_t loads; simd_sum
       then a cross-simdgroup reduce in threadgroup memory.
    2. BRANCHLESS SINKHORN: all 32 lanes in simd group 0 execute identical
       instructions. Lanes >= HC use multiplicative mask (active=0) instead
       of divergent branches - eliminates SIMD serialization.
    3. PARALLEL SINKHORN: lanes 0-3 each own one comb row. Column norm
       via simd_sum() - free SIMD shuffle.
    4. NATIVE bfloat4 LOADS: single 64-bit load yields 4 bfloat16 values;
       cast to float4 is a free hardware conversion.
    5. FMA CHAINS: collapse uses fused multiply-add for 3 of 4 terms.
    """
    if mx.default_device() != mx.gpu or not mx.metal.is_available():
        return None

    source = """
        uint tid  = thread_position_in_threadgroup.x;
        uint row  = threadgroup_position_in_grid.x;
        uint lane = tid % 32;
        uint sg   = tid / 32;

        constexpr int MIX      = (2 + HC) * HC;
        constexpr int BASE_OFF = 2 * HC;
        constexpr int KD       = HC * D;
        constexpr float EPS  = EPS_INT * 1e-9;
        constexpr float NEPS = NEPS_INT * 1e-9;

        device float* post_out = (device float*)post + row * HC;
        device float* comb_out = (device float*)comb + row * HC * HC;

        threadgroup float pre_shared[HC];
        threadgroup float mix_sh[MIX];
        threadgroup float red_sh[8][MIX];
        threadgroup float ssq_sh[8];

        // ================================================================
        // PHASE 0: rmsnorm + mixes in one pass over the row.
        //   mixes = rms_norm(y) @ fn_t = rrms * (y @ fn_t), so raw dots
        //   and sum-of-squares accumulate together; rrms scales at the end.
        // ================================================================
        {
            const device T*      xr  = (const device T*)x_in + row * KD;
            const device float4* fr  = (const device float4*)fn_t;

            float acc[MIX] = {0.0f};
            float ssq = 0.0f;
            for (uint i = tid; i < (uint)KD; i += 256) {
                float xv = (float)xr[i];
                ssq = metal::fma(xv, xv, ssq);
                const device float4* f4 = fr + i * (MIX / 4);
                #pragma clang loop unroll(full)
                for (int j = 0; j < MIX / 4; ++j) {
                    float4 f = f4[j];
                    acc[4*j+0] = metal::fma(xv, f.x, acc[4*j+0]);
                    acc[4*j+1] = metal::fma(xv, f.y, acc[4*j+1]);
                    acc[4*j+2] = metal::fma(xv, f.z, acc[4*j+2]);
                    acc[4*j+3] = metal::fma(xv, f.w, acc[4*j+3]);
                }
            }
            ssq = simd_sum(ssq);
            #pragma clang loop unroll(full)
            for (int j = 0; j < MIX; ++j) {
                acc[j] = simd_sum(acc[j]);
            }
            if (lane == 0) {
                ssq_sh[sg] = ssq;
                for (int j = 0; j < MIX; ++j) {
                    red_sh[sg][j] = acc[j];
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (sg == 0) {
                float s = (lane < 8) ? ssq_sh[lane] : 0.0f;
                s = simd_sum(s);
                float rrms = metal::precise::rsqrt(s / (float)KD + NEPS);
                if (lane < (uint)MIX) {
                    float tot = 0.0f;
                    for (int g = 0; g < 8; ++g) {
                        tot += red_sh[g][lane];
                    }
                    mix_sh[lane] = tot * rrms;
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        // ================================================================
        // PHASE 1: Branchless sinkhorn on simd group 0
        //   All 32 lanes execute identical instructions. Lanes >= HC
        //   compute on clamped indices but multiply by active=0, so they
        //   contribute zero to simd_sum. No divergent branches in the loop.
        // ================================================================
        if (sg == 0) {
            const float pre_scale  = scale[0];
            const float post_scale = scale[1];
            const float comb_scale = scale[2];

            const float active = (lane < (uint)HC) ? 1.0f : 0.0f;
            const uint  llane  = metal::min(lane, (uint)(HC - 1));

            // Pre/post sigmoids: all lanes compute, only active lanes write
            float pre_z  = mix_sh[llane]      * pre_scale  + base[llane];
            float post_z = mix_sh[HC + llane] * post_scale + base[HC + llane];
            float pre_v  = 1.0f / (1.0f + metal::fast::exp(-pre_z)) + EPS;
            float post_v = 2.0f / (1.0f + metal::fast::exp(-post_z));

            if (lane < (uint)HC) {
                pre_shared[lane] = pre_v;
                post_out[lane]   = post_v;
            }

            // Comb softmax: load + mask. Inactive lanes load row 0 (safe)
            // but multiply by active=0 so they hold zeros.
            float4 m = float4(mix_sh[BASE_OFF + llane * HC + 0],
                              mix_sh[BASE_OFF + llane * HC + 1],
                              mix_sh[BASE_OFF + llane * HC + 2],
                              mix_sh[BASE_OFF + llane * HC + 3]);
            float4 v = (m * comb_scale
                      + *(const device float4*)(base + BASE_OFF + llane * HC))
                     * active;

            float row_max = metal::max(metal::max(v.x, v.y),
                                       metal::max(v.z, v.w));
            float4 e = metal::fast::exp(v - row_max) * active;
            float4 r = e * (1.0f / (e.x + e.y + e.z + e.w + EPS))
                     + EPS * active;

            // Initial column normalization
            float4 col_inv = 1.0f / (float4(
                simd_sum(r.x), simd_sum(r.y),
                simd_sum(r.z), simd_sum(r.w)
            ) + EPS);
            r *= col_inv;

            // Sinkhorn iterations: zero branches in the loop body
            for (int iter = 1; iter < ITERS; ++iter) {
                // Row norm + re-clamp inactive lanes
                r *= (1.0f / (r.x + r.y + r.z + r.w + EPS)) * active;

                // Col norm via simd_sum
                col_inv = 1.0f / (float4(
                    simd_sum(r.x), simd_sum(r.y),
                    simd_sum(r.z), simd_sum(r.w)
                ) + EPS);
                r *= col_inv;
            }

            if (lane < (uint)HC) {
                *(device float4*)(comb_out + lane * HC) = r;
            }
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);

        // ================================================================
        // PHASE 2: Collapse - all 256 threads, vectorized
        // ================================================================
        const float p0 = pre_shared[0];
        const float p1 = pre_shared[1];
        const float p2 = pre_shared[2];
        const float p3 = pre_shared[3];

        const device T* x_row  = (const device T*)x_in
                                         + row * (HC * D);
        device U*       out_row = (device U*)collapsed
                                         + row * D;

        using T4 = vec<T, 4>;
        using U4 = vec<U, 4>;
        const device T4* x_row0 = (const device T4*)(x_row + 0*D);
        const device T4* x_row1 = (const device T4*)(x_row + 1*D);
        const device T4* x_row2 = (const device T4*)(x_row + 2*D);
        const device T4* x_row3 = (const device T4*)(x_row + 3*D);
        device U4*       out4   = (device U4*)out_row;

        constexpr uint D4 = (uint)D / 4;

        for (uint d4 = tid; d4 < D4; d4 += 256) {
            float4 x0 = float4(x_row0[d4]);
            float4 x1 = float4(x_row1[d4]);
            float4 x2 = float4(x_row2[d4]);
            float4 x3 = float4(x_row3[d4]);

            float4 result = fma(float4(p0), x0,
                            fma(float4(p1), x1,
                            fma(float4(p2), x2, float4(p3) * x3)));

            out4[d4] = U4(result);
        }

        // Scalar tail for D not divisible by 4
        #if (D % 4) != 0
        for (uint d = D4 * 4 + tid; d < (uint)D; d += 256) {
            float val = p0*(float)x_row[0*D+d] + p1*(float)x_row[1*D+d]
                      + p2*(float)x_row[2*D+d] + p3*(float)x_row[3*D+d];
            out_row[d] = (U)val;
        }
        #endif
    """

    return mx.fast.metal_kernel(
        name="hc_norm_mix_sinkhorn_collapse",
        input_names=["x_in", "fn_t", "scale", "base"],
        output_names=["collapsed", "post", "comb"],
        source=source,
        ensure_row_contiguous=True,
    )


_hc_sinkhorn_collapse_kernel = _make_hc_sinkhorn_collapse_kernel()


def _kern(name: str):
    """The module's kernel ``name``, built now when the module was first
    imported under a CPU default device (the builders return None there)."""
    k = globals()[name]
    if k is None:
        k = globals()[name] = globals()["_make" + name]()
    return k


def _hc_kernel(x, fn_t, scale, base, hc_mult, sinkhorn_iters, eps, norm_eps):
    """Requires ``hc_mult == 4`` despite the HC template arg (the kernel body
    unrolls 4 streams); callers route other widths to :func:`_hc_ops`."""
    B, L, H, D = x.shape

    return _kern("_hc_sinkhorn_collapse_kernel")(
        inputs=[x, fn_t, scale, base],
        template=[
            ("T", x.dtype),
            ("U", x.dtype),
            ("HC", hc_mult),
            ("ITERS", sinkhorn_iters),
            ("D", D),
            ("EPS_INT", round(eps / 1e-9)),
            ("NEPS_INT", round(norm_eps / 1e-9)),
        ],
        grid=(B * L * 256, 1, 1),
        threadgroup=(256, 1, 1),
        output_shapes=[(B, L, D), (B, L, hc_mult), (B, L, hc_mult, hc_mult)],
        output_dtypes=[x.dtype, mx.float32, mx.float32],
    )


@mx.compile
def _hc_split_sinkhorn_ops(
    mixes: mx.array,
    scale: mx.array,
    base: mx.array,
    hc_mult: int,
    sinkhorn_iters: int,
    eps: float,
) -> Tuple[mx.array, mx.array, mx.array]:
    mixes = mixes.astype(mx.float32)
    scale = scale.astype(mx.float32)
    base = base.astype(mx.float32)
    pre_scale, post_scale, comb_scale = scale[0], scale[1], scale[2]

    pre = mx.sigmoid(mixes[..., :hc_mult] * pre_scale + base[:hc_mult]) + eps
    post = 2 * mx.sigmoid(
        mixes[..., hc_mult : 2 * hc_mult] * post_scale + base[hc_mult : 2 * hc_mult]
    )
    comb = mixes[..., 2 * hc_mult :].reshape(
        *mixes.shape[:-1], hc_mult, hc_mult
    ) * comb_scale + base[2 * hc_mult :].reshape(hc_mult, hc_mult)
    comb = mx.softmax(comb, axis=-1, precise=True) + eps
    comb = comb / (comb.sum(axis=-2, keepdims=True) + eps)
    for _ in range(max(sinkhorn_iters - 1, 0)):
        comb = comb / (comb.sum(axis=-1, keepdims=True) + eps)
        comb = comb / (comb.sum(axis=-2, keepdims=True) + eps)
    return pre, post, comb


def _hc_ops(x, y, mixes, scale, base, hc_mult, sinkhorn_iters, eps):
    pre, post, comb = _hc_split_sinkhorn_ops(
        mixes, scale, base, hc_mult, sinkhorn_iters, eps
    )
    return (pre[..., None] * y).sum(axis=2).astype(x.dtype), post, comb


def fn_transposed(hc) -> mx.array:
    """``hc.fn`` transposed. Outside training the transpose is built once
    and kept on the module, since fn is frozen. A training step reads
    ``fn.T`` on every call, because an eval inside a compiled or
    transformed step is refused."""
    if hc.training:
        return hc.fn.T
    fn_t = getattr(hc, "_fn_t", None)
    if fn_t is None:
        fn_t = mx.contiguous(hc.fn.T)
        mx.eval(fn_t)
        hc._fn_t = fn_t
    return fn_t


_HC_WIDE_FUSED_ENABLED = os.environ.get("GMLX_HC_WIDE_FUSED", "1") != "0"
# Widest standalone front_wide call that uses the two-term MMA kernel.
# Wider calls use the f32 kernel, which tiles twice as many rows per
# threadgroup.
_HC_FRONT_WIDE_MMA_MAX_ROWS = 128


def _make_hc_front_wide_kernel():
    """Prefill-width HC front: BF16/FP16 x [M, HC*D] @ fn^T [HC*D, 24] -> f32
    mixes_raw + sumsq in one pass over x without a full float32 cast."""
    if mx.default_device() != mx.gpu or not mx.metal.is_available():
        return None

    source = """
        uint tid = thread_position_in_threadgroup.x;
        uint tg = threadgroup_position_in_grid.x;
        uint sg = tid >> 5;
        uint M = uint(meta[0]);
        uint tg_row = tg * 32;
        constexpr uint K = uint(HC) * uint(D);
        constexpr uint MIX = 24;
        constexpr uint LD = 36;

        threadgroup float X_s[32 * LD];
        threadgroup float F_s[MIX * LD];
        threadgroup float S_s[32 * 4];

        simdgroup_float8x8 acc0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        simdgroup_float8x8 acc1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        simdgroup_float8x8 acc2 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

        const uint xr = tid >> 2;
        const uint xc = (tid & 3) << 3;
        const bool x_valid = (tg_row + xr) < M;
        const device T* x_ptr = x_in + size_t(tg_row + xr) * size_t(K) + xc;
        const uint fr = tid >> 2;
        const uint fc = (tid & 3) << 3;
        const device float* f_ptr = fn + size_t(fr) * size_t(K) + fc;

        float ssq = 0.0f;
        for (uint k0 = 0; k0 < K; k0 += 32) {
            if (x_valid) {
                const device vec<T, 4>* xp = (const device vec<T, 4>*)(x_ptr + k0);
                float4 v0 = float4(xp[0]);
                float4 v1 = float4(xp[1]);
                *(threadgroup float4*)(X_s + xr * LD + xc) = v0;
                *(threadgroup float4*)(X_s + xr * LD + xc + 4) = v1;
                ssq += dot(v0, v0) + dot(v1, v1);
            } else {
                *(threadgroup float4*)(X_s + xr * LD + xc) = float4(0.0f);
                *(threadgroup float4*)(X_s + xr * LD + xc + 4) = float4(0.0f);
            }
            if (tid < 96) {
                const device float4* fp = (const device float4*)(f_ptr + k0);
                *(threadgroup float4*)(F_s + fr * LD + fc) = fp[0];
                *(threadgroup float4*)(F_s + fr * LD + fc + 4) = fp[1];
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            #pragma unroll
            for (uint kk = 0; kk < 32; kk += 8) {
                simdgroup_float8x8 a;
                simdgroup_load(a, X_s + sg * 8 * LD + kk, LD);
                simdgroup_float8x8 b0, b1, b2;
                simdgroup_load(b0, F_s + 0 * LD + kk, LD, ulong2(0, 0), true);
                simdgroup_multiply_accumulate(acc0, a, b0, acc0);
                simdgroup_load(b1, F_s + 8 * LD + kk, LD, ulong2(0, 0), true);
                simdgroup_multiply_accumulate(acc1, a, b1, acc1);
                simdgroup_load(b2, F_s + 16 * LD + kk, LD, ulong2(0, 0), true);
                simdgroup_multiply_accumulate(acc2, a, b2, acc2);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        S_s[xr * 4 + (tid & 3)] = ssq;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid < 32 && (tg_row + tid) < M) {
            sumsq[tg_row + tid] = S_s[tid * 4 + 0] + S_s[tid * 4 + 1]
                                + S_s[tid * 4 + 2] + S_s[tid * 4 + 3];
        }

        if (tg_row + 32 <= M) {
            device float* dst = mixes_raw + size_t(tg_row + sg * 8) * MIX;
            simdgroup_store(acc0, dst + 0, MIX);
            simdgroup_store(acc1, dst + 8, MIX);
            simdgroup_store(acc2, dst + 16, MIX);
        } else {
            simdgroup_store(acc0, X_s + sg * 8 * MIX + 0, MIX);
            simdgroup_store(acc1, X_s + sg * 8 * MIX + 8, MIX);
            simdgroup_store(acc2, X_s + sg * 8 * MIX + 16, MIX);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            uint n_elem = (M - tg_row) * MIX;
            device float* dst = mixes_raw + size_t(tg_row) * MIX;
            for (uint idx = tid; idx < n_elem; idx += 128) {
                dst[idx] = X_s[idx];
            }
        }
    """
    return mx.fast.metal_kernel(
        name="hc_front_wide_sg8x8",
        header="#include <metal_simdgroup_matrix>\n",
        input_names=["x_in", "fn", "meta"],
        output_names=["mixes_raw", "sumsq"],
        source=source,
        ensure_row_contiguous=True,
    )


_hc_front_wide_kernel = _make_hc_front_wide_kernel()


def _make_hc_front_wide_mma_kernel():
    """Prefill-width HC front using 128B-coalesced 2-stream tiles and
    two-term (hi + lo) simdgroup_matrix<T, 8, 8> -> float32 accumulators."""
    if mx.default_device() != mx.gpu or not mx.metal.is_available():
        return None

    source = """
        uint tid = thread_position_in_threadgroup.x;
        uint tg = threadgroup_position_in_grid.x;
        uint sg = tid >> 5;
        uint M = uint(meta[0]);
        uint tg_row = tg * 16;
        constexpr uint K = 4 * uint(D);
        constexpr uint MIX = 24;
        constexpr uint BD = 64;
        constexpr uint LD = 136;

        alignas(16) threadgroup T X_s[16 * LD];
        alignas(16) threadgroup T F_hi[MIX * LD];
        alignas(16) threadgroup T F_lo[MIX * LD];
        threadgroup float S_s[16 * 8];

        simdgroup_float8x8 acc0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        simdgroup_float8x8 acc1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        simdgroup_float8x8 acc2 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

        using T4 = vec<T, 4>;
        const uint xr = tid >> 3;
        const uint xc = (tid & 7) << 3;
        const uint r = tg_row + xr;
        const bool r_valid = r < M;
        const device T* x_ptr = x_in + size_t(r) * size_t(K) + xc;

        float ssq = 0.0f;
        const uint sg_m = sg >> 1;
        const uint sg_k = (sg & 1) * 64;

        uint f_step = 0;
        for (uint d0 = 0; d0 < uint(D); d0 += BD) {
            #pragma unroll
            for (uint half_s = 0; half_s < 2; ++half_s) {
                T4 a0 = T4(0), a1 = T4(0), b0 = T4(0), b1 = T4(0);
                if (r_valid) {
                    const device T4* p0 = (const device T4*)(
                        x_ptr + size_t(half_s * 2 + 0) * size_t(D) + d0);
                    const device T4* p1 = (const device T4*)(
                        x_ptr + size_t(half_s * 2 + 1) * size_t(D) + d0);
                    a0 = p0[0]; a1 = p0[1];
                    b0 = p1[0]; b1 = p1[1];
                    float4 fa0 = float4(a0), fa1 = float4(a1);
                    float4 fb0 = float4(b0), fb1 = float4(b1);
                    ssq += dot(fa0, fa0) + dot(fa1, fa1)
                         + dot(fb0, fb0) + dot(fb1, fb1);
                }
                *(threadgroup T4*)(X_s + xr * LD + xc + 0) = a0;
                *(threadgroup T4*)(X_s + xr * LD + xc + 4) = a1;
                *(threadgroup T4*)(X_s + xr * LD + 64 + xc + 0) = b0;
                *(threadgroup T4*)(X_s + xr * LD + 64 + xc + 4) = b1;

                const device T4* fbase_hi = (const device T4*)(
                    fn_pack + size_t(f_step) * (2 * MIX * 128));
                const device T4* fbase_lo = fbase_hi + (MIX * 32);
                #pragma unroll
                for (uint p = 0; p < 3; ++p) {
                    uint fr = p * 8 + (tid >> 4);
                    uint fc = (tid & 15) << 3;
                    const device T4* fhp = fbase_hi + (fr * 32 + (fc >> 2));
                    const device T4* flp = fbase_lo + (fr * 32 + (fc >> 2));
                    *(threadgroup T4*)(F_hi + fr * LD + fc) = fhp[0];
                    *(threadgroup T4*)(F_hi + fr * LD + fc + 4) = fhp[1];
                    *(threadgroup T4*)(F_lo + fr * LD + fc) = flp[0];
                    *(threadgroup T4*)(F_lo + fr * LD + fc + 4) = flp[1];
                }
                f_step += 1;
                threadgroup_barrier(mem_flags::mem_threadgroup);

                #pragma unroll
                for (uint kk = 0; kk < 64; kk += 8) {
                    simdgroup_matrix<T, 8, 8> ma, mb0, mb1, mb2;
                    simdgroup_load(ma, X_s + sg_m * 8 * LD + sg_k + kk, LD);
                    simdgroup_load(mb0, F_hi + 0 * LD + sg_k + kk, LD, ulong2(0, 0), true);
                    simdgroup_multiply_accumulate(acc0, ma, mb0, acc0);
                    simdgroup_load(mb1, F_hi + 8 * LD + sg_k + kk, LD, ulong2(0, 0), true);
                    simdgroup_multiply_accumulate(acc1, ma, mb1, acc1);
                    simdgroup_load(mb2, F_hi + 16 * LD + sg_k + kk, LD, ulong2(0, 0), true);
                    simdgroup_multiply_accumulate(acc2, ma, mb2, acc2);
                    simdgroup_load(mb0, F_lo + 0 * LD + sg_k + kk, LD, ulong2(0, 0), true);
                    simdgroup_multiply_accumulate(acc0, ma, mb0, acc0);
                    simdgroup_load(mb1, F_lo + 8 * LD + sg_k + kk, LD, ulong2(0, 0), true);
                    simdgroup_multiply_accumulate(acc1, ma, mb1, acc1);
                    simdgroup_load(mb2, F_lo + 16 * LD + sg_k + kk, LD, ulong2(0, 0), true);
                    simdgroup_multiply_accumulate(acc2, ma, mb2, acc2);
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
        }

        S_s[xr * 8 + (tid & 7)] = ssq;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid < 16 && (tg_row + tid) < M) {
            float st = 0.0f;
            for (int j = 0; j < 8; ++j) st += S_s[tid * 8 + j];
            sumsq[tg_row + tid] = st;
        }

        threadgroup float* red = (threadgroup float*)X_s;
        uint base_off = (sg & 1) * (16 * MIX) + sg_m * 8 * MIX;
        simdgroup_store(acc0, red + base_off + 0, MIX);
        simdgroup_store(acc1, red + base_off + 8, MIX);
        simdgroup_store(acc2, red + base_off + 16, MIX);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        uint n_elem = min(16u, M - tg_row) * MIX;
        device float* dst = mixes_raw + size_t(tg_row) * MIX;
        for (uint idx = tid; idx < n_elem; idx += 128) {
            dst[idx] = red[idx] + red[16 * MIX + idx];
        }
    """
    return mx.fast.metal_kernel(
        name="hc_front_wide_mma",
        header="#include <metal_simdgroup_matrix>\n",
        input_names=["x_in", "fn_pack", "meta"],
        output_names=["mixes_raw", "sumsq"],
        source=source,
        ensure_row_contiguous=True,
    )


def _make_hc_expand_lag_front_wide_kernel():
    """Fused prefill expand + lagged collapse + two-term front reduction in
    one pass over residual streams so h_out is written once and never re-read."""
    if mx.default_device() != mx.gpu or not mx.metal.is_available():
        return None

    source = """
        uint tid = thread_position_in_threadgroup.x;
        uint tg = threadgroup_position_in_grid.x;
        uint sg = tid >> 5;
        uint M = uint(meta[0]);
        uint tg_row = tg * 16;
        constexpr uint K = 4 * uint(D);
        constexpr uint MIX = 24;
        constexpr uint BD = 64;
        constexpr uint LD = 136;

        alignas(16) threadgroup T X_s[16 * LD];
        alignas(16) threadgroup T F_hi[MIX * LD];
        alignas(16) threadgroup T F_lo[MIX * LD];
        threadgroup float S_s[16 * 8];
        threadgroup float CS_s[16 * 8];

        simdgroup_float8x8 acc0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        simdgroup_float8x8 acc1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        simdgroup_float8x8 acc2 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

        using T4 = vec<T, 4>;
        const uint xr = tid >> 3;
        const uint xc = (tid & 7) << 3;
        const uint r = tg_row + xr;
        const bool r_valid = r < M;

        float p0 = 0.0f, p1 = 0.0f, p2 = 0.0f, p3 = 0.0f;
        float q0 = 0.0f, q1 = 0.0f, q2 = 0.0f, q3 = 0.0f;
        float c00 = 0.0f, c01 = 0.0f, c02 = 0.0f, c03 = 0.0f;
        float c10 = 0.0f, c11 = 0.0f, c12 = 0.0f, c13 = 0.0f;
        float c20 = 0.0f, c21 = 0.0f, c22 = 0.0f, c23 = 0.0f;
        float c30 = 0.0f, c31 = 0.0f, c32 = 0.0f, c33 = 0.0f;
        if (r_valid) {
            const uint pb = r * 4, cb = r * 16;
            p0 = post_in[pb + 0]; p1 = post_in[pb + 1];
            p2 = post_in[pb + 2]; p3 = post_in[pb + 3];
            q0 = pre_in[pb + 0];  q1 = pre_in[pb + 1];
            q2 = pre_in[pb + 2];  q3 = pre_in[pb + 3];
            c00 = comb_in[cb + 0];  c01 = comb_in[cb + 1];
            c02 = comb_in[cb + 2];  c03 = comb_in[cb + 3];
            c10 = comb_in[cb + 4];  c11 = comb_in[cb + 5];
            c12 = comb_in[cb + 6];  c13 = comb_in[cb + 7];
            c20 = comb_in[cb + 8];  c21 = comb_in[cb + 9];
            c22 = comb_in[cb + 10]; c23 = comb_in[cb + 11];
            c30 = comb_in[cb + 12]; c31 = comb_in[cb + 13];
            c32 = comb_in[cb + 14]; c33 = comb_in[cb + 15];
        }

        const device T* xs_ptr = x_sub + size_t(r) * size_t(D) + xc;
        const device T* rr_ptr = resid + size_t(r) * size_t(K) + xc;
        device T* ho_ptr = h_out + size_t(r) * size_t(K) + xc;
        device T* co_ptr = col_out + size_t(r) * size_t(D) + xc;

        float ssq = 0.0f;
        float cssq = 0.0f;
        const uint sg_m = sg >> 1;
        const uint sg_k = (sg & 1) * 64;

        uint f_step = 0;
        for (uint d0 = 0; d0 < uint(D); d0 += BD) {
            T4 h_s0_0 = T4(0), h_s0_1 = T4(0), h_s1_0 = T4(0), h_s1_1 = T4(0);
            T4 h_s2_0 = T4(0), h_s2_1 = T4(0), h_s3_0 = T4(0), h_s3_1 = T4(0);
            if (r_valid) {
                const device T4* xp = (const device T4*)(xs_ptr + d0);
                float4 xv0 = float4(xp[0]), xv1 = float4(xp[1]);
                const device T4* r0p = (const device T4*)(rr_ptr + 0 * size_t(D) + d0);
                const device T4* r1p = (const device T4*)(rr_ptr + 1 * size_t(D) + d0);
                const device T4* r2p = (const device T4*)(rr_ptr + 2 * size_t(D) + d0);
                const device T4* r3p = (const device T4*)(rr_ptr + 3 * size_t(D) + d0);
                float4 r00 = float4(r0p[0]), r01 = float4(r0p[1]);
                float4 r10 = float4(r1p[0]), r11 = float4(r1p[1]);
                float4 r20 = float4(r2p[0]), r21 = float4(r2p[1]);
                float4 r30 = float4(r3p[0]), r31 = float4(r3p[1]);

                float4 e00 = fma(float4(p0), xv0, fma(float4(c00), r00,
                             fma(float4(c10), r10, fma(float4(c20), r20, float4(c30) * r30))));
                float4 e01 = fma(float4(p0), xv1, fma(float4(c00), r01,
                             fma(float4(c10), r11, fma(float4(c20), r21, float4(c30) * r31))));
                float4 e10 = fma(float4(p1), xv0, fma(float4(c01), r00,
                             fma(float4(c11), r10, fma(float4(c21), r20, float4(c31) * r30))));
                float4 e11 = fma(float4(p1), xv1, fma(float4(c01), r01,
                             fma(float4(c11), r11, fma(float4(c21), r21, float4(c31) * r31))));
                float4 e20 = fma(float4(p2), xv0, fma(float4(c02), r00,
                             fma(float4(c12), r10, fma(float4(c22), r20, float4(c32) * r30))));
                float4 e21 = fma(float4(p2), xv1, fma(float4(c02), r01,
                             fma(float4(c12), r11, fma(float4(c22), r21, float4(c32) * r31))));
                float4 e30 = fma(float4(p3), xv0, fma(float4(c03), r00,
                             fma(float4(c13), r10, fma(float4(c23), r20, float4(c33) * r30))));
                float4 e31 = fma(float4(p3), xv1, fma(float4(c03), r01,
                             fma(float4(c13), r11, fma(float4(c23), r21, float4(c33) * r31))));

                h_s0_0 = T4(e00); h_s0_1 = T4(e01);
                h_s1_0 = T4(e10); h_s1_1 = T4(e11);
                h_s2_0 = T4(e20); h_s2_1 = T4(e21);
                h_s3_0 = T4(e30); h_s3_1 = T4(e31);

                device T4* h0p = (device T4*)(ho_ptr + 0 * size_t(D) + d0);
                device T4* h1p = (device T4*)(ho_ptr + 1 * size_t(D) + d0);
                device T4* h2p = (device T4*)(ho_ptr + 2 * size_t(D) + d0);
                device T4* h3p = (device T4*)(ho_ptr + 3 * size_t(D) + d0);
                h0p[0] = h_s0_0; h0p[1] = h_s0_1;
                h1p[0] = h_s1_0; h1p[1] = h_s1_1;
                h2p[0] = h_s2_0; h2p[1] = h_s2_1;
                h3p[0] = h_s3_0; h3p[1] = h_s3_1;

                float4 f00 = float4(h_s0_0), f01 = float4(h_s0_1);
                float4 f10 = float4(h_s1_0), f11 = float4(h_s1_1);
                float4 f20 = float4(h_s2_0), f21 = float4(h_s2_1);
                float4 f30 = float4(h_s3_0), f31 = float4(h_s3_1);

                ssq += dot(f00, f00) + dot(f01, f01) + dot(f10, f10) + dot(f11, f11)
                     + dot(f20, f20) + dot(f21, f21) + dot(f30, f30) + dot(f31, f31);

                float4 col0 = fma(float4(q0), f00, fma(float4(q1), f10,
                              fma(float4(q2), f20, float4(q3) * f30)));
                float4 col1 = fma(float4(q0), f01, fma(float4(q1), f11,
                              fma(float4(q2), f21, float4(q3) * f31)));
                cssq += dot(col0, col0) + dot(col1, col1);
                device T4* cp = (device T4*)(co_ptr + d0);
                cp[0] = T4(col0); cp[1] = T4(col1);
            }

            #pragma unroll
            for (uint half_s = 0; half_s < 2; ++half_s) {
                *(threadgroup T4*)(X_s + xr * LD + xc + 0) =
                    (half_s == 0) ? h_s0_0 : h_s2_0;
                *(threadgroup T4*)(X_s + xr * LD + xc + 4) =
                    (half_s == 0) ? h_s0_1 : h_s2_1;
                *(threadgroup T4*)(X_s + xr * LD + 64 + xc + 0) =
                    (half_s == 0) ? h_s1_0 : h_s3_0;
                *(threadgroup T4*)(X_s + xr * LD + 64 + xc + 4) =
                    (half_s == 0) ? h_s1_1 : h_s3_1;

                const device T4* fbase_hi = (const device T4*)(
                    fn_pack + size_t(f_step) * (2 * MIX * 128));
                const device T4* fbase_lo = fbase_hi + (MIX * 32);
                #pragma unroll
                for (uint p = 0; p < 3; ++p) {
                    uint fr = p * 8 + (tid >> 4);
                    uint fc = (tid & 15) << 3;
                    const device T4* fhp = fbase_hi + (fr * 32 + (fc >> 2));
                    const device T4* flp = fbase_lo + (fr * 32 + (fc >> 2));
                    *(threadgroup T4*)(F_hi + fr * LD + fc) = fhp[0];
                    *(threadgroup T4*)(F_hi + fr * LD + fc + 4) = fhp[1];
                    *(threadgroup T4*)(F_lo + fr * LD + fc) = flp[0];
                    *(threadgroup T4*)(F_lo + fr * LD + fc + 4) = flp[1];
                }
                f_step += 1;
                threadgroup_barrier(mem_flags::mem_threadgroup);

                #pragma unroll
                for (uint kk = 0; kk < 64; kk += 8) {
                    simdgroup_matrix<T, 8, 8> ma, mb0, mb1, mb2;
                    simdgroup_load(ma, X_s + sg_m * 8 * LD + sg_k + kk, LD);
                    simdgroup_load(mb0, F_hi + 0 * LD + sg_k + kk, LD, ulong2(0, 0), true);
                    simdgroup_multiply_accumulate(acc0, ma, mb0, acc0);
                    simdgroup_load(mb1, F_hi + 8 * LD + sg_k + kk, LD, ulong2(0, 0), true);
                    simdgroup_multiply_accumulate(acc1, ma, mb1, acc1);
                    simdgroup_load(mb2, F_hi + 16 * LD + sg_k + kk, LD, ulong2(0, 0), true);
                    simdgroup_multiply_accumulate(acc2, ma, mb2, acc2);
                    simdgroup_load(mb0, F_lo + 0 * LD + sg_k + kk, LD, ulong2(0, 0), true);
                    simdgroup_multiply_accumulate(acc0, ma, mb0, acc0);
                    simdgroup_load(mb1, F_lo + 8 * LD + sg_k + kk, LD, ulong2(0, 0), true);
                    simdgroup_multiply_accumulate(acc1, ma, mb1, acc1);
                    simdgroup_load(mb2, F_lo + 16 * LD + sg_k + kk, LD, ulong2(0, 0), true);
                    simdgroup_multiply_accumulate(acc2, ma, mb2, acc2);
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
        }

        S_s[xr * 8 + (tid & 7)] = ssq;
        CS_s[xr * 8 + (tid & 7)] = cssq;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid < 16 && (tg_row + tid) < M) {
            float st = 0.0f, ct = 0.0f;
            for (int j = 0; j < 8; ++j) {
                st += S_s[tid * 8 + j];
                ct += CS_s[tid * 8 + j];
            }
            sumsq[tg_row + tid] = st;
            col_ssq[tg_row + tid] = ct;
        }

        threadgroup float* red = (threadgroup float*)X_s;
        uint base_off = (sg & 1) * (16 * MIX) + sg_m * 8 * MIX;
        simdgroup_store(acc0, red + base_off + 0, MIX);
        simdgroup_store(acc1, red + base_off + 8, MIX);
        simdgroup_store(acc2, red + base_off + 16, MIX);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        uint n_elem = min(16u, M - tg_row) * MIX;
        device float* dst = mixes_raw + size_t(tg_row) * MIX;
        for (uint idx = tid; idx < n_elem; idx += 128) {
            dst[idx] = red[idx] + red[16 * MIX + idx];
        }
    """
    return mx.fast.metal_kernel(
        name="hc_expand_lag_front_wide",
        header="#include <metal_simdgroup_matrix>\n",
        input_names=["x_sub", "resid", "post_in", "comb_in", "pre_in", "fn_pack", "meta"],
        output_names=["h_out", "col_out", "mixes_raw", "sumsq", "col_ssq"],
        source=source,
        ensure_row_contiguous=True,
    )


def _make_hc_lag_epi_wide_kernel():
    """Sinkhorn on mixes_raw/sumsq plus RMSNorm scaling of col_in."""
    if mx.default_device() != mx.gpu or not mx.metal.is_available():
        return None

    source = """
        uint tid = thread_position_in_threadgroup.x;
        uint row = threadgroup_position_in_grid.x;
        uint lane = tid & 31;
        uint sg = tid >> 5;
        constexpr int MIX = 24;
        constexpr int BASE_OFF = 8;
        const float EPS = eps_buf[0];
        const float NEPS = eps_buf[1];

        if (sg == 0) {
            const device float* mix = mixes_raw + size_t(row) * MIX;
            device float* pre_out = pre + size_t(row) * 4;
            device float* post_out = post + size_t(row) * 4;
            device float* comb_out = comb + size_t(row) * 16;
            const float factor = metal::rsqrt(sumsq[row] / float(4 * D) + NEPS);
            const float pre_scale = scale[0] * factor;
            const float post_scale = scale[1] * factor;
            const float comb_scale = scale[2] * factor;
            const float active = (lane < 4) ? 1.0f : 0.0f;
            const uint llane = metal::min(lane, 3u);
            float pre_z = mix[llane] * pre_scale + base[llane];
            float post_z = mix[4 + llane] * post_scale + base[4 + llane];
            if (lane < 4) {
                pre_out[lane] = 1.0f / (1.0f + metal::fast::exp(-pre_z)) + EPS;
                post_out[lane] = 2.0f / (1.0f + metal::fast::exp(-post_z));
            }
            float4 v = (*(const device float4*)(mix + BASE_OFF + llane * 4) * comb_scale
                      + *(const device float4*)(base + BASE_OFF + llane * 4)) * active;
            float row_max = metal::max(metal::max(v.x, v.y), metal::max(v.z, v.w));
            float4 e = metal::fast::exp(v - row_max) * active;
            float4 r = e * (1.0f / (e.x + e.y + e.z + e.w + EPS)) + EPS * active;
            r *= 1.0f / (float4(simd_sum(r.x), simd_sum(r.y), simd_sum(r.z), simd_sum(r.w)) + EPS);
            for (int it = 1; it < ITERS; ++it) {
                r *= (1.0f / (r.x + r.y + r.z + r.w + EPS)) * active;
                r *= 1.0f / (float4(simd_sum(r.x), simd_sum(r.y), simd_sum(r.z), simd_sum(r.w)) + EPS);
            }
            if (lane < 4) {
                *(device float4*)(comb_out + lane * 4) = r;
            }
        }
        using T4 = vec<T, 4>;
        using W4 = vec<W, 4>;
        const float inv = metal::rsqrt(col_ssq[row] / float(D) + NEPS);
        const device T4* c4 = (const device T4*)(col_in + size_t(row) * uint(D));
        const device W4* w4 = (const device W4*)w;
        device T4* o4 = (device T4*)(x_out + size_t(row) * uint(D));
        for (uint d4 = tid; d4 < uint(D) / 4; d4 += 256) {
            o4[d4] = T4(float4(c4[d4]) * inv * float4(w4[d4]));
        }
    """
    return mx.fast.metal_kernel(
        name="hc_lag_epi_wide",
        input_names=[
            "col_in", "col_ssq", "mixes_raw", "sumsq",
            "scale", "base", "w", "eps_buf",
        ],
        output_names=["x_out", "pre", "post", "comb"],
        source=source,
        ensure_row_contiguous=True,
    )


_hc_front_wide_mma_kernel = _make_hc_front_wide_mma_kernel()
_hc_expand_lag_front_wide_kernel = _make_hc_expand_lag_front_wide_kernel()
_hc_lag_epi_wide_kernel = _make_hc_lag_epi_wide_kernel()
_WIDE_MMA_PROBE: dict = {}
_WIDE_META_M: dict = {}
_WIDE_EPS_BUF: dict = {}


def _wide_meta_m(m: int) -> mx.array:
    arr = _WIDE_META_M.get(m)
    if arr is None:
        arr = mx.array([m], dtype=mx.int32)
        if len(_WIDE_META_M) < 256:
            _WIDE_META_M[m] = arr
    return arr


def _wide_eps_buf(hc_eps: float, norm_eps: float) -> mx.array:
    key = (hc_eps, norm_eps)
    arr = _WIDE_EPS_BUF.get(key)
    if arr is None:
        arr = mx.array([hc_eps, norm_eps], dtype=mx.float32)
        if len(_WIDE_EPS_BUF) < 32:
            _WIDE_EPS_BUF[key] = arr
    return arr


def _wide_mma_ok(dtype) -> bool:
    """True when simdgroup_matrix<T, 8, 8> -> float32 compiles and matches
    reference on this Metal GPU for ``dtype``."""
    if (
        not _HC_WIDE_FUSED_ENABLED
        or dtype not in (mx.float16, mx.bfloat16)
        or mx.default_device() != mx.gpu
        or not mx.metal.is_available()
    ):
        return False
    ok = _WIDE_MMA_PROBE.get(dtype)
    if ok is not None:
        return ok
    try:
        k = _kern("_hc_front_wide_mma_kernel")
        if k is None:
            ok = False
        else:
            x = mx.ones((1, 16, 4, 64), dtype=dtype)
            fn_hi = mx.ones((2, 1, 24, 128), dtype=dtype)
            fn_lo = mx.full((2, 1, 24, 128), 0.25, dtype=dtype)
            fn_p = mx.concatenate([fn_hi, fn_lo], axis=1)
            meta = mx.array([16], dtype=mx.int32)
            mixes, ssq = k(
                inputs=[x, fn_p, meta],
                template=[("T", dtype), ("D", 64)],
                grid=(128, 1, 1),
                threadgroup=(128, 1, 1),
                output_shapes=[(1, 16, 24), (1, 16, 1)],
                output_dtypes=[mx.float32, mx.float32],
            )
            from gmlx.eval_guard import guard

            guard.eval(mixes, ssq, site="hc-wide-mma-probe", owner="scratch")
            ok = (
                abs(float(mixes[0, 0, 0].item()) - 320.0) < 1e-2
                and abs(float(ssq[0, 0, 0].item()) - 256.0) < 1e-2
            )
    except Exception:  # noqa: BLE001 - GPU without bfloat16 simdgroup MMA
        ok = False
    _WIDE_MMA_PROBE[dtype] = ok
    return ok


def _fn_packed_wide(hc, dtype) -> mx.array:
    """``hc.fn`` split into hi + residual lo in ``dtype`` and packed as
    [2 * (D // 64), 2, 24, 128] for two-term wide MMA loads. Cached on the
    module outside training."""
    fn = hc.fn
    D = fn.shape[1] // 4
    hit = getattr(hc, "_fn_wide_pack", None)
    if not hc.training and hit is not None and hit[0] is fn and hit[1] == dtype:
        return hit[2]
    fn_hi = fn.astype(dtype)
    fn_lo = (fn - fn_hi.astype(mx.float32)).astype(dtype)

    def _pack(a):
        return (
            a.reshape(24, 2, 2, D // 64, 64)
            .transpose(3, 1, 0, 2, 4)
            .reshape(2 * (D // 64), 24, 128)
        )

    packed = mx.contiguous(mx.stack([_pack(fn_hi), _pack(fn_lo)], axis=1))
    if not hc.training:
        mx.eval(packed)
        hc._fn_wide_pack = (fn, dtype, packed)
    return packed


class HyperConnection(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.hc_mult = config.hc_mult
        self.sinkhorn_iters = config.hc_sinkhorn_iters
        self.hc_eps = config.hc_eps
        self.norm_eps = config.rms_norm_eps

        mix = (2 + self.hc_mult) * self.hc_mult
        self.fn = mx.zeros((mix, self.hc_mult * config.hidden_size), dtype=mx.float32)
        self.base = mx.zeros((mix,), dtype=mx.float32)
        self.scale = mx.ones((3,), dtype=mx.float32)
        self._m1_ok = None

    def m1_fused_ok(self, x):
        """True when the 3-kernel M=1 route applies to this call."""
        ok = self._m1_ok
        if ok is None:
            # static conditions only; training is re-checked per call
            ok = (
                _HC_M1_ENABLED
                and self.hc_mult == 4
                and (_KQ_HC or _kern("_hc_front_reduce_kernel") is not None)
                and (
                (_KQ_HC and _KQ_HC_LAG)
                or _kern("_hc_sinkhorn_collapse_lag_kernel") is not None
            )
                and mx.default_device() == mx.gpu
                and (self.fn.shape[1] // self.hc_mult) % 1024 == 0
            )
            self._m1_ok = ok
        return (ok and not self.training
                and x.shape[0] * x.shape[1] <= _HC_M1_MAX_ROWS)

    def wide_fused_ok(self, x):
        """True when a step wider than the M=1 route takes the GEMM front
        plus the lag-collapse and expand kernels."""
        if self._m1_ok is None:
            self.m1_fused_ok(x)
        return (
            self._m1_ok
            and not self.training
            and (
                (_KQ_HC and _KQ_HC_LAG)
                or _kern("_hc_sinkhorn_collapse_lag_kernel") is not None
            )
            and x.shape[0] * x.shape[1] > _HC_M1_MAX_ROWS
        )

    def front_wide(self, x):
        """The front at prefill width: fused BF16/FP16->f32 GEMM + sumsq in
        one pass over ``x`` on Metal, or eager f32 matmul + norm fallback."""
        B, L, H, D = x.shape
        M = B * L
        if (
            _HC_WIDE_FUSED_ENABLED
            and not self.training
            and M > 16
            and H == 4
            and D > 0
            and (H * D) % 32 == 0
            and x.dtype in (mx.float16, mx.bfloat16)
            and self.fn.dtype == mx.float32
            and self.fn.shape == (24, 4 * D)
            and mx.default_device() == mx.gpu
            and mx.metal.is_available()
        ):
            if (
                M <= _HC_FRONT_WIDE_MMA_MAX_ROWS
                and D % 64 == 0
                and _wide_mma_ok(x.dtype)
            ):
                k = _kern("_hc_front_wide_mma_kernel")
                if k is not None:
                    n_tg = (M + 15) // 16
                    meta = _wide_meta_m(M)
                    fn_pack = _fn_packed_wide(self, x.dtype)
                    return k(
                        inputs=[x, fn_pack, meta],
                        template=[("T", x.dtype), ("D", D)],
                        grid=(n_tg * 128, 1, 1),
                        threadgroup=(128, 1, 1),
                        output_shapes=[(B, L, (2 + H) * H), (B, L, 1)],
                        output_dtypes=[mx.float32, mx.float32],
                    )
            k = _kern("_hc_front_wide_kernel")
            if k is not None:
                n_tg = (M + 31) // 32
                meta = _wide_meta_m(M)
                mixes, ssq = k(
                    inputs=[x, self.fn, meta],
                    template=[("T", x.dtype), ("HC", H), ("D", D)],
                    grid=(n_tg * 128, 1, 1),
                    threadgroup=(128, 1, 1),
                    output_shapes=[(B, L, (2 + H) * H), (B, L, 1)],
                    output_dtypes=[mx.float32, mx.float32],
                )
                return mixes, ssq
        y = x.astype(mx.float32).flatten(-2)
        ssq = mx.square(mx.linalg.norm(y, axis=-1, keepdims=True))
        if y.shape[-2] <= 16:
            # A decode batch or a verify block: the rows at float32, as
            # the per-row kernel runs each one alone.
            return mix_matmul(y, self.fn), ssq
        return y @ fn_transposed(self), ssq

    def fused_lag_expand_wide(self, carry, norm_weight, pre_in):
        """Prefill-width lagged front consuming the previous expand ``carry``
        = (x_sub, residual, post, comb) in one pass over residual streams.
        Returns (h, (normed_collapsed, pre, post, comb))."""
        x_sub, resid, post_in, comb_in = carry
        B, L, H, D = resid.shape
        M = B * L
        if (
            _HC_WIDE_FUSED_ENABLED
            and not self.training
            and M > 16
            and H == 4
            and D > 0
            and D % 64 == 0
            and x_sub.shape == (B, L, D)
            and post_in.shape == (B, L, H)
            and comb_in.shape == (B, L, H, H)
            and pre_in.shape == (B, L, H)
            and norm_weight.shape == (D,)
            and self.fn.shape == (24, 4 * D)
            and self.scale.shape == (3,)
            and self.base.shape == (24,)
            and x_sub.dtype == resid.dtype
            and norm_weight.dtype in (mx.float16, mx.bfloat16, mx.float32)
            and self.fn.dtype == mx.float32
            and post_in.dtype == mx.float32
            and comb_in.dtype == mx.float32
            and pre_in.dtype == mx.float32
            and self.scale.dtype == mx.float32
            and self.base.dtype == mx.float32
            and _wide_mma_ok(x_sub.dtype)
        ):
            k_main = _kern("_hc_expand_lag_front_wide_kernel")
            k_epi = _kern("_hc_lag_epi_wide_kernel")
            if k_main is not None and k_epi is not None:
                n_tg = (M + 15) // 16
                meta = _wide_meta_m(M)
                fn_pack = _fn_packed_wide(self, x_sub.dtype)
                h, col, mixes, ssq, cssq = k_main(
                    inputs=[x_sub, resid, post_in, comb_in, pre_in, fn_pack, meta],
                    template=[("T", x_sub.dtype), ("D", D)],
                    grid=(n_tg * 128, 1, 1),
                    threadgroup=(128, 1, 1),
                    output_shapes=[
                        (B, L, H, D), (B, L, D), (B, L, 24), (B, L, 1), (B, L, 1),
                    ],
                    output_dtypes=[
                        x_sub.dtype, x_sub.dtype, mx.float32, mx.float32, mx.float32,
                    ],
                )
                eps_buf = _wide_eps_buf(self.hc_eps, self.norm_eps)
                x, pre, post, comb = k_epi(
                    inputs=[
                        col, cssq, mixes, ssq, self.scale, self.base,
                        norm_weight, eps_buf,
                    ],
                    template=[
                        ("T", x_sub.dtype),
                        ("W", norm_weight.dtype),
                        ("D", D),
                        ("ITERS", self.sinkhorn_iters),
                    ],
                    grid=(M * 256, 1, 1),
                    threadgroup=(256, 1, 1),
                    output_shapes=[
                        (B, L, D), (B, L, H), (B, L, H), (B, L, H, H),
                    ],
                    output_dtypes=[
                        x_sub.dtype, mx.float32, mx.float32, mx.float32,
                    ],
                )
                return h, (x, pre, post, comb)
        if (
            self.training
            or mx.default_device() != mx.gpu
            or not mx.metal.is_available()
            or M == 0
            or H != 4
            or D <= 0
            or D > 8192
            or D % 8 != 0
            or x_sub.shape != (B, L, D)
            or post_in.shape != (B, L, H)
            or comb_in.shape != (B, L, H, H)
            or pre_in.shape != (B, L, H)
            or norm_weight.shape != (D,)
            or self.fn.shape != (24, 4 * D)
            or self.scale.shape != (3,)
            or self.base.shape != (24,)
            or x_sub.dtype not in (mx.float16, mx.bfloat16)
            or x_sub.dtype != resid.dtype
            or norm_weight.dtype != x_sub.dtype
            or self.fn.dtype != mx.float32
            or post_in.dtype != mx.float32
            or comb_in.dtype != mx.float32
            or pre_in.dtype != mx.float32
            or self.scale.dtype != mx.float32
            or self.base.dtype != mx.float32
        ):
            h = hc_expand(x_sub, resid, post_in, comb_in)
            y = h.astype(mx.float32)
            z = mx.fast.rms_norm(y.flatten(-2), None, self.norm_eps)
            mixes = z @ fn_transposed(self)
            pre, post, comb = _hc_split_sinkhorn_ops(
                mixes, self.scale, self.base, self.hc_mult,
                self.sinkhorn_iters, self.hc_eps,
            )
            collapsed = (pre_in[..., None] * y).sum(axis=2).astype(h.dtype)
            x = mx.fast.rms_norm(collapsed, norm_weight, self.norm_eps)
            return h, (x, pre, post, comb)
        h = hc_expand_m1(x_sub, resid, post_in, comb_in)
        mixes_raw, ssq = self.front_wide(h)
        return h, self.lag_collapse_m1(h, mixes_raw, ssq, norm_weight, pre_in)

    def _collapse_m1(self, x, mixes_raw, ssq, norm_weight):
        B, L, H, D = x.shape
        if _KQ_HC:
            return _kq.hc_sinkhorn_collapse(
                x, mixes_raw, ssq, self.scale, self.base, norm_weight,
                iters=self.sinkhorn_iters, hc_eps=self.hc_eps,
                norm_eps=self.norm_eps)
        return _kern("_hc_sinkhorn_collapse_m1_kernel")(
            inputs=[x, mixes_raw, ssq, self.scale, self.base, norm_weight],
            template=[
                ("T", x.dtype),
                ("U", x.dtype),
                ("HC", H),
                ("ITERS", self.sinkhorn_iters),
                ("D", D),
                ("EPS_INT", round(self.hc_eps / 1e-9)),
                ("NEPS_INT", round(self.norm_eps / 1e-9)),
            ],
            grid=(B * L * 256, 1, 1),
            threadgroup=(256, 1, 1),
            output_shapes=[(B, L, D), (B, L, H), (B, L, H, H)],
            output_dtypes=[x.dtype, mx.float32, mx.float32],
        )

    def front_m1(self, x):
        """One dispatch: raw mix dots and the stream sum of squares of
        ``x``. Returns (mixes_raw, sumsq)."""
        B, L, H, D = x.shape
        if _KQ_HC:
            return _kq.hc_front_reduce(x, self.fn)
        mix = (2 + H) * H
        return _kern("_hc_front_reduce_kernel")(
            inputs=[x, self.fn],
            template=[("T", x.dtype), ("HC", H), ("D", D)],
            grid=(B * L * (mix + 1) * 256, 1, 1),
            threadgroup=(256, 1, 1),
            output_shapes=[(B, L, mix), (B, L, 1)],
            output_dtypes=[mx.float32, mx.float32],
        )

    def front_expand_m1(self, carry):
        """One dispatch: the pending expand ``carry`` = (x_sub, residual,
        post, comb) materialized as h, plus h's front reduction. Returns
        (h, mixes_raw, sumsq); h is bit-identical to hc_expand_m1."""
        x_sub, resid, post, comb = carry
        if _KQ_HC:
            return _kq.hc_front_expand_reduce(x_sub, resid, post, comb, self.fn)
        B, L, D = x_sub.shape
        H = resid.shape[2]
        mix = (2 + H) * H
        return _kern("_hc_front_expand_reduce_kernel")(
            inputs=[x_sub, resid, post, comb, self.fn],
            template=[("T", x_sub.dtype), ("HC", H), ("D", D)],
            grid=(B * L * (mix + 1) * 256, 1, 1),
            threadgroup=(256, 1, 1),
            output_shapes=[(B, L, H, D), (B, L, mix), (B, L, 1)],
            output_dtypes=[x_sub.dtype, mx.float32, mx.float32],
        )

    def lag_collapse_m1(self, x, mixes_raw, ssq, norm_weight, pre_in):
        """Sinkhorn on this sublayer's mixes, collapse with the previous
        sublayer's ``pre_in`` (the V4.1 lag), sublayer RMSNorm folded in.
        Returns (normed_collapsed, pre, post, comb)."""
        B, L, H, D = x.shape
        if _KQ_HC and _KQ_HC_LAG:
            return _kq.hc_sinkhorn_collapse_lag(
                x, mixes_raw, ssq, self.scale, self.base, norm_weight, pre_in,
                iters=self.sinkhorn_iters, hc_eps=self.hc_eps,
                norm_eps=self.norm_eps)
        return _kern("_hc_sinkhorn_collapse_lag_kernel")(
            inputs=[x, mixes_raw, ssq, self.scale, self.base, norm_weight,
                    pre_in],
            template=[
                ("T", x.dtype),
                ("U", x.dtype),
                ("HC", H),
                ("ITERS", self.sinkhorn_iters),
                ("D", D),
                ("EPS_INT", round(self.hc_eps / 1e-9)),
                ("NEPS_INT", round(self.norm_eps / 1e-9)),
            ],
            grid=(B * L * 256, 1, 1),
            threadgroup=(256, 1, 1),
            output_shapes=[(B, L, D), (B, L, H), (B, L, H), (B, L, H, H)],
            output_dtypes=[x.dtype, mx.float32, mx.float32, mx.float32],
        )

    def fused_lag_expand(self, carry, norm_weight, pre_in):
        """Step-2 lagged front: consume the previous cycle's pending expand
        ``carry`` = (x_sub, residual, post, comb) and collapse with ``pre_in``.
        Returns (h, (normed_collapsed, pre, post, comb))."""
        if _KQ_HC and _KQ_HC_LAG_CYCLE and _hc_fused_lag_cycle():
            x_sub, resid, post, comb = carry
            h, x, pre_o, post_o, comb_o = _kq.hc_front_expand_collapse_lag(
                x_sub, resid, post, comb, self.fn, self.scale, self.base,
                norm_weight, pre_in, iters=self.sinkhorn_iters,
                hc_eps=self.hc_eps, norm_eps=self.norm_eps)
            return h, (x, pre_o, post_o, comb_o)
        h, mixes_raw, ssq = self.front_expand_m1(carry)
        return h, self.lag_collapse_m1(h, mixes_raw, ssq, norm_weight, pre_in)

    def fused_m1(self, x, norm_weight):
        """Two-dispatch M=1 front: front_reduce then sinkhorn+collapse with
        the sublayer RMSNorm (weight ``norm_weight``) folded into the output.
        Returns (normed_collapsed, post, comb); matches __call__ + RMSNorm to
        rounding (fp reduction order differs)."""
        mixes_raw, ssq = self.front_m1(x)
        return self._collapse_m1(x, mixes_raw, ssq, norm_weight)

    def fused_m1_expand(self, carry, norm_weight):
        """Step-2 front: consume the previous cycle's pending expand
        (x_sub, residual, post, comb) inside the front reduction, one
        dispatch for expand+cast+rms+mix GEMV. Returns (h, front) where h
        is the materialized expanded stream and front is (normed_collapsed,
        post, comb) for this cycle. Bit-identical to
        hc_expand_m1 followed by fused_m1."""
        if _KQ_HC and _KQ_HC_CYCLE and _hc_fused_cycle():
            # One dispatch for the expand, the front reduction and the
            # collapse: the last threadgroup of each row to publish
            # its mix dot runs the sinkhorn and the collapse.
            # Bit-identical to the pair below, and slower than it, so
            # only GMLX_HC_FUSED_CYCLE=1 takes it.
            x_sub, resid, post, comb = carry
            h, x, post_o, comb_o = _kq.hc_front_expand_collapse(
                x_sub, resid, post, comb, self.fn, self.scale,
                self.base, norm_weight, iters=self.sinkhorn_iters,
                hc_eps=self.hc_eps, norm_eps=self.norm_eps)
            return h, (x, post_o, comb_o)
        h, mixes_raw, ssq = self.front_expand_m1(carry)
        return h, self._collapse_m1(h, mixes_raw, ssq, norm_weight)

    def __call__(self, x: mx.array):
        # fn is frozen; materialize its transpose once instead of adding a
        # Transpose node per layer per step (underscored: not a parameter).
        fn_t = fn_transposed(self)

        use_ops = (
            self.training
            or mx.default_device() != mx.gpu
            # The fused kernel's float4 row loads and pre_shared[0..3] /
            # x_row0..3 unrolls assume 4 streams; _hc_ops is generic.
            or self.hc_mult != 4
            or not mx.metal.is_available()
        )
        if not use_ops:
            return _hc_kernel(
                x,
                fn_t,
                self.scale,
                self.base,
                self.hc_mult,
                self.sinkhorn_iters,
                self.hc_eps,
                self.norm_eps,
            )

        y = x.astype(mx.float32)
        z = mx.fast.rms_norm(y.flatten(-2), None, self.norm_eps)
        mixes = z @ fn_t
        return _hc_ops(
            x,
            y,
            mixes,
            self.scale,
            self.base,
            self.hc_mult,
            self.sinkhorn_iters,
            self.hc_eps,
        )


@mx.compile
def _hc_expand_op(x, residual, post, comb):
    # The stream mix is hc multiply-adds a row, unrolled: as a matmul it
    # runs at TF32 on an M5, 1e-3 off the float32 mix the kernels run.
    r = residual.astype(mx.float32)
    y = post[..., None] * x[:, :, None, :].astype(mx.float32)
    for j in range(comb.shape[-2]):
        y = y + comb[..., j, :, None] * r[:, :, j:j + 1, :]
    return y.astype(x.dtype)


def hc_expand(x, residual, post, comb):
    return _hc_expand_op(x, residual, post, comb)



# --- fused M=1 decode route ------------------------------------------------
# At B*L == 1 the HC glue is dispatch-latency bound: the eager front
# (f32 cast -> rms_norm -> mix GEMV) plus the sinkhorn+collapse kernel,
# the sublayer RMSNorm, and the compiled expand cost ~7 dispatches per
# cycle. The route below folds the cycle into 3 deterministic kernels:
#   front_reduce:      raw mix GEMV + stream sum-of-squares, one dispatch
#                      (rms_norm(y) @ fn.T == (y @ fn.T) * rsqrt(mean(y^2)
#                      + eps) because the norm is weightless, so the scalar
#                      factor is deferred to the collapse kernel's scales)
#   sinkhorn_collapse_m1: existing kernel + deferred rms factor + the
#                      sublayer RMSNorm folded into the output pass
#   expand_m1:         post/comb expand as one elementwise kernel
# Gated by GMLX_HC_M1_FUSED (default on) and GMLX_HC_M1_MAX_ROWS (default
# 8: decode steps and MTP verify blocks); wider steps or another device
# use the original path. fp reduction order differs from the eager front, so
# outputs match to rounding, not bit-exactly.

_HC_M1_ENABLED = os.environ.get("GMLX_HC_M1_FUSED", "1") != "0"
# Widest step (rows = batch x tokens) that takes the fused route. The
# kernels are one threadgroup per row and read fn in full per row, which
# suits a decode step or an MTP verify block, not a prefill chunk.
_HC_M1_MAX_ROWS = int(os.environ.get("GMLX_HC_M1_MAX_ROWS", "8"))


def _make_hc_front_reduce_kernel():
    if mx.default_device() != mx.gpu or not mx.metal.is_available():
        return None

    source = """
        uint tid  = thread_position_in_threadgroup.x;
        uint tg   = threadgroup_position_in_grid.x;
        uint lane = tid % 32;
        uint sg   = tid / 32;

        constexpr int MIX  = (2 + HC) * HC;
        constexpr int KTOT = HC * D;

        uint row = tg / (MIX + 1);
        uint m   = tg % (MIX + 1);

        const device T* xr = (const device T*)x_in + row * KTOT;
        using T4 = vec<T, 4>;
        const device T4* x4 = (const device T4*)xr;

        float acc = 0.0f;
        if (m < (uint)MIX) {
            const device float4* f4 = (const device float4*)(fn + m * KTOT);
            for (uint k = tid; k < (uint)(KTOT / 4); k += 256) {
                float4 xv = float4(x4[k]);
                float4 fv = f4[k];
                acc = fma(xv.x, fv.x, acc);
                acc = fma(xv.y, fv.y, acc);
                acc = fma(xv.z, fv.z, acc);
                acc = fma(xv.w, fv.w, acc);
            }
        } else {
            for (uint k = tid; k < (uint)(KTOT / 4); k += 256) {
                float4 xv = float4(x4[k]);
                acc = fma(xv.x, xv.x, acc);
                acc = fma(xv.y, xv.y, acc);
                acc = fma(xv.z, xv.z, acc);
                acc = fma(xv.w, xv.w, acc);
            }
        }

        threadgroup float partial[8];
        acc = simd_sum(acc);
        if (lane == 0) partial[sg] = acc;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg == 0) {
            float v = (lane < 8) ? partial[lane] : 0.0f;
            v = simd_sum(v);
            if (lane == 0) {
                if (m < (uint)MIX) mixes_raw[row * MIX + m] = v;
                else               sumsq[row] = v;
            }
        }
    """
    return mx.fast.metal_kernel(
        name="hc_front_reduce",
        input_names=["x_in", "fn"],
        output_names=["mixes_raw", "sumsq"],
        source=source,
        ensure_row_contiguous=True,
    )


def _make_hc_sinkhorn_collapse_m1_kernel():
    """The stock sinkhorn+collapse kernel with two extensions for the fused
    M=1 route: the deferred rms factor multiplies the three mix scales, and
    the collapse result is RMSNorm-ed (weight ``w``) before the single
    rounding to the output dtype."""
    if mx.default_device() != mx.gpu or not mx.metal.is_available():
        return None

    source = """
        uint tid  = thread_position_in_threadgroup.x;
        uint row  = threadgroup_position_in_grid.x;
        uint lane = tid % 32;
        uint sg   = tid / 32;

        constexpr int MIX      = (2 + HC) * HC;
        constexpr int BASE_OFF = 2 * HC;
        constexpr float EPS  = EPS_INT * 1e-9;
        constexpr float NEPS = NEPS_INT * 1e-9;

        const device float* mix      = (const device float*)mixes_raw
                                       + row * MIX;
        device float*       post_out = (device float*)post + row * HC;
        device float*       comb_out = (device float*)comb + row * HC * HC;

        const float factor = metal::rsqrt(
            sumsq[row] / (float)(HC * D) + NEPS);

        threadgroup float pre_shared[HC];
        threadgroup float ssq_shared[8];
        threadgroup float inv_shared[1];

        if (sg == 0) {
            const float pre_scale  = scale[0] * factor;
            const float post_scale = scale[1] * factor;
            const float comb_scale = scale[2] * factor;

            const float active = (lane < (uint)HC) ? 1.0f : 0.0f;
            const uint  llane  = metal::min(lane, (uint)(HC - 1));

            float pre_z  = mix[llane]      * pre_scale  + base[llane];
            float post_z = mix[HC + llane] * post_scale + base[HC + llane];
            float pre_v  = 1.0f / (1.0f + metal::fast::exp(-pre_z)) + EPS;
            float post_v = 2.0f / (1.0f + metal::fast::exp(-post_z));

            if (lane < (uint)HC) {
                pre_shared[lane] = pre_v;
                post_out[lane]   = post_v;
            }

            float4 v = (*(const device float4*)(mix  + BASE_OFF + llane * HC)
                            * comb_scale
                      + *(const device float4*)(base + BASE_OFF + llane * HC))
                     * active;

            float row_max = metal::max(metal::max(v.x, v.y),
                                       metal::max(v.z, v.w));
            float4 e = metal::fast::exp(v - row_max) * active;
            float4 r = e * (1.0f / (e.x + e.y + e.z + e.w + EPS))
                     + EPS * active;

            float4 col_inv = 1.0f / (float4(
                simd_sum(r.x), simd_sum(r.y),
                simd_sum(r.z), simd_sum(r.w)
            ) + EPS);
            r *= col_inv;

            for (int iter = 1; iter < ITERS; ++iter) {
                r *= (1.0f / (r.x + r.y + r.z + r.w + EPS)) * active;
                col_inv = 1.0f / (float4(
                    simd_sum(r.x), simd_sum(r.y),
                    simd_sum(r.z), simd_sum(r.w)
                ) + EPS);
                r *= col_inv;
            }

            if (lane < (uint)HC) {
                *(device float4*)(comb_out + lane * HC) = r;
            }
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);

        const float p0 = pre_shared[0];
        const float p1 = pre_shared[1];
        const float p2 = pre_shared[2];
        const float p3 = pre_shared[3];

        const device T* x_row  = (const device T*)x_in + row * (HC * D);
        device U*       out_row = (device U*)collapsed + row * D;

        using T4 = vec<T, 4>;
        using U4 = vec<U, 4>;
        const device T4* x_row0 = (const device T4*)(x_row + 0*D);
        const device T4* x_row1 = (const device T4*)(x_row + 1*D);
        const device T4* x_row2 = (const device T4*)(x_row + 2*D);
        const device T4* x_row3 = (const device T4*)(x_row + 3*D);
        device U4*       out4   = (device U4*)out_row;

        constexpr uint D4 = (uint)D / 4;
        constexpr uint CHUNKS = (D4 + 255) / 256;

        float4 vals[CHUNKS];
        float ssq = 0.0f;
        for (uint c = 0; c < CHUNKS; ++c) {
            uint d4 = c * 256 + tid;
            float4 result = float4(0.0f);
            if (d4 < D4) {
                float4 x0 = float4(x_row0[d4]);
                float4 x1 = float4(x_row1[d4]);
                float4 x2 = float4(x_row2[d4]);
                float4 x3 = float4(x_row3[d4]);
                result = fma(float4(p0), x0,
                         fma(float4(p1), x1,
                         fma(float4(p2), x2, float4(p3) * x3)));
                ssq += result.x * result.x + result.y * result.y
                     + result.z * result.z + result.w * result.w;
            }
            vals[c] = result;
        }

        ssq = simd_sum(ssq);
        if (lane == 0) ssq_shared[sg] = ssq;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg == 0) {
            float v = (lane < 8) ? ssq_shared[lane] : 0.0f;
            v = simd_sum(v);
            if (lane == 0) {
                inv_shared[0] = metal::rsqrt(v / (float)D + NEPS);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const float inv = inv_shared[0];

        for (uint c = 0; c < CHUNKS; ++c) {
            uint d4 = c * 256 + tid;
            if (d4 < D4) {
                uint d = d4 * 4;
                float4 wv = float4((float)w[d],     (float)w[d + 1],
                                   (float)w[d + 2], (float)w[d + 3]);
                out4[d4] = U4(vals[c] * inv * wv);
            }
        }
    """
    return mx.fast.metal_kernel(
        name="hc_sinkhorn_collapse_m1",
        input_names=["x_in", "mixes_raw", "sumsq", "scale", "base", "w"],
        output_names=["collapsed", "post", "comb"],
        source=source,
        ensure_row_contiguous=True,
    )


def _make_hc_sinkhorn_collapse_lag_kernel():
    """The M=1 sinkhorn+collapse kernel for a lagged collapse (V4.1): the
    sinkhorn emits this sublayer's pre as an output and the collapse
    weights come from ``pre_in``, the previous sublayer's pre."""
    if mx.default_device() != mx.gpu or not mx.metal.is_available():
        return None

    source = """
        uint tid  = thread_position_in_threadgroup.x;
        uint row  = threadgroup_position_in_grid.x;
        uint lane = tid % 32;
        uint sg   = tid / 32;

        constexpr int MIX      = (2 + HC) * HC;
        constexpr int BASE_OFF = 2 * HC;
        constexpr float EPS  = EPS_INT * 1e-9;
        constexpr float NEPS = NEPS_INT * 1e-9;

        const device float* mix      = (const device float*)mixes_raw
                                       + row * MIX;
        device float*       pre_out  = (device float*)pre + row * HC;
        device float*       post_out = (device float*)post + row * HC;
        device float*       comb_out = (device float*)comb + row * HC * HC;

        const float factor = metal::rsqrt(
            sumsq[row] / (float)(HC * D) + NEPS);

        threadgroup float ssq_shared[8];
        threadgroup float inv_shared[1];

        if (sg == 0) {
            const float pre_scale  = scale[0] * factor;
            const float post_scale = scale[1] * factor;
            const float comb_scale = scale[2] * factor;

            const float active = (lane < (uint)HC) ? 1.0f : 0.0f;
            const uint  llane  = metal::min(lane, (uint)(HC - 1));

            float pre_z  = mix[llane]      * pre_scale  + base[llane];
            float post_z = mix[HC + llane] * post_scale + base[HC + llane];
            float pre_v  = 1.0f / (1.0f + metal::fast::exp(-pre_z)) + EPS;
            float post_v = 2.0f / (1.0f + metal::fast::exp(-post_z));

            if (lane < (uint)HC) {
                pre_out[lane]  = pre_v;
                post_out[lane] = post_v;
            }

            float4 v = (*(const device float4*)(mix  + BASE_OFF + llane * HC)
                            * comb_scale
                      + *(const device float4*)(base + BASE_OFF + llane * HC))
                     * active;

            float row_max = metal::max(metal::max(v.x, v.y),
                                       metal::max(v.z, v.w));
            float4 e = metal::fast::exp(v - row_max) * active;
            float4 r = e * (1.0f / (e.x + e.y + e.z + e.w + EPS))
                     + EPS * active;

            float4 col_inv = 1.0f / (float4(
                simd_sum(r.x), simd_sum(r.y),
                simd_sum(r.z), simd_sum(r.w)
            ) + EPS);
            r *= col_inv;

            for (int iter = 1; iter < ITERS; ++iter) {
                r *= (1.0f / (r.x + r.y + r.z + r.w + EPS)) * active;
                col_inv = 1.0f / (float4(
                    simd_sum(r.x), simd_sum(r.y),
                    simd_sum(r.z), simd_sum(r.w)
                ) + EPS);
                r *= col_inv;
            }

            if (lane < (uint)HC) {
                *(device float4*)(comb_out + lane * HC) = r;
            }
        }

        // pre_in is indexed directly: at qL=1 it is small enough that
        // metal_kernel binds it in the constant address space.
        const uint pb = row * HC;
        const float p0 = pre_in[pb + 0];
        const float p1 = pre_in[pb + 1];
        const float p2 = pre_in[pb + 2];
        const float p3 = pre_in[pb + 3];

        const device T* x_row  = (const device T*)x_in + row * (HC * D);
        device U*       out_row = (device U*)collapsed + row * D;

        using T4 = vec<T, 4>;
        using U4 = vec<U, 4>;
        const device T4* x_row0 = (const device T4*)(x_row + 0*D);
        const device T4* x_row1 = (const device T4*)(x_row + 1*D);
        const device T4* x_row2 = (const device T4*)(x_row + 2*D);
        const device T4* x_row3 = (const device T4*)(x_row + 3*D);
        device U4*       out4   = (device U4*)out_row;

        constexpr uint D4 = (uint)D / 4;
        constexpr uint CHUNKS = (D4 + 255) / 256;

        float4 vals[CHUNKS];
        float ssq = 0.0f;
        for (uint c = 0; c < CHUNKS; ++c) {
            uint d4 = c * 256 + tid;
            float4 result = float4(0.0f);
            if (d4 < D4) {
                float4 x0 = float4(x_row0[d4]);
                float4 x1 = float4(x_row1[d4]);
                float4 x2 = float4(x_row2[d4]);
                float4 x3 = float4(x_row3[d4]);
                result = fma(float4(p0), x0,
                         fma(float4(p1), x1,
                         fma(float4(p2), x2, float4(p3) * x3)));
                ssq += result.x * result.x + result.y * result.y
                     + result.z * result.z + result.w * result.w;
            }
            vals[c] = result;
        }

        ssq = simd_sum(ssq);
        if (lane == 0) ssq_shared[sg] = ssq;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg == 0) {
            float v = (lane < 8) ? ssq_shared[lane] : 0.0f;
            v = simd_sum(v);
            if (lane == 0) {
                inv_shared[0] = metal::rsqrt(v / (float)D + NEPS);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const float inv = inv_shared[0];

        for (uint c = 0; c < CHUNKS; ++c) {
            uint d4 = c * 256 + tid;
            if (d4 < D4) {
                uint d = d4 * 4;
                float4 wv = float4((float)w[d],     (float)w[d + 1],
                                   (float)w[d + 2], (float)w[d + 3]);
                out4[d4] = U4(vals[c] * inv * wv);
            }
        }
    """
    return mx.fast.metal_kernel(
        name="hc_sinkhorn_collapse_lag",
        input_names=["x_in", "mixes_raw", "sumsq", "scale", "base", "w",
                     "pre_in"],
        output_names=["collapsed", "pre", "post", "comb"],
        source=source,
        ensure_row_contiguous=True,
    )


def _make_hc_front_expand_reduce_kernel():
    """Step-2 fusion: the previous cycle's expand computed inline ahead of
    the front reduction, one dispatch for both. Every threadgroup recomputes
    the expand for the chunks its dot needs (identical fp order to the
    expand_m1 kernel, rounded to T before use, so h and the mixes are
    bit-identical to the unmerged pair); the sumsq threadgroup also writes
    h out for the residual chain and captures."""
    if mx.default_device() != mx.gpu or not mx.metal.is_available():
        return None

    source = """
        uint tid  = thread_position_in_threadgroup.x;
        uint tg   = threadgroup_position_in_grid.x;
        uint lane = tid % 32;
        uint sg   = tid / 32;

        constexpr int MIX  = (2 + HC) * HC;
        constexpr int KTOT = HC * D;
        constexpr uint D4q = (uint)D / 4;

        uint row = tg / (MIX + 1);
        uint m   = tg % (MIX + 1);

        const device T* xs = (const device T*)x_sub + row * D;
        const device T* rr = (const device T*)resid + row * KTOT;
        device T* hout = (device T*)h_out + row * KTOT;

        const uint pb = row * 4, cb = row * 16;

        using T4 = vec<T, 4>;
        const device T4* xs4 = (const device T4*)xs;
        const device T4* rr4 = (const device T4*)rr;
        device T4* h4 = (device T4*)hout;
        const device float4* f4 = (const device float4*)(fn + m * KTOT);

        float acc = 0.0f;
        for (uint i = 0; i < (uint)HC; ++i) {
            const float pi = post[pb + i];
            const float c0 = comb[cb + 0 * 4 + i];
            const float c1 = comb[cb + 1 * 4 + i];
            const float c2 = comb[cb + 2 * 4 + i];
            const float c3 = comb[cb + 3 * 4 + i];
            for (uint d4 = tid; d4 < D4q; d4 += 256) {
                uint k = i * D4q + d4;
                float4 xv = float4(xs4[d4]);
                float4 r0 = float4(rr4[0 * D4q + d4]);
                float4 r1 = float4(rr4[1 * D4q + d4]);
                float4 r2 = float4(rr4[2 * D4q + d4]);
                float4 r3 = float4(rr4[3 * D4q + d4]);
                float4 e = fma(float4(pi), xv,
                           fma(float4(c0), r0, fma(float4(c1), r1,
                           fma(float4(c2), r2, float4(c3) * r3))));
                T4 hv = T4(e);
                float4 hf = float4(hv);
                if (m < (uint)MIX) {
                    float4 fv = f4[k];
                    acc = fma(hf.x, fv.x, acc);
                    acc = fma(hf.y, fv.y, acc);
                    acc = fma(hf.z, fv.z, acc);
                    acc = fma(hf.w, fv.w, acc);
                } else {
                    h4[k] = hv;
                    acc = fma(hf.x, hf.x, acc);
                    acc = fma(hf.y, hf.y, acc);
                    acc = fma(hf.z, hf.z, acc);
                    acc = fma(hf.w, hf.w, acc);
                }
            }
        }

        threadgroup float partial[8];
        acc = simd_sum(acc);
        if (lane == 0) partial[sg] = acc;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg == 0) {
            float v = (lane < 8) ? partial[lane] : 0.0f;
            v = simd_sum(v);
            if (lane == 0) {
                if (m < (uint)MIX) mixes_raw[row * MIX + m] = v;
                else               sumsq[row] = v;
            }
        }
    """
    return mx.fast.metal_kernel(
        name="hc_front_expand_reduce",
        input_names=["x_sub", "resid", "post", "comb", "fn"],
        output_names=["h_out", "mixes_raw", "sumsq"],
        source=source,
        ensure_row_contiguous=True,
    )


def _make_hc_expand_m1_kernel():
    if mx.default_device() != mx.gpu or not mx.metal.is_available():
        return None

    source = """
        uint tid = thread_position_in_threadgroup.x;
        uint tg  = threadgroup_position_in_grid.x;
        uint row = tg / NTG;
        uint sub = tg % NTG;

        const device T* xr = (const device T*)x_in + row * D;
        const device T* rr = (const device T*)resid + row * 4 * D;
        device T* orow = (device T*)out + row * 4 * D;

        const uint pb = row * 4, cb = row * 16;
        float p0 = post[pb + 0], p1 = post[pb + 1];
        float p2 = post[pb + 2], p3 = post[pb + 3];
        // comb is [j][i]; expand applies comb^T: sum_j comb[j][i] * res[j]
        float c00 = comb[cb + 0],  c01 = comb[cb + 1];
        float c02 = comb[cb + 2],  c03 = comb[cb + 3];
        float c10 = comb[cb + 4],  c11 = comb[cb + 5];
        float c12 = comb[cb + 6],  c13 = comb[cb + 7];
        float c20 = comb[cb + 8],  c21 = comb[cb + 9];
        float c22 = comb[cb + 10], c23 = comb[cb + 11];
        float c30 = comb[cb + 12], c31 = comb[cb + 13];
        float c32 = comb[cb + 14], c33 = comb[cb + 15];

        constexpr uint SPAN = D / NTG;
        uint d0 = sub * SPAN;
        using T4 = vec<T, 4>;
        const device T4* x4  = (const device T4*)(xr + d0);
        const device T4* r04 = (const device T4*)(rr + 0*D + d0);
        const device T4* r14 = (const device T4*)(rr + 1*D + d0);
        const device T4* r24 = (const device T4*)(rr + 2*D + d0);
        const device T4* r34 = (const device T4*)(rr + 3*D + d0);
        device T4* o04 = (device T4*)(orow + 0*D + d0);
        device T4* o14 = (device T4*)(orow + 1*D + d0);
        device T4* o24 = (device T4*)(orow + 2*D + d0);
        device T4* o34 = (device T4*)(orow + 3*D + d0);
        for (uint k = tid; k < SPAN / 4; k += 256) {
            float4 xv = float4(x4[k]);
            float4 r0 = float4(r04[k]), r1 = float4(r14[k]);
            float4 r2 = float4(r24[k]), r3 = float4(r34[k]);
            o04[k] = T4(fma(float4(p0), xv,
                  fma(float4(c00), r0, fma(float4(c10), r1,
                  fma(float4(c20), r2, float4(c30) * r3)))));
            o14[k] = T4(fma(float4(p1), xv,
                  fma(float4(c01), r0, fma(float4(c11), r1,
                  fma(float4(c21), r2, float4(c31) * r3)))));
            o24[k] = T4(fma(float4(p2), xv,
                  fma(float4(c02), r0, fma(float4(c12), r1,
                  fma(float4(c22), r2, float4(c32) * r3)))));
            o34[k] = T4(fma(float4(p3), xv,
                  fma(float4(c03), r0, fma(float4(c13), r1,
                  fma(float4(c23), r2, float4(c33) * r3)))));
        }
    """
    return mx.fast.metal_kernel(
        name="hc_expand_m1",
        input_names=["x_in", "resid", "post", "comb"],
        output_names=["out"],
        source=source,
        ensure_row_contiguous=True,
    )


_hc_front_reduce_kernel = _make_hc_front_reduce_kernel()
_hc_front_expand_reduce_kernel = _make_hc_front_expand_reduce_kernel()
_hc_sinkhorn_collapse_m1_kernel = _make_hc_sinkhorn_collapse_m1_kernel()
_hc_sinkhorn_collapse_lag_kernel = _make_hc_sinkhorn_collapse_lag_kernel()
_hc_expand_m1_kernel = _make_hc_expand_m1_kernel()


def hc_expand_m1(x, residual, post, comb):
    if _KQ_HC:
        return _kq.hc_expand(x, residual, post, comb)
    B, L, D = x.shape
    H = residual.shape[2]
    return _kern("_hc_expand_m1_kernel")(
        inputs=[x, residual, post, comb],
        template=[("T", x.dtype), ("D", D), ("NTG", 2)],
        grid=(B * L * 2 * 256, 1, 1),
        threadgroup=(256, 1, 1),
        output_shapes=[(B, L, H, D)],
        output_dtypes=[x.dtype],
    )[0]




def _make_hc_expand_collapse_kernel():
    """Fused expand + rmsnorm + mixes + sinkhorn + collapse.

    One dispatch replaces the hc_expand between a block's attention output
    and its ffn HyperConnection plus that HyperConnection's whole front.
    The expanded h is recomputed on the fly for the collapse pass (a
    device barrier makes the h_out writes visible in-threadgroup), and the
    norm/dot math consumes the T-rounded h so the numerics match the
    unfused expand -> collapse chain exactly.
    """
    if mx.default_device() != mx.gpu or not mx.metal.is_available():
        return None

    source = """
        uint tid  = thread_position_in_threadgroup.x;
        uint row  = threadgroup_position_in_grid.x;
        uint lane = tid % 32;
        uint sg   = tid / 32;

        constexpr int MIX      = (2 + HC) * HC;
        constexpr int BASE_OFF = 2 * HC;
        constexpr int KD       = HC * D;
        constexpr float EPS  = EPS_INT * 1e-9;
        constexpr float NEPS = NEPS_INT * 1e-9;

        device float* post_out = (device float*)post2 + row * HC;
        device float* comb_out = (device float*)comb2 + row * HC * HC;

        threadgroup float pre_shared[HC];
        threadgroup float mix_sh[MIX];
        threadgroup float red_sh[8][MIX];
        threadgroup float ssq_sh[8];

        // ================================================================
        // PHASE 0: expand + rmsnorm + mixes in one pass over the row.
        //   h_i[d] = post_i * x[d] + sum_j comb[j][i] * r_j[d], written
        //   T-rounded; the rounded value feeds ssq and the MIX dots so
        //   the math matches the unfused expand -> collapse chain.
        // ================================================================
        {
            const device T*      xr = (const device T*)x_in + row * D;
            const device T*      rr = (const device T*)residual + row * KD;
            device T*            hr = (device T*)h_out + row * KD;
            const device float4* fr = (const device float4*)fn_t;

            // post_in / comb_in are indexed directly: at qL=1 they are
            // small enough that metal_kernel binds them in the constant
            // address space, where a device-pointer alias fails to compile.
            const uint pbase = row * HC;
            const uint cbase = row * HC * HC;
            const float p0 = post_in[pbase + 0];
            const float p1 = post_in[pbase + 1];
            const float p2 = post_in[pbase + 2];
            const float p3 = post_in[pbase + 3];

            float acc[MIX] = {0.0f};
            float ssq = 0.0f;
            for (uint d = tid; d < (uint)D; d += 256) {
                const float xd = (float)xr[d];
                const float r0 = (float)rr[0 * D + d];
                const float r1 = (float)rr[1 * D + d];
                const float r2 = (float)rr[2 * D + d];
                const float r3 = (float)rr[3 * D + d];
                #pragma clang loop unroll(full)
                for (int i = 0; i < HC; ++i) {
                    float y = (i == 0 ? p0 : i == 1 ? p1 : i == 2 ? p2 : p3)
                              * xd;
                    y = metal::fma(comb_in[cbase + 0 * HC + i], r0, y);
                    y = metal::fma(comb_in[cbase + 1 * HC + i], r1, y);
                    y = metal::fma(comb_in[cbase + 2 * HC + i], r2, y);
                    y = metal::fma(comb_in[cbase + 3 * HC + i], r3, y);
                    const T yt = (T)y;
                    hr[i * D + d] = yt;
                    const float yr = (float)yt;
                    ssq = metal::fma(yr, yr, ssq);
                    const device float4* f4 = fr + (i * D + d) * (MIX / 4);
                    #pragma clang loop unroll(full)
                    for (int j = 0; j < MIX / 4; ++j) {
                        float4 f = f4[j];
                        acc[4*j+0] = metal::fma(yr, f.x, acc[4*j+0]);
                        acc[4*j+1] = metal::fma(yr, f.y, acc[4*j+1]);
                        acc[4*j+2] = metal::fma(yr, f.z, acc[4*j+2]);
                        acc[4*j+3] = metal::fma(yr, f.w, acc[4*j+3]);
                    }
                }
            }
            ssq = simd_sum(ssq);
            #pragma clang loop unroll(full)
            for (int j = 0; j < MIX; ++j) {
                acc[j] = simd_sum(acc[j]);
            }
            if (lane == 0) {
                ssq_sh[sg] = ssq;
                for (int j = 0; j < MIX; ++j) {
                    red_sh[sg][j] = acc[j];
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup
                                | mem_flags::mem_device);
            if (sg == 0) {
                float s = (lane < 8) ? ssq_sh[lane] : 0.0f;
                s = simd_sum(s);
                float rrms = metal::precise::rsqrt(s / (float)KD + NEPS);
                if (lane < (uint)MIX) {
                    float tot = 0.0f;
                    for (int g = 0; g < 8; ++g) {
                        tot += red_sh[g][lane];
                    }
                    mix_sh[lane] = tot * rrms;
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        // ================================================================
        // PHASE 1: Branchless sinkhorn on simd group 0 (see the collapse
        // kernel above for the masking scheme).
        // ================================================================
        if (sg == 0) {
            const float pre_scale  = scale[0];
            const float post_scale = scale[1];
            const float comb_scale = scale[2];

            const float active = (lane < (uint)HC) ? 1.0f : 0.0f;
            const uint  llane  = metal::min(lane, (uint)(HC - 1));

            float pre_z  = mix_sh[llane]      * pre_scale  + base[llane];
            float post_z = mix_sh[HC + llane] * post_scale + base[HC + llane];
            float pre_v  = 1.0f / (1.0f + metal::fast::exp(-pre_z)) + EPS;
            float post_v = 2.0f / (1.0f + metal::fast::exp(-post_z));

            if (lane < (uint)HC) {
                pre_shared[lane] = pre_v;
                post_out[lane]   = post_v;
            }

            float4 m = float4(mix_sh[BASE_OFF + llane * HC + 0],
                              mix_sh[BASE_OFF + llane * HC + 1],
                              mix_sh[BASE_OFF + llane * HC + 2],
                              mix_sh[BASE_OFF + llane * HC + 3]);
            float4 v = (m * comb_scale
                      + *(const device float4*)(base + BASE_OFF + llane * HC))
                     * active;

            float row_max = metal::max(metal::max(v.x, v.y),
                                       metal::max(v.z, v.w));
            float4 e = metal::fast::exp(v - row_max) * active;
            float4 r = e * (1.0f / (e.x + e.y + e.z + e.w + EPS))
                     + EPS * active;

            float4 col_inv = 1.0f / (float4(
                simd_sum(r.x), simd_sum(r.y),
                simd_sum(r.z), simd_sum(r.w)
            ) + EPS);
            r *= col_inv;

            for (int iter = 1; iter < ITERS; ++iter) {
                r *= (1.0f / (r.x + r.y + r.z + r.w + EPS)) * active;
                col_inv = 1.0f / (float4(
                    simd_sum(r.x), simd_sum(r.y),
                    simd_sum(r.z), simd_sum(r.w)
                ) + EPS);
                r *= col_inv;
            }

            if (lane < (uint)HC) {
                *(device float4*)(comb_out + lane * HC) = r;
            }
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);

        // ================================================================
        // PHASE 2: Collapse from the T-rounded h written in phase 0.
        // ================================================================
        const float q0 = pre_shared[0];
        const float q1 = pre_shared[1];
        const float q2 = pre_shared[2];
        const float q3 = pre_shared[3];

        const device T* h_row  = (const device T*)h_out + row * KD;
        device U*       out_row = (device U*)collapsed + row * D;

        using T4 = vec<T, 4>;
        using U4 = vec<U, 4>;
        const device T4* h_row0 = (const device T4*)(h_row + 0*D);
        const device T4* h_row1 = (const device T4*)(h_row + 1*D);
        const device T4* h_row2 = (const device T4*)(h_row + 2*D);
        const device T4* h_row3 = (const device T4*)(h_row + 3*D);
        device U4*       out4   = (device U4*)out_row;

        constexpr uint D4 = (uint)D / 4;

        for (uint d4 = tid; d4 < D4; d4 += 256) {
            float4 h0 = float4(h_row0[d4]);
            float4 h1 = float4(h_row1[d4]);
            float4 h2 = float4(h_row2[d4]);
            float4 h3 = float4(h_row3[d4]);

            float4 result = fma(float4(q0), h0,
                            fma(float4(q1), h1,
                            fma(float4(q2), h2, float4(q3) * h3)));

            out4[d4] = U4(result);
        }

        #if (D % 4) != 0
        for (uint d = D4 * 4 + tid; d < (uint)D; d += 256) {
            float val = q0*(float)h_row[0*D+d] + q1*(float)h_row[1*D+d]
                      + q2*(float)h_row[2*D+d] + q3*(float)h_row[3*D+d];
            out_row[d] = (U)val;
        }
        #endif
    """

    return mx.fast.metal_kernel(
        name="hc_expand_norm_mix_sinkhorn_collapse",
        input_names=[
            "x_in", "residual", "post_in", "comb_in", "fn_t", "scale", "base"
        ],
        output_names=["h_out", "collapsed", "post2", "comb2"],
        source=source,
        ensure_row_contiguous=True,
    )


_hc_expand_collapse_kernel = _make_hc_expand_collapse_kernel()


def hc_expand_collapse(hc, x, residual, post, comb):
    """hc_expand(x, residual, post, comb) followed by hc(h), fused into
    one dispatch on the GPU kernel path; returns (h, collapsed, post2,
    comb2). Falls back to the eager pair off-GPU or at hc_mult != 4."""
    use_ops = (
        hc.training
        or mx.default_device() != mx.gpu
        or hc.hc_mult != 4
        or not mx.metal.is_available()
    )
    if use_ops:
        h = hc_expand(x, residual, post, comb)
        collapsed, post2, comb2 = hc(h)
        return h, collapsed, post2, comb2

    fn_t = fn_transposed(hc)

    B, L, H, D = residual.shape
    return _kern("_hc_expand_collapse_kernel")(
        inputs=[x, residual, post, comb, fn_t, hc.scale, hc.base],
        template=[
            ("T", x.dtype),
            ("U", x.dtype),
            ("HC", hc.hc_mult),
            ("ITERS", hc.sinkhorn_iters),
            ("D", D),
            ("EPS_INT", round(hc.hc_eps / 1e-9)),
            ("NEPS_INT", round(hc.norm_eps / 1e-9)),
        ],
        grid=(B * L * 256, 1, 1),
        threadgroup=(256, 1, 1),
        output_shapes=[
            (B, L, H, D),
            (B, L, D),
            (B, L, hc.hc_mult),
            (B, L, hc.hc_mult, hc.hc_mult),
        ],
        output_dtypes=[x.dtype, x.dtype, mx.float32, mx.float32],
    )


_KQ_SKINNY = {"ok": None}


def _kq_skinny_available() -> bool:
    ok = _KQ_SKINNY["ok"]
    if ok is None:
        try:
            import mlx_kquant as kq

            ok = (
                mx.metal.is_available()
                and hasattr(kq, "skinny_matmul")
                and os.environ.get("GMLX_KQ_SKINNY", "1") != "0"
            )
        except Exception:  # noqa: BLE001 - optional dependency
            ok = False
        _KQ_SKINNY["ok"] = ok
    return ok


def mix_matmul(z, fn, training: bool = False):
    """``z @ fn.T`` for a float32 mix ``fn``, at float32 wherever a step's
    rows are few. MLX runs one row as a float32 GEMV and two or more as a
    GEMM, at TF32 on an M5, so a decode batch's row would mix its streams
    other than it does alone. The skinny kernel accumulates in float32 at
    any row count up to 16 a sequence, and one row keeps the GEMV. It has
    no backward, so a training step takes the matmul."""
    rows = z.size // z.shape[-1]
    if (
        rows >= 2
        and (rows <= 16 or z.shape[-2] <= 16)
        and not training
        and z.shape[-1] % 4 == 0
        and mx.default_device() == mx.gpu
        and _kq_skinny_available()
    ):
        import mlx_kquant as kq

        if rows <= 16:
            return kq.skinny_matmul(
                z.reshape(1, rows, z.shape[-1]), fn
            ).reshape(*z.shape[:-1], fn.shape[0])
        return kq.skinny_matmul(z, fn)
    return z @ fn.T


class HyperHead(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.hc_mult = config.hc_mult
        self.norm_eps = config.rms_norm_eps
        self.hc_eps = config.hc_eps
        self.fn = mx.zeros(
            (self.hc_mult, self.hc_mult * config.hidden_size), dtype=mx.float32
        )
        self.base = mx.zeros((self.hc_mult,), dtype=mx.float32)
        self.scale = mx.ones((1,), dtype=mx.float32)

    def __call__(self, x: mx.array):
        y = x.astype(mx.float32)
        z = mx.fast.rms_norm(y.flatten(-2), None, self.norm_eps)
        mixes = mix_matmul(z, self.fn, self.training)
        pre = mx.sigmoid(mixes * self.scale + self.base) + self.hc_eps
        return (pre[..., None] * y).sum(axis=2).astype(x.dtype)
