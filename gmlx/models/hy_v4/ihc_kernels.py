# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Asher Feldman
# Portions copyright (c) 2026 Apple Inc. (mlx-lm PR 1192 hyper-connection
# kernels, MIT), by way of gmlx.models.deepseek_v4.hyper_connection.
"""Fused Metal kernels for the HY4 iHC cycle.

Two dispatches replace the ops path's eight. ``front_collapse`` reads the
[hc, D] stream row once for the mix dots and the sum of squares together
(rms_norm commutes with the mix matmul, so the rms factor scales the dots
at the end), then collapses the streams and folds the sublayer RMSNorm
into a single rounding. ``expand`` writes the streams back.

The kernels are not bit-identical to the ops path: the reduction order
differs and the fused norm rounds once where the ops path rounds twice.
Both differences move the result toward the fp32 reference, which
``tests/models/test_hy_v4_ihc_kernels.py`` asserts.

A kernel that gives each row one threadgroup runs a decode step's single
row on one GPU core. Up to ``_STAGED_MAX_ROWS`` rows take the staged form
instead, two dispatches that each spread the row over many threadgroups.
The first sums the mix dots and the ten Gram terms of the four streams;
the second collapses the streams and norms the result, its sum of squares
taken from the Gram terms and the pre gates. Its sums associate in another
order, so it parts from the one-dispatch form by a rounding here and there;
``GMLX_HY4_IHC_STAGED=0`` restores the one-dispatch form. The staged expand
can also norm the sublayer output it adds, with mx.fast.rms_norm's bits
(``expand_front_collapse``'s ``y_norm``).

The mix matrix has 2*hc rows here against deepseek_v4's (2+hc)*hc, so the
mlx-kquant ports of that family do not apply: they fix the row count at 24
and reaching them needs a zero-padded mix matrix, whose extra resident
bytes and extra reads cost more than the ports' lower per-call overhead
returns.
"""

import os
import struct

import mlx.core as mx

_HC_ENABLED = os.environ.get("GMLX_HY4_IHC_KERNEL", "1") != "0"


def _front_collapse_source(fused: bool) -> str:
    """The front-collapse body. ``fused`` reads each stream value as the
    expand of the sublayer before (``resid + post_prev * y``, rounded to
    the stream dtype as ``ihc_expand`` rounds it) and writes it out, so
    one dispatch does that expand and this collapse."""
    source = _FRONT_COLLAPSE
    if not fused:
        return (source.replace("@HEAD@", "").replace("@Y4@", "")
                .replace("@LOAD1@", "float xv = (float)xr[i];")
                .replace("@X0@", "float4(x_row0[d4])")
                .replace("@X1@", "float4(x_row1[d4])")
                .replace("@X2@", "float4(x_row2[d4])")
                .replace("@X3@", "float4(x_row3[d4])")
                .replace("@STORE@", ""))
    head = """
        const device T* yr = (const device T*)y_in + row * D;
        device T* hr = (device T*)h_out + row * KD;
        const float q0 = post_prev[row * HC + 0];
        const float q1 = post_prev[row * HC + 1];
        const float q2 = post_prev[row * HC + 2];
        const float q3 = post_prev[row * HC + 3];
        const float qs[4] = {q0, q1, q2, q3};
    """
    load1 = """uint si = i / (uint)D;
                float xv = (float)T(metal::fma(
                    qs[si], (float)yr[i - si * (uint)D], (float)xr[i]));"""
    x = ("float4(T4(fma(float4(q{0}), float4(y4[d4]), "
         "float4(x_row{0}[d4]))))")
    store = """
                ((device T4*)(hr + 0*D))[d4] = T4(x0);
                ((device T4*)(hr + 1*D))[d4] = T4(x1);
                ((device T4*)(hr + 2*D))[d4] = T4(x2);
                ((device T4*)(hr + 3*D))[d4] = T4(x3);"""
    return (source.replace("@HEAD@", head).replace("@LOAD1@", load1)
            .replace("@Y4@", "const device T4* y4 = (const device T4*)yr;")
            .replace("@X0@", x.format(0)).replace("@X1@", x.format(1))
            .replace("@X2@", x.format(2)).replace("@X3@", x.format(3))
            .replace("@STORE@", store))


_FRONT_COLLAPSE = """
        uint tid  = thread_position_in_threadgroup.x;
        uint row  = threadgroup_position_in_grid.x;
        uint lane = tid % 32;
        uint sg   = tid / 32;

        constexpr int MIX = 2 * HC;
        constexpr int KD  = HC * D;
        constexpr float EPS  = EPS_INT * 1e-9;
        constexpr float NEPS = NEPS_INT * 1e-9;
        constexpr float MAG  = MAG_INT * 1e-6;

        device float* post_out = (device float*)post + row * HC;
        @HEAD@

        threadgroup float pre_sh[HC];
        threadgroup float mix_sh[MIX];
        threadgroup float red_sh[8][MIX];
        threadgroup float ssq_sh[8];
        threadgroup float inv_sh[1];

        // Mix dots and the row sum of squares in one pass: mixes =
        // rms_norm(y) @ fn_t = rrms * (y @ fn_t).
        {
            const device T* xr = (const device T*)x_in + row * KD;
            const device float4* fr = (const device float4*)fn_t;

            float acc[MIX] = {0.0f};
            float ssq = 0.0f;
            for (uint i = tid; i < (uint)KD; i += 256) {
                @LOAD1@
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

        if (sg == 0 && lane < (uint)HC) {
            float pre_z  = mix_sh[lane]      * scale[0] + base[lane];
            float post_z = mix_sh[HC + lane] * scale[1] + base[HC + lane];
            pre_sh[lane] = 1.0f / (1.0f + metal::precise::exp(-pre_z)) + EPS;
            post_out[lane] =
                MAG / (1.0f + metal::precise::exp(-post_z)) + EPS;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const float p0 = pre_sh[0];
        const float p1 = pre_sh[1];
        const float p2 = pre_sh[2];
        const float p3 = pre_sh[3];

        const device T* x_row = (const device T*)x_in + row * KD;
        device U* out_row = (device U*)collapsed + row * D;

        using T4 = vec<T, 4>;
        using U4 = vec<U, 4>;
        const device T4* x_row0 = (const device T4*)(x_row + 0*D);
        const device T4* x_row1 = (const device T4*)(x_row + 1*D);
        const device T4* x_row2 = (const device T4*)(x_row + 2*D);
        const device T4* x_row3 = (const device T4*)(x_row + 3*D);
        device U4* out4 = (device U4*)out_row;
        @Y4@

        constexpr uint D4 = (uint)D / 4;
        constexpr uint CHUNKS = (D4 + 255) / 256;

        // The collapsed row stays in registers between the two passes the
        // sublayer norm needs, so the second pass costs no reload.
        float4 vals[CHUNKS];
        float ssq = 0.0f;
        for (uint c = 0; c < CHUNKS; ++c) {
            uint d4 = c * 256 + tid;
            float4 result = float4(0.0f);
            if (d4 < D4) {
                float4 x0 = @X0@;
                float4 x1 = @X1@;
                float4 x2 = @X2@;
                float4 x3 = @X3@;@STORE@
                result = fma(float4(p0), x0,
                         fma(float4(p1), x1,
                         fma(float4(p2), x2, float4(p3) * x3)));
                ssq += result.x * result.x + result.y * result.y
                     + result.z * result.z + result.w * result.w;
            }
            vals[c] = result;
        }

        ssq = simd_sum(ssq);
        if (lane == 0) ssq_sh[sg] = ssq;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg == 0) {
            float v = (lane < 8) ? ssq_sh[lane] : 0.0f;
            v = simd_sum(v);
            if (lane == 0) {
                inv_sh[0] = metal::precise::rsqrt(v / (float)D + NEPS);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const float inv = inv_sh[0];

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


def _make_front_collapse_kernel():
    if mx.default_device() != mx.gpu or not mx.metal.is_available():
        return None
    return mx.fast.metal_kernel(
        name="ihc_front_collapse",
        input_names=["x_in", "fn_t", "scale", "base", "w"],
        output_names=["collapsed", "post"],
        source=_front_collapse_source(False),
        ensure_row_contiguous=True,
    )


def _make_expand_front_collapse_kernel():
    if mx.default_device() != mx.gpu or not mx.metal.is_available():
        return None
    return mx.fast.metal_kernel(
        name="ihc_expand_front_collapse",
        input_names=["y_in", "x_in", "post_prev", "fn_t", "scale", "base",
                     "w"],
        output_names=["h_out", "collapsed", "post"],
        source=_front_collapse_source(True),
        ensure_row_contiguous=True,
    )


def _make_expand_kernel():
    if mx.default_device() != mx.gpu or not mx.metal.is_available():
        return None

    source = """
        uint tid = thread_position_in_threadgroup.x;
        uint tg  = threadgroup_position_in_grid.x;
        uint row = tg / NTG;
        uint sub = tg % NTG;

        const device T* xr = (const device T*)x_in + row * D;
        const device T* rr = (const device T*)resid + row * HC * D;
        device T* orow = (device T*)out + row * HC * D;

        const uint pb = row * HC;
        float p0 = post[pb + 0], p1 = post[pb + 1];
        float p2 = post[pb + 2], p3 = post[pb + 3];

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
            o04[k] = T4(fma(float4(p0), xv, float4(r04[k])));
            o14[k] = T4(fma(float4(p1), xv, float4(r14[k])));
            o24[k] = T4(fma(float4(p2), xv, float4(r24[k])));
            o34[k] = T4(fma(float4(p3), xv, float4(r34[k])));
        }
    """
    return mx.fast.metal_kernel(
        name="ihc_expand",
        input_names=["x_in", "resid", "post"],
        output_names=["out"],
        source=source,
        ensure_row_contiguous=True,
    )


# Rows the staged form takes: a decode step or a short verify block. A
# prefill chunk has rows enough to fill the GPU a threadgroup each.
_STAGED_MAX_ROWS = 8

# Threads a threadgroup of the staged mix dots, one row position each.
_GRAM_TG = 64

# One position d of the row per thread, all four streams: the mix
# products, and the ten stream Gram terms x_s[d] * x_t[d] the collapsed
# row's sum of squares is built from, summed over the threadgroup into
# ``part`` [32 floats].
_STAGED_DOTS = """
        uint tid  = thread_position_in_threadgroup.x;
        uint tg   = threadgroup_position_in_grid.x;
        uint lane = thread_index_in_simdgroup;
        uint sg   = simdgroup_index_in_threadgroup;

        constexpr int MIX  = 2 * HC;
        constexpr int KD   = HC * D;
        constexpr int NG   = D / GT;
        constexpr int NACC = MIX + 10;

        uint row = tg / NG;
        uint d   = (tg % NG) * GT + tid;
        float xs[4];
        @LOAD@

        threadgroup float red_sh[GT / 32][NACC];

        float acc[NACC];
        #pragma clang loop unroll(full)
        for (int j = 0; j < MIX; ++j) {
            acc[j] = 0.0f;
        }
        const device float4* f4 = (const device float4*)fn_t;
        #pragma clang loop unroll(full)
        for (int s = 0; s < 4; ++s) {
            const device float4* fr = f4 + (s * D + d) * (MIX / 4);
            #pragma clang loop unroll(full)
            for (int q = 0; q < MIX / 4; ++q) {
                float4 f = fr[q];
                acc[4*q+0] = metal::fma(xs[s], f.x, acc[4*q+0]);
                acc[4*q+1] = metal::fma(xs[s], f.y, acc[4*q+1]);
                acc[4*q+2] = metal::fma(xs[s], f.z, acc[4*q+2]);
                acc[4*q+3] = metal::fma(xs[s], f.w, acc[4*q+3]);
            }
        }
        acc[MIX + 0] = xs[0] * xs[0];
        acc[MIX + 1] = xs[0] * xs[1];
        acc[MIX + 2] = xs[0] * xs[2];
        acc[MIX + 3] = xs[0] * xs[3];
        acc[MIX + 4] = xs[1] * xs[1];
        acc[MIX + 5] = xs[1] * xs[2];
        acc[MIX + 6] = xs[1] * xs[3];
        acc[MIX + 7] = xs[2] * xs[2];
        acc[MIX + 8] = xs[2] * xs[3];
        acc[MIX + 9] = xs[3] * xs[3];
        #pragma clang loop unroll(full)
        for (int j = 0; j < NACC; ++j) {
            acc[j] = simd_sum(acc[j]);
        }
        if (lane == 0) {
            for (int j = 0; j < NACC; ++j) {
                red_sh[sg][j] = acc[j];
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg == 0 && lane < (uint)NACC) {
            float tot = 0.0f;
            for (int g = 0; g < GT / 32; ++g) {
                tot += red_sh[g][lane];
            }
            part[tg * 32 + lane] = tot;
        }
"""

_STAGED_LOAD = """#pragma clang loop unroll(full)
        for (int s = 0; s < 4; ++s) {
            xs[s] = (float)x_in[row * KD + s * D + d];
        }"""
# The expand of the sublayer before, rounded as ``ihc_expand`` rounds it.
_STAGED_LOAD_FUSED = """float yv = (float)y_in[row * D + d];
        #pragma clang loop unroll(full)
        for (int s = 0; s < 4; ++s) {
            T h = T(metal::fma(post_prev[row * HC + s], yv,
                               (float)x_in[row * KD + s * D + d]));
            h_out[row * KD + s * D + d] = h;
            xs[s] = (float)h;
        }"""
# The same, with y the RMSNorm of the row ``y_in`` by weight ``yw``: each
# threadgroup sums the row's squares as mlx's rms_single_row lays them out
# (four values a lane, a simdgroup a run of 128, the simdgroup sums through
# a second simd_sum), its simdgroups taking those runs in turn, so the
# normed value is mx.fast.rms_norm's bits.
_STAGED_LOAD_FUSED_NORM = """
        threadgroup float ysum_sh[32];
        threadgroup float yinv_sh[1];
        {
            constexpr int YSG = (D + 127) / 128;
            const float yeps = as_type<float>(uint(YEPS_BITS));
            if (sg == 0) {
                ysum_sh[lane] = 0;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for (uint k = sg; k < (uint)YSG; k += GT / 32) {
                const uint at = k * 128 + lane * 4;
                const bool whole = at + 4 <= uint(D);
                float acc = 0;
                for (int i = 0; i < 4; i++) {
                    if (whole || (at + i) < uint(D)) {
                        T yi = y_in[row * D + at + i];
                        float xi = yi;
                        acc += xi * xi;
                    }
                }
                acc = simd_sum(acc);
                if (lane == 0) {
                    ysum_sh[k] = acc;
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (sg == 0) {
                float acc = simd_sum(ysum_sh[lane]);
                if (lane == 0) {
                    yinv_sh[0] = metal::precise::rsqrt(acc / uint(D) + yeps);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        T yd = y_in[row * D + d];
        T yn = yw[d] * static_cast<T>(yd * yinv_sh[0]);
        float yv = (float)yn;
        #pragma clang loop unroll(full)
        for (int s = 0; s < 4; ++s) {
            T h = T(metal::fma(post_prev[row * HC + s], yv,
                               (float)x_in[row * KD + s * D + d]));
            h_out[row * KD + s * D + d] = h;
            xs[s] = (float)h;
        }"""

# The gates from the mix sums, then 32 float4 of the collapsed row per
# threadgroup, normed by the sum of squares the Gram terms give:
# ||sum_s p_s x_s||^2 = sum_st p_s p_t G_st.
_STAGED_COLLAPSE = """
        uint lane = thread_index_in_simdgroup;
        uint tg   = threadgroup_position_in_grid.x;

        constexpr int MIX  = 2 * HC;
        constexpr int KD   = HC * D;
        constexpr int NG   = D / GT;
        constexpr int NC   = D / 128;
        constexpr int NACC = MIX + 10;
        constexpr float EPS  = EPS_INT * 1e-9;
        constexpr float NEPS = NEPS_INT * 1e-9;
        constexpr float MAG  = MAG_INT * 1e-6;

        uint row = tg / NC;
        uint c   = tg % NC;

        threadgroup float tot_sh[NACC];
        threadgroup float pre_sh[HC];

        if (lane < (uint)NACC) {
            float tot = 0.0f;
            for (int g = 0; g < NG; ++g) {
                tot += part[(row * NG + g) * 32 + lane];
            }
            tot_sh[lane] = tot;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const float g00 = tot_sh[MIX + 0], g01 = tot_sh[MIX + 1];
        const float g02 = tot_sh[MIX + 2], g03 = tot_sh[MIX + 3];
        const float g11 = tot_sh[MIX + 4], g12 = tot_sh[MIX + 5];
        const float g13 = tot_sh[MIX + 6], g22 = tot_sh[MIX + 7];
        const float g23 = tot_sh[MIX + 8], g33 = tot_sh[MIX + 9];
        float rrms = metal::precise::rsqrt(
            ((g00 + g11) + (g22 + g33)) / (float)KD + NEPS);
        if (lane < (uint)HC) {
            float pre_z  = tot_sh[lane] * rrms * scale[0] + base[lane];
            float post_z =
                tot_sh[HC + lane] * rrms * scale[1] + base[HC + lane];
            pre_sh[lane] = 1.0f / (1.0f + metal::precise::exp(-pre_z)) + EPS;
            if (c == 0) {
                post[row * HC + lane] =
                    MAG / (1.0f + metal::precise::exp(-post_z)) + EPS;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const float p0 = pre_sh[0];
        const float p1 = pre_sh[1];
        const float p2 = pre_sh[2];
        const float p3 = pre_sh[3];
        float sq = p0 * p0 * g00 + p1 * p1 * g11 + p2 * p2 * g22
                 + p3 * p3 * g33
                 + 2.0f * (p0 * (p1 * g01 + p2 * g02 + p3 * g03)
                           + p1 * (p2 * g12 + p3 * g13) + p2 * p3 * g23);
        float inv = metal::precise::rsqrt(max(sq, 0.0f) / (float)D + NEPS);

        using T4 = vec<T, 4>;
        using U4 = vec<U, 4>;
        const device T* x_row = x_in + row * KD;
        uint d4 = c * 32 + lane;
        float4 x0 = float4(((const device T4*)(x_row + 0*D))[d4]);
        float4 x1 = float4(((const device T4*)(x_row + 1*D))[d4]);
        float4 x2 = float4(((const device T4*)(x_row + 2*D))[d4]);
        float4 x3 = float4(((const device T4*)(x_row + 3*D))[d4]);
        float4 result = fma(float4(p0), x0,
                        fma(float4(p1), x1,
                        fma(float4(p2), x2, float4(p3) * x3)));
        uint dd = d4 * 4;
        float4 wv = float4((float)w[dd],     (float)w[dd + 1],
                           (float)w[dd + 2], (float)w[dd + 3]);
        ((device U4*)collapsed)[row * (D / 4) + d4] = U4(result * inv * wv);
"""


def _make_staged_kernels():
    if mx.default_device() != mx.gpu or not mx.metal.is_available():
        return None
    dots = mx.fast.metal_kernel(
        name="ihc_staged_dots",
        input_names=["x_in", "fn_t"],
        output_names=["part"],
        source=_STAGED_DOTS.replace("@LOAD@", _STAGED_LOAD),
        ensure_row_contiguous=True,
    )
    expand_dots = mx.fast.metal_kernel(
        name="ihc_staged_expand_dots",
        input_names=["y_in", "x_in", "post_prev", "fn_t"],
        output_names=["h_out", "part"],
        source=_STAGED_DOTS.replace("@LOAD@", _STAGED_LOAD_FUSED),
        ensure_row_contiguous=True,
    )
    collapse = mx.fast.metal_kernel(
        name="ihc_staged_collapse",
        input_names=["x_in", "part", "scale", "base", "w"],
        output_names=["collapsed", "post"],
        source=_STAGED_COLLAPSE,
        ensure_row_contiguous=True,
    )
    expand_dots_norm = mx.fast.metal_kernel(
        name="ihc_staged_expand_dots_norm",
        input_names=["y_in", "x_in", "post_prev", "fn_t", "yw"],
        output_names=["h_out", "part"],
        source=_STAGED_DOTS.replace("@LOAD@", _STAGED_LOAD_FUSED_NORM),
        ensure_row_contiguous=True,
    )
    return dots, expand_dots, collapse, expand_dots_norm


_front_collapse_kernel = _make_front_collapse_kernel()
_staged_kernels = _make_staged_kernels()
_expand_kernel = _make_expand_kernel()
_expand_front_collapse_kernel = _make_expand_front_collapse_kernel()

_NTG = 2


def eligible(x: mx.array, hc_mult: int, fn: mx.array | None = None) -> bool:
    """The kernels unroll 4 streams and load the row as float4. The
    collapses read the mix ``fn`` as float32 (``fn_t``): pass it for
    them."""
    return (
        _HC_ENABLED
        and _front_collapse_kernel is not None
        and mx.default_device() == mx.gpu
        and hc_mult == 4
        and x.ndim == 4
        and x.shape[-1] % (4 * _NTG) == 0
        and x.dtype in (mx.float16, mx.bfloat16)
        and (fn is None or fn.dtype == mx.float32)
    )


def _staged(B: int, L: int, H: int, D: int) -> bool:
    """A few rows of a width the staged kernels tile: 64 row positions
    and 32 float4 of the collapsed row per threadgroup."""
    return (
        _staged_kernels is not None
        and B * L <= _STAGED_MAX_ROWS
        and D % 128 == 0
        and os.environ.get("GMLX_HY4_IHC_STAGED", "1") != "0"
    )


def _staged_dots(kernel, inputs, B, L, H, D, dtype, outs=(), extra=()):
    """The mix and Gram sums of each row, a threadgroup's share each."""
    ng = D // _GRAM_TG
    return kernel(
        inputs=inputs,
        template=[("T", dtype), ("HC", H), ("D", D), ("GT", _GRAM_TG),
                  *extra],
        grid=(B * L * D, 1, 1),
        threadgroup=(_GRAM_TG, 1, 1),
        output_shapes=[shape for shape, _ in outs] + [(B, L, ng, 32)],
        output_dtypes=[dt for _, dt in outs] + [mx.float32],
    )


def _staged_tail(x, part, scale, base, w, hc_eps, norm_eps, magnitude):
    """The collapse and the norm of streams ``x`` from their dot sums."""
    B, L, H, D = x.shape
    nc = D // 128
    return _staged_kernels[2](
        inputs=[x, part, scale, base, w],
        template=[
            ("T", x.dtype),
            ("U", x.dtype),
            ("HC", H),
            ("D", D),
            ("GT", _GRAM_TG),
            ("EPS_INT", round(hc_eps / 1e-9)),
            ("NEPS_INT", round(norm_eps / 1e-9)),
            ("MAG_INT", round(magnitude / 1e-6)),
        ],
        grid=(B * L * nc * 32, 1, 1),
        threadgroup=(32, 1, 1),
        output_shapes=[(B, L, D), (B, L, H)],
        output_dtypes=[x.dtype, mx.float32],
    )


def front_collapse(x, fn_t, scale, base, w, hc_eps, norm_eps, magnitude):
    """``x`` [B, L, hc, D] -> (rms_norm(collapse(x), w), post [B, L, hc])."""
    B, L, H, D = x.shape
    if _staged(B, L, H, D):
        part = _staged_dots(
            _staged_kernels[0], [x, fn_t], B, L, H, D, x.dtype)[0]
        return _staged_tail(
            x, part, scale, base, w, hc_eps, norm_eps, magnitude)
    return _front_collapse_kernel(
        inputs=[x, fn_t, scale, base, w],
        template=[
            ("T", x.dtype),
            ("U", x.dtype),
            ("HC", H),
            ("D", D),
            ("EPS_INT", round(hc_eps / 1e-9)),
            ("NEPS_INT", round(norm_eps / 1e-9)),
            ("MAG_INT", round(magnitude / 1e-6)),
        ],
        grid=(B * L * 256, 1, 1),
        threadgroup=(256, 1, 1),
        output_shapes=[(B, L, D), (B, L, H)],
        output_dtypes=[x.dtype, mx.float32],
    )


def expand(y, residual, post):
    """``residual`` [B, L, hc, D] + ``post`` [B, L, hc] * ``y`` [B, L, D]."""
    B, L, D = y.shape
    H = residual.shape[2]
    return _expand_kernel(
        inputs=[y, residual, post],
        template=[("T", y.dtype), ("HC", H), ("D", D), ("NTG", _NTG)],
        grid=(B * L * _NTG * 256, 1, 1),
        threadgroup=(256, 1, 1),
        output_shapes=[(B, L, H, D)],
        output_dtypes=[y.dtype],
    )[0]


def norm_fold_ok(y, w, B: int, L: int, H: int, D: int) -> bool:
    """Whether ``expand_front_collapse`` norms ``y`` by ``w`` in its first
    dispatch: the staged form, ``w`` [D] in ``y``'s type, and a row that
    mx.fast.rms_norm takes in one threadgroup (4096 wide or less)."""
    return (_staged(B, L, H, D) and D <= 4096
            and w.shape == (D,) and w.dtype == y.dtype)


def expand_front_collapse(y, residual, post_prev, fn_t, scale, base, w,
                          hc_eps, norm_eps, magnitude, y_norm=None):
    """``expand(y, residual, post_prev)`` and the ``front_collapse`` of its
    result in one dispatch: (streams [B, L, hc, D], normed collapse
    [B, L, D], post [B, L, hc]), each the bits the two kernels give.
    ``y_norm`` (weight, eps) norms ``y`` first, as mx.fast.rms_norm does:
    in the first staged dispatch where ``norm_fold_ok``, else as an op."""
    B, L, H, D = residual.shape
    if y_norm is not None and not norm_fold_ok(y, y_norm[0], B, L, H, D):
        y = mx.fast.rms_norm(y, *y_norm)
        y_norm = None
    if y_norm is not None:
        eps = struct.unpack("<I", struct.pack("<f", y_norm[1]))[0]
        h, part = _staged_dots(
            _staged_kernels[3], [y, residual, post_prev, fn_t, y_norm[0]],
            B, L, H, D, residual.dtype,
            outs=[((B, L, H, D), residual.dtype)],
            extra=[("YEPS_BITS", eps)])
        collapsed, post = _staged_tail(
            h, part, scale, base, w, hc_eps, norm_eps, magnitude)
        return h, collapsed, post
    if _staged(B, L, H, D):
        h, part = _staged_dots(
            _staged_kernels[1], [y, residual, post_prev, fn_t], B, L, H, D,
            residual.dtype, outs=[((B, L, H, D), residual.dtype)])
        collapsed, post = _staged_tail(
            h, part, scale, base, w, hc_eps, norm_eps, magnitude)
        return h, collapsed, post
    return _expand_front_collapse_kernel(
        inputs=[y, residual, post_prev, fn_t, scale, base, w],
        template=[
            ("T", residual.dtype),
            ("U", residual.dtype),
            ("HC", H),
            ("D", D),
            ("EPS_INT", round(hc_eps / 1e-9)),
            ("NEPS_INT", round(norm_eps / 1e-9)),
            ("MAG_INT", round(magnitude / 1e-6)),
        ],
        grid=(B * L * 256, 1, 1),
        threadgroup=(256, 1, 1),
        output_shapes=[(B, L, H, D), (B, L, D), (B, L, H)],
        output_dtypes=[residual.dtype, residual.dtype, mx.float32],
    )
