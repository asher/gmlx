# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Asher Feldman
"""Fused DeepSeek-V4.1 FFN-in Metal kernel (HC expand/mix/Sinkhorn + RMSNorm + router top-k).

On DeepSeek-V4.1 decode and verify steps (1 <= B * L <= 6), the lagged
hyper-connection collapse of the FFN sublayer uses the attention sublayer's
already-known pre-mix, so the FFN hyper-connection mix/Sinkhorn and the FFN
RMSNorm + 384-expert sqrtsoftplus router are independent once the residual
streams are expanded. Launching mix threadgroups and router threadgroups
together in one Metal dispatch reads both F32 weight tables once across all
rows, saturates wide GPUs, and cuts one dispatch and barrier per layer.

CPU, training, LoRA routers, hash routing, and non-matching dtypes or shapes
fall back cleanly to the standard path. ``GMLX_DS41_FFN_IN_FUSED=0`` turns
this kernel off.
"""

from __future__ import annotations

import functools
import os

import mlx.core as mx

from gmlx.models.kq_levers import has_lora
from gmlx.stream.moe_experts import expert_controls_active

_FFN_IN_SRC = """
    constexpr int MIX = 24;
    constexpr int PL = 25;
    constexpr int D4 = D / 4;
    constexpr int W4 = (D4 + P - 1) / P;
    constexpr int NRT = G * ((R + RG - 1) / RG);
    const int tg = int(threadgroup_position_in_grid.x);
    const int tid = int(thread_position_in_threadgroup.x);
    const uint lane = tid & 31u;
    const int sg = tid >> 5;
    using T4 = vec<T, 4>;
    using G4 = vec<GT, 4>;

    device coherent(device) float* partsc = (device coherent(device) float*)parts;
    device coherent(device) float* scorec = (device coherent(device) float*)logits;
    device atomic_uint* ctra = (device atomic_uint*)const_cast<device uint32_t*>(ctr);
    const bool is_mix = tg < P;

    constexpr int TGM_A = R * PL;
    constexpr int TGM_B = 8 * RG * KEXP;
    constexpr int TGM_C = 4 * 32 * 4;
    constexpr int TGM_AB = TGM_A > TGM_B ? TGM_A : TGM_B;
    constexpr int TGM_ABC = TGM_AB > TGM_C ? TGM_AB : TGM_C;
    threadgroup float tgm[TGM_ABC > 8 * RG ? TGM_ABC : 8 * RG];
    threadgroup bool last;

    if (is_mix) {
        const int c0 = tg * W4;
        const int c1 = min(c0 + W4, D4);
        const int m0 = sg * 3;
        float dd[R][3] = {};
        float ss[R] = {};
        for (int base_d4 = c0; base_d4 < c1; base_d4 += 32) {
            const int d4 = base_d4 + int(lane);
            const bool active_d = d4 < c1;
            for (int r = 0; r < R; ++r) {
                if (sg == 0 && active_d) {
                    const uint pb = uint(r) * 4u, cb = uint(r) * 16u;
                    const float p0 = post_in[pb + 0u], p1 = post_in[pb + 1u];
                    const float p2 = post_in[pb + 2u], p3 = post_in[pb + 3u];
                    float c[16];
                    #pragma unroll
                    for (int j = 0; j < 16; ++j) c[j] = comb_in[cb + uint(j)];
                    const device T4* xs4 = (const device T4*)(x_sub + (size_t)r * uint(D));
                    const device T4* rr4 = (const device T4*)(resid + (size_t)r * (4u * uint(D)));
                    device T4* h4 = (device T4*)(h_out + (size_t)r * (4u * uint(D)));
                    float4 xv = float4(xs4[d4]);
                    float4 r0 = float4(rr4[0u * D4 + d4]), r1 = float4(rr4[1u * D4 + d4]);
                    float4 r2 = float4(rr4[2u * D4 + d4]), r3 = float4(rr4[3u * D4 + d4]);
                    T4 hv0 = T4(fma(float4(p0), xv, fma(float4(c[0]), r0, fma(float4(c[4]), r1, fma(float4(c[8]), r2, float4(c[12]) * r3)))));
                    T4 hv1 = T4(fma(float4(p1), xv, fma(float4(c[1]), r0, fma(float4(c[5]), r1, fma(float4(c[9]), r2, float4(c[13]) * r3)))));
                    T4 hv2 = T4(fma(float4(p2), xv, fma(float4(c[2]), r0, fma(float4(c[6]), r1, fma(float4(c[10]), r2, float4(c[14]) * r3)))));
                    T4 hv3 = T4(fma(float4(p3), xv, fma(float4(c[3]), r0, fma(float4(c[7]), r1, fma(float4(c[11]), r2, float4(c[15]) * r3)))));
                    h4[0u * D4 + d4] = hv0;
                    h4[1u * D4 + d4] = hv1;
                    h4[2u * D4 + d4] = hv2;
                    h4[3u * D4 + d4] = hv3;
                    float4 f0 = float4(hv0), f1 = float4(hv1), f2 = float4(hv2), f3 = float4(hv3);
                    *(threadgroup float4*)(tgm + (0 * 32 + int(lane)) * 4) = f0;
                    *(threadgroup float4*)(tgm + (1 * 32 + int(lane)) * 4) = f1;
                    *(threadgroup float4*)(tgm + (2 * 32 + int(lane)) * 4) = f2;
                    *(threadgroup float4*)(tgm + (3 * 32 + int(lane)) * 4) = f3;
                    ss[r] = fma(f0.x, f0.x, fma(f0.y, f0.y, fma(f0.z, f0.z, fma(f0.w, f0.w, ss[r]))));
                    ss[r] = fma(f1.x, f1.x, fma(f1.y, f1.y, fma(f1.z, f1.z, fma(f1.w, f1.w, ss[r]))));
                    ss[r] = fma(f2.x, f2.x, fma(f2.y, f2.y, fma(f2.z, f2.z, fma(f2.w, f2.w, ss[r]))));
                    ss[r] = fma(f3.x, f3.x, fma(f3.y, f3.y, fma(f3.z, f3.z, fma(f3.w, f3.w, ss[r]))));
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                if (active_d) {
                    #pragma unroll
                    for (int i = 0; i < 4; ++i) {
                        float4 v = *(threadgroup float4*)(tgm + (i * 32 + int(lane)) * 4);
                        float4 f0 = ((const device float4*)(fn + (size_t)(m0 + 0) * (4 * D) + i * D))[d4];
                        float4 f1 = ((const device float4*)(fn + (size_t)(m0 + 1) * (4 * D) + i * D))[d4];
                        float4 f2 = ((const device float4*)(fn + (size_t)(m0 + 2) * (4 * D) + i * D))[d4];
                        dd[r][0] = fma(v.x, f0.x, fma(v.y, f0.y, fma(v.z, f0.z, fma(v.w, f0.w, dd[r][0]))));
                        dd[r][1] = fma(v.x, f1.x, fma(v.y, f1.y, fma(v.z, f1.z, fma(v.w, f1.w, dd[r][1]))));
                        dd[r][2] = fma(v.x, f2.x, fma(v.y, f2.y, fma(v.z, f2.z, fma(v.w, f2.w, dd[r][2]))));
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
        }
        for (int r = 0; r < R; ++r) {
            const int off = (r * P + tg) * PL;
            for (int a = 0; a < 3; ++a) {
                float v = simd_sum(dd[r][a]);
                if (lane == 0u) partsc[off + m0 + a] = v;
            }
            if (sg == 0) {
                float v = simd_sum(ss[r]);
                if (lane == 0u) partsc[off + MIX] = v;
            }
        }
    } else {
        const int rt = tg - P;
        const int gi = rt % G;
        const int r0 = (rt / G) * RG;
        const int e0 = gi * KEXP;

        constexpr bool CACHE_COL = (RG <= 2) && (D4 <= 1280);
        constexpr int NSTEP = (D4 + 255) / 256;
        float4 col_reg[CACHE_COL ? RG : 1][CACHE_COL ? NSTEP : 1];

        float ss[RG] = {};
        #pragma unroll
        for (int rr = 0; rr < RG; ++rr) {
            int r = r0 + rr;
            if (r < R) {
                const uint pb = uint(r) * 4u, cb = uint(r) * 16u;
                const float p0 = post_in[pb + 0u], p1 = post_in[pb + 1u];
                const float p2 = post_in[pb + 2u], p3 = post_in[pb + 3u];
                const float pr0 = pre_in[pb + 0u], pr1 = pre_in[pb + 1u];
                const float pr2 = pre_in[pb + 2u], pr3 = pre_in[pb + 3u];
                float c[16];
                #pragma unroll
                for (int j = 0; j < 16; ++j) c[j] = comb_in[cb + uint(j)];
                const device T4* xs4 = (const device T4*)(x_sub + (size_t)r * uint(D));
                const device T4* rr4 = (const device T4*)(resid + (size_t)r * (4u * uint(D)));
                for (int st = 0; st < NSTEP; ++st) {
                    const int d4 = tid + st * 256;
                    if (d4 < D4) {
                        float4 xv = float4(xs4[d4]);
                        float4 r0v = float4(rr4[0u * D4 + d4]), r1v = float4(rr4[1u * D4 + d4]);
                        float4 r2v = float4(rr4[2u * D4 + d4]), r3v = float4(rr4[3u * D4 + d4]);
                        T4 hv0 = T4(fma(float4(p0), xv, fma(float4(c[0]), r0v, fma(float4(c[4]), r1v, fma(float4(c[8]), r2v, float4(c[12]) * r3v)))));
                        T4 hv1 = T4(fma(float4(p1), xv, fma(float4(c[1]), r0v, fma(float4(c[5]), r1v, fma(float4(c[9]), r2v, float4(c[13]) * r3v)))));
                        T4 hv2 = T4(fma(float4(p2), xv, fma(float4(c[2]), r0v, fma(float4(c[6]), r1v, fma(float4(c[10]), r2v, float4(c[14]) * r3v)))));
                        T4 hv3 = T4(fma(float4(p3), xv, fma(float4(c[3]), r0v, fma(float4(c[7]), r1v, fma(float4(c[11]), r2v, float4(c[15]) * r3v)))));
                        float4 col = fma(float4(pr0), float4(hv0),
                                     fma(float4(pr1), float4(hv1),
                                     fma(float4(pr2), float4(hv2),
                                         float4(pr3) * float4(hv3))));
                        if constexpr (CACHE_COL) col_reg[rr][st] = col;
                        ss[rr] += col.x * col.x + col.y * col.y + col.z * col.z + col.w * col.w;
                    }
                }
            }
        }
        #pragma unroll
        for (int rr = 0; rr < RG; ++rr) {
            float v = simd_sum(ss[rr]);
            if (lane == 0u) tgm[sg * RG + rr] = v;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float inv[RG];
        #pragma unroll
        for (int rr = 0; rr < RG; ++rr) {
            float tot = 0.0f;
            #pragma unroll
            for (int g = 0; g < 8; ++g) tot += tgm[g * RG + rr];
            inv[rr] = metal::rsqrt(tot / float(D) + cfg[0]);
        }

        float acc[RG][KEXP] = {};
        for (int st = 0; st < NSTEP; ++st) {
            const int d4 = tid + st * 256;
            if (d4 < D4) {
                uint i0 = uint(d4) * 4u;
                float4 wv = float4(float(norm_w[i0 + 0u]), float(norm_w[i0 + 1u]),
                                   float(norm_w[i0 + 2u]), float(norm_w[i0 + 3u]));
                float4 gw[KEXP];
                #pragma unroll
                for (int j = 0; j < KEXP; ++j) {
                    int ex = e0 + j;
                    gw[j] = (ex < E) ? float4(((const device G4*)(gate_w + (size_t)ex * D))[d4]) : float4(0.0f);
                }
                #pragma unroll
                for (int rr = 0; rr < RG; ++rr) {
                    int r = r0 + rr;
                    if (r < R) {
                        float4 col;
                        if constexpr (CACHE_COL) {
                            col = col_reg[rr][st];
                        } else {
                            const uint pb = uint(r) * 4u, cb = uint(r) * 16u;
                            const float p0 = post_in[pb + 0u], p1 = post_in[pb + 1u];
                            const float p2 = post_in[pb + 2u], p3 = post_in[pb + 3u];
                            const float pr0 = pre_in[pb + 0u], pr1 = pre_in[pb + 1u];
                            const float pr2 = pre_in[pb + 2u], pr3 = pre_in[pb + 3u];
                            float c[16];
                            #pragma unroll
                            for (int j = 0; j < 16; ++j) c[j] = comb_in[cb + uint(j)];
                            const device T4* xs4 = (const device T4*)(x_sub + (size_t)r * uint(D));
                            const device T4* rr4 = (const device T4*)(resid + (size_t)r * (4u * uint(D)));
                            float4 xv = float4(xs4[d4]);
                            float4 r0v = float4(rr4[0u * D4 + d4]), r1v = float4(rr4[1u * D4 + d4]);
                            float4 r2v = float4(rr4[2u * D4 + d4]), r3v = float4(rr4[3u * D4 + d4]);
                            T4 hv0 = T4(fma(float4(p0), xv, fma(float4(c[0]), r0v, fma(float4(c[4]), r1v, fma(float4(c[8]), r2v, float4(c[12]) * r3v)))));
                            T4 hv1 = T4(fma(float4(p1), xv, fma(float4(c[1]), r0v, fma(float4(c[5]), r1v, fma(float4(c[9]), r2v, float4(c[13]) * r3v)))));
                            T4 hv2 = T4(fma(float4(p2), xv, fma(float4(c[2]), r0v, fma(float4(c[6]), r1v, fma(float4(c[10]), r2v, float4(c[14]) * r3v)))));
                            T4 hv3 = T4(fma(float4(p3), xv, fma(float4(c[3]), r0v, fma(float4(c[7]), r1v, fma(float4(c[11]), r2v, float4(c[15]) * r3v)))));
                            col = fma(float4(pr0), float4(hv0),
                                  fma(float4(pr1), float4(hv1),
                                  fma(float4(pr2), float4(hv2),
                                      float4(pr3) * float4(hv3))));
                        }
                        T4 ov = T4(col * inv[rr] * wv);
                        float4 xv = float4(ov);
                        #pragma unroll
                        for (int j = 0; j < KEXP; ++j) {
                            acc[rr][j] = fma(xv.x, gw[j].x, fma(xv.y, gw[j].y, fma(xv.z, gw[j].z, fma(xv.w, gw[j].w, acc[rr][j]))));
                        }
                        if (d4 % G == gi) ((device T4*)(x_out + (size_t)r * D))[d4] = ov;
                    }
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        #pragma unroll
        for (int rr = 0; rr < RG; ++rr) {
            #pragma unroll
            for (int j = 0; j < KEXP; ++j) {
                float v = simd_sum(acc[rr][j]);
                if (lane == 0u) tgm[(sg * RG + rr) * KEXP + j] = v;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid < RG * KEXP) {
            const int rr = tid / KEXP, j = tid % KEXP, ex = e0 + j;
            if (r0 + rr < R && ex < E) {
                float z = 0.0f;
                #pragma unroll
                for (int g = 0; g < 8; ++g) z += tgm[(g * RG + rr) * KEXP + j];
                float y = metal::exp(-metal::abs(z));
                float lp = (y < 1e-4f) ? y * (1.0f - y * (0.5f - y / 3.0f)) : metal::log(1.0f + y);
                scorec[(size_t)(r0 + rr) * E + ex] = metal::sqrt(metal::max(z, 0.0f) + lp);
            }
        }
    }

    threadgroup_barrier(mem_flags::mem_device);
    if (tid == 0) {
        atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_device);
        const uint nt = is_mix ? uint(P) : uint(NRT);
        const uint old = atomic_fetch_add_explicit(ctra + (is_mix ? 0 : 1), 1u, memory_order_relaxed);
        const bool is_l = (old + 1u) == nt;
        if (is_l) {
            atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_device);
            atomic_store_explicit(ctra + (is_mix ? 0 : 1), 0u, memory_order_relaxed);
        }
        last = is_l;
    }
    threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
    if (!last) return;

    if (is_mix) {
        for (int pair = tid; pair < R * PL; pair += 256) {
            const int r = pair / PL, m = pair % PL;
            float sum = 0.0f;
            for (int p = 0; p < P; ++p) sum += partsc[(r * P + p) * PL + m];
            tgm[pair] = sum;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg == 0 && int(lane) < 4 * R) {
            const int r = int(lane) / 4;
            const int i = int(lane) % 4;
            const threadgroup float* zz = tgm + r * PL;
            const float inv = metal::rsqrt(zz[MIX] / float(4 * D) + cfg[0]);
            const float hc_eps = cfg[1];
            const float s0 = scale[0] * inv, s1 = scale[1] * inv, s2 = scale[2] * inv;
            pre_out[r * 4 + i] = 1.0f / (1.0f + metal::fast::exp(-(zz[i] * s0 + base[i]))) + hc_eps;
            post_out[r * 4 + i] = 2.0f / (1.0f + metal::fast::exp(-(zz[4 + i] * s1 + base[4 + i])));
            const int boff = 8 + i * 4;
            float4 mv = float4(zz[boff + 0], zz[boff + 1], zz[boff + 2], zz[boff + 3]);
            float4 bv = *(const device float4*)(base + boff);
            float4 tv = mv * s2 + bv;
            float rmax = max(max(tv.x, tv.y), max(tv.z, tv.w));
            float4 e = metal::fast::exp(tv - rmax);
            float4 rv = e * (1.0f / (e.x + e.y + e.z + e.w + hc_eps)) + hc_eps;
            float4 ci = 1.0f / (float4(metal::quad_sum(rv.x), metal::quad_sum(rv.y),
                                       metal::quad_sum(rv.z), metal::quad_sum(rv.w)) + hc_eps);
            rv *= ci;
            #pragma clang loop unroll(disable)
            for (int iter = 1; iter < ITERS; ++iter) {
                rv *= (1.0f / (rv.x + rv.y + rv.z + rv.w + hc_eps));
                ci = 1.0f / (float4(metal::quad_sum(rv.x), metal::quad_sum(rv.y),
                                    metal::quad_sum(rv.z), metal::quad_sum(rv.w)) + hc_eps);
                rv *= ci;
            }
            *(device float4*)(comb_out + (r * 4 + i) * 4) = rv;
        }
    } else {
        if (sg < R) {
            constexpr int N = (E + 31) / 32;
            const int r = sg;
            float scs[N], keys[N];
            #pragma unroll
            for (int i = 0; i < N; ++i) {
                int ex = int(lane) + i * 32;
                float s = (ex < E) ? scorec[(size_t)r * E + ex] : 0.0f;
                float b = (ex < E) ? s + bias[ex] : -INFINITY;
                scs[i] = s;
                keys[i] = (ex < E) ? ((b > -3.4e38f) ? b : -3.4e38f) : -INFINITY;
            }
            float sum = 0.0f, mine_s = 0.0f;
            int mine_e = 0;
            for (int t = 0; t < TOPK; ++t) {
                float bv = -INFINITY, bs = 0.0f;
                int be = 0x7fffffff;
                #pragma unroll
                for (int i = 0; i < N; ++i) {
                    if (keys[i] > bv) {
                        bv = keys[i];
                        bs = scs[i];
                        be = int(lane) + i * 32;
                    }
                }
                float gv = simd_max(bv);
                int pick = simd_min((bv == gv) ? be : 0x7fffffff);
                float s = simd_shuffle(bs, ushort(pick & 31));
                if (int(lane) == t) {
                    mine_s = s;
                    mine_e = pick;
                }
                #pragma unroll
                for (int i = 0; i < N; ++i) {
                    if (pick == int(lane) + i * 32) keys[i] = -INFINITY;
                }
                sum += s;
            }
            if (int(lane) < TOPK) {
                idx_out[r * TOPK + int(lane)] = uint(mine_e);
                wts_out[r * TOPK + int(lane)] = (mine_s / (sum + 1e-20f)) * cfg[2];
            }
        }
    }
"""

_CFG_CACHE: dict[tuple[float, float, float], mx.array] = {}


@functools.cache
def _ffn_in_kernel():
    if not mx.metal.is_available():
        return None
    return mx.fast.metal_kernel(
        name="ds41_ffn_in_fused_v1",
        input_names=[
            "x_sub",
            "resid",
            "post_in",
            "comb_in",
            "pre_in",
            "fn",
            "scale",
            "base",
            "norm_w",
            "gate_w",
            "bias",
            "cfg",
            "ctr",
        ],
        output_names=[
            "h_out",
            "x_out",
            "pre_out",
            "post_out",
            "comb_out",
            "idx_out",
            "wts_out",
            "parts",
            "logits",
        ],
        source=_FFN_IN_SRC,
        ensure_row_contiguous=True,
    )


def _cfg_array(norm_eps: float, hc_eps: float, scale: float) -> mx.array:
    key = (float(norm_eps), float(hc_eps), float(scale))
    arr = _CFG_CACHE.get(key)
    if arr is None:
        arr = mx.array([key[0], key[1], key[2]], dtype=mx.float32)
        mx.eval(arr)
        _CFG_CACHE[key] = arr
    return arr


def enabled() -> bool:
    return (
        os.environ.get("GMLX_DS41_FFN_IN_FUSED", "1") != "0"
        and os.environ.get("GMLX_DS41_HC_FUSED", "1") != "0"
        and os.environ.get("GMLX_V4_KQ_ROUTER", "1") != "0"
    )


def ffn_in_fused_ok(
    layer,
    x: mx.array,
    h: mx.array,
    post: mx.array,
    comb: mx.array,
    pre: mx.array,
    image_mask=None,
) -> bool:
    """Whether ``layer``'s FFN HC + RMSNorm + router can run through the fused Metal kernel."""
    if (
        not enabled()
        or image_mask is not None
        or layer.training
        or mx.default_device() != mx.gpu
        or not mx.metal.is_available()
        or _ffn_in_kernel() is None
    ):
        return False
    if h.ndim != 4 or x.ndim != 3:
        return False
    B, L, H, D = h.shape
    R = B * L
    if (
        H != 4
        or not (1 <= R <= 6)
        or D < 32
        or (D % 4) != 0
        or x.shape != (B, L, D)
        or x.dtype != h.dtype
        or x.dtype not in (mx.bfloat16, mx.float16)
        or post.shape != (B, L, 4)
        or post.dtype != mx.float32
        or comb.shape != (B, L, 4, 4)
        or comb.dtype != mx.float32
        or pre.shape != (B, L, 4)
        or pre.dtype != mx.float32
    ):
        return False
    hc = layer.ffn_hc
    norm_w = layer.ffn_norm.weight
    ffn = layer.ffn
    gate = getattr(ffn, "gate", None)
    if (
        gate is None
        or not hasattr(ffn, "_routed")
        or not hasattr(ffn, "_with_shared")
    ):
        return False
    if (
        hc.hc_mult != 4
        or hc.fn.shape != (24, 4 * D)
        or hc.fn.dtype != mx.float32
        or hc.scale.shape != (3,)
        or hc.scale.dtype != mx.float32
        or hc.base.shape != (24,)
        or hc.base.dtype != mx.float32
        or norm_w is None
        or norm_w.shape != (D,)
        or norm_w.dtype not in (mx.bfloat16, mx.float16, mx.float32)
        or float(layer.ffn_norm.eps) != float(hc.norm_eps)
        or ffn.sharding_group is not None
        or gate.hash
        or gate.scoring_func != "sqrtsoftplus"
        or not gate.norm_topk_prob
        or not (1 <= gate.num_experts <= 512)
        or not (1 <= gate.top_k <= min(gate.num_experts, 16))
        or gate.weight.shape != (gate.num_experts, D)
        or gate.weight.dtype not in (mx.float32, mx.bfloat16, mx.float16)
        or gate.e_score_correction_bias is None
        or gate.e_score_correction_bias.shape != (gate.num_experts,)
        or gate.e_score_correction_bias.dtype != mx.float32
        or has_lora(gate)
        or expert_controls_active(ffn)
        or expert_controls_active(gate)
    ):
        return False
    return True


def run_ffn_in_fused(layer, x: mx.array, h: mx.array, post: mx.array, comb: mx.array, pre: mx.array):
    """Run fused FFN HC + RMSNorm + router top-k.

    Returns ``(h_mid, x_ffn, fpre, fpost, fcomb, inds, scores)`` matching the
    shapes of ``ffn_hc.fused_lag_expand`` + ``ffn.gate``.
    """
    B, L, _, D = h.shape
    R = B * L
    hc = layer.ffn_hc
    gate = layer.ffn.gate
    E = int(gate.num_experts)
    topk = int(gate.top_k)
    D4 = D // 4
    P = min(40, max(1, (D4 + 31) // 32))
    kexp = 4 if E >= 64 else 1
    G = (E + kexp - 1) // kexp
    rg = 2 if R == 5 else min(R, 4)
    nrt = G * ((R + rg - 1) // rg)

    # Fresh 32-byte (8 u32) zeroed counter per call: 8 elements is the floor
    # MLX binds as device memory, keeping concurrent calls off shared storage.
    ctr = mx.zeros((8,), dtype=mx.uint32)
    cfg = _cfg_array(hc.norm_eps, hc.hc_eps, gate.routed_scaling_factor)

    h_o, x_o, pr_o, po_o, cb_o, idx_o, wts_o, _, _ = _ffn_in_kernel()(
        inputs=[
            x.reshape(R, D),
            h.reshape(R, 4, D),
            post.reshape(R, 4),
            comb.reshape(R, 4, 4),
            pre.reshape(R, 4),
            hc.fn,
            hc.scale,
            hc.base,
            layer.ffn_norm.weight,
            gate.weight,
            gate.e_score_correction_bias,
            cfg,
            ctr,
        ],
        template=[
            ("T", x.dtype),
            ("WT", layer.ffn_norm.weight.dtype),
            ("GT", gate.weight.dtype),
            ("D", D),
            ("R", R),
            ("RG", rg),
            ("P", P),
            ("G", G),
            ("KEXP", kexp),
            ("E", E),
            ("TOPK", topk),
            ("ITERS", int(hc.sinkhorn_iters)),
        ],
        grid=((P + nrt) * 256, 1, 1),
        threadgroup=(256, 1, 1),
        output_shapes=[
            (R, 4, D),
            (R, D),
            (R, 4),
            (R, 4),
            (R, 4, 4),
            (R, topk),
            (R, topk),
            (R, P, 25),
            (R, E),
        ],
        output_dtypes=[
            x.dtype,
            x.dtype,
            mx.float32,
            mx.float32,
            mx.float32,
            mx.uint32,
            mx.float32,
            mx.float32,
            mx.float32,
        ],
    )
    return (
        h_o.reshape(B, L, 4, D),
        x_o.reshape(B, L, D),
        pr_o.reshape(B, L, 4),
        po_o.reshape(B, L, 4),
        cb_o.reshape(B, L, 4, 4),
        idx_o.reshape(B, L, topk),
        wts_o.reshape(B, L, topk),
    )
