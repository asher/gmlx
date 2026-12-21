# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Asher Feldman
"""Parallel (H, DV) GDP decode/verify and speculative tree kernels for NemoChonk.

Splits the 3-Householder delta recurrence across ``H * DV`` single-simdgroup
threadgroups (1,536 on Nano-95B, 2,560 on Flash-422B) instead of ``H`` groups,
keeping all Apple Silicon GPU cores busy across ``NT <= 16`` decode, linear
verify, and arbitrary parent-indexed tree verify (``parents[0] == -1``,
``0 <= parents[t] < t``).

Fixed geometry: ``DK = 128``, ``DV = 64``, ``R = 3``, ``KW = 4``, fp16/bf16.
Non-matching shapes and CPU default device fall back to pure MLX ops.
"""

from __future__ import annotations

import os
from functools import lru_cache
from typing import Optional, Tuple

import mlx.core as mx
import mlx.nn as nn

_CONV_SRC = """
    uint h = threadgroup_position_in_grid.x;
    uint b = threadgroup_position_in_grid.y;
    uint tid = thread_index_in_threadgroup;
    uint sg = tid / 32;
    uint lane = tid % 32;
    constexpr uint Cq = H * 128;
    constexpr uint Ck = 3 * H * 128;
    constexpr uint Cv = 3 * H * 64;
    constexpr uint C_all = Cq + Ck + Cv;
    constexpr int NS = 3;
    const float decay_min = params[0];
    const float q_scale = params[1];
    const float l2_eps = params[2];

    if (sg < 4) {
        bool is_q = (sg == 0);
        uint u = sg - 1;
        for (int t = 0; t < NT; ++t) {
            int p1 = IS_TREE ? parents[t] : (t - 1);
            int p2 = IS_TREE ? ((p1 >= 0) ? parents[p1] : (p1 - 1)) : (t - 2);
            int p3 = IS_TREE ? ((p2 >= 0) ? parents[p2] : (p2 - 1)) : (t - 3);
            int hist[3] = {p3, p2, p1};
            float4 a4 = 0.0f;
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                uint d = lane * 4 + i;
                uint c_loc = is_q ? (h * 128 + d) : ((u * H + h) * 128 + d);
                uint c_all = is_q ? c_loc : (Cq + c_loc);
                float acc = 0.0f;
                #pragma unroll
                for (int j = 0; j < 3; ++j) {
                    int m = hist[j];
                    float xval = (m < 0)
                        ? float(conv_in[(int(b) * NS + NS + m) * C_all + c_all])
                        : float(is_q ? xq[(int(b) * NT + m) * Cq + c_loc]
                                     : xk[(int(b) * NT + m) * Ck + c_loc]);
                    acc = fma(float(conv_w[c_all * 4 + j]), xval, acc);
                }
                T xc = is_q ? xq[(int(b) * NT + t) * Cq + c_loc]
                            : xk[(int(b) * NT + t) * Ck + c_loc];
                acc = fma(float(conv_w[c_all * 4 + 3]), float(xc), acc);
                a4[i] = acc / (1.0f + metal::precise::exp(-acc));
                if (IS_TREE) {
                    size_t dst_t = (size_t(b * NT + t) * NS) * C_all + c_all;
                    conv_out[dst_t + 0 * C_all] = (p2 < 0)
                        ? conv_in[(int(b) * NS + NS + p2) * C_all + c_all]
                        : (is_q ? xq[(int(b) * NT + p2) * Cq + c_loc]
                                : xk[(int(b) * NT + p2) * Ck + c_loc]);
                    conv_out[dst_t + 1 * C_all] = (p1 < 0)
                        ? conv_in[(int(b) * NS + NS + p1) * C_all + c_all]
                        : (is_q ? xq[(int(b) * NT + p1) * Cq + c_loc]
                                : xk[(int(b) * NT + p1) * Ck + c_loc]);
                    conv_out[dst_t + 2 * C_all] = xc;
                }
            }
            float ss = simd_sum(dot(a4, a4));
            float inv = metal::precise::rsqrt(ss + l2_eps) * (is_q ? q_scale : 1.0f);
            reinterpret_cast<device float4*>(t_qk)[
                ((size_t(b * NT + t) * H + h) * 4 + sg) * 32 + lane
            ] = a4 * inv;
        }
        if (!IS_TREE) {
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                uint d = lane * 4 + i;
                uint c_loc = is_q ? (h * 128 + d) : ((u * H + h) * 128 + d);
                uint c_all = is_q ? c_loc : (Cq + c_loc);
                #pragma unroll
                for (int j = 0; j < 3; ++j) {
                    int m = NT - NS + j;
                    conv_out[(int(b) * NS + j) * C_all + c_all] = (m < 0)
                        ? conv_in[(int(b) * NS + NS + m) * C_all + c_all]
                        : (is_q ? xq[(int(b) * NT + m) * Cq + c_loc]
                                : xk[(int(b) * NT + m) * Ck + c_loc]);
                }
            }
        }
    } else if (sg == 4 || sg == 5) {
        uint vl = (sg - 4) * 32 + lane;
        for (int u = 0; u < 3; ++u) {
            uint c_loc = (u * H + h) * 64 + vl;
            uint c_all = Cq + Ck + c_loc;
            for (int t = 0; t < NT; ++t) {
                int p1 = IS_TREE ? parents[t] : (t - 1);
                int p2 = IS_TREE ? ((p1 >= 0) ? parents[p1] : (p1 - 1)) : (t - 2);
                int p3 = IS_TREE ? ((p2 >= 0) ? parents[p2] : (p2 - 1)) : (t - 3);
                int hist[3] = {p3, p2, p1};
                float acc = 0.0f;
                #pragma unroll
                for (int j = 0; j < 3; ++j) {
                    int m = hist[j];
                    float xval = (m < 0)
                        ? float(conv_in[(int(b) * NS + NS + m) * C_all + c_all])
                        : float(xv[(int(b) * NT + m) * Cv + c_loc]);
                    acc = fma(float(conv_w[c_all * 4 + j]), xval, acc);
                }
                T xc = xv[(int(b) * NT + t) * Cv + c_loc];
                acc = fma(float(conv_w[c_all * 4 + 3]), float(xc), acc);
                t_v[((size_t(b * NT + t) * H + h) * 3 + u) * 64 + vl] =
                    T(acc / (1.0f + metal::precise::exp(-acc)));
                if (IS_TREE) {
                    size_t dst_t = (size_t(b * NT + t) * NS) * C_all + c_all;
                    conv_out[dst_t + 0 * C_all] = (p2 < 0)
                        ? conv_in[(int(b) * NS + NS + p2) * C_all + c_all]
                        : xv[(int(b) * NT + p2) * Cv + c_loc];
                    conv_out[dst_t + 1 * C_all] = (p1 < 0)
                        ? conv_in[(int(b) * NS + NS + p1) * C_all + c_all]
                        : xv[(int(b) * NT + p1) * Cv + c_loc];
                    conv_out[dst_t + 2 * C_all] = xc;
                }
            }
            if (!IS_TREE) {
                #pragma unroll
                for (int j = 0; j < 3; ++j) {
                    int m = NT - NS + j;
                    conv_out[(int(b) * NS + j) * C_all + c_all] = (m < 0)
                        ? conv_in[(int(b) * NS + NS + m) * C_all + c_all]
                        : xv[(int(b) * NT + m) * Cv + c_loc];
                }
            }
        }
    } else if (sg == 6 && lane < NT) {
        int t = int(lane);
        float av = float(alpha[(b * NT + t) * H + h]) + dt_bias[h];
        float sp = (av > 20.0f) ? av : metal::log(1.0f + metal::precise::exp(av));
        float lg = sp * ssm_a[h];
        if (decay_min < 0.0f) lg = metal::clamp(lg, decay_min, 0.0f);
        float b0 = 1.0f / (1.0f + metal::precise::exp(-float(b_logit[(b * NT + t) * 3 * H + h])));
        float b1 = 1.0f / (1.0f + metal::precise::exp(-float(b_logit[(b * NT + t) * 3 * H + H + h])));
        float b2 = 1.0f / (1.0f + metal::precise::exp(-float(b_logit[(b * NT + t) * 3 * H + 2 * H + h])));
        reinterpret_cast<device float4*>(t_gb)[size_t(b * NT + t) * H + h] =
            float4(metal::precise::exp(lg), b0, b1, b2);
    }
"""

_STEP_LIN_SRC = """
    uint h = threadgroup_position_in_grid.x;
    uint v = threadgroup_position_in_grid.y;
    uint b = threadgroup_position_in_grid.z;
    uint lane = thread_index_in_simdgroup;
    size_t st_idx = (size_t(b * H + h) * 64 + v) * 32 + lane;
    const device float4* sin4 = reinterpret_cast<const device float4*>(state_in);
    device float4* sout4 = reinterpret_cast<device float4*>(state_out);
    device float4* smid4 = reinterpret_cast<device float4*>(ssm_mid);
    const device float4* t_qk4 = reinterpret_cast<const device float4*>(t_qk);
    const device float4* t_gb4 = reinterpret_cast<const device float4*>(t_gb);
    float4 s = sin4[st_idx];
    for (int t = 0; t < NT; ++t) {
        float4 gb = t_gb4[size_t(b * NT + t) * H + h];
        s *= gb.x;
        size_t qk_base = size_t((b * NT + t) * H + h) * 128;
        size_t v_base = size_t((b * NT + t) * H + h) * 192;
        float4 k0 = t_qk4[qk_base + 32 + lane];
        float d0 = (float(t_v[v_base + v]) - simd_sum(dot(s, k0))) * gb.y;
        s = fma(float4(d0), k0, s);
        float4 k1 = t_qk4[qk_base + 64 + lane];
        float d1 = (float(t_v[v_base + 64 + v]) - simd_sum(dot(s, k1))) * gb.z;
        s = fma(float4(d1), k1, s);
        float4 k2 = t_qk4[qk_base + 96 + lane];
        float d2 = (float(t_v[v_base + 128 + v]) - simd_sum(dot(s, k2))) * gb.w;
        s = fma(float4(d2), k2, s);
        float4 qn = t_qk4[qk_base + lane];
        float o = simd_sum(dot(s, qn));
        if (lane == 0) {
            float g = float(gate[(b * NT + t) * H * 64 + h * 64 + v]);
            gdp_u[(b * NT + t) * H * 64 + h * 64 + v] =
                o * (g / (1.0f + metal::precise::exp(-g)));
        }
        if (SAVE_MID) {
            size_t B_sz = size_t(state_in_shape[0]);
            smid4[((size_t(t) * B_sz + size_t(b)) * H * 64 + h * 64 + v) * 32 + lane] = s;
        }
    }
    sout4[st_idx] = s;
"""

_STEP_TREE_BODY = """
    uint h = threadgroup_position_in_grid.x;
    uint v = threadgroup_position_in_grid.y;
    uint b = threadgroup_position_in_grid.z;
    uint lane = thread_index_in_simdgroup;
    size_t st_idx = (size_t(b * H + h) * 64 + v) * 32 + lane;
    const device float4* sin4 = reinterpret_cast<const device float4*>(state_in);
    device float4* smid4 = reinterpret_cast<device float4*>(ssm_mid);
    const device float4* t_qk4 = reinterpret_cast<const device float4*>(t_qk);
    const device float4* t_gb4 = reinterpret_cast<const device float4*>(t_gb);
    float4 root = sin4[st_idx];
    __KEPT_DECL__
    auto run_node = [&](int t, float4 s) -> float4 {
        float4 gb = t_gb4[size_t(b * NT + t) * H + h];
        s *= gb.x;
        size_t qk_base = size_t((b * NT + t) * H + h) * 128;
        size_t v_base = size_t((b * NT + t) * H + h) * 192;
        float4 k0 = t_qk4[qk_base + 32 + lane];
        float d0 = (float(t_v[v_base + v]) - simd_sum(dot(s, k0))) * gb.y;
        s = fma(float4(d0), k0, s);
        float4 k1 = t_qk4[qk_base + 64 + lane];
        float d1 = (float(t_v[v_base + 64 + v]) - simd_sum(dot(s, k1))) * gb.z;
        s = fma(float4(d1), k1, s);
        float4 k2 = t_qk4[qk_base + 96 + lane];
        float d2 = (float(t_v[v_base + 128 + v]) - simd_sum(dot(s, k2))) * gb.w;
        s = fma(float4(d2), k2, s);
        float4 qn = t_qk4[qk_base + lane];
        float o = simd_sum(dot(s, qn));
        if (lane == 0) {
            float g = float(gate[(b * NT + t) * H * 64 + h * 64 + v]);
            gdp_u[(b * NT + t) * H * 64 + h * 64 + v] =
                o * (g / (1.0f + metal::precise::exp(-g)));
        }
        smid4[((size_t(b) * NT + t) * H * 64 + h * 64 + v) * 32 + lane] = s;
        return s;
    };
    __NODE_UNROLL__
"""


def _make_tree_src(max_nodes: int) -> str:
    kept = " ".join(f"float4 k{i} = 0.0f;" for i in range(max_nodes))
    unroll_lines = []
    for i in range(max_nodes):
        cases = " ".join(f"case {j}: s = k{j}; break;" for j in range(i))
        unroll_lines.append(
            f"if ({i} < NT) {{ float4 s = root; switch (parents[{i}]) {{ {cases} default: break; }} k{i} = run_node({i}, s); }}"
        )
    unroll_lines.append(f"(void)k{max_nodes - 1};")
    return _STEP_TREE_BODY.replace("__KEPT_DECL__", kept).replace(
        "__NODE_UNROLL__", "\n    ".join(unroll_lines)
    )


_ONORM_SRC = """
    uint h = threadgroup_position_in_grid.x;
    uint t = threadgroup_position_in_grid.y;
    uint b = threadgroup_position_in_grid.z;
    uint lane = thread_index_in_simdgroup;
    float eps = params[3];
    size_t base = (size_t(b * NT + t) * H + h) * 64;
    float u0 = gdp_u[base + lane];
    float u1 = gdp_u[base + 32 + lane];
    float inv = metal::precise::rsqrt(simd_sum(fma(u0, u0, u1 * u1)) * (1.0f / 64.0f) + eps);
    out[base + lane] = T(u0 * inv * float(ssm_norm[h * 64 + lane]));
    out[base + 32 + lane] = T(u1 * inv * float(ssm_norm[h * 64 + 32 + lane]));
"""


@lru_cache(maxsize=1)
def _kernels():
    k_conv = mx.fast.metal_kernel(
        name="nc_gdp_par_conv",
        input_names=[
            "xq", "xk", "xv", "conv_in", "conv_w",
            "alpha", "dt_bias", "ssm_a", "b_logit", "parents", "params",
        ],
        output_names=["t_qk", "t_v", "t_gb", "conv_out"],
        source=_CONV_SRC,
    )
    k_step_lin = mx.fast.metal_kernel(
        name="nc_gdp_par_step_lin",
        input_names=["t_qk", "t_v", "t_gb", "gate", "state_in"],
        output_names=["gdp_u", "state_out", "ssm_mid"],
        source=_STEP_LIN_SRC,
    )
    k_step_t8 = mx.fast.metal_kernel(
        name="nc_gdp_par_step_tree8",
        input_names=["t_qk", "t_v", "t_gb", "gate", "parents", "state_in"],
        output_names=["gdp_u", "ssm_mid"],
        source=_make_tree_src(8),
    )
    k_step_t16 = mx.fast.metal_kernel(
        name="nc_gdp_par_step_tree16",
        input_names=["t_qk", "t_v", "t_gb", "gate", "parents", "state_in"],
        output_names=["gdp_u", "ssm_mid"],
        source=_make_tree_src(16),
    )
    k_onorm = mx.fast.metal_kernel(
        name="nc_gdp_par_onorm",
        input_names=["gdp_u", "ssm_norm", "params"],
        output_names=["out"],
        source=_ONORM_SRC,
    )
    return k_conv, k_step_lin, k_step_t8, k_step_t16, k_onorm


def gdp_par_ok(
    x: mx.array,
    mask: Optional[mx.array],
    *,
    num_heads: int,
    qk_head_dim: int,
    v_head_dim: int,
    num_householder: int,
    conv_kernel: int,
) -> bool:
    if os.environ.get("GMLX_NEMOCHONK_GDP_PAR", "1") == "0":
        return False
    if mask is not None or x.ndim != 3:
        return False
    B, T, _ = x.shape
    return (
        B >= 1
        and 1 <= T <= 16
        and num_heads >= 1
        and qk_head_dim == 128
        and v_head_dim == 64
        and num_householder == 3
        and conv_kernel == 4
        and x.dtype in (mx.bfloat16, mx.float16)
        and mx.default_device() == mx.gpu
        and mx.metal.is_available()
    )


def gdp_par_fused_block(
    xq: mx.array,
    xk: mx.array,
    xv: mx.array,
    conv_state: Optional[mx.array],
    conv_w: mx.array,
    alpha: mx.array,
    dt_bias: mx.array,
    ssm_a: mx.array,
    b_logit: mx.array,
    gate: mx.array,
    ssm_state: Optional[mx.array],
    ssm_norm: mx.array,
    *,
    decay_min: float,
    q_scale: float,
    l2_eps: float,
    norm_eps: float,
    num_heads: int,
    save_mid: bool = True,
) -> Tuple[mx.array, mx.array, mx.array, Optional[mx.array]]:
    """Parallel (H, DV) 3-stage linear GDP block for ``1 <= NT <= 16``."""
    B, NT, _ = xq.shape
    if B < 1 or not (1 <= NT <= 16):
        raise ValueError(
            f"gdp_par_fused_block expects B>=1, 1<=NT<=16; got B={B}, NT={NT}"
        )
    H = num_heads
    dtype = xq.dtype
    c_all = H * 128 + 3 * H * (128 + 64)
    cs = (
        mx.zeros((B, 3, c_all), dtype=dtype)
        if conv_state is None
        else (conv_state if conv_state.dtype == dtype else conv_state.astype(dtype))
    )
    ss = (
        mx.zeros((B, H, 64, 128), dtype=mx.float32)
        if ssm_state is None
        else (ssm_state if ssm_state.dtype == mx.float32 else ssm_state.astype(mx.float32))
    )
    xq = mx.contiguous(xq)
    xk = mx.contiguous(xk if xk.dtype == dtype else xk.astype(dtype))
    xv = mx.contiguous(xv if xv.dtype == dtype else xv.astype(dtype))
    cs = mx.contiguous(cs)
    cw = mx.contiguous(conv_w if conv_w.dtype == dtype else conv_w.astype(dtype))
    alpha = mx.contiguous(alpha if alpha.dtype == dtype else alpha.astype(dtype))
    dt_bias = mx.contiguous(dt_bias if dt_bias.dtype == mx.float32 else dt_bias.astype(mx.float32))
    ssm_a = mx.contiguous(ssm_a if ssm_a.dtype == mx.float32 else ssm_a.astype(mx.float32))
    b_logit = mx.contiguous(b_logit if b_logit.dtype == dtype else b_logit.astype(dtype))
    gate = mx.contiguous(gate if gate.dtype == dtype else gate.astype(dtype))
    ss = mx.contiguous(ss)
    ssm_norm = mx.contiguous(ssm_norm)
    params = mx.array([decay_min, q_scale, l2_eps, norm_eps], dtype=mx.float32)
    dummy_p = mx.zeros((1,), dtype=mx.int32)

    k_conv, k_step_lin, _, _, k_onorm = _kernels()
    t_qk, t_v, t_gb, conv_out = k_conv(
        inputs=[xq, xk, xv, cs, cw, alpha, dt_bias, ssm_a, b_logit, dummy_p, params],
        template=[("T", dtype), ("H", H), ("NT", NT), ("IS_TREE", 0)],
        grid=(H * 256, B, 1),
        threadgroup=(256, 1, 1),
        output_shapes=[
            (B, NT, H, 128, 4),
            (B, NT, H, 192),
            (B, NT, H, 4),
            (B, 3, c_all),
        ],
        output_dtypes=[mx.float32, dtype, mx.float32, dtype],
    )
    gdp_u, state_out, ssm_mid = k_step_lin(
        inputs=[t_qk, t_v, t_gb, gate, ss],
        template=[("H", H), ("NT", NT), ("SAVE_MID", int(save_mid))],
        grid=(H * 32, 64, B),
        threadgroup=(32, 1, 1),
        output_shapes=[
            (B, NT, H * 64),
            (B, H, 64, 128),
            (NT if save_mid else 1, B, H, 64, 128),
        ],
        output_dtypes=[mx.float32, mx.float32, mx.float32],
    )
    y = k_onorm(
        inputs=[gdp_u, ssm_norm, params],
        template=[("T", dtype), ("H", H), ("NT", NT)],
        grid=(H * 32, NT, B),
        threadgroup=(32, 1, 1),
        output_shapes=[(B, NT, H * 64)],
        output_dtypes=[dtype],
    )[0]
    return y, conv_out, state_out, (ssm_mid if save_mid else None)


def gdp_tree_fused_block(
    xq: mx.array,
    xk: mx.array,
    xv: mx.array,
    conv_state: Optional[mx.array],
    conv_w: mx.array,
    alpha: mx.array,
    dt_bias: mx.array,
    ssm_a: mx.array,
    b_logit: mx.array,
    gate: mx.array,
    ssm_state: Optional[mx.array],
    ssm_norm: mx.array,
    parents: mx.array,
    *,
    decay_min: float,
    q_scale: float,
    l2_eps: float,
    norm_eps: float,
    num_heads: int,
) -> Tuple[mx.array, mx.array, mx.array]:
    """Tree GDP block for ``B == 1, 1 <= NT <= 16`` with ``-1 <= parents[t] < t``.

    Returns ``(y [1, NT, H*64], conv_tree [1, NT, 3, C_all], ssm_tree [1, NT, H, 64, 128])``.
    Committing an accepted node ``idx`` sets ``conv_state = conv_tree[:, idx]``
    and ``ssm_state = ssm_tree[:, idx]``.
    """
    B, NT, _ = xq.shape
    H = num_heads
    dtype = xq.dtype
    c_all = H * 128 + 3 * H * (128 + 64)
    if B != 1 or not (1 <= NT <= 16):
        raise ValueError(f"gdp_tree_fused_block expects B=1, 1<=NT<=16; got B={B}, NT={NT}")
    cs = (
        mx.zeros((B, 3, c_all), dtype=dtype)
        if conv_state is None
        else (conv_state if conv_state.dtype == dtype else conv_state.astype(dtype))
    )
    ss = (
        mx.zeros((B, H, 64, 128), dtype=mx.float32)
        if ssm_state is None
        else (ssm_state if ssm_state.dtype == mx.float32 else ssm_state.astype(mx.float32))
    )
    par_i = mx.contiguous(parents.astype(mx.int32).reshape(NT))
    if mx.default_device() != mx.gpu or not mx.metal.is_available() or dtype not in (mx.bfloat16, mx.float16):
        return gdp_tree_fallback(
            xq, xk, xv, cs, conv_w, alpha, dt_bias, ssm_a, b_logit, gate, ss, ssm_norm, par_i,
            decay_min=decay_min, q_scale=q_scale, l2_eps=l2_eps, norm_eps=norm_eps, num_heads=H,
        )

    xq = mx.contiguous(xq)
    xk = mx.contiguous(xk if xk.dtype == dtype else xk.astype(dtype))
    xv = mx.contiguous(xv if xv.dtype == dtype else xv.astype(dtype))
    cs = mx.contiguous(cs)
    cw = mx.contiguous(conv_w if conv_w.dtype == dtype else conv_w.astype(dtype))
    alpha = mx.contiguous(alpha if alpha.dtype == dtype else alpha.astype(dtype))
    dt_bias = mx.contiguous(dt_bias if dt_bias.dtype == mx.float32 else dt_bias.astype(mx.float32))
    ssm_a = mx.contiguous(ssm_a if ssm_a.dtype == mx.float32 else ssm_a.astype(mx.float32))
    b_logit = mx.contiguous(b_logit if b_logit.dtype == dtype else b_logit.astype(dtype))
    gate = mx.contiguous(gate if gate.dtype == dtype else gate.astype(dtype))
    ss = mx.contiguous(ss)
    ssm_norm = mx.contiguous(ssm_norm)
    params = mx.array([decay_min, q_scale, l2_eps, norm_eps], dtype=mx.float32)

    k_conv, _, k_step_t8, k_step_t16, k_onorm = _kernels()
    t_qk, t_v, t_gb, conv_tree = k_conv(
        inputs=[xq, xk, xv, cs, cw, alpha, dt_bias, ssm_a, b_logit, par_i, params],
        template=[("T", dtype), ("H", H), ("NT", NT), ("IS_TREE", 1)],
        grid=(H * 256, 1, 1),
        threadgroup=(256, 1, 1),
        output_shapes=[
            (1, NT, H, 128, 4),
            (1, NT, H, 192),
            (1, NT, H, 4),
            (1, NT, 3, c_all),
        ],
        output_dtypes=[mx.float32, dtype, mx.float32, dtype],
    )
    step_k = k_step_t8 if NT <= 8 else k_step_t16
    gdp_u, ssm_tree = step_k(
        inputs=[t_qk, t_v, t_gb, gate, par_i, ss],
        template=[("H", H), ("NT", NT)],
        grid=(H * 32, 64, 1),
        threadgroup=(32, 1, 1),
        output_shapes=[
            (1, NT, H * 64),
            (1, NT, H, 64, 128),
        ],
        output_dtypes=[mx.float32, mx.float32],
    )
    y = k_onorm(
        inputs=[gdp_u, ssm_norm, params],
        template=[("T", dtype), ("H", H), ("NT", NT)],
        grid=(H * 32, NT, 1),
        threadgroup=(32, 1, 1),
        output_shapes=[(1, NT, H * 64)],
        output_dtypes=[dtype],
    )[0]
    return y, conv_tree, ssm_tree


def gdp_tree_fallback(
    xq: mx.array,
    xk: mx.array,
    xv: mx.array,
    conv_state: mx.array,
    conv_w: mx.array,
    alpha: mx.array,
    dt_bias: mx.array,
    ssm_a: mx.array,
    b_logit: mx.array,
    gate: mx.array,
    ssm_state: mx.array,
    ssm_norm: mx.array,
    parents: mx.array,
    *,
    decay_min: float,
    q_scale: float,
    l2_eps: float,
    norm_eps: float,
    num_heads: int,
) -> Tuple[mx.array, mx.array, mx.array]:
    """Pure-MLX reference tree GDP step for CPU and tests."""
    _, NT, _ = xq.shape
    H = num_heads
    dtype = xq.dtype
    qkv = mx.concatenate([xq, xk, xv], axis=-1).astype(mx.float32)
    cs_f = conv_state.astype(mx.float32)
    cw_f = conv_w.reshape(-1, 4).astype(mx.float32)
    dt_f = dt_bias.astype(mx.float32)
    sa_f = ssm_a.astype(mx.float32)
    nw_f = ssm_norm.astype(mx.float32)
    par_list = [int(p) for p in parents.tolist()]
    Cq, Ck = H * 128, 3 * H * 128

    conv_hist: list[mx.array] = []
    states: list[mx.array] = []
    ys: list[mx.array] = []
    for t in range(NT):
        p = par_list[t]
        prev_c = cs_f if p < 0 else conv_hist[p]
        prev_s = ssm_state.astype(mx.float32) if p < 0 else states[p]
        cur_x = qkv[:, t : t + 1, :]
        win = mx.concatenate([prev_c, cur_x], axis=1)  # [1, 4, C_all]
        conv_hist.append(win[:, 1:, :])
        acc = (win * cw_f.T[None, :, :]).sum(axis=1)  # [1, C_all]
        mixed = nn.silu(acc)
        q = mixed[:, :Cq].reshape(1, H, 128)
        k = mixed[:, Cq : Cq + Ck].reshape(1, 3, H, 128)
        v = mixed[:, Cq + Ck :].reshape(1, 3, H, 64)
        q = q * mx.rsqrt((q * q).sum(axis=-1, keepdims=True) + l2_eps) * q_scale
        k = k * mx.rsqrt((k * k).sum(axis=-1, keepdims=True) + l2_eps)
        sp = nn.softplus(alpha[:, t, :].astype(mx.float32) + dt_f[None, :])
        lg = sp * sa_f[None, :]
        if decay_min < 0.0:
            lg = mx.clip(lg, decay_min, 0.0)
        st = prev_s * mx.exp(lg)[:, :, None, None]
        for u in range(3):
            bv = mx.sigmoid(b_logit[:, t, u * H : (u + 1) * H].astype(mx.float32))
            ku = k[:, u, :, :]
            vu = v[:, u, :, :]
            mem = (st * ku[:, :, None, :]).sum(axis=-1)
            st = st + ((vu - mem) * bv[:, :, None])[:, :, :, None] * ku[:, :, None, :]
        states.append(st)
        o = (st * q[:, :, None, :]).sum(axis=-1)
        g = nn.silu(gate[:, t, :].astype(mx.float32)).reshape(1, H, 64)
        og = o * g
        inv = mx.rsqrt((og * og).mean(axis=-1, keepdims=True) + norm_eps)
        yt = (og * inv).reshape(1, H * 64) * nw_f[None, :]
        ys.append(yt.astype(dtype))

    y = mx.stack(ys, axis=1)
    conv_tree = mx.stack([c.astype(dtype) for c in conv_hist], axis=1)
    ssm_tree = mx.stack(states, axis=1)
    return y, conv_tree, ssm_tree
