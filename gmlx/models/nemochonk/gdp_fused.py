# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Asher Feldman
"""Gated DeltaProduct (GDP) kernels and prefill scan helpers for NemoChonk.

Each GDP token applies one scalar per-head decay ``exp(g)`` followed by ``R``
sequential generalized Householder delta updates ``(k_u, v_u, beta_u)`` on an
fp32 ``[DV, DK]`` state, then reads out ``(S . q) / sqrt(DK)``, gates with
``silu(gate)``, and applies per-head RMSNorm over ``DV`` scaled by
``ssm_norm``.

Two execution paths share identical semantics:
  1. ``gdp_decode_fused_block`` (Metal GPU, ``1 <= T <= 16``, any batch ``B``):
     fuses the causal depthwise conv1d + SiLU on ``(q, k, v)``, L2 norms on
     ``q`` and ``k``, ``softplus`` decay and ``sigmoid`` beta, all ``R``
     Householder updates in register state, ``silu`` output gating, per-head
     RMSNorm, conv tail shift, and per-token intermediate states (for O(1) MTP
     verify rollback) into a single kernel dispatch.
  2. ``gdp_scan`` (prefill and CPU fallback): unfolds each token into ``R``
     virtual gated-delta steps (decay on step 0, query readout on step ``R-1``)
     and routes to ``qwen4_exp.gdn_scan.scan_staged`` on Metal GPU (``B == 1``,
     ``DK == 128``, ``DV % 16 == 0``), ``gated_delta_chunked`` for multi-token
     prefill on CPU or batched GPU, and ``gated_delta_ops`` for 1-token CPU
     decode.
"""

from __future__ import annotations

import os
from typing import Optional, Tuple

import mlx.core as mx
import mlx.nn as nn

from gmlx.eval_guard import guard
from gmlx.models.qwen35.gated_delta import (
    gated_delta_chunked,
    gated_delta_kernel,
    gated_delta_ops,
)
from gmlx.models.qwen4_exp import gdn_scan

_PROBE_NT = 16

_SOURCE = """
    uint tid  = thread_position_in_threadgroup.x;
    uint lane = tid % 32;
    uint sg   = tid / 32;
    uint n    = threadgroup_position_in_grid.z;   // b * H + h
    uint b    = n / H;
    uint h    = n % H;

    constexpr int NPT   = (DK + 31) / 32;
    constexpr int ROWS  = DV / SG;
    constexpr int Cq    = H * DK;
    constexpr int Ck    = R * H * DK;
    constexpr int Cv    = R * H * DV;
    constexpr int C_all = Cq + Ck + Cv;
    constexpr int NS    = KW - 1;

    const float decay_min = params[0];
    const float q_scale   = params[1];
    const float l2_eps    = params[2];
    const float norm_eps  = params[3];

    threadgroup float outbuf[DV];
    threadgroup float red[SG];
    const size_t BH = (size_t)state_in_shape[0] * (size_t)H;
    const device float* st_in  = state_in  + (size_t)n * (size_t)DV * (size_t)DK;
    device float*       st_out = state_out + (size_t)n * (size_t)DV * (size_t)DK;

    __ROWS_DECL__

    for (int t = 0; t < NT; ++t) {
        // ---- q conv + silu + l2 norm + query scale -------------------
        float qn[NPT];
        float qss = 0.0f;
        for (int i = 0; i < NPT; ++i) {
            int dk = int(lane) * NPT + i;
            if (dk < DK) {
                int cq = int(h) * DK + dk;
                float aq = 0.0f;
                for (int j = 0; j < NS; ++j) {
                    int m = t - NS + j;
                    float vq = (m < 0)
                        ? float(conv_in[(int(b) * NS + NS + m) * C_all + cq])
                        : float(xq[(int(b) * NT + m) * Cq + cq]);
                    aq = fma(float(conv_w[cq * KW + j]), vq, aq);
                }
                aq = fma(float(conv_w[cq * KW + NS]),
                         float(xq[(b * NT + t) * Cq + cq]), aq);
                aq = aq / (1.0f + metal::precise::exp(-aq));
                qn[i] = aq;
                qss = fma(aq, aq, qss);
            } else {
                qn[i] = 0.0f;
            }
        }
        qss = simd_sum(qss);
        float qf = metal::precise::rsqrt(qss + l2_eps) * q_scale;
        for (int i = 0; i < NPT; ++i) qn[i] *= qf;

        // ---- scalar per-head decay on the first update ---------------
        float a_val = float(alpha[(b * NT + t) * H + h]) + dt_bias[h];
        float sp = (a_val > 20.0f)
            ? a_val
            : metal::log(1.0f + metal::precise::exp(a_val));
        float log_g = sp * ssm_a[h];
        if (decay_min < 0.0f) {
            log_g = metal::clamp(log_g, decay_min, 0.0f);
        }
        float decay = metal::precise::exp(log_g);

        __DECAY_FIRST__

        // ---- R sequential Householder delta updates ------------------
        for (int u = 0; u < R; ++u) {
            float kn[NPT];
            float kss = 0.0f;
            for (int i = 0; i < NPT; ++i) {
                int dk = int(lane) * NPT + i;
                if (dk < DK) {
                    int ck_loc = (u * H + int(h)) * DK + dk;
                    int ck_all = Cq + ck_loc;
                    float ak = 0.0f;
                    for (int j = 0; j < NS; ++j) {
                        int m = t - NS + j;
                        float vk = (m < 0)
                            ? float(conv_in[(int(b) * NS + NS + m) * C_all + ck_all])
                            : float(xk[(int(b) * NT + m) * Ck + ck_loc]);
                        ak = fma(float(conv_w[ck_all * KW + j]), vk, ak);
                    }
                    ak = fma(float(conv_w[ck_all * KW + NS]),
                             float(xk[(b * NT + t) * Ck + ck_loc]), ak);
                    ak = ak / (1.0f + metal::precise::exp(-ak));
                    kn[i] = ak;
                    kss = fma(ak, ak, kss);
                } else {
                    kn[i] = 0.0f;
                }
            }
            kss = simd_sum(kss);
            float kf = metal::precise::rsqrt(kss + l2_eps);
            for (int i = 0; i < NPT; ++i) kn[i] *= kf;

            float av[ROWS];
            for (int r = 0; r < ROWS; ++r) {
                int dv = int(sg) * ROWS + r;
                int cv_loc = (u * H + int(h)) * DV + dv;
                int cv_all = Cq + Ck + cv_loc;
                float a = 0.0f;
                for (int j = 0; j < NS; ++j) {
                    int m = t - NS + j;
                    float vv = (m < 0)
                        ? float(conv_in[(int(b) * NS + NS + m) * C_all + cv_all])
                        : float(xv[(int(b) * NT + m) * Cv + cv_loc]);
                    a = fma(float(conv_w[cv_all * KW + j]), vv, a);
                }
                a = fma(float(conv_w[cv_all * KW + NS]),
                        float(xv[(b * NT + t) * Cv + cv_loc]), a);
                av[r] = a / (1.0f + metal::precise::exp(-a));
            }

            float bv = float(b_logit[((b * NT + t) * R + u) * H + h]);
            float beta = 1.0f / (1.0f + metal::precise::exp(-bv));

            __HOUSEHOLDER_STEP__
        }

        // ---- readout after update R - 1 + silu gate ------------------
        __READOUT_AND_MID__
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // ---- per-head RMSNorm over DV, scaled by ssm_norm ------------
        constexpr int DV_SG = (DV + 31) / 32;
        constexpr int NORM_SG = (SG < DV_SG) ? SG : DV_SG;
        if (int(sg) < NORM_SG) {
            float ss = 0.0f;
            for (int dv = int(tid); dv < DV; dv += 32 * NORM_SG) {
                ss = fma(outbuf[dv], outbuf[dv], ss);
            }
            ss = simd_sum(ss);
            if (lane == 0) red[sg] = ss;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (int(sg) < NORM_SG) {
            float tot = 0.0f;
            #pragma unroll
            for (int i = 0; i < NORM_SG; ++i) tot += red[i];
            float of = metal::precise::rsqrt(tot / float(DV) + norm_eps);
            for (int dv = int(tid); dv < DV; dv += 32 * NORM_SG) {
                int cg = int(h) * DV + dv;
                y[(b * NT + t) * (H * DV) + cg] =
                    OutT(outbuf[dv] * of * float(ssm_norm[cg]));
            }
        }
        if (NT > 1 && t + 1 < NT) {
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    __ROWS_STORE__

    // ---- conv tails after the NT-token block -------------------------
    if (SG >= 1 + 2 * R) {
        if (sg == 0) {
            for (int i = 0; i < NPT; ++i) {
                int dk = int(lane) * NPT + i;
                if (dk < DK) {
                    int cq = int(h) * DK + dk;
                    for (int j = 0; j < NS; ++j) {
                        int m = NT - NS + j;
                        conv_out[(int(b) * NS + j) * C_all + cq] = (m < 0)
                            ? conv_in[(int(b) * NS + NS + m) * C_all + cq]
                            : xq[(int(b) * NT + m) * Cq + cq];
                    }
                }
            }
        } else if (int(sg) <= R) {
            int u = int(sg) - 1;
            for (int i = 0; i < NPT; ++i) {
                int dk = int(lane) * NPT + i;
                if (dk < DK) {
                    int ck_loc = (u * H + int(h)) * DK + dk;
                    int ck_all = Cq + ck_loc;
                    for (int j = 0; j < NS; ++j) {
                        int m = NT - NS + j;
                        conv_out[(int(b) * NS + j) * C_all + ck_all] = (m < 0)
                            ? conv_in[(int(b) * NS + NS + m) * C_all + ck_all]
                            : xk[(int(b) * NT + m) * Ck + ck_loc];
                    }
                }
            }
        } else if (int(sg) <= 2 * R) {
            int u = int(sg) - 1 - R;
            for (int dv = int(lane); dv < DV; dv += 32) {
                int cv_loc = (u * H + int(h)) * DV + dv;
                int cv_all = Cq + Ck + cv_loc;
                for (int j = 0; j < NS; ++j) {
                    int m = NT - NS + j;
                    conv_out[(int(b) * NS + j) * C_all + cv_all] = (m < 0)
                        ? conv_in[(int(b) * NS + NS + m) * C_all + cv_all]
                        : xv[(int(b) * NT + m) * Cv + cv_loc];
                }
            }
        }
    } else if (sg == 0) {
        for (int i = 0; i < NPT; ++i) {
            int dk = int(lane) * NPT + i;
            if (dk < DK) {
                int cq = int(h) * DK + dk;
                for (int j = 0; j < NS; ++j) {
                    int m = NT - NS + j;
                    conv_out[(int(b) * NS + j) * C_all + cq] = (m < 0)
                        ? conv_in[(int(b) * NS + NS + m) * C_all + cq]
                        : xq[(int(b) * NT + m) * Cq + cq];
                }
                for (int u = 0; u < R; ++u) {
                    int ck_loc = (u * H + int(h)) * DK + dk;
                    int ck_all = Cq + ck_loc;
                    for (int j = 0; j < NS; ++j) {
                        int m = NT - NS + j;
                        conv_out[(int(b) * NS + j) * C_all + ck_all] = (m < 0)
                            ? conv_in[(int(b) * NS + NS + m) * C_all + ck_all]
                            : xk[(int(b) * NT + m) * Ck + ck_loc];
                    }
                }
            }
        }
        for (int dv = int(lane); dv < DV; dv += 32) {
            for (int u = 0; u < R; ++u) {
                int cv_loc = (u * H + int(h)) * DV + dv;
                int cv_all = Cq + Ck + cv_loc;
                for (int j = 0; j < NS; ++j) {
                    int m = NT - NS + j;
                    conv_out[(int(b) * NS + j) * C_all + cv_all] = (m < 0)
                        ? conv_in[(int(b) * NS + NS + m) * C_all + cv_all]
                        : xv[(int(b) * NT + m) * Cv + cv_loc];
                }
            }
        }
    }
"""

_VEC = {
    "__ROWS_DECL__": """float4 s[ROWS];
    for (int r = 0; r < ROWS; ++r)
        s[r] = ((const device float4*)(st_in + (sg * ROWS + r) * DK))[lane];""",
    "__DECAY_FIRST__": """for (int r = 0; r < ROWS; ++r) s[r] *= decay;""",
    "__HOUSEHOLDER_STEP__": """float4 kv = float4(kn[0], kn[1], kn[2], kn[3]);
            for (int r = 0; r < ROWS; ++r) {
                float kv_mem = simd_sum(dot(s[r], kv));
                float delta = (av[r] - kv_mem) * beta;
                s[r] = fma(kv, float4(delta), s[r]);
            }""",
    "__READOUT_AND_MID__": """float4 qv = float4(qn[0], qn[1], qn[2], qn[3]);
        for (int r = 0; r < ROWS; ++r) {
            int dv = int(sg) * ROWS + r;
            float o = simd_sum(dot(s[r], qv));
            if (lane == 0) {
                int cg = int(h) * DV + dv;
                float gv = float(gate[(b * NT + t) * (H * DV) + cg]);
                float gs = gv / (1.0f + metal::precise::exp(-gv));
                outbuf[dv] = o * gs;
            }
            if (t + 1 < NT) {
                ((device float4*)(state_mid + ((size_t)t * BH + (size_t)n) * (size_t)DV * (size_t)DK + (size_t)dv * (size_t)DK))[lane] = s[r];
            }
        }""",
    "__ROWS_STORE__": """for (int r = 0; r < ROWS; ++r)
        ((device float4*)(st_out + (sg * ROWS + r) * DK))[lane] = s[r];""",
}

_SCALAR = {
    "__ROWS_DECL__": """float s[ROWS][NPT];
    for (int r = 0; r < ROWS; ++r)
        for (int i = 0; i < NPT; ++i) {
            int dk = int(lane) * NPT + i;
            s[r][i] = (dk < DK) ? st_in[(sg * ROWS + r) * DK + dk] : 0.0f;
        }""",
    "__DECAY_FIRST__": """for (int r = 0; r < ROWS; ++r)
        for (int i = 0; i < NPT; ++i) s[r][i] *= decay;""",
    "__HOUSEHOLDER_STEP__": """for (int r = 0; r < ROWS; ++r) {
                float kv_mem = 0.0f;
                for (int i = 0; i < NPT; ++i) kv_mem = fma(s[r][i], kn[i], kv_mem);
                kv_mem = simd_sum(kv_mem);
                float delta = (av[r] - kv_mem) * beta;
                for (int i = 0; i < NPT; ++i) s[r][i] = fma(kn[i], delta, s[r][i]);
            }""",
    "__READOUT_AND_MID__": """for (int r = 0; r < ROWS; ++r) {
            int dv = int(sg) * ROWS + r;
            float o = 0.0f;
            for (int i = 0; i < NPT; ++i) o = fma(s[r][i], qn[i], o);
            o = simd_sum(o);
            if (lane == 0) {
                int cg = int(h) * DV + dv;
                float gv = float(gate[(b * NT + t) * (H * DV) + cg]);
                float gs = gv / (1.0f + metal::precise::exp(-gv));
                outbuf[dv] = o * gs;
            }
            if (t + 1 < NT) {
                device float* mid = state_mid + ((size_t)t * BH + (size_t)n) * (size_t)DV * (size_t)DK + (size_t)dv * (size_t)DK;
                for (int i = 0; i < NPT; ++i) {
                    int dk = int(lane) * NPT + i;
                    if (dk < DK) mid[dk] = s[r][i];
                }
            }
        }""",
    "__ROWS_STORE__": """for (int r = 0; r < ROWS; ++r)
        for (int i = 0; i < NPT; ++i) {
            int dk = int(lane) * NPT + i;
            if (dk < DK) st_out[(sg * ROWS + r) * DK + dk] = s[r][i];
        }""",
}

_KERNELS: dict[bool, object] = {}
_SG_FIT: dict = {}
_PARAMS_CACHE: dict[tuple[float, float, float, float], mx.array] = {}


def _params_arr(
    decay_min: float, q_scale: float, l2_eps: float, norm_eps: float
) -> mx.array:
    key = (decay_min, q_scale, l2_eps, norm_eps)
    arr = _PARAMS_CACHE.get(key)
    if arr is None:
        arr = _PARAMS_CACHE[key] = mx.array(key, dtype=mx.float32)
    return arr


def _gdp_fused_enabled() -> bool:
    v = os.environ.get("GMLX_GDP_FUSED")
    return v is None or v.strip().lower() not in ("0", "false", "no", "off")


def _kernel(vec: bool):
    if vec not in _KERNELS:
        src = _SOURCE
        for k, v in (_VEC if vec else _SCALAR).items():
            src = src.replace(k, v)
        _KERNELS[vec] = mx.fast.metal_kernel(
            name="gdp_decode_fused_block" + ("" if vec else "_s"),
            input_names=[
                "xq", "xk", "xv", "conv_in", "conv_w",
                "alpha", "dt_bias", "ssm_a", "b_logit", "gate",
                "state_in", "ssm_norm", "params",
            ],
            output_names=["y", "conv_out", "state_out", "state_mid"],
            source=src,
            header="#include <metal_simdgroup>\nusing namespace metal;\n",
            ensure_row_contiguous=True,
        )
    return _KERNELS[vec]


def _dispatch(vec, sg, inputs, B, NT, H, DK, DV, R, KW, dtype):
    c_all = H * DK + R * H * (DK + DV)
    return _kernel(vec)(
        inputs=inputs,
        template=[
            ("OutT", dtype), ("H", H), ("DK", DK), ("DV", DV),
            ("R", R), ("KW", KW), ("SG", sg), ("NT", NT),
        ],
        grid=(32 * sg, 1, B * H),
        threadgroup=(32 * sg, 1, 1),
        output_shapes=[
            (B, NT, H * DV),
            (B, KW - 1, c_all),
            (B, H, DV, DK),
            (NT - 1, B, H, DV, DK) if NT > 1 else (1,),
        ],
        output_dtypes=[dtype, dtype, mx.float32, mx.float32],
    )


def _launches(vec, sg, H, DK, DV, R, KW, dtype, norm_dt, nts) -> bool:
    cq, ck, cv = H * DK, R * H * DK, R * H * DV
    c_all = cq + ck + cv
    for nt in nts:
        try:
            guard.eval(
                _dispatch(
                    vec,
                    sg,
                    [
                        mx.zeros((1, nt, cq), dtype=dtype),
                        mx.zeros((1, nt, ck), dtype=dtype),
                        mx.zeros((1, nt, cv), dtype=dtype),
                        mx.zeros((1, KW - 1, c_all), dtype=dtype),
                        mx.zeros((c_all, KW, 1), dtype=dtype),
                        mx.zeros((1, nt, H), dtype=dtype),
                        mx.zeros((H,), dtype=mx.float32),
                        mx.zeros((H,), dtype=mx.float32),
                        mx.zeros((1, nt, R * H), dtype=dtype),
                        mx.zeros((1, nt, H * DV), dtype=dtype),
                        mx.zeros((1, H, DV, DK), dtype=mx.float32),
                        mx.zeros((H * DV,), dtype=norm_dt),
                        mx.zeros((4,), dtype=mx.float32),
                    ],
                    1,
                    nt,
                    H,
                    DK,
                    DV,
                    R,
                    KW,
                    dtype,
                ),
                site="nemochonk.gdp_fused._launches",
                owner="scratch",
            )
        except Exception:  # noqa: BLE001
            return False
    return True


def sg_for(dtype, norm_dt, H, DK, DV, R, KW, max_nt: int = _PROBE_NT):
    """Widest simdgroup count this GPU launches for ``(H, DK, DV, R, KW, max_nt)``."""
    key = (str(dtype), str(norm_dt), H, DK, DV, R, KW, max_nt)
    if key in _SG_FIT:
        return _SG_FIT[key]
    from gmlx.load.dtypes import gpu_arch_gen

    nts = (1, max_nt) if max_nt > 1 else (1,)
    gen = gpu_arch_gen()
    sg = 8 if 0 < gen < 15 else 16
    sg = min(sg, DV)
    while sg > 1 and (DV % sg != 0 or (sg & (sg - 1)) != 0):
        sg -= 1
    fit = None
    while sg >= 1:
        if DV % sg == 0 and _launches(
            DK == 128, sg, H, DK, DV, R, KW, dtype, norm_dt, nts
        ):
            fit = sg
            break
        sg //= 2
    _SG_FIT[key] = fit
    return fit


def fused_ok(
    x: mx.array,
    mask: Optional[mx.array],
    cache,
    max_t: int = _PROBE_NT,
    *,
    num_heads: int,
    qk_head_dim: int,
    v_head_dim: int,
    num_householder: int,
    conv_kernel: int,
    norm_dtype: mx.Dtype,
) -> bool:
    if (
        not _gdp_fused_enabled()
        or cache is None
        or mask is not None
        or x.shape[0] < 1
        or x.shape[1] < 1
        or x.shape[1] > max_t
        or getattr(cache, "lengths", None) is not None
        or mx.default_device() != mx.gpu
        or not mx.metal.is_available()
        or x.dtype not in (mx.bfloat16, mx.float16)
    ):
        return False
    return (
        sg_for(
            x.dtype,
            norm_dtype,
            num_heads,
            qk_head_dim,
            v_head_dim,
            num_householder,
            conv_kernel,
            max_t,
        )
        is not None
    )


def gdp_decode_fused_block(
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
    qk_head_dim: int,
    v_head_dim: int,
    num_householder: int,
    conv_kernel: int,
) -> Tuple[mx.array, mx.array, mx.array, mx.array]:
    """Run one fused GDP decode or verify block of ``NT <= 16`` tokens."""
    B, NT, _ = xq.shape
    H, DK, DV, R, KW = (
        num_heads,
        qk_head_dim,
        v_head_dim,
        num_householder,
        conv_kernel,
    )
    dtype = xq.dtype
    c_all = H * DK + R * H * (DK + DV)
    if conv_state is None:
        conv_state = mx.zeros((B, KW - 1, c_all), dtype=dtype)
    elif conv_state.dtype != dtype:
        conv_state = conv_state.astype(dtype)
    if ssm_state is None:
        ssm_state = mx.zeros((B, H, DV, DK), dtype=mx.float32)
    elif ssm_state.dtype != mx.float32:
        ssm_state = ssm_state.astype(mx.float32)
    if xk.dtype != dtype:
        xk = xk.astype(dtype)
    if xv.dtype != dtype:
        xv = xv.astype(dtype)
    if alpha.dtype != dtype:
        alpha = alpha.astype(dtype)
    if dt_bias.dtype != mx.float32:
        dt_bias = dt_bias.astype(mx.float32)
    if ssm_a.dtype != mx.float32:
        ssm_a = ssm_a.astype(mx.float32)
    if b_logit.dtype != dtype:
        b_logit = b_logit.astype(dtype)
    if gate.dtype != dtype:
        gate = gate.astype(dtype)
    sg = sg_for(dtype, ssm_norm.dtype, H, DK, DV, R, KW)
    params = _params_arr(decay_min, q_scale, l2_eps, norm_eps)
    cw = conv_w if conv_w.dtype == dtype else conv_w.astype(dtype)
    return _dispatch(
        DK == 128,
        sg,
        [
            xq, xk, xv, conv_state, cw,
            alpha, dt_bias, ssm_a, b_logit, gate,
            ssm_state, ssm_norm, params,
        ],
        B, NT, H, DK, DV, R, KW, dtype,
    )


def compute_gdp_gates(
    alpha: mx.array,
    dt_bias: mx.array,
    ssm_a: mx.array,
    b_logit: mx.array,
    decay_min: float,
) -> Tuple[mx.array, mx.array]:
    """Return ``(log_g [B, T, H], beta [B, T, R, H])`` in float32."""
    sp = nn.softplus(alpha.astype(mx.float32) + dt_bias.astype(mx.float32))
    log_g = sp * ssm_a.astype(mx.float32)
    if decay_min < 0.0:
        log_g = mx.clip(log_g, decay_min, 0.0)
    beta = mx.sigmoid(b_logit.astype(mx.float32))
    return log_g, beta


def gdp_l2_norm(x: mx.array, eps_over_d: float, scale: float) -> mx.array:
    """``build_gdn_l2_norm(x, eps) * extra_scale`` via ``mx.fast.rms_norm``."""
    return mx.fast.rms_norm(x, None, eps_over_d) * mx.array(scale, dtype=x.dtype)


def gdp_out_norm(
    y: mx.array,
    gate: mx.array,
    ssm_norm: mx.array,
    eps: float,
) -> mx.array:
    """``rms_norm_DV(y * silu(gate)) * ssm_norm``, returning ``gate.dtype``."""
    g = nn.silu(gate.astype(mx.float32)).reshape(y.shape)
    yg = y.astype(mx.float32) * g
    normed = mx.fast.rms_norm(yg, None, eps).reshape(gate.shape)
    return (normed * ssm_norm.astype(mx.float32)).astype(gate.dtype)


def gdp_scan(
    q: mx.array,
    k: mx.array,
    v: mx.array,
    log_g: mx.array,
    beta: mx.array,
    state: Optional[mx.array],
    mask: Optional[mx.array] = None,
    *,
    training: bool = False,
) -> Tuple[mx.array, mx.array]:
    """Run Gated DeltaProduct over ``T`` tokens by unfolding ``R`` substeps.

    Args:
        q: ``[B, T, H, DK]``, already L2-normalized and scaled by ``1/sqrt(DK)``.
        k: ``[B, T, R, H, DK]``, already L2-normalized.
        v: ``[B, T, R, H, DV]``.
        log_g: ``[B, T, H]`` float32 (<= 0).
        beta: ``[B, T, R, H]`` float32 in (0, 1).
        state: ``[B, H, DV, DK]`` float32 or None.
        mask: ``[B, T]`` bool or None.

    Returns:
        ``(y [B, T, H, DV], new_state [B, H, DV, DK])``.
    """
    B, T, R, H, DK = k.shape
    DV = v.shape[-1]
    dt = q.dtype
    if state is None:
        state = mx.zeros((B, H, DV, DK), dtype=mx.float32)

    # Unfold R updates per token into T * R virtual gated-delta steps:
    # decay applies on substep 0, query readout happens on substep R - 1.
    q_pad = mx.concatenate(
        [mx.zeros((B, T, R - 1, H, DK), dtype=dt), q[:, :, None, :, :]],
        axis=2,
    ).reshape(B, T * R, H, DK)
    k_flat = k.reshape(B, T * R, H, DK)
    v_flat = v.reshape(B, T * R, H, DV)

    g_mult = mx.concatenate(
        [mx.exp(log_g)[:, :, None, :], mx.ones((B, T, R - 1, H), dtype=mx.float32)],
        axis=2,
    ).reshape(B, T * R, H)
    beta_flat = beta.reshape(B, T * R, H)

    mask_flat = None
    if mask is not None:
        mask_flat = mx.repeat(mask[:, :, None], R, axis=2).reshape(B, T * R)

    on_gpu = (
        not training
        and mx.default_device() == mx.gpu
        and mx.metal.is_available()
    )
    if (
        on_gpu
        and mask_flat is None
        and gdn_scan.enabled()
        and gdn_scan.supported(q_pad, v_flat, g_mult, state)
    ):
        y_flat, new_state = gdn_scan.scan_staged(
            q_pad, k_flat, v_flat, g_mult, beta_flat, state, tiled=False
        )
    elif on_gpu and DK > 0 and DK % 32 == 0 and (DK // 32) <= 32:
        y_flat, new_state = gated_delta_kernel(
            q_pad, k_flat, v_flat, g_mult, beta_flat, state, mask=mask_flat
        )
    elif T * R > 1:
        y_flat, new_state = gated_delta_chunked(
            q_pad, k_flat, v_flat, g_mult, beta_flat, state, mask=mask_flat
        )
    else:
        y_flat, new_state = gated_delta_ops(
            q_pad, k_flat, v_flat, g_mult, beta_flat, state, mask=mask_flat
        )

    y = y_flat.reshape(B, T, R, H, DV)[:, :, R - 1, :, :]
    return y, new_state
