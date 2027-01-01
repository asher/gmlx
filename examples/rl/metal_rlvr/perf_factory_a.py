"""Compositional Pillar 2 factory (Part A): 72 simdgroup_matrix GEMM + kq-inspired Quantized GEMV tasks.

Every task has a genuine Apple Silicon Metal optimization challenge, a named GPU baseline,
and a continuous speedup reward ladder. Strictly disjoint from locked dev (10) and test_ood (36).
"""

from __future__ import annotations

import math
from typing import Any

import mlx.core as mx
import numpy as np

from .perf_baselines import lazy_metal_kernel
from .prompts import SpeedBenchSpec, TaskSpec, metal_prompt, rng


def _np_silu(x: np.ndarray) -> np.ndarray:
    return (x / (1.0 + np.exp(-np.clip(x, -60.0, 60.0)))).astype(np.float32)


def _np_gelu(x: np.ndarray) -> np.ndarray:
    k = math.sqrt(2.0 / math.pi)
    return (0.5 * x * (1.0 + np.tanh(k * (x + 0.044715 * x * x * x)))).astype(np.float32)


def _np_hardswish(x: np.ndarray) -> np.ndarray:
    return (x * np.clip(x + 3.0, 0.0, 6.0) / 6.0).astype(np.float32)


# =============================================================================
# Reusable Naive Metal Baselines for Factory Part A
# =============================================================================

def _get_bl(name: str, ins: list[str], outs: list[str], src: str) -> Any:
    return lazy_metal_kernel(name=name, input_names=ins, output_names=outs, source=src)


def _make_naive_gemm_bl(
    name: str, *, trans_a: bool = False, trans_b: bool = False, dtype: Any = mx.float32,
    out_dtype: Any = mx.float32, batched: bool = False, epilogue: str = "none",
    extra_ins: list[str] | None = None,
) -> Any:
    ex = extra_ins or []
    ins = ["a", "b", *ex]
    dim_m = ("a_shape[2]" if trans_a else "a_shape[1]") if batched else ("a_shape[1]" if trans_a else "a_shape[0]")
    dim_k = ("a_shape[1]" if trans_a else "a_shape[2]") if batched else ("a_shape[0]" if trans_a else "a_shape[1]")
    dim_n = ("b_shape[1]" if trans_b else "b_shape[2]") if batched else ("b_shape[0]" if trans_b else "b_shape[1]")
    bo = "uint bi = thread_position_in_grid.z;\n" if batched else ""
    a_off = "bi * M * K + " if batched else ""
    b_off = "bi * K * N + " if batched else ""
    o_off = "bi * M * N + " if batched else ""
    a_idx = f"{a_off}k * M + row" if trans_a else f"{a_off}row * K + k"
    b_idx = f"{b_off}col * K + k" if trans_b else f"{b_off}k * N + col"
    cast_in = "(float)" if dtype == mx.float16 else ""
    epi_map = {
        "none": "float yv = acc;",
        "relu": "float yv = metal::max(acc, 0.0f);",
        "silu": "float yv = acc / (1.0f + metal::exp(-acc));",
        "gelu": "float z = metal::clamp(0.7978845608f * (acc + 0.044715f * acc * acc * acc), -15.0f, 15.0f); float yv = 0.5f * acc * (1.0f + metal::tanh(z));",
        "bias": "float yv = acc + bias[col];",
        "bias_relu": "float yv = metal::max(acc + bias[col], 0.0f);",
        "bias_relu2": "float t = metal::max(acc + bias[col], 0.0f); float yv = t * t;",
        "bias_tanh": "float yv = metal::tanh(acc + bias[col]);",
        "bias_silu": "float v = acc + bias[col]; float yv = v / (1.0f + metal::exp(-v));",
        "bias_gelu": "float v = acc + bias[col]; float z = metal::clamp(0.7978845608f * (v + 0.044715f * v * v * v), -15.0f, 15.0f); float yv = 0.5f * v * (1.0f + metal::tanh(z));",
        "bias_softplus": "float v = acc + bias[col]; float yv = (v > 20.0f) ? v : metal::log(1.0f + metal::exp(v));",
        "bias_hardswish": "float v = acc + bias[col]; float yv = v * metal::clamp(v + 3.0f, 0.0f, 6.0f) / 6.0f;",
        "scale": "float yv = acc * cfg[0];",
        "scale_bias": "float yv = acc * cfg[0] + bias[col];",
        "softcap": "float yv = 30.0f * metal::tanh(acc / 30.0f);",
        "clamp6": "float yv = metal::clamp(acc, -6.0f, 6.0f);",
        "res": "float yv = acc + res[row * N + col];",
        "wd": "float yv = acc + cfg[0] * w[row * N + col];",
    }
    cast_out = "(half)" if out_dtype == mx.float16 else ""
    src = (
        f"uint col = thread_position_in_grid.x, row = thread_position_in_grid.y;\n{bo}"
        f"uint M = {dim_m}, K = {dim_k}, N = {dim_n};\n"
        "if (row >= M || col >= N) return;\n"
        f"float acc = 0.0f; for (uint k = 0; k < K; ++k) acc += {cast_in}a[{a_idx}] * {cast_in}b[{b_idx}];\n"
        f"{epi_map[epilogue]}\n"
        f"out[{o_off}row * N + col] = {cast_out}yv;\n"
    )
    kern = _get_bl(name, ins, ["out"], src)

    def _run(*args: Any) -> mx.array:
        a, b = args[0], args[1]
        rest = list(args[2:])
        if batched:
            bs = a.shape[0]
            m = a.shape[2] if trans_a else a.shape[1]
            n = b.shape[1] if trans_b else b.shape[2]
            grid = (((n + 15) // 16) * 16, ((m + 15) // 16) * 16, bs)
            osh = (bs, m, n)
        else:
            m = a.shape[1] if trans_a else a.shape[0]
            n = b.shape[0] if trans_b else b.shape[1]
            grid = (((n + 15) // 16) * 16, ((m + 15) // 16) * 16, 1)
            osh = (m, n)
        in_arrs = [a, b]
        for x in rest:
            in_arrs.append(x if isinstance(x, mx.array) else mx.array([float(x)], dtype=mx.float32))
        return kern(inputs=in_arrs, grid=grid, threadgroup=(16, 16, 1), output_shapes=[osh], output_dtypes=[out_dtype])[0]

    return _run


def _sg32_gemm_ref(
    fn_name: str, kname: str, *, trans_a: bool = False, trans_b: bool = False,
    f16_in: bool = False, f16_out: bool = False, batched: bool = False,
    epilogue: str = "none", sig_extra: str = "", in_extra: list[str] | None = None,
    prep_extra: str = "", call_extra: str = "",
) -> str:
    """Clean address-space-safe 32x32x32 simdgroup_matrix Metal GEMM reference generator."""
    in_names = ["a", "b", *(in_extra or [])]
    ty_s = "half" if f16_in else "float"
    zero_s = "(half)0.0h" if f16_in else "0.0f"
    sg_ty = "simdgroup_half8x8" if f16_in else "simdgroup_float8x8"
    dim_m = ("a_shape[2]" if trans_a else "a_shape[1]") if batched else ("a_shape[1]" if trans_a else "a_shape[0]")
    dim_k = ("a_shape[1]" if trans_a else "a_shape[2]") if batched else ("a_shape[0]" if trans_a else "a_shape[1]")
    dim_n = ("b_shape[1]" if trans_b else "b_shape[2]") if batched else ("b_shape[0]" if trans_b else "b_shape[1]")
    bo = "uint bi = threadgroup_position_in_grid.z, a_off = bi * M * K, b_off = bi * K * N, o_off = bi * M * N;\n" if batched else "uint a_off = 0, b_off = 0, o_off = 0;\n"

    if trans_a:
        a_load = (
            "    uint r = tid >> 2, c = (tid & 3) * 8;\n"
            "    if (k0 + r < K && bm + c + 7 < M) {\n"
            "        uint ia = a_off + (k0 + r) * M + bm + c;\n"
            "        for (uint j = 0; j < 8; ++j) As[c + j][r] = a[ia + j];\n"
            "    } else {\n"
            f"        for (uint j = 0; j < 8; ++j) As[c + j][r] = (k0 + r < K && bm + c + j < M) ? a[a_off + (k0 + r) * M + bm + c + j] : {zero_s};\n"
            "    }\n"
        )
    else:
        a_load = (
            "    uint r = tid >> 2, c = (tid & 3) * 8;\n"
            "    if (bm + BM <= M && k0 + BK <= K) {\n"
            "        uint ia = a_off + (bm + r) * K + k0 + c;\n"
            "        for (uint j = 0; j < 8; ++j) As[r][c + j] = a[ia + j];\n"
            "    } else {\n"
            f"        for (uint j = 0; j < 8; ++j) As[r][c + j] = (bm + r < M && k0 + c + j < K) ? a[a_off + (bm + r) * K + k0 + c + j] : {zero_s};\n"
            "    }\n"
        )

    if trans_b:
        b_load = (
            "    if (bn + r < N && k0 + c + 7 < K) {\n"
            "        uint ib = b_off + (bn + r) * K + k0 + c;\n"
            "        for (uint j = 0; j < 8; ++j) Bs[c + j][r] = b[ib + j];\n"
            "    } else {\n"
            f"        for (uint j = 0; j < 8; ++j) Bs[c + j][r] = (bn + r < N && k0 + c + j < K) ? b[b_off + (bn + r) * K + k0 + c + j] : {zero_s};\n"
            "    }\n"
        )
    else:
        b_load = (
            "    if (k0 + BK <= K && bn + BN <= N) {\n"
            "        uint ib = b_off + (k0 + r) * N + bn + c;\n"
            "        for (uint j = 0; j < 8; ++j) Bs[r][c + j] = b[ib + j];\n"
            "    } else {\n"
            f"        for (uint j = 0; j < 8; ++j) Bs[r][c + j] = (k0 + r < K && bn + c + j < N) ? b[b_off + (k0 + r) * N + bn + c + j] : {zero_s};\n"
            "    }\n"
        )

    epi_expr = {
        "none": "Cs[r][c]",
        "relu": "metal::max(Cs[r][c], 0.0f)",
        "silu": "(Cs[r][c] / (1.0f + metal::exp(-Cs[r][c])))",
        "gelu": "(0.5f * Cs[r][c] * (1.0f + metal::tanh(metal::clamp(0.7978845608f * (Cs[r][c] + 0.044715f * Cs[r][c] * Cs[r][c] * Cs[r][c]), -15.0f, 15.0f))))",
        "bias": "Cs[r][c] + bias[bn + c]",
        "bias_relu": "metal::max(Cs[r][c] + bias[bn + c], 0.0f)",
        "bias_relu2": "(metal::max(Cs[r][c] + bias[bn + c], 0.0f) * metal::max(Cs[r][c] + bias[bn + c], 0.0f))",
        "bias_tanh": "metal::tanh(Cs[r][c] + bias[bn + c])",
        "bias_silu": "((Cs[r][c] + bias[bn + c]) / (1.0f + metal::exp(-(Cs[r][c] + bias[bn + c]))))",
        "bias_gelu": "(0.5f * (Cs[r][c] + bias[bn + c]) * (1.0f + metal::tanh(metal::clamp(0.7978845608f * ((Cs[r][c] + bias[bn + c]) + 0.044715f * (Cs[r][c] + bias[bn + c]) * (Cs[r][c] + bias[bn + c]) * (Cs[r][c] + bias[bn + c])), -15.0f, 15.0f))))",
        "bias_softplus": "(((Cs[r][c] + bias[bn + c]) > 20.0f) ? (Cs[r][c] + bias[bn + c]) : metal::log(1.0f + metal::exp(Cs[r][c] + bias[bn + c])))",
        "bias_hardswish": "((Cs[r][c] + bias[bn + c]) * metal::clamp((Cs[r][c] + bias[bn + c]) + 3.0f, 0.0f, 6.0f) / 6.0f)",
        "scale": "(Cs[r][c] * cfg[0])",
        "scale_bias": "(Cs[r][c] * cfg[0] + bias[bn + c])",
        "softcap": "(30.0f * metal::tanh(Cs[r][c] / 30.0f))",
        "clamp6": "metal::clamp(Cs[r][c], -6.0f, 6.0f)",
        "res": "(Cs[r][c] + res[o_off + (bm + r) * N + bn + c])",
        "wd": "(Cs[r][c] + cfg[0] * w[(bm + r) * N + bn + c])",
    }[epilogue]
    cast_out = "(half)" if f16_out else ""
    out_dt = "mx.float16" if f16_out else "mx.float32"

    if epilogue == "none" and not f16_out:
        cs_decl = ""
        store_src = (
            "if (bm + BM <= M && bn + BN <= N) {\n"
            "    simdgroup_store(acc[0][0], &out[o_off + (bm + sg_r) * N + bn + sg_c], N);\n"
            "    simdgroup_store(acc[0][1], &out[o_off + (bm + sg_r) * N + bn + sg_c + 8], N);\n"
            "    simdgroup_store(acc[1][0], &out[o_off + (bm + sg_r + 8) * N + bn + sg_c], N);\n"
            "    simdgroup_store(acc[1][1], &out[o_off + (bm + sg_r + 8) * N + bn + sg_c + 8], N);\n"
            "} else {\n"
            "    threadgroup float Cs[BM][BN];\n"
            "    simdgroup_store(acc[0][0], &Cs[sg_r][sg_c], 32); simdgroup_store(acc[0][1], &Cs[sg_r][sg_c + 8], 32);\n"
            "    simdgroup_store(acc[1][0], &Cs[sg_r + 8][sg_c], 32); simdgroup_store(acc[1][1], &Cs[sg_r + 8][sg_c + 8], 32);\n"
            "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
            "    for (uint idx = tid; idx < 1024; idx += 128) { uint r = idx / 32, c = idx % 32; if (bm + r < M && bn + c < N) out[o_off + (bm + r) * N + bn + c] = Cs[r][c]; }\n"
            "}\n"
        )
    else:
        cs_decl = "threadgroup float Cs[BM][BN];\n"
        store_src = (
            "simdgroup_store(acc[0][0], &Cs[sg_r][sg_c], 32); simdgroup_store(acc[0][1], &Cs[sg_r][sg_c + 8], 32);\n"
            "simdgroup_store(acc[1][0], &Cs[sg_r + 8][sg_c], 32); simdgroup_store(acc[1][1], &Cs[sg_r + 8][sg_c + 8], 32);\n"
            "threadgroup_barrier(mem_flags::mem_threadgroup);\n"
            "for (uint idx = tid; idx < 1024; idx += 128) {\n"
            "    uint r = idx / 32, c = idx % 32;\n"
            f"    if (bm + r < M && bn + c < N) out[o_off + (bm + r) * N + bn + c] = {cast_out}({epi_expr});\n"
            "}\n"
        )

    m_py = ("ac.shape[2]" if trans_a else "ac.shape[1]") if batched else ("ac.shape[1]" if trans_a else "ac.shape[0]")
    n_py = ("bc.shape[1]" if trans_b else "bc.shape[2]") if batched else ("bc.shape[0]" if trans_b else "bc.shape[1]")
    grid_py = "(((n + 31) // 32) * 128, (m + 31) // 32, ac.shape[0])" if batched else "(((n + 31) // 32) * 128, (m + 31) // 32, 1)"
    osh_py = "[(ac.shape[0], m, n)]" if batched else "[(m, n)]"

    return (
        "import mlx.core as mx\n\n"
        "_SRC = '''\n"
        "constexpr uint BM = 32, BN = 32, BK = 32;\n"
        "uint tid = thread_position_in_threadgroup.x, sg = tid >> 5;\n"
        "uint sg_r = (sg >> 1) * 16, sg_c = (sg & 1) * 16;\n"
        "uint bm = threadgroup_position_in_grid.y * BM, bn = threadgroup_position_in_grid.x * BN;\n"
        f"uint M = {dim_m}, K = {dim_k}, N = {dim_n};\n"
        f"{bo}"
        f"threadgroup {ty_s} As[BM][BK]; threadgroup {ty_s} Bs[BK][BN];\n"
        "simdgroup_float8x8 acc[2][2];\n"
        "acc[0][0] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f); acc[0][1] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);\n"
        "acc[1][0] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f); acc[1][1] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);\n"
        "for (uint k0 = 0; k0 < K; k0 += BK) {\n"
        f"{a_load}{b_load}"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    for (uint kk = 0; kk < BK; kk += 8) {\n"
        f"        {sg_ty} ma0, ma1, mb0, mb1;\n"
        "        simdgroup_load(ma0, &As[sg_r][kk], BK); simdgroup_load(ma1, &As[sg_r + 8][kk], BK);\n"
        "        simdgroup_load(mb0, &Bs[kk][sg_c], BN); simdgroup_load(mb1, &Bs[kk][sg_c + 8], BN);\n"
        "        simdgroup_multiply_accumulate(acc[0][0], ma0, mb0, acc[0][0]); simdgroup_multiply_accumulate(acc[0][1], ma0, mb1, acc[0][1]);\n"
        "        simdgroup_multiply_accumulate(acc[1][0], ma1, mb0, acc[1][0]); simdgroup_multiply_accumulate(acc[1][1], ma1, mb1, acc[1][1]);\n"
        "    }\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "}\n"
        f"{cs_decl}{store_src}'''\n"
        f"_K = mx.fast.metal_kernel(name='{kname}', input_names={in_names!r}, output_names=['out'], header='#include <metal_simdgroup_matrix>\\n', source=_SRC)\n\n"
        f"def {fn_name}(a: mx.array, b: mx.array{sig_extra}) -> mx.array:\n"
        f"    ac, bc = mx.contiguous(a), mx.contiguous(b); m, n = {m_py}, {n_py}\n"
        f"{prep_extra}"
        f"    return _K(inputs=[ac, bc{call_extra}], grid={grid_py}, threadgroup=(128, 1, 1), output_shapes={osh_py}, output_dtypes=[{out_dt}])[0]\n"
    )


def _build_gemm_task(
    tid: str, split: str, fn_name: str, kname: str, desc: str, *,
    seed: int, trans_a: bool = False, trans_b: bool = False,
    f16_in: bool = False, f16_out: bool = False, batched: bool = False,
    epilogue: str = "none", target_speedup: float = 2.40,
) -> TaskSpec:
    in_dt = mx.float16 if f16_in else mx.float32
    out_dt = mx.float16 if f16_out else mx.float32
    np_in = np.float16 if f16_in else np.float32
    np_out = np.float16 if f16_out else np.float32
    has_bias = epilogue.startswith("bias") or epilogue == "scale_bias"
    has_cfg = epilogue in ("scale", "scale_bias", "wd")
    has_res = epilogue == "res"
    has_w = epilogue == "wd"

    extra_ins: list[str] = []
    sig_extra = ""
    prep_extra = ""
    call_extra = ""
    if has_bias:
        extra_ins.append("bias")
        sig_extra += ", bias: mx.array"
        prep_extra += "    bic = mx.contiguous(bias)\n"
        call_extra += ", bic"
    if has_res:
        extra_ins.append("res")
        sig_extra += ", res: mx.array"
        prep_extra += "    rc = mx.contiguous(res)\n"
        call_extra += ", rc"
    if has_w:
        extra_ins.append("w")
        sig_extra += ", w: mx.array"
        prep_extra += "    wc = mx.contiguous(w)\n"
        call_extra += ", wc"
    if has_cfg:
        pname = "wd" if has_w else "scale"
        extra_ins.append("cfg")
        sig_extra += f", {pname}: float"
        prep_extra += f"    cfg = mx.array([float({pname})], dtype=mx.float32)\n"
        call_extra += ", cfg"

    bl_fn = _make_naive_gemm_bl(
        f"bl_{kname}", trans_a=trans_a, trans_b=trans_b, dtype=in_dt,
        out_dtype=out_dt, batched=batched, epilogue=epilogue, extra_ins=extra_ins,
    )

    def _apply_epi_np(c: np.ndarray, bias: np.ndarray | None = None, res: np.ndarray | None = None, w: np.ndarray | None = None, sc: float = 1.0) -> np.ndarray:
        if epilogue == "none":
            out = c
        elif epilogue == "relu":
            out = np.maximum(c, 0.0)
        elif epilogue == "silu":
            out = _np_silu(c)
        elif epilogue == "gelu":
            out = _np_gelu(c)
        elif epilogue == "bias":
            out = c + bias[None, :]
        elif epilogue == "bias_relu":
            out = np.maximum(c + bias[None, :], 0.0)
        elif epilogue == "bias_relu2":
            out = np.maximum(c + bias[None, :], 0.0) ** 2
        elif epilogue == "bias_tanh":
            out = np.tanh(c + bias[None, :])
        elif epilogue == "bias_silu":
            out = _np_silu(c + bias[None, :])
        elif epilogue == "bias_gelu":
            out = _np_gelu(c + bias[None, :])
        elif epilogue == "bias_softplus":
            out = np.logaddexp(0.0, c + bias[None, :])
        elif epilogue == "bias_hardswish":
            out = _np_hardswish(c + bias[None, :])
        elif epilogue == "scale":
            out = c * sc
        elif epilogue == "scale_bias":
            out = c * sc + bias[None, :]
        elif epilogue == "softcap":
            out = 30.0 * np.tanh(c / 30.0)
        elif epilogue == "clamp6":
            out = np.clip(c, -6.0, 6.0)
        elif epilogue == "res":
            out = c + res
        elif epilogue == "wd":
            out = c + sc * w
        else:
            raise ValueError(epilogue)
        return out.astype(np_out)

    def _mk() -> list[dict[str, Any]]:
        g = rng(seed)
        cases = []
        sh_list = [(1, 7, 5, 9), (3, 19, 37, 29), (4, 35, 33, 41)] if batched else [(1, 7, 5), (19, 37, 29), (65, 67, 71)]
        for idx_c, dims in enumerate(sh_list):
            if batched:
                bs, m, k, n = dims
                a_sh = (bs, k, m) if trans_a else (bs, m, k)
                b_sh = (bs, n, k) if trans_b else (bs, k, n)
                a_np = (g.standard_normal(a_sh) * (0.08 if f16_in else 0.2)).astype(np_in)
                b_np = (g.standard_normal(b_sh) * (0.08 if f16_in else 0.2)).astype(np_in)
                af = a_np.astype(np.float32).transpose(0, 2, 1) if trans_a else a_np.astype(np.float32)
                bf = b_np.astype(np.float32).transpose(0, 2, 1) if trans_b else b_np.astype(np.float32)
                c_np = af @ bf
                args_list: list[Any] = [mx.array(a_np), mx.array(b_np)]
                exp = _apply_epi_np(c_np)
                work = bs * m * n
            else:
                m, k, n = dims
                a_sh = (k, m) if trans_a else (m, k)
                b_sh = (n, k) if trans_b else (k, n)
                a_np = (g.standard_normal(a_sh) * (0.08 if f16_in else 0.2)).astype(np_in)
                b_np = (g.standard_normal(b_sh) * (0.08 if f16_in else 0.2)).astype(np_in)
                af = a_np.astype(np.float32).T if trans_a else a_np.astype(np.float32)
                bf = b_np.astype(np.float32).T if trans_b else b_np.astype(np.float32)
                c_np = af @ bf
                args_list = [mx.array(a_np), mx.array(b_np)]
                bi_np = g.standard_normal((n,)).astype(np.float32) * 0.3 if has_bias else None
                rs_np = g.standard_normal((m, n)).astype(np.float32) * 0.2 if has_res else None
                w_np = g.standard_normal((m, n)).astype(np.float32) * 0.2 if has_w else None
                sc_val = (0.35, 0.75, 1.25)[idx_c]
                if has_bias:
                    args_list.append(mx.array(bi_np))
                if has_res:
                    args_list.append(mx.array(rs_np))
                if has_w:
                    args_list.append(mx.array(w_np))
                if has_cfg:
                    args_list.append(sc_val)
                exp = _apply_epi_np(c_np, bias=bi_np, res=rs_np, w=w_np, sc=sc_val)
                work = m * n
            tol = 3e-2 if (f16_in or f16_out) else 1.5e-3
            cases.append({"args": tuple(args_list), "expected": mx.array(exp), "rtol": tol, "atol": tol, "min_parallel_work": work})
        return cases

    def _bench_args(i: int) -> tuple[Any, ...]:
        sc_init = 0.05 if f16_in else 0.1
        if batched:
            bs, m, k, n = 8, 512, 512, 512
            a_sh = (bs, k, m) if trans_a else (bs, m, k)
            b_sh = (bs, n, k) if trans_b else (bs, k, n)
            return (
                (mx.random.normal(a_sh, key=mx.random.key(seed * 10 + i)) * sc_init).astype(in_dt),
                (mx.random.normal(b_sh, key=mx.random.key(seed * 10 + 100 + i)) * sc_init).astype(in_dt),
            )
        m, k, n = 1024, 1024, 1024
        a_sh = (k, m) if trans_a else (m, k)
        b_sh = (n, k) if trans_b else (k, n)
        out: list[Any] = [
            (mx.random.normal(a_sh, key=mx.random.key(seed * 10 + i)) * sc_init).astype(in_dt),
            (mx.random.normal(b_sh, key=mx.random.key(seed * 10 + 100 + i)) * sc_init).astype(in_dt),
        ]
        if has_bias:
            out.append(mx.random.normal((n,), key=mx.random.key(seed * 10 + 200 + i)) * 0.2)
        if has_res:
            out.append(mx.random.normal((m, n), key=mx.random.key(seed * 10 + 250 + i)) * 0.1)
        if has_w:
            out.append(mx.random.normal((m, n), key=mx.random.key(seed * 10 + 280 + i)) * 0.1)
        if has_cfg:
            out.append(0.5)
        return tuple(out)

    bl_label = f"naive scalar Metal {'FP16 ' if f16_in else ''}{'batched ' if batched else ''}GEMM"
    ref = _sg32_gemm_ref(
        fn_name, kname, trans_a=trans_a, trans_b=trans_b, f16_in=f16_in, f16_out=f16_out,
        batched=batched, epilogue=epilogue, sig_extra=sig_extra, in_extra=extra_ins,
        prep_extra=prep_extra, call_extra=call_extra,
    )
    return TaskSpec(
        tid, split, "metal", "perf_gemm", fn_name,
        metal_prompt(tid, f"{fn_name}(a: mx.array, b: mx.array{sig_extra}) -> mx.array", desc,
                     speed_target=target_speedup, speed_baseline=bl_label, continuous_speed=True),
        _mk, ref, require_threadgroup_mem=True,
        speed_bench=SpeedBenchSpec(
            make_args=_bench_args, ref_mlx=bl_fn, target_speedup=target_speedup, min_speedup=1.00,
            baseline_label=bl_label, continuous_reward=True, compile_ref=False,
            chain_arg_idx=0, n_buf=3, steps=4, rounds=4,
        ),
    )


def _build_dual_gemm_task(tid: str, split: str, fn_name: str, kname: str, act: str, seed: int) -> TaskSpec:
    act_msl = {
        "gelu": "float u = 0.7978845608f * (gv + 0.044715f * gv * gv * gv); float agv = 0.5f * gv * (1.0f + metal::tanh(u));",
        "relu": "float agv = metal::max(gv, 0.0f);",
        "relu2": "float p = metal::max(gv, 0.0f); float agv = p * p;",
        "tanh": "float agv = metal::tanh(gv);",
    }[act]
    act_np = {
        "gelu": _np_gelu,
        "relu": lambda z: np.maximum(z, 0.0),
        "relu2": lambda z: np.maximum(z, 0.0) ** 2,
        "tanh": np.tanh,
    }[act]
    act_desc = {"gelu": "gelu_tanh", "relu": "relu", "relu2": "relu(z)^2", "tanh": "tanh"}[act]

    bl_k = _get_bl(
        f"bl_{kname}", ["x", "wg", "wu"], ["out"],
        "uint col = thread_position_in_grid.x, row = thread_position_in_grid.y;\n"
        "uint M = x_shape[0], K = x_shape[1], N = wg_shape[0]; if (row >= M || col >= N) return;\n"
        "float gv = 0.0f, uv = 0.0f; for (uint k = 0; k < K; ++k) { float xv = x[row * K + k]; gv += xv * wg[col * K + k]; uv += xv * wu[col * K + k]; }\n"
        f"{act_msl} out[row * N + col] = agv * uv;\n",
    )

    def _bl(x: mx.array, wg: mx.array, wu: mx.array) -> mx.array:
        m, n = x.shape[0], wg.shape[0]
        return bl_k(inputs=[x, wg, wu], grid=(((n + 15) // 16) * 16, ((m + 15) // 16) * 16, 1), threadgroup=(16, 16, 1), output_shapes=[(m, n)], output_dtypes=[mx.float32])[0]

    def _mk() -> list[dict[str, Any]]:
        g = rng(seed)
        cases = []
        for m, k, n in [(1, 7, 5), (19, 37, 29), (35, 67, 41)]:
            x, wg, wu = g.standard_normal((m, k)).astype(np.float32) * 0.2, g.standard_normal((n, k)).astype(np.float32) * 0.2, g.standard_normal((n, k)).astype(np.float32) * 0.2
            cases.append({"args": (mx.array(x), mx.array(wg), mx.array(wu)), "expected": mx.array((act_np(x @ wg.T) * (x @ wu.T)).astype(np.float32)), "rtol": 1.5e-3, "atol": 1.5e-3, "min_parallel_work": m * n})
        return cases

    ref = (
        "import mlx.core as mx\n\n"
        "_SRC = '''\n"
        "constexpr uint BM = 32, BN = 32, BK = 32;\n"
        "uint tid = thread_position_in_threadgroup.x, sg = tid >> 5;\n"
        "uint sg_r = (sg >> 1) * 16, sg_c = (sg & 1) * 16;\n"
        "uint bm = threadgroup_position_in_grid.y * BM, bn = threadgroup_position_in_grid.x * BN;\n"
        "uint M = x_shape[0], K = x_shape[1], N = wg_shape[0];\n"
        "threadgroup float Xs[BM][BK]; threadgroup float Bs[BK][BN];\n"
        "simdgroup_float8x8 ag[2][2], au[2][2];\n"
        "for (uint i = 0; i < 2; ++i) for (uint j = 0; j < 2; ++j) { ag[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f); au[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f); }\n"
        "for (uint k0 = 0; k0 < K; k0 += BK) {\n"
        "    uint r = tid >> 2, c = (tid & 3) * 8;\n"
        "    if (bm + BM <= M && k0 + BK <= K) { uint ix = (bm + r) * K + k0 + c; for (uint j = 0; j < 8; ++j) Xs[r][c + j] = x[ix + j]; }\n"
        "    else { for (uint j = 0; j < 8; ++j) Xs[r][c + j] = (bm + r < M && k0 + c + j < K) ? x[(bm + r) * K + k0 + c + j] : 0.0f; }\n"
        "    if (bn + r < N && k0 + c + 7 < K) { uint ig = (bn + r) * K + k0 + c; for (uint j = 0; j < 8; ++j) Bs[c + j][r] = wg[ig + j]; }\n"
        "    else { for (uint j = 0; j < 8; ++j) Bs[c + j][r] = (bn + r < N && k0 + c + j < K) ? wg[(bn + r) * K + k0 + c + j] : 0.0f; }\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    for (uint kk = 0; kk < BK; kk += 8) {\n"
        "        simdgroup_float8x8 mx0, mx1, mb0, mb1;\n"
        "        simdgroup_load(mx0, &Xs[sg_r][kk], BK); simdgroup_load(mx1, &Xs[sg_r + 8][kk], BK);\n"
        "        simdgroup_load(mb0, &Bs[kk][sg_c], BN); simdgroup_load(mb1, &Bs[kk][sg_c + 8], BN);\n"
        "        simdgroup_multiply_accumulate(ag[0][0], mx0, mb0, ag[0][0]); simdgroup_multiply_accumulate(ag[0][1], mx0, mb1, ag[0][1]);\n"
        "        simdgroup_multiply_accumulate(ag[1][0], mx1, mb0, ag[1][0]); simdgroup_multiply_accumulate(ag[1][1], mx1, mb1, ag[1][1]);\n"
        "    }\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    if (bn + r < N && k0 + c + 7 < K) { uint iu = (bn + r) * K + k0 + c; for (uint j = 0; j < 8; ++j) Bs[c + j][r] = wu[iu + j]; }\n"
        "    else { for (uint j = 0; j < 8; ++j) Bs[c + j][r] = (bn + r < N && k0 + c + j < K) ? wu[(bn + r) * K + k0 + c + j] : 0.0f; }\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    for (uint kk = 0; kk < BK; kk += 8) {\n"
        "        simdgroup_float8x8 mx0, mx1, mb0, mb1;\n"
        "        simdgroup_load(mx0, &Xs[sg_r][kk], BK); simdgroup_load(mx1, &Xs[sg_r + 8][kk], BK);\n"
        "        simdgroup_load(mb0, &Bs[kk][sg_c], BN); simdgroup_load(mb1, &Bs[kk][sg_c + 8], BN);\n"
        "        simdgroup_multiply_accumulate(au[0][0], mx0, mb0, au[0][0]); simdgroup_multiply_accumulate(au[0][1], mx0, mb1, au[0][1]);\n"
        "        simdgroup_multiply_accumulate(au[1][0], mx1, mb0, au[1][0]); simdgroup_multiply_accumulate(au[1][1], mx1, mb1, au[1][1]);\n"
        "    }\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "}\n"
        "simdgroup_store(ag[0][0], &Xs[sg_r][sg_c], BN); simdgroup_store(ag[0][1], &Xs[sg_r][sg_c + 8], BN);\n"
        "simdgroup_store(ag[1][0], &Xs[sg_r + 8][sg_c], BN); simdgroup_store(ag[1][1], &Xs[sg_r + 8][sg_c + 8], BN);\n"
        "simdgroup_store(au[0][0], &Bs[sg_r][sg_c], BN); simdgroup_store(au[0][1], &Bs[sg_r][sg_c + 8], BN);\n"
        "simdgroup_store(au[1][0], &Bs[sg_r + 8][sg_c], BN); simdgroup_store(au[1][1], &Bs[sg_r + 8][sg_c + 8], BN);\n"
        "threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "for (uint idx = tid; idx < 1024; idx += 128) {\n"
        f"    uint r = idx / BN, c = idx % BN; if (bm + r < M && bn + c < N) {{ float gv = Xs[r][c]; {act_msl} out[(bm + r) * N + bn + c] = agv * Bs[r][c]; }}\n"
        "}\n"
        "'''\n"
        f"_K = mx.fast.metal_kernel(name='{kname}', input_names=['x', 'wg', 'wu'], output_names=['out'], header='#include <metal_simdgroup_matrix>\\n', source=_SRC)\n\n"
        f"def {fn_name}(x: mx.array, wg: mx.array, wu: mx.array) -> mx.array:\n"
        "    xc, gc, uc = mx.contiguous(x), mx.contiguous(wg), mx.contiguous(wu); m, n = xc.shape[0], gc.shape[0]\n"
        "    return _K(inputs=[xc, gc, uc], grid=(((n + 31) // 32) * 128, (m + 31) // 32, 1), threadgroup=(128, 1, 1), output_shapes=[(m, n)], output_dtypes=[mx.float32])[0]\n"
    )
    return TaskSpec(
        tid, split, "metal", "perf_gemm", fn_name,
        metal_prompt(
            tid, f"{fn_name}(x: mx.array, wg: mx.array, wu: mx.array) -> mx.array",
            f"Fuse dual linear projections `{act_desc}(X @ Wg^T) * (X @ Wu^T)` for float32 `x` `(M, K)`, `wg` `(N, K)`, `wu` `(N, K)` in one `simdgroup_float8x8` tiled Metal kernel.",
            speed_target=1.60, speed_baseline="naive scalar Metal dual GLU GEMM", continuous_speed=True,
        ),
        _mk, ref, require_threadgroup_mem=True,
        speed_bench=SpeedBenchSpec(
            make_args=lambda i: (
                mx.random.normal((512, 1024), dtype=mx.float32, key=mx.random.key(seed * 10 + i)) * 0.1,
                mx.random.normal((1024, 1024), dtype=mx.float32, key=mx.random.key(seed * 10 + 50 + i)) * 0.1,
                mx.random.normal((1024, 1024), dtype=mx.float32, key=mx.random.key(seed * 10 + 90 + i)) * 0.1,
            ),
            ref_mlx=_bl, target_speedup=1.60, min_speedup=1.00,
            baseline_label="naive scalar Metal dual GLU GEMM", continuous_reward=True, compile_ref=False,
            chain_arg_idx=0, n_buf=3, steps=4, rounds=4,
        ),
    )


def _build_q4_gemv_variant(
    tid: str, split: str, fn_name: str, kname: str, *,
    group: int = 32, symmetric: bool = False, epilogue: str = "none",
    with_rmsnorm: bool = False, seed: int, target_speedup: float = 4.0,
) -> TaskSpec:
    has_bias = epilogue.startswith("bias")
    has_res = epilogue == "res"
    epi_msl = {
        "none": "out[row] = t;",
        "bias": "out[row] = t + out_bias[row];",
        "bias_relu": "out[row] = metal::max(t + out_bias[row], 0.0f);",
        "bias_gelu": "float v = t + out_bias[row]; float z = metal::clamp(0.7978845608f * (v + 0.044715f * v * v * v), -15.0f, 15.0f); out[row] = 0.5f * v * (1.0f + metal::tanh(z));",
        "bias_silu": "float v = t + out_bias[row]; out[row] = v / (1.0f + metal::exp(-v));",
        "res": "out[row] = t + res[row];",
    }[epilogue]
    g_shift = {32: 5, 64: 6, 128: 7}[group]

    def _ref_mlx(*args: mx.array) -> mx.array:
        idx = 0
        qp = args[idx]
        idx += 1
        sc = args[idx]
        idx += 1
        bi = None
        if not symmetric:
            bi = args[idx]
            idx += 1
        x = args[idx]
        idx += 1
        if with_rmsnorm:
            nw = args[idx]
            idx += 1
            x = mx.fast.rms_norm(x[None, :], nw, 1e-6)[0]
        extra = args[idx] if idx < len(args) else None
        m, kp = qp.shape
        k = kp * 2
        lo = (qp & 0x0F).astype(mx.float32)
        hi = ((qp >> 4) & 0x0F).astype(mx.float32)
        q = mx.stack([lo, hi], axis=-1).reshape(m, k // group, group)
        w = ((q - 8.0) * sc[:, :, None] if symmetric else (q * sc[:, :, None] + bi[:, :, None])).reshape(m, k)
        z = mx.sum(w * x[None, :], axis=1)
        if epilogue == "none":
            return z
        if epilogue == "bias":
            return z + extra
        if epilogue == "bias_relu":
            return mx.maximum(z + extra, 0.0)
        if epilogue == "bias_gelu":
            v = z + extra
            return 0.5 * v * (1.0 + mx.tanh(0.7978845608 * (v + 0.044715 * v * v * v)))
        if epilogue == "bias_silu":
            v = z + extra
            return v * mx.sigmoid(v)
        return z + extra

    def _mk() -> list[dict[str, Any]]:
        g = rng(seed)
        cases = []
        for m, k in [(1, group), (13, max(128, group * 2)), (9, max(256, group * 4))]:
            qr = g.integers(0, 16, size=(m, k), dtype=np.uint8)
            pk = (qr[:, 0::2] | (qr[:, 1::2] << 4)).astype(np.uint8)
            sc = g.uniform(0.02, 0.12, size=(m, k // group)).astype(np.float32)
            bi = g.uniform(-0.3, 0.3, size=(m, k // group)).astype(np.float32) if not symmetric else None
            x = g.standard_normal((k,)).astype(np.float32) * 0.4
            nw = g.uniform(0.5, 1.5, size=(k,)).astype(np.float32) if with_rmsnorm else None
            xv = (x / np.sqrt(np.mean(x * x) + 1e-6)) * nw if with_rmsnorm else x
            w = (qr.astype(np.float32) - 8.0) * np.repeat(sc, group, axis=1) if symmetric else (qr.astype(np.float32) * np.repeat(sc, group, axis=1) + np.repeat(bi, group, axis=1))
            z = w @ xv
            ex = g.standard_normal((m,)).astype(np.float32) * 0.2 if (has_bias or has_res) else None
            if epilogue == "none":
                y = z
            elif epilogue in ("bias", "res"):
                y = z + ex
            elif epilogue == "bias_relu":
                y = np.maximum(z + ex, 0.0)
            elif epilogue == "bias_gelu":
                y = _np_gelu(z + ex)
            else:
                y = _np_silu(z + ex)
            ar: list[Any] = [mx.array(pk), mx.array(sc)]
            if not symmetric:
                ar.append(mx.array(bi))
            ar.append(mx.array(x))
            if with_rmsnorm:
                ar.append(mx.array(nw))
            if ex is not None:
                ar.append(mx.array(ex))
            cases.append({"args": tuple(ar), "expected": mx.array(y.astype(np.float32)), "rtol": 1.5e-3, "atol": 1.5e-3, "min_parallel_work": m * k, "reduce_dim": k})
        return cases

    in_names = ["q_packed", "scales"] + ([] if symmetric else ["biases"]) + ["x"] + (["norm_w"] if with_rmsnorm else []) + (["out_bias"] if has_bias else (["res"] if has_res else []))
    sig = f"{fn_name}(" + ", ".join(f"{nm}: mx.array" for nm in in_names) + ") -> mx.array"
    dq_expr = "((float)q - 8.0f) * sc" if symmetric else "((float)q * sc + bi)"
    bi_line = "" if symmetric else "float bi = biases[sbase + g]; "
    x_access = "(x[k_idx] * inv_rms * norm_w[k_idx])" if with_rmsnorm else "x[k_idx]"
    rms_pre = (
        "float rms_s = 0.0f; for (uint kk = lid; kk < K; kk += tgs) { float xv = x[kk]; rms_s += xv * xv; }\n"
        "rms_s = simd_sum(rms_s); threadgroup float rsm[8]; if (lane == 0) rsm[sg] = rms_s;\n"
        "threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "float rtot = 0.0f; for (uint i = 0; i < nsg; ++i) rtot += rsm[i];\n"
        "float inv_rms = metal::rsqrt(rtot / (float)K + 1e-6f);\n"
        "threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        if with_rmsnorm else ""
    )
    sub_iters = group // 32
    ref = (
        "import mlx.core as mx\n\n"
        "_SRC = '''\n"
        "uint row = threadgroup_position_in_grid.x, lid = thread_position_in_threadgroup.x, tgs = threads_per_threadgroup.x;\n"
        "uint Kp = q_packed_shape[1], K = Kp * 2, ng = scales_shape[1], sg = lid >> 5, lane = lid & 31, nsg = tgs >> 5;\n"
        "uint base = row * Kp, sbase = row * ng;\n"
        f"{rms_pre}"
        "float acc = 0.0f;\n"
        "for (uint g = sg; g < ng; g += nsg) {\n"
        f"    float sc = scales[sbase + g]; {bi_line}uint kb = g << {g_shift};\n"
        f"    for (uint sub = 0; sub < {sub_iters}u; ++sub) {{\n"
        "        uint k_idx = kb + (sub << 5) + lane;\n"
        "        uchar b = q_packed[base + (k_idx >> 1)];\n"
        "        uint q = (k_idx & 1u) ? ((b >> 4) & 0x0Fu) : (b & 0x0Fu);\n"
        f"        acc += ({dq_expr}) * {x_access};\n"
        "    }\n"
        "}\n"
        "acc = simd_sum(acc); threadgroup float sm[8]; if (lane == 0) sm[sg] = acc;\n"
        "threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        f"if (lid == 0) {{ float t = 0.0f; for (uint i = 0; i < nsg; ++i) t += sm[i]; {epi_msl} }}\n"
        "'''\n"
        f"_K = mx.fast.metal_kernel(name='{kname}', input_names={in_names!r}, output_names=['out'], source=_SRC)\n\n"
        f"def {sig}:\n"
        f"    ins = [mx.contiguous(a) for a in ({', '.join(in_names)})]; m, ng = ins[0].shape[0], ins[1].shape[1]\n"
        "    tg = min(256, max(32, ng * 32))\n"
        "    return _K(inputs=ins, grid=(m * tg, 1, 1), threadgroup=(tg, 1, 1), output_shapes=[(m,)], output_dtypes=[mx.float32])[0]\n"
    )

    def _b_args(i: int) -> tuple[mx.array, ...]:
        m, k = 2048, 4096
        ng = k // group
        out: list[mx.array] = [
            mx.random.randint(0, 256, (m, k // 2), dtype=mx.uint8, key=mx.random.key(seed * 10 + i)),
            mx.random.uniform(0.01, 0.08, (m, ng), dtype=mx.float32, key=mx.random.key(seed * 10 + 20 + i)),
        ]
        if not symmetric:
            out.append(mx.random.uniform(-0.2, 0.2, (m, ng), dtype=mx.float32, key=mx.random.key(seed * 10 + 40 + i)))
        out.append(mx.random.normal((k,), dtype=mx.float32, key=mx.random.key(seed * 10 + 60 + i)) * 0.1)
        if with_rmsnorm:
            out.append(mx.random.uniform(0.5, 1.5, (k,), dtype=mx.float32, key=mx.random.key(seed * 10 + 75 + i)))
        if has_bias or has_res:
            out.append(mx.random.normal((m,), dtype=mx.float32, key=mx.random.key(seed * 10 + 90 + i)) * 0.1)
        return tuple(out)

    chain_idx = 2 if symmetric else 3
    q_desc = f"symmetric 4-bit `(q - 8) * scales[m, k//{group}]`" if symmetric else f"affine 4-bit `q * scales[m, k//{group}] + biases[m, k//{group}]`"
    rm_desc = "pre-applying RMSNorm (`eps=1e-6`, weight `norm_w`) to `x` inside the kernel, " if with_rmsnorm else ""
    ep_desc = {
        "none": "", "bias": " + `out_bias`", "bias_relu": " + `out_bias` followed by ReLU",
        "bias_gelu": " + `out_bias` followed by tanh-GELU", "bias_silu": " + `out_bias` followed by SiLU",
        "res": " + `res`",
    }[epilogue]
    desc = (
        f"Fuse {rm_desc}{q_desc} group-{group} nibble-packed dequantization (low nibble = even k, high nibble = odd k) "
        f"and matvec `W @ x`{ep_desc} in one parallel SIMD Metal kernel (`K % {group} == 0`, up to `4096`)."
    )
    return TaskSpec(
        tid, split, "metal", "perf_quant", fn_name,
        metal_prompt(tid, sig, desc, speed_target=target_speedup, speed_baseline="mx.compile dequantize-then-matmul MLX", continuous_speed=True),
        _mk, ref, require_parallel_reduce=True,
        speed_bench=SpeedBenchSpec(
            make_args=_b_args, ref_mlx=_ref_mlx, target_speedup=target_speedup, min_speedup=1.00,
            baseline_label="mx.compile dequantize-then-matmul MLX", continuous_reward=True,
            chain_arg_idx=chain_idx, n_buf=4, steps=6, rounds=4,
        ),
    )


def _build_q8_gemv_variant(
    tid: str, split: str, fn_name: str, kname: str, *,
    group: int = 32, affine: bool = False, epilogue: str = "none",
    with_rmsnorm: bool = False, seed: int, target_speedup: float = 1.8,
) -> TaskSpec:
    has_bias = epilogue.startswith("bias")
    has_res = epilogue == "res"
    g_shift = {32: 5, 64: 6}[group]
    sub_iters = group // 32
    epi_msl = {
        "none": "out[row] = t;",
        "bias": "out[row] = t + out_bias[row];",
        "bias_relu": "out[row] = metal::max(t + out_bias[row], 0.0f);",
        "bias_gelu": "float v = t + out_bias[row]; float z = metal::clamp(0.7978845608f * (v + 0.044715f * v * v * v), -15.0f, 15.0f); out[row] = 0.5f * v * (1.0f + metal::tanh(z));",
        "res": "out[row] = t + res[row];",
    }[epilogue]

    def _ref_mlx(*args: mx.array) -> mx.array:
        idx = 0
        wq = args[idx]
        idx += 1
        sc = args[idx]
        idx += 1
        bi = args[idx] if affine else None
        if affine:
            idx += 1
        x = args[idx]
        idx += 1
        if with_rmsnorm:
            nw = args[idx]
            idx += 1
            x = mx.fast.rms_norm(x[None, :], nw, 1e-6)[0]
        extra = args[idx] if idx < len(args) else None
        m, k = wq.shape
        q = wq.astype(mx.float32).reshape(m, k // group, group)
        w = (q * sc[:, :, None] + bi[:, :, None] if affine else q * sc[:, :, None]).reshape(m, k)
        z = mx.sum(w * x[None, :], axis=1)
        if epilogue == "none":
            return z
        if epilogue in ("bias", "res"):
            return z + extra
        if epilogue == "bias_relu":
            return mx.maximum(z + extra, 0.0)
        v = z + extra
        return 0.5 * v * (1.0 + mx.tanh(0.7978845608 * (v + 0.044715 * v * v * v)))

    def _mk() -> list[dict[str, Any]]:
        g = rng(seed)
        cases = []
        for m, k in [(1, group), (13, max(128, group * 2)), (9, 256)]:
            wq = g.integers(-127, 128, size=(m, k), dtype=np.int8)
            sc = g.uniform(0.01, 0.08, size=(m, k // group)).astype(np.float32)
            bi = g.uniform(-0.2, 0.2, size=(m, k // group)).astype(np.float32) if affine else None
            x = g.standard_normal((k,)).astype(np.float32) * 0.4
            nw = g.uniform(0.5, 1.5, size=(k,)).astype(np.float32) if with_rmsnorm else None
            xv = (x / np.sqrt(np.mean(x * x) + 1e-6)) * nw if with_rmsnorm else x
            w = wq.astype(np.float32) * np.repeat(sc, group, axis=1) + (np.repeat(bi, group, axis=1) if affine else 0.0)
            z = w @ xv
            ex = g.standard_normal((m,)).astype(np.float32) * 0.2 if (has_bias or has_res) else None
            y = z if epilogue == "none" else (z + ex if epilogue in ("bias", "res") else (np.maximum(z + ex, 0.0) if epilogue == "bias_relu" else _np_gelu(z + ex)))
            ar: list[Any] = [mx.array(wq), mx.array(sc)]
            if affine:
                ar.append(mx.array(bi))
            ar.append(mx.array(x))
            if with_rmsnorm:
                ar.append(mx.array(nw))
            if ex is not None:
                ar.append(mx.array(ex))
            cases.append({"args": tuple(ar), "expected": mx.array(y.astype(np.float32)), "rtol": 1.5e-3, "atol": 1.5e-3, "min_parallel_work": m * k, "reduce_dim": k})
        return cases

    in_names = ["w_q8", "scales"] + (["biases"] if affine else []) + ["x"] + (["norm_w"] if with_rmsnorm else []) + (["out_bias"] if has_bias else (["res"] if has_res else []))
    sig = f"{fn_name}(" + ", ".join(f"{nm}: mx.array" for nm in in_names) + ") -> mx.array"
    bi_line = "float bi = biases[so + g]; " if affine else ""
    dq_expr = "((float)w_q8[ro + k] * sc + bi)" if affine else "((float)w_q8[ro + k] * sc)"
    x_access = "(x[k] * inv_rms * norm_w[k])" if with_rmsnorm else "x[k]"
    rms_pre = (
        "float rms_s = 0.0f; for (uint kk = lid; kk < K; kk += tgs) { float xv = x[kk]; rms_s += xv * xv; }\n"
        "rms_s = simd_sum(rms_s); threadgroup float rsm[8]; if (lane == 0) rsm[sg] = rms_s;\n"
        "threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "float rtot = 0.0f; for (uint i = 0; i < nsg; ++i) rtot += rsm[i];\n"
        "float inv_rms = metal::rsqrt(rtot / (float)K + 1e-6f);\n"
        "threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        if with_rmsnorm else ""
    )
    ref = (
        "import mlx.core as mx\n\n"
        "_SRC = '''\n"
        "uint row = threadgroup_position_in_grid.x, lid = thread_position_in_threadgroup.x, tgs = threads_per_threadgroup.x;\n"
        "uint K = w_q8_shape[1], ng = scales_shape[1], sg = lid >> 5, lane = lid & 31, nsg = tgs >> 5;\n"
        "uint ro = row * K, so = row * ng;\n"
        f"{rms_pre}float acc = 0.0f;\n"
        "for (uint g = sg; g < ng; g += nsg) {\n"
        f"    float sc = scales[so + g]; {bi_line}\n"
        f"    for (uint sub = 0; sub < {sub_iters}u; ++sub) {{ uint k = (g << {g_shift}) + (sub << 5) + lane; acc += {dq_expr} * {x_access}; }}\n"
        "}\n"
        "acc = simd_sum(acc); threadgroup float sm[8]; if (lane == 0) sm[sg] = acc;\n"
        "threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        f"if (lid == 0) {{ float t = 0.0f; for (uint i = 0; i < nsg; ++i) t += sm[i]; {epi_msl} }}\n"
        "'''\n"
        f"_K = mx.fast.metal_kernel(name='{kname}', input_names={in_names!r}, output_names=['out'], source=_SRC)\n\n"
        f"def {sig}:\n"
        f"    ins = [mx.contiguous(a) for a in ({', '.join(in_names)})]; m, ng = ins[0].shape[0], ins[1].shape[1]\n"
        "    tg = min(256, max(32, ng * 32))\n"
        "    return _K(inputs=ins, grid=(m * tg, 1, 1), threadgroup=(tg, 1, 1), output_shapes=[(m,)], output_dtypes=[mx.float32])[0]\n"
    )

    def _b_args(i: int) -> tuple[mx.array, ...]:
        m, k = 4096, 4096
        ng = k // group
        out: list[mx.array] = [
            mx.random.randint(-127, 128, (m, k), dtype=mx.int8, key=mx.random.key(seed * 10 + i)),
            mx.random.uniform(0.01, 0.08, (m, ng), dtype=mx.float32, key=mx.random.key(seed * 10 + 20 + i)),
        ]
        if affine:
            out.append(mx.random.uniform(-0.2, 0.2, (m, ng), dtype=mx.float32, key=mx.random.key(seed * 10 + 40 + i)))
        out.append(mx.random.normal((k,), dtype=mx.float32, key=mx.random.key(seed * 10 + 60 + i)) * 0.1)
        if with_rmsnorm:
            out.append(mx.random.uniform(0.5, 1.5, (k,), dtype=mx.float32, key=mx.random.key(seed * 10 + 75 + i)))
        if has_bias or has_res:
            out.append(mx.random.normal((m,), dtype=mx.float32, key=mx.random.key(seed * 10 + 90 + i)) * 0.1)
        return tuple(out)

    chain_idx = 3 if affine else 2
    rm_desc = "pre-applying RMSNorm (`eps=1e-6`, weight `norm_w`) to `x` inside the kernel, " if with_rmsnorm else ""
    q_desc = "affine int8 `float(w_q8) * scales + biases`" if affine else "symmetric int8 `float(w_q8) * scales`"
    ep_desc = {"none": "", "bias": " + `out_bias`", "bias_relu": " + `out_bias` + ReLU", "bias_gelu": " + `out_bias` + tanh-GELU", "res": " + `res`"}[epilogue]
    desc = f"Fuse {rm_desc}group-{group} {q_desc} dequantization and matvec `W @ x`{ep_desc} in one parallel SIMD Metal kernel (`K % {group} == 0`, up to `4096`)."
    return TaskSpec(
        tid, split, "metal", "perf_quant", fn_name,
        metal_prompt(tid, sig, desc, speed_target=target_speedup, speed_baseline="mx.compile dequantize-then-matmul MLX", continuous_speed=True),
        _mk, ref, require_parallel_reduce=True,
        speed_bench=SpeedBenchSpec(
            make_args=_b_args, ref_mlx=_ref_mlx, target_speedup=target_speedup, min_speedup=1.00,
            baseline_label="mx.compile dequantize-then-matmul MLX", continuous_reward=True,
            chain_arg_idx=chain_idx, n_buf=4, steps=6, rounds=4,
        ),
    )


def get_perf_factory_a_tasks() -> list[TaskSpec]:
    """Return 72 Pillar 2 tasks: 38 simdgroup_matrix GEMMs + 34 kq-inspired Quantized GEMV/Matmul tasks."""
    tasks: list[TaskSpec] = []

    # =========================================================================
    # A. simdgroup_matrix Tiled GEMMs, Epilogues, Contractions & Quantized GEMMs (38 tasks: 18 sft + 20 rl)
    # =========================================================================
    gemm_specs = [
        # (tid, split, fn, kname, desc, kw)
        ("fp_g_ab_bias", "sft_train", "metal_perf_gemm_ab_bias", "fpg_abb",
         "Compute float32 `A @ B + bias` using `simdgroup_float8x8` tiling.", {"seed": 6001, "epilogue": "bias", "target_speedup": 2.4}),
        ("fp_g_ab_relu", "sft_train", "metal_perf_gemm_ab_relu", "fpg_abr",
         "Compute float32 `relu(A @ B + bias)` using `simdgroup_float8x8` tiling.", {"seed": 6002, "epilogue": "bias_relu", "target_speedup": 2.4}),
        ("fp_g_bt_relu", "sft_train", "metal_perf_gemm_bt_relu", "fpg_btr",
         "Compute float32 `relu(A @ B^T + bias)` using `simdgroup_float8x8` tiling.", {"seed": 6003, "trans_b": True, "epilogue": "bias_relu", "target_speedup": 2.0}),
        ("fp_g_bt_tanh", "sft_train", "metal_perf_gemm_bt_tanh", "fpg_btt",
         "Compute float32 `tanh(A @ B^T + bias)` using `simdgroup_float8x8` tiling.", {"seed": 6004, "trans_b": True, "epilogue": "bias_tanh", "target_speedup": 2.2}),
        ("fp_g_ab_silu", "sft_train", "metal_perf_gemm_ab_silu", "fpg_absl",
         "Compute float32 `silu(A @ B + bias)` using `simdgroup_float8x8` tiling.", {"seed": 6005, "epilogue": "bias_silu", "target_speedup": 2.4}),
        ("fp_g_ab_scale", "sft_train", "metal_perf_gemm_ab_scale", "fpg_absc",
         "Compute float32 `(A @ B) * scale` using `simdgroup_float8x8` tiling.", {"seed": 6006, "epilogue": "scale", "target_speedup": 2.4}),
        ("fp_g_at_bt_f32", "sft_train", "metal_perf_gemm_at_bt_f32", "fpg_atbt",
         "Compute float32 `A^T @ B^T` for `a` `(K, M)` and `b` `(N, K)` using `simdgroup_float8x8` tiling.", {"seed": 6007, "trans_a": True, "trans_b": True, "target_speedup": 2.2}),
        ("fp_g_bgemm_bt", "sft_train", "metal_perf_batched_gemm_bt", "fpg_bgbt",
         "Compute batched float32 `(B, M, K) @ (B, N, K)^T` using `simdgroup_float8x8` tiling.", {"seed": 6008, "trans_b": True, "batched": True, "target_speedup": 2.2}),
        ("fp_g_bt_f16", "sft_train", "metal_perf_gemm_bt_f16", "fpg_bt16",
         "Compute float16 `A @ B^T` (accumulating in float32, returning float16) using `simdgroup_half8x8` + `simdgroup_float8x8`.", {"seed": 6009, "trans_b": True, "f16_in": True, "f16_out": True, "target_speedup": 3.0}),
        ("fp_g_ab_f16_f32", "sft_train", "metal_perf_gemm_f16_to_f32", "fpg_1632",
         "Compute mixed-precision `A @ B` for float16 inputs returning float32 using `simdgroup_half8x8` + `simdgroup_float8x8`.", {"seed": 6010, "f16_in": True, "f16_out": False, "target_speedup": 3.0}),
        ("fp_g_bgemm_f16", "sft_train", "metal_perf_batched_gemm_f16", "fpg_bg16",
         "Compute batched float16 `(B, M, K) @ (B, K, N)` returning float16 using `simdgroup_half8x8` + `simdgroup_float8x8`.", {"seed": 6011, "f16_in": True, "f16_out": True, "batched": True, "target_speedup": 3.0}),
        ("fp_g_ab_relu2", "sft_train", "metal_perf_gemm_ab_relu2", "fpg_abr2",
         "Compute float32 `max(A @ B + bias, 0)^2` using `simdgroup_float8x8` tiling.", {"seed": 6012, "epilogue": "bias_relu2", "target_speedup": 2.0}),
        ("fp_g_bt_softcap", "sft_train", "metal_perf_gemm_bt_softcap", "fpg_btsc",
         "Compute float32 `30 * tanh((A @ B^T) / 30)` using `simdgroup_float8x8` tiling.", {"seed": 6013, "trans_b": True, "epilogue": "softcap", "target_speedup": 2.2}),
        ("fp_g_ab_hswish", "sft_train", "metal_perf_gemm_ab_hardswish", "fpg_abhs",
         "Compute float32 `hardswish(A @ B + bias)` using `simdgroup_float8x8` tiling.", {"seed": 6014, "epilogue": "bias_hardswish", "target_speedup": 2.2}),
        # rl_train GEMMs (16 tasks)
        ("fp_g_ab_gelu", "rl_train", "metal_perf_gemm_ab_gelu", "fpg_abgl",
         "Compute float32 `gelu_tanh(A @ B + bias)` using `simdgroup_float8x8` tiling.", {"seed": 6015, "epilogue": "bias_gelu", "target_speedup": 2.2}),
        ("fp_g_bt_relu2", "rl_train", "metal_perf_gemm_bt_relu2", "fpg_btr2",
         "Compute float32 `max(A @ B^T + bias, 0)^2` (Squared ReLU linear) using `simdgroup_float8x8` tiling.", {"seed": 6016, "trans_b": True, "epilogue": "bias_relu2", "target_speedup": 1.8}),
        ("fp_g_bt_softplus", "rl_train", "metal_perf_gemm_bt_softplus", "fpg_btsp",
         "Compute float32 `softplus(A @ B^T + bias)` using `simdgroup_float8x8` tiling.", {"seed": 6017, "trans_b": True, "epilogue": "bias_softplus", "target_speedup": 2.2}),
        ("fp_g_bt_hswish", "rl_train", "metal_perf_gemm_bt_hardswish", "fpg_bths",
         "Compute float32 `hardswish(A @ B^T + bias)` using `simdgroup_float8x8` tiling.", {"seed": 6018, "trans_b": True, "epilogue": "bias_hardswish", "target_speedup": 2.2}),
        ("fp_g_bt_scale_bias", "rl_train", "metal_perf_gemm_bt_scale_bias", "fpg_btsb",
         "Compute float32 `(A @ B^T) * scale + bias` using `simdgroup_float8x8` tiling.", {"seed": 6019, "trans_b": True, "epilogue": "scale_bias", "target_speedup": 2.2}),
        ("fp_g_ab_clamp6", "rl_train", "metal_perf_gemm_ab_clamp6", "fpg_abc6",
         "Compute float32 `clamp(A @ B, -6, 6)` using `simdgroup_float8x8` tiling.", {"seed": 6020, "epilogue": "clamp6", "target_speedup": 2.2}),
        ("fp_g_ab_softcap", "rl_train", "metal_perf_gemm_ab_softcap", "fpg_absc2",
         "Compute float32 `30 * tanh((A @ B) / 30)` using `simdgroup_float8x8` tiling.", {"seed": 6021, "epilogue": "softcap", "target_speedup": 2.2}),
        ("fp_g_ab_scale_bias", "rl_train", "metal_perf_gemm_ab_scale_bias", "fpg_absb",
         "Compute float32 `(A @ B) * scale + bias` using `simdgroup_float8x8` tiling.", {"seed": 6022, "epilogue": "scale_bias", "target_speedup": 2.2}),
        ("fp_g_bgemm_at_b", "rl_train", "metal_perf_batched_gemm_at_b", "fpg_bgat",
         "Compute batched float32 `(B, K, M)^T @ (B, K, N)` using `simdgroup_float8x8` tiling.", {"seed": 6023, "trans_a": True, "batched": True, "target_speedup": 2.2}),
        ("fp_g_ab_silu_f16", "rl_train", "metal_perf_gemm_ab_silu_f16", "fpg_absl16",
         "Compute float16 `silu(A @ B + bias)` (float16 inputs/output, float32 bias & accumulation) using `simdgroup_half8x8`.", {"seed": 6024, "f16_in": True, "f16_out": True, "epilogue": "bias_silu", "target_speedup": 2.8}),
        ("fp_g_bt_silu_f16", "rl_train", "metal_perf_gemm_bt_silu_f16", "fpg_btsl16",
         "Compute float16 `silu(A @ B^T + bias)` (float16 inputs/output, float32 bias & accumulation) using `simdgroup_half8x8`.", {"seed": 6025, "trans_b": True, "f16_in": True, "f16_out": True, "epilogue": "bias_silu", "target_speedup": 2.8}),
        ("fp_g_ab_tanh_f16", "rl_train", "metal_perf_gemm_ab_tanh_f16", "fpg_abth16",
         "Compute float16 `tanh(A @ B + bias)` (float16 inputs/output, float32 bias & accumulation) using `simdgroup_half8x8`.", {"seed": 6026, "f16_in": True, "f16_out": True, "epilogue": "bias_tanh", "target_speedup": 2.4}),
        ("fp_g_ab_relu_f16", "rl_train", "metal_perf_gemm_ab_relu_f16", "fpg_abrl16",
         "Compute float16 `relu(A @ B + bias)` (float16 inputs/output, float32 bias & accumulation) using `simdgroup_half8x8`.", {"seed": 6027, "f16_in": True, "f16_out": True, "epilogue": "bias_relu", "target_speedup": 2.4}),
        ("fp_g_bt_f16_f32", "rl_train", "metal_perf_gemm_bt_f16_to_f32", "fpg_bt1632",
         "Compute mixed-precision `A @ B^T` for float16 inputs returning float32 using `simdgroup_half8x8` + `simdgroup_float8x8`.", {"seed": 6028, "trans_b": True, "f16_in": True, "f16_out": False, "target_speedup": 2.3}),
        ("fp_g_bgemm_bt_f16", "rl_train", "metal_perf_batched_gemm_bt_f16", "fpg_bgbt16",
         "Compute batched float16 `(B, M, K) @ (B, N, K)^T` returning float16 using `simdgroup_half8x8` + `simdgroup_float8x8`.", {"seed": 6029, "trans_b": True, "f16_in": True, "f16_out": True, "batched": True, "target_speedup": 2.3}),
        ("fp_g_ab_tanh", "rl_train", "metal_perf_gemm_ab_tanh", "fpg_abth",
         "Compute float32 `tanh(A @ B + bias)` using `simdgroup_float8x8` tiling.", {"seed": 6030, "epilogue": "bias_tanh", "target_speedup": 2.2}),
    ]
    for tid, sp, fn, kn, desc, kw in gemm_specs:
        tasks.append(_build_gemm_task(tid, sp, fn, kn, desc, **kw))

    # 4 Additional fused-epilogue & batched simdgroup_matrix GEMMs (2 sft + 2 rl; disjoint from OOD dual-GLU)
    tasks.append(_build_gemm_task(
        "fp_g_ab_softplus", "sft_train", "metal_perf_gemm_ab_softplus", "fpg_absp",
        "Compute float32 `softplus(A @ B + bias)` using `simdgroup_float8x8` tiling.",
        seed=6031, epilogue="bias_softplus", target_speedup=2.2,
    ))
    tasks.append(_build_gemm_task(
        "fp_g_bgemm_silu", "sft_train", "metal_perf_batched_gemm_silu", "fpg_bgsl",
        "Compute batched float32 `silu(A @ B)` on `(B, M, K) @ (B, K, N)` using `simdgroup_float8x8` tiling.",
        seed=6032, batched=True, epilogue="silu", target_speedup=2.2,
    ))
    tasks.append(_build_gemm_task(
        "fp_g_bgemm_relu", "rl_train", "metal_perf_batched_gemm_relu", "fpg_bgrl",
        "Compute batched float32 `relu(A @ B)` on `(B, M, K) @ (B, K, N)` using `simdgroup_float8x8` tiling.",
        seed=6033, batched=True, epilogue="relu", target_speedup=2.2,
    ))
    tasks.append(_build_gemm_task(
        "fp_g_bgemm_gelu", "rl_train", "metal_perf_batched_gemm_gelu", "fpg_bggl",
        "Compute batched float32 `gelu_tanh(A @ B)` on `(B, M, K) @ (B, K, N)` using `simdgroup_float8x8` tiling.",
        seed=6034, batched=True, epilogue="gelu", target_speedup=2.2,
    ))

    # 4 Quantized (Q8) & LoRA-epilogue simdgroup GEMMs (2 sft + 2 rl; no Q4 GEMM overlap with OOD)
    def _build_q8_gemm(tid: str, split: str, fn_name: str, kname: str, seed: int, *, act: str = "none") -> TaskSpec:
        def _mk() -> list[dict[str, Any]]:
            g = rng(seed)
            cs = []
            for m, k, n in [(1, 32, 8), (19, 128, 29), (35, 256, 41)]:
                x = g.standard_normal((m, k)).astype(np.float32) * 0.2
                wq = g.integers(-127, 128, size=(n, k), dtype=np.int8)
                sc = g.uniform(0.01, 0.05, size=(n, k // 32)).astype(np.float32)
                w = wq.astype(np.float32) * np.repeat(sc, 32, axis=1)
                z = (x @ w.T).astype(np.float32)
                if act == "silu":
                    z = _np_silu(z)
                elif act == "relu":
                    z = np.maximum(z, 0.0).astype(np.float32)
                cs.append({"args": (mx.array(x), mx.array(wq), mx.array(sc)), "expected": mx.array(z), "rtol": 2e-3, "atol": 2e-3, "min_parallel_work": m * n})
            return cs

        bl_epi = (
            "out[row * N + col] = acc / (1.0f + metal::exp(-acc));"
            if act == "silu"
            else ("out[row * N + col] = metal::max(acc, 0.0f);" if act == "relu" else "out[row * N + col] = acc;")
        )
        bl_k = _get_bl(
            f"bl_{kname}", ["x", "wq", "sc"], ["out"],
            "uint col = thread_position_in_grid.x, row = thread_position_in_grid.y;\n"
            "uint M = x_shape[0], K = x_shape[1], N = wq_shape[0], ng = sc_shape[1]; if (row >= M || col >= N) return;\n"
            "float acc = 0.0f; for (uint k = 0; k < K; ++k) acc += x[row * K + k] * (float)wq[col * K + k] * sc[col * ng + (k >> 5)];\n"
            f"{bl_epi}\n",
        )
        def bl_fn(x, wq, sc):
            return bl_k(inputs=[x, wq, sc], grid=(((wq.shape[0] + 15) // 16) * 16, ((x.shape[0] + 15) // 16) * 16, 1), threadgroup=(16, 16, 1), output_shapes=[(x.shape[0], wq.shape[0])], output_dtypes=[mx.float32])[0]
        if act == "none":
            q8_store = (
                "if (bm + BM <= M && bn + BN <= N) {\n"
                "    simdgroup_store(acc[0][0], &out[(bm + sg_r) * N + bn + sg_c], N); simdgroup_store(acc[0][1], &out[(bm + sg_r) * N + bn + sg_c + 8], N);\n"
                "    simdgroup_store(acc[1][0], &out[(bm + sg_r + 8) * N + bn + sg_c], N); simdgroup_store(acc[1][1], &out[(bm + sg_r + 8) * N + bn + sg_c + 8], N);\n"
                "} else {\n"
                "    simdgroup_store(acc[0][0], &As[sg_r][sg_c], 32); simdgroup_store(acc[0][1], &As[sg_r][sg_c + 8], 32);\n"
                "    simdgroup_store(acc[1][0], &As[sg_r + 8][sg_c], 32); simdgroup_store(acc[1][1], &As[sg_r + 8][sg_c + 8], 32);\n"
                "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
                "    for (uint idx = tid; idx < 1024; idx += 128) { uint r = idx / 32, c = idx % 32; if (bm + r < M && bn + c < N) out[(bm + r) * N + bn + c] = As[r][c]; }\n"
                "}\n"
            )
        else:
            q8_val = "(v / (1.0f + metal::exp(-v)))" if act == "silu" else "metal::max(v, 0.0f)"
            q8_store = (
                "simdgroup_store(acc[0][0], &As[sg_r][sg_c], 32); simdgroup_store(acc[0][1], &As[sg_r][sg_c + 8], 32);\n"
                "simdgroup_store(acc[1][0], &As[sg_r + 8][sg_c], 32); simdgroup_store(acc[1][1], &As[sg_r + 8][sg_c + 8], 32);\n"
                "threadgroup_barrier(mem_flags::mem_threadgroup);\n"
                f"for (uint idx = tid; idx < 1024; idx += 128) {{ uint r = idx / 32, c = idx % 32; if (bm + r < M && bn + c < N) {{ float v = As[r][c]; out[(bm + r) * N + bn + c] = {q8_val}; }} }}\n"
            )
        ref = (
            "import mlx.core as mx\n\n"
            "_SRC = '''\n"
            "constexpr uint BM = 32, BN = 32, BK = 32;\n"
            "uint tid = thread_position_in_threadgroup.x, sg = tid >> 5;\n"
            "uint sg_r = (sg >> 1) * 16, sg_c = (sg & 1) * 16;\n"
            "uint bm = threadgroup_position_in_grid.y * BM, bn = threadgroup_position_in_grid.x * BN;\n"
            "uint M = x_shape[0], K = x_shape[1], N = wq_shape[0], ng = sc_shape[1];\n"
            "threadgroup float As[BM][BK]; threadgroup float Bs[BK][BN];\n"
            "simdgroup_float8x8 acc[2][2];\n"
            "acc[0][0] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f); acc[0][1] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);\n"
            "acc[1][0] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f); acc[1][1] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);\n"
            "for (uint k0 = 0; k0 < K; k0 += BK) {\n"
            "    uint g = k0 >> 5, r = tid >> 2, c = (tid & 3) * 8;\n"
            "    if (bm + BM <= M && k0 + BK <= K) { uint ix = (bm + r) * K + k0 + c; for (uint j = 0; j < 8; ++j) As[r][c + j] = x[ix + j]; }\n"
            "    else { for (uint j = 0; j < 8; ++j) As[r][c + j] = (bm + r < M && k0 + c + j < K) ? x[(bm + r) * K + k0 + c + j] : 0.0f; }\n"
            "    if (bn + r < N && k0 + c + 7 < K) {\n"
            "        float s = sc[(bn + r) * ng + g]; uint iw = (bn + r) * K + k0 + c;\n"
            "        for (uint j = 0; j < 8; ++j) Bs[c + j][r] = (float)wq[iw + j] * s;\n"
            "    } else { for (uint j = 0; j < 8; ++j) Bs[c + j][r] = (bn + r < N && k0 + c + j < K) ? ((float)wq[(bn + r) * K + k0 + c + j] * sc[(bn + r) * ng + g]) : 0.0f; }\n"
            "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
            "    for (uint kk = 0; kk < BK; kk += 8) {\n"
            "        simdgroup_float8x8 ma0, ma1, mb0, mb1;\n"
            "        simdgroup_load(ma0, &As[sg_r][kk], BK); simdgroup_load(ma1, &As[sg_r + 8][kk], BK);\n"
            "        simdgroup_load(mb0, &Bs[kk][sg_c], BN); simdgroup_load(mb1, &Bs[kk][sg_c + 8], BN);\n"
            "        simdgroup_multiply_accumulate(acc[0][0], ma0, mb0, acc[0][0]); simdgroup_multiply_accumulate(acc[0][1], ma0, mb1, acc[0][1]);\n"
            "        simdgroup_multiply_accumulate(acc[1][0], ma1, mb0, acc[1][0]); simdgroup_multiply_accumulate(acc[1][1], ma1, mb1, acc[1][1]);\n"
            "    }\n"
            "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
            "}\n"
            + q8_store
            + "'''\n"
            f"_K = mx.fast.metal_kernel(name='{kname}', input_names=['x', 'wq', 'sc'], output_names=['out'], header='#include <metal_simdgroup_matrix>\\n', source=_SRC)\n\n"
            f"def {fn_name}(x: mx.array, w_q8: mx.array, scales: mx.array) -> mx.array:\n"
            "    xc, wc, sc = mx.contiguous(x), mx.contiguous(w_q8), mx.contiguous(scales); m, n = xc.shape[0], wc.shape[0]\n"
            "    return _K(inputs=[xc, wc, sc], grid=(((n + 31) // 32) * 128, (m + 31) // 32, 1), threadgroup=(128, 1, 1), output_shapes=[(m, n)], output_dtypes=[mx.float32])[0]\n"
        )
        act_d = {"none": "`X @ W^T`", "silu": "`silu(X @ W^T)`", "relu": "`relu(X @ W^T)`"}[act]
        return TaskSpec(
            tid, split, "metal", "perf_gemm", fn_name,
            metal_prompt(
                tid, f"{fn_name}(x: mx.array, w_q8: mx.array, scales: mx.array) -> mx.array",
                f"Fuse int8 group-32 dequantization into shared memory with `simdgroup_float8x8` GEMM {act_d} for float32 `x` `(M, K)`, int8 `w_q8` `(N, K)`, `scales` `(N, K//32)`.",
                speed_target=2.50, speed_baseline="naive scalar Metal Q8 GEMM", continuous_speed=True,
            ),
            _mk, ref, require_threadgroup_mem=True,
            speed_bench=SpeedBenchSpec(
                make_args=lambda i: (
                    mx.random.normal((256, 1024), dtype=mx.float32, key=mx.random.key(seed * 10 + i)) * 0.1,
                    mx.random.randint(-127, 128, (1024, 1024), dtype=mx.int8, key=mx.random.key(seed * 10 + 30 + i)),
                    mx.random.uniform(0.01, 0.05, (1024, 32), dtype=mx.float32, key=mx.random.key(seed * 10 + 60 + i)),
                ),
                ref_mlx=bl_fn, target_speedup=2.50, min_speedup=1.00,
                baseline_label="naive scalar Metal Q8 GEMM", continuous_reward=True, compile_ref=False,
                chain_arg_idx=0, n_buf=3, steps=4, rounds=4,
            ),
        )

    def _build_q4sym_gemm(tid: str, split: str, fn_name: str, kname: str, with_silu: bool, seed: int) -> TaskSpec:
        def _ref(x: mx.array, qp: mx.array, sc: mx.array) -> mx.array:
            n, kp = qp.shape
            k = kp * 2
            lo, hi = (qp & 0x0F).astype(mx.float32) - 8.0, ((qp >> 4) & 0x0F).astype(mx.float32) - 8.0
            w = (mx.stack([lo, hi], axis=-1).reshape(n, k // 32, 32) * sc[:, :, None]).reshape(n, k)
            z = x @ w.T
            return (z * mx.sigmoid(z)) if with_silu else z

        def _mk() -> list[dict[str, Any]]:
            g = rng(seed)
            cs = []
            for m, k, n in [(1, 32, 8), (19, 128, 29), (35, 256, 41)]:
                x = g.standard_normal((m, k)).astype(np.float32) * 0.2
                qr = g.integers(0, 16, size=(n, k), dtype=np.uint8)
                pk = (qr[:, 0::2] | (qr[:, 1::2] << 4)).astype(np.uint8)
                sc = g.uniform(0.02, 0.08, size=(n, k // 32)).astype(np.float32)
                w = (qr.astype(np.float32) - 8.0) * np.repeat(sc, 32, axis=1)
                z = x @ w.T
                cs.append({"args": (mx.array(x), mx.array(pk), mx.array(sc)), "expected": mx.array((_np_silu(z) if with_silu else z).astype(np.float32)), "rtol": 2e-3, "atol": 2e-3, "min_parallel_work": m * n})
            return cs

        store_blk = (
            "simdgroup_store(acc[0][0], &As[sg_r][sg_c], 32); simdgroup_store(acc[0][1], &As[sg_r][sg_c + 8], 32);\n"
            "simdgroup_store(acc[1][0], &As[sg_r + 8][sg_c], 32); simdgroup_store(acc[1][1], &As[sg_r + 8][sg_c + 8], 32);\n"
            "threadgroup_barrier(mem_flags::mem_threadgroup);\n"
            "for (uint idx = tid; idx < 1024; idx += 128) { uint r = idx / 32, c = idx % 32; if (bm + r < M && bn + c < N) { float v = As[r][c]; out[(bm + r) * N + bn + c] = v / (1.0f + metal::exp(-v)); } }\n"
            if with_silu else
            "if (bm + BM <= M && bn + BN <= N) {\n"
            "    simdgroup_store(acc[0][0], &out[(bm + sg_r) * N + bn + sg_c], N); simdgroup_store(acc[0][1], &out[(bm + sg_r) * N + bn + sg_c + 8], N);\n"
            "    simdgroup_store(acc[1][0], &out[(bm + sg_r + 8) * N + bn + sg_c], N); simdgroup_store(acc[1][1], &out[(bm + sg_r + 8) * N + bn + sg_c + 8], N);\n"
            "} else {\n"
            "    simdgroup_store(acc[0][0], &As[sg_r][sg_c], 32); simdgroup_store(acc[0][1], &As[sg_r][sg_c + 8], 32);\n"
            "    simdgroup_store(acc[1][0], &As[sg_r + 8][sg_c], 32); simdgroup_store(acc[1][1], &As[sg_r + 8][sg_c + 8], 32);\n"
            "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
            "    for (uint idx = tid; idx < 1024; idx += 128) { uint r = idx / 32, c = idx % 32; if (bm + r < M && bn + c < N) out[(bm + r) * N + bn + c] = As[r][c]; }\n"
            "}\n"
        )
        ref = (
            "import mlx.core as mx\n\n"
            "_SRC = '''\n"
            "constexpr uint BM = 32, BN = 32, BK = 32;\n"
            "uint tid = thread_position_in_threadgroup.x, sg = tid >> 5;\n"
            "uint sg_r = (sg >> 1) * 16, sg_c = (sg & 1) * 16;\n"
            "uint bm = threadgroup_position_in_grid.y * BM, bn = threadgroup_position_in_grid.x * BN;\n"
            "uint M = x_shape[0], K = x_shape[1], N = q_packed_shape[0], Kp = K >> 1, ng = scales_shape[1];\n"
            "threadgroup float As[BM][BK]; threadgroup float Bs[BK][BN];\n"
            "simdgroup_float8x8 acc[2][2];\n"
            "acc[0][0] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f); acc[0][1] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);\n"
            "acc[1][0] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f); acc[1][1] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);\n"
            "for (uint k0 = 0; k0 < K; k0 += BK) {\n"
            "    uint g = k0 >> 5, r = tid >> 2, c = (tid & 3) * 8;\n"
            "    if (bm + BM <= M && k0 + BK <= K) { uint ix = (bm + r) * K + k0 + c; for (uint j = 0; j < 8; ++j) As[r][c + j] = x[ix + j]; }\n"
            "    else { for (uint j = 0; j < 8; ++j) As[r][c + j] = (bm + r < M && k0 + c + j < K) ? x[(bm + r) * K + k0 + c + j] : 0.0f; }\n"
            "    for (uint idx = tid; idx < BN * 16; idx += 128) {\n"
            "        uint rr = idx >> 4, p = idx & 15;\n"
            "        if (bn + rr < N) {\n"
            "            uchar b = q_packed[(bn + rr) * Kp + (k0 >> 1) + p]; float sc = scales[(bn + rr) * ng + g];\n"
            "            Bs[p * 2][rr] = ((float)(b & 0x0Fu) - 8.0f) * sc; Bs[p * 2 + 1][rr] = ((float)((b >> 4) & 0x0Fu) - 8.0f) * sc;\n"
            "        } else { Bs[p * 2][rr] = 0.0f; Bs[p * 2 + 1][rr] = 0.0f; }\n"
            "    }\n"
            "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
            "    for (uint kk = 0; kk < BK; kk += 8) {\n"
            "        simdgroup_float8x8 ma0, ma1, mb0, mb1;\n"
            "        simdgroup_load(ma0, &As[sg_r][kk], BK); simdgroup_load(ma1, &As[sg_r + 8][kk], BK);\n"
            "        simdgroup_load(mb0, &Bs[kk][sg_c], BN); simdgroup_load(mb1, &Bs[kk][sg_c + 8], BN);\n"
            "        simdgroup_multiply_accumulate(acc[0][0], ma0, mb0, acc[0][0]); simdgroup_multiply_accumulate(acc[0][1], ma0, mb1, acc[0][1]);\n"
            "        simdgroup_multiply_accumulate(acc[1][0], ma1, mb0, acc[1][0]); simdgroup_multiply_accumulate(acc[1][1], ma1, mb1, acc[1][1]);\n"
            "    }\n"
            "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
            "}\n"
            f"{store_blk}'''\n"
            f"_K = mx.fast.metal_kernel(name='{kname}', input_names=['x', 'q_packed', 'scales'], output_names=['out'], header='#include <metal_simdgroup_matrix>\\n', source=_SRC)\n\n"
            f"def {fn_name}(x: mx.array, q_packed: mx.array, scales: mx.array) -> mx.array:\n"
            "    xc, qc, sc = mx.contiguous(x), mx.contiguous(q_packed), mx.contiguous(scales); m, n = xc.shape[0], qc.shape[0]\n"
            "    return _K(inputs=[xc, qc, sc], grid=(((n + 31) // 32) * 128, (m + 31) // 32, 1), threadgroup=(128, 1, 1), output_shapes=[(m, n)], output_dtypes=[mx.float32])[0]\n"
        )
        ep_txt = " + SiLU" if with_silu else ""
        return TaskSpec(
            tid, split, "metal", "perf_gemm", fn_name,
            metal_prompt(
                tid, f"{fn_name}(x: mx.array, q_packed: mx.array, scales: mx.array) -> mx.array",
                f"Fuse symmetric 4-bit group-32 `(q - 8) * scales[n, k//32]` dequantization into shared memory with `simdgroup_float8x8` GEMM `X @ W^T`{ep_txt} (low nibble = even k, high = odd k).",
                speed_target=2.00, speed_baseline="mx.compile dequantize-then-matmul MLX", continuous_speed=True,
            ),
            _mk, ref, require_threadgroup_mem=True,
            speed_bench=SpeedBenchSpec(
                make_args=lambda i: (
                    mx.random.normal((32, 4096), dtype=mx.float32, key=mx.random.key(seed * 10 + i)) * 0.1,
                    mx.random.randint(0, 256, (4096, 2048), dtype=mx.uint8, key=mx.random.key(seed * 10 + 30 + i)),
                    mx.random.uniform(0.01, 0.05, (4096, 128), dtype=mx.float32, key=mx.random.key(seed * 10 + 60 + i)),
                ),
                ref_mlx=_ref, target_speedup=2.00, min_speedup=1.00,
                baseline_label="mx.compile dequantize-then-matmul MLX", continuous_reward=True,
                chain_arg_idx=0, n_buf=3, steps=4, rounds=4,
            ),
        )

    # kq_lora_epilogue inspired: Y_base + scale * (X @ A^T) @ B^T with small rank R <= 32!
    def _build_lora_epilogue(tid: str, split: str, fn_name: str, kname: str, seed: int) -> TaskSpec:
        bl_k = _get_bl(
            f"bl_{kname}", ["y", "x", "a", "b", "cfg"], ["out"],
            "uint col = thread_position_in_grid.x, row = thread_position_in_grid.y;\n"
            "uint M = x_shape[0], K = x_shape[1], R = a_shape[0], N = b_shape[0]; if (row >= M || col >= N) return;\n"
            "float acc = 0.0f;\n"
            "for (uint r = 0; r < R; ++r) {\n"
            "    float xa = 0.0f; for (uint k = 0; k < K; ++k) xa += x[row * K + k] * a[r * K + k];\n"
            "    acc += xa * b[col * R + r];\n"
            "}\n"
            "out[row * N + col] = y[row * N + col] + cfg[0] * acc;\n",
        )
        def bl_fn(y, x, a, b, sc):
            return bl_k(inputs=[y, x, a, b, mx.array([float(sc)], dtype=mx.float32)], grid=(((b.shape[0] + 15) // 16) * 16, ((x.shape[0] + 15) // 16) * 16, 1), threadgroup=(16, 16, 1), output_shapes=[(x.shape[0], b.shape[0])], output_dtypes=[mx.float32])[0]

        def _mk() -> list[dict[str, Any]]:
            g = rng(seed)
            cs = []
            for m, k, n, r, sc in [(1, 16, 8, 4, 2.0), (13, 64, 29, 8, 1.5), (17, 128, 37, 16, 0.5)]:
                y = g.standard_normal((m, n)).astype(np.float32) * 0.2
                x = g.standard_normal((m, k)).astype(np.float32) * 0.2
                a = g.standard_normal((r, k)).astype(np.float32) * 0.2
                b = g.standard_normal((n, r)).astype(np.float32) * 0.2
                exp = (y + sc * ((x @ a.T) @ b.T)).astype(np.float32)
                cs.append({"args": (mx.array(y), mx.array(x), mx.array(a), mx.array(b), sc), "expected": mx.array(exp), "rtol": 1.5e-3, "atol": 1.5e-3, "min_parallel_work": m * n})
            return cs

        ref = (
            "import mlx.core as mx\n\n"
            "_K1 = mx.fast.metal_kernel(name='" + kname + "_1', input_names=['x', 'a'], output_names=['h'], source='''\n"
            "uint m = threadgroup_position_in_grid.y, r = threadgroup_position_in_grid.x;\n"
            "uint lid = thread_position_in_threadgroup.x, tgs = threads_per_threadgroup.x;\n"
            "uint K = x_shape[1], R = a_shape[0]; float acc = 0.0f;\n"
            "for (uint k = lid; k < K; k += tgs) acc += x[m * K + k] * a[r * K + k];\n"
            "acc = simd_sum(acc); threadgroup float sm[8]; uint sg = lid >> 5, lane = lid & 31, nsg = (tgs + 31) >> 5;\n"
            "if (lane == 0) sm[sg] = acc; threadgroup_barrier(mem_flags::mem_threadgroup);\n"
            "if (lid == 0) { float t = 0.0f; for (uint i = 0; i < nsg; ++i) t += sm[i]; h[m * R + r] = t; }\n"
            "''')\n"
            "_K2 = mx.fast.metal_kernel(name='" + kname + "_2', input_names=['y', 'h', 'b', 'cfg'], output_names=['out'], source='''\n"
            "uint col = thread_position_in_grid.x, row = thread_position_in_grid.y;\n"
            "uint M = y_shape[0], N = y_shape[1], R = h_shape[1]; if (row >= M || col >= N) return;\n"
            "float acc = 0.0f; for (uint r = 0; r < R; ++r) acc += h[row * R + r] * b[col * R + r];\n"
            "out[row * N + col] = y[row * N + col] + cfg[0] * acc;\n"
            "''')\n\n"
            f"def {fn_name}(y: mx.array, x: mx.array, a: mx.array, b: mx.array, scale: float) -> mx.array:\n"
            "    yc, xc, ac, bc = mx.contiguous(y), mx.contiguous(x), mx.contiguous(a), mx.contiguous(b)\n"
            "    m, k = xc.shape; r, n = ac.shape[0], bc.shape[0]\n"
            "    tg1 = min(256, max(32, ((k + 31) // 32) * 32))\n"
            "    h = _K1(inputs=[xc, ac], grid=(r * tg1, m, 1), threadgroup=(tg1, 1, 1), output_shapes=[(m, r)], output_dtypes=[mx.float32])[0]\n"
            "    return _K2(inputs=[yc, h, bc, mx.array([float(scale)], dtype=mx.float32)], grid=(((n + 15) // 16) * 16, ((m + 15) // 16) * 16, 1), threadgroup=(16, 16, 1), output_shapes=[(m, n)], output_dtypes=[mx.float32])[0]\n"
        )
        return TaskSpec(
            tid, split, "metal", "perf_gemm", fn_name,
            metal_prompt(
                tid, f"{fn_name}(y: mx.array, x: mx.array, a: mx.array, b: mx.array, scale: float) -> mx.array",
                "Compute low-rank LoRA epilogue `y + scale * (x @ a^T) @ b^T` for float32 `y` `(M, N)`, `x` `(M, K)`, `a` `(R, K)`, `b` `(N, R)` (`R <= 32`) via a two-stage SIMD-reduced Metal pipeline (avoiding redundant `x @ a^T` recomputation across `N`).",
                speed_target=5.00, speed_baseline="naive fused-loop Metal LoRA epilogue", continuous_speed=True,
            ),
            _mk, ref, require_parallel_reduce=True,
            speed_bench=SpeedBenchSpec(
                make_args=lambda i: (
                    mx.random.normal((16, 2048), dtype=mx.float32, key=mx.random.key(seed * 10 + i)) * 0.1,
                    mx.random.normal((16, 2048), dtype=mx.float32, key=mx.random.key(seed * 10 + 20 + i)) * 0.1,
                    mx.random.normal((16, 2048), dtype=mx.float32, key=mx.random.key(seed * 10 + 40 + i)) * 0.1,
                    mx.random.normal((2048, 16), dtype=mx.float32, key=mx.random.key(seed * 10 + 60 + i)) * 0.1,
                    2.0,
                ),
                ref_mlx=bl_fn, target_speedup=5.00, min_speedup=1.00,
                baseline_label="naive fused-loop Metal LoRA epilogue", continuous_reward=True, compile_ref=False,
                chain_arg_idx=0, n_buf=3, steps=4, rounds=4,
            ),
        )

    tasks.append(_build_q8_gemm("fp_g_sg_q8_gemm", "sft_train", "metal_perf_q8_gemm", "fpg_q8gm", 6035, act="none"))
    tasks.append(_build_q8_gemm("fp_g_sg_q8_silu_gemm", "sft_train", "metal_perf_q8_silu_gemm", "fpg_q8sl", 6036, act="silu"))
    tasks.append(_build_q8_gemm("fp_g_sg_q8_relu_gemm", "rl_train", "metal_perf_q8_relu_gemm", "fpg_q8rl", 6037, act="relu"))
    tasks.append(_build_lora_epilogue("fp_g_lora_epilogue", "rl_train", "metal_perf_lora_epilogue", "fpg_lora", 6038))

    # =========================================================================
    # B. kq-Inspired Bit-Packed Quantized GEMVs, Skinny Verify Matmuls & Packers (34 tasks: 16 sft + 18 rl)
    # =========================================================================
    q4_specs = [
        ("fp_q_q4_g32_plain", "sft_train", "metal_perf_q4_g32_plain", "fpq_432p", {"group": 32, "symmetric": False, "epilogue": "none", "seed": 6101, "target_speedup": 4.0}),
        ("fp_q_q4_g64_plain", "sft_train", "metal_perf_q4_g64_plain", "fpq_464p", {"group": 64, "symmetric": False, "epilogue": "none", "seed": 6102, "target_speedup": 4.0}),
        ("fp_q_q4_g32_relu", "sft_train", "metal_perf_q4_g32_relu", "fpq_432r", {"group": 32, "symmetric": False, "epilogue": "bias_relu", "seed": 6103, "target_speedup": 4.0}),
        ("fp_q_q4_g32_sym", "sft_train", "metal_perf_q4_g32_sym", "fpq_432s", {"group": 32, "symmetric": True, "epilogue": "none", "seed": 6104, "target_speedup": 4.0}),
        ("fp_q_q4_g32_res", "sft_train", "metal_perf_q4_g32_res", "fpq_432rs", {"group": 32, "symmetric": False, "epilogue": "res", "seed": 6105, "target_speedup": 4.0}),
        ("fp_q_rmsnorm_q4", "sft_train", "metal_perf_rmsnorm_q4_gemv", "fpq_rmq4", {"group": 32, "symmetric": False, "epilogue": "none", "with_rmsnorm": True, "seed": 6106, "target_speedup": 4.0}),
        # rl_train Q4 GEMVs
        ("fp_q_q4_g128_plain", "rl_train", "metal_perf_q4_g128_plain", "fpq_4128", {"group": 128, "symmetric": False, "epilogue": "none", "seed": 6107, "target_speedup": 2.8}),
        ("fp_q_q4_g32_gelu", "rl_train", "metal_perf_q4_g32_gelu", "fpq_432g", {"group": 32, "symmetric": False, "epilogue": "bias_gelu", "seed": 6108, "target_speedup": 4.0}),
        ("fp_q_q4_g64_silu", "rl_train", "metal_perf_q4_g64_silu", "fpq_464sl", {"group": 64, "symmetric": False, "epilogue": "bias_silu", "seed": 6109, "target_speedup": 4.0}),
        ("fp_q_q4_g64_sym_silu", "rl_train", "metal_perf_q4_g64_sym_silu", "fpq_464ss", {"group": 64, "symmetric": True, "epilogue": "bias_silu", "seed": 6110, "target_speedup": 4.0}),
        ("fp_q_q4_g32_sym_res", "rl_train", "metal_perf_q4_g32_sym_res", "fpq_432sr", {"group": 32, "symmetric": True, "epilogue": "res", "seed": 6111, "target_speedup": 4.0}),
        ("fp_q_rmsnorm_q4_sym", "rl_train", "metal_perf_rmsnorm_q4_sym_gemv", "fpq_rmq4s", {"group": 32, "symmetric": True, "epilogue": "bias_silu", "with_rmsnorm": True, "seed": 6112, "target_speedup": 4.0}),
    ]
    for tid, sp, fn, kn, kw in q4_specs:
        tasks.append(_build_q4_gemv_variant(tid, sp, fn, kn, **kw))

    q8_specs = [
        ("fp_q_q8_g32_plain", "sft_train", "metal_perf_q8_g32_plain", "fpq_832p", {"group": 32, "affine": False, "epilogue": "none", "seed": 6120, "target_speedup": 1.6}),
        ("fp_q_q8_g64_plain", "sft_train", "metal_perf_q8_g64_plain", "fpq_864p", {"group": 64, "affine": False, "epilogue": "none", "seed": 6121, "target_speedup": 1.6}),
        ("fp_q_q8_g32_affine", "sft_train", "metal_perf_q8_g32_affine", "fpq_832a", {"group": 32, "affine": True, "epilogue": "none", "seed": 6122, "target_speedup": 1.8}),
        ("fp_q_rmsnorm_q8", "sft_train", "metal_perf_rmsnorm_q8_gemv", "fpq_rmq8", {"group": 32, "affine": False, "epilogue": "none", "with_rmsnorm": True, "seed": 6123, "target_speedup": 1.6}),
        # rl_train Q8 GEMVs
        ("fp_q_q8_g32_gelu", "rl_train", "metal_perf_q8_g32_gelu", "fpq_832g", {"group": 32, "affine": False, "epilogue": "bias_gelu", "seed": 6124, "target_speedup": 1.6}),
        ("fp_q_q8_g32_relu", "rl_train", "metal_perf_q8_g32_relu", "fpq_832r", {"group": 32, "affine": False, "epilogue": "bias_relu", "seed": 6125, "target_speedup": 1.6}),
        ("fp_q_q8_g32_res", "rl_train", "metal_perf_q8_g32_res", "fpq_832rs", {"group": 32, "affine": False, "epilogue": "res", "seed": 6126, "target_speedup": 1.6}),
        ("fp_q_q8_g64_affine", "rl_train", "metal_perf_q8_g64_affine", "fpq_864a", {"group": 64, "affine": True, "epilogue": "bias_relu", "seed": 6127, "target_speedup": 1.8}),
    ]
    for tid, sp, fn, kn, kw in q8_specs:
        tasks.append(_build_q8_gemv_variant(tid, sp, fn, kn, **kw))

    # Ternary 2-bit {-1, 0, +1} & Q2 variants (4 tasks: 2 sft + 2 rl)
    def _build_ternary_or_q2(tid: str, split: str, fn_name: str, kname: str, *, mode: str, with_silu: bool, seed: int) -> TaskSpec:
        # mode: "ternary" (code 0->-1, 1->0, 2->+1, 3->0) or "q2_g64" (affine g64)
        grp = 64 if mode == "q2_g64" else 32
        g_shift = 6 if grp == 64 else 5
        sub_it = grp // 32

        def _ref(*args: mx.array) -> mx.array:
            qp = args[0]
            sc = args[1]
            bi = args[2] if mode == "q2_g64" else None
            x = args[3 if mode == "q2_g64" else 2]
            ob = args[4 if mode == "q2_g64" else 3] if with_silu else None
            m, kp = qp.shape
            k = kp * 4
            qs = mx.stack([(qp & 3).astype(mx.float32), ((qp >> 2) & 3).astype(mx.float32), ((qp >> 4) & 3).astype(mx.float32), ((qp >> 6) & 3).astype(mx.float32)], axis=-1).reshape(m, k // grp, grp)
            if mode == "ternary":
                val = mx.where(qs == 0, -1.0, mx.where(qs == 2, 1.0, 0.0))
                w = (val * sc[:, :, None]).reshape(m, k)
            else:
                w = (qs * sc[:, :, None] + bi[:, :, None]).reshape(m, k)
            z = mx.sum(w * x[None, :], axis=1)
            if with_silu:
                z = z + ob
                return z * mx.sigmoid(z)
            return z

        def _mk() -> list[dict[str, Any]]:
            g = rng(seed)
            cs = []
            for m, k in [(1, grp), (13, max(128, grp * 2)), (9, 512)]:
                qr = g.integers(0, 3 if mode == "ternary" else 4, size=(m, k), dtype=np.uint8)
                pk = (qr[:, 0::4] | (qr[:, 1::4] << 2) | (qr[:, 2::4] << 4) | (qr[:, 3::4] << 6)).astype(np.uint8)
                sc = g.uniform(0.05, 0.25, size=(m, k // grp)).astype(np.float32)
                bi = g.uniform(-0.3, 0.3, size=(m, k // grp)).astype(np.float32) if mode == "q2_g64" else None
                x = g.standard_normal((k,)).astype(np.float32) * 0.3
                ob = g.standard_normal((m,)).astype(np.float32) * 0.2 if with_silu else None
                if mode == "ternary":
                    wf = np.where(qr == 0, -1.0, np.where(qr == 2, 1.0, 0.0)).astype(np.float32) * np.repeat(sc, grp, axis=1)
                else:
                    wf = qr.astype(np.float32) * np.repeat(sc, grp, axis=1) + np.repeat(bi, grp, axis=1)
                z = wf @ x
                y = _np_silu(z + ob) if with_silu else z
                ar = [mx.array(pk), mx.array(sc)] + ([mx.array(bi)] if mode == "q2_g64" else []) + [mx.array(x)] + ([mx.array(ob)] if with_silu else [])
                cs.append({"args": tuple(ar), "expected": mx.array(y.astype(np.float32)), "rtol": 1.5e-3, "atol": 1.5e-3, "min_parallel_work": m * k, "reduce_dim": k})
            return cs

        in_names = ["q2_packed", "scales"] + (["biases"] if mode == "q2_g64" else []) + ["x"] + (["out_bias"] if with_silu else [])
        sig = f"{fn_name}(" + ", ".join(f"{nm}: mx.array" for nm in in_names) + ") -> mx.array"
        bi_l = "float bi = biases[sbase + g]; " if mode == "q2_g64" else ""
        dq_l = "float wv = ((q == 0u) ? -1.0f : ((q == 2u) ? 1.0f : 0.0f)) * sc;" if mode == "ternary" else "float wv = (float)q * sc + bi;"
        ep_l = "t += out_bias[row]; out[row] = t / (1.0f + metal::exp(-t));" if with_silu else "out[row] = t;"
        ref = (
            "import mlx.core as mx\n\n"
            "_SRC = '''\n"
            "uint row = threadgroup_position_in_grid.x, lid = thread_position_in_threadgroup.x, tgs = threads_per_threadgroup.x;\n"
            "uint Kp = q2_packed_shape[1], ng = scales_shape[1], sg = lid >> 5, lane = lid & 31, nsg = tgs >> 5;\n"
            "uint base = row * Kp, sbase = row * ng; float acc = 0.0f;\n"
            "for (uint g = sg; g < ng; g += nsg) {\n"
            f"    float sc = scales[sbase + g]; {bi_l}uint kb = g << {g_shift};\n"
            f"    for (uint sub = 0; sub < {sub_it}u; ++sub) {{\n"
            "        uint k = kb + (sub << 5) + lane; uchar b = q2_packed[base + (k >> 2)];\n"
            f"        uint q = (b >> ((k & 3u) * 2u)) & 0x03u; {dq_l} acc += wv * x[k];\n"
            "    }\n"
            "}\n"
            "acc = simd_sum(acc); threadgroup float sm[8]; if (lane == 0) sm[sg] = acc;\n"
            "threadgroup_barrier(mem_flags::mem_threadgroup);\n"
            f"if (lid == 0) {{ float t = 0.0f; for (uint i = 0; i < nsg; ++i) t += sm[i]; {ep_l} }}\n"
            "'''\n"
            f"_K = mx.fast.metal_kernel(name='{kname}', input_names={in_names!r}, output_names=['out'], source=_SRC)\n\n"
            f"def {sig}:\n"
            f"    ins = [mx.contiguous(a) for a in ({', '.join(in_names)})]; m, ng = ins[0].shape[0], ins[1].shape[1]\n"
            "    tg = min(256, max(32, ng * 32))\n"
            "    return _K(inputs=ins, grid=(m * tg, 1, 1), threadgroup=(tg, 1, 1), output_shapes=[(m,)], output_dtypes=[mx.float32])[0]\n"
        )
        desc = (
            f"Fuse 2-bit packed ternary (`0 -> -1, 1 -> 0, 2 -> +1, 3 -> 0`, 4 weights/byte at bits `2*(k%4)`) group-32 scaled GEMV `W @ x`{' + out_bias + SiLU' if with_silu else ''} in one SIMD Metal kernel."
            if mode == "ternary" else
            f"Fuse 2-bit packed affine group-64 GEMV `w = q * scales + biases` (4 weights/byte at bits `2*(k%4)`) `W @ x`{' + out_bias + SiLU' if with_silu else ''} in one SIMD Metal kernel."
        )
        ch_idx = 3 if mode == "q2_g64" else 2
        return TaskSpec(
            tid, split, "metal", "perf_quant", fn_name,
            metal_prompt(tid, sig, desc, speed_target=3.2, speed_baseline="mx.compile dequantize-then-matmul MLX", continuous_speed=True),
            _mk, ref, require_parallel_reduce=True,
            speed_bench=SpeedBenchSpec(
                make_args=lambda i: tuple(
                    [
                        mx.random.randint(0, 256, (2048, 1024), dtype=mx.uint8, key=mx.random.key(seed * 10 + i)),
                        mx.random.uniform(0.05, 0.2, (2048, 4096 // grp), dtype=mx.float32, key=mx.random.key(seed * 10 + 20 + i)),
                    ]
                    + ([mx.random.uniform(-0.2, 0.2, (2048, 4096 // grp), dtype=mx.float32, key=mx.random.key(seed * 10 + 40 + i))] if mode == "q2_g64" else [])
                    + [mx.random.normal((4096,), dtype=mx.float32, key=mx.random.key(seed * 10 + 60 + i)) * 0.1]
                    + ([mx.random.normal((2048,), dtype=mx.float32, key=mx.random.key(seed * 10 + 80 + i)) * 0.1] if with_silu else [])
                ),
                ref_mlx=_ref, target_speedup=3.2, min_speedup=1.00,
                baseline_label="mx.compile dequantize-then-matmul MLX", continuous_reward=True,
                chain_arg_idx=ch_idx, n_buf=4, steps=6, rounds=4,
            ),
        )

    tasks.append(_build_ternary_or_q2("fp_q_ternary_gemv", "sft_train", "metal_perf_ternary_gemv", "fpq_trng", mode="ternary", with_silu=False, seed=6130))
    tasks.append(_build_ternary_or_q2("fp_q_q2_g64_gemv", "sft_train", "metal_perf_q2_g64_gemv", "fpq_q264", mode="q2_g64", with_silu=False, seed=6131))
    tasks.append(_build_ternary_or_q2("fp_q_ternary_silu", "rl_train", "metal_perf_ternary_silu_gemv", "fpq_trns", mode="ternary", with_silu=True, seed=6132))
    tasks.append(_build_ternary_or_q2("fp_q_q2_g64_silu", "rl_train", "metal_perf_q2_g64_silu_gemv", "fpq_q26s", mode="q2_g64", with_silu=True, seed=6133))

    # Dual gate+up Q4/Q8 GLU GEMVs (kq_moe_glu style, 5 tasks: 2 sft + 3 rl)
    def _build_dual_q4_glu(tid: str, split: str, fn_name: str, kname: str, act: str, seed: int) -> TaskSpec:
        act_m = {"gelu": "float u = metal::clamp(0.7978845608f * (tg + 0.044715f * tg * tg * tg), -15.0f, 15.0f); out[row] = 0.5f * tg * (1.0f + metal::tanh(u)) * tu;",
                 "relu": "out[row] = metal::max(tg, 0.0f) * tu;",
                 "relu2": "float p = metal::max(tg, 0.0f); out[row] = p * p * tu;"}[act]
        act_n = {"gelu": _np_gelu, "relu": lambda z: np.maximum(z, 0.0), "relu2": lambda z: np.maximum(z, 0.0) ** 2}[act]

        def _ref(qg, sg, bg, qu, su, bu, x):
            m, kp = qg.shape
            k = kp * 2
            wg = (mx.stack([(qg & 15).astype(mx.float32), ((qg >> 4) & 15).astype(mx.float32)], axis=-1).reshape(m, k // 32, 32) * sg[:, :, None] + bg[:, :, None]).reshape(m, k)
            wu = (mx.stack([(qu & 15).astype(mx.float32), ((qu >> 4) & 15).astype(mx.float32)], axis=-1).reshape(m, k // 32, 32) * su[:, :, None] + bu[:, :, None]).reshape(m, k)
            g = mx.sum(wg * x[None, :], axis=1)
            u = mx.sum(wu * x[None, :], axis=1)
            if act == "gelu":
                return 0.5 * g * (1.0 + mx.tanh(0.7978845608 * (g + 0.044715 * g * g * g))) * u
            if act == "relu":
                return mx.maximum(g, 0.0) * u
            return (mx.maximum(g, 0.0) ** 2) * u

        def _mk() -> list[dict[str, Any]]:
            g = rng(seed)
            cs = []
            for m, k in [(1, 32), (13, 128), (9, 256)]:
                q1, q2 = g.integers(0, 16, (m, k), dtype=np.uint8), g.integers(0, 16, (m, k), dtype=np.uint8)
                p1, p2 = (q1[:, 0::2] | (q1[:, 1::2] << 4)).astype(np.uint8), (q2[:, 0::2] | (q2[:, 1::2] << 4)).astype(np.uint8)
                s1, b1 = g.uniform(0.02, 0.1, (m, k // 32)).astype(np.float32), g.uniform(-0.2, 0.2, (m, k // 32)).astype(np.float32)
                s2, b2 = g.uniform(0.02, 0.1, (m, k // 32)).astype(np.float32), g.uniform(-0.2, 0.2, (m, k // 32)).astype(np.float32)
                x = g.standard_normal((k,)).astype(np.float32) * 0.2
                w1 = q1.astype(np.float32) * np.repeat(s1, 32, axis=1) + np.repeat(b1, 32, axis=1)
                w2 = q2.astype(np.float32) * np.repeat(s2, 32, axis=1) + np.repeat(b2, 32, axis=1)
                cs.append({"args": (mx.array(p1), mx.array(s1), mx.array(b1), mx.array(p2), mx.array(s2), mx.array(b2), mx.array(x)),
                           "expected": mx.array((act_n(w1 @ x) * (w2 @ x)).astype(np.float32)), "rtol": 1.5e-3, "atol": 1.5e-3, "min_parallel_work": m * k, "reduce_dim": k})
            return cs

        ref = (
            "import mlx.core as mx\n\n"
            "_SRC = '''\n"
            "uint row = threadgroup_position_in_grid.x, lid = thread_position_in_threadgroup.x, tgs = threads_per_threadgroup.x;\n"
            "uint Kp = qg_shape[1], ng = sg_shape[1], sgi = lid >> 5, lane = lid & 31, nsg = tgs >> 5;\n"
            "uint base = row * Kp, sbase = row * ng; float ag = 0.0f, au = 0.0f;\n"
            "for (uint g = sgi; g < ng; g += nsg) {\n"
            "    uint kb = g << 5, bo = base + (kb >> 1) + (lane >> 1); float xv = x[kb + lane];\n"
            "    uchar bgb = qg[bo], bub = qu[bo];\n"
            "    uint qgv = (lane & 1u) ? ((bgb >> 4) & 0x0Fu) : (bgb & 0x0Fu);\n"
            "    uint quv = (lane & 1u) ? ((bub >> 4) & 0x0Fu) : (bub & 0x0Fu);\n"
            "    ag += ((float)qgv * sg[sbase + g] + bg[sbase + g]) * xv;\n"
            "    au += ((float)quv * su[sbase + g] + bu[sbase + g]) * xv;\n"
            "}\n"
            "ag = simd_sum(ag); au = simd_sum(au); threadgroup float mg[8], mu[8];\n"
            "if (lane == 0) { mg[sgi] = ag; mu[sgi] = au; } threadgroup_barrier(mem_flags::mem_threadgroup);\n"
            f"if (lid == 0) {{ float tg = 0.0f, tu = 0.0f; for (uint i = 0; i < nsg; ++i) {{ tg += mg[i]; tu += mu[i]; }} {act_m} }}\n"
            "'''\n"
            f"_K = mx.fast.metal_kernel(name='{kname}', input_names=['qg', 'sg', 'bg', 'qu', 'su', 'bu', 'x'], output_names=['out'], source=_SRC)\n\n"
            f"def {fn_name}(qg: mx.array, sg: mx.array, bg: mx.array, qu: mx.array, su: mx.array, bu: mx.array, x: mx.array) -> mx.array:\n"
            "    ins = [mx.contiguous(a) for a in (qg, sg, bg, qu, su, bu, x)]; m, ng = ins[0].shape[0], ins[1].shape[1]\n"
            "    tg = min(256, max(32, ng * 32))\n"
            "    return _K(inputs=ins, grid=(m * tg, 1, 1), threadgroup=(tg, 1, 1), output_shapes=[(m,)], output_dtypes=[mx.float32])[0]\n"
        )
        return TaskSpec(
            tid, split, "metal", "perf_quant", fn_name,
            metal_prompt(
                tid, f"{fn_name}(qg: mx.array, sg: mx.array, bg: mx.array, qu: mx.array, su: mx.array, bu: mx.array, x: mx.array) -> mx.array",
                f"Fuse dual 4-bit group-32 affine gate+up GEMVs with {act} GLU `{act}(Wg @ x) * (Wu @ x)` in one SIMD Metal kernel reading `x` once (`K % 32 == 0`, up to `4096`).",
                speed_target=4.5, speed_baseline="mx.compile dequantize-then-matmul MLX", continuous_speed=True,
            ),
            _mk, ref, require_parallel_reduce=True,
            speed_bench=SpeedBenchSpec(
                make_args=lambda i: (
                    mx.random.randint(0, 256, (1024, 2048), dtype=mx.uint8, key=mx.random.key(seed * 10 + i)),
                    mx.random.uniform(0.01, 0.05, (1024, 128), dtype=mx.float32, key=mx.random.key(seed * 10 + 10 + i)),
                    mx.random.uniform(-0.1, 0.1, (1024, 128), dtype=mx.float32, key=mx.random.key(seed * 10 + 20 + i)),
                    mx.random.randint(0, 256, (1024, 2048), dtype=mx.uint8, key=mx.random.key(seed * 10 + 30 + i)),
                    mx.random.uniform(0.01, 0.05, (1024, 128), dtype=mx.float32, key=mx.random.key(seed * 10 + 40 + i)),
                    mx.random.uniform(-0.1, 0.1, (1024, 128), dtype=mx.float32, key=mx.random.key(seed * 10 + 50 + i)),
                    mx.random.normal((4096,), dtype=mx.float32, key=mx.random.key(seed * 10 + 60 + i)) * 0.1,
                ),
                ref_mlx=_ref, target_speedup=4.5, min_speedup=1.00,
                baseline_label="mx.compile dequantize-then-matmul MLX", continuous_reward=True,
                chain_arg_idx=6, n_buf=4, steps=6, rounds=4,
            ),
        )

    tasks.append(_build_dual_q4_glu("fp_q_q4_dual_geglu", "sft_train", "metal_perf_q4_dual_geglu_gemv", "fpq_4dgg", "gelu", 6140))
    tasks.append(_build_dual_q4_glu("fp_q_q4_dual_reglu", "rl_train", "metal_perf_q4_dual_reglu_gemv", "fpq_4drg", "relu", 6141))
    tasks.append(_build_dual_q4_glu("fp_q_q4_dual_relu2", "rl_train", "metal_perf_q4_dual_relu2_gemv", "fpq_4dr2", "relu2", 6142))

    # Skinny Verify-Width Quantized Matmuls (kq_skinny_mv style: B=4 and B=8 decode/verify rows!) (4 tasks: 2 sft + 2 rl)
    def _build_skinny_q4_mv(tid: str, split: str, fn_name: str, kname: str, b_bench: int, with_silu: bool, seed: int) -> TaskSpec:
        def _ref(qp, sc, bi, x):
            n, kp = qp.shape
            k = kp * 2
            w = (mx.stack([(qp & 15).astype(mx.float32), ((qp >> 4) & 15).astype(mx.float32)], axis=-1).reshape(n, k // 32, 32) * sc[:, :, None] + bi[:, :, None]).reshape(n, k)
            z = x @ w.T
            return (z * mx.sigmoid(z)) if with_silu else z

        def _mk() -> list[dict[str, Any]]:
            g = rng(seed)
            cs = []
            for b, n, k in [(1, 8, 32), (4, 17, 128), (b_bench, 13, 256)]:
                qr = g.integers(0, 16, size=(n, k), dtype=np.uint8)
                pk = (qr[:, 0::2] | (qr[:, 1::2] << 4)).astype(np.uint8)
                sc = g.uniform(0.02, 0.1, size=(n, k // 32)).astype(np.float32)
                bi = g.uniform(-0.2, 0.2, size=(n, k // 32)).astype(np.float32)
                x = g.standard_normal((b, k)).astype(np.float32) * 0.2
                w = qr.astype(np.float32) * np.repeat(sc, 32, axis=1) + np.repeat(bi, 32, axis=1)
                z = x @ w.T
                cs.append({"args": (mx.array(pk), mx.array(sc), mx.array(bi), mx.array(x)),
                           "expected": mx.array((_np_silu(z) if with_silu else z).astype(np.float32)), "rtol": 1.5e-3, "atol": 1.5e-3, "min_parallel_work": b * n * k, "reduce_dim": k})
            return cs

        ep_l = "out[bi_i * N + row] = t / (1.0f + metal::exp(-t));" if with_silu else "out[bi_i * N + row] = t;"
        ref = (
            "import mlx.core as mx\n\n"
            "_SRC = '''\n"
            "uint row = threadgroup_position_in_grid.x, lid = thread_position_in_threadgroup.x, tgs = threads_per_threadgroup.x;\n"
            "uint B = x_shape[0], K = x_shape[1], N = q_packed_shape[0], Kp = q_packed_shape[1], ng = scales_shape[1];\n"
            "uint sg = lid >> 5, lane = lid & 31, nsg = tgs >> 5; uint base = row * Kp, sbase = row * ng;\n"
            "float acc[8]; for (uint b = 0; b < B; ++b) acc[b] = 0.0f;\n"
            "for (uint g = sg; g < ng; g += nsg) {\n"
            "    float sc = scales[sbase + g], bi = biases[sbase + g]; uint kb = g << 5;\n"
            "    uchar by = q_packed[base + (kb >> 1) + (lane >> 1)];\n"
            "    uint q = (lane & 1u) ? ((by >> 4) & 0x0Fu) : (by & 0x0Fu);\n"
            "    float wv = (float)q * sc + bi;\n"
            "    for (uint b = 0; b < B; ++b) acc[b] += wv * x[b * K + kb + lane];\n"
            "}\n"
            "threadgroup float sm[8][8];\n"
            "for (uint b = 0; b < B; ++b) { float s = simd_sum(acc[b]); if (lane == 0) sm[b][sg] = s; }\n"
            "threadgroup_barrier(mem_flags::mem_threadgroup);\n"
            "if (lid < B) {\n"
            f"    uint bi_i = lid; float t = 0.0f; for (uint i = 0; i < nsg; ++i) t += sm[bi_i][i]; {ep_l}\n"
            "}\n"
            "'''\n"
            f"_K = mx.fast.metal_kernel(name='{kname}', input_names=['q_packed', 'scales', 'biases', 'x'], output_names=['out'], source=_SRC)\n\n"
            f"def {fn_name}(q_packed: mx.array, scales: mx.array, biases: mx.array, x: mx.array) -> mx.array:\n"
            "    qc, sc, bc, xc = mx.contiguous(q_packed), mx.contiguous(scales), mx.contiguous(biases), mx.contiguous(x)\n"
            "    n, ng = qc.shape[0], sc.shape[1]; b = xc.shape[0]; tg = min(256, max(32, ng * 32))\n"
            "    return _K(inputs=[qc, sc, bc, xc], grid=(n * tg, 1, 1), threadgroup=(tg, 1, 1), output_shapes=[(b, n)], output_dtypes=[mx.float32])[0]\n"
        )
        return TaskSpec(
            tid, split, "metal", "perf_quant", fn_name,
            metal_prompt(
                tid, f"{fn_name}(q_packed: mx.array, scales: mx.array, biases: mx.array, x: mx.array) -> mx.array",
                f"Implement speculative-verify skinny batch (`1 <= B <= 8`) 4-bit group-32 affine matmul `X @ W^T`{' + SiLU' if with_silu else ''} decoding each weight once across all `B` rows of `x` `(B, K)` in registers.",
                speed_target=1.5, speed_baseline="mx.compile dequantize-then-matmul MLX", continuous_speed=True,
            ),
            _mk, ref, require_parallel_reduce=True,
            speed_bench=SpeedBenchSpec(
                make_args=lambda i: (
                    mx.random.randint(0, 256, (4096, 2048), dtype=mx.uint8, key=mx.random.key(seed * 10 + i)),
                    mx.random.uniform(0.01, 0.08, (4096, 128), dtype=mx.float32, key=mx.random.key(seed * 10 + 20 + i)),
                    mx.random.uniform(-0.2, 0.2, (4096, 128), dtype=mx.float32, key=mx.random.key(seed * 10 + 40 + i)),
                    mx.random.normal((b_bench, 4096), dtype=mx.float32, key=mx.random.key(seed * 10 + 60 + i)) * 0.1,
                ),
                ref_mlx=_ref, target_speedup=1.5, min_speedup=1.00,
                baseline_label="mx.compile dequantize-then-matmul MLX", continuous_reward=True,
                chain_arg_idx=3, n_buf=4, steps=6, rounds=4,
            ),
        )

    tasks.append(_build_skinny_q4_mv("fp_q_skinny_q4_b4", "sft_train", "metal_perf_skinny_q4_b4", "fpq_sk4", 4, False, 6150))
    tasks.append(_build_skinny_q4_mv("fp_q_skinny_q4_b8", "rl_train", "metal_perf_skinny_q4_b8", "fpq_sk8", 8, False, 6151))
    tasks.append(_build_skinny_q4_mv("fp_q_skinny_q4_b4_silu", "rl_train", "metal_perf_skinny_q4_b4_silu", "fpq_sk4s", 4, True, 6152))

    # 4 Bit-Packers & Unpackers (2 sft + 2 rl): Q2 unpack, Q4 sym unpack, Q8 g32 quantize, Q2 sym pack
    def _build_q2_unpack(tid: str, split: str, fn_name: str, kname: str, seed: int) -> TaskSpec:
        def _ref(qp, sc, bi):
            m, dp = qp.shape
            d = dp * 4
            qs = mx.stack([(qp & 3).astype(mx.float32), ((qp >> 2) & 3).astype(mx.float32), ((qp >> 4) & 3).astype(mx.float32), ((qp >> 6) & 3).astype(mx.float32)], axis=-1)
            return (qs.reshape(m, d // 32, 32) * sc[:, :, None] + bi[:, :, None]).reshape(m, d)

        def _mk() -> list[dict[str, Any]]:
            g = rng(seed)
            cs = []
            for m, d in [(1, 32), (13, 128), (7, 256)]:
                qr = g.integers(0, 4, size=(m, d), dtype=np.uint8)
                pk = (qr[:, 0::4] | (qr[:, 1::4] << 2) | (qr[:, 2::4] << 4) | (qr[:, 3::4] << 6)).astype(np.uint8)
                sc = g.uniform(0.05, 0.3, size=(m, d // 32)).astype(np.float32)
                bi = g.uniform(-1.0, 1.0, size=(m, d // 32)).astype(np.float32)
                cs.append({"args": (mx.array(pk), mx.array(sc), mx.array(bi)), "expected": mx.array((qr.astype(np.float32) * np.repeat(sc, 32, axis=1) + np.repeat(bi, 32, axis=1)).astype(np.float32)), "rtol": 1e-4, "atol": 1e-4, "min_parallel_work": m * d})
            return cs

        ref = (
            "import mlx.core as mx\n\n"
            "_SRC = '''\n"
            "uint idx = thread_position_in_grid.x; uint M = q2_packed_shape[0], Dp = q2_packed_shape[1], D = Dp * 4, ng = scales_shape[1];\n"
            "if (idx >= M * Dp) return;\n"
            "uint r = idx / Dp, p = idx % Dp, c = p << 2, g = c >> 5;\n"
            "uchar b = q2_packed[idx]; float sc = scales[r * ng + g], bi = biases[r * ng + g];\n"
            "out[r * D + c] = (float)(b & 3u) * sc + bi; out[r * D + c + 1] = (float)((b >> 2) & 3u) * sc + bi;\n"
            "out[r * D + c + 2] = (float)((b >> 4) & 3u) * sc + bi; out[r * D + c + 3] = (float)((b >> 6) & 3u) * sc + bi;\n"
            "'''\n"
            f"_K = mx.fast.metal_kernel(name='{kname}', input_names=['q2_packed', 'scales', 'biases'], output_names=['out'], source=_SRC)\n\n"
            f"def {fn_name}(q2_packed: mx.array, scales: mx.array, biases: mx.array) -> mx.array:\n"
            "    qc, sc, bc = mx.contiguous(q2_packed), mx.contiguous(scales), mx.contiguous(biases)\n"
            "    m, dp = qc.shape; n = m * dp; tg = min(256, max(1, n))\n"
            "    return _K(inputs=[qc, sc, bc], grid=(((n + tg - 1) // tg) * tg, 1, 1), threadgroup=(tg, 1, 1), output_shapes=[(m, dp * 4)], output_dtypes=[mx.float32])[0]\n"
        )
        return TaskSpec(
            tid, split, "metal", "perf_quant", fn_name,
            metal_prompt(tid, f"{fn_name}(q2_packed: mx.array, scales: mx.array, biases: mx.array) -> mx.array",
                         "Unpack 2-bit uint8 `q2_packed` `(M, D//4)` (4 values per byte) into float32 `(M, D)` via `q * scales[m, c//32] + biases[m, c//32]` in one vectorized Metal kernel.",
                         speed_target=2.0, speed_baseline="mx.compile MLX", continuous_speed=True),
            _mk, ref,
            speed_bench=SpeedBenchSpec(
                make_args=lambda i: (
                    mx.random.randint(0, 256, (2048, 1024), dtype=mx.uint8, key=mx.random.key(seed * 10 + i)),
                    mx.random.uniform(0.05, 0.3, (2048, 128), dtype=mx.float32, key=mx.random.key(seed * 10 + 20 + i)),
                    mx.random.uniform(-1.0, 1.0, (2048, 128), dtype=mx.float32, key=mx.random.key(seed * 10 + 40 + i)),
                ),
                ref_mlx=_ref, target_speedup=2.0, min_speedup=1.00,
                baseline_label="mx.compile MLX", continuous_reward=True,
                chain_arg_idx=1, n_buf=4, steps=4, rounds=4,
            ),
        )

    def _build_q8_group_quant(tid: str, split: str, fn_name: str, kname: str, seed: int) -> TaskSpec:
        bl_k = _get_bl(
            f"bl_{kname}", ["x"], ["q", "scales"],
            "uint row = thread_position_in_grid.x; uint M = x_shape[0], D = x_shape[1], ng = D >> 5; if (row >= M) return;\n"
            "for (uint g = 0; g < ng; ++g) {\n"
            "    uint kb = row * D + (g << 5); float am = 0.0f; for (uint c = 0; c < 32; ++c) am = metal::max(am, metal::abs(x[kb + c]));\n"
            "    float sc = metal::max(am / 127.0f, 1e-8f); scales[row * ng + g] = sc;\n"
            "    for (uint c = 0; c < 32; ++c) q[kb + c] = (char)metal::clamp(metal::rint(x[kb + c] / sc), -127.0f, 127.0f);\n"
            "}\n",
        )
        def bl_fn(x):
            return tuple(bl_k(inputs=[x], grid=(((x.shape[0] + 63) // 64) * 64, 1, 1), threadgroup=(64, 1, 1), output_shapes=[x.shape, (x.shape[0], x.shape[1] // 32)], output_dtypes=[mx.int8, mx.float32]))

        def _mk() -> list[dict[str, Any]]:
            g = rng(seed)
            cs = []
            for m, d in [(1, 32), (11, 128), (7, 256)]:
                x = g.standard_normal((m, d)).astype(np.float32) * 2.0
                xr = x.reshape(m, d // 32, 32)
                sc = np.maximum(np.max(np.abs(xr), axis=-1) / 127.0, 1e-8).astype(np.float32)
                q = np.clip(np.rint(xr / sc[:, :, None]), -127, 127).astype(np.int8).reshape(m, d)
                def _chk(got, qr=q, sr=sc):
                    gq, gsc = got
                    if not np.allclose(np.array(gsc), sr, rtol=1e-4, atol=1e-5):
                        return False, "scales_mismatch"
                    if int(np.max(np.abs(np.array(gq).astype(np.int32) - qr.astype(np.int32)))) > 1:
                        return False, "q_mismatch"
                    return True, "ok"
                cs.append({"args": (mx.array(x),), "expected": (mx.array(q), mx.array(sc)), "min_parallel_work": m * d, "reduce_dim": 32, "custom_check": _chk})
            return cs

        ref = (
            "import mlx.core as mx\n\n"
            "_SRC = '''\n"
            "uint tg_id = threadgroup_position_in_grid.x, lid = thread_position_in_threadgroup.x;\n"
            "uint sg = lid >> 5, lane = lid & 31; uint D = x_shape[1], ng = D >> 5, grp = tg_id * 8 + sg;\n"
            "if (grp >= x_shape[0] * ng) return;\n"
            "uint r = grp / ng, g = grp % ng, base = r * D + (g << 5);\n"
            "float v = x[base + lane]; float amax = simd_max(metal::abs(v)); float sc = metal::max(amax / 127.0f, 1e-8f);\n"
            "if (lane == 0) scales[grp] = sc;\n"
            "q[base + lane] = (char)metal::clamp(metal::rint(v / sc), -127.0f, 127.0f);\n"
            "'''\n"
            f"_K = mx.fast.metal_kernel(name='{kname}', input_names=['x'], output_names=['q', 'scales'], source=_SRC)\n\n"
            f"def {fn_name}(x: mx.array) -> tuple[mx.array, mx.array]:\n"
            "    xc = mx.contiguous(x); m, d = xc.shape; ng = d // 32; ntg = (m * ng + 7) // 8\n"
            "    q, s = _K(inputs=[xc], grid=(ntg * 256, 1, 1), threadgroup=(256, 1, 1), output_shapes=[(m, d), (m, ng)], output_dtypes=[mx.int8, mx.float32])\n"
            "    return q, s\n"
        )
        def _bench_chk_q8(y_cand: Any, y_ref: Any, _args: tuple[Any, ...]) -> tuple[bool, str]:
            cq, cs = y_cand
            rq, rs = y_ref
            if not np.allclose(np.array(cs), np.array(rs), rtol=1e-3, atol=1e-4):
                return False, "bench_scales_mismatch"
            if int(np.max(np.abs(np.array(cq).astype(np.int32) - np.array(rq).astype(np.int32)))) > 1:
                return False, "bench_q_mismatch"
            return True, "ok"

        return TaskSpec(
            tid, split, "metal", "perf_quant", fn_name,
            metal_prompt(tid, f"{fn_name}(x: mx.array) -> tuple[mx.array, mx.array]",
                         "Quantize float32 `x` `(M, D)` (`D % 32 == 0`) per group of 32 symmetrically to int8 (`scale = max(max(|g|)/127, 1e-8)`) returning `(q, scales)` in one SIMD Metal kernel (one simdgroup per group).",
                         speed_target=2.0, speed_baseline="naive 1-thread-per-row Metal Q8 group quant", continuous_speed=True),
            _mk, ref, require_parallel_reduce=True,
            speed_bench=SpeedBenchSpec(
                make_args=lambda i: (mx.random.normal((256, 4096), dtype=mx.float32, key=mx.random.key(seed * 10 + i)),),
                ref_mlx=bl_fn, target_speedup=2.0, min_speedup=1.00,
                baseline_label="naive 1-thread-per-row Metal Q8 group quant", continuous_reward=True, compile_ref=False,
                chain_arg_idx=0, n_buf=4, steps=6, rounds=4, bench_check=_bench_chk_q8,
            ),
        )

    def _build_q4_affine_pack(tid: str, split: str, fn_name: str, kname: str, seed: int) -> TaskSpec:
        bl_k = _get_bl(
            f"bl_{kname}", ["x"], ["packed", "scales", "biases"],
            "uint row = thread_position_in_grid.x; uint M = x_shape[0], D = x_shape[1], ng = D >> 5; if (row >= M) return;\n"
            "for (uint g = 0; g < ng; ++g) {\n"
            "    uint kb = row * D + (g << 5); float mn = INFINITY, mxv = -INFINITY;\n"
            "    for (uint c = 0; c < 32; ++c) { float v = x[kb + c]; mn = metal::min(mn, v); mxv = metal::max(mxv, v); }\n"
            "    float sc = metal::max((mxv - mn) / 15.0f, 1e-8f), inv = 1.0f / sc;\n"
            "    scales[row * ng + g] = sc; biases[row * ng + g] = mn;\n"
            "    for (uint p = 0; p < 16; ++p) {\n"
            "        uint q0 = (uint)metal::clamp(metal::rint((x[kb + 2 * p] - mn) * inv), 0.0f, 15.0f);\n"
            "        uint q1 = (uint)metal::clamp(metal::rint((x[kb + 2 * p + 1] - mn) * inv), 0.0f, 15.0f);\n"
            "        packed[row * (D >> 1) + (g << 4) + p] = (uchar)(q0 | (q1 << 4));\n"
            "    }\n"
            "}\n",
        )
        def bl_fn(x):
            return tuple(bl_k(inputs=[x], grid=(((x.shape[0] + 63) // 64) * 64, 1, 1), threadgroup=(64, 1, 1), output_shapes=[(x.shape[0], x.shape[1] // 2), (x.shape[0], x.shape[1] // 32), (x.shape[0], x.shape[1] // 32)], output_dtypes=[mx.uint8, mx.float32, mx.float32]))

        def _mk() -> list[dict[str, Any]]:
            g = rng(seed)
            cs = []
            for m, d in [(1, 32), (11, 128), (7, 256)]:
                x = g.standard_normal((m, d)).astype(np.float32) * 2.0
                xr = x.reshape(m, d // 32, 32)
                mn, mxv = xr.min(-1), xr.max(-1)
                sc = np.maximum((mxv - mn) / 15.0, 1e-8).astype(np.float32)
                q = np.clip(np.rint((xr - mn[:, :, None]) / sc[:, :, None]), 0, 15).astype(np.uint8).reshape(m, d)
                pk = (q[:, 0::2] | (q[:, 1::2] << 4)).astype(np.uint8)
                def _chk(got, xr0=x, sr=sc, mnr=mn):
                    gp, gs, gb = got
                    if not (np.allclose(np.array(gs), sr, rtol=1e-4, atol=1e-4) and np.allclose(np.array(gb), mnr, rtol=1e-4, atol=1e-4)):
                        return False, "scale_or_bias_mismatch"
                    gnp = np.array(gp)
                    deq = np.stack([(gnp & 15).astype(np.float32), ((gnp >> 4) & 15).astype(np.float32)], axis=-1).reshape(xr0.shape) * np.repeat(np.array(gs), 32, axis=1) + np.repeat(np.array(gb), 32, axis=1)
                    if np.any(np.abs(deq - xr0) > 0.55 * np.repeat(sr, 32, axis=1) + 1e-4):
                        return False, "dequant_err_exceeds_half_step"
                    return True, "ok"
                cs.append({"args": (mx.array(x),), "expected": (mx.array(pk), mx.array(sc), mx.array(mn.astype(np.float32))), "min_parallel_work": m * d, "reduce_dim": 32, "custom_check": _chk})
            return cs

        ref = (
            "import mlx.core as mx\n\n"
            "_SRC = '''\n"
            "uint tg_id = threadgroup_position_in_grid.x, lid = thread_position_in_threadgroup.x;\n"
            "uint sg = lid >> 5, lane = lid & 31; uint D = x_shape[1], ng = D >> 5, grp = tg_id * 8 + sg;\n"
            "if (grp >= x_shape[0] * ng) return;\n"
            "uint r = grp / ng, g = grp % ng, base = r * D + (g << 5);\n"
            "float v = x[base + lane]; float mn = simd_min(v), mxv = simd_max(v);\n"
            "float sc = metal::max((mxv - mn) / 15.0f, 1e-8f);\n"
            "uint q = (uint)metal::clamp(metal::rint((v - mn) / sc), 0.0f, 15.0f);\n"
            "uint q_hi = simd_shuffle_down(q, 1);\n"
            "if (lane == 0) { scales[grp] = sc; biases[grp] = mn; }\n"
            "if ((lane & 1u) == 0u) packed[r * (D >> 1) + (g << 4) + (lane >> 1)] = (uchar)(q | (q_hi << 4));\n"
            "'''\n"
            f"_K = mx.fast.metal_kernel(name='{kname}', input_names=['x'], output_names=['packed', 'scales', 'biases'], source=_SRC)\n\n"
            f"def {fn_name}(x: mx.array) -> tuple[mx.array, mx.array, mx.array]:\n"
            "    xc = mx.contiguous(x); m, d = xc.shape; ng = d // 32; ntg = (m * ng + 7) // 8\n"
            "    p, s, b = _K(inputs=[xc], grid=(ntg * 256, 1, 1), threadgroup=(256, 1, 1), output_shapes=[(m, d // 2), (m, ng), (m, ng)], output_dtypes=[mx.uint8, mx.float32, mx.float32])\n"
            "    return p, s, b\n"
        )
        def _bench_chk_q4a(y_cand: Any, y_ref: Any, call_args: tuple[Any, ...]) -> tuple[bool, str]:
            cp, cs, cb = y_cand
            _rp, rs, rb = y_ref
            cs_np, cb_np = np.array(cs), np.array(cb)
            if not (np.allclose(cs_np, np.array(rs), rtol=1e-3, atol=1e-4) and np.allclose(cb_np, np.array(rb), rtol=1e-3, atol=1e-4)):
                return False, "bench_scale_or_bias_mismatch"
            x_np = np.array(call_args[0].astype(mx.float32))
            cp_np = np.array(cp)
            deq = (
                np.stack([(cp_np & 15).astype(np.float32), ((cp_np >> 4) & 15).astype(np.float32)], axis=-1).reshape(x_np.shape)
                * np.repeat(cs_np, 32, axis=1)
                + np.repeat(cb_np, 32, axis=1)
            )
            if np.any(np.abs(deq - x_np) > 0.55 * np.repeat(cs_np, 32, axis=1) + 1e-3):
                return False, "bench_dequant_err_exceeds_half_step"
            return True, "ok"

        return TaskSpec(
            tid, split, "metal", "perf_quant", fn_name,
            metal_prompt(tid, f"{fn_name}(x: mx.array) -> tuple[mx.array, mx.array, mx.array]",
                         "Quantize float32 `x` `(M, D)` (`D % 32 == 0`) per group of 32 affinely (`bias = min(g)`, `scale = max((max(g) - min(g))/15, 1e-8)`, `q = clamp(rint((v - bias)/scale), 0, 15)`) and pack nibble pairs into uint8 `(M, D//2)` alongside `(scales, biases)` using `simd_min`/`simd_max`/`simd_shuffle_down`.",
                         speed_target=2.0, speed_baseline="naive 1-thread-per-row Metal Q4 affine pack", continuous_speed=True),
            _mk, ref, require_parallel_reduce=True,
            speed_bench=SpeedBenchSpec(
                make_args=lambda i: (mx.random.normal((256, 4096), dtype=mx.float32, key=mx.random.key(seed * 10 + i)),),
                ref_mlx=bl_fn, target_speedup=2.0, min_speedup=1.00,
                baseline_label="naive 1-thread-per-row Metal Q4 affine pack", continuous_reward=True, compile_ref=False,
                chain_arg_idx=0, n_buf=4, steps=6, rounds=4, bench_check=_bench_chk_q4a,
            ),
        )

    def _build_q4_sym_unpack(tid: str, split: str, fn_name: str, kname: str, seed: int) -> TaskSpec:
        def _ref(qp, sc):
            m, dp = qp.shape
            d = dp * 2
            lo, hi = (qp & 15).astype(mx.float32) - 8.0, ((qp >> 4) & 15).astype(mx.float32) - 8.0
            return (mx.stack([lo, hi], axis=-1).reshape(m, d // 32, 32) * sc[:, :, None]).reshape(m, d)

        def _mk() -> list[dict[str, Any]]:
            g = rng(seed)
            cs = []
            for m, d in [(1, 32), (13, 128), (7, 256)]:
                qr = g.integers(0, 16, size=(m, d), dtype=np.uint8)
                pk = (qr[:, 0::2] | (qr[:, 1::2] << 4)).astype(np.uint8)
                sc = g.uniform(0.05, 0.3, size=(m, d // 32)).astype(np.float32)
                cs.append({"args": (mx.array(pk), mx.array(sc)), "expected": mx.array(((qr.astype(np.float32) - 8.0) * np.repeat(sc, 32, axis=1)).astype(np.float32)), "rtol": 1e-4, "atol": 1e-4, "min_parallel_work": m * d})
            return cs

        ref = (
            "import mlx.core as mx\n\n"
            "_SRC = '''\n"
            "uint idx = thread_position_in_grid.x; uint M = q_packed_shape[0], Dp = q_packed_shape[1], D = Dp * 2, ng = scales_shape[1];\n"
            "if (idx >= M * Dp) return;\n"
            "uint r = idx / Dp, p = idx % Dp, c = p << 1, g = c >> 5;\n"
            "uchar b = q_packed[idx]; float sc = scales[r * ng + g];\n"
            "out[r * D + c] = ((float)(b & 15u) - 8.0f) * sc; out[r * D + c + 1] = ((float)(b >> 4) - 8.0f) * sc;\n"
            "'''\n"
            f"_K = mx.fast.metal_kernel(name='{kname}', input_names=['q_packed', 'scales'], output_names=['out'], source=_SRC)\n\n"
            f"def {fn_name}(q_packed: mx.array, scales: mx.array) -> mx.array:\n"
            "    qc, sc = mx.contiguous(q_packed), mx.contiguous(scales); m, dp = qc.shape; n = m * dp; tg = min(256, max(1, n))\n"
            "    return _K(inputs=[qc, sc], grid=(((n + tg - 1) // tg) * tg, 1, 1), threadgroup=(tg, 1, 1), output_shapes=[(m, dp * 2)], output_dtypes=[mx.float32])[0]\n"
        )
        return TaskSpec(
            tid, split, "metal", "perf_quant", fn_name,
            metal_prompt(tid, f"{fn_name}(q_packed: mx.array, scales: mx.array) -> mx.array",
                         "Unpack symmetric 4-bit uint8 `q_packed` `(M, D//2)` into float32 `(M, D)` via `((q - 8) * scales[m, c//32])` in one vectorized Metal kernel.",
                         speed_target=1.8, speed_baseline="mx.compile MLX", continuous_speed=True),
            _mk, ref,
            speed_bench=SpeedBenchSpec(
                make_args=lambda i: (
                    mx.random.randint(0, 256, (2048, 2048), dtype=mx.uint8, key=mx.random.key(seed * 10 + i)),
                    mx.random.uniform(0.05, 0.3, (2048, 128), dtype=mx.float32, key=mx.random.key(seed * 10 + 20 + i)),
                ),
                ref_mlx=_ref, target_speedup=1.8, min_speedup=1.00,
                baseline_label="mx.compile MLX", continuous_reward=True,
                chain_arg_idx=1, n_buf=4, steps=4, rounds=4,
            ),
        )

    tasks.append(_build_q2_unpack("fp_q_q2_unpack", "sft_train", "metal_perf_unpack_q2_g32", "fpq_u2", 6160))
    tasks.append(_build_q8_group_quant("fp_q_q8_g32_quant", "sft_train", "metal_perf_quantize_q8_g32", "fpq_q8g", 6161))
    tasks.append(_build_q4_affine_pack("fp_q_q4_affine_pack", "rl_train", "metal_perf_pack_q4_affine_g32", "fpq_p4a", 6162))
    tasks.append(_build_q4_sym_unpack("fp_q_q4_sym_unpack", "rl_train", "metal_perf_unpack_q4_sym_g32", "fpq_u4s", 6163))

    return tasks
