"""Pillar 2 Locked OOD (18) Performance-Driven Apple Silicon Metal tasks (continuous speedup)."""

from __future__ import annotations

import math

import mlx.core as mx
import numpy as np

from .perf_baselines import (
    bl_bitonic,
    bl_causal_qk,
    bl_csr_spmm,
    bl_dual_swiglu,
    bl_fp8_gemv,
    bl_gemm_at_b_f16,
    bl_gemm_res,
    bl_gla,
    bl_paged_flash,
    bl_rms_rope,
    bl_spmv,
    bl_topk4,
)
from .prompts import SpeedBenchSpec, TaskSpec, metal_prompt, rng

_NF4_LUT = np.array(
    [
        -1.0, -0.6961928, -0.52507305, -0.3949175, -0.28444138, -0.18477343, -0.09105004, 0.0,
        0.0795803, 0.1609302, 0.2461123, 0.33791524, 0.44070983, 0.562617, 0.72295684, 1.0,
    ],
    dtype=np.float32,
)

_NVFP4_LUT = np.array(
    [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0],
    dtype=np.float32,
)


def _fp8_e4m3_decode_np(u8: np.ndarray) -> np.ndarray:
    u = u8.astype(np.uint32)
    sign = np.where((u & 0x80) != 0, -1.0, 1.0)
    exp = (u >> 3) & 0x0F
    man = u & 0x07
    val = np.where(
        exp == 0,
        (man.astype(np.float64) / 8.0) * (2.0 ** (-6)),
        (1.0 + man.astype(np.float64) / 8.0) * (2.0 ** (exp.astype(np.float64) - 7.0)),
    )
    return (sign * val).astype(np.float32)


def _np_silu(x: np.ndarray) -> np.ndarray:
    return (x / (1.0 + np.exp(-np.clip(x, -60.0, 60.0)))).astype(np.float32)


def get_perf_ood_tasks() -> list[TaskSpec]:
    tasks: list[TaskSpec] = []

    # =========================================================================
    # SUB-FAMILY 2A OOD: simdgroup_matrix Contractions (5 tasks)
    # =========================================================================

    # 1. Tiled Causal Q @ K^T * scale
    def _o1() -> list[dict]:
        g = rng(4001)
        cases = []
        for b, h, tq, tk, d, off in [(1, 2, 5, 7, 16, 2), (2, 2, 35, 37, 64, 4)]:
            q = g.standard_normal((b, h, tq, d)).astype(np.float32) * 0.2
            k = g.standard_normal((b, h, tk, d)).astype(np.float32) * 0.2
            sc = 1.0 / math.sqrt(d)
            raw = np.einsum("bhtd,bhkd->bhtk", q, k) * sc
            qi, ki = np.arange(tq)[:, None] + off, np.arange(tk)[None, :]
            ref = np.where((ki <= qi)[None, None, :, :], raw, -1e9).astype(np.float32)
            cases.append({"args": (mx.array(q), mx.array(k), sc, off), "expected": mx.array(ref), "rtol": 1e-3, "atol": 1e-3, "min_parallel_work": b * h * tq * tk})
        return cases

    tasks.append(TaskSpec(
        "ood_perf_sg_causal_qk", "test_ood", "metal", "ood_perf_gemm", "metal_perf_causal_qk",
        metal_prompt(
            "ood_perf_sg_causal_qk", "metal_perf_causal_qk(q: mx.array, k: mx.array, scale: float, offset: int) -> mx.array",
            "Fuse `simdgroup_float8x8` tiled `(q @ k^T) * scale` with causal mask (`-1e9` when `key_idx > query_idx + offset`) on float32 `q` `(B, H, Tq, D)`, `k` `(B, H, Tk, D)` returning `(B, H, Tq, Tk)`.",
            speed_target=2.20, speed_baseline="naive scalar Metal causal Q @ K^T", continuous_speed=True,
        ),
        _o1,
        (
            "import mlx.core as mx\n\n"
            "_SRC = '''\n"
            "constexpr uint BM = 32, BN = 32, BK = 32;\n"
            "uint tid = thread_position_in_threadgroup.x, sg = tid >> 5;\n"
            "uint sg_r = (sg >> 1) * 16, sg_c = (sg & 1) * 16;\n"
            "uint bm = threadgroup_position_in_grid.y * BM, bn = threadgroup_position_in_grid.x * BN, bh = threadgroup_position_in_grid.z;\n"
            "uint Tq = q_shape[2], D = q_shape[3], Tk = k_shape[2];\n"
            "int off = ob[0];\n"
            "if ((int)bn > (int)(bm + BM - 1) + off) {\n"
            "    for (uint idx = tid; idx < 1024; idx += 128) {\n"
            "        uint r = idx / 32, c = idx % 32;\n"
            "        if (bm + r < Tq && bn + c < Tk) out[(bh * Tq + bm + r) * Tk + bn + c] = -1e9f;\n"
            "    }\n"
            "    return;\n"
            "}\n"
            "uint q_off = bh * Tq * D, k_off = bh * Tk * D;\n"
            "threadgroup float As[BM][BK]; threadgroup float Bs[BK][BN];\n"
            "simdgroup_float8x8 acc[2][2];\n"
            "acc[0][0] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f); acc[0][1] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);\n"
            "acc[1][0] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f); acc[1][1] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);\n"
            "for (uint k0 = 0; k0 < D; k0 += BK) {\n"
            "    uint r = tid >> 2, c = (tid & 3) * 8;\n"
            "    if (bm + BM <= Tq && k0 + BK <= D) {\n"
            "        uint iq = q_off + (bm + r) * D + k0 + c;\n"
            "        for (uint j = 0; j < 8; ++j) As[r][c + j] = q[iq + j];\n"
            "    } else {\n"
            "        for (uint j = 0; j < 8; ++j) As[r][c + j] = (bm + r < Tq && k0 + c + j < D) ? q[q_off + (bm + r) * D + k0 + c + j] : 0.0f;\n"
            "    }\n"
            "    if (bn + r < Tk && k0 + c + 7 < D) {\n"
            "        uint ik = k_off + (bn + r) * D + k0 + c;\n"
            "        for (uint j = 0; j < 8; ++j) Bs[c + j][r] = k[ik + j];\n"
            "    } else {\n"
            "        for (uint j = 0; j < 8; ++j) Bs[c + j][r] = (bn + r < Tk && k0 + c + j < D) ? k[k_off + (bn + r) * D + k0 + c + j] : 0.0f;\n"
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
            "simdgroup_store(acc[0][0], &As[sg_r][sg_c], 32); simdgroup_store(acc[0][1], &As[sg_r][sg_c + 8], 32);\n"
            "simdgroup_store(acc[1][0], &As[sg_r + 8][sg_c], 32); simdgroup_store(acc[1][1], &As[sg_r + 8][sg_c + 8], 32);\n"
            "threadgroup_barrier(mem_flags::mem_threadgroup);\n"
            "float sc = cfg[0];\n"
            "for (uint idx = tid; idx < 1024; idx += 128) {\n"
            "    uint r = idx / 32, c = idx % 32;\n"
            "    if (bm + r < Tq && bn + c < Tk) {\n"
            "        out[(bh * Tq + bm + r) * Tk + bn + c] = ((int)(bn + c) <= (int)(bm + r) + off) ? (As[r][c] * sc) : -1e9f;\n"
            "    }\n"
            "}\n"
            "'''\n"
            "_K = mx.fast.metal_kernel(name='op_cqk', input_names=['q', 'k', 'cfg', 'ob'], output_names=['out'], header='#include <metal_simdgroup_matrix>\\n', source=_SRC)\n\n"
            "def metal_perf_causal_qk(q: mx.array, k: mx.array, scale: float, offset: int) -> mx.array:\n"
            "    qc, kc = mx.contiguous(q), mx.contiguous(k); b, h, tq, _ = qc.shape; tk = kc.shape[2]\n"
            "    return _K(inputs=[qc, kc, mx.array([float(scale)], dtype=mx.float32), mx.array([int(offset)], dtype=mx.int32)], grid=(((tk + 31) // 32) * 128, (tq + 31) // 32, b * h), threadgroup=(128, 1, 1), output_shapes=[(b, h, tq, tk)], output_dtypes=[mx.float32])[0]\n"
        ),
        require_threadgroup_mem=True,
        speed_bench=SpeedBenchSpec(
            make_args=lambda i: (
                mx.random.normal((1, 8, 1024, 256), dtype=mx.float32, key=mx.random.key(4000 + i)) * 0.1,
                mx.random.normal((1, 8, 1024, 256), dtype=mx.float32, key=mx.random.key(4010 + i)) * 0.1,
                0.0625, 0,
            ),
            ref_mlx=bl_causal_qk, target_speedup=2.20, min_speedup=1.00,
            baseline_label="naive scalar Metal causal Q @ K^T", continuous_reward=True, compile_ref=False,
            chain_arg_idx=0, n_buf=3, steps=4, rounds=4,
        ),
    ))

    # 2. alpha * (A @ B) + beta * C
    def _o2() -> list[dict]:
        g = rng(4002)
        cases = []
        for m, k, n, al, bt in [(1, 7, 5, 1.5, 0.5), (19, 37, 29, 0.75, -0.25), (65, 67, 71, 1.2, 0.8)]:
            a, b, c = g.standard_normal((m, k)).astype(np.float32) * 0.2, g.standard_normal((k, n)).astype(np.float32) * 0.2, g.standard_normal((m, n)).astype(np.float32) * 0.2
            cases.append({"args": (mx.array(a), mx.array(b), mx.array(c), al, bt), "expected": mx.array((al * (a @ b) + bt * c).astype(np.float32)), "rtol": 1e-3, "atol": 1e-3, "min_parallel_work": m * n})
        return cases

    tasks.append(TaskSpec(
        "ood_perf_sg_gemm_residual", "test_ood", "metal", "ood_perf_gemm", "metal_perf_gemm_residual",
        metal_prompt(
            "ood_perf_sg_gemm_residual", "metal_perf_gemm_residual(a: mx.array, b: mx.array, c: mx.array, alpha: float, beta: float) -> mx.array",
            "Compute fused float32 `alpha * (A @ B) + beta * C` using `simdgroup_float8x8` tiling and `float4` coalesced loads.",
            speed_target=2.00, speed_baseline="naive scalar Metal GEMM residual", continuous_speed=True,
        ),
        _o2,
        (
            "import mlx.core as mx\n\n"
            "_SRC = '''\n"
            "constexpr uint BM = 32, BN = 32, BK = 32;\n"
            "uint tid = thread_position_in_threadgroup.x, sg = tid >> 5;\n"
            "uint sg_r = (sg >> 1) * 16, sg_c = (sg & 1) * 16;\n"
            "uint bm = threadgroup_position_in_grid.y * BM, bn = threadgroup_position_in_grid.x * BN;\n"
            "uint M = a_shape[0], K = a_shape[1], N = b_shape[1];\n"
            "threadgroup float As[BM][BK]; threadgroup float Bs[BK][BN];\n"
            "simdgroup_float8x8 acc[2][2];\n"
            "acc[0][0] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f); acc[0][1] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);\n"
            "acc[1][0] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f); acc[1][1] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);\n"
            "for (uint k0 = 0; k0 < K; k0 += BK) {\n"
            "    uint r = tid >> 2, cc = (tid & 3) * 8;\n"
            "    if (bm + BM <= M && k0 + BK <= K) {\n"
            "        uint ia = (bm + r) * K + k0 + cc;\n"
            "        for (uint j = 0; j < 8; ++j) As[r][cc + j] = a[ia + j];\n"
            "    } else { for (uint j = 0; j < 8; ++j) As[r][cc + j] = (bm + r < M && k0 + cc + j < K) ? a[(bm + r) * K + k0 + cc + j] : 0.0f; }\n"
            "    if (k0 + BK <= K && bn + BN <= N) {\n"
            "        uint ib = (k0 + r) * N + bn + cc;\n"
            "        for (uint j = 0; j < 8; ++j) Bs[r][cc + j] = b[ib + j];\n"
            "    } else { for (uint j = 0; j < 8; ++j) Bs[r][cc + j] = (k0 + r < K && bn + cc + j < N) ? b[(k0 + r) * N + bn + cc + j] : 0.0f; }\n"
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
            "simdgroup_store(acc[0][0], &As[sg_r][sg_c], 32); simdgroup_store(acc[0][1], &As[sg_r][sg_c + 8], 32);\n"
            "simdgroup_store(acc[1][0], &As[sg_r + 8][sg_c], 32); simdgroup_store(acc[1][1], &As[sg_r + 8][sg_c + 8], 32);\n"
            "threadgroup_barrier(mem_flags::mem_threadgroup);\n"
            "float al = cfg[0], bt = cfg[1];\n"
            "for (uint idx = tid; idx < 1024; idx += 128) {\n"
            "    uint r = idx / 32, cc = idx % 32;\n"
            "    if (bm + r < M && bn + cc < N) out[(bm + r) * N + bn + cc] = al * As[r][cc] + bt * c[(bm + r) * N + bn + cc];\n"
            "}\n"
            "'''\n"
            "_K = mx.fast.metal_kernel(name='op_gres', input_names=['a', 'b', 'c', 'cfg'], output_names=['out'], header='#include <metal_simdgroup_matrix>\\n', source=_SRC)\n\n"
            "def metal_perf_gemm_residual(a: mx.array, b: mx.array, c: mx.array, alpha: float, beta: float) -> mx.array:\n"
            "    ac, bc, cc = mx.contiguous(a), mx.contiguous(b), mx.contiguous(c); m, n = ac.shape[0], bc.shape[1]\n"
            "    return _K(inputs=[ac, bc, cc, mx.array([float(alpha), float(beta)], dtype=mx.float32)], grid=(((n + 31) // 32) * 128, (m + 31) // 32, 1), threadgroup=(128, 1, 1), output_shapes=[(m, n)], output_dtypes=[mx.float32])[0]\n"
        ),
        require_threadgroup_mem=True,
        speed_bench=SpeedBenchSpec(
            make_args=lambda i: (
                mx.random.normal((1024, 1024), dtype=mx.float32, key=mx.random.key(4020 + i)) * 0.1,
                mx.random.normal((1024, 1024), dtype=mx.float32, key=mx.random.key(4030 + i)) * 0.1,
                mx.random.normal((1024, 1024), dtype=mx.float32, key=mx.random.key(4040 + i)) * 0.1,
                1.0, 0.5,
            ),
            ref_mlx=bl_gemm_res, target_speedup=2.00, min_speedup=1.00,
            baseline_label="naive scalar Metal GEMM residual", continuous_reward=True, compile_ref=False,
            chain_arg_idx=2, n_buf=3, steps=4, rounds=4,
        ),
    ))

    # 3. Fused dual-projection SwiGLU GEMM: silu(X @ Wg^T) * (X @ Wu^T)
    def _o3() -> list[dict]:
        g = rng(4003)
        cases = []
        for m, k, n in [(1, 7, 5), (19, 37, 29), (35, 67, 41)]:
            x = g.standard_normal((m, k)).astype(np.float32) * 0.2
            wg = g.standard_normal((n, k)).astype(np.float32) * 0.2
            wu = g.standard_normal((n, k)).astype(np.float32) * 0.2
            cases.append({"args": (mx.array(x), mx.array(wg), mx.array(wu)), "expected": mx.array((_np_silu(x @ wg.T) * (x @ wu.T)).astype(np.float32)), "rtol": 1e-3, "atol": 1e-3, "min_parallel_work": m * n})
        return cases

    tasks.append(TaskSpec(
        "ood_perf_sg_dual_swiglu", "test_ood", "metal", "ood_perf_gemm", "metal_perf_dual_swiglu_gemm",
        metal_prompt(
            "ood_perf_sg_dual_swiglu", "metal_perf_dual_swiglu_gemm(x: mx.array, wg: mx.array, wu: mx.array) -> mx.array",
            "Fuse dual linear projections `silu(X @ Wg^T) * (X @ Wu^T)` for float32 `x` `(M, K)`, `wg` `(N, K)`, `wu` `(N, K)` in one `simdgroup_float8x8` tiled Metal kernel.",
            speed_target=1.80, speed_baseline="naive scalar Metal dual SwiGLU GEMM", continuous_speed=True,
        ),
        _o3,
        (
            "import mlx.core as mx\n\n"
            "_SRC = '''\n"
            "constexpr uint BM = 32, BN = 32, BK = 32;\n"
            "uint tid = thread_position_in_threadgroup.x, sg = tid >> 5;\n"
            "uint sg_r = (sg >> 1) * 16, sg_c = (sg & 1) * 16;\n"
            "uint bm = threadgroup_position_in_grid.y * BM, bn = threadgroup_position_in_grid.x * BN;\n"
            "uint M = x_shape[0], K = x_shape[1], N = wg_shape[0];\n"
            "threadgroup float Xs[BM][BK]; threadgroup float Bs[BK][BN];\n"
            "simdgroup_float8x8 ag[2][2], au[2][2];\n"
            "for (uint i = 0; i < 2; ++i) for (uint j = 0; j < 2; ++j) {\n"
            "    ag[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);\n"
            "    au[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);\n"
            "}\n"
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
            "    uint r = idx / BN, c = idx % BN;\n"
            "    if (bm + r < M && bn + c < N) { float gv = Xs[r][c]; out[(bm + r) * N + bn + c] = (gv / (1.0f + metal::exp(-gv))) * Bs[r][c]; }\n"
            "}\n"
            "'''\n"
            "_K = mx.fast.metal_kernel(name='op_dswg', input_names=['x', 'wg', 'wu'], output_names=['out'], header='#include <metal_simdgroup_matrix>\\n', source=_SRC)\n\n"
            "def metal_perf_dual_swiglu_gemm(x: mx.array, wg: mx.array, wu: mx.array) -> mx.array:\n"
            "    xc, gc, uc = mx.contiguous(x), mx.contiguous(wg), mx.contiguous(wu); m, n = xc.shape[0], gc.shape[0]\n"
            "    return _K(inputs=[xc, gc, uc], grid=(((n + 31) // 32) * 128, (m + 31) // 32, 1), threadgroup=(128, 1, 1), output_shapes=[(m, n)], output_dtypes=[mx.float32])[0]\n"
        ),
        require_threadgroup_mem=True,
        speed_bench=SpeedBenchSpec(
            make_args=lambda i: (
                mx.random.normal((512, 1024), dtype=mx.float32, key=mx.random.key(4050 + i)) * 0.1,
                mx.random.normal((1024, 1024), dtype=mx.float32, key=mx.random.key(4060 + i)) * 0.1,
                mx.random.normal((1024, 1024), dtype=mx.float32, key=mx.random.key(4070 + i)) * 0.1,
            ),
            ref_mlx=bl_dual_swiglu, target_speedup=1.80, min_speedup=1.00,
            baseline_label="naive scalar Metal dual SwiGLU GEMM", continuous_reward=True, compile_ref=False,
            chain_arg_idx=0, n_buf=3, steps=4, rounds=4,
        ),
    ))

    # 4. Fused Q4 dequant + simdgroup_float8x8 GEMM (vs mx.compile dequantize-then-matmul MLX!)
    def _q4_gemm_ref(x, qp, sc, bi):
        n, kp = qp.shape
        k = kp * 2
        lo, hi = (qp & 0x0F).astype(mx.float32), ((qp >> 4) & 0x0F).astype(mx.float32)
        w = (mx.stack([lo, hi], axis=-1).reshape(n, k // 32, 32) * sc[:, :, None] + bi[:, :, None]).reshape(n, k)
        return x @ w.T

    def _o4() -> list[dict]:
        g = rng(4004)
        cases = []
        for m, k, n in [(1, 32, 8), (19, 128, 29), (35, 256, 41)]:
            x = g.standard_normal((m, k)).astype(np.float32) * 0.2
            qr = g.integers(0, 16, size=(n, k), dtype=np.uint8)
            pk = (qr[:, 0::2] | (qr[:, 1::2] << 4)).astype(np.uint8)
            sc = g.uniform(0.02, 0.1, size=(n, k // 32)).astype(np.float32)
            bi = g.uniform(-0.2, 0.2, size=(n, k // 32)).astype(np.float32)
            w = qr.astype(np.float32) * np.repeat(sc, 32, axis=1) + np.repeat(bi, 32, axis=1)
            cases.append({"args": (mx.array(x), mx.array(pk), mx.array(sc), mx.array(bi)), "expected": mx.array((x @ w.T).astype(np.float32)), "rtol": 2e-3, "atol": 2e-3, "min_parallel_work": m * n})
        return cases

    tasks.append(TaskSpec(
        "ood_perf_sg_q4_gemm", "test_ood", "metal", "ood_perf_gemm", "metal_perf_q4_gemm",
        metal_prompt(
            "ood_perf_sg_q4_gemm", "metal_perf_q4_gemm(x: mx.array, q_packed: mx.array, scales: mx.array, biases: mx.array) -> mx.array",
            "Fuse 4-bit group-32 affine weight dequantization into shared memory with `simdgroup_float8x8` GEMM `X @ W^T` for float32 `x` `(M, K)`, uint8 `q_packed` `(N, K//2)` (low nibble = even k, high = odd k), `scales`/`biases` `(N, K//32)`.",
            speed_target=2.20, speed_baseline="mx.compile dequantize-then-matmul MLX", continuous_speed=True,
        ),
        _o4,
        (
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
            "    uint g = k0 >> 5;\n"
            "    uint r = tid >> 2, c = (tid & 3) * 8;\n"
            "    if (bm + BM <= M && k0 + BK <= K) {\n"
            "        uint ix = (bm + r) * K + k0 + c;\n"
            "        for (uint j = 0; j < 8; ++j) As[r][c + j] = x[ix + j];\n"
            "    } else {\n"
            "        for (uint j = 0; j < 8; ++j) As[r][c + j] = (bm + r < M && k0 + c + j < K) ? x[(bm + r) * K + k0 + c + j] : 0.0f;\n"
            "    }\n"
            "    for (uint idx = tid; idx < BN * 16; idx += 128) {\n"
            "        uint r = idx >> 4, p = idx & 15;\n"
            "        if (bn + r < N) {\n"
            "            uchar b = q_packed[(bn + r) * Kp + (k0 >> 1) + p];\n"
            "            float sc = scales[(bn + r) * ng + g], bi = biases[(bn + r) * ng + g];\n"
            "            Bs[p * 2][r] = (float)(b & 0x0Fu) * sc + bi;\n"
            "            Bs[p * 2 + 1][r] = (float)((b >> 4) & 0x0Fu) * sc + bi;\n"
            "        } else { Bs[p * 2][r] = 0.0f; Bs[p * 2 + 1][r] = 0.0f; }\n"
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
            "if (bm + BM <= M && bn + BN <= N) {\n"
            "    simdgroup_store(acc[0][0], &out[(bm + sg_r) * N + bn + sg_c], N); simdgroup_store(acc[0][1], &out[(bm + sg_r) * N + bn + sg_c + 8], N);\n"
            "    simdgroup_store(acc[1][0], &out[(bm + sg_r + 8) * N + bn + sg_c], N); simdgroup_store(acc[1][1], &out[(bm + sg_r + 8) * N + bn + sg_c + 8], N);\n"
            "} else {\n"
            "    simdgroup_store(acc[0][0], &As[sg_r][sg_c], 32); simdgroup_store(acc[0][1], &As[sg_r][sg_c + 8], 32);\n"
            "    simdgroup_store(acc[1][0], &As[sg_r + 8][sg_c], 32); simdgroup_store(acc[1][1], &As[sg_r + 8][sg_c + 8], 32);\n"
            "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
            "    for (uint idx = tid; idx < 1024; idx += 128) { uint r = idx / 32, c = idx % 32; if (bm + r < M && bn + c < N) out[(bm + r) * N + bn + c] = As[r][c]; }\n"
            "}\n"
            "'''\n"
            "_K = mx.fast.metal_kernel(name='op_q4gm', input_names=['x', 'q_packed', 'scales', 'biases'], output_names=['out'], header='#include <metal_simdgroup_matrix>\\n', source=_SRC)\n\n"
            "def metal_perf_q4_gemm(x: mx.array, q_packed: mx.array, scales: mx.array, biases: mx.array) -> mx.array:\n"
            "    xc, qc, sc, bc = mx.contiguous(x), mx.contiguous(q_packed), mx.contiguous(scales), mx.contiguous(biases)\n"
            "    m, n = xc.shape[0], qc.shape[0]\n"
            "    return _K(inputs=[xc, qc, sc, bc], grid=(((n + 31) // 32) * 128, (m + 31) // 32, 1), threadgroup=(128, 1, 1), output_shapes=[(m, n)], output_dtypes=[mx.float32])[0]\n"
        ),
        require_threadgroup_mem=True,
        speed_bench=SpeedBenchSpec(
            make_args=lambda i: (
                mx.random.normal((32, 4096), dtype=mx.float32, key=mx.random.key(4080 + i)) * 0.1,
                mx.random.randint(0, 256, (4096, 2048), dtype=mx.uint8, key=mx.random.key(4090 + i)),
                mx.random.uniform(0.01, 0.05, (4096, 128), dtype=mx.float32, key=mx.random.key(4100 + i)),
                mx.random.uniform(-0.1, 0.1, (4096, 128), dtype=mx.float32, key=mx.random.key(4110 + i)),
            ),
            ref_mlx=_q4_gemm_ref, target_speedup=2.20, min_speedup=1.00,
            baseline_label="mx.compile dequantize-then-matmul MLX", continuous_reward=True,
            chain_arg_idx=0, n_buf=3, steps=4, rounds=4,
        ),
    ))

    # 5. FP16 A^T @ B via simdgroup_half8x8
    def _o5() -> list[dict]:
        g = rng(4005)
        cases = []
        for k, m, n in [(8, 5, 7), (37, 19, 29), (67, 41, 35)]:
            a = (g.standard_normal((k, m)) * 0.1).astype(np.float16)
            b = (g.standard_normal((k, n)) * 0.1).astype(np.float16)
            ref = (a.astype(np.float32).T @ b.astype(np.float32)).astype(np.float16)
            cases.append({"args": (mx.array(a), mx.array(b)), "expected": mx.array(ref), "rtol": 3e-2, "atol": 3e-2, "min_parallel_work": m * n})
        return cases

    tasks.append(TaskSpec(
        "ood_perf_sg_gemm_at_b_f16", "test_ood", "metal", "ood_perf_gemm", "metal_perf_gemm_at_b_f16",
        metal_prompt(
            "ood_perf_sg_gemm_at_b_f16", "metal_perf_gemm_at_b_f16(a: mx.array, b: mx.array) -> mx.array",
            "Compute float16 `C = A^T @ B` (accumulating in float32, returning float16 `(M, N)`) for `a` `(K, M)` and `b` `(K, N)` using `simdgroup_half8x8` + `simdgroup_float8x8`.",
            speed_target=3.00, speed_baseline="naive scalar Metal FP16 A^T @ B", continuous_speed=True,
        ),
        _o5,
        (
            "import mlx.core as mx\n\n"
            "_SRC = '''\n"
            "constexpr uint BM = 32, BN = 32, BK = 32;\n"
            "uint tid = thread_position_in_threadgroup.x, sg = tid >> 5;\n"
            "uint sg_r = (sg >> 1) * 16, sg_c = (sg & 1) * 16;\n"
            "uint bm = threadgroup_position_in_grid.y * BM, bn = threadgroup_position_in_grid.x * BN;\n"
            "uint K = a_shape[0], M = a_shape[1], N = b_shape[1];\n"
            "threadgroup half As[BM][BK]; threadgroup half Bs[BK][BN];\n"
            "simdgroup_float8x8 acc[2][2];\n"
            "acc[0][0] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f); acc[0][1] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);\n"
            "acc[1][0] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f); acc[1][1] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);\n"
            "for (uint k0 = 0; k0 < K; k0 += BK) {\n"
            "    uint r = tid >> 2, c = (tid & 3) * 8;\n"
            "    if (k0 + r < K && bm + c + 7 < M) {\n"
            "        uint ia = (k0 + r) * M + bm + c;\n"
            "        for (uint j = 0; j < 8; ++j) As[c + j][r] = a[ia + j];\n"
            "    } else { for (uint j = 0; j < 8; ++j) As[c + j][r] = (k0 + r < K && bm + c + j < M) ? a[(k0 + r) * M + bm + c + j] : (half)0.0h; }\n"
            "    if (k0 + BK <= K && bn + BN <= N) {\n"
            "        uint ib = (k0 + r) * N + bn + c;\n"
            "        for (uint j = 0; j < 8; ++j) Bs[r][c + j] = b[ib + j];\n"
            "    } else { for (uint idx = tid; idx < BK * BN; idx += 128) { uint rr = idx / BN, cc = idx % BN; Bs[rr][cc] = (k0 + rr < K && bn + cc < N) ? b[(k0 + rr) * N + bn + cc] : (half)0.0h; } }\n"
            "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
            "    for (uint kk = 0; kk < BK; kk += 8) {\n"
            "        simdgroup_half8x8 ma0, ma1, mb0, mb1;\n"
            "        simdgroup_load(ma0, &As[sg_r][kk], BK); simdgroup_load(ma1, &As[sg_r + 8][kk], BK);\n"
            "        simdgroup_load(mb0, &Bs[kk][sg_c], BN); simdgroup_load(mb1, &Bs[kk][sg_c + 8], BN);\n"
            "        simdgroup_multiply_accumulate(acc[0][0], ma0, mb0, acc[0][0]); simdgroup_multiply_accumulate(acc[0][1], ma0, mb1, acc[0][1]);\n"
            "        simdgroup_multiply_accumulate(acc[1][0], ma1, mb0, acc[1][0]); simdgroup_multiply_accumulate(acc[1][1], ma1, mb1, acc[1][1]);\n"
            "    }\n"
            "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
            "}\n"
            "threadgroup float Cs[BM][BN];\n"
            "simdgroup_store(acc[0][0], &Cs[sg_r][sg_c], BN); simdgroup_store(acc[0][1], &Cs[sg_r][sg_c + 8], BN);\n"
            "simdgroup_store(acc[1][0], &Cs[sg_r + 8][sg_c], BN); simdgroup_store(acc[1][1], &Cs[sg_r + 8][sg_c + 8], BN);\n"
            "threadgroup_barrier(mem_flags::mem_threadgroup);\n"
            "for (uint idx = tid; idx < 1024; idx += 128) { uint r = idx / BN, c = idx % BN; if (bm + r < M && bn + c < N) out[(bm + r) * N + bn + c] = (half)Cs[r][c]; }\n"
            "'''\n"
            "_K = mx.fast.metal_kernel(name='op_atb16', input_names=['a', 'b'], output_names=['out'], header='#include <metal_simdgroup_matrix>\\n', source=_SRC)\n\n"
            "def metal_perf_gemm_at_b_f16(a: mx.array, b: mx.array) -> mx.array:\n"
            "    ac, bc = mx.contiguous(a), mx.contiguous(b); m, n = ac.shape[1], bc.shape[1]\n"
            "    return _K(inputs=[ac, bc], grid=(((n + 31) // 32) * 128, (m + 31) // 32, 1), threadgroup=(128, 1, 1), output_shapes=[(m, n)], output_dtypes=[mx.float16])[0]\n"
        ),
        require_threadgroup_mem=True,
        speed_bench=SpeedBenchSpec(
            make_args=lambda i: (
                (mx.random.normal((1024, 1024), key=mx.random.key(4120 + i)) * 0.05).astype(mx.float16),
                (mx.random.normal((1024, 1024), key=mx.random.key(4130 + i)) * 0.05).astype(mx.float16),
            ),
            ref_mlx=bl_gemm_at_b_f16, target_speedup=3.00, min_speedup=1.00,
            baseline_label="naive scalar Metal FP16 A^T @ B", continuous_reward=True, compile_ref=False,
            chain_arg_idx=0, n_buf=3, steps=4, rounds=4,
        ),
    ))

    # =========================================================================
    # SUB-FAMILY 2B OOD: Bit-Packed Quantized GEMVs (K-quant, NVFP4, FP8, NF4, Q6) (5 tasks)
    # =========================================================================

    # 6. 2-level K-quant Q4 GEMV
    def _q4k_ref(qb, ds, dsub, msub, x):
        m, hk = qb.shape
        k = hk * 2
        lo, hi = (qb & 0x0F).astype(mx.float32), ((qb >> 4) & 0x0F).astype(mx.float32)
        q = mx.stack([lo, hi], axis=-1).reshape(m, k // 32, 32)
        sc = (ds[:, :, None] * dsub.reshape(m, k // 256, 8)).reshape(m, k // 32, 1)
        return mx.sum((q * sc + msub[:, :, None]).reshape(m, k) * x[None, :], axis=1)

    def _o6() -> list[dict]:
        g = rng(4006)
        cases = []
        for m, k in [(1, 256), (13, 512), (9, 1024)]:
            qr = g.integers(0, 16, size=(m, k), dtype=np.uint8)
            pk = (qr[:, 0::2] | (qr[:, 1::2] << 4)).astype(np.uint8)
            ds = g.uniform(0.01, 0.05, size=(m, k // 256)).astype(np.float32)
            dsub = g.uniform(0.1, 1.0, size=(m, k // 32)).astype(np.float32)
            msub = g.uniform(-0.2, 0.2, size=(m, k // 32)).astype(np.float32)
            x = g.standard_normal((k,)).astype(np.float32) * 0.2
            sc = np.repeat(ds, 8, axis=1) * dsub
            w = qr.astype(np.float32) * np.repeat(sc, 32, axis=1) + np.repeat(msub, 32, axis=1)
            cases.append({"args": (mx.array(pk), mx.array(ds), mx.array(dsub), mx.array(msub), mx.array(x)), "expected": mx.array((w @ x).astype(np.float32)), "rtol": 1e-3, "atol": 1e-3, "min_parallel_work": m * k, "reduce_dim": k})
        return cases

    tasks.append(TaskSpec(
        "ood_perf_q4_2level_kquant_gemv", "test_ood", "metal", "ood_perf_quant", "metal_perf_q4_kquant_gemv",
        metal_prompt(
            "ood_perf_q4_2level_kquant_gemv",
            "metal_perf_q4_kquant_gemv(q4_bytes: mx.array, d_super: mx.array, d_sub: mx.array, m_sub: mx.array, x: mx.array) -> mx.array",
            "Implement 2-level K-quant Q4 GEMV (`K % 256 == 0`, up to `4096`): uint8 `q4_bytes` `(M, K//2)` packs low=even, high=odd nibbles, `scale = d_super[m, k//256] * d_sub[m, k//32]`, `bias = m_sub[m, k//32]`, returning `W @ x` `(M,)`.",
            speed_target=5.00, speed_baseline="mx.compile dequantize-then-matmul MLX", continuous_speed=True,
        ),
        _o6,
        (
            "import mlx.core as mx\n\n"
            "_SRC = '''\n"
            "uint row = threadgroup_position_in_grid.x, lid = thread_position_in_threadgroup.x, tgs = threads_per_threadgroup.x;\n"
            "uint K = x_shape[0], n_sb = K >> 8, n_sub = K >> 5, sg = lid >> 5, lane = lid & 31, nsg = tgs >> 5;\n"
            "uint row_b = row * (K >> 1); float acc = 0.0f;\n"
            "for (uint sb = sg; sb < n_sb; sb += nsg) {\n"
            "    float d0 = d_super[row * n_sb + sb];\n"
            "    for (uint s = 0; s < 8; ++s) {\n"
            "        uint sub_i = (sb << 3) + s;\n"
            "        float sc = d0 * d_sub[row * n_sub + sub_i], mn = m_sub[row * n_sub + sub_i];\n"
            "        uint kb = sub_i << 5;\n"
            "        uchar b = q4_bytes[row_b + (kb >> 1) + (lane >> 1)];\n"
            "        uint q = (lane & 1u) ? ((b >> 4) & 0x0Fu) : (b & 0x0Fu);\n"
            "        acc += ((float)q * sc + mn) * x[kb + lane];\n"
            "    }\n"
            "}\n"
            "acc = simd_sum(acc); threadgroup float sm[8]; if (lane == 0) sm[sg] = acc;\n"
            "threadgroup_barrier(mem_flags::mem_threadgroup);\n"
            "if (lid == 0) { float t = 0.0f; for (uint i = 0; i < nsg; ++i) t += sm[i]; out[row] = t; }\n"
            "'''\n"
            "_K = mx.fast.metal_kernel(name='op_q4k', input_names=['q4_bytes', 'd_super', 'd_sub', 'm_sub', 'x'], output_names=['out'], source=_SRC)\n\n"
            "def metal_perf_q4_kquant_gemv(q4_bytes: mx.array, d_super: mx.array, d_sub: mx.array, m_sub: mx.array, x: mx.array) -> mx.array:\n"
            "    ins = [mx.contiguous(a) for a in (q4_bytes, d_super, d_sub, m_sub, x)]; m, n_sb = ins[0].shape[0], ins[1].shape[1]\n"
            "    tg = min(256, max(32, n_sb * 32))\n"
            "    return _K(inputs=ins, grid=(m * tg, 1, 1), threadgroup=(tg, 1, 1), output_shapes=[(m,)], output_dtypes=[mx.float32])[0]\n"
        ),
        require_parallel_reduce=True,
        speed_bench=SpeedBenchSpec(
            make_args=lambda i: (
                mx.random.randint(0, 256, (2048, 2048), dtype=mx.uint8, key=mx.random.key(4140 + i)),
                mx.random.uniform(0.01, 0.05, (2048, 16), dtype=mx.float32, key=mx.random.key(4150 + i)),
                mx.random.uniform(0.1, 1.0, (2048, 128), dtype=mx.float32, key=mx.random.key(4160 + i)),
                mx.random.uniform(-0.2, 0.2, (2048, 128), dtype=mx.float32, key=mx.random.key(4170 + i)),
                mx.random.normal((4096,), dtype=mx.float32, key=mx.random.key(4180 + i)) * 0.1,
            ),
            ref_mlx=_q4k_ref, target_speedup=5.00, min_speedup=1.00,
            baseline_label="mx.compile dequantize-then-matmul MLX", continuous_reward=True,
            chain_arg_idx=4, n_buf=4, steps=8, rounds=4,
        ),
    ))

    # 7. NVFP4 E2M1 + group-16 float32 scale GEMV (direct Muse-Glimmer / gmlx format!)
    _NVFP4_MX = mx.array(_NVFP4_LUT)

    def _nvfp4_ref(qp, sc, x):
        m, hk = qp.shape
        k = hk * 2
        lo = _NVFP4_MX[(qp & 0x0F).astype(mx.int32)]
        hi = _NVFP4_MX[((qp >> 4) & 0x0F).astype(mx.int32)]
        w = (mx.stack([lo, hi], axis=-1).reshape(m, k // 16, 16) * sc[:, :, None]).reshape(m, k)
        return mx.sum(w * x[None, :], axis=1)

    def _o7() -> list[dict]:
        g = rng(4007)
        cases = []
        for m, k in [(1, 32), (13, 128), (9, 512)]:
            qr = g.integers(0, 16, size=(m, k), dtype=np.uint8)
            pk = (qr[:, 0::2] | (qr[:, 1::2] << 4)).astype(np.uint8)
            sc = g.uniform(0.01, 0.15, size=(m, k // 16)).astype(np.float32)
            x = g.standard_normal((k,)).astype(np.float32) * 0.2
            w = _NVFP4_LUT[qr] * np.repeat(sc, 16, axis=1)
            cases.append({"args": (mx.array(pk), mx.array(sc), mx.array(x)), "expected": mx.array((w @ x).astype(np.float32)), "rtol": 1e-3, "atol": 1e-3, "min_parallel_work": m * k, "reduce_dim": k})
        return cases

    tasks.append(TaskSpec(
        "ood_perf_nvfp4_e2m1_gemv", "test_ood", "metal", "ood_perf_quant", "metal_perf_nvfp4_gemv",
        metal_prompt(
            "ood_perf_nvfp4_e2m1_gemv", "metal_perf_nvfp4_gemv(q_packed: mx.array, scales: mx.array, x: mx.array) -> mx.array",
            "Implement NVFP4 (FP4 E2M1) group-16 GEMV (`K % 32 == 0`, up to `4096`): uint8 `q_packed` `(M, K//2)` packs two 4-bit E2M1 codes (low nibble = even k, high = odd k) decoded by a `constant float` table in `header=` `[0, 0.5, 1, 1.5, 2, 3, 4, 6, -0, -0.5, -1, -1.5, -2, -3, -4, -6]` multiplied by `scales[m, k//16]`. Return `W @ x` `(M,)`.",
            speed_target=5.00, speed_baseline="mx.compile dequantize-then-matmul MLX", continuous_speed=True,
        ),
        _o7,
        (
            "import mlx.core as mx\n\n"
            "_HDR = 'constant float NVLUT[16] = {0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f, -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f};\\n'\n"
            "_SRC = '''\n"
            "uint row = threadgroup_position_in_grid.x, lid = thread_position_in_threadgroup.x, tgs = threads_per_threadgroup.x;\n"
            "uint Kp = q_packed_shape[1], ng = scales_shape[1], sg = lid >> 5, lane = lid & 31, nsg = tgs >> 5;\n"
            "uint base = row * Kp, sbase = row * ng; float acc = 0.0f;\n"
            "for (uint g2 = sg; g2 < (ng >> 1); g2 += nsg) {\n"
            "    uint kb = g2 << 5;\n"
            "    float sc = scales[sbase + (g2 << 1) + (lane >> 4)];\n"
            "    uchar b = q_packed[base + (kb >> 1) + (lane >> 1)];\n"
            "    uint q = (lane & 1u) ? ((b >> 4) & 0x0Fu) : (b & 0x0Fu);\n"
            "    acc += NVLUT[q] * sc * x[kb + lane];\n"
            "}\n"
            "acc = simd_sum(acc); threadgroup float sm[8]; if (lane == 0) sm[sg] = acc;\n"
            "threadgroup_barrier(mem_flags::mem_threadgroup);\n"
            "if (lid == 0) { float t = 0.0f; for (uint i = 0; i < nsg; ++i) t += sm[i]; out[row] = t; }\n"
            "'''\n"
            "_K = mx.fast.metal_kernel(name='op_nvfp4', input_names=['q_packed', 'scales', 'x'], output_names=['out'], header=_HDR, source=_SRC)\n\n"
            "def metal_perf_nvfp4_gemv(q_packed: mx.array, scales: mx.array, x: mx.array) -> mx.array:\n"
            "    qc, sc, xc = mx.contiguous(q_packed), mx.contiguous(scales), mx.contiguous(x)\n"
            "    m, kp = qc.shape; tg = min(256, max(32, (kp // 16) * 32))\n"
            "    return _K(inputs=[qc, sc, xc], grid=(m * tg, 1, 1), threadgroup=(tg, 1, 1), output_shapes=[(m,)], output_dtypes=[mx.float32])[0]\n"
        ),
        require_parallel_reduce=True,
        speed_bench=SpeedBenchSpec(
            make_args=lambda i: (
                mx.random.randint(0, 256, (2048, 2048), dtype=mx.uint8, key=mx.random.key(4190 + i)),
                mx.random.uniform(0.01, 0.1, (2048, 256), dtype=mx.float32, key=mx.random.key(4200 + i)),
                mx.random.normal((4096,), dtype=mx.float32, key=mx.random.key(4210 + i)) * 0.1,
            ),
            ref_mlx=_nvfp4_ref, target_speedup=5.00, min_speedup=1.00,
            baseline_label="mx.compile dequantize-then-matmul MLX", continuous_reward=True,
            chain_arg_idx=2, n_buf=4, steps=8, rounds=4,
        ),
    ))

    # 8. FP8 E4M3FN software-decoded GEMV + row scale
    def _o8() -> list[dict]:
        g = rng(4008)
        cases = []
        for m, k in [(1, 32), (13, 137), (9, 512)]:
            sign = g.integers(0, 2, size=(m, k), dtype=np.uint8)
            exp = g.integers(0, 14, size=(m, k), dtype=np.uint8)
            man = g.integers(0, 8, size=(m, k), dtype=np.uint8)
            raw = ((sign << 7) | (exp << 3) | man).astype(np.uint8)
            raw[0, 0] = 0x05  # subnormal
            raw[0, 1] = 0x80  # -0.0
            sc = g.uniform(0.02, 0.2, size=(m,)).astype(np.float32)
            x = g.standard_normal((k,)).astype(np.float32)
            ref = ((_fp8_e4m3_decode_np(raw) @ x) * sc).astype(np.float32)
            cases.append({"args": (mx.array(raw), mx.array(sc), mx.array(x)), "expected": mx.array(ref), "rtol": 1e-3, "atol": 1e-3, "min_parallel_work": m * k, "reduce_dim": k})
        return cases

    tasks.append(TaskSpec(
        "ood_perf_fp8_e4m3_gemv", "test_ood", "metal", "ood_perf_quant", "metal_perf_fp8_e4m3_gemv",
        metal_prompt(
            "ood_perf_fp8_e4m3_gemv", "metal_perf_fp8_e4m3_gemv(w_fp8: mx.array, row_scales: mx.array, x: mx.array) -> mx.array",
            "Software-decode uint8 FP8 E4M3FN (`sign=b>>7`, `exp=(b>>3)&15`, `man=b&7`, bias=7, subnormals `(man/8)*2^-6`) and compute `(W @ x) * row_scales` on `(M, K)` in one parallel SIMD Metal kernel.",
            speed_target=2.50, speed_baseline="naive 1-thread-per-row Metal FP8 GEMV", continuous_speed=True,
        ),
        _o8,
        (
            "import mlx.core as mx\n\n"
            "_SRC = '''\n"
            "uint row = threadgroup_position_in_grid.x, lid = thread_position_in_threadgroup.x, tgs = threads_per_threadgroup.x;\n"
            "uint K = w_fp8_shape[1], base = row * K; float acc = 0.0f;\n"
            "for (uint k = lid; k < K; k += tgs) {\n"
            "    uint b = (uint)w_fp8[base + k];\n"
            "    uint s = b >> 7, e = (b >> 3) & 15u, m = b & 7u;\n"
            "    float val = (e == 0u) ? ((float)m * 0.001953125f) : ((1.0f + (float)m * 0.125f) * metal::ldexp(1.0f, (int)e - 7));\n"
            "    if (s) val = -val;\n"
            "    acc += val * x[k];\n"
            "}\n"
            "acc = simd_sum(acc); threadgroup float sm[8]; uint sg = lid >> 5, lane = lid & 31, nsg = (tgs + 31) >> 5;\n"
            "if (lane == 0) sm[sg] = acc; threadgroup_barrier(mem_flags::mem_threadgroup);\n"
            "if (lid == 0) { float t = 0.0f; for (uint i = 0; i < nsg; ++i) t += sm[i]; out[row] = t * row_scales[row]; }\n"
            "'''\n"
            "_K = mx.fast.metal_kernel(name='op_fp8', input_names=['w_fp8', 'row_scales', 'x'], output_names=['out'], source=_SRC)\n\n"
            "def metal_perf_fp8_e4m3_gemv(w_fp8: mx.array, row_scales: mx.array, x: mx.array) -> mx.array:\n"
            "    wc, sc, xc = mx.contiguous(w_fp8), mx.contiguous(row_scales), mx.contiguous(x)\n"
            "    m, k = wc.shape; tg = min(256, max(32, ((k + 31) // 32) * 32))\n"
            "    return _K(inputs=[wc, sc, xc], grid=(m * tg, 1, 1), threadgroup=(tg, 1, 1), output_shapes=[(m,)], output_dtypes=[mx.float32])[0]\n"
        ),
        require_parallel_reduce=True,
        speed_bench=SpeedBenchSpec(
            make_args=lambda i: (
                mx.random.randint(0, 112, (512, 4096), dtype=mx.uint8, key=mx.random.key(4220 + i)),
                mx.random.uniform(0.02, 0.2, (512,), dtype=mx.float32, key=mx.random.key(4230 + i)),
                mx.random.normal((4096,), dtype=mx.float32, key=mx.random.key(4240 + i)) * 0.1,
            ),
            ref_mlx=bl_fp8_gemv, target_speedup=2.50, min_speedup=1.00,
            baseline_label="naive 1-thread-per-row Metal FP8 GEMV", continuous_reward=True, compile_ref=False,
            chain_arg_idx=2, n_buf=4, steps=6, rounds=4,
        ),
    ))

    # 9. NF4 (NormalFloat 4-bit LUT) group-64 GEMV
    _NF4_MX = mx.array(_NF4_LUT)

    def _nf4_ref(qp, sc, x):
        m, hk = qp.shape
        k = hk * 2
        lo = _NF4_MX[(qp & 0x0F).astype(mx.int32)]
        hi = _NF4_MX[((qp >> 4) & 0x0F).astype(mx.int32)]
        w = (mx.stack([lo, hi], axis=-1).reshape(m, k // 64, 64) * sc[:, :, None]).reshape(m, k)
        return mx.sum(w * x[None, :], axis=1)

    def _o9() -> list[dict]:
        g = rng(4009)
        cases = []
        for m, k in [(1, 64), (13, 128), (9, 512)]:
            qr = g.integers(0, 16, size=(m, k), dtype=np.uint8)
            pk = (qr[:, 0::2] | (qr[:, 1::2] << 4)).astype(np.uint8)
            sc = g.uniform(0.05, 0.3, size=(m, k // 64)).astype(np.float32)
            x = g.standard_normal((k,)).astype(np.float32) * 0.2
            w = _NF4_LUT[qr] * np.repeat(sc, 64, axis=1)
            cases.append({"args": (mx.array(pk), mx.array(sc), mx.array(x)), "expected": mx.array((w @ x).astype(np.float32)), "rtol": 1e-3, "atol": 1e-3, "min_parallel_work": m * k, "reduce_dim": k})
        return cases

    tasks.append(TaskSpec(
        "ood_perf_nf4_g64_gemv", "test_ood", "metal", "ood_perf_quant", "metal_perf_nf4_g64_gemv",
        metal_prompt(
            "ood_perf_nf4_g64_gemv", "metal_perf_nf4_g64_gemv(q_packed: mx.array, scales: mx.array, x: mx.array) -> mx.array",
            "Implement NF4 group-64 GEMV (`K % 64 == 0`, up to `4096`): uint8 `q_packed` `(M, K//2)` packs low=even, high=odd nibbles decoded via a `constant float` NormalFloat table in `header=` `[-1.0, -0.6961928, -0.52507305, -0.3949175, -0.28444138, -0.18477343, -0.09105004, 0.0, 0.0795803, 0.1609302, 0.2461123, 0.33791524, 0.44070983, 0.562617, 0.72295684, 1.0]` scaled by `scales[m, k//64]`. Return `W @ x` `(M,)`.",
            speed_target=5.00, speed_baseline="mx.compile dequantize-then-matmul MLX", continuous_speed=True,
        ),
        _o9,
        (
            "import mlx.core as mx\n\n"
            "_HDR = 'constant float NF4LUT[16] = {-1.0f, -0.6961928f, -0.52507305f, -0.3949175f, -0.28444138f, -0.18477343f, -0.09105004f, 0.0f, 0.0795803f, 0.1609302f, 0.2461123f, 0.33791524f, 0.44070983f, 0.562617f, 0.72295684f, 1.0f};\\n'\n"
            "_SRC = '''\n"
            "uint row = threadgroup_position_in_grid.x, lid = thread_position_in_threadgroup.x, tgs = threads_per_threadgroup.x;\n"
            "uint Kp = q_packed_shape[1], ng = scales_shape[1], sg = lid >> 5, lane = lid & 31, nsg = tgs >> 5;\n"
            "uint base = row * Kp, sbase = row * ng; float acc = 0.0f;\n"
            "for (uint g = sg; g < ng; g += nsg) {\n"
            "    float sc = scales[sbase + g]; uint kb = g << 6;\n"
            "    uchar b0 = q_packed[base + (kb >> 1) + lane];\n"
            "    acc += (NF4LUT[b0 & 15u] * x[kb + 2 * lane] + NF4LUT[b0 >> 4] * x[kb + 2 * lane + 1]) * sc;\n"
            "}\n"
            "acc = simd_sum(acc); threadgroup float sm[8]; if (lane == 0) sm[sg] = acc;\n"
            "threadgroup_barrier(mem_flags::mem_threadgroup);\n"
            "if (lid == 0) { float t = 0.0f; for (uint i = 0; i < nsg; ++i) t += sm[i]; out[row] = t; }\n"
            "'''\n"
            "_K = mx.fast.metal_kernel(name='op_nf4', input_names=['q_packed', 'scales', 'x'], output_names=['out'], header=_HDR, source=_SRC)\n\n"
            "def metal_perf_nf4_g64_gemv(q_packed: mx.array, scales: mx.array, x: mx.array) -> mx.array:\n"
            "    qc, sc, xc = mx.contiguous(q_packed), mx.contiguous(scales), mx.contiguous(x)\n"
            "    m, ng = qc.shape[0], sc.shape[1]; tg = min(256, max(32, ng * 32))\n"
            "    return _K(inputs=[qc, sc, xc], grid=(m * tg, 1, 1), threadgroup=(tg, 1, 1), output_shapes=[(m,)], output_dtypes=[mx.float32])[0]\n"
        ),
        require_parallel_reduce=True,
        speed_bench=SpeedBenchSpec(
            make_args=lambda i: (
                mx.random.randint(0, 256, (2048, 2048), dtype=mx.uint8, key=mx.random.key(4250 + i)),
                mx.random.uniform(0.05, 0.3, (2048, 64), dtype=mx.float32, key=mx.random.key(4260 + i)),
                mx.random.normal((4096,), dtype=mx.float32, key=mx.random.key(4270 + i)) * 0.1,
            ),
            ref_mlx=_nf4_ref, target_speedup=5.00, min_speedup=1.00,
            baseline_label="mx.compile dequantize-then-matmul MLX", continuous_reward=True,
            chain_arg_idx=2, n_buf=4, steps=8, rounds=4,
        ),
    ))

    # 10. Q6 split low-4 + high-2 K-quant style GEMV
    def _q6_ref(ql, qh, sc, x):
        m, hk = ql.shape
        k = hk * 2
        lo4 = mx.stack([(ql & 0x0F).astype(mx.int32), ((ql >> 4) & 0x0F).astype(mx.int32)], axis=-1).reshape(m, k)
        hi2 = mx.stack([
            (qh & 0x03).astype(mx.int32),
            ((qh >> 2) & 0x03).astype(mx.int32),
            ((qh >> 4) & 0x03).astype(mx.int32),
            ((qh >> 6) & 0x03).astype(mx.int32),
        ], axis=-1).reshape(m, k)
        q = (lo4 | (hi2 << 4)).astype(mx.float32) - 32.0
        w = (q.reshape(m, k // 32, 32) * sc[:, :, None]).reshape(m, k)
        return mx.sum(w * x[None, :], axis=1)

    def _o10() -> list[dict]:
        g = rng(4010)
        cases = []
        for m, k in [(1, 32), (13, 128), (9, 512)]:
            qr = g.integers(0, 64, size=(m, k), dtype=np.uint8)
            lo = qr & 0x0F
            hi = (qr >> 4) & 0x03
            ql = (lo[:, 0::2] | (lo[:, 1::2] << 4)).astype(np.uint8)
            qh = (hi[:, 0::4] | (hi[:, 1::4] << 2) | (hi[:, 2::4] << 4) | (hi[:, 3::4] << 6)).astype(np.uint8)
            sc = g.uniform(0.01, 0.08, size=(m, k // 32)).astype(np.float32)
            x = g.standard_normal((k,)).astype(np.float32) * 0.2
            w = (qr.astype(np.float32) - 32.0) * np.repeat(sc, 32, axis=1)
            cases.append({"args": (mx.array(ql), mx.array(qh), mx.array(sc), mx.array(x)), "expected": mx.array((w @ x).astype(np.float32)), "rtol": 1e-3, "atol": 1e-3, "min_parallel_work": m * k, "reduce_dim": k})
        return cases

    tasks.append(TaskSpec(
        "ood_perf_q6_split_gemv", "test_ood", "metal", "ood_perf_quant", "metal_perf_q6_split_gemv",
        metal_prompt(
            "ood_perf_q6_split_gemv", "metal_perf_q6_split_gemv(ql: mx.array, qh: mx.array, scales: mx.array, x: mx.array) -> mx.array",
            "Implement Q6_K-style split-bit 6-bit group-32 GEMV (`K % 32 == 0`, up to `4096`): uint8 `ql` `(M, K//2)` holds low 4 bits (low=even, high=odd), uint8 `qh` `(M, K//4)` holds high 2 bits (4 per byte, bits `2*(k%4)`), `w = (float(lo4 | (hi2 << 4)) - 32.0) * scales[m, k//32]`, returning `W @ x` `(M,)`.",
            speed_target=5.00, speed_baseline="mx.compile dequantize-then-matmul MLX", continuous_speed=True,
        ),
        _o10,
        (
            "import mlx.core as mx\n\n"
            "_SRC = '''\n"
            "uint row = threadgroup_position_in_grid.x, lid = thread_position_in_threadgroup.x, tgs = threads_per_threadgroup.x;\n"
            "uint Kl = ql_shape[1], Kh = qh_shape[1], ng = scales_shape[1], sg = lid >> 5, lane = lid & 31, nsg = tgs >> 5;\n"
            "uint bl = row * Kl, bh = row * Kh, bs = row * ng; float acc = 0.0f;\n"
            "for (uint g = sg; g < ng; g += nsg) {\n"
            "    float sc = scales[bs + g]; uint kb = g << 5;\n"
            "    uchar b_l = ql[bl + (kb >> 1) + (lane >> 1)];\n"
            "    uchar b_h = qh[bh + (kb >> 2) + (lane >> 2)];\n"
            "    uint lo = (lane & 1u) ? ((b_l >> 4) & 0x0Fu) : (b_l & 0x0Fu);\n"
            "    uint hi = (b_h >> ((lane & 3u) * 2u)) & 0x03u;\n"
            "    acc += ((float)(lo | (hi << 4)) - 32.0f) * sc * x[kb + lane];\n"
            "}\n"
            "acc = simd_sum(acc); threadgroup float sm[8]; if (lane == 0) sm[sg] = acc;\n"
            "threadgroup_barrier(mem_flags::mem_threadgroup);\n"
            "if (lid == 0) { float t = 0.0f; for (uint i = 0; i < nsg; ++i) t += sm[i]; out[row] = t; }\n"
            "'''\n"
            "_K = mx.fast.metal_kernel(name='op_q6', input_names=['ql', 'qh', 'scales', 'x'], output_names=['out'], source=_SRC)\n\n"
            "def metal_perf_q6_split_gemv(ql: mx.array, qh: mx.array, scales: mx.array, x: mx.array) -> mx.array:\n"
            "    ins = [mx.contiguous(a) for a in (ql, qh, scales, x)]; m, ng = ins[0].shape[0], ins[2].shape[1]\n"
            "    tg = min(256, max(32, ng * 32))\n"
            "    return _K(inputs=ins, grid=(m * tg, 1, 1), threadgroup=(tg, 1, 1), output_shapes=[(m,)], output_dtypes=[mx.float32])[0]\n"
        ),
        require_parallel_reduce=True,
        speed_bench=SpeedBenchSpec(
            make_args=lambda i: (
                mx.random.randint(0, 256, (2048, 2048), dtype=mx.uint8, key=mx.random.key(4280 + i)),
                mx.random.randint(0, 256, (2048, 1024), dtype=mx.uint8, key=mx.random.key(4290 + i)),
                mx.random.uniform(0.01, 0.05, (2048, 128), dtype=mx.float32, key=mx.random.key(4300 + i)),
                mx.random.normal((4096,), dtype=mx.float32, key=mx.random.key(4310 + i)) * 0.1,
            ),
            ref_mlx=_q6_ref, target_speedup=5.00, min_speedup=1.00,
            baseline_label="mx.compile dequantize-then-matmul MLX", continuous_reward=True,
            chain_arg_idx=3, n_buf=4, steps=8, rounds=4,
        ),
    ))

    # =========================================================================
    # SUB-FAMILY 2C OOD: Sparse, Sort, Top-K & MoE Scatter (4 tasks)
    # =========================================================================

    # 11. SIMD-parallel CSR SpMV
    def _make_csr(seed: int, m: int, n: int, avg_nnz: int):
        g = rng(seed)
        counts = g.integers(max(0, avg_nnz // 2), avg_nnz + avg_nnz // 2 + 1, size=(m,), dtype=np.int32)
        if m > 4:
            counts[2] = 0  # empty row edge case
        rp = np.concatenate([[0], np.cumsum(counts)]).astype(np.int32)
        nnz = int(rp[-1])
        ci = g.integers(0, n, size=(nnz,), dtype=np.int32)
        vals = g.standard_normal((nnz,)).astype(np.float32)
        x = g.standard_normal((n,)).astype(np.float32)
        return rp, ci, vals, x

    def _o11() -> list[dict]:
        cases = []
        for seed, m, n, deg in [(4011, 5, 11, 4), (4012, 37, 64, 16), (4013, 29, 128, 40)]:
            rp, ci, vals, x = _make_csr(seed, m, n, deg)
            ref = np.zeros((m,), dtype=np.float32)
            for r in range(m):
                ref[r] = np.sum(vals[rp[r] : rp[r + 1]] * x[ci[rp[r] : rp[r + 1]]])
            cases.append({"args": (mx.array(rp), mx.array(ci), mx.array(vals), mx.array(x)), "expected": mx.array(ref), "rtol": 1e-4, "atol": 1e-4, "min_parallel_work": m * 32, "reduce_dim": 32})
        return cases

    _CSR_BENCH_DATA = [_make_csr(4320 + i, 512, 4096, 512) for i in range(4)]

    tasks.append(TaskSpec(
        "ood_perf_spmv_csr", "test_ood", "metal", "ood_perf_sparse", "metal_perf_spmv_csr",
        metal_prompt(
            "ood_perf_spmv_csr", "metal_perf_spmv_csr(row_ptr: mx.array, col_idx: mx.array, values: mx.array, x: mx.array) -> mx.array",
            "Compute CSR sparse matrix-vector product `y = A @ x` (`row_ptr` int32 `(M+1,)`, `col_idx` int32 `(nnz,)`, `values` float32 `(nnz,)`, `x` float32 `(N,)`) using parallel threadgroup/SIMD reduction per row with `simd_sum`.",
            speed_target=2.00, speed_baseline="naive 1-thread-per-row Metal SpMV", continuous_speed=True,
        ),
        _o11,
        (
            "import mlx.core as mx\n\n"
            "_SRC = '''\n"
            "uint row = threadgroup_position_in_grid.x, lid = thread_position_in_threadgroup.x, tgs = threads_per_threadgroup.x;\n"
            "int s = row_ptr[row], e = row_ptr[row + 1]; float acc = 0.0f;\n"
            "for (int k = s + (int)lid; k < e; k += (int)tgs) acc += values[k] * x[col_idx[k]];\n"
            "acc = simd_sum(acc); threadgroup float sm[8]; uint sg = lid >> 5, lane = lid & 31, nsg = tgs >> 5;\n"
            "if (lane == 0) sm[sg] = acc; threadgroup_barrier(mem_flags::mem_threadgroup);\n"
            "if (lid == 0) { float tot = 0.0f; for (uint i = 0; i < nsg; ++i) tot += sm[i]; out[row] = tot; }\n"
            "'''\n"
            "_K = mx.fast.metal_kernel(name='op_spmv', input_names=['row_ptr', 'col_idx', 'values', 'x'], output_names=['out'], source=_SRC)\n\n"
            "def metal_perf_spmv_csr(row_ptr: mx.array, col_idx: mx.array, values: mx.array, x: mx.array) -> mx.array:\n"
            "    ins = [mx.contiguous(a) for a in (row_ptr, col_idx, values, x)]; m = ins[0].shape[0] - 1\n"
            "    return _K(inputs=ins, grid=(m * 128, 1, 1), threadgroup=(128, 1, 1), output_shapes=[(m,)], output_dtypes=[mx.float32])[0]\n"
        ),
        require_parallel_reduce=True,
        speed_bench=SpeedBenchSpec(
            make_args=lambda i: tuple(mx.array(a) for a in _CSR_BENCH_DATA[i]),
            ref_mlx=bl_spmv, target_speedup=2.00, min_speedup=1.00,
            baseline_label="naive 1-thread-per-row Metal SpMV", continuous_reward=True, compile_ref=False,
            chain_arg_idx=3, n_buf=4, steps=6, rounds=4,
        ),
    ))

    # 12. Shared-memory Bitonic Key-Value Sort (D <= 256)
    def _o12() -> list[dict]:
        g = rng(4014)
        cases = []
        for m, d in [(1, 7), (11, 37), (7, 128)]:
            k_np = g.standard_normal((m, d)).astype(np.float32)
            v_np = np.broadcast_to(np.arange(d, dtype=np.int32), (m, d)).copy()
            order = np.argsort(k_np, axis=-1, kind="stable")
            ks = np.take_along_axis(k_np, order, axis=-1)
            vs = np.take_along_axis(v_np, order, axis=-1)
            cases.append({"args": (mx.array(k_np), mx.array(v_np)), "expected": (mx.array(ks), mx.array(vs)), "rtol": 1e-5, "atol": 1e-5, "min_parallel_work": m * d, "reduce_dim": d})
        return cases

    tasks.append(TaskSpec(
        "ood_perf_bitonic_sort", "test_ood", "metal", "ood_perf_sparse", "metal_perf_bitonic_sort_kv",
        metal_prompt(
            "ood_perf_bitonic_sort", "metal_perf_bitonic_sort_kv(keys: mx.array, vals: mx.array) -> tuple[mx.array, mx.array]",
            "Sort each row of float32 `keys` `(M, D)` (`D <= 256`) ascending alongside int32 `vals` `(M, D)` in shared `threadgroup` memory using a parallel bitonic sort network, returning `(sorted_keys, sorted_vals)`.",
            speed_target=5.00, speed_baseline="naive serial-row Metal sort", continuous_speed=True,
        ),
        _o12,
        (
            "import mlx.core as mx\n\n"
            "_SRC = '''\n"
            "uint row = threadgroup_position_in_grid.x, lid = thread_position_in_threadgroup.x;\n"
            "uint D = keys_shape[1], base = row * D;\n"
            "threadgroup float sk[256]; threadgroup int sv[256];\n"
            "sk[lid] = (lid < D) ? keys[base + lid] : INFINITY;\n"
            "sv[lid] = (lid < D) ? vals[base + lid] : 0;\n"
            "threadgroup_barrier(mem_flags::mem_threadgroup);\n"
            "for (uint k = 2; k <= 256; k <<= 1) {\n"
            "    for (uint j = k >> 1; j > 0; j >>= 1) {\n"
            "        uint ixj = lid ^ j;\n"
            "        if (ixj > lid) {\n"
            "            bool asc = ((lid & k) == 0);\n"
            "            float a = sk[lid], b = sk[ixj];\n"
            "            if ((asc && a > b) || (!asc && a < b)) {\n"
            "                sk[lid] = b; sk[ixj] = a; int t = sv[lid]; sv[lid] = sv[ixj]; sv[ixj] = t;\n"
            "            }\n"
            "        }\n"
            "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
            "    }\n"
            "}\n"
            "if (lid < D) { ok[base + lid] = sk[lid]; ov[base + lid] = sv[lid]; }\n"
            "'''\n"
            "_K = mx.fast.metal_kernel(name='op_bsrt', input_names=['keys', 'vals'], output_names=['ok', 'ov'], source=_SRC)\n\n"
            "def metal_perf_bitonic_sort_kv(keys: mx.array, vals: mx.array) -> tuple[mx.array, mx.array]:\n"
            "    kc, vc = mx.contiguous(keys), mx.contiguous(vals); m, d = kc.shape\n"
            "    ok, ov = _K(inputs=[kc, vc], grid=(m * 256, 1, 1), threadgroup=(256, 1, 1), output_shapes=[(m, d), (m, d)], output_dtypes=[mx.float32, mx.int32])\n"
            "    return ok, ov\n"
        ),
        require_threadgroup_mem=True,
        speed_bench=SpeedBenchSpec(
            make_args=lambda i: (
                mx.random.normal((2048, 256), dtype=mx.float32, key=mx.random.key(4330 + i)),
                mx.broadcast_to(mx.arange(256, dtype=mx.int32), (2048, 256)),
            ),
            ref_mlx=bl_bitonic, target_speedup=5.00, min_speedup=1.00,
            baseline_label="naive serial-row Metal sort", continuous_reward=True, compile_ref=False,
            chain_arg_idx=0, n_buf=4, steps=4, rounds=4,
            bench_check=lambda yc, yr, ca: (
                (False, "bench_sorted_keys_mismatch")
                if not np.allclose(np.array(yc[0]), np.array(yr[0]), rtol=1e-5, atol=1e-5)
                else (
                    (False, "bench_sorted_vals_not_permutation")
                    if not np.array_equal(
                        np.sort(np.array(yc[1]), axis=-1),
                        np.broadcast_to(np.arange(yc[1].shape[1], dtype=np.int32), yc[1].shape),
                    )
                    else (
                        (False, "bench_kv_pair_mismatch")
                        if not np.allclose(
                            np.take_along_axis(np.array(ca[0]), np.array(yc[1]), axis=-1),
                            np.array(yc[0]),
                            rtol=1e-5,
                            atol=1e-5,
                        )
                        else (True, "ok")
                    )
                )
            ),
        ),
    ))

    # 13. SIMD-parallel Top-4 per row
    def _o13() -> list[dict]:
        g = rng(4015)
        cases = []
        for m, d in [(1, 8), (13, 64), (9, 256)]:
            x_np = g.standard_normal((m, d)).astype(np.float32)
            idx = np.argsort(-x_np, axis=-1, kind="stable")[:, :4].astype(np.int32)
            vals = np.take_along_axis(x_np, idx, axis=-1).astype(np.float32)
            cases.append({"args": (mx.array(x_np),), "expected": (mx.array(vals), mx.array(idx)), "rtol": 1e-5, "atol": 1e-5, "min_parallel_work": m * d, "reduce_dim": d})
        return cases

    tasks.append(TaskSpec(
        "ood_perf_topk4_simd", "test_ood", "metal", "ood_perf_sparse", "metal_perf_topk4_rows",
        metal_prompt(
            "ood_perf_topk4_simd", "metal_perf_topk4_rows(x: mx.array) -> tuple[mx.array, mx.array]",
            "Return descending top-4 `(values, indices)` (`(M, 4)` float32, `(M, 4)` int32, breaking ties toward smaller index) for each row of float32 `(M, D)` (`D >= 4`) in one SIMD-parallel Metal kernel.",
            speed_target=4.00, speed_baseline="naive serial-row Metal top-4", continuous_speed=True,
        ),
        _o13,
        (
            "import mlx.core as mx\n\n"
            "_SRC = '''\n"
            "uint row = threadgroup_position_in_grid.x, lane = thread_position_in_threadgroup.x;\n"
            "uint D = x_shape[1], base = row * D;\n"
            "float bv[4] = {-INFINITY, -INFINITY, -INFINITY, -INFINITY};\n"
            "int bi[4] = {-1, -1, -1, -1};\n"
            "for (uint c = lane; c < D; c += 32) {\n"
            "    float v = x[base + c]; int id = (int)c;\n"
            "    for (int k = 0; k < 4; ++k) {\n"
            "        if (v > bv[k] || (v == bv[k] && (bi[k] < 0 || id < bi[k]))) {\n"
            "            for (int s = 3; s > k; --s) { bv[s] = bv[s - 1]; bi[s] = bi[s - 1]; }\n"
            "            bv[k] = v; bi[k] = id; break;\n"
            "        }\n"
            "    }\n"
            "}\n"
            "int ptr = 0;\n"
            "for (int out_k = 0; out_k < 4; ++out_k) {\n"
            "    float cv = (ptr < 4) ? bv[ptr] : -INFINITY;\n"
            "    int ci = (ptr < 4) ? bi[ptr] : -1;\n"
            "    float gv = simd_max(cv);\n"
            "    uint min_i = simd_min((cv == gv && ci >= 0) ? (uint)ci : 0xFFFFFFFFu);\n"
            "    if (cv == gv && ci >= 0 && (uint)ci == min_i) ptr++;\n"
            "    if (lane == 0) { ov[row * 4 + out_k] = gv; oi[row * 4 + out_k] = (int)min_i; }\n"
            "}\n"
            "'''\n"
            "_K = mx.fast.metal_kernel(name='op_tk4', input_names=['x'], output_names=['ov', 'oi'], source=_SRC)\n\n"
            "def metal_perf_topk4_rows(x: mx.array) -> tuple[mx.array, mx.array]:\n"
            "    xc = mx.contiguous(x); m = xc.shape[0]\n"
            "    ov, oi = _K(inputs=[xc], grid=(m * 32, 1, 1), threadgroup=(32, 1, 1), output_shapes=[(m, 4), (m, 4)], output_dtypes=[mx.float32, mx.int32])\n"
            "    return ov, oi\n"
        ),
        require_parallel_reduce=True,
        speed_bench=SpeedBenchSpec(
            make_args=lambda i: (mx.random.normal((512, 2048), dtype=mx.float32, key=mx.random.key(4340 + i)),),
            ref_mlx=bl_topk4, target_speedup=4.00, min_speedup=1.00,
            baseline_label="naive serial-row Metal top-4", continuous_reward=True, compile_ref=False,
            chain_arg_idx=0, n_buf=4, steps=6, rounds=4,
        ),
    ))

    # 14. Shared-memory tiled CSR SpMM (Y = A_csr @ B_dense)
    def _make_spmm(seed: int, m: int, k_dim: int, n: int, deg: int):
        g = rng(seed)
        counts = g.integers(max(0, deg // 2), deg + deg // 2 + 1, size=(m,), dtype=np.int32)
        if m > 4:
            counts[2] = 0
        rp = np.concatenate([[0], np.cumsum(counts)]).astype(np.int32)
        nnz = int(rp[-1])
        ci = g.integers(0, k_dim, size=(nnz,), dtype=np.int32)
        vals = g.standard_normal((nnz,)).astype(np.float32) * 0.3
        b = g.standard_normal((k_dim, n)).astype(np.float32) * 0.3
        return rp, ci, vals, b

    def _o14() -> list[dict]:
        cases = []
        for seed, m, k_dim, n, deg in [(4016, 5, 11, 7, 4), (4021, 19, 64, 37, 16), (4022, 13, 128, 133, 32)]:
            rp, ci, vals, b = _make_spmm(seed, m, k_dim, n, deg)
            ref = np.zeros((m, n), dtype=np.float32)
            for r in range(m):
                if rp[r] < rp[r + 1]:
                    ref[r] = vals[rp[r] : rp[r + 1]] @ b[ci[rp[r] : rp[r + 1]]]
            cases.append({"args": (mx.array(rp), mx.array(ci), mx.array(vals), mx.array(b)), "expected": mx.array(ref), "rtol": 1e-3, "atol": 1e-3, "min_parallel_work": m * n})
        return cases

    _SPMM_BENCH_DATA = [_make_spmm(4350 + i, 512, 1024, 128, 64) for i in range(4)]

    tasks.append(TaskSpec(
        "ood_perf_csr_spmm", "test_ood", "metal", "ood_perf_sparse", "metal_perf_csr_spmm",
        metal_prompt(
            "ood_perf_csr_spmm",
            "metal_perf_csr_spmm(row_ptr: mx.array, col_idx: mx.array, values: mx.array, b: mx.array) -> mx.array",
            "Compute CSR sparse-dense matrix multiplication `Y = A @ B` (`row_ptr` int32 `(M+1,)`, `col_idx` int32 `(nnz,)`, `values` float32 `(nnz,)`, dense `b` float32 `(K, N)`) returning `(M, N)` using `threadgroup` shared-memory staging of `(col_idx, values)` chunks and coalesced column threads across `N`.",
            speed_target=5.00, speed_baseline="naive 1-thread-per-row Metal CSR SpMM", continuous_speed=True,
        ),
        _o14,
        (
            "import mlx.core as mx\n\n"
            "_SRC = '''\n"
            "uint r = threadgroup_position_in_grid.y;\n"
            "uint c = threadgroup_position_in_grid.x * 128 + thread_position_in_threadgroup.x;\n"
            "uint lid = thread_position_in_threadgroup.x;\n"
            "uint M = row_ptr_shape[0] - 1, N = b_shape[1];\n"
            "int s = row_ptr[r], e = row_ptr[r + 1];\n"
            "threadgroup int sc[128]; threadgroup float sv[128];\n"
            "float acc = 0.0f;\n"
            "for (int k0 = s; k0 < e; k0 += 128) {\n"
            "    int kk = k0 + (int)lid;\n"
            "    if (kk < e) { sc[lid] = col_idx[kk]; sv[lid] = values[kk]; }\n"
            "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
            "    if (c < N) {\n"
            "        int lim = min(128, e - k0);\n"
            "        for (int j = 0; j < lim; ++j) acc += sv[j] * b[sc[j] * N + c];\n"
            "    }\n"
            "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
            "}\n"
            "if (r < M && c < N) out[r * N + c] = acc;\n"
            "'''\n"
            "_K = mx.fast.metal_kernel(name='op_spmm', input_names=['row_ptr', 'col_idx', 'values', 'b'], output_names=['out'], source=_SRC)\n\n"
            "def metal_perf_csr_spmm(row_ptr: mx.array, col_idx: mx.array, values: mx.array, b: mx.array) -> mx.array:\n"
            "    ins = [mx.contiguous(a) for a in (row_ptr, col_idx, values, b)]; m = ins[0].shape[0] - 1; n = ins[3].shape[1]\n"
            "    return _K(inputs=ins, grid=(((n + 127) // 128) * 128, m, 1), threadgroup=(128, 1, 1), output_shapes=[(m, n)], output_dtypes=[mx.float32])[0]\n"
        ),
        require_threadgroup_mem=True,
        speed_bench=SpeedBenchSpec(
            make_args=lambda i: tuple(mx.array(a) for a in _SPMM_BENCH_DATA[i]),
            ref_mlx=bl_csr_spmm, target_speedup=5.00, min_speedup=1.00,
            baseline_label="naive 1-thread-per-row Metal CSR SpMM", continuous_reward=True, compile_ref=False,
            chain_arg_idx=3, n_buf=4, steps=4, rounds=4,
        ),
    ))

    # =========================================================================
    # SUB-FAMILY 2D OOD: 5x5 Halo Sobel, Paged-KV FlashDecode, GLA Scan, RMSNorm+RoPE (4 tasks)
    # =========================================================================

    # 15. 5x5 Shared-Memory Halo Dual-Filter Gradient Magnitude vs native mx.conv2d
    def _sobel5_ref(x, wx, wy):
        gx = mx.conv2d(x[None, :, :, None], wx[None, :, :, None], padding=2)[0, :, :, 0]
        gy = mx.conv2d(x[None, :, :, None], wy[None, :, :, None], padding=2)[0, :, :, 0]
        return mx.sqrt(gx * gx + gy * gy + 1e-8)

    def _o15() -> list[dict]:
        g = rng(4017)
        cases = []
        for h, w_sz in [(5, 5), (19, 23), (37, 29)]:
            x_np = g.standard_normal((h, w_sz)).astype(np.float32)
            wx_np = g.standard_normal((5, 5)).astype(np.float32) * 0.1
            wy_np = g.standard_normal((5, 5)).astype(np.float32) * 0.1
            xp = np.pad(x_np, ((2, 2), (2, 2)))
            gx = sum(xp[dr : dr + h, dc : dc + w_sz] * wx_np[dr, dc] for dr in range(5) for dc in range(5))
            gy = sum(xp[dr : dr + h, dc : dc + w_sz] * wy_np[dr, dc] for dr in range(5) for dc in range(5))
            ref = np.sqrt(gx * gx + gy * gy + 1e-8).astype(np.float32)
            cases.append({"args": (mx.array(x_np), mx.array(wx_np), mx.array(wy_np)), "expected": mx.array(ref), "rtol": 1e-4, "atol": 1e-4, "min_parallel_work": h * w_sz})
        return cases

    tasks.append(TaskSpec(
        "ood_perf_halo_sobel_5x5", "test_ood", "metal", "ood_perf_stencil", "metal_perf_halo_gradmag_5x5",
        metal_prompt(
            "ood_perf_halo_sobel_5x5", "metal_perf_halo_gradmag_5x5(x: mx.array, wx: mx.array, wy: mx.array) -> mx.array",
            "Fuse two zero-padded same-size 5x5 2D convolutions (`wx`, `wy`) and gradient magnitude `sqrt(gx^2 + gy^2 + 1e-8)` on float32 `(H, W)` using ONE 20x20 `threadgroup` shared-memory halo load per 16x16 tile.",
            speed_target=3.00, speed_baseline="native mx.conv2d x2 + sqrt", continuous_speed=True,
        ),
        _o15,
        (
            "import mlx.core as mx\n\n"
            "_SRC = '''\n"
            "uint tx = thread_position_in_threadgroup.x, ty = thread_position_in_threadgroup.y;\n"
            "uint gx = threadgroup_position_in_grid.x * 16 + tx, gy = threadgroup_position_in_grid.y * 16 + ty;\n"
            "int H = (int)x_shape[0], W = (int)x_shape[1];\n"
            "threadgroup float tile[20][20]; uint lid = ty * 16 + tx;\n"
            "for (uint idx = lid; idx < 400; idx += 256) {\n"
            "    uint lr = idx / 20, lc = idx % 20;\n"
            "    int sr = (int)(threadgroup_position_in_grid.y * 16) + (int)lr - 2;\n"
            "    int sc = (int)(threadgroup_position_in_grid.x * 16) + (int)lc - 2;\n"
            "    tile[lr][lc] = (sr >= 0 && sr < H && sc >= 0 && sc < W) ? x[sr * W + sc] : 0.0f;\n"
            "}\n"
            "threadgroup_barrier(mem_flags::mem_threadgroup);\n"
            "if ((int)gy < H && (int)gx < W) {\n"
            "    float ax = 0.0f, ay = 0.0f;\n"
            "    for (int dr = 0; dr < 5; ++dr) for (int dc = 0; dc < 5; ++dc) { float v = tile[ty + dr][tx + dc]; ax += v * wx[dr * 5 + dc]; ay += v * wy[dr * 5 + dc]; }\n"
            "    out[gy * W + gx] = metal::sqrt(ax * ax + ay * ay + 1e-8f);\n"
            "}\n"
            "'''\n"
            "_K = mx.fast.metal_kernel(name='op_gm5', input_names=['x', 'wx', 'wy'], output_names=['out'], source=_SRC)\n\n"
            "def metal_perf_halo_gradmag_5x5(x: mx.array, wx: mx.array, wy: mx.array) -> mx.array:\n"
            "    xc, wxc, wyc = mx.contiguous(x), mx.contiguous(wx), mx.contiguous(wy); h, w = xc.shape\n"
            "    return _K(inputs=[xc, wxc, wyc], grid=(((w + 15) // 16) * 16, ((h + 15) // 16) * 16, 1), threadgroup=(16, 16, 1), output_shapes=[(h, w)], output_dtypes=[mx.float32])[0]\n"
        ),
        require_threadgroup_mem=True,
        speed_bench=SpeedBenchSpec(
            make_args=lambda i: (
                mx.random.normal((1024, 1024), dtype=mx.float32, key=mx.random.key(4380 + i)),
                mx.random.normal((5, 5), dtype=mx.float32, key=mx.random.key(4390 + i)) * 0.04,
                mx.random.normal((5, 5), dtype=mx.float32, key=mx.random.key(4400 + i)) * 0.04,
            ),
            ref_mlx=_sobel5_ref, target_speedup=3.00, min_speedup=1.00,
            baseline_label="native mx.conv2d x2 + sqrt", continuous_reward=True,
            chain_arg_idx=1, n_buf=4, steps=8, rounds=4,
        ),
    ))

    # 16. Paged-KV FlashDecode with variable seq_lens
    def _o16() -> list[dict]:
        g = rng(4018)
        cases = []
        for b, hq, hk, bs, nblk, d in [(2, 4, 2, 16, 12, 32), (2, 8, 2, 16, 16, 64)]:
            q = g.standard_normal((b, hq, d)).astype(np.float32)
            kc = g.standard_normal((nblk, hk, bs, d)).astype(np.float32) * 0.3
            vc = g.standard_normal((nblk, hk, bs, d)).astype(np.float32) * 0.3
            max_blks = nblk // b
            bt = g.permutation(nblk).reshape(b, max_blks).astype(np.int32)
            sl = np.array([max(1, max_blks * bs - 5), max(1, (max_blks - 1) * bs + 3)], dtype=np.int32)
            sc = 1.0 / math.sqrt(d)
            ref = np.zeros((b, hq, d), dtype=np.float32)
            for bi in range(b):
                s = int(sl[bi])
                for qh in range(hq):
                    kh = qh // (hq // hk)
                    ks = np.stack([kc[bt[bi, t // bs], kh, t % bs] for t in range(s)], axis=0)
                    vs = np.stack([vc[bt[bi, t // bs], kh, t % bs] for t in range(s)], axis=0)
                    scv = (ks @ q[bi, qh]) * sc
                    sh = scv - scv.max()
                    p = np.exp(sh) / np.exp(sh).sum()
                    ref[bi, qh] = p @ vs
            cases.append({"args": (mx.array(q), mx.array(kc), mx.array(vc), mx.array(bt), mx.array(sl), sc), "expected": mx.array(ref), "rtol": 1e-3, "atol": 1e-3, "min_parallel_work": b * hq * d, "reduce_dim": int(sl.max())})
        return cases

    def _paged_bench_args(i: int):
        b, hq, hk, bs, max_b, d = 4, 32, 4, 16, 64, 64
        nblk = b * max_b
        return (
            mx.random.normal((b, hq, d), dtype=mx.float32, key=mx.random.key(4410 + i)),
            mx.random.normal((nblk, hk, bs, d), dtype=mx.float32, key=mx.random.key(4420 + i)) * 0.2,
            mx.random.normal((nblk, hk, bs, d), dtype=mx.float32, key=mx.random.key(4430 + i)) * 0.2,
            mx.arange(nblk, dtype=mx.int32).reshape(b, max_b),
            mx.array([1020, 950, 1000, 880], dtype=mx.int32),
            0.125,
        )

    tasks.append(TaskSpec(
        "ood_perf_paged_kv_flash", "test_ood", "metal", "ood_perf_stencil", "metal_perf_paged_kv_flash",
        metal_prompt(
            "ood_perf_paged_kv_flash",
            "metal_perf_paged_kv_flash(q: mx.array, k_cache: mx.array, v_cache: mx.array, block_table: mx.array, seq_lens: mx.array, scale: float) -> mx.array",
            "Implement parallel Paged-KV GQA FlashDecode on float32 `q` `(B, Hq, D)`, `k_cache`/`v_cache` `(num_blocks, Hk, block_size, D)`, int32 `block_table` `(B, max_blocks)`, int32 `seq_lens` `(B,)` (`D <= 128`) using online softmax across threadgroup/SIMD workers.",
            speed_target=5.00, speed_baseline="naive 1-thread-per-head Metal Paged FlashDecode", continuous_speed=True,
        ),
        _o16,
        (
            "import mlx.core as mx\n\n"
            "_SRC = '''\n"
            "uint bh = threadgroup_position_in_grid.x, lid = thread_position_in_threadgroup.x;\n"
            "uint Hq = q_shape[1], D = q_shape[2], Hk = kc_shape[1], BS = kc_shape[2], MB = bt_shape[1];\n"
            "uint b = bh / Hq, qh = bh % Hq, kh = qh / (Hq / Hk), S = (uint)sl[b];\n"
            "uint qo = bh * D; float sc = cfg[0];\n"
            "threadgroup float qs[128]; threadgroup float acc_s[4][128]; threadgroup float ms[4], ls[4];\n"
            "if (lid < D) qs[lid] = q[qo + lid];\n"
            "threadgroup_barrier(mem_flags::mem_threadgroup);\n"
            "uint sg = lid >> 5, lane = lid & 31;\n"
            "float m = -INFINITY, l = 0.0f; float o[4] = {0.0f, 0.0f, 0.0f, 0.0f};\n"
            "for (uint t = sg; t < S; t += 4) {\n"
            "    uint blk = (uint)bt[b * MB + (t / BS)], off = t % BS;\n"
            "    uint kvo = ((blk * Hk + kh) * BS + off) * D;\n"
            "    float dot = 0.0f; for (uint d = lane; d < D; d += 32) dot += qs[d] * kc[kvo + d];\n"
            "    dot = simd_sum(dot) * sc;\n"
            "    float nm = metal::max(m, dot), alpha = metal::exp(m - nm), beta = metal::exp(dot - nm);\n"
            "    for (uint i = 0; i < 4; ++i) { uint d = lane + i * 32; if (d < D) o[i] = o[i] * alpha + beta * vc[kvo + d]; }\n"
            "    l = l * alpha + beta; m = nm;\n"
            "}\n"
            "if (lane == 0) { ms[sg] = m; ls[sg] = l; }\n"
            "for (uint i = 0; i < 4; ++i) { uint d = lane + i * 32; if (d < D) acc_s[sg][d] = o[i]; }\n"
            "threadgroup_barrier(mem_flags::mem_threadgroup);\n"
            "if (lid < D) {\n"
            "    float gm = -INFINITY; for (uint s = 0; s < 4; ++s) gm = metal::max(gm, ms[s]);\n"
            "    float num = 0.0f, den = 0.0f;\n"
            "    for (uint s = 0; s < 4; ++s) { float w = metal::exp(ms[s] - gm); den += ls[s] * w; num += acc_s[s][lid] * w; }\n"
            "    out[qo + lid] = num / den;\n"
            "}\n"
            "'''\n"
            "_K = mx.fast.metal_kernel(name='op_pfdec', input_names=['q', 'kc', 'vc', 'bt', 'sl', 'cfg'], output_names=['out'], source=_SRC)\n\n"
            "def metal_perf_paged_kv_flash(q: mx.array, k_cache: mx.array, v_cache: mx.array, block_table: mx.array, seq_lens: mx.array, scale: float) -> mx.array:\n"
            "    ins = [mx.contiguous(a) for a in (q, k_cache, v_cache, block_table, seq_lens)]; b, hq, d = ins[0].shape\n"
            "    return _K(inputs=[*ins, mx.array([float(scale)], dtype=mx.float32)], grid=(b * hq * 128, 1, 1), threadgroup=(128, 1, 1), output_shapes=[(b, hq, d)], output_dtypes=[mx.float32])[0]\n"
        ),
        require_parallel_reduce=True,
        require_threadgroup_mem=True,
        speed_bench=SpeedBenchSpec(
            make_args=_paged_bench_args,
            ref_mlx=bl_paged_flash, target_speedup=5.00, min_speedup=1.00,
            baseline_label="naive 1-thread-per-head Metal Paged FlashDecode", continuous_reward=True, compile_ref=False,
            chain_arg_idx=0, n_buf=3, steps=4, rounds=4,
        ),
    ))

    # 17. Tiled Gated Linear Attention State Scan (S_t = g_t * S_{t-1} + outer(k_t, v_t), y_t = q_t @ S_t)
    def _o17() -> list[dict]:
        g = rng(4019)
        cases = []
        for h, t, dk, dv in [(2, 7, 16, 16), (4, 19, 32, 32)]:
            q = g.standard_normal((h, t, dk)).astype(np.float32) * 0.3
            k = g.standard_normal((h, t, dk)).astype(np.float32) * 0.3
            v = g.standard_normal((h, t, dv)).astype(np.float32) * 0.3
            dec = g.uniform(0.5, 0.99, size=(h, t)).astype(np.float32)
            ref = np.zeros((h, t, dv), dtype=np.float32)
            for hi in range(h):
                st = np.zeros((dk, dv), dtype=np.float32)
                for ti in range(t):
                    st = dec[hi, ti] * st + np.outer(k[hi, ti], v[hi, ti])
                    ref[hi, ti] = q[hi, ti] @ st
            cases.append({"args": (mx.array(q), mx.array(k), mx.array(v), mx.array(dec)), "expected": mx.array(ref), "rtol": 1e-3, "atol": 1e-3, "min_parallel_work": h * dk * dv})
        return cases

    tasks.append(TaskSpec(
        "ood_perf_gla_state_scan", "test_ood", "metal", "ood_perf_stencil", "metal_perf_gla_scan",
        metal_prompt(
            "ood_perf_gla_state_scan",
            "metal_perf_gla_scan(q: mx.array, k: mx.array, v: mx.array, decay: mx.array) -> mx.array",
            "Implement parallel causal gated linear attention state scan (`S_t = decay[h,t]*S_{t-1} + outer(k[h,t], v[h,t])`, `y[h,t] = q[h,t] @ S_t`, `Dk <= 32`, `Dv <= 32`) using one threadgroup per head with threads parallelizing across `(Dk, Dv)` and `threadgroup` shared memory.",
            speed_target=5.00, speed_baseline="naive 1-thread-per-head Metal GLA", continuous_speed=True,
        ),
        _o17,
        (
            "import mlx.core as mx\n\n"
            "_SRC = '''\n"
            "uint h = threadgroup_position_in_grid.x, lid = thread_position_in_threadgroup.x;\n"
            "uint T = q_shape[1], Dk = q_shape[2], Dv = v_shape[2];\n"
            "threadgroup float qs[32], ks[32], vs[32];\n"
            "float s_col[32];\n"
            "for (uint i = 0; i < Dk; ++i) s_col[i] = 0.0f;\n"
            "for (uint t = 0; t < T; ++t) {\n"
            "    uint qko = (h * T + t) * Dk, vo = (h * T + t) * Dv;\n"
            "    if (lid < Dk) { qs[lid] = q[qko + lid]; ks[lid] = k[qko + lid]; }\n"
            "    if (lid < Dv) vs[lid] = v[vo + lid];\n"
            "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
            "    if (lid < Dv) {\n"
            "        float g = decay[h * T + t], vv = vs[lid], acc = 0.0f;\n"
            "        for (uint i = 0; i < Dk; ++i) {\n"
            "            s_col[i] = g * s_col[i] + ks[i] * vv;\n"
            "            acc += qs[i] * s_col[i];\n"
            "        }\n"
            "        out[vo + lid] = acc;\n"
            "    }\n"
            "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
            "}\n"
            "'''\n"
            "_K = mx.fast.metal_kernel(name='op_gla', input_names=['q', 'k', 'v', 'decay'], output_names=['out'], source=_SRC)\n\n"
            "def metal_perf_gla_scan(q: mx.array, k: mx.array, v: mx.array, decay: mx.array) -> mx.array:\n"
            "    ins = [mx.contiguous(a) for a in (q, k, v, decay)]; h, t, _ = ins[0].shape; dv = ins[2].shape[2]\n"
            "    return _K(inputs=ins, grid=(h * 32, 1, 1), threadgroup=(32, 1, 1), output_shapes=[(h, t, dv)], output_dtypes=[mx.float32])[0]\n"
        ),
        require_threadgroup_mem=True,
        speed_bench=SpeedBenchSpec(
            make_args=lambda i: (
                mx.random.normal((64, 256, 32), dtype=mx.float32, key=mx.random.key(4440 + i)) * 0.2,
                mx.random.normal((64, 256, 32), dtype=mx.float32, key=mx.random.key(4450 + i)) * 0.2,
                mx.random.normal((64, 256, 32), dtype=mx.float32, key=mx.random.key(4460 + i)) * 0.2,
                mx.random.uniform(0.7, 0.99, (64, 256), dtype=mx.float32, key=mx.random.key(4470 + i)),
            ),
            ref_mlx=bl_gla, target_speedup=5.00, min_speedup=1.00,
            baseline_label="naive 1-thread-per-head Metal GLA", continuous_reward=True, compile_ref=False,
            chain_arg_idx=0, n_buf=3, steps=4, rounds=4,
        ),
    ))

    # 18. Vectorized Fused Per-Head RMSNorm + Half-Split RoPE
    def _o18() -> list[dict]:
        g = rng(4020)
        cases = []
        for b, h, t, d, base, off in [(1, 2, 1, 16, 10000.0, 0), (2, 4, 11, 64, 10000.0, 7), (1, 3, 13, 128, 500000.0, 3)]:
            x = mx.array(g.standard_normal((b, h, t, d)).astype(np.float32))
            w = mx.array(g.uniform(0.5, 1.5, size=(d,)).astype(np.float32))
            ref = mx.fast.rope(mx.fast.rms_norm(x, w, 1e-6), d, traditional=False, base=base, scale=1.0, offset=off)
            cases.append({"args": (x, w, base, off, 1e-6), "expected": ref, "rtol": 1e-4, "atol": 1e-4, "min_parallel_work": b * h * t * d, "reduce_dim": d})
        return cases

    tasks.append(TaskSpec(
        "ood_perf_rmsnorm_rope_f4", "test_ood", "metal", "ood_perf_stencil", "metal_perf_rmsnorm_rope",
        metal_prompt(
            "ood_perf_rmsnorm_rope_f4",
            "metal_perf_rmsnorm_rope(x: mx.array, weight: mx.array, base: float, offset: int, eps: float = 1e-6) -> mx.array",
            "Fuse per-head RMSNorm over `D` and half-split RoPE (`base`, `offset`) on float32 `(B, H, T, D)` (even `D <= 2048`) with `weight` `(D,)` in one parallel SIMD Metal kernel.",
            speed_target=2.00, speed_baseline="naive serial-row Metal RMSNorm+RoPE", continuous_speed=True,
        ),
        _o18,
        (
            "import mlx.core as mx\n\n"
            "_SRC = '''\n"
            "uint row = threadgroup_position_in_grid.x, lid = thread_position_in_threadgroup.x, tgs = threads_per_threadgroup.x;\n"
            "uint T = x_shape[2], D = x_shape[3], hd = D >> 1, t = row % T, base_i = row * D;\n"
            "float acc = 0.0f;\n"
            "for (uint j = lid; j < hd; j += tgs) { float v0 = x[base_i + j], v1 = x[base_i + j + hd]; acc += v0 * v0 + v1 * v1; }\n"
            "acc = simd_sum(acc); threadgroup float sm[8]; uint sg = lid >> 5, lane = lid & 31, nsg = (tgs + 31) >> 5;\n"
            "if (lane == 0) sm[sg] = acc; threadgroup_barrier(mem_flags::mem_threadgroup);\n"
            "float tot = 0.0f; for (uint i = 0; i < nsg; ++i) tot += sm[i];\n"
            "float inv = metal::rsqrt(tot / (float)D + cfg[1]);\n"
            "float pos = (float)(t + (uint)ob[0]), inv_d = -2.0f / (float)D;\n"
            "for (uint j = lid; j < hd; j += tgs) {\n"
            "    float x0 = x[base_i + j] * inv * w[j], x1 = x[base_i + j + hd] * inv * w[j + hd];\n"
            "    float th = pos * metal::pow(cfg[0], (float)j * inv_d);\n"
            "    float cs = metal::cos(th), sn = metal::sin(th);\n"
            "    out[base_i + j] = x0 * cs - x1 * sn; out[base_i + j + hd] = x0 * sn + x1 * cs;\n"
            "}\n"
            "'''\n"
            "_K = mx.fast.metal_kernel(name='op_rrp', input_names=['x', 'w', 'cfg', 'ob'], output_names=['out'], source=_SRC)\n\n"
            "def metal_perf_rmsnorm_rope(x: mx.array, weight: mx.array, base: float, offset: int, eps: float = 1e-6) -> mx.array:\n"
            "    xc, wc = mx.contiguous(x), mx.contiguous(weight); b, h, t, d = xc.shape; rows = b * h * t; hd = d // 2\n"
            "    tg = min(256, max(32, ((hd + 31) // 32) * 32))\n"
            "    return _K(inputs=[xc, wc, mx.array([float(base), float(eps)], dtype=mx.float32), mx.array([int(offset)], dtype=mx.int32)], grid=(rows * tg, 1, 1), threadgroup=(tg, 1, 1), output_shapes=[xc.shape], output_dtypes=[mx.float32])[0]\n"
        ),
        require_parallel_reduce=True,
        speed_bench=SpeedBenchSpec(
            make_args=lambda i: (
                mx.random.normal((1, 4, 32, 1024), dtype=mx.float32, key=mx.random.key(4480 + i)),
                mx.random.uniform(0.5, 1.5, (1024,), dtype=mx.float32, key=mx.random.key(4490 + i)),
                10000.0, 12, 1e-6,
            ),
            ref_mlx=bl_rms_rope, target_speedup=2.00, min_speedup=1.00,
            baseline_label="naive serial-row Metal RMSNorm+RoPE", continuous_reward=True, compile_ref=False,
            chain_arg_idx=0, n_buf=3, steps=6, rounds=4,
        ),
    ))

    return tasks
