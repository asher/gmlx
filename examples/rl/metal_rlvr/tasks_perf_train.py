"""Pillar 2 Train (22) + Dev (5) Performance-Driven Apple Silicon Metal tasks (continuous speedup)."""

from __future__ import annotations

import math

import mlx.core as mx
import numpy as np

from .perf_baselines import (
    bl_bgemm_f32,
    bl_compact,
    bl_excl_scan,
    bl_flash_decode,
    bl_gemm_bt_f32,
    bl_gemm_bt_gelu,
    bl_gemm_bt_silu,
    bl_gemm_f16,
    bl_gemm_f32,
    bl_incl_scan,
    bl_lin_rec,
    bl_moe_top2,
    bl_q4_pack,
    bl_rmsnorm,
    bl_seg_escan,
    bl_softmax,
    lazy_metal_kernel,
)
from .prompts import SpeedBenchSpec, TaskSpec, make_strided_2d, metal_prompt, rng


def _np_silu(x: np.ndarray) -> np.ndarray:
    return (x / (1.0 + np.exp(-np.clip(x, -60.0, 60.0)))).astype(np.float32)


def _np_gelu(x: np.ndarray) -> np.ndarray:
    k = math.sqrt(2.0 / math.pi)
    return (0.5 * x * (1.0 + np.tanh(k * (x + 0.044715 * x * x * x)))).astype(np.float32)


def _sg32_f32_gemm_code(fn_name: str, kname: str, *, transpose_b: bool = False, epilogue: str = "none") -> str:
    """Clean 32x32x32 float4 + simdgroup_float8x8 reference Metal GEMM generator."""
    b_load = (
        "uint r = tid >> 2, c = (tid & 3) * 8;\n"
        "if (bn + r < N && k0 + c + 7 < K) {\n"
        "    uint ib = (bn + r) * K + k0 + c;\n"
        "    for (uint j = 0; j < 8; ++j) Bs[c + j][r] = b[ib + j];\n"
        "} else {\n"
        "    for (uint j = 0; j < 8; ++j)\n"
        "        Bs[c + j][r] = (bn + r < N && k0 + c + j < K) ? b[(bn + r) * K + k0 + c + j] : 0.0f;\n"
        "}\n"
        if transpose_b
        else
        "uint r = tid >> 2, c = (tid & 3) * 8;\n"
        "if (k0 + BK <= K && bn + BN <= N) {\n"
        "    uint ib = (k0 + r) * N + bn + c;\n"
        "    for (uint j = 0; j < 8; ++j) Bs[r][c + j] = b[ib + j];\n"
        "} else {\n"
        "    for (uint j = 0; j < 8; ++j)\n"
        "        Bs[r][c + j] = (k0 + r < K && bn + c + j < N) ? b[(k0 + r) * N + bn + c + j] : 0.0f;\n"
        "}\n"
    )
    n_expr = "b_shape[0]" if transpose_b else "b_shape[1]"
    in_names = "['a', 'b', 'bias']" if epilogue != "none" else "['a', 'b']"
    sig = f"{fn_name}(a: mx.array, b: mx.array, bias: mx.array) -> mx.array" if epilogue != "none" else f"{fn_name}(a: mx.array, b: mx.array) -> mx.array"
    if epilogue == "silu":
        store_block = (
            "simdgroup_store(acc[0][0], &As[sg_r][sg_c], 32);\n"
            "simdgroup_store(acc[0][1], &As[sg_r][sg_c + 8], 32);\n"
            "simdgroup_store(acc[1][0], &As[sg_r + 8][sg_c], 32);\n"
            "simdgroup_store(acc[1][1], &As[sg_r + 8][sg_c + 8], 32);\n"
            "threadgroup_barrier(mem_flags::mem_threadgroup);\n"
            "for (uint idx = tid; idx < 1024; idx += 128) {\n"
            "    uint r = idx / 32, c = idx % 32;\n"
            "    if (bm + r < M && bn + c < N) { float v = As[r][c] + bias[bn + c]; out[(bm + r) * N + bn + c] = v / (1.0f + metal::exp(-v)); }\n"
            "}\n"
        )
        call_ins = "[ac, bc, bic]"
        prep = "ac, bc, bic = mx.contiguous(a), mx.contiguous(b), mx.contiguous(bias)\n    m, n = ac.shape[0], bc.shape[0]"
    elif epilogue == "gelu":
        store_block = (
            "simdgroup_store(acc[0][0], &As[sg_r][sg_c], 32);\n"
            "simdgroup_store(acc[0][1], &As[sg_r][sg_c + 8], 32);\n"
            "simdgroup_store(acc[1][0], &As[sg_r + 8][sg_c], 32);\n"
            "simdgroup_store(acc[1][1], &As[sg_r + 8][sg_c + 8], 32);\n"
            "threadgroup_barrier(mem_flags::mem_threadgroup);\n"
            "for (uint idx = tid; idx < 1024; idx += 128) {\n"
            "    uint r = idx / 32, c = idx % 32;\n"
            "    if (bm + r < M && bn + c < N) { float v = As[r][c] + bias[bn + c]; out[(bm + r) * N + bn + c] = 0.5f * v * (1.0f + metal::tanh(0.7978845608f * (v + 0.044715f * v * v * v))); }\n"
            "}\n"
        )
        call_ins = "[ac, bc, bic]"
        prep = "ac, bc, bic = mx.contiguous(a), mx.contiguous(b), mx.contiguous(bias)\n    m, n = ac.shape[0], bc.shape[0]"
    else:
        store_block = (
            "if (bm + BM <= M && bn + BN <= N) {\n"
            "    simdgroup_store(acc[0][0], &out[(bm + sg_r) * N + bn + sg_c], N);\n"
            "    simdgroup_store(acc[0][1], &out[(bm + sg_r) * N + bn + sg_c + 8], N);\n"
            "    simdgroup_store(acc[1][0], &out[(bm + sg_r + 8) * N + bn + sg_c], N);\n"
            "    simdgroup_store(acc[1][1], &out[(bm + sg_r + 8) * N + bn + sg_c + 8], N);\n"
            "} else {\n"
            "    simdgroup_store(acc[0][0], &As[sg_r][sg_c], 32);\n"
            "    simdgroup_store(acc[0][1], &As[sg_r][sg_c + 8], 32);\n"
            "    simdgroup_store(acc[1][0], &As[sg_r + 8][sg_c], 32);\n"
            "    simdgroup_store(acc[1][1], &As[sg_r + 8][sg_c + 8], 32);\n"
            "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
            "    for (uint idx = tid; idx < 1024; idx += 128) {\n"
            "        uint r = idx / 32, c = idx % 32;\n"
            "        if (bm + r < M && bn + c < N) out[(bm + r) * N + bn + c] = As[r][c];\n"
            "    }\n"
            "}\n"
        )
        call_ins = "[ac, bc]"
        prep = (
            "ac, bc = mx.contiguous(a), mx.contiguous(b)\n    m, n = ac.shape[0], bc.shape[0]"
            if transpose_b
            else "ac, bc = mx.contiguous(a), mx.contiguous(b)\n    m, n = ac.shape[0], bc.shape[1]"
        )
    return (
        "import mlx.core as mx\n\n"
        "_SRC = '''\n"
        "constexpr uint BM = 32, BN = 32, BK = 32;\n"
        "uint tid = thread_position_in_threadgroup.x, sg = tid >> 5;\n"
        "uint sg_r = (sg >> 1) * 16, sg_c = (sg & 1) * 16;\n"
        "uint bm = threadgroup_position_in_grid.y * BM, bn = threadgroup_position_in_grid.x * BN;\n"
        f"uint M = a_shape[0], K = a_shape[1], N = {n_expr};\n"
        "threadgroup float As[BM][BK];\n"
        "threadgroup float Bs[BK][BN];\n"
        "simdgroup_float8x8 acc[2][2];\n"
        "acc[0][0] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);\n"
        "acc[0][1] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);\n"
        "acc[1][0] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);\n"
        "acc[1][1] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);\n"
        "for (uint k0 = 0; k0 < K; k0 += BK) {\n"
        "    uint ra = tid >> 2, ca = (tid & 3) * 8;\n"
        "    if (bm + BM <= M && k0 + BK <= K) {\n"
        "        uint ia = (bm + ra) * K + k0 + ca;\n"
        "        for (uint j = 0; j < 8; ++j) As[ra][ca + j] = a[ia + j];\n"
        "    } else {\n"
        "        for (uint j = 0; j < 8; ++j)\n"
        "            As[ra][ca + j] = (bm + ra < M && k0 + ca + j < K) ? a[(bm + ra) * K + k0 + ca + j] : 0.0f;\n"
        "    }\n"
        + b_load
        + "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    for (uint kk = 0; kk < BK; kk += 8) {\n"
        "        simdgroup_float8x8 ma0, ma1, mb0, mb1;\n"
        "        simdgroup_load(ma0, &As[sg_r][kk], BK); simdgroup_load(ma1, &As[sg_r + 8][kk], BK);\n"
        "        simdgroup_load(mb0, &Bs[kk][sg_c], BN); simdgroup_load(mb1, &Bs[kk][sg_c + 8], BN);\n"
        "        simdgroup_multiply_accumulate(acc[0][0], ma0, mb0, acc[0][0]);\n"
        "        simdgroup_multiply_accumulate(acc[0][1], ma0, mb1, acc[0][1]);\n"
        "        simdgroup_multiply_accumulate(acc[1][0], ma1, mb0, acc[1][0]);\n"
        "        simdgroup_multiply_accumulate(acc[1][1], ma1, mb1, acc[1][1]);\n"
        "    }\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "}\n"
        + store_block
        + "'''\n"
        f"_K = mx.fast.metal_kernel(name='{kname}', input_names={in_names}, output_names=['out'], header='#include <metal_simdgroup_matrix>\\n', source=_SRC)\n\n"
        f"def {sig}:\n"
        f"    {prep}\n"
        f"    return _K(inputs={call_ins}, grid=(((n + 31) // 32) * 128, (m + 31) // 32, 1), threadgroup=(128, 1, 1), output_shapes=[(m, n)], output_dtypes=[mx.float32])[0]\n"
    )


def get_perf_train_and_dev_tasks() -> list[TaskSpec]:
    tasks: list[TaskSpec] = []

    # =========================================================================
    # SUB-FAMILY 2A: simdgroup_matrix Tiled GEMM & Contractions (6 train + 1 dev)
    # =========================================================================

    # 1. FP32 GEMM A @ B
    def _p1() -> list[dict]:
        g = rng(3001)
        cases = []
        for m, k, n, st in [(1, 1, 1, False), (17, 35, 23, False), (67, 73, 59, True)]:
            a_np = g.standard_normal((m, k)).astype(np.float32) * 0.2
            b_np = g.standard_normal((k, n)).astype(np.float32) * 0.2
            a = make_strided_2d(a_np) if st else mx.array(a_np)
            cases.append({"args": (a, mx.array(b_np)), "expected": mx.array((a_np @ b_np).astype(np.float32)), "rtol": 1e-3, "atol": 1e-3, "min_parallel_work": m * n})
        return cases

    tasks.append(TaskSpec(
        "tr_perf_sg_gemm_f32", "train", "metal", "perf_gemm", "metal_perf_gemm_f32",
        metal_prompt(
            "tr_perf_sg_gemm_f32", "metal_perf_gemm_f32(a: mx.array, b: mx.array) -> mx.array",
            "Compute high-throughput float32 matrix multiplication `C = A @ B` for `a` `(M, K)` and `b` `(K, N)` using `threadgroup` tiling and Apple Silicon `simdgroup_float8x8` (`#include <metal_simdgroup_matrix>`) with `float4` coalesced loads.",
            speed_target=2.80, speed_baseline="naive scalar Metal GEMM", continuous_speed=True,
        ),
        _p1, _sg32_f32_gemm_code("metal_perf_gemm_f32", "tp_gf32"),
        require_threadgroup_mem=True,
        speed_bench=SpeedBenchSpec(
            make_args=lambda i: (
                mx.random.normal((1024, 1024), dtype=mx.float32, key=mx.random.key(3000 + i)) * 0.1,
                mx.random.normal((1024, 1024), dtype=mx.float32, key=mx.random.key(3020 + i)) * 0.1,
            ),
            ref_mlx=bl_gemm_f32, target_speedup=2.80, min_speedup=1.00,
            baseline_label="naive scalar Metal GEMM", continuous_reward=True, compile_ref=False,
            chain_arg_idx=0, n_buf=3, steps=4, rounds=4,
        ),
    ))

    # 2. FP32 GEMM A @ B^T
    def _p2() -> list[dict]:
        g = rng(3002)
        cases = []
        for m, k, n in [(1, 7, 5), (19, 37, 29), (65, 67, 71)]:
            a_np = g.standard_normal((m, k)).astype(np.float32) * 0.2
            b_np = g.standard_normal((n, k)).astype(np.float32) * 0.2
            cases.append({"args": (mx.array(a_np), mx.array(b_np)), "expected": mx.array((a_np @ b_np.T).astype(np.float32)), "rtol": 1e-3, "atol": 1e-3, "min_parallel_work": m * n})
        return cases

    tasks.append(TaskSpec(
        "tr_perf_sg_gemm_bt_f32", "train", "metal", "perf_gemm", "metal_perf_gemm_bt_f32",
        metal_prompt(
            "tr_perf_sg_gemm_bt_f32", "metal_perf_gemm_bt_f32(a: mx.array, b: mx.array) -> mx.array",
            "Compute high-throughput float32 `C = A @ B^T` for `a` `(M, K)` and `b` `(N, K)` using `threadgroup` tiling and `simdgroup_float8x8`.",
            speed_target=2.50, speed_baseline="naive scalar Metal GEMM", continuous_speed=True,
        ),
        _p2, _sg32_f32_gemm_code("metal_perf_gemm_bt_f32", "tp_gbt32", transpose_b=True),
        require_threadgroup_mem=True,
        speed_bench=SpeedBenchSpec(
            make_args=lambda i: (
                mx.random.normal((1024, 1024), dtype=mx.float32, key=mx.random.key(3040 + i)) * 0.1,
                mx.random.normal((1024, 1024), dtype=mx.float32, key=mx.random.key(3060 + i)) * 0.1,
            ),
            ref_mlx=bl_gemm_bt_f32, target_speedup=2.50, min_speedup=1.00,
            baseline_label="naive scalar Metal GEMM", continuous_reward=True, compile_ref=False,
            chain_arg_idx=0, n_buf=3, steps=4, rounds=4,
        ),
    ))

    # 3. FP32 GEMM A @ B^T + bias + SiLU
    def _p3() -> list[dict]:
        g = rng(3003)
        cases = []
        for m, k, n in [(1, 7, 5), (19, 37, 29), (65, 67, 71)]:
            a_np = g.standard_normal((m, k)).astype(np.float32) * 0.2
            b_np = g.standard_normal((n, k)).astype(np.float32) * 0.2
            bi_np = g.standard_normal((n,)).astype(np.float32) * 0.3
            cases.append({"args": (mx.array(a_np), mx.array(b_np), mx.array(bi_np)), "expected": mx.array(_np_silu(a_np @ b_np.T + bi_np[None, :])), "rtol": 1e-3, "atol": 1e-3, "min_parallel_work": m * n})
        return cases

    tasks.append(TaskSpec(
        "tr_perf_sg_gemm_bias_silu", "train", "metal", "perf_gemm", "metal_perf_gemm_bias_silu",
        metal_prompt(
            "tr_perf_sg_gemm_bias_silu", "metal_perf_gemm_bias_silu(a: mx.array, b: mx.array, bias: mx.array) -> mx.array",
            "Fuse float32 linear projection `silu(A @ B^T + bias)` for `a` `(M, K)`, `b` `(N, K)`, `bias` `(N,)` using `simdgroup_float8x8` tiling.",
            speed_target=2.50, speed_baseline="naive scalar Metal GEMM", continuous_speed=True,
        ),
        _p3, _sg32_f32_gemm_code("metal_perf_gemm_bias_silu", "tp_gbsilu", transpose_b=True, epilogue="silu"),
        require_threadgroup_mem=True,
        speed_bench=SpeedBenchSpec(
            make_args=lambda i: (
                mx.random.normal((1024, 1024), dtype=mx.float32, key=mx.random.key(3080 + i)) * 0.1,
                mx.random.normal((1024, 1024), dtype=mx.float32, key=mx.random.key(3100 + i)) * 0.1,
                mx.random.normal((1024,), dtype=mx.float32, key=mx.random.key(3120 + i)) * 0.2,
            ),
            ref_mlx=bl_gemm_bt_silu, target_speedup=2.50, min_speedup=1.00,
            baseline_label="naive scalar Metal GEMM", continuous_reward=True, compile_ref=False,
            chain_arg_idx=0, n_buf=3, steps=4, rounds=4,
        ),
    ))

    # 4. FP16 simdgroup_half8x8 GEMM
    def _p4() -> list[dict]:
        g = rng(3004)
        cases = []
        for m, k, n in [(1, 8, 8), (19, 37, 29), (65, 67, 71)]:
            a_np = (g.standard_normal((m, k)) * 0.1).astype(np.float16)
            b_np = (g.standard_normal((k, n)) * 0.1).astype(np.float16)
            ref = (a_np.astype(np.float32) @ b_np.astype(np.float32)).astype(np.float16)
            cases.append({"args": (mx.array(a_np), mx.array(b_np)), "expected": mx.array(ref), "rtol": 3e-2, "atol": 3e-2, "min_parallel_work": m * n})
        return cases

    tasks.append(TaskSpec(
        "tr_perf_sg_gemm_f16", "train", "metal", "perf_gemm", "metal_perf_gemm_f16",
        metal_prompt(
            "tr_perf_sg_gemm_f16", "metal_perf_gemm_f16(a: mx.array, b: mx.array) -> mx.array",
            "Compute high-throughput float16 matrix multiplication `C = A @ B` (accumulating in float32, returning float16) using `simdgroup_half8x8` + `simdgroup_float8x8` and `half4` loads.",
            speed_target=3.50, speed_baseline="naive scalar Metal FP16 GEMM", continuous_speed=True,
        ),
        _p4,
        (
            "import mlx.core as mx\n\n"
            "_SRC = '''\n"
            "constexpr uint BM = 32, BN = 32, BK = 32;\n"
            "uint tid = thread_position_in_threadgroup.x, sg = tid >> 5;\n"
            "uint sg_r = (sg >> 1) * 16, sg_c = (sg & 1) * 16;\n"
            "uint bm = threadgroup_position_in_grid.y * BM, bn = threadgroup_position_in_grid.x * BN;\n"
            "uint M = a_shape[0], K = a_shape[1], N = b_shape[1];\n"
            "threadgroup half As[BM][BK]; threadgroup half Bs[BK][BN];\n"
            "simdgroup_float8x8 acc[2][2];\n"
            "acc[0][0] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f); acc[0][1] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);\n"
            "acc[1][0] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f); acc[1][1] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);\n"
            "for (uint k0 = 0; k0 < K; k0 += BK) {\n"
            "    if (bm + BM <= M && k0 + BK <= K) {\n"
            "        uint r = tid >> 2, c = (tid & 3) * 8;\n"
            "        uint ia = (bm + r) * K + k0 + c;\n"
            "        for (uint j = 0; j < 8; ++j) As[r][c + j] = a[ia + j];\n"
            "    } else {\n"
            "        for (uint idx = tid; idx < BM * BK; idx += 128) { uint r = idx / BK, c = idx % BK; As[r][c] = (bm + r < M && k0 + c < K) ? a[(bm + r) * K + k0 + c] : (half)0.0h; }\n"
            "    }\n"
            "    if (k0 + BK <= K && bn + BN <= N) {\n"
            "        uint r = tid >> 2, c = (tid & 3) * 8;\n"
            "        uint ib = (k0 + r) * N + bn + c;\n"
            "        for (uint j = 0; j < 8; ++j) Bs[r][c + j] = b[ib + j];\n"
            "    } else {\n"
            "        for (uint idx = tid; idx < BK * BN; idx += 128) { uint r = idx / BN, c = idx % BN; Bs[r][c] = (k0 + r < K && bn + c < N) ? b[(k0 + r) * N + bn + c] : (half)0.0h; }\n"
            "    }\n"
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
            "_K = mx.fast.metal_kernel(name='tp_gf16', input_names=['a', 'b'], output_names=['out'], header='#include <metal_simdgroup_matrix>\\n', source=_SRC)\n\n"
            "def metal_perf_gemm_f16(a: mx.array, b: mx.array) -> mx.array:\n"
            "    ac, bc = mx.contiguous(a), mx.contiguous(b); m, n = ac.shape[0], bc.shape[1]\n"
            "    return _K(inputs=[ac, bc], grid=(((n + 31) // 32) * 128, (m + 31) // 32, 1), threadgroup=(128, 1, 1), output_shapes=[(m, n)], output_dtypes=[mx.float16])[0]\n"
        ),
        require_threadgroup_mem=True,
        speed_bench=SpeedBenchSpec(
            make_args=lambda i: (
                (mx.random.normal((1024, 1024), key=mx.random.key(3140 + i)) * 0.05).astype(mx.float16),
                (mx.random.normal((1024, 1024), key=mx.random.key(3160 + i)) * 0.05).astype(mx.float16),
            ),
            ref_mlx=bl_gemm_f16, target_speedup=3.50, min_speedup=1.00,
            baseline_label="naive scalar Metal FP16 GEMM", continuous_reward=True, compile_ref=False,
            chain_arg_idx=0, n_buf=3, steps=4, rounds=4,
        ),
    ))

    # 5. Batched FP32 GEMM
    def _p5() -> list[dict]:
        g = rng(3005)
        cases = []
        for bs, m, k, n in [(1, 7, 5, 9), (3, 19, 37, 29), (4, 35, 33, 41)]:
            a_np = g.standard_normal((bs, m, k)).astype(np.float32) * 0.2
            b_np = g.standard_normal((bs, k, n)).astype(np.float32) * 0.2
            cases.append({"args": (mx.array(a_np), mx.array(b_np)), "expected": mx.array((a_np @ b_np).astype(np.float32)), "rtol": 1e-3, "atol": 1e-3, "min_parallel_work": bs * m * n})
        return cases

    tasks.append(TaskSpec(
        "tr_perf_sg_batched_gemm", "train", "metal", "perf_gemm", "metal_perf_batched_gemm",
        metal_prompt(
            "tr_perf_sg_batched_gemm", "metal_perf_batched_gemm(a: mx.array, b: mx.array) -> mx.array",
            "Compute batched float32 matrix multiplication `(B, M, K) @ (B, K, N)` using `threadgroup` tiling and `simdgroup_float8x8`.",
            speed_target=2.50, speed_baseline="naive scalar Metal batched GEMM", continuous_speed=True,
        ),
        _p5,
        (
            "import mlx.core as mx\n\n"
            "_SRC = '''\n"
            "constexpr uint BM = 32, BN = 32, BK = 32;\n"
            "uint tid = thread_position_in_threadgroup.x, sg = tid >> 5;\n"
            "uint sg_r = (sg >> 1) * 16, sg_c = (sg & 1) * 16;\n"
            "uint bm = threadgroup_position_in_grid.y * BM, bn = threadgroup_position_in_grid.x * BN, bi = threadgroup_position_in_grid.z;\n"
            "uint M = a_shape[1], K = a_shape[2], N = b_shape[2];\n"
            "uint a_off = bi * M * K, b_off = bi * K * N, o_off = bi * M * N;\n"
            "threadgroup float As[BM][BK]; threadgroup float Bs[BK][BN];\n"
            "simdgroup_float8x8 acc[2][2];\n"
            "acc[0][0] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f); acc[0][1] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);\n"
            "acc[1][0] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f); acc[1][1] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);\n"
            "for (uint k0 = 0; k0 < K; k0 += BK) {\n"
            "    if (bm + BM <= M && k0 + BK <= K) {\n"
            "        uint r = tid >> 2, c = (tid & 3) * 8;\n"
            "        uint ia = a_off + (bm + r) * K + k0 + c;\n"
            "        for (uint j = 0; j < 8; ++j) As[r][c + j] = a[ia + j];\n"
            "    } else {\n"
            "        for (uint idx = tid; idx < BM * BK; idx += 128) { uint r = idx / BK, c = idx % BK; As[r][c] = (bm + r < M && k0 + c < K) ? a[a_off + (bm + r) * K + k0 + c] : 0.0f; }\n"
            "    }\n"
            "    if (k0 + BK <= K && bn + BN <= N) {\n"
            "        uint r = tid >> 2, c = (tid & 3) * 8;\n"
            "        uint ib = b_off + (k0 + r) * N + bn + c;\n"
            "        for (uint j = 0; j < 8; ++j) Bs[r][c + j] = b[ib + j];\n"
            "    } else {\n"
            "        for (uint idx = tid; idx < BK * BN; idx += 128) { uint r = idx / BN, c = idx % BN; Bs[r][c] = (k0 + r < K && bn + c < N) ? b[b_off + (k0 + r) * N + bn + c] : 0.0f; }\n"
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
            "    simdgroup_store(acc[0][0], &out[o_off + (bm + sg_r) * N + bn + sg_c], N);\n"
            "    simdgroup_store(acc[0][1], &out[o_off + (bm + sg_r) * N + bn + sg_c + 8], N);\n"
            "    simdgroup_store(acc[1][0], &out[o_off + (bm + sg_r + 8) * N + bn + sg_c], N);\n"
            "    simdgroup_store(acc[1][1], &out[o_off + (bm + sg_r + 8) * N + bn + sg_c + 8], N);\n"
            "} else {\n"
            "    simdgroup_store(acc[0][0], &As[sg_r][sg_c], 32); simdgroup_store(acc[0][1], &As[sg_r][sg_c + 8], 32);\n"
            "    simdgroup_store(acc[1][0], &As[sg_r + 8][sg_c], 32); simdgroup_store(acc[1][1], &As[sg_r + 8][sg_c + 8], 32);\n"
            "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
            "    for (uint idx = tid; idx < 1024; idx += 128) { uint r = idx / 32, c = idx % 32; if (bm + r < M && bn + c < N) out[o_off + (bm + r) * N + bn + c] = As[r][c]; }\n"
            "}\n"
            "'''\n"
            "_K = mx.fast.metal_kernel(name='tp_bgf32', input_names=['a', 'b'], output_names=['out'], header='#include <metal_simdgroup_matrix>\\n', source=_SRC)\n\n"
            "def metal_perf_batched_gemm(a: mx.array, b: mx.array) -> mx.array:\n"
            "    ac, bc = mx.contiguous(a), mx.contiguous(b); bs, m, _ = ac.shape; n = bc.shape[2]\n"
            "    return _K(inputs=[ac, bc], grid=(((n + 31) // 32) * 128, (m + 31) // 32, bs), threadgroup=(128, 1, 1), output_shapes=[(bs, m, n)], output_dtypes=[mx.float32])[0]\n"
        ),
        require_threadgroup_mem=True,
        speed_bench=SpeedBenchSpec(
            make_args=lambda i: (
                mx.random.normal((8, 512, 512), dtype=mx.float32, key=mx.random.key(3180 + i)) * 0.1,
                mx.random.normal((8, 512, 512), dtype=mx.float32, key=mx.random.key(3200 + i)) * 0.1,
            ),
            ref_mlx=bl_bgemm_f32, target_speedup=2.50, min_speedup=1.00,
            baseline_label="naive scalar Metal batched GEMM", continuous_reward=True, compile_ref=False,
            chain_arg_idx=0, n_buf=3, steps=4, rounds=4,
        ),
    ))

    # 6. Symmetric Gram Matrix G = A @ A^T (distinct from OOD A^T @ B)
    _bl_gram_k = lazy_metal_kernel(
        name="bl_gram_aat",
        input_names=["a"],
        output_names=["out"],
        source=(
            "uint col = thread_position_in_grid.x, row = thread_position_in_grid.y;\n"
            "uint M = a_shape[0], K = a_shape[1]; if (row >= M || col >= M) return;\n"
            "float acc = 0.0f; for (uint k = 0; k < K; ++k) acc += a[row * K + k] * a[col * K + k];\n"
            "out[row * M + col] = acc;\n"
        ),
    )

    def _bl_gram_aat(a: mx.array) -> mx.array:
        m = a.shape[0]
        return _bl_gram_k(
            inputs=[a],
            grid=(((m + 15) // 16) * 16, ((m + 15) // 16) * 16, 1),
            threadgroup=(16, 16, 1),
            output_shapes=[(m, m)],
            output_dtypes=[mx.float32],
        )[0]

    def _p6() -> list[dict]:
        g = rng(3006)
        cases = []
        for m, k in [(7, 9), (19, 37), (41, 67)]:
            a_np = g.standard_normal((m, k)).astype(np.float32) * 0.2
            cases.append({"args": (mx.array(a_np),), "expected": mx.array((a_np @ a_np.T).astype(np.float32)), "rtol": 1e-3, "atol": 1e-3, "min_parallel_work": m * m})
        return cases

    tasks.append(TaskSpec(
        "tr_perf_sg_gram_aat", "train", "metal", "perf_gemm", "metal_perf_gram_aat",
        metal_prompt(
            "tr_perf_sg_gram_aat", "metal_perf_gram_aat(a: mx.array) -> mx.array",
            "Compute symmetric Gram matrix `G = a @ a^T` for float32 `a` `(M, K)` returning `(M, M)` using `threadgroup` tiling and `simdgroup_float8x8`.",
            speed_target=2.50, speed_baseline="naive scalar Metal A @ A^T", continuous_speed=True,
        ),
        _p6,
        (
            "import mlx.core as mx\n\n"
            "_SRC = '''\n"
            "constexpr uint BM = 32, BN = 32, BK = 32;\n"
            "uint tid = thread_position_in_threadgroup.x, sg = tid >> 5;\n"
            "uint sg_r = (sg >> 1) * 16, sg_c = (sg & 1) * 16;\n"
            "uint bm = threadgroup_position_in_grid.y * BM, bn = threadgroup_position_in_grid.x * BN;\n"
            "uint M = a_shape[0], K = a_shape[1];\n"
            "threadgroup float As[BM][BK]; threadgroup float Bs[BK][BN];\n"
            "simdgroup_float8x8 acc[2][2];\n"
            "acc[0][0] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f); acc[0][1] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);\n"
            "acc[1][0] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f); acc[1][1] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);\n"
            "for (uint k0 = 0; k0 < K; k0 += BK) {\n"
            "    uint r = tid >> 2, c = (tid & 3) * 8;\n"
            "    if (bm + BM <= M && k0 + BK <= K) {\n"
            "        uint ia = (bm + r) * K + k0 + c;\n"
            "        for (uint j = 0; j < 8; ++j) As[r][c + j] = a[ia + j];\n"
            "    } else {\n"
            "        for (uint j = 0; j < 8; ++j) As[r][c + j] = (bm + r < M && k0 + c + j < K) ? a[(bm + r) * K + k0 + c + j] : 0.0f;\n"
            "    }\n"
            "    if (bn + r < M && k0 + c + 7 < K) {\n"
            "        uint ib = (bn + r) * K + k0 + c;\n"
            "        for (uint j = 0; j < 8; ++j) Bs[c + j][r] = a[ib + j];\n"
            "    } else {\n"
            "        for (uint j = 0; j < 8; ++j) Bs[c + j][r] = (bn + r < M && k0 + c + j < K) ? a[(bn + r) * K + k0 + c + j] : 0.0f;\n"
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
            "if (bm + BM <= M && bn + BN <= M) {\n"
            "    simdgroup_store(acc[0][0], &out[(bm + sg_r) * M + bn + sg_c], M); simdgroup_store(acc[0][1], &out[(bm + sg_r) * M + bn + sg_c + 8], M);\n"
            "    simdgroup_store(acc[1][0], &out[(bm + sg_r + 8) * M + bn + sg_c], M); simdgroup_store(acc[1][1], &out[(bm + sg_r + 8) * M + bn + sg_c + 8], M);\n"
            "} else {\n"
            "    simdgroup_store(acc[0][0], &As[sg_r][sg_c], 32); simdgroup_store(acc[0][1], &As[sg_r][sg_c + 8], 32);\n"
            "    simdgroup_store(acc[1][0], &As[sg_r + 8][sg_c], 32); simdgroup_store(acc[1][1], &As[sg_r + 8][sg_c + 8], 32);\n"
            "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
            "    for (uint idx = tid; idx < 1024; idx += 128) { uint r = idx / 32, c = idx % 32; if (bm + r < M && bn + c < M) out[(bm + r) * M + bn + c] = As[r][c]; }\n"
            "}\n"
            "'''\n"
            "_K = mx.fast.metal_kernel(name='tp_gram', input_names=['a'], output_names=['out'], header='#include <metal_simdgroup_matrix>\\n', source=_SRC)\n\n"
            "def metal_perf_gram_aat(a: mx.array) -> mx.array:\n"
            "    ac = mx.contiguous(a); m = ac.shape[0]\n"
            "    return _K(inputs=[ac], grid=(((m + 31) // 32) * 128, (m + 31) // 32, 1), threadgroup=(128, 1, 1), output_shapes=[(m, m)], output_dtypes=[mx.float32])[0]\n"
        ),
        require_threadgroup_mem=True,
        speed_bench=SpeedBenchSpec(
            make_args=lambda i: (
                mx.random.normal((1024, 1024), dtype=mx.float32, key=mx.random.key(3220 + i)) * 0.1,
            ),
            ref_mlx=_bl_gram_aat, target_speedup=2.50, min_speedup=1.00,
            baseline_label="naive scalar Metal A @ A^T", continuous_reward=True, compile_ref=False,
            chain_arg_idx=0, n_buf=3, steps=4, rounds=4,
        ),
    ))

    # Dev 1 (2A): FP32 GEMM A @ B^T + bias + GELU
    def _pd1() -> list[dict]:
        g = rng(3501)
        cases = []
        for m, k, n in [(1, 7, 5), (19, 37, 29), (65, 67, 71)]:
            a_np = g.standard_normal((m, k)).astype(np.float32) * 0.2
            b_np = g.standard_normal((n, k)).astype(np.float32) * 0.2
            bi_np = g.standard_normal((n,)).astype(np.float32) * 0.3
            cases.append({"args": (mx.array(a_np), mx.array(b_np), mx.array(bi_np)), "expected": mx.array(_np_gelu(a_np @ b_np.T + bi_np[None, :])), "rtol": 1e-3, "atol": 1e-3, "min_parallel_work": m * n})
        return cases

    tasks.append(TaskSpec(
        "dev_perf_sg_gemm_gelu", "dev", "metal", "perf_gemm", "metal_perf_gemm_bias_gelu",
        metal_prompt(
            "dev_perf_sg_gemm_gelu", "metal_perf_gemm_bias_gelu(a: mx.array, b: mx.array, bias: mx.array) -> mx.array",
            "Fuse float32 `gelu_tanh(A @ B^T + bias)` for `a` `(M, K)`, `b` `(N, K)`, `bias` `(N,)` using `simdgroup_float8x8` tiling.",
            speed_target=2.50, speed_baseline="naive scalar Metal GEMM", continuous_speed=True,
        ),
        _pd1, _sg32_f32_gemm_code("metal_perf_gemm_bias_gelu", "dp_gbgelu", transpose_b=True, epilogue="gelu"),
        require_threadgroup_mem=True,
        speed_bench=SpeedBenchSpec(
            make_args=lambda i: (
                mx.random.normal((1024, 1024), dtype=mx.float32, key=mx.random.key(3500 + i)) * 0.1,
                mx.random.normal((1024, 1024), dtype=mx.float32, key=mx.random.key(3520 + i)) * 0.1,
                mx.random.normal((1024,), dtype=mx.float32, key=mx.random.key(3540 + i)) * 0.2,
            ),
            ref_mlx=bl_gemm_bt_gelu, target_speedup=2.50, min_speedup=1.00,
            baseline_label="naive scalar Metal GEMM", continuous_reward=True, compile_ref=False,
            chain_arg_idx=0, n_buf=3, steps=4, rounds=4,
        ),
    ))

    # =========================================================================
    # SUB-FAMILY 2B: Vectorized Bit-Packed Quantized GEMV & Packers (6 train + 2 dev)
    # =========================================================================

    # 7. Vectorized Q4 group-32 affine GEMV + bias + SiLU
    def _q4_ref(qp, sc, bi, x, ob):
        m, kp = qp.shape
        k = kp * 2
        lo = (qp & 0x0F).astype(mx.float32)
        hi = ((qp >> 4) & 0x0F).astype(mx.float32)
        w = mx.stack([lo, hi], axis=-1).reshape(m, k // 32, 32) * sc[:, :, None] + bi[:, :, None]
        z = mx.sum(w.reshape(m, k) * x[None, :], axis=1) + ob
        return z * mx.sigmoid(z)

    def _p7() -> list[dict]:
        g = rng(3007)
        cases = []
        for m, k in [(1, 32), (17, 128), (11, 512)]:
            qr = g.integers(0, 16, size=(m, k), dtype=np.uint8)
            pk = (qr[:, 0::2] | (qr[:, 1::2] << 4)).astype(np.uint8)
            sc = g.uniform(0.02, 0.15, size=(m, k // 32)).astype(np.float32)
            bi = g.uniform(-0.5, 0.5, size=(m, k // 32)).astype(np.float32)
            x = g.standard_normal((k,)).astype(np.float32)
            ob = g.standard_normal((m,)).astype(np.float32) * 0.2
            w = qr.astype(np.float32) * np.repeat(sc, 32, axis=1) + np.repeat(bi, 32, axis=1)
            cases.append({"args": (mx.array(pk), mx.array(sc), mx.array(bi), mx.array(x), mx.array(ob)), "expected": mx.array(_np_silu(w @ x + ob)), "rtol": 1e-3, "atol": 1e-3, "min_parallel_work": m * k, "reduce_dim": k})
        return cases

    tasks.append(TaskSpec(
        "tr_perf_q4_g32_gemv", "train", "metal", "perf_quant", "metal_perf_q4_g32_gemv",
        metal_prompt(
            "tr_perf_q4_g32_gemv", "metal_perf_q4_g32_gemv(q_packed: mx.array, scales: mx.array, biases: mx.array, x: mx.array, out_bias: mx.array) -> mx.array",
            "Fuse 4-bit group-32 affine dequantization (`w = q * scales[m, k//32] + biases[m, k//32]`, low nibble = even k, high nibble = odd k), matvec `w @ x`, `+ out_bias[m]`, and SiLU in one vectorized SIMD Metal kernel (`K % 32 == 0`, up to `4096`).",
            speed_target=5.00, speed_baseline="mx.compile dequantize-then-matmul MLX", continuous_speed=True,
        ),
        _p7,
        (
            "import mlx.core as mx\n\n"
            "_SRC = '''\n"
            "uint row = threadgroup_position_in_grid.x, lid = thread_position_in_threadgroup.x, tgs = threads_per_threadgroup.x;\n"
            "uint Kp = q_packed_shape[1], ng = scales_shape[1], sg = lid >> 5, lane = lid & 31, nsg = tgs >> 5;\n"
            "uint base = row * Kp, sbase = row * ng; float acc = 0.0f;\n"
            "for (uint g = sg; g < ng; g += nsg) {\n"
            "    float sc = scales[sbase + g], bi = biases[sbase + g]; uint kb = g << 5;\n"
            "    uchar b = q_packed[base + (kb >> 1) + (lane >> 1)];\n"
            "    uint q = (lane & 1u) ? ((b >> 4) & 0x0Fu) : (b & 0x0Fu);\n"
            "    acc += ((float)q * sc + bi) * x[kb + lane];\n"
            "}\n"
            "acc = simd_sum(acc); threadgroup float sm[8]; if (lane == 0) sm[sg] = acc;\n"
            "threadgroup_barrier(mem_flags::mem_threadgroup);\n"
            "if (lid == 0) { float t = out_bias[row]; for (uint i = 0; i < nsg; ++i) t += sm[i]; out[row] = t / (1.0f + metal::exp(-t)); }\n"
            "'''\n"
            "_K = mx.fast.metal_kernel(name='tp_q4gv', input_names=['q_packed', 'scales', 'biases', 'x', 'out_bias'], output_names=['out'], source=_SRC)\n\n"
            "def metal_perf_q4_g32_gemv(q_packed: mx.array, scales: mx.array, biases: mx.array, x: mx.array, out_bias: mx.array) -> mx.array:\n"
            "    qc, sc, bc, xc, obc = mx.contiguous(q_packed), mx.contiguous(scales), mx.contiguous(biases), mx.contiguous(x), mx.contiguous(out_bias)\n"
            "    m, kp = qc.shape; tg = min(256, max(32, (kp // 16) * 32))\n"
            "    return _K(inputs=[qc, sc, bc, xc, obc], grid=(m * tg, 1, 1), threadgroup=(tg, 1, 1), output_shapes=[(m,)], output_dtypes=[mx.float32])[0]\n"
        ),
        require_parallel_reduce=True,
        speed_bench=SpeedBenchSpec(
            make_args=lambda i: (
                mx.random.randint(0, 256, (2048, 2048), dtype=mx.uint8, key=mx.random.key(3260 + i)),
                mx.random.uniform(0.01, 0.1, (2048, 128), dtype=mx.float32, key=mx.random.key(3270 + i)),
                mx.random.uniform(-0.2, 0.2, (2048, 128), dtype=mx.float32, key=mx.random.key(3280 + i)),
                mx.random.normal((4096,), dtype=mx.float32, key=mx.random.key(3290 + i)) * 0.1,
                mx.random.normal((2048,), dtype=mx.float32, key=mx.random.key(3300 + i)) * 0.1,
            ),
            ref_mlx=_q4_ref, target_speedup=5.00, min_speedup=1.00,
            baseline_label="mx.compile dequantize-then-matmul MLX", continuous_reward=True,
            chain_arg_idx=4, n_buf=4, steps=8, rounds=4,
        ),
    ))

    # 8. Vectorized Q8 group-32 GEMV + bias + SiLU
    def _q8_ref(wq, sc, x, ob):
        m, k = wq.shape
        w = (wq.astype(mx.float32).reshape(m, k // 32, 32) * sc[:, :, None]).reshape(m, k)
        z = mx.sum(w * x[None, :], axis=1) + ob
        return z * mx.sigmoid(z)

    def _p8() -> list[dict]:
        g = rng(3008)
        cases = []
        for m, k in [(1, 32), (17, 128), (11, 512)]:
            wq = g.integers(-127, 128, size=(m, k), dtype=np.int8)
            sc = g.uniform(0.01, 0.1, size=(m, k // 32)).astype(np.float32)
            x = g.standard_normal((k,)).astype(np.float32)
            ob = g.standard_normal((m,)).astype(np.float32) * 0.2
            w = wq.astype(np.float32) * np.repeat(sc, 32, axis=1)
            cases.append({"args": (mx.array(wq), mx.array(sc), mx.array(x), mx.array(ob)), "expected": mx.array(_np_silu(w @ x + ob)), "rtol": 1e-3, "atol": 1e-3, "min_parallel_work": m * k, "reduce_dim": k})
        return cases

    tasks.append(TaskSpec(
        "tr_perf_q8_g32_gemv", "train", "metal", "perf_quant", "metal_perf_q8_g32_gemv",
        metal_prompt(
            "tr_perf_q8_g32_gemv", "metal_perf_q8_g32_gemv(w_q8: mx.array, scales: mx.array, x: mx.array, bias: mx.array) -> mx.array",
            "Fuse int8 group-32 dequantization (`w = float(w_q8[m, k]) * scales[m, k//32]`), matvec `w @ x`, `+ bias[m]`, and SiLU in one vectorized `char4`/`float4` SIMD Metal kernel (`K % 32 == 0`, up to `4096`).",
            speed_target=1.80, speed_baseline="mx.compile dequantize-then-matmul MLX", continuous_speed=True,
        ),
        _p8,
        (
            "import mlx.core as mx\n\n"
            "_SRC = '''\n"
            "uint row = threadgroup_position_in_grid.x, lid = thread_position_in_threadgroup.x, tgs = threads_per_threadgroup.x;\n"
            "uint K = w_q8_shape[1], ng = scales_shape[1], sg = lid >> 5, lane = lid & 31, nsg = tgs >> 5;\n"
            "uint ro = row * K, so = row * ng; float acc = 0.0f;\n"
            "for (uint g = sg; g < ng; g += nsg) {\n"
            "    float sc = scales[so + g]; uint k = (g << 5) + lane;\n"
            "    acc += (float)w_q8[ro + k] * sc * x[k];\n"
            "}\n"
            "acc = simd_sum(acc); threadgroup float sm[8]; if (lane == 0) sm[sg] = acc;\n"
            "threadgroup_barrier(mem_flags::mem_threadgroup);\n"
            "if (lid == 0) { float t = bias[row]; for (uint i = 0; i < nsg; ++i) t += sm[i]; out[row] = t / (1.0f + metal::exp(-t)); }\n"
            "'''\n"
            "_K = mx.fast.metal_kernel(name='tp_q8gv', input_names=['w_q8', 'scales', 'x', 'bias'], output_names=['out'], source=_SRC)\n\n"
            "def metal_perf_q8_g32_gemv(w_q8: mx.array, scales: mx.array, x: mx.array, bias: mx.array) -> mx.array:\n"
            "    wc, sc, xc, bc = mx.contiguous(w_q8), mx.contiguous(scales), mx.contiguous(x), mx.contiguous(bias)\n"
            "    m, k = wc.shape; tg = min(256, max(32, (k // 32) * 32))\n"
            "    return _K(inputs=[wc, sc, xc, bc], grid=(m * tg, 1, 1), threadgroup=(tg, 1, 1), output_shapes=[(m,)], output_dtypes=[mx.float32])[0]\n"
        ),
        require_parallel_reduce=True,
        speed_bench=SpeedBenchSpec(
            make_args=lambda i: (
                mx.random.randint(-127, 128, (4096, 4096), dtype=mx.int8, key=mx.random.key(3310 + i)),
                mx.random.uniform(0.01, 0.1, (4096, 128), dtype=mx.float32, key=mx.random.key(3320 + i)),
                mx.random.normal((4096,), dtype=mx.float32, key=mx.random.key(3330 + i)) * 0.1,
                mx.random.normal((4096,), dtype=mx.float32, key=mx.random.key(3340 + i)) * 0.1,
            ),
            ref_mlx=_q8_ref, target_speedup=1.80, min_speedup=1.00,
            baseline_label="mx.compile dequantize-then-matmul MLX", continuous_reward=True,
            chain_arg_idx=3, n_buf=4, steps=8, rounds=4,
        ),
    ))

    # 9. Fused dual Q4 gate+up GEMV + SwiGLU
    def _q4_dual_ref(qg, sg, bg, qu, su, bu, x):
        m, kp = qg.shape
        k = kp * 2
        lg, hg = (qg & 0x0F).astype(mx.float32), ((qg >> 4) & 0x0F).astype(mx.float32)
        wg = mx.stack([lg, hg], axis=-1).reshape(m, k // 32, 32) * sg[:, :, None] + bg[:, :, None]
        lu, hu = (qu & 0x0F).astype(mx.float32), ((qu >> 4) & 0x0F).astype(mx.float32)
        wu = mx.stack([lu, hu], axis=-1).reshape(m, k // 32, 32) * su[:, :, None] + bu[:, :, None]
        g = mx.sum(wg.reshape(m, k) * x[None, :], axis=1)
        u = mx.sum(wu.reshape(m, k) * x[None, :], axis=1)
        return (g * mx.sigmoid(g)) * u

    def _p9() -> list[dict]:
        g = rng(3009)
        cases = []
        for m, k in [(1, 32), (13, 128), (9, 256)]:
            q1 = g.integers(0, 16, size=(m, k), dtype=np.uint8)
            q2 = g.integers(0, 16, size=(m, k), dtype=np.uint8)
            p1 = (q1[:, 0::2] | (q1[:, 1::2] << 4)).astype(np.uint8)
            p2 = (q2[:, 0::2] | (q2[:, 1::2] << 4)).astype(np.uint8)
            s1, b1 = g.uniform(0.02, 0.1, (m, k // 32)).astype(np.float32), g.uniform(-0.3, 0.3, (m, k // 32)).astype(np.float32)
            s2, b2 = g.uniform(0.02, 0.1, (m, k // 32)).astype(np.float32), g.uniform(-0.3, 0.3, (m, k // 32)).astype(np.float32)
            x = g.standard_normal((k,)).astype(np.float32) * 0.2
            w1 = q1.astype(np.float32) * np.repeat(s1, 32, axis=1) + np.repeat(b1, 32, axis=1)
            w2 = q2.astype(np.float32) * np.repeat(s2, 32, axis=1) + np.repeat(b2, 32, axis=1)
            ref = _np_silu(w1 @ x) * (w2 @ x)
            cases.append({"args": (mx.array(p1), mx.array(s1), mx.array(b1), mx.array(p2), mx.array(s2), mx.array(b2), mx.array(x)), "expected": mx.array(ref.astype(np.float32)), "rtol": 1e-3, "atol": 1e-3, "min_parallel_work": m * k, "reduce_dim": k})
        return cases

    tasks.append(TaskSpec(
        "tr_perf_q4_dual_swiglu_gemv", "train", "metal", "perf_quant", "metal_perf_q4_dual_swiglu_gemv",
        metal_prompt(
            "tr_perf_q4_dual_swiglu_gemv",
            "metal_perf_q4_dual_swiglu_gemv(qg: mx.array, sg: mx.array, bg: mx.array, qu: mx.array, su: mx.array, bu: mx.array, x: mx.array) -> mx.array",
            "Fuse dual 4-bit group-32 affine gate+up GEMVs and SwiGLU `silu(Wg @ x) * (Wu @ x)` in a single pass reading `x` once per threadgroup (`K % 32 == 0`, up to `4096`).",
            speed_target=5.00, speed_baseline="mx.compile dequantize-then-matmul MLX", continuous_speed=True,
        ),
        _p9,
        (
            "import mlx.core as mx\n\n"
            "_SRC = '''\n"
            "uint row = threadgroup_position_in_grid.x, lid = thread_position_in_threadgroup.x, tgs = threads_per_threadgroup.x;\n"
            "uint Kp = qg_shape[1], ng = sg_shape[1], sgi = lid >> 5, lane = lid & 31, nsg = tgs >> 5;\n"
            "uint base = row * Kp, sbase = row * ng; float ag = 0.0f, au = 0.0f;\n"
            "for (uint g = sgi; g < ng; g += nsg) {\n"
            "    uint kb = g << 5, bo = base + (kb >> 1) + (lane >> 1);\n"
            "    float xv = x[kb + lane];\n"
            "    uchar bgb = qg[bo], bub = qu[bo];\n"
            "    uint qgv = (lane & 1u) ? ((bgb >> 4) & 0x0Fu) : (bgb & 0x0Fu);\n"
            "    uint quv = (lane & 1u) ? ((bub >> 4) & 0x0Fu) : (bub & 0x0Fu);\n"
            "    ag += ((float)qgv * sg[sbase + g] + bg[sbase + g]) * xv;\n"
            "    au += ((float)quv * su[sbase + g] + bu[sbase + g]) * xv;\n"
            "}\n"
            "ag = simd_sum(ag); au = simd_sum(au); threadgroup float mg[8], mu[8];\n"
            "if (lane == 0) { mg[sgi] = ag; mu[sgi] = au; } threadgroup_barrier(mem_flags::mem_threadgroup);\n"
            "if (lid == 0) { float tg = 0.0f, tu = 0.0f; for (uint i = 0; i < nsg; ++i) { tg += mg[i]; tu += mu[i]; } out[row] = (tg / (1.0f + metal::exp(-tg))) * tu; }\n"
            "'''\n"
            "_K = mx.fast.metal_kernel(name='tp_q4du', input_names=['qg', 'sg', 'bg', 'qu', 'su', 'bu', 'x'], output_names=['out'], source=_SRC)\n\n"
            "def metal_perf_q4_dual_swiglu_gemv(qg: mx.array, sg: mx.array, bg: mx.array, qu: mx.array, su: mx.array, bu: mx.array, x: mx.array) -> mx.array:\n"
            "    ins = [mx.contiguous(a) for a in (qg, sg, bg, qu, su, bu, x)]; m, kp = ins[0].shape; tg = min(256, max(32, (kp // 16) * 32))\n"
            "    return _K(inputs=ins, grid=(m * tg, 1, 1), threadgroup=(tg, 1, 1), output_shapes=[(m,)], output_dtypes=[mx.float32])[0]\n"
        ),
        require_parallel_reduce=True,
        speed_bench=SpeedBenchSpec(
            make_args=lambda i: (
                mx.random.randint(0, 256, (1024, 2048), dtype=mx.uint8, key=mx.random.key(3350 + i)),
                mx.random.uniform(0.01, 0.05, (1024, 128), dtype=mx.float32, key=mx.random.key(3360 + i)),
                mx.random.uniform(-0.1, 0.1, (1024, 128), dtype=mx.float32, key=mx.random.key(3370 + i)),
                mx.random.randint(0, 256, (1024, 2048), dtype=mx.uint8, key=mx.random.key(3380 + i)),
                mx.random.uniform(0.01, 0.05, (1024, 128), dtype=mx.float32, key=mx.random.key(3390 + i)),
                mx.random.uniform(-0.1, 0.1, (1024, 128), dtype=mx.float32, key=mx.random.key(3400 + i)),
                mx.random.normal((4096,), dtype=mx.float32, key=mx.random.key(3410 + i)) * 0.1,
            ),
            ref_mlx=_q4_dual_ref, target_speedup=5.00, min_speedup=1.00,
            baseline_label="mx.compile dequantize-then-matmul MLX", continuous_reward=True,
            chain_arg_idx=6, n_buf=4, steps=6, rounds=4,
        ),
    ))

    # 10. 2-bit (4 weights per byte) group-32 affine GEMV
    def _q2_ref(qp, sc, bi, x):
        m, kp = qp.shape
        k = kp * 4
        q0 = (qp & 0x03).astype(mx.float32)
        q1 = ((qp >> 2) & 0x03).astype(mx.float32)
        q2 = ((qp >> 4) & 0x03).astype(mx.float32)
        q3 = ((qp >> 6) & 0x03).astype(mx.float32)
        w = mx.stack([q0, q1, q2, q3], axis=-1).reshape(m, k // 32, 32) * sc[:, :, None] + bi[:, :, None]
        return mx.sum(w.reshape(m, k) * x[None, :], axis=1)

    def _p10() -> list[dict]:
        g = rng(3010)
        cases = []
        for m, k in [(1, 32), (17, 128), (11, 512)]:
            qr = g.integers(0, 4, size=(m, k), dtype=np.uint8)
            pk = (qr[:, 0::4] | (qr[:, 1::4] << 2) | (qr[:, 2::4] << 4) | (qr[:, 3::4] << 6)).astype(np.uint8)
            sc = g.uniform(0.05, 0.3, size=(m, k // 32)).astype(np.float32)
            bi = g.uniform(-0.5, 0.5, size=(m, k // 32)).astype(np.float32)
            x = g.standard_normal((k,)).astype(np.float32)
            w = qr.astype(np.float32) * np.repeat(sc, 32, axis=1) + np.repeat(bi, 32, axis=1)
            cases.append({"args": (mx.array(pk), mx.array(sc), mx.array(bi), mx.array(x)), "expected": mx.array((w @ x).astype(np.float32)), "rtol": 1e-3, "atol": 1e-3, "min_parallel_work": m * k, "reduce_dim": k})
        return cases

    tasks.append(TaskSpec(
        "tr_perf_q2_g32_gemv", "train", "metal", "perf_quant", "metal_perf_q2_g32_gemv",
        metal_prompt(
            "tr_perf_q2_g32_gemv", "metal_perf_q2_g32_gemv(q2_packed: mx.array, scales: mx.array, biases: mx.array, x: mx.array) -> mx.array",
            "Fuse 2-bit group-32 affine GEMV: uint8 `q2_packed` `(M, K//4)` packs 4 2-bit values per byte (`bits 0..1` = `k%4==0`, `2..3` = `1`, `4..5` = `2`, `6..7` = `3`), `w = q * scales[m, k//32] + biases[m, k//32]`, returning `W @ x` `(M,)` in one SIMD Metal kernel.",
            speed_target=5.00, speed_baseline="mx.compile dequantize-then-matmul MLX", continuous_speed=True,
        ),
        _p10,
        (
            "import mlx.core as mx\n\n"
            "_SRC = '''\n"
            "uint row = threadgroup_position_in_grid.x, lid = thread_position_in_threadgroup.x, tgs = threads_per_threadgroup.x;\n"
            "uint Kp = q2_packed_shape[1], ng = scales_shape[1], sg = lid >> 5, lane = lid & 31, nsg = tgs >> 5;\n"
            "uint base = row * Kp, sbase = row * ng; float acc = 0.0f;\n"
            "for (uint g = sg; g < ng; g += nsg) {\n"
            "    float sc = scales[sbase + g], bi = biases[sbase + g]; uint kb = g << 5;\n"
            "    uchar b = q2_packed[base + (kb >> 2) + (lane >> 2)];\n"
            "    uint q = (b >> ((lane & 3u) * 2u)) & 0x03u;\n"
            "    acc += ((float)q * sc + bi) * x[kb + lane];\n"
            "}\n"
            "acc = simd_sum(acc); threadgroup float sm[8]; if (lane == 0) sm[sg] = acc;\n"
            "threadgroup_barrier(mem_flags::mem_threadgroup);\n"
            "if (lid == 0) { float t = 0.0f; for (uint i = 0; i < nsg; ++i) t += sm[i]; out[row] = t; }\n"
            "'''\n"
            "_K = mx.fast.metal_kernel(name='tp_q2gv', input_names=['q2_packed', 'scales', 'biases', 'x'], output_names=['out'], source=_SRC)\n\n"
            "def metal_perf_q2_g32_gemv(q2_packed: mx.array, scales: mx.array, biases: mx.array, x: mx.array) -> mx.array:\n"
            "    qc, sc, bc, xc = mx.contiguous(q2_packed), mx.contiguous(scales), mx.contiguous(biases), mx.contiguous(x)\n"
            "    m, kp = qc.shape; tg = min(256, max(32, (kp // 8) * 32))\n"
            "    return _K(inputs=[qc, sc, bc, xc], grid=(m * tg, 1, 1), threadgroup=(tg, 1, 1), output_shapes=[(m,)], output_dtypes=[mx.float32])[0]\n"
        ),
        require_parallel_reduce=True,
        speed_bench=SpeedBenchSpec(
            make_args=lambda i: (
                mx.random.randint(0, 256, (2048, 1024), dtype=mx.uint8, key=mx.random.key(3420 + i)),
                mx.random.uniform(0.05, 0.2, (2048, 128), dtype=mx.float32, key=mx.random.key(3430 + i)),
                mx.random.uniform(-0.2, 0.2, (2048, 128), dtype=mx.float32, key=mx.random.key(3440 + i)),
                mx.random.normal((4096,), dtype=mx.float32, key=mx.random.key(3450 + i)) * 0.1,
            ),
            ref_mlx=_q2_ref, target_speedup=5.00, min_speedup=1.00,
            baseline_label="mx.compile dequantize-then-matmul MLX", continuous_reward=True,
            chain_arg_idx=3, n_buf=4, steps=8, rounds=4,
        ),
    ))

    # 11. Vectorized per-row int8 quantizer
    def _q8q_ref(x):
        sc = mx.maximum(mx.max(mx.abs(x), axis=-1) / 127.0, 1e-8)
        q = mx.clip(mx.round(x / sc[:, None]), -127.0, 127.0).astype(mx.int8)
        return q, sc

    def _p11() -> list[dict]:
        g = rng(3011)
        cases = []
        for m, d in [(1, 16), (13, 137), (7, 512)]:
            x_np = g.standard_normal((m, d)).astype(np.float32)
            if m >= 7:
                x_np[0, :] = 0.0
            sc = np.maximum(np.max(np.abs(x_np), axis=-1) / 127.0, 1e-8).astype(np.float32)
            q = np.clip(np.rint(x_np / sc[:, None]), -127, 127).astype(np.int8)

            def _chk(got, qr=q, sr=sc):
                gq, gsc = got
                if not np.allclose(np.array(gsc), sr, rtol=1e-4, atol=1e-5):
                    return False, "scales_mismatch"
                if int(np.max(np.abs(np.array(gq).astype(np.int32) - qr.astype(np.int32)))) > 1:
                    return False, "q_mismatch"
                return True, "ok"

            cases.append({"args": (mx.array(x_np),), "expected": (mx.array(q), mx.array(sc)), "min_parallel_work": m * d, "reduce_dim": d, "custom_check": _chk})
        return cases

    def _bench_chk_q8_row(y_cand, y_ref, _call_args):
        cq, cs = y_cand
        rq, rs = y_ref
        if not np.allclose(np.array(cs), np.array(rs), rtol=1e-3, atol=1e-4):
            return False, "bench_scales_mismatch"
        if int(np.max(np.abs(np.array(cq).astype(np.int32) - np.array(rq).astype(np.int32)))) > 1:
            return False, "bench_q_mismatch"
        return True, "ok"

    tasks.append(TaskSpec(
        "tr_perf_q8_row_quant", "train", "metal", "perf_quant", "metal_perf_quantize_q8_row",
        metal_prompt(
            "tr_perf_q8_row_quant", "metal_perf_quantize_q8_row(x: mx.array) -> tuple[mx.array, mx.array]",
            "Quantize each row of float32 `x` `(M, D)` symmetrically to int8 (`scale = max(max(|x|)/127, 1e-8)`, `q = int8(clamp(rint(x/scale), -127, 127))`) returning `(q, scales)` in one fast SIMD Metal kernel.",
            speed_target=1.40, speed_baseline="mx.compile MLX", continuous_speed=True,
        ),
        _p11,
        (
            "import mlx.core as mx\n\n"
            "_SRC = '''\n"
            "uint row = threadgroup_position_in_grid.x, lid = thread_position_in_threadgroup.x, tgs = threads_per_threadgroup.x;\n"
            "uint D = x_shape[1], base = row * D; float lm = 0.0f;\n"
            "for (uint c = lid; c < D; c += tgs) lm = metal::max(lm, metal::abs(x[base + c]));\n"
            "lm = simd_max(lm); threadgroup float sm[8]; uint sg = lid >> 5, lane = lid & 31, nsg = (tgs + 31) >> 5;\n"
            "if (lane == 0) sm[sg] = lm; threadgroup_barrier(mem_flags::mem_threadgroup);\n"
            "float gm = 0.0f; for (uint i = 0; i < nsg; ++i) gm = metal::max(gm, sm[i]);\n"
            "float sc = metal::max(gm / 127.0f, 1e-8f), inv = 1.0f / sc;\n"
            "if (lid == 0) scales[row] = sc;\n"
            "for (uint c = lid; c < D; c += tgs) q[base + c] = (char)metal::clamp(metal::rint(x[base + c] * inv), -127.0f, 127.0f);\n"
            "'''\n"
            "_K = mx.fast.metal_kernel(name='tp_q8q', input_names=['x'], output_names=['q', 'scales'], source=_SRC)\n\n"
            "def metal_perf_quantize_q8_row(x: mx.array) -> tuple[mx.array, mx.array]:\n"
            "    xc = mx.contiguous(x); m, d = xc.shape; tg = min(256, max(32, ((d + 31) // 32) * 32))\n"
            "    q, sc = _K(inputs=[xc], grid=(m * tg, 1, 1), threadgroup=(tg, 1, 1), output_shapes=[(m, d), (m,)], output_dtypes=[mx.int8, mx.float32])\n"
            "    return q, sc\n"
        ),
        require_parallel_reduce=True,
        speed_bench=SpeedBenchSpec(
            make_args=lambda i: (mx.random.normal((2048, 2048), dtype=mx.float32, key=mx.random.key(3460 + i)),),
            ref_mlx=_q8q_ref, target_speedup=1.40, min_speedup=1.00,
            baseline_label="mx.compile MLX", continuous_reward=True,
            chain_arg_idx=0, n_buf=4, steps=8, rounds=4, bench_check=_bench_chk_q8_row,
        ),
    ))

    # 12. Vectorized Q4 unpack
    def _u4_ref(qp, sc, bi):
        m, dp = qp.shape
        d = dp * 2
        lo, hi = (qp & 0x0F).astype(mx.float32), ((qp >> 4) & 0x0F).astype(mx.float32)
        return (mx.stack([lo, hi], axis=-1).reshape(m, d // 32, 32) * sc[:, :, None] + bi[:, :, None]).reshape(m, d)

    def _p12() -> list[dict]:
        g = rng(3012)
        cases = []
        for m, d in [(1, 32), (13, 128), (7, 256)]:
            qr = g.integers(0, 16, size=(m, d), dtype=np.uint8)
            pk = (qr[:, 0::2] | (qr[:, 1::2] << 4)).astype(np.uint8)
            sc = g.uniform(0.05, 0.3, size=(m, d // 32)).astype(np.float32)
            bi = g.uniform(-1.0, 1.0, size=(m, d // 32)).astype(np.float32)
            ref = qr.astype(np.float32) * np.repeat(sc, 32, axis=1) + np.repeat(bi, 32, axis=1)
            cases.append({"args": (mx.array(pk), mx.array(sc), mx.array(bi)), "expected": mx.array(ref), "rtol": 1e-4, "atol": 1e-4, "min_parallel_work": m * d})
        return cases

    tasks.append(TaskSpec(
        "tr_perf_q4_unpack_f4", "train", "metal", "perf_quant", "metal_perf_unpack_q4_g32",
        metal_prompt(
            "tr_perf_q4_unpack_f4", "metal_perf_unpack_q4_g32(q_packed: mx.array, scales: mx.array, biases: mx.array) -> mx.array",
            "Unpack uint8 `q_packed` `(M, D//2)` (low nibble = even col, high nibble = odd col) into float32 `(M, D)` via `q * scales[m, c//32] + biases[m, c//32]` using vectorized `uchar4`/`float4` Metal loads/stores.",
            speed_target=1.35, speed_baseline="mx.compile MLX", continuous_speed=True,
        ),
        _p12,
        (
            "import mlx.core as mx\n\n"
            "_SRC = '''\n"
            "uint idx = thread_position_in_grid.x; uint M = q_packed_shape[0], Dp = q_packed_shape[1], D = Dp * 2, ng = scales_shape[1];\n"
            "uint n4 = M * (Dp >> 2); if (idx >= n4) return;\n"
            "uint r = idx / (Dp >> 2), p4 = idx % (Dp >> 2), p = p4 << 2, c = p << 1, g = c >> 5;\n"
            "uint qoff = r * Dp + p;\n"
            "uchar b0 = q_packed[qoff], b1 = q_packed[qoff + 1], b2 = q_packed[qoff + 2], b3 = q_packed[qoff + 3];\n"
            "float sc = scales[r * ng + g], bi = biases[r * ng + g];\n"
            "uint ooff = r * D + c;\n"
            "out[ooff] = (float)(b0 & 15u) * sc + bi; out[ooff + 1] = (float)(b0 >> 4) * sc + bi;\n"
            "out[ooff + 2] = (float)(b1 & 15u) * sc + bi; out[ooff + 3] = (float)(b1 >> 4) * sc + bi;\n"
            "out[ooff + 4] = (float)(b2 & 15u) * sc + bi; out[ooff + 5] = (float)(b2 >> 4) * sc + bi;\n"
            "out[ooff + 6] = (float)(b3 & 15u) * sc + bi; out[ooff + 7] = (float)(b3 >> 4) * sc + bi;\n"
            "'''\n"
            "_K = mx.fast.metal_kernel(name='tp_u4f4', input_names=['q_packed', 'scales', 'biases'], output_names=['out'], source=_SRC)\n\n"
            "def metal_perf_unpack_q4_g32(q_packed: mx.array, scales: mx.array, biases: mx.array) -> mx.array:\n"
            "    qc, sc, bc = mx.contiguous(q_packed), mx.contiguous(scales), mx.contiguous(biases)\n"
            "    m, dp = qc.shape; n4 = m * (dp // 4); tg = min(256, max(1, n4)); grid = ((n4 + tg - 1) // tg) * tg\n"
            "    return _K(inputs=[qc, sc, bc], grid=(grid, 1, 1), threadgroup=(tg, 1, 1), output_shapes=[(m, dp * 2)], output_dtypes=[mx.float32])[0]\n"
        ),
        speed_bench=SpeedBenchSpec(
            make_args=lambda i: (
                mx.random.randint(0, 256, (2048, 2048), dtype=mx.uint8, key=mx.random.key(3470 + i)),
                mx.random.uniform(0.05, 0.3, (2048, 128), dtype=mx.float32, key=mx.random.key(3480 + i)),
                mx.random.uniform(-1.0, 1.0, (2048, 128), dtype=mx.float32, key=mx.random.key(3490 + i)),
            ),
            ref_mlx=_u4_ref, target_speedup=1.35, min_speedup=1.00,
            baseline_label="mx.compile MLX", continuous_reward=True,
            chain_arg_idx=1, n_buf=4, steps=4, rounds=4,
        ),
    ))

    # Dev 2 (2B): Symmetric group-32 Q4 quantizer + nibble packer
    def _pd2() -> list[dict]:
        g = rng(3502)
        cases = []
        for m, d in [(1, 32), (11, 128), (7, 256)]:
            x_np = g.standard_normal((m, d)).astype(np.float32) * 2.0
            if m >= 7:
                x_np[0, :32] = 0.0
            xr = x_np.reshape(m, d // 32, 32)
            sc = np.maximum(np.max(np.abs(xr), axis=-1) / 7.0, 1e-8).astype(np.float32)
            q = (np.clip(np.rint(xr / sc[:, :, None]), -7.0, 7.0).astype(np.int32) + 8).astype(np.uint8).reshape(m, d)
            pk = (q[:, 0::2] | (q[:, 1::2] << 4)).astype(np.uint8)

            def _chk(got, xr0=x_np, sr=sc):
                gp, gs = got
                if not np.allclose(np.array(gs), sr, rtol=1e-4, atol=1e-4):
                    return False, "scales_mismatch"
                gp_np = np.array(gp)
                lo = (gp_np & 0x0F).astype(np.float32) - 8.0
                hi = ((gp_np >> 4) & 0x0F).astype(np.float32) - 8.0
                deq = np.stack([lo, hi], axis=-1).reshape(xr0.shape) * np.repeat(np.array(gs), 32, axis=1)
                if np.any(np.abs(deq - xr0) > 0.55 * np.repeat(sr, 32, axis=1) + 1e-4):
                    return False, "dequant_err_exceeds_half_step"
                return True, "ok"

            cases.append({"args": (mx.array(x_np),), "expected": (mx.array(pk), mx.array(sc)), "min_parallel_work": m * d, "reduce_dim": 32, "custom_check": _chk})
        return cases

    tasks.append(TaskSpec(
        "dev_perf_q4_sym_pack", "dev", "metal", "perf_quant", "metal_perf_pack_q4_g32",
        metal_prompt(
            "dev_perf_q4_sym_pack", "metal_perf_pack_q4_g32(x: mx.array) -> tuple[mx.array, mx.array]",
            "Quantize float32 `x` `(M, D)` (`D % 32 == 0`) per group of 32 symmetrically to `[-7, 7]` (`scale = max(max(|g|)/7, 1e-8)`, `q = clamp(rint(v/scale), -7, 7) + 8`) and pack nibble pairs into uint8 `(M, D//2)` alongside float32 `scales` `(M, D//32)` in one SIMD Metal kernel (`simd_max` + `simd_shuffle_down`).",
            speed_target=4.00, speed_baseline="naive 1-thread-per-row Metal Q4 pack", continuous_speed=True,
        ),
        _pd2,
        (
            "import mlx.core as mx\n\n"
            "_SRC = '''\n"
            "uint tg_id = threadgroup_position_in_grid.x, lid = thread_position_in_threadgroup.x;\n"
            "uint sg = lid >> 5, lane = lid & 31;\n"
            "uint D = x_shape[1], ng = D >> 5, grp = tg_id * 8 + sg;\n"
            "if (grp >= x_shape[0] * ng) return;\n"
            "uint r = grp / ng, g = grp % ng, base = r * D + (g << 5);\n"
            "float v = x[base + lane]; float amax = simd_max(metal::abs(v));\n"
            "float sc = metal::max(amax / 7.0f, 1e-8f);\n"
            "uint q = (uint)((int)metal::clamp(metal::rint(v / sc), -7.0f, 7.0f) + 8);\n"
            "uint q_hi = simd_shuffle_down(q, 1);\n"
            "if (lane == 0) scales[grp] = sc;\n"
            "if ((lane & 1u) == 0u) packed[r * (D >> 1) + (g << 4) + (lane >> 1)] = (uchar)(q | (q_hi << 4));\n"
            "'''\n"
            "_K = mx.fast.metal_kernel(name='dp_q4pk', input_names=['x'], output_names=['packed', 'scales'], source=_SRC)\n\n"
            "def metal_perf_pack_q4_g32(x: mx.array) -> tuple[mx.array, mx.array]:\n"
            "    xc = mx.contiguous(x); m, d = xc.shape; ng = d // 32; ntg = (m * ng + 7) // 8\n"
            "    p, s = _K(inputs=[xc], grid=(ntg * 256, 1, 1), threadgroup=(256, 1, 1), output_shapes=[(m, d // 2), (m, ng)], output_dtypes=[mx.uint8, mx.float32])\n"
            "    return p, s\n"
        ),
        require_parallel_reduce=True,
        speed_bench=SpeedBenchSpec(
            make_args=lambda i: (mx.random.normal((256, 4096), dtype=mx.float32, key=mx.random.key(3550 + i)),),
            ref_mlx=bl_q4_pack, target_speedup=4.00, min_speedup=1.00,
            baseline_label="naive 1-thread-per-row Metal Q4 pack", continuous_reward=True, compile_ref=False,
            chain_arg_idx=0, n_buf=4, steps=6, rounds=4,
            bench_check=lambda yc, yr, ca: (
                (False, "bench_scales_mismatch")
                if not np.allclose(np.array(yc[1]), np.array(yr[1]), rtol=1e-3, atol=1e-4)
                else (
                    (False, "bench_dequant_err_exceeds_half_step")
                    if np.any(
                        np.abs(
                            np.stack(
                                [
                                    (np.array(yc[0]) & 0x0F).astype(np.float32) - 8.0,
                                    ((np.array(yc[0]) >> 4) & 0x0F).astype(np.float32) - 8.0,
                                ],
                                axis=-1,
                            ).reshape(ca[0].shape)
                            * np.repeat(np.array(yc[1]), 32, axis=1)
                            - np.array(ca[0].astype(mx.float32))
                        )
                        > 0.55 * np.repeat(np.array(yc[1]), 32, axis=1) + 1e-3
                    )
                    else (True, "ok")
                )
            ),
        ),
    ))

    # Dev 3 (2B): Fused dual Q8 gate+up GEMV + SwiGLU
    def _q8_dual_ref(wg, sg, wu, su, x):
        m, k = wg.shape
        g = mx.sum((wg.astype(mx.float32).reshape(m, k // 32, 32) * sg[:, :, None]).reshape(m, k) * x[None, :], axis=1)
        u = mx.sum((wu.astype(mx.float32).reshape(m, k // 32, 32) * su[:, :, None]).reshape(m, k) * x[None, :], axis=1)
        return (g * mx.sigmoid(g)) * u

    def _pd3() -> list[dict]:
        g = rng(3503)
        cases = []
        for m, k in [(1, 32), (13, 128), (9, 256)]:
            w1, w2 = g.integers(-127, 128, (m, k), dtype=np.int8), g.integers(-127, 128, (m, k), dtype=np.int8)
            s1, s2 = g.uniform(0.01, 0.08, (m, k // 32)).astype(np.float32), g.uniform(0.01, 0.08, (m, k // 32)).astype(np.float32)
            x = g.standard_normal((k,)).astype(np.float32) * 0.2
            ref = _np_silu((w1.astype(np.float32) * np.repeat(s1, 32, axis=1)) @ x) * ((w2.astype(np.float32) * np.repeat(s2, 32, axis=1)) @ x)
            cases.append({"args": (mx.array(w1), mx.array(s1), mx.array(w2), mx.array(s2), mx.array(x)), "expected": mx.array(ref.astype(np.float32)), "rtol": 1e-3, "atol": 1e-3, "min_parallel_work": m * k, "reduce_dim": k})
        return cases

    tasks.append(TaskSpec(
        "dev_perf_q8_dual_gemv", "dev", "metal", "perf_quant", "metal_perf_q8_dual_swiglu_gemv",
        metal_prompt(
            "dev_perf_q8_dual_gemv", "metal_perf_q8_dual_swiglu_gemv(wg: mx.array, sg: mx.array, wu: mx.array, su: mx.array, x: mx.array) -> mx.array",
            "Fuse dual int8 group-32 gate+up GEMVs and SwiGLU `silu(Wg @ x) * (Wu @ x)` in one SIMD Metal kernel reading `x` once (`K % 32 == 0`, up to `4096`).",
            speed_target=2.00, speed_baseline="mx.compile dequantize-then-matmul MLX", continuous_speed=True,
        ),
        _pd3,
        (
            "import mlx.core as mx\n\n"
            "_SRC = '''\n"
            "uint row = threadgroup_position_in_grid.x, lid = thread_position_in_threadgroup.x, tgs = threads_per_threadgroup.x;\n"
            "uint K = wg_shape[1], ng = sg_shape[1], sgi = lid >> 5, lane = lid & 31, nsg = tgs >> 5;\n"
            "uint ro = row * K, so = row * ng; float ag = 0.0f, au = 0.0f;\n"
            "for (uint g = sgi; g < ng; g += nsg) {\n"
            "    uint k = (g << 5) + lane; float xv = x[k];\n"
            "    ag += (float)wg[ro + k] * sg[so + g] * xv;\n"
            "    au += (float)wu[ro + k] * su[so + g] * xv;\n"
            "}\n"
            "ag = simd_sum(ag); au = simd_sum(au); threadgroup float mg[8], mu[8];\n"
            "if (lane == 0) { mg[sgi] = ag; mu[sgi] = au; } threadgroup_barrier(mem_flags::mem_threadgroup);\n"
            "if (lid == 0) { float tg = 0.0f, tu = 0.0f; for (uint i = 0; i < nsg; ++i) { tg += mg[i]; tu += mu[i]; } out[row] = (tg / (1.0f + metal::exp(-tg))) * tu; }\n"
            "'''\n"
            "_K = mx.fast.metal_kernel(name='dp_q8du', input_names=['wg', 'sg', 'wu', 'su', 'x'], output_names=['out'], source=_SRC)\n\n"
            "def metal_perf_q8_dual_swiglu_gemv(wg: mx.array, sg: mx.array, wu: mx.array, su: mx.array, x: mx.array) -> mx.array:\n"
            "    ins = [mx.contiguous(a) for a in (wg, sg, wu, su, x)]; m, k = ins[0].shape; tg = min(256, max(32, (k // 32) * 32))\n"
            "    return _K(inputs=ins, grid=(m * tg, 1, 1), threadgroup=(tg, 1, 1), output_shapes=[(m,)], output_dtypes=[mx.float32])[0]\n"
        ),
        require_parallel_reduce=True,
        speed_bench=SpeedBenchSpec(
            make_args=lambda i: (
                mx.random.randint(-127, 128, (1024, 4096), dtype=mx.int8, key=mx.random.key(3560 + i)),
                mx.random.uniform(0.01, 0.05, (1024, 128), dtype=mx.float32, key=mx.random.key(3570 + i)),
                mx.random.randint(-127, 128, (1024, 4096), dtype=mx.int8, key=mx.random.key(3580 + i)),
                mx.random.uniform(0.01, 0.05, (1024, 128), dtype=mx.float32, key=mx.random.key(3590 + i)),
                mx.random.normal((4096,), dtype=mx.float32, key=mx.random.key(3600 + i)) * 0.1,
            ),
            ref_mlx=_q8_dual_ref, target_speedup=2.00, min_speedup=1.00,
            baseline_label="mx.compile dequantize-then-matmul MLX", continuous_reward=True,
            chain_arg_idx=4, n_buf=4, steps=6, rounds=4,
        ),
    ))

    # =========================================================================
    # SUB-FAMILY 2C: Parallel Scans, Stream Compaction, Transpose & Histogram (5 train + 1 dev)
    # =========================================================================

    # 13. Parallel inclusive prefix sum (D <= 512)
    def _p13() -> list[dict]:
        g = rng(3013)
        cases = []
        for m, d in [(1, 7), (11, 137), (7, 512)]:
            x_np = g.standard_normal((m, d)).astype(np.float32) * 0.5
            cases.append({"args": (mx.array(x_np),), "expected": mx.array(np.cumsum(x_np, axis=-1).astype(np.float32)), "rtol": 1e-3, "atol": 1e-3, "min_parallel_work": m * d, "reduce_dim": d})
        return cases

    tasks.append(TaskSpec(
        "tr_perf_par_scan_512", "train", "metal", "perf_scan", "metal_perf_incl_scan_512",
        metal_prompt(
            "tr_perf_par_scan_512", "metal_perf_incl_scan_512(x: mx.array) -> mx.array",
            "Compute row-wise inclusive prefix sum `cumsum(x, axis=-1)` on float32 `(M, D)` (`1 <= D <= 4096`) using parallel `simd_prefix_inclusive_sum` + threadgroup cross-SIMD carry across 256-element chunks.",
            speed_target=2.50, speed_baseline="naive serial-row Metal scan", continuous_speed=True,
        ),
        _p13,
        (
            "import mlx.core as mx\n\n"
            "_SRC = '''\n"
            "uint row = threadgroup_position_in_grid.x, lid = thread_position_in_threadgroup.x;\n"
            "uint D = x_shape[1], base = row * D, sg = lid >> 5, lane = lid & 31;\n"
            "threadgroup float sg_tot[8];\n"
            "float carry = 0.0f;\n"
            "for (uint off = 0; off < D; off += 256) {\n"
            "    uint c = off + lid;\n"
            "    float v = (c < D) ? x[base + c] : 0.0f;\n"
            "    float ps = simd_prefix_inclusive_sum(v);\n"
            "    if (lane == 31) sg_tot[sg] = ps;\n"
            "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
            "    float sg_pre = 0.0f; for (uint i = 0; i < sg; ++i) sg_pre += sg_tot[i];\n"
            "    if (c < D) out[base + c] = carry + sg_pre + ps;\n"
            "    float blk_sum = 0.0f; for (uint i = 0; i < 8; ++i) blk_sum += sg_tot[i];\n"
            "    carry += blk_sum;\n"
            "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
            "}\n"
            "'''\n"
            "_K = mx.fast.metal_kernel(name='tp_isc', input_names=['x'], output_names=['out'], source=_SRC)\n\n"
            "def metal_perf_incl_scan_512(x: mx.array) -> mx.array:\n"
            "    xc = mx.contiguous(x); m, d = xc.shape\n"
            "    return _K(inputs=[xc], grid=(m * 256, 1, 1), threadgroup=(256, 1, 1), output_shapes=[(m, d)], output_dtypes=[mx.float32])[0]\n"
        ),
        require_parallel_reduce=True,
        require_threadgroup_mem=True,
        speed_bench=SpeedBenchSpec(
            make_args=lambda i: (mx.random.normal((128, 2048), dtype=mx.float32, key=mx.random.key(3610 + i)) * 0.2,),
            ref_mlx=bl_incl_scan, target_speedup=2.50, min_speedup=1.00,
            baseline_label="naive serial-row Metal scan", continuous_reward=True, compile_ref=False,
            chain_arg_idx=0, n_buf=4, steps=6, rounds=4,
        ),
    ))

    # 14. Parallel exclusive prefix sum
    def _p14() -> list[dict]:
        g = rng(3014)
        cases = []
        for m, d in [(1, 7), (11, 137), (7, 512)]:
            x_np = g.standard_normal((m, d)).astype(np.float32) * 0.5
            cs = np.cumsum(x_np, axis=-1)
            ref = np.concatenate([np.zeros((m, 1), dtype=np.float32), cs[:, :-1]], axis=-1)
            cases.append({"args": (mx.array(x_np),), "expected": mx.array(ref), "rtol": 1e-3, "atol": 1e-3, "min_parallel_work": m * d, "reduce_dim": d})
        return cases

    tasks.append(TaskSpec(
        "tr_perf_excl_scan_512", "train", "metal", "perf_scan", "metal_perf_excl_scan_512",
        metal_prompt(
            "tr_perf_excl_scan_512", "metal_perf_excl_scan_512(x: mx.array) -> mx.array",
            "Compute row-wise exclusive prefix sum on float32 `(M, D)` (`1 <= D <= 4096`, `out[r, 0] = 0`, `out[r, c] = sum_{j < c} x[r, j]`) using `simd_prefix_exclusive_sum` + threadgroup cross-SIMD carry across 256-element chunks.",
            speed_target=2.00, speed_baseline="naive serial-row Metal scan", continuous_speed=True,
        ),
        _p14,
        (
            "import mlx.core as mx\n\n"
            "_SRC = '''\n"
            "uint row = threadgroup_position_in_grid.x, lid = thread_position_in_threadgroup.x;\n"
            "uint D = x_shape[1], base = row * D, sg = lid >> 5, lane = lid & 31;\n"
            "threadgroup float sg_tot[8];\n"
            "float carry = 0.0f;\n"
            "for (uint off = 0; off < D; off += 256) {\n"
            "    uint c = off + lid;\n"
            "    float v = (c < D) ? x[base + c] : 0.0f;\n"
            "    float pe = simd_prefix_exclusive_sum(v);\n"
            "    if (lane == 31) sg_tot[sg] = pe + v;\n"
            "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
            "    float sg_pre = 0.0f; for (uint i = 0; i < sg; ++i) sg_pre += sg_tot[i];\n"
            "    if (c < D) out[base + c] = carry + sg_pre + pe;\n"
            "    float blk_sum = 0.0f; for (uint i = 0; i < 8; ++i) blk_sum += sg_tot[i];\n"
            "    carry += blk_sum;\n"
            "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
            "}\n"
            "'''\n"
            "_K = mx.fast.metal_kernel(name='tp_esc', input_names=['x'], output_names=['out'], source=_SRC)\n\n"
            "def metal_perf_excl_scan_512(x: mx.array) -> mx.array:\n"
            "    xc = mx.contiguous(x); m, d = xc.shape\n"
            "    return _K(inputs=[xc], grid=(m * 256, 1, 1), threadgroup=(256, 1, 1), output_shapes=[(m, d)], output_dtypes=[mx.float32])[0]\n"
        ),
        require_parallel_reduce=True,
        require_threadgroup_mem=True,
        speed_bench=SpeedBenchSpec(
            make_args=lambda i: (mx.random.normal((128, 2048), dtype=mx.float32, key=mx.random.key(3620 + i)) * 0.2,),
            ref_mlx=bl_excl_scan, target_speedup=2.00, min_speedup=1.00,
            baseline_label="naive serial-row Metal scan", continuous_reward=True, compile_ref=False,
            chain_arg_idx=0, n_buf=4, steps=6, rounds=4,
        ),
    ))

    # 15. Parallel row stream compaction (with trailing zero-fill!)
    def _p15() -> list[dict]:
        g = rng(3015)
        cases = []
        for m, d in [(1, 7), (13, 67), (7, 256)]:
            x_np = g.standard_normal((m, d)).astype(np.float32)
            out_v = np.zeros_like(x_np)
            out_c = np.zeros((m,), dtype=np.int32)
            for r in range(m):
                pos = x_np[r][x_np[r] > 0.0]
                out_c[r] = len(pos)
                out_v[r, : len(pos)] = pos
            cases.append({"args": (mx.array(x_np),), "expected": (mx.array(out_v), mx.array(out_c)), "rtol": 1e-5, "atol": 1e-5, "min_parallel_work": m * d, "reduce_dim": d})
        return cases

    tasks.append(TaskSpec(
        "tr_perf_stream_compact", "train", "metal", "perf_scan", "metal_perf_stream_compact_pos",
        metal_prompt(
            "tr_perf_stream_compact", "metal_perf_stream_compact_pos(x: mx.array) -> tuple[mx.array, mx.array]",
            "Compact strictly positive elements (`x > 0`) per row of float32 `(M, D)` (`1 <= D <= 4096`) preserving left-to-right order, explicitly zero-filling trailing slots past count, and returning `(compacted, counts)` (`(M, D)` float32, `(M,)` int32) using chunked parallel `simd_prefix_exclusive_sum` + threadgroup scan.",
            speed_target=2.80, speed_baseline="naive serial-row Metal compaction", continuous_speed=True,
        ),
        _p15,
        (
            "import mlx.core as mx\n\n"
            "_SRC = '''\n"
            "uint row = threadgroup_position_in_grid.x, lid = thread_position_in_threadgroup.x;\n"
            "uint D = x_shape[1], base = row * D, sg = lid >> 5, lane = lid & 31;\n"
            "threadgroup uint sg_cnt[8];\n"
            "uint carry = 0u;\n"
            "for (uint off = 0; off < D; off += 256) {\n"
            "    uint c = off + lid;\n"
            "    float v = (c < D) ? x[base + c] : 0.0f;\n"
            "    uint keep = (c < D && v > 0.0f) ? 1u : 0u;\n"
            "    uint pos = simd_prefix_exclusive_sum(keep);\n"
            "    if (lane == 31) sg_cnt[sg] = pos + keep;\n"
            "    if (c < D) out_v[base + c] = 0.0f;\n"
            "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
            "    uint pre = 0u; for (uint i = 0; i < sg; ++i) pre += sg_cnt[i];\n"
            "    if (keep) out_v[base + carry + pre + pos] = v;\n"
            "    uint blk = 0u; for (uint i = 0; i < 8; ++i) blk += sg_cnt[i];\n"
            "    carry += blk;\n"
            "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
            "}\n"
            "if (lid == 0) out_c[row] = (int)carry;\n"
            "'''\n"
            "_K = mx.fast.metal_kernel(name='tp_scmp', input_names=['x'], output_names=['out_v', 'out_c'], source=_SRC)\n\n"
            "def metal_perf_stream_compact_pos(x: mx.array) -> tuple[mx.array, mx.array]:\n"
            "    xc = mx.contiguous(x); m, d = xc.shape\n"
            "    ov, oc = _K(inputs=[xc], grid=(m * 256, 1, 1), threadgroup=(256, 1, 1), output_shapes=[(m, d), (m,)], output_dtypes=[mx.float32, mx.int32])\n"
            "    return ov, oc\n"
        ),
        require_parallel_reduce=True,
        require_threadgroup_mem=True,
        speed_bench=SpeedBenchSpec(
            make_args=lambda i: (mx.random.normal((128, 2048), dtype=mx.float32, key=mx.random.key(3630 + i)),),
            ref_mlx=bl_compact, target_speedup=2.80, min_speedup=1.00,
            baseline_label="naive serial-row Metal compaction", continuous_reward=True, compile_ref=False,
            chain_arg_idx=0, n_buf=4, steps=6, rounds=4,
        ),
    ))

    # 16. Parallel Linear Recurrence / Associative Scan (Mamba/SSM/GAE: y[t] = a[t]*y[t-1] + x[t])
    def _p16() -> list[dict]:
        g = rng(3016)
        cases = []
        for m, d in [(1, 7), (11, 137), (7, 512)]:
            a_np = g.uniform(0.6, 0.99, size=(m, d)).astype(np.float32)
            x_np = g.standard_normal((m, d)).astype(np.float32) * 0.2
            ref = np.zeros_like(x_np)
            for r in range(m):
                y = 0.0
                for c in range(d):
                    y = a_np[r, c] * y + x_np[r, c]
                    ref[r, c] = y
            cases.append({"args": (mx.array(a_np), mx.array(x_np)), "expected": mx.array(ref), "rtol": 1e-3, "atol": 1e-3, "min_parallel_work": m * d, "reduce_dim": d})
        return cases

    tasks.append(TaskSpec(
        "tr_perf_linear_recurrence_scan", "train", "metal", "perf_scan", "metal_perf_linear_recurrence",
        metal_prompt(
            "tr_perf_linear_recurrence_scan", "metal_perf_linear_recurrence(a: mx.array, x: mx.array) -> mx.array",
            "Compute row-wise first-order linear recurrence `y[r, 0] = x[r, 0]`, `y[r, c] = a[r, c] * y[r, c - 1] + x[r, c]` on float32 `(M, D)` (`1 <= D <= 4096`) using a parallel associative prefix scan in `threadgroup` shared memory across 256-element chunks.",
            speed_target=2.80, speed_baseline="naive serial-row Metal linear recurrence", continuous_speed=True,
        ),
        _p16,
        (
            "import mlx.core as mx\n\n"
            "_SRC = '''\n"
            "uint row = threadgroup_position_in_grid.x, lid = thread_position_in_threadgroup.x;\n"
            "uint D = x_shape[1], base = row * D;\n"
            "threadgroup float sa[256], sx[256];\n"
            "float carry = 0.0f;\n"
            "for (uint ch = 0; ch < D; ch += 256) {\n"
            "    uint c = ch + lid;\n"
            "    sa[lid] = (c < D) ? a[base + c] : 1.0f;\n"
            "    sx[lid] = (c < D) ? x[base + c] : 0.0f;\n"
            "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
            "    for (uint off = 1; off < 256; off <<= 1) {\n"
            "        float na = sa[lid], nx = sx[lid];\n"
            "        if (lid >= off) { float pa = sa[lid - off], px = sx[lid - off]; nx = na * px + nx; na = na * pa; }\n"
            "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
            "        sa[lid] = na; sx[lid] = nx;\n"
            "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
            "    }\n"
            "    if (c < D) out[base + c] = sa[lid] * carry + sx[lid];\n"
            "    carry = sa[255] * carry + sx[255];\n"
            "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
            "}\n"
            "'''\n"
            "_K = mx.fast.metal_kernel(name='tp_lrec', input_names=['a', 'x'], output_names=['out'], source=_SRC)\n\n"
            "def metal_perf_linear_recurrence(a: mx.array, x: mx.array) -> mx.array:\n"
            "    ac, xc = mx.contiguous(a), mx.contiguous(x); m, d = xc.shape\n"
            "    return _K(inputs=[ac, xc], grid=(m * 256, 1, 1), threadgroup=(256, 1, 1), output_shapes=[(m, d)], output_dtypes=[mx.float32])[0]\n"
        ),
        require_parallel_reduce=True,
        require_threadgroup_mem=True,
        speed_bench=SpeedBenchSpec(
            make_args=lambda i: (
                mx.random.uniform(0.8, 0.99, (128, 2048), dtype=mx.float32, key=mx.random.key(3640 + i)),
                mx.random.normal((128, 2048), dtype=mx.float32, key=mx.random.key(3645 + i)) * 0.1,
            ),
            ref_mlx=bl_lin_rec, target_speedup=2.80, min_speedup=1.00,
            baseline_label="naive serial-row Metal linear recurrence", continuous_reward=True, compile_ref=False,
            chain_arg_idx=1, n_buf=4, steps=6, rounds=4,
        ),
    ))

    # 17. Parallel SIMD MoE Top-2 Softmax Router
    def _p17() -> list[dict]:
        g = rng(3017)
        cases = []
        for m, e in [(1, 8), (13, 67), (9, 256)]:
            x_np = g.standard_normal((m, e)).astype(np.float32)
            idx = np.argsort(-x_np, axis=-1, kind="stable")[:, :2].astype(np.int32)
            vals = np.take_along_axis(x_np, idx, axis=-1).astype(np.float32)
            sh = vals - vals.max(axis=-1, keepdims=True)
            w = (np.exp(sh) / np.exp(sh).sum(axis=-1, keepdims=True)).astype(np.float32)
            cases.append({"args": (mx.array(x_np),), "expected": (mx.array(w), mx.array(idx)), "rtol": 1e-4, "atol": 1e-4, "min_parallel_work": m * e, "reduce_dim": e})
        return cases

    tasks.append(TaskSpec(
        "tr_perf_moe_top2_router", "train", "metal", "perf_scan", "metal_perf_moe_top2_router",
        metal_prompt(
            "tr_perf_moe_top2_router", "metal_perf_moe_top2_router(logits: mx.array) -> tuple[mx.array, mx.array]",
            "Select the top-2 experts per token row of float32 `logits` `(M, E)` (`E >= 2`, breaking ties toward smaller index) and apply 2-way softmax to the top-2 logits, returning `(weights, indices)` (`(M, 2)` float32, `(M, 2)` int32) in one SIMD-parallel Metal kernel.",
            speed_target=3.00, speed_baseline="naive serial-row Metal MoE top-2", continuous_speed=True,
        ),
        _p17,
        (
            "import mlx.core as mx\n\n"
            "_SRC = '''\n"
            "uint row = threadgroup_position_in_grid.x, lane = thread_position_in_threadgroup.x;\n"
            "uint E = x_shape[1], base = row * E;\n"
            "float b0 = -INFINITY, b1 = -INFINITY; int i0 = -1, i1 = -1;\n"
            "for (uint c = lane; c < E; c += 32) {\n"
            "    float v = x[base + c]; int id = (int)c;\n"
            "    if (v > b0 || (v == b0 && (i0 < 0 || id < i0))) { b1 = b0; i1 = i0; b0 = v; i0 = id; }\n"
            "    else if (v > b1 || (v == b1 && (i1 < 0 || id < i1))) { b1 = v; i1 = id; }\n"
            "}\n"
            "float g0 = simd_max(b0);\n"
            "uint m0 = simd_min((b0 == g0 && i0 >= 0) ? (uint)i0 : 0xFFFFFFFFu);\n"
            "float c1 = (b0 == g0 && (uint)i0 == m0) ? b1 : b0;\n"
            "int ci1 = (b0 == g0 && (uint)i0 == m0) ? i1 : i0;\n"
            "float g1 = simd_max(c1);\n"
            "uint m1 = simd_min((c1 == g1 && ci1 >= 0) ? (uint)ci1 : 0xFFFFFFFFu);\n"
            "if (lane == 0) {\n"
            "    float mxv = metal::max(g0, g1);\n"
            "    float e0 = metal::exp(g0 - mxv), e1 = metal::exp(g1 - mxv), inv = 1.0f / (e0 + e1);\n"
            "    ow[row * 2] = e0 * inv; ow[row * 2 + 1] = e1 * inv;\n"
            "    oi[row * 2] = (int)m0; oi[row * 2 + 1] = (int)m1;\n"
            "}\n"
            "'''\n"
            "_K = mx.fast.metal_kernel(name='tp_m2r', input_names=['x'], output_names=['ow', 'oi'], source=_SRC)\n\n"
            "def metal_perf_moe_top2_router(logits: mx.array) -> tuple[mx.array, mx.array]:\n"
            "    xc = mx.contiguous(logits); m = xc.shape[0]\n"
            "    ow, oi = _K(inputs=[xc], grid=(m * 32, 1, 1), threadgroup=(32, 1, 1), output_shapes=[(m, 2), (m, 2)], output_dtypes=[mx.float32, mx.int32])\n"
            "    return ow, oi\n"
        ),
        require_parallel_reduce=True,
        speed_bench=SpeedBenchSpec(
            make_args=lambda i: (mx.random.normal((256, 4096), dtype=mx.float32, key=mx.random.key(3650 + i)),),
            ref_mlx=bl_moe_top2, target_speedup=3.00, min_speedup=1.00,
            baseline_label="naive serial-row Metal MoE top-2", continuous_reward=True, compile_ref=False,
            chain_arg_idx=0, n_buf=4, steps=6, rounds=4,
        ),
    ))

    # Dev 4 (2C): Segmented exclusive scan
    def _pd4() -> list[dict]:
        g = rng(3504)
        cases = []
        for m, d in [(1, 7), (11, 67), (7, 512)]:
            x_np = g.standard_normal((m, d)).astype(np.float32) * 0.5
            fl_np = (g.random((m, d)) < 0.15).astype(np.int32)
            fl_np[:, 0] = 1
            ref = np.zeros_like(x_np)
            for r in range(m):
                s = 0.0
                for c in range(d):
                    if fl_np[r, c]:
                        s = 0.0
                    ref[r, c] = s
                    s += x_np[r, c]
            cases.append({"args": (mx.array(x_np), mx.array(fl_np)), "expected": mx.array(ref), "rtol": 1e-3, "atol": 1e-3, "min_parallel_work": m * d, "reduce_dim": d})
        return cases

    tasks.append(TaskSpec(
        "dev_perf_seg_excl_scan", "dev", "metal", "perf_scan", "metal_perf_seg_excl_scan",
        metal_prompt(
            "dev_perf_seg_excl_scan", "metal_perf_seg_excl_scan(x: mx.array, flags: mx.array) -> mx.array",
            "Compute row-wise segmented exclusive prefix sum on float32 `x` `(M, D)` (`1 <= D <= 4096`) with int32 segment-head `flags` (`flags != 0` resets sum to 0) using parallel shared-memory Hillis-Steele / Blelloch scan across 256-element chunks.",
            speed_target=2.00, speed_baseline="naive serial-row Metal segmented scan", continuous_speed=True,
        ),
        _pd4,
        (
            "import mlx.core as mx\n\n"
            "_SRC = '''\n"
            "uint row = threadgroup_position_in_grid.x, lid = thread_position_in_threadgroup.x;\n"
            "uint D = x_shape[1], base = row * D;\n"
            "threadgroup float sv[256]; threadgroup uint sf[256];\n"
            "float carry = 0.0f;\n"
            "for (uint ch = 0; ch < D; ch += 256) {\n"
            "    uint c = ch + lid;\n"
            "    uint f = (c < D && flags[base + c] != 0) ? 1u : 0u;\n"
            "    float v = (c < D) ? x[base + c] : 0.0f;\n"
            "    sv[lid] = v; sf[lid] = f;\n"
            "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
            "    for (uint off = 1; off < 256; off <<= 1) {\n"
            "        float nv = sv[lid]; uint nf = sf[lid];\n"
            "        if (lid >= off && nf == 0u) { nv += sv[lid - off]; nf = sf[lid - off]; }\n"
            "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
            "        sv[lid] = nv; sf[lid] = nf;\n"
            "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
            "    }\n"
            "    if (c < D) {\n"
            "        float inc = sv[lid] + ((sf[lid] == 0u) ? carry : 0.0f);\n"
            "        out[base + c] = (f != 0u) ? 0.0f : (inc - v);\n"
            "    }\n"
            "    carry = sv[255] + ((sf[255] == 0u) ? carry : 0.0f);\n"
            "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
            "}\n"
            "'''\n"
            "_K = mx.fast.metal_kernel(name='dp_sesc', input_names=['x', 'flags'], output_names=['out'], source=_SRC)\n\n"
            "def metal_perf_seg_excl_scan(x: mx.array, flags: mx.array) -> mx.array:\n"
            "    xc, fc = mx.contiguous(x), mx.contiguous(flags); m, d = xc.shape\n"
            "    return _K(inputs=[xc, fc], grid=(m * 256, 1, 1), threadgroup=(256, 1, 1), output_shapes=[(m, d)], output_dtypes=[mx.float32])[0]\n"
        ),
        require_parallel_reduce=True,
        require_threadgroup_mem=True,
        speed_bench=SpeedBenchSpec(
            make_args=lambda i: (
                mx.random.normal((256, 1024), dtype=mx.float32, key=mx.random.key(3660 + i)) * 0.2,
                (mx.random.uniform(0.0, 1.0, (256, 1024), key=mx.random.key(3670 + i)) < 0.15).astype(mx.int32),
            ),
            ref_mlx=bl_seg_escan, target_speedup=2.00, min_speedup=1.00,
            baseline_label="naive serial-row Metal segmented scan", continuous_reward=True, compile_ref=False,
            chain_arg_idx=0, n_buf=4, steps=6, rounds=4,
        ),
    ))

    # =========================================================================
    # SUB-FAMILY 2D: Shared-Memory Halo Stencils & Vectorized float4 Reductions (5 train + 1 dev)
    # =========================================================================

    # 18. 5x5 Shared-Memory Halo Conv2D vs native mx.conv2d
    def _blur5_ref(x, w):
        return mx.conv2d(x[None, :, :, None], w[None, :, :, None], padding=2)[0, :, :, 0]

    def _p18() -> list[dict]:
        g = rng(3018)
        cases = []
        for h, w_sz in [(5, 5), (19, 23), (37, 29)]:
            x_np = g.standard_normal((h, w_sz)).astype(np.float32)
            k_np = g.standard_normal((5, 5)).astype(np.float32) * 0.1
            xp = np.pad(x_np, ((2, 2), (2, 2)))
            ref = sum(xp[dr : dr + h, dc : dc + w_sz] * k_np[dr, dc] for dr in range(5) for dc in range(5))
            cases.append({"args": (mx.array(x_np), mx.array(k_np)), "expected": mx.array(ref.astype(np.float32)), "rtol": 1e-4, "atol": 1e-4, "min_parallel_work": h * w_sz})
        return cases

    tasks.append(TaskSpec(
        "tr_perf_halo_blur_5x5", "train", "metal", "perf_stencil", "metal_perf_halo_conv5x5",
        metal_prompt(
            "tr_perf_halo_blur_5x5", "metal_perf_halo_conv5x5(x: mx.array, weight: mx.array) -> mx.array",
            "Implement zero-padded same-size 5x5 2D convolution on float32 `(H, W)` with `weight` `(5, 5)` using a 16x16 threadgroup loading a 20x20 `threadgroup` shared-memory halo tile.",
            speed_target=2.50, speed_baseline="native mx.conv2d", continuous_speed=True,
        ),
        _p18,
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
            "    float acc = 0.0f;\n"
            "    for (int dr = 0; dr < 5; ++dr) for (int dc = 0; dc < 5; ++dc) acc += tile[ty + dr][tx + dc] * w[dr * 5 + dc];\n"
            "    out[gy * W + gx] = acc;\n"
            "}\n"
            "'''\n"
            "_K = mx.fast.metal_kernel(name='tp_b5', input_names=['x', 'w'], output_names=['out'], source=_SRC)\n\n"
            "def metal_perf_halo_conv5x5(x: mx.array, weight: mx.array) -> mx.array:\n"
            "    xc, wc = mx.contiguous(x), mx.contiguous(weight); h, w = xc.shape\n"
            "    return _K(inputs=[xc, wc], grid=(((w + 15) // 16) * 16, ((h + 15) // 16) * 16, 1), threadgroup=(16, 16, 1), output_shapes=[(h, w)], output_dtypes=[mx.float32])[0]\n"
        ),
        require_threadgroup_mem=True,
        speed_bench=SpeedBenchSpec(
            make_args=lambda i: (
                mx.random.normal((1024, 1024), dtype=mx.float32, key=mx.random.key(3680 + i)),
                mx.random.normal((5, 5), dtype=mx.float32, key=mx.random.key(3690 + i)) * 0.04,
            ),
            ref_mlx=_blur5_ref, target_speedup=2.50, min_speedup=1.00,
            baseline_label="native mx.conv2d", continuous_reward=True,
            chain_arg_idx=1, n_buf=4, steps=8, rounds=4,
        ),
    ))

    # 19. 3x3 Shared-Memory Halo Conv2D + ReLU vs native mx.conv2d
    def _conv3_relu_ref(x, w):
        return mx.maximum(mx.conv2d(x[None, :, :, None], w[None, :, :, None], padding=1)[0, :, :, 0], 0.0)

    def _p19() -> list[dict]:
        g = rng(3019)
        cases = []
        for h, w_sz in [(3, 3), (19, 23), (37, 29)]:
            x_np = g.standard_normal((h, w_sz)).astype(np.float32)
            k_np = g.standard_normal((3, 3)).astype(np.float32) * 0.2
            xp = np.pad(x_np, ((1, 1), (1, 1)))
            ref = np.maximum(sum(xp[dr : dr + h, dc : dc + w_sz] * k_np[dr, dc] for dr in range(3) for dc in range(3)), 0.0)
            cases.append({"args": (mx.array(x_np), mx.array(k_np)), "expected": mx.array(ref.astype(np.float32)), "rtol": 1e-4, "atol": 1e-4, "min_parallel_work": h * w_sz})
        return cases

    tasks.append(TaskSpec(
        "tr_perf_halo_laplacian_3x3", "train", "metal", "perf_stencil", "metal_perf_halo_conv3x3_relu",
        metal_prompt(
            "tr_perf_halo_laplacian_3x3", "metal_perf_halo_conv3x3_relu(x: mx.array, weight: mx.array) -> mx.array",
            "Fuse zero-padded same-size 3x3 2D convolution + ReLU on float32 `(H, W)` with `weight` `(3, 3)` using a 16x16 threadgroup loading an 18x18 `threadgroup` shared-memory halo tile.",
            speed_target=2.00, speed_baseline="native mx.conv2d + ReLU", continuous_speed=True,
        ),
        _p19,
        (
            "import mlx.core as mx\n\n"
            "_SRC = '''\n"
            "uint tx = thread_position_in_threadgroup.x, ty = thread_position_in_threadgroup.y;\n"
            "uint gx = threadgroup_position_in_grid.x * 16 + tx, gy = threadgroup_position_in_grid.y * 16 + ty;\n"
            "int H = (int)x_shape[0], W = (int)x_shape[1];\n"
            "threadgroup float tile[18][18]; uint lid = ty * 16 + tx;\n"
            "for (uint idx = lid; idx < 324; idx += 256) {\n"
            "    uint lr = idx / 18, lc = idx % 18;\n"
            "    int sr = (int)(threadgroup_position_in_grid.y * 16) + (int)lr - 1;\n"
            "    int sc = (int)(threadgroup_position_in_grid.x * 16) + (int)lc - 1;\n"
            "    tile[lr][lc] = (sr >= 0 && sr < H && sc >= 0 && sc < W) ? x[sr * W + sc] : 0.0f;\n"
            "}\n"
            "threadgroup_barrier(mem_flags::mem_threadgroup);\n"
            "if ((int)gy < H && (int)gx < W) {\n"
            "    float acc = 0.0f;\n"
            "    for (int dr = 0; dr < 3; ++dr) for (int dc = 0; dc < 3; ++dc) acc += tile[ty + dr][tx + dc] * w[dr * 3 + dc];\n"
            "    out[gy * W + gx] = metal::max(acc, 0.0f);\n"
            "}\n"
            "'''\n"
            "_K = mx.fast.metal_kernel(name='tp_c3r', input_names=['x', 'w'], output_names=['out'], source=_SRC)\n\n"
            "def metal_perf_halo_conv3x3_relu(x: mx.array, weight: mx.array) -> mx.array:\n"
            "    xc, wc = mx.contiguous(x), mx.contiguous(weight); h, w = xc.shape\n"
            "    return _K(inputs=[xc, wc], grid=(((w + 15) // 16) * 16, ((h + 15) // 16) * 16, 1), threadgroup=(16, 16, 1), output_shapes=[(h, w)], output_dtypes=[mx.float32])[0]\n"
        ),
        require_threadgroup_mem=True,
        speed_bench=SpeedBenchSpec(
            make_args=lambda i: (
                mx.random.normal((1024, 1024), dtype=mx.float32, key=mx.random.key(3700 + i)),
                mx.random.normal((3, 3), dtype=mx.float32, key=mx.random.key(3710 + i)) * 0.1,
            ),
            ref_mlx=_conv3_relu_ref, target_speedup=2.00, min_speedup=1.00,
            baseline_label="native mx.conv2d + ReLU", continuous_reward=True,
            chain_arg_idx=1, n_buf=4, steps=8, rounds=4,
        ),
    ))

    # 20. float4 vectorized row RMSNorm
    def _p20() -> list[dict]:
        g = rng(3020)
        cases = []
        for m, d in [(1, 7), (13, 137), (7, 512)]:
            x = mx.array(g.standard_normal((m, d)).astype(np.float32))
            w = mx.array(g.uniform(0.5, 1.5, size=(d,)).astype(np.float32))
            cases.append({"args": (x, w, 1e-6), "expected": mx.fast.rms_norm(x, w, 1e-6), "rtol": 1e-4, "atol": 1e-4, "min_parallel_work": m * d, "reduce_dim": d})
        return cases

    tasks.append(TaskSpec(
        "tr_perf_rmsnorm_f4", "train", "metal", "perf_stencil", "metal_perf_rmsnorm_f4",
        metal_prompt(
            "tr_perf_rmsnorm_f4", "metal_perf_rmsnorm_f4(x: mx.array, weight: mx.array, eps: float = 1e-6) -> mx.array",
            "Compute row-wise RMSNorm `x * rsqrt(mean(x^2) + eps) * weight` on float32 `(M, D)` using parallel SIMD/threadgroup reduction and coalesced memory access.",
            speed_target=5.00, speed_baseline="naive serial-row Metal RMSNorm", continuous_speed=True,
        ),
        _p20,
        (
            "import mlx.core as mx\n\n"
            "_SRC = '''\n"
            "uint row = threadgroup_position_in_grid.x, lid = thread_position_in_threadgroup.x, tgs = threads_per_threadgroup.x;\n"
            "uint D = x_shape[1], base = row * D; float acc = 0.0f;\n"
            "for (uint c = lid; c < D; c += tgs) { float v = x[base + c]; acc += v * v; }\n"
            "acc = simd_sum(acc); threadgroup float sm[8]; uint sg = lid >> 5, lane = lid & 31, nsg = (tgs + 31) >> 5;\n"
            "if (lane == 0) sm[sg] = acc; threadgroup_barrier(mem_flags::mem_threadgroup);\n"
            "float tot = 0.0f; for (uint i = 0; i < nsg; ++i) tot += sm[i];\n"
            "float inv = metal::rsqrt(tot / (float)D + cfg[0]);\n"
            "for (uint c = lid; c < D; c += tgs) out[base + c] = x[base + c] * inv * w[c];\n"
            "'''\n"
            "_K = mx.fast.metal_kernel(name='tp_rmsf4', input_names=['x', 'w', 'cfg'], output_names=['out'], source=_SRC)\n\n"
            "def metal_perf_rmsnorm_f4(x: mx.array, weight: mx.array, eps: float = 1e-6) -> mx.array:\n"
            "    xc, wc = mx.contiguous(x), mx.contiguous(weight); m, d = xc.shape\n"
            "    tg = min(256, max(32, ((d + 31) // 32) * 32))\n"
            "    return _K(inputs=[xc, wc, mx.array([float(eps)], dtype=mx.float32)], grid=(m * tg, 1, 1), threadgroup=(tg, 1, 1), output_shapes=[(m, d)], output_dtypes=[mx.float32])[0]\n"
        ),
        require_parallel_reduce=True,
        speed_bench=SpeedBenchSpec(
            make_args=lambda i: (
                mx.random.normal((256, 4096), dtype=mx.float32, key=mx.random.key(3720 + i)),
                mx.random.uniform(0.5, 1.5, (4096,), dtype=mx.float32, key=mx.random.key(3730 + i)),
                1e-6,
            ),
            ref_mlx=bl_rmsnorm, target_speedup=5.00, min_speedup=1.00,
            baseline_label="naive serial-row Metal RMSNorm", continuous_reward=True, compile_ref=False,
            chain_arg_idx=0, n_buf=4, steps=6, rounds=4,
        ),
    ))

    # 21. Parallel vectorized row Softmax
    def _p21() -> list[dict]:
        g = rng(3021)
        cases = []
        for m, d in [(1, 7), (13, 137), (7, 512)]:
            x = mx.array((g.standard_normal((m, d)) * 2.0 + 40.0).astype(np.float32))
            cases.append({"args": (x,), "expected": mx.softmax(x, axis=-1), "rtol": 1e-4, "atol": 1e-4, "min_parallel_work": m * d, "reduce_dim": d})
        return cases

    tasks.append(TaskSpec(
        "tr_perf_softmax_f4", "train", "metal", "perf_stencil", "metal_perf_softmax_f4",
        metal_prompt(
            "tr_perf_softmax_f4", "metal_perf_softmax_f4(x: mx.array) -> mx.array",
            "Compute numerically stable row-wise `softmax(x, axis=-1)` on float32 `(M, D)` using parallel SIMD/threadgroup reductions and coalesced memory loads/stores.",
            speed_target=5.00, speed_baseline="naive serial-row Metal softmax", continuous_speed=True,
        ),
        _p21,
        (
            "import mlx.core as mx\n\n"
            "_SRC = '''\n"
            "uint row = threadgroup_position_in_grid.x, lid = thread_position_in_threadgroup.x, tgs = threads_per_threadgroup.x;\n"
            "uint D = x_shape[1], base = row * D; float lm = -INFINITY;\n"
            "for (uint c = lid; c < D; c += tgs) lm = metal::max(lm, x[base + c]);\n"
            "lm = simd_max(lm); threadgroup float sm[8]; uint sg = lid >> 5, lane = lid & 31, nsg = (tgs + 31) >> 5;\n"
            "if (lane == 0) sm[sg] = lm; threadgroup_barrier(mem_flags::mem_threadgroup);\n"
            "float gm = -INFINITY; for (uint i = 0; i < nsg; ++i) gm = metal::max(gm, sm[i]);\n"
            "threadgroup_barrier(mem_flags::mem_threadgroup);\n"
            "float ls = 0.0f;\n"
            "for (uint c = lid; c < D; c += tgs) ls += metal::exp(x[base + c] - gm);\n"
            "ls = simd_sum(ls); if (lane == 0) sm[sg] = ls; threadgroup_barrier(mem_flags::mem_threadgroup);\n"
            "float gs = 0.0f; for (uint i = 0; i < nsg; ++i) gs += sm[i]; float inv = 1.0f / gs;\n"
            "for (uint c = lid; c < D; c += tgs) out[base + c] = metal::exp(x[base + c] - gm) * inv;\n"
            "'''\n"
            "_K = mx.fast.metal_kernel(name='tp_smf4', input_names=['x'], output_names=['out'], source=_SRC)\n\n"
            "def metal_perf_softmax_f4(x: mx.array) -> mx.array:\n"
            "    xc = mx.contiguous(x); m, d = xc.shape\n"
            "    tg = min(256, max(32, ((d + 31) // 32) * 32))\n"
            "    return _K(inputs=[xc], grid=(m * tg, 1, 1), threadgroup=(tg, 1, 1), output_shapes=[(m, d)], output_dtypes=[mx.float32])[0]\n"
        ),
        require_parallel_reduce=True,
        speed_bench=SpeedBenchSpec(
            make_args=lambda i: (mx.random.normal((256, 4096), dtype=mx.float32, key=mx.random.key(3740 + i)),),
            ref_mlx=bl_softmax, target_speedup=5.00, min_speedup=1.00,
            baseline_label="naive serial-row Metal softmax", continuous_reward=True, compile_ref=False,
            chain_arg_idx=0, n_buf=4, steps=6, rounds=4,
        ),
    ))

    # 22. Vectorized GQA FlashDecode
    def _p22() -> list[dict]:
        g = rng(3022)
        cases = []
        for b, hq, hk, s, d in [(1, 4, 2, 17, 32), (2, 8, 2, 65, 64)]:
            q = g.standard_normal((b, hq, d)).astype(np.float32)
            k = g.standard_normal((b, hk, s, d)).astype(np.float32)
            v = g.standard_normal((b, hk, s, d)).astype(np.float32)
            sc = 1.0 / math.sqrt(d)
            rep = hq // hk
            ke, ve = np.repeat(k, rep, axis=1), np.repeat(v, rep, axis=1)
            scores = np.einsum("bhd,bhsd->bhs", q, ke) * sc
            sh = scores - scores.max(axis=-1, keepdims=True)
            p = np.exp(sh) / np.exp(sh).sum(axis=-1, keepdims=True)
            ref = np.einsum("bhs,bhsd->bhd", p, ve).astype(np.float32)
            cases.append({"args": (mx.array(q), mx.array(k), mx.array(v), sc), "expected": mx.array(ref), "rtol": 1e-3, "atol": 1e-3, "min_parallel_work": b * hq * d, "reduce_dim": s})
        return cases

    tasks.append(TaskSpec(
        "tr_perf_flash_decode_f4", "train", "metal", "perf_stencil", "metal_perf_gqa_flash_decode",
        metal_prompt(
            "tr_perf_flash_decode_f4", "metal_perf_gqa_flash_decode(q: mx.array, k: mx.array, v: mx.array, scale: float) -> mx.array",
            "Implement parallel GQA FlashDecode on float32 `q` `(B, Hq, D)`, `k` `(B, Hk, S, D)`, `v` `(B, Hk, S, D)` (`Hq % Hk == 0`, `D <= 128`) using online softmax across threadgroup/SIMD workers.",
            speed_target=5.00, speed_baseline="naive 1-thread-per-head Metal FlashDecode", continuous_speed=True,
        ),
        _p22,
        (
            "import mlx.core as mx\n\n"
            "_SRC = '''\n"
            "uint bh = threadgroup_position_in_grid.x, lid = thread_position_in_threadgroup.x;\n"
            "uint Hq = q_shape[1], D = q_shape[2], Hk = k_shape[1], S = k_shape[2];\n"
            "uint b = bh / Hq, qh = bh % Hq, kh = qh / (Hq / Hk);\n"
            "uint qo = bh * D, kvo = (b * Hk + kh) * S * D; float sc = cfg[0];\n"
            "threadgroup float qs[128]; threadgroup float acc_s[8][128]; threadgroup float ms[8], ls[8];\n"
            "if (lid < D) qs[lid] = q[qo + lid];\n"
            "threadgroup_barrier(mem_flags::mem_threadgroup);\n"
            "uint sg = lid >> 5, lane = lid & 31;\n"
            "float m = -INFINITY, l = 0.0f;\n"
            "float o[4] = {0.0f, 0.0f, 0.0f, 0.0f};\n"
            "for (uint t = sg; t < S; t += 4) {\n"
            "    uint off = kvo + t * D; float dot = 0.0f;\n"
            "    for (uint d = lane; d < D; d += 32) dot += qs[d] * k[off + d];\n"
            "    dot = simd_sum(dot) * sc;\n"
            "    float nm = metal::max(m, dot), alpha = metal::exp(m - nm), beta = metal::exp(dot - nm);\n"
            "    for (uint i = 0; i < 4; ++i) { uint d = lane + i * 32; if (d < D) o[i] = o[i] * alpha + beta * v[off + d]; }\n"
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
            "_K = mx.fast.metal_kernel(name='tp_fdec', input_names=['q', 'k', 'v', 'cfg'], output_names=['out'], source=_SRC)\n\n"
            "def metal_perf_gqa_flash_decode(q: mx.array, k: mx.array, v: mx.array, scale: float) -> mx.array:\n"
            "    qc, kc, vc = mx.contiguous(q), mx.contiguous(k), mx.contiguous(v); b, hq, d = qc.shape\n"
            "    return _K(inputs=[qc, kc, vc, mx.array([float(scale)], dtype=mx.float32)], grid=(b * hq * 128, 1, 1), threadgroup=(128, 1, 1), output_shapes=[(b, hq, d)], output_dtypes=[mx.float32])[0]\n"
        ),
        require_parallel_reduce=True,
        require_threadgroup_mem=True,
        speed_bench=SpeedBenchSpec(
            make_args=lambda i: (
                mx.random.normal((4, 32, 64), dtype=mx.float32, key=mx.random.key(3750 + i)),
                mx.random.normal((4, 4, 1024, 64), dtype=mx.float32, key=mx.random.key(3760 + i)) * 0.2,
                mx.random.normal((4, 4, 1024, 64), dtype=mx.float32, key=mx.random.key(3770 + i)) * 0.2,
                0.125,
            ),
            ref_mlx=bl_flash_decode, target_speedup=5.00, min_speedup=1.00,
            baseline_label="naive 1-thread-per-head Metal FlashDecode", continuous_reward=True, compile_ref=False,
            chain_arg_idx=0, n_buf=3, steps=4, rounds=4,
        ),
    ))

    # Dev 5 (2D): 7x7 Shared-Memory Halo Conv2D vs native mx.conv2d
    def _blur7_ref(x, w):
        return mx.conv2d(x[None, :, :, None], w[None, :, :, None], padding=3)[0, :, :, 0]

    def _pd5() -> list[dict]:
        g = rng(3505)
        cases = []
        for h, w_sz in [(7, 7), (19, 23), (37, 29)]:
            x_np = g.standard_normal((h, w_sz)).astype(np.float32)
            k_np = g.standard_normal((7, 7)).astype(np.float32) * 0.05
            xp = np.pad(x_np, ((3, 3), (3, 3)))
            ref = sum(xp[dr : dr + h, dc : dc + w_sz] * k_np[dr, dc] for dr in range(7) for dc in range(7))
            cases.append({"args": (mx.array(x_np), mx.array(k_np)), "expected": mx.array(ref.astype(np.float32)), "rtol": 1e-4, "atol": 1e-4, "min_parallel_work": h * w_sz})
        return cases

    tasks.append(TaskSpec(
        "dev_perf_halo_conv_7x7", "dev", "metal", "perf_stencil", "metal_perf_halo_conv7x7",
        metal_prompt(
            "dev_perf_halo_conv_7x7", "metal_perf_halo_conv7x7(x: mx.array, weight: mx.array) -> mx.array",
            "Implement zero-padded same-size 7x7 2D convolution on float32 `(H, W)` with `weight` `(7, 7)` using a 16x16 threadgroup loading a 22x22 `threadgroup` shared-memory halo tile.",
            speed_target=2.50, speed_baseline="native mx.conv2d", continuous_speed=True,
        ),
        _pd5,
        (
            "import mlx.core as mx\n\n"
            "_SRC = '''\n"
            "uint tx = thread_position_in_threadgroup.x, ty = thread_position_in_threadgroup.y;\n"
            "uint gx = threadgroup_position_in_grid.x * 16 + tx, gy = threadgroup_position_in_grid.y * 16 + ty;\n"
            "int H = (int)x_shape[0], W = (int)x_shape[1];\n"
            "threadgroup float tile[22][22]; uint lid = ty * 16 + tx;\n"
            "for (uint idx = lid; idx < 484; idx += 256) {\n"
            "    uint lr = idx / 22, lc = idx % 22;\n"
            "    int sr = (int)(threadgroup_position_in_grid.y * 16) + (int)lr - 3;\n"
            "    int sc = (int)(threadgroup_position_in_grid.x * 16) + (int)lc - 3;\n"
            "    tile[lr][lc] = (sr >= 0 && sr < H && sc >= 0 && sc < W) ? x[sr * W + sc] : 0.0f;\n"
            "}\n"
            "threadgroup_barrier(mem_flags::mem_threadgroup);\n"
            "if ((int)gy < H && (int)gx < W) {\n"
            "    float acc = 0.0f;\n"
            "    for (int dr = 0; dr < 7; ++dr) for (int dc = 0; dc < 7; ++dc) acc += tile[ty + dr][tx + dc] * w[dr * 7 + dc];\n"
            "    out[gy * W + gx] = acc;\n"
            "}\n"
            "'''\n"
            "_K = mx.fast.metal_kernel(name='dp_b7', input_names=['x', 'w'], output_names=['out'], source=_SRC)\n\n"
            "def metal_perf_halo_conv7x7(x: mx.array, weight: mx.array) -> mx.array:\n"
            "    xc, wc = mx.contiguous(x), mx.contiguous(weight); h, w = xc.shape\n"
            "    return _K(inputs=[xc, wc], grid=(((w + 15) // 16) * 16, ((h + 15) // 16) * 16, 1), threadgroup=(16, 16, 1), output_shapes=[(h, w)], output_dtypes=[mx.float32])[0]\n"
        ),
        require_threadgroup_mem=True,
        speed_bench=SpeedBenchSpec(
            make_args=lambda i: (
                mx.random.normal((1024, 1024), dtype=mx.float32, key=mx.random.key(3780 + i)),
                mx.random.normal((7, 7), dtype=mx.float32, key=mx.random.key(3790 + i)) * 0.02,
            ),
            ref_mlx=_blur7_ref, target_speedup=2.50, min_speedup=1.00,
            baseline_label="native mx.conv2d", continuous_reward=True,
            chain_arg_idx=1, n_buf=4, steps=8, rounds=4,
        ),
    ))

    return tasks
