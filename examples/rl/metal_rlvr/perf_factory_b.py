"""Compositional Pillar 2 factory (Part B): 66 kq-inspired Scan/FWHT/Sparse + Stencil/Conv1D/Attention tasks.

Combined with Part A (72 tasks) and tasks_perf_train.py (22 train tasks), yields 160 unique
Pillar 2 continuous-speedup training tasks cleanly split into 70 sft_train + 90 rl_train.
Strictly disjoint from locked dev (10) and test_ood (36).
"""

from __future__ import annotations

import math
from typing import Any

import mlx.core as mx
import numpy as np

from .perf_baselines import lazy_metal_kernel
from .prompts import SpeedBenchSpec, TaskSpec, metal_prompt, rng


def _get_bl(name: str, ins: list[str], outs: list[str], src: str) -> Any:
    return lazy_metal_kernel(name=name, input_names=ins, output_names=outs, source=src)


def _np_silu(x: np.ndarray) -> np.ndarray:
    return (x / (1.0 + np.exp(-np.clip(x, -60.0, 60.0)))).astype(np.float32)


def _np_gelu(x: np.ndarray) -> np.ndarray:
    k = math.sqrt(2.0 / math.pi)
    return (0.5 * x * (1.0 + np.tanh(k * (x + 0.044715 * x * x * x)))).astype(np.float32)


# =============================================================================
# C. Scans, Recurrences, FWHT (kq_hadamard), Compaction, Routers & Sparse (32 tasks)
# =============================================================================

def _build_scan_op(
    tid: str, split: str, fn_name: str, kname: str, mode: str, seed: int, target_speedup: float = 2.5
) -> TaskSpec:
    # modes: "incl_max", "incl_min", "suffix_sum", "discounted_ret", "gated_ema", "seg_incl_sum", "seg_max", "weighted_cumsum"
    if mode in ("incl_max", "incl_min", "suffix_sum"):
        def _mk() -> list[dict[str, Any]]:
            g = rng(seed)
            cs = []
            for m, d in [(1, 7), (11, 137), (7, 512)]:
                x = g.standard_normal((m, d)).astype(np.float32) * 0.5
                if mode == "incl_max":
                    y = np.maximum.accumulate(x, axis=-1)
                elif mode == "incl_min":
                    y = np.minimum.accumulate(x, axis=-1)
                else:
                    y = np.cumsum(x[:, ::-1], axis=-1)[:, ::-1]
                cs.append({"args": (mx.array(x),), "expected": mx.array(y.astype(np.float32)), "rtol": 1e-3, "atol": 1e-3, "min_parallel_work": m * d, "reduce_dim": d})
            return cs

        if mode == "suffix_sum":
            bl_k = _get_bl(
                f"bl_{kname}", ["x"], ["out"],
                "uint row = thread_position_in_grid.x; uint M = x_shape[0], D = x_shape[1]; if (row >= M) return;\n"
                "uint base = row * D; float s = 0.0f; for (int c = (int)D - 1; c >= 0; --c) { s += x[base + (uint)c]; out[base + (uint)c] = s; }\n",
            )
            src = (
                "uint row = threadgroup_position_in_grid.x, lid = thread_position_in_threadgroup.x;\n"
                "uint D = x_shape[1], base = row * D, sg = lid >> 5, lane = lid & 31;\n"
                "threadgroup float sg_tot[8]; float carry = 0.0f;\n"
                "for (uint off = 0; off < D; off += 256) {\n"
                "    uint rc = off + lid; float v = (rc < D) ? x[base + (D - 1 - rc)] : 0.0f;\n"
                "    float ps = simd_prefix_inclusive_sum(v);\n"
                "    if (lane == 31) sg_tot[sg] = ps; threadgroup_barrier(mem_flags::mem_threadgroup);\n"
                "    float sg_pre = 0.0f; for (uint i = 0; i < sg; ++i) sg_pre += sg_tot[i];\n"
                "    if (rc < D) out[base + (D - 1 - rc)] = carry + sg_pre + ps;\n"
                "    float blk = 0.0f; for (uint i = 0; i < 8; ++i) blk += sg_tot[i]; carry += blk;\n"
                "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
                "}\n"
            )
            desc = "Compute row-wise inclusive reverse suffix sum `out[r, c] = sum_{j >= c} x[r, j]` on float32 `(M, D)` (`1 <= D <= 4096`) using parallel `simd_prefix_inclusive_sum` + threadgroup carry."
        else:
            is_max = mode == "incl_max"
            op = "metal::max" if is_max else "metal::min"
            ident = "-INFINITY" if is_max else "INFINITY"
            bl_k = _get_bl(
                f"bl_{kname}", ["x"], ["out"],
                f"uint row = thread_position_in_grid.x; uint M = x_shape[0], D = x_shape[1]; if (row >= M) return;\n"
                f"uint base = row * D; float s = {ident}; for (uint c = 0; c < D; ++c) {{ s = {op}(s, x[base + c]); out[base + c] = s; }}\n",
            )
            src = (
                "uint row = threadgroup_position_in_grid.x, lid = thread_position_in_threadgroup.x;\n"
                "uint D = x_shape[1], base = row * D;\n"
                f"threadgroup float sv[256]; float carry = {ident};\n"
                "for (uint ch = 0; ch < D; ch += 256) {\n"
                f"    uint c = ch + lid; sv[lid] = (c < D) ? x[base + c] : {ident};\n"
                "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
                "    for (uint off = 1; off < 256; off <<= 1) {\n"
                f"        float nv = (lid >= off) ? {op}(sv[lid], sv[lid - off]) : sv[lid];\n"
                "        threadgroup_barrier(mem_flags::mem_threadgroup); sv[lid] = nv; threadgroup_barrier(mem_flags::mem_threadgroup);\n"
                "    }\n"
                f"    float y = {op}(carry, sv[lid]); if (c < D) out[base + c] = y; carry = {op}(carry, sv[255]);\n"
                "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
                "}\n"
            )
            desc = f"Compute row-wise inclusive prefix {'maximum' if is_max else 'minimum'} on float32 `(M, D)` (`1 <= D <= 4096`) using parallel `threadgroup` shared-memory scan across 256-element chunks."
        def bl_fn(x):
            return bl_k(inputs=[x], grid=(((x.shape[0] + 63) // 64) * 64, 1, 1), threadgroup=(64, 1, 1), output_shapes=[x.shape], output_dtypes=[mx.float32])[0]
        ref = (
            "import mlx.core as mx\n\n"
            f"_SRC = '''\n{src}'''\n"
            f"_K = mx.fast.metal_kernel(name='{kname}', input_names=['x'], output_names=['out'], source=_SRC)\n\n"
            f"def {fn_name}(x: mx.array) -> mx.array:\n"
            "    xc = mx.contiguous(x); m, d = xc.shape\n"
            "    return _K(inputs=[xc], grid=(m * 256, 1, 1), threadgroup=(256, 1, 1), output_shapes=[(m, d)], output_dtypes=[mx.float32])[0]\n"
        )
        return TaskSpec(
            tid, split, "metal", "perf_scan", fn_name,
            metal_prompt(tid, f"{fn_name}(x: mx.array) -> mx.array", desc, speed_target=target_speedup, speed_baseline="naive serial-row Metal scan", continuous_speed=True),
            _mk, ref, require_parallel_reduce=True, require_threadgroup_mem=True,
            speed_bench=SpeedBenchSpec(
                make_args=lambda i: (mx.random.normal((128, 2048), dtype=mx.float32, key=mx.random.key(seed * 10 + i)) * 0.2,),
                ref_mlx=bl_fn, target_speedup=target_speedup, min_speedup=1.00,
                baseline_label="naive serial-row Metal scan", continuous_reward=True, compile_ref=False,
                chain_arg_idx=0, n_buf=4, steps=6, rounds=4,
            ),
        )

    if mode == "discounted_ret":
        bl_k = _get_bl(
            f"bl_{kname}", ["r", "cfg"], ["out"],
            "uint row = thread_position_in_grid.x; uint M = r_shape[0], D = r_shape[1]; if (row >= M) return;\n"
            "uint base = row * D; float g = cfg[0], acc = 0.0f; for (int c = (int)D - 1; c >= 0; --c) { acc = r[base + (uint)c] + g * acc; out[base + (uint)c] = acc; }\n",
        )
        def bl_fn(r, gamma):
            return bl_k(inputs=[r, mx.array([float(gamma)], dtype=mx.float32)], grid=(((r.shape[0] + 63) // 64) * 64, 1, 1), threadgroup=(64, 1, 1), output_shapes=[r.shape], output_dtypes=[mx.float32])[0]

        def _mk() -> list[dict[str, Any]]:
            g = rng(seed)
            cs = []
            for (m, d), gm in zip([(1, 7), (11, 137), (7, 512)], [0.9, 0.95, 0.99]):
                r = g.standard_normal((m, d)).astype(np.float32) * 0.3
                y = np.zeros_like(r)
                for ri in range(m):
                    acc = 0.0
                    for c in range(d - 1, -1, -1):
                        acc = r[ri, c] + gm * acc
                        y[ri, c] = acc
                cs.append({"args": (mx.array(r), gm), "expected": mx.array(y), "rtol": 1e-3, "atol": 1e-3, "min_parallel_work": m * d, "reduce_dim": d})
            return cs

        ref = (
            "import mlx.core as mx\n\n"
            "_SRC = '''\n"
            "uint row = threadgroup_position_in_grid.x, lid = thread_position_in_threadgroup.x;\n"
            "uint D = r_shape[1], base = row * D; float gm = cfg[0];\n"
            "threadgroup float sa[256], sx[256]; float carry = 0.0f;\n"
            "for (uint ch = 0; ch < D; ch += 256) {\n"
            "    uint rc = ch + lid;\n"
            "    sa[lid] = (rc < D) ? gm : 1.0f;\n"
            "    sx[lid] = (rc < D) ? r[base + (D - 1 - rc)] : 0.0f;\n"
            "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
            "    for (uint off = 1; off < 256; off <<= 1) {\n"
            "        float na = sa[lid], nx = sx[lid];\n"
            "        if (lid >= off) { nx = na * sx[lid - off] + nx; na = na * sa[lid - off]; }\n"
            "        threadgroup_barrier(mem_flags::mem_threadgroup); sa[lid] = na; sx[lid] = nx; threadgroup_barrier(mem_flags::mem_threadgroup);\n"
            "    }\n"
            "    if (rc < D) out[base + (D - 1 - rc)] = sa[lid] * carry + sx[lid];\n"
            "    carry = sa[255] * carry + sx[255];\n"
            "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
            "}\n"
            "'''\n"
            f"_K = mx.fast.metal_kernel(name='{kname}', input_names=['r', 'cfg'], output_names=['out'], source=_SRC)\n\n"
            f"def {fn_name}(rewards: mx.array, gamma: float = 0.99) -> mx.array:\n"
            "    rc = mx.contiguous(rewards); m, d = rc.shape\n"
            "    return _K(inputs=[rc, mx.array([float(gamma)], dtype=mx.float32)], grid=(m * 256, 1, 1), threadgroup=(256, 1, 1), output_shapes=[(m, d)], output_dtypes=[mx.float32])[0]\n"
        )
        return TaskSpec(
            tid, split, "metal", "perf_scan", fn_name,
            metal_prompt(tid, f"{fn_name}(rewards: mx.array, gamma: float = 0.99) -> mx.array",
                         "Compute row-wise RL discounted returns `G[r, c] = rewards[r, c] + gamma * G[r, c + 1]` (`G[r, D-1] = rewards[r, D-1]`) on float32 `(M, D)` (`1 <= D <= 4096`) via a reverse parallel associative scan in `threadgroup` shared memory.",
                         speed_target=target_speedup, speed_baseline="naive serial-row Metal discounted return", continuous_speed=True),
            _mk, ref, require_parallel_reduce=True, require_threadgroup_mem=True,
            speed_bench=SpeedBenchSpec(
                make_args=lambda i: (mx.random.normal((128, 2048), dtype=mx.float32, key=mx.random.key(seed * 10 + i)) * 0.2, 0.95),
                ref_mlx=bl_fn, target_speedup=target_speedup, min_speedup=1.00,
                baseline_label="naive serial-row Metal discounted return", continuous_reward=True, compile_ref=False,
                chain_arg_idx=0, n_buf=4, steps=6, rounds=4,
            ),
        )

    if mode == "gated_ema":
        bl_k = _get_bl(
            f"bl_{kname}", ["z", "x"], ["out"],
            "uint row = thread_position_in_grid.x; uint M = x_shape[0], D = x_shape[1]; if (row >= M) return;\n"
            "uint base = row * D; float y = 0.0f; for (uint c = 0; c < D; ++c) { float zv = z[base + c]; y = (1.0f - zv) * y + zv * x[base + c]; out[base + c] = y; }\n",
        )
        def bl_fn(z, x):
            return bl_k(inputs=[z, x], grid=(((x.shape[0] + 63) // 64) * 64, 1, 1), threadgroup=(64, 1, 1), output_shapes=[x.shape], output_dtypes=[mx.float32])[0]

        def _mk() -> list[dict[str, Any]]:
            g = rng(seed)
            cs = []
            for m, d in [(1, 7), (11, 137), (7, 512)]:
                z = g.uniform(0.05, 0.5, size=(m, d)).astype(np.float32)
                x = g.standard_normal((m, d)).astype(np.float32) * 0.4
                y = np.zeros_like(x)
                for r in range(m):
                    acc = 0.0
                    for c in range(d):
                        acc = (1.0 - z[r, c]) * acc + z[r, c] * x[r, c]
                        y[r, c] = acc
                cs.append({"args": (mx.array(z), mx.array(x)), "expected": mx.array(y), "rtol": 1e-3, "atol": 1e-3, "min_parallel_work": m * d, "reduce_dim": d})
            return cs

        ref = (
            "import mlx.core as mx\n\n"
            "_SRC = '''\n"
            "uint row = threadgroup_position_in_grid.x, lid = thread_position_in_threadgroup.x;\n"
            "uint D = x_shape[1], base = row * D;\n"
            "threadgroup float sa[256], sx[256]; float carry = 0.0f;\n"
            "for (uint ch = 0; ch < D; ch += 256) {\n"
            "    uint c = ch + lid;\n"
            "    float zv = (c < D) ? z[base + c] : 0.0f;\n"
            "    sa[lid] = (c < D) ? (1.0f - zv) : 1.0f;\n"
            "    sx[lid] = (c < D) ? (zv * x[base + c]) : 0.0f;\n"
            "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
            "    for (uint off = 1; off < 256; off <<= 1) {\n"
            "        float na = sa[lid], nx = sx[lid];\n"
            "        if (lid >= off) { nx = na * sx[lid - off] + nx; na = na * sa[lid - off]; }\n"
            "        threadgroup_barrier(mem_flags::mem_threadgroup); sa[lid] = na; sx[lid] = nx; threadgroup_barrier(mem_flags::mem_threadgroup);\n"
            "    }\n"
            "    if (c < D) out[base + c] = sa[lid] * carry + sx[lid];\n"
            "    carry = sa[255] * carry + sx[255];\n"
            "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
            "}\n"
            "'''\n"
            f"_K = mx.fast.metal_kernel(name='{kname}', input_names=['z', 'x'], output_names=['out'], source=_SRC)\n\n"
            f"def {fn_name}(z: mx.array, x: mx.array) -> mx.array:\n"
            "    zc, xc = mx.contiguous(z), mx.contiguous(x); m, d = xc.shape\n"
            "    return _K(inputs=[zc, xc], grid=(m * 256, 1, 1), threadgroup=(256, 1, 1), output_shapes=[(m, d)], output_dtypes=[mx.float32])[0]\n"
        )
        return TaskSpec(
            tid, split, "metal", "perf_scan", fn_name,
            metal_prompt(tid, f"{fn_name}(z: mx.array, x: mx.array) -> mx.array",
                         "Compute gated exponential moving average recurrence `y[r, c] = (1 - z[r, c]) * y[r, c - 1] + z[r, c] * x[r, c]` (`y[r, -1] = 0`) on float32 `(M, D)` (`1 <= D <= 4096`) using a parallel associative prefix scan in `threadgroup` shared memory.",
                         speed_target=target_speedup, speed_baseline="naive serial-row Metal gated EMA", continuous_speed=True),
            _mk, ref, require_parallel_reduce=True, require_threadgroup_mem=True,
            speed_bench=SpeedBenchSpec(
                make_args=lambda i: (
                    mx.random.uniform(0.05, 0.4, (128, 2048), dtype=mx.float32, key=mx.random.key(seed * 10 + i)),
                    mx.random.normal((128, 2048), dtype=mx.float32, key=mx.random.key(seed * 10 + 20 + i)) * 0.2,
                ),
                ref_mlx=bl_fn, target_speedup=target_speedup, min_speedup=1.00,
                baseline_label="naive serial-row Metal gated EMA", continuous_reward=True, compile_ref=False,
                chain_arg_idx=1, n_buf=4, steps=6, rounds=4,
            ),
        )

    if mode in ("seg_incl_sum", "seg_max"):
        is_max = mode == "seg_max"
        bl_k = _get_bl(
            f"bl_{kname}", ["x", "flags"], ["out"],
            "uint row = thread_position_in_grid.x; uint M = x_shape[0], D = x_shape[1]; if (row >= M) return;\n"
            f"uint base = row * D; float s = {'-INFINITY' if is_max else '0.0f'};\n"
            f"for (uint c = 0; c < D; ++c) {{ float v = x[base + c]; s = (flags[base + c] != 0) ? v : {'metal::max(s, v)' if is_max else '(s + v)'}; out[base + c] = s; }}\n",
        )
        def bl_fn(x, fl):
            return bl_k(inputs=[x, fl], grid=(((x.shape[0] + 63) // 64) * 64, 1, 1), threadgroup=(64, 1, 1), output_shapes=[x.shape], output_dtypes=[mx.float32])[0]

        def _mk() -> list[dict[str, Any]]:
            g = rng(seed)
            cs = []
            for m, d in [(1, 7), (11, 67), (7, 512)]:
                x = g.standard_normal((m, d)).astype(np.float32) * 0.5
                fl = (g.random((m, d)) < 0.15).astype(np.int32)
                fl[:, 0] = 1
                y = np.zeros_like(x)
                for r in range(m):
                    s = -1e30 if is_max else 0.0
                    for c in range(d):
                        s = x[r, c] if fl[r, c] else (max(s, x[r, c]) if is_max else (s + x[r, c]))
                        y[r, c] = s
                cs.append({"args": (mx.array(x), mx.array(fl)), "expected": mx.array(y), "rtol": 1e-3, "atol": 1e-3, "min_parallel_work": m * d, "reduce_dim": d})
            return cs

        comb = "nv = metal::max(nv, sv[lid - off]);" if is_max else "nv += sv[lid - off];"
        c_comb = "metal::max(sv[lid], carry)" if is_max else "(sv[lid] + carry)"
        c_end = "metal::max(sv[255], carry)" if is_max else "(sv[255] + carry)"
        c_init = "-INFINITY" if is_max else "0.0f"
        ref = (
            "import mlx.core as mx\n\n"
            "_SRC = '''\n"
            "uint row = threadgroup_position_in_grid.x, lid = thread_position_in_threadgroup.x;\n"
            "uint D = x_shape[1], base = row * D;\n"
            f"threadgroup float sv[256]; threadgroup uint sf[256]; float carry = {c_init};\n"
            "for (uint ch = 0; ch < D; ch += 256) {\n"
            "    uint c = ch + lid; uint f = (c < D && flags[base + c] != 0) ? 1u : 0u;\n"
            f"    sv[lid] = (c < D) ? x[base + c] : {c_init}; sf[lid] = f;\n"
            "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
            "    for (uint off = 1; off < 256; off <<= 1) {\n"
            "        float nv = sv[lid]; uint nf = sf[lid];\n"
            f"        if (lid >= off && nf == 0u) {{ {comb} nf = sf[lid - off]; }}\n"
            "        threadgroup_barrier(mem_flags::mem_threadgroup); sv[lid] = nv; sf[lid] = nf; threadgroup_barrier(mem_flags::mem_threadgroup);\n"
            "    }\n"
            f"    if (c < D) out[base + c] = (sf[lid] == 0u) ? {c_comb} : sv[lid];\n"
            f"    carry = (sf[255] == 0u) ? {c_end} : sv[255];\n"
            "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
            "}\n"
            "'''\n"
            f"_K = mx.fast.metal_kernel(name='{kname}', input_names=['x', 'flags'], output_names=['out'], source=_SRC)\n\n"
            f"def {fn_name}(x: mx.array, flags: mx.array) -> mx.array:\n"
            "    xc, fc = mx.contiguous(x), mx.contiguous(flags); m, d = xc.shape\n"
            "    return _K(inputs=[xc, fc], grid=(m * 256, 1, 1), threadgroup=(256, 1, 1), output_shapes=[(m, d)], output_dtypes=[mx.float32])[0]\n"
        )
        return TaskSpec(
            tid, split, "metal", "perf_scan", fn_name,
            metal_prompt(tid, f"{fn_name}(x: mx.array, flags: mx.array) -> mx.array",
                         f"Compute row-wise segmented inclusive prefix {'maximum' if is_max else 'sum'} on float32 `x` `(M, D)` (`1 <= D <= 4096`) resetting at int32 `flags != 0` using parallel shared-memory scan across 256-element chunks.",
                         speed_target=target_speedup, speed_baseline="naive serial-row Metal segmented scan", continuous_speed=True),
            _mk, ref, require_parallel_reduce=True, require_threadgroup_mem=True,
            speed_bench=SpeedBenchSpec(
                make_args=lambda i: (
                    mx.random.normal((256, 1024), dtype=mx.float32, key=mx.random.key(seed * 10 + i)) * 0.2,
                    (mx.random.uniform(0.0, 1.0, (256, 1024), key=mx.random.key(seed * 10 + 20 + i)) < 0.15).astype(mx.int32),
                ),
                ref_mlx=bl_fn, target_speedup=target_speedup, min_speedup=1.00,
                baseline_label="naive serial-row Metal segmented scan", continuous_reward=True, compile_ref=False,
                chain_arg_idx=0, n_buf=4, steps=6, rounds=4,
            ),
        )

    # weighted_cumsum: cumsum(x * w, axis=-1)
    bl_k = _get_bl(
        f"bl_{kname}", ["x", "w"], ["out"],
        "uint row = thread_position_in_grid.x; uint M = x_shape[0], D = x_shape[1]; if (row >= M) return;\n"
        "uint base = row * D; float s = 0.0f; for (uint c = 0; c < D; ++c) { s += x[base + c] * w[base + c]; out[base + c] = s; }\n",
    )
    def bl_fn(x, w):
        return bl_k(inputs=[x, w], grid=(((x.shape[0] + 63) // 64) * 64, 1, 1), threadgroup=(64, 1, 1), output_shapes=[x.shape], output_dtypes=[mx.float32])[0]

    def _mk_wc() -> list[dict[str, Any]]:
        g = rng(seed)
        cs = []
        for m, d in [(1, 7), (11, 137), (7, 512)]:
            x = g.standard_normal((m, d)).astype(np.float32) * 0.5
            w = g.standard_normal((m, d)).astype(np.float32) * 0.5
            cs.append({"args": (mx.array(x), mx.array(w)), "expected": mx.array(np.cumsum(x * w, axis=-1).astype(np.float32)), "rtol": 1e-3, "atol": 1e-3, "min_parallel_work": m * d, "reduce_dim": d})
        return cs

    ref_wc = (
        "import mlx.core as mx\n\n"
        "_SRC = '''\n"
        "uint row = threadgroup_position_in_grid.x, lid = thread_position_in_threadgroup.x;\n"
        "uint D = x_shape[1], base = row * D, sg = lid >> 5, lane = lid & 31;\n"
        "threadgroup float sg_tot[8]; float carry = 0.0f;\n"
        "for (uint off = 0; off < D; off += 256) {\n"
        "    uint c = off + lid; float v = (c < D) ? (x[base + c] * w[base + c]) : 0.0f;\n"
        "    float ps = simd_prefix_inclusive_sum(v);\n"
        "    if (lane == 31) sg_tot[sg] = ps; threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    float sg_pre = 0.0f; for (uint i = 0; i < sg; ++i) sg_pre += sg_tot[i];\n"
        "    if (c < D) out[base + c] = carry + sg_pre + ps;\n"
        "    float blk = 0.0f; for (uint i = 0; i < 8; ++i) blk += sg_tot[i]; carry += blk;\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "}\n"
        "'''\n"
        f"_K = mx.fast.metal_kernel(name='{kname}', input_names=['x', 'w'], output_names=['out'], source=_SRC)\n\n"
        f"def {fn_name}(x: mx.array, w: mx.array) -> mx.array:\n"
        "    xc, wc = mx.contiguous(x), mx.contiguous(w); m, d = xc.shape\n"
        "    return _K(inputs=[xc, wc], grid=(m * 256, 1, 1), threadgroup=(256, 1, 1), output_shapes=[(m, d)], output_dtypes=[mx.float32])[0]\n"
    )
    return TaskSpec(
        tid, split, "metal", "perf_scan", fn_name,
        metal_prompt(tid, f"{fn_name}(x: mx.array, w: mx.array) -> mx.array",
                     "Fuse elementwise multiply + inclusive prefix sum `cumsum(x * w, axis=-1)` on float32 `(M, D)` (`1 <= D <= 4096`) using parallel `simd_prefix_inclusive_sum` + threadgroup carry.",
                     speed_target=target_speedup, speed_baseline="naive serial-row Metal scan", continuous_speed=True),
        _mk_wc, ref_wc, require_parallel_reduce=True, require_threadgroup_mem=True,
        speed_bench=SpeedBenchSpec(
            make_args=lambda i: (mx.random.normal((128, 2048), dtype=mx.float32, key=mx.random.key(seed * 10 + i)) * 0.2,
                                 mx.random.normal((128, 2048), dtype=mx.float32, key=mx.random.key(seed * 10 + 20 + i)) * 0.2),
            ref_mlx=bl_fn, target_speedup=target_speedup, min_speedup=1.00,
            baseline_label="naive serial-row Metal scan", continuous_reward=True, compile_ref=False,
            chain_arg_idx=0, n_buf=4, steps=6, rounds=4,
        ),
    )


def _build_fwht_task(tid: str, split: str, fn_name: str, kname: str, dim: int, seed: int) -> TaskSpec:
    # kq_hadamard inspired: blockwise orthonormal FWHT of block size 32/64/128/256 on (M, D) (D % dim == 0)
    inv_s = 1.0 / math.sqrt(dim)

    def _np_fwht(x: np.ndarray) -> np.ndarray:
        y = x.astype(np.float64).reshape(-1, dim).copy()
        h = 1
        while h < dim:
            y = y.reshape(-1, dim // (2 * h), 2, h)
            a, b = y[:, :, 0, :].copy(), y[:, :, 1, :].copy()
            y[:, :, 0, :] = a + b
            y[:, :, 1, :] = a - b
            y = y.reshape(-1, dim)
            h *= 2
        return (y.reshape(x.shape) * inv_s).astype(np.float32)

    bl_k = _get_bl(
        f"bl_{kname}", ["x"], ["out"],
        f"uint row = thread_position_in_grid.x; uint M = x_shape[0], D = x_shape[1]; if (row >= M) return;\n"
        f"for (uint off = 0; off < D; off += {dim}u) {{\n"
        f"    uint base = row * D + off;\n"
        f"    for (uint c = 0; c < {dim}u; ++c) {{\n"
        f"        float acc = 0.0f; for (uint k = 0; k < {dim}u; ++k) {{ float sgn = (popcount(c & k) & 1u) ? -1.0f : 1.0f; acc += sgn * x[base + k]; }}\n"
        f"        out[base + c] = acc * {inv_s!r}f;\n"
        "    }\n"
        "}\n",
    )
    def bl_fn(x):
        return bl_k(inputs=[x], grid=(((x.shape[0] + 63) // 64) * 64, 1, 1), threadgroup=(64, 1, 1), output_shapes=[x.shape], output_dtypes=[mx.float32])[0]

    def _mk() -> list[dict[str, Any]]:
        g = rng(seed)
        return [
            {
                "args": (mx.array(x := g.standard_normal((m, d)).astype(np.float32)),),
                "expected": mx.array(_np_fwht(x)),
                "rtol": 1e-3,
                "atol": 1e-3,
                "min_parallel_work": m * d,
                "reduce_dim": dim,
            }
            for m, d in [(1, dim), (7, dim * 2), (13, dim * 4)]
        ]

    if dim == 32:
        src = (
            "uint blk = threadgroup_position_in_grid.x * 8 + (thread_position_in_threadgroup.x >> 5);\n"
            "uint lane = thread_position_in_threadgroup.x & 31;\n"
            "uint nblk = (x_shape[0] * x_shape[1]) >> 5; if (blk >= nblk) return;\n"
            "uint base = blk << 5; float v = x[base + lane];\n"
            "for (uint step = 1; step < 32; step <<= 1) { float o = simd_shuffle_xor(v, step); v = ((lane & step) == 0u) ? (v + o) : (o - v); }\n"
            f"out[base + lane] = v * {inv_s!r}f;\n"
        )
        req_tg = False
        ref = (
            "import mlx.core as mx\n\n"
            f"_SRC = '''\n{src}'''\n"
            f"_K = mx.fast.metal_kernel(name='{kname}', input_names=['x'], output_names=['out'], source=_SRC)\n\n"
            f"def {fn_name}(x: mx.array) -> mx.array:\n"
            "    xc = mx.contiguous(x); m, d = xc.shape; nblk = (m * d) // 32; ntg = (nblk + 7) // 8\n"
            "    return _K(inputs=[xc], grid=(ntg * 256, 1, 1), threadgroup=(256, 1, 1), output_shapes=[(m, d)], output_dtypes=[mx.float32])[0]\n"
        )
    else:
        src = (
            "uint blk = threadgroup_position_in_grid.x, lid = thread_position_in_threadgroup.x;\n"
            f"uint base = blk * {dim}u; float v = x[base + lid];\n"
            "for (uint step = 1; step < 32; step <<= 1) { float o = simd_shuffle_xor(v, step); v = ((lid & step) == 0u) ? (v + o) : (o - v); }\n"
            f"threadgroup float buf[{dim}]; buf[lid] = v; threadgroup_barrier(mem_flags::mem_threadgroup);\n"
            f"for (uint step = 32; step < {dim}; step <<= 1) {{\n"
            "    float a = buf[lid], b = buf[lid ^ step]; float nv = ((lid & step) == 0u) ? (a + b) : (b - a);\n"
            "    threadgroup_barrier(mem_flags::mem_threadgroup); buf[lid] = nv; threadgroup_barrier(mem_flags::mem_threadgroup);\n"
            "}\n"
            f"out[base + lid] = buf[lid] * {inv_s!r}f;\n"
        )
        req_tg = True
        ref = (
            "import mlx.core as mx\n\n"
            f"_SRC = '''\n{src}'''\n"
            f"_K = mx.fast.metal_kernel(name='{kname}', input_names=['x'], output_names=['out'], source=_SRC)\n\n"
            f"def {fn_name}(x: mx.array) -> mx.array:\n"
            f"    xc = mx.contiguous(x); m, d = xc.shape; nblk = (m * d) // {dim}\n"
            f"    return _K(inputs=[xc], grid=(nblk * {dim}, 1, 1), threadgroup=({dim}, 1, 1), output_shapes=[(m, d)], output_dtypes=[mx.float32])[0]\n"
        )
    tgt = 5.0 if dim == 32 else (8.0 if dim == 64 else (12.0 if dim == 128 else 20.0))
    return TaskSpec(
        tid, split, "metal", "perf_scan", fn_name,
        metal_prompt(tid, f"{fn_name}(x: mx.array) -> mx.array",
                     f"Implement blockwise orthonormal Fast Walsh-Hadamard Transform (`H_{dim} / sqrt({dim})`) on every contiguous {dim}-element block along the last axis of float32 `(M, D)` (`D % {dim} == 0`) using `O(log {dim})` parallel SIMD `simd_shuffle_xor` / `threadgroup` butterflies.",
                     speed_target=tgt, speed_baseline=f"naive 1-thread-per-row O(D*B) Metal Hadamard-{dim}", continuous_speed=True),
        _mk, ref, require_parallel_reduce=True, require_threadgroup_mem=req_tg,
        speed_bench=SpeedBenchSpec(
            make_args=lambda i: (mx.random.normal((256, 4096), dtype=mx.float32, key=mx.random.key(seed * 10 + i)),),
            ref_mlx=bl_fn, target_speedup=tgt, min_speedup=1.00,
            baseline_label=f"naive 1-thread-per-row O(D*B) Metal Hadamard-{dim}", continuous_reward=True, compile_ref=False,
            chain_arg_idx=0, n_buf=4, steps=4, rounds=4,
        ),
    )


def _build_compact_variant(tid: str, split: str, fn_name: str, kname: str, mode: str, seed: int) -> TaskSpec:
    # modes: "gt_thresh", "nonzero", "by_mask", "abs_gt"
    if mode == "by_mask":
        bl_k = _get_bl(
            f"bl_{kname}", ["x", "mask"], ["ov", "oc"],
            "uint row = thread_position_in_grid.x; uint M = x_shape[0], D = x_shape[1]; if (row >= M) return;\n"
            "uint base = row * D, cnt = 0; for (uint c = 0; c < D; ++c) if (mask[base + c] != 0) ov[base + cnt++] = x[base + c];\n"
            "for (uint c = cnt; c < D; ++c) ov[base + c] = 0.0f; oc[row] = (int)cnt;\n",
        )
        def bl_fn(x, mask):
            return tuple(bl_k(inputs=[x, mask], grid=(((x.shape[0] + 63) // 64) * 64, 1, 1), threadgroup=(64, 1, 1), output_shapes=[x.shape, (x.shape[0],)], output_dtypes=[mx.float32, mx.int32]))

        def _mk() -> list[dict[str, Any]]:
            g = rng(seed)
            cs = []
            for m, d in [(1, 7), (13, 67), (7, 256)]:
                x = g.standard_normal((m, d)).astype(np.float32)
                mk = (g.random((m, d)) < 0.45).astype(np.int32)
                ov, oc = np.zeros_like(x), np.zeros((m,), dtype=np.int32)
                for r in range(m):
                    sel = x[r][mk[r] != 0]
                    oc[r] = len(sel)
                    ov[r, :len(sel)] = sel
                cs.append({"args": (mx.array(x), mx.array(mk)), "expected": (mx.array(ov), mx.array(oc)), "rtol": 1e-5, "atol": 1e-5, "min_parallel_work": m * d, "reduce_dim": d})
            return cs

        ref = (
            "import mlx.core as mx\n\n"
            "_SRC = '''\n"
            "uint row = threadgroup_position_in_grid.x, lid = thread_position_in_threadgroup.x;\n"
            "uint D = x_shape[1], base = row * D, sg = lid >> 5, lane = lid & 31;\n"
            "threadgroup uint sg_cnt[8]; uint carry = 0u;\n"
            "for (uint off = 0; off < D; off += 256) {\n"
            "    uint c = off + lid; uint keep = (c < D && mask[base + c] != 0) ? 1u : 0u;\n"
            "    uint pos = simd_prefix_exclusive_sum(keep); if (lane == 31) sg_cnt[sg] = pos + keep;\n"
            "    if (c < D) ov[base + c] = 0.0f; threadgroup_barrier(mem_flags::mem_threadgroup);\n"
            "    uint pre = 0u; for (uint i = 0; i < sg; ++i) pre += sg_cnt[i];\n"
            "    if (keep) ov[base + carry + pre + pos] = x[base + c];\n"
            "    uint blk = 0u; for (uint i = 0; i < 8; ++i) blk += sg_cnt[i]; carry += blk; threadgroup_barrier(mem_flags::mem_threadgroup);\n"
            "}\n"
            "if (lid == 0) oc[row] = (int)carry;\n"
            "'''\n"
            f"_K = mx.fast.metal_kernel(name='{kname}', input_names=['x', 'mask'], output_names=['ov', 'oc'], source=_SRC)\n\n"
            f"def {fn_name}(x: mx.array, mask: mx.array) -> tuple[mx.array, mx.array]:\n"
            "    xc, mc = mx.contiguous(x), mx.contiguous(mask); m, d = xc.shape\n"
            "    ov, oc = _K(inputs=[xc, mc], grid=(m * 256, 1, 1), threadgroup=(256, 1, 1), output_shapes=[(m, d), (m,)], output_dtypes=[mx.float32, mx.int32])\n"
            "    return ov, oc\n"
        )
        return TaskSpec(
            tid, split, "metal", "perf_scan", fn_name,
            metal_prompt(tid, f"{fn_name}(x: mx.array, mask: mx.array) -> tuple[mx.array, mx.array]",
                         "Compact elements of float32 `x` `(M, D)` (`1 <= D <= 4096`) where int32 `mask != 0` preserving order, zero-filling trailing slots, returning `(compacted, counts)` via chunked `simd_prefix_exclusive_sum` + `threadgroup` scan.",
                         speed_target=2.5, speed_baseline="naive serial-row Metal compaction", continuous_speed=True),
            _mk, ref, require_parallel_reduce=True, require_threadgroup_mem=True,
            speed_bench=SpeedBenchSpec(
                make_args=lambda i: (mx.random.normal((128, 2048), dtype=mx.float32, key=mx.random.key(seed * 10 + i)),
                                     (mx.random.uniform(0.0, 1.0, (128, 2048), key=mx.random.key(seed * 10 + 20 + i)) < 0.45).astype(mx.int32)),
                ref_mlx=bl_fn, target_speedup=2.5, min_speedup=1.00,
                baseline_label="naive serial-row Metal compaction", continuous_reward=True, compile_ref=False,
                chain_arg_idx=0, n_buf=4, steps=6, rounds=4,
            ),
        )

    pred_msl = {"gt_thresh": "(v > cfg[0])", "nonzero": "(v != 0.0f)", "abs_gt": "(metal::abs(v) > cfg[0])"}[mode]
    has_th = mode in ("gt_thresh", "abs_gt")
    ins_k = ["x", "cfg"] if has_th else ["x"]
    bl_k = _get_bl(
        f"bl_{kname}", ins_k, ["ov", "oc"],
        "uint row = thread_position_in_grid.x; uint M = x_shape[0], D = x_shape[1]; if (row >= M) return;\n"
        f"uint base = row * D, cnt = 0; for (uint c = 0; c < D; ++c) {{ float v = x[base + c]; if {pred_msl} ov[base + cnt++] = v; }}\n"
        "for (uint c = cnt; c < D; ++c) ov[base + c] = 0.0f; oc[row] = (int)cnt;\n",
    )
    bl_fn = (lambda x, th: tuple(bl_k(inputs=[x, mx.array([float(th)], dtype=mx.float32)], grid=(((x.shape[0] + 63) // 64) * 64, 1, 1), threadgroup=(64, 1, 1), output_shapes=[x.shape, (x.shape[0],)], output_dtypes=[mx.float32, mx.int32]))) if has_th else (lambda x: tuple(bl_k(inputs=[x], grid=(((x.shape[0] + 63) // 64) * 64, 1, 1), threadgroup=(64, 1, 1), output_shapes=[x.shape, (x.shape[0],)], output_dtypes=[mx.float32, mx.int32])))

    def _mk() -> list[dict[str, Any]]:
        g = rng(seed)
        cs = []
        for (m, d), th in zip([(1, 7), (13, 67), (7, 256)], [0.2, 0.5, 0.8]):
            x = g.standard_normal((m, d)).astype(np.float32)
            if mode == "nonzero":
                x[g.random((m, d)) < 0.5] = 0.0
            ov, oc = np.zeros_like(x), np.zeros((m,), dtype=np.int32)
            for r in range(m):
                sel = x[r][x[r] > th] if mode == "gt_thresh" else (x[r][x[r] != 0.0] if mode == "nonzero" else x[r][np.abs(x[r]) > th])
                oc[r] = len(sel)
                ov[r, :len(sel)] = sel
            ar = (mx.array(x), th) if has_th else (mx.array(x),)
            cs.append({"args": ar, "expected": (mx.array(ov), mx.array(oc)), "rtol": 1e-5, "atol": 1e-5, "min_parallel_work": m * d, "reduce_dim": d})
        return cs

    sig = f"{fn_name}(x: mx.array, thresh: float = 0.5) -> tuple[mx.array, mx.array]" if has_th else f"{fn_name}(x: mx.array) -> tuple[mx.array, mx.array]"
    in_py = "[xc, mx.array([float(thresh)], dtype=mx.float32)]" if has_th else "[xc]"
    ref = (
        "import mlx.core as mx\n\n"
        "_SRC = '''\n"
        "uint row = threadgroup_position_in_grid.x, lid = thread_position_in_threadgroup.x;\n"
        "uint D = x_shape[1], base = row * D, sg = lid >> 5, lane = lid & 31;\n"
        "threadgroup uint sg_cnt[8]; uint carry = 0u;\n"
        "for (uint off = 0; off < D; off += 256) {\n"
        f"    uint c = off + lid; float v = (c < D) ? x[base + c] : 0.0f; uint keep = (c < D && {pred_msl}) ? 1u : 0u;\n"
        "    uint pos = simd_prefix_exclusive_sum(keep); if (lane == 31) sg_cnt[sg] = pos + keep;\n"
        "    if (c < D) ov[base + c] = 0.0f; threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    uint pre = 0u; for (uint i = 0; i < sg; ++i) pre += sg_cnt[i];\n"
        "    if (keep) ov[base + carry + pre + pos] = v;\n"
        "    uint blk = 0u; for (uint i = 0; i < 8; ++i) blk += sg_cnt[i]; carry += blk; threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "}\n"
        "if (lid == 0) oc[row] = (int)carry;\n"
        "'''\n"
        f"_K = mx.fast.metal_kernel(name='{kname}', input_names={ins_k!r}, output_names=['ov', 'oc'], source=_SRC)\n\n"
        f"def {sig}:\n"
        "    xc = mx.contiguous(x); m, d = xc.shape\n"
        f"    ov, oc = _K(inputs={in_py}, grid=(m * 256, 1, 1), threadgroup=(256, 1, 1), output_shapes=[(m, d), (m,)], output_dtypes=[mx.float32, mx.int32])\n"
        "    return ov, oc\n"
    )
    pdesc = {"gt_thresh": "`x > thresh`", "nonzero": "`x != 0`", "abs_gt": "`|x| > thresh`"}[mode]
    return TaskSpec(
        tid, split, "metal", "perf_scan", fn_name,
        metal_prompt(tid, sig, f"Compact elements matching {pdesc} per row of float32 `(M, D)` (`1 <= D <= 4096`) preserving order, zero-filling trailing slots, returning `(compacted, counts)` via chunked `simd_prefix_exclusive_sum` + `threadgroup` scan.",
                     speed_target=1.6, speed_baseline="naive serial-row Metal compaction", continuous_speed=True),
        _mk, ref, require_parallel_reduce=True, require_threadgroup_mem=True,
        speed_bench=SpeedBenchSpec(
            make_args=(lambda i: (mx.random.normal((128, 2048), dtype=mx.float32, key=mx.random.key(seed * 10 + i)), 0.5)) if has_th else (lambda i: (mx.where(mx.random.uniform(0.0, 1.0, (128, 2048), key=mx.random.key(seed * 10 + i)) < 0.5, 0.0, mx.random.normal((128, 2048), key=mx.random.key(seed * 10 + 20 + i))),)),
            ref_mlx=bl_fn, target_speedup=1.6, min_speedup=1.00,
            baseline_label="naive serial-row Metal compaction", continuous_reward=True, compile_ref=False,
            chain_arg_idx=0, n_buf=4, steps=6, rounds=4,
        ),
    )


def _build_router_select_task(tid: str, split: str, fn_name: str, kname: str, mode: str, seed: int) -> TaskSpec:
    # modes: "argmax", "argmin", "top2_sigmoid", "top2_biased", "top3_softmax"
    if mode in ("argmax", "argmin"):
        is_max = mode == "argmax"
        cmp_s = ">" if is_max else "<"
        init_v = "-INFINITY" if is_max else "INFINITY"
        simd_op = "simd_max" if is_max else "simd_min"
        bl_k = _get_bl(
            f"bl_{kname}", ["x"], ["ov", "oi"],
            f"uint row = thread_position_in_grid.x; uint M = x_shape[0], D = x_shape[1]; if (row >= M) return;\n"
            f"uint base = row * D; float bv = {init_v}; int bi = 0;\n"
            f"for (uint c = 0; c < D; ++c) {{ float v = x[base + c]; if (v {cmp_s} bv) {{ bv = v; bi = (int)c; }} }}\n"
            "ov[row] = bv; oi[row] = bi;\n",
        )
        def bl_fn(x):
            return tuple(bl_k(inputs=[x], grid=(((x.shape[0] + 63) // 64) * 64, 1, 1), threadgroup=(64, 1, 1), output_shapes=[(x.shape[0],), (x.shape[0],)], output_dtypes=[mx.float32, mx.int32]))

        def _mk() -> list[dict[str, Any]]:
            g = rng(seed)
            cs = []
            for m, d in [(1, 7), (13, 137), (9, 512)]:
                x = g.standard_normal((m, d)).astype(np.float32)
                ii = (np.argmax(x, axis=-1) if is_max else np.argmin(x, axis=-1)).astype(np.int32)
                vv = np.take_along_axis(x, ii[:, None], axis=-1)[:, 0].astype(np.float32)
                cs.append({"args": (mx.array(x),), "expected": (mx.array(vv), mx.array(ii)), "rtol": 1e-5, "atol": 1e-5, "min_parallel_work": m * d, "reduce_dim": d})
            return cs

        ref = (
            "import mlx.core as mx\n\n"
            "_SRC = '''\n"
            "uint row = threadgroup_position_in_grid.x, lid = thread_position_in_threadgroup.x, tgs = threads_per_threadgroup.x;\n"
            f"uint D = x_shape[1], base = row * D; float bv = {init_v}; int bi = 0x7FFFFFFF;\n"
            f"for (uint c = lid; c < D; c += tgs) {{ float v = x[base + c]; if (v {cmp_s} bv || (v == bv && (int)c < bi)) {{ bv = v; bi = (int)c; }} }}\n"
            f"float sv = {simd_op}(bv); uint si = simd_min((bv == sv) ? (uint)bi : 0xFFFFFFFFu);\n"
            "threadgroup float mv[8]; threadgroup uint mi[8]; uint sg = lid >> 5, lane = lid & 31, nsg = (tgs + 31) >> 5;\n"
            "if (lane == 0) { mv[sg] = sv; mi[sg] = si; } threadgroup_barrier(mem_flags::mem_threadgroup);\n"
            f"if (lid == 0) {{ float gv = {init_v}; uint gi = 0xFFFFFFFFu; for (uint i = 0; i < nsg; ++i) {{ if (mv[i] {cmp_s} gv || (mv[i] == gv && mi[i] < gi)) {{ gv = mv[i]; gi = mi[i]; }} }} ov[row] = gv; oi[row] = (int)gi; }}\n"
            "'''\n"
            f"_K = mx.fast.metal_kernel(name='{kname}', input_names=['x'], output_names=['ov', 'oi'], source=_SRC)\n\n"
            f"def {fn_name}(x: mx.array) -> tuple[mx.array, mx.array]:\n"
            "    xc = mx.contiguous(x); m, d = xc.shape; tg = min(256, max(32, ((d + 31) // 32) * 32))\n"
            "    ov, oi = _K(inputs=[xc], grid=(m * tg, 1, 1), threadgroup=(tg, 1, 1), output_shapes=[(m,), (m,)], output_dtypes=[mx.float32, mx.int32])\n"
            "    return ov, oi\n"
        )
        return TaskSpec(
            tid, split, "metal", "perf_scan", fn_name,
            metal_prompt(tid, f"{fn_name}(x: mx.array) -> tuple[mx.array, mx.array]",
                         f"Compute row-wise `({'max' if is_max else 'min'}_values, arg{'max' if is_max else 'min'})` on float32 `(M, D)` (breaking ties toward smaller index) returning `((M,) float32, (M,) int32)` via parallel SIMD/threadgroup reduction.",
                         speed_target=2.8, speed_baseline=f"naive serial-row Metal arg{'max' if is_max else 'min'}", continuous_speed=True),
            _mk, ref, require_parallel_reduce=True,
            speed_bench=SpeedBenchSpec(
                make_args=lambda i: (mx.random.normal((256, 4096), dtype=mx.float32, key=mx.random.key(seed * 10 + i)),),
                ref_mlx=bl_fn, target_speedup=2.8, min_speedup=1.00,
                baseline_label=f"naive serial-row Metal arg{'max' if is_max else 'min'}", continuous_reward=True, compile_ref=False,
                chain_arg_idx=0, n_buf=4, steps=6, rounds=4,
            ),
        )

    # Top-2 sigmoid router, Top-2 biased router (DeepSeek/kq_route_shed!), or Top-3 softmax router
    if mode == "top3_softmax":
        bl_k = _get_bl(
            f"bl_{kname}", ["x"], ["ow", "oi"],
            "uint row = thread_position_in_grid.x; uint M = x_shape[0], E = x_shape[1]; if (row >= M) return;\n"
            "uint base = row * E; float bv[3] = {-INFINITY, -INFINITY, -INFINITY}; int bi[3] = {-1, -1, -1};\n"
            "for (uint c = 0; c < E; ++c) {\n"
            "    float v = x[base + c]; int id = (int)c;\n"
            "    for (int k = 0; k < 3; ++k) if (v > bv[k]) { for (int s = 2; s > k; --s) { bv[s] = bv[s-1]; bi[s] = bi[s-1]; } bv[k] = v; bi[k] = id; break; }\n"
            "}\n"
            "float mxv = bv[0]; float e0 = metal::exp(bv[0]-mxv), e1 = metal::exp(bv[1]-mxv), e2 = metal::exp(bv[2]-mxv), inv = 1.0f / (e0+e1+e2);\n"
            "ow[row*3] = e0*inv; ow[row*3+1] = e1*inv; ow[row*3+2] = e2*inv; oi[row*3] = bi[0]; oi[row*3+1] = bi[1]; oi[row*3+2] = bi[2];\n",
        )
        def bl_fn(x):
            return tuple(bl_k(inputs=[x], grid=(((x.shape[0] + 63) // 64) * 64, 1, 1), threadgroup=(64, 1, 1), output_shapes=[(x.shape[0], 3), (x.shape[0], 3)], output_dtypes=[mx.float32, mx.int32]))

        def _mk() -> list[dict[str, Any]]:
            g = rng(seed)
            cs = []
            for m, e in [(1, 8), (13, 67), (9, 256)]:
                x = g.standard_normal((m, e)).astype(np.float32)
                idx = np.argsort(-x, axis=-1, kind="stable")[:, :3].astype(np.int32)
                vals = np.take_along_axis(x, idx, axis=-1)
                sh = vals - vals.max(-1, keepdims=True)
                w = (np.exp(sh) / np.exp(sh).sum(-1, keepdims=True)).astype(np.float32)
                cs.append({"args": (mx.array(x),), "expected": (mx.array(w), mx.array(idx)), "rtol": 1e-4, "atol": 1e-4, "min_parallel_work": m * e, "reduce_dim": e})
            return cs

        ref = (
            "import mlx.core as mx\n\n"
            "_SRC = '''\n"
            "uint row = threadgroup_position_in_grid.x, lane = thread_position_in_threadgroup.x;\n"
            "uint E = x_shape[1], base = row * E;\n"
            "float bv[3] = {-INFINITY, -INFINITY, -INFINITY}; int bi[3] = {-1, -1, -1};\n"
            "for (uint c = lane; c < E; c += 32) {\n"
            "    float v = x[base + c]; int id = (int)c;\n"
            "    for (int k = 0; k < 3; ++k) if (v > bv[k] || (v == bv[k] && (bi[k] < 0 || id < bi[k]))) {\n"
            "        for (int s = 2; s > k; --s) { bv[s] = bv[s-1]; bi[s] = bi[s-1]; }\n"
            "        bv[k] = v; bi[k] = id; break;\n"
            "    }\n"
            "}\n"
            "int ptr = 0; float gv[3]; int gi[3];\n"
            "for (int ok = 0; ok < 3; ++ok) {\n"
            "    float cv = (ptr < 3) ? bv[ptr] : -INFINITY; int ci = (ptr < 3) ? bi[ptr] : -1;\n"
            "    float mv = simd_max(cv); uint mi = simd_min((cv == mv && ci >= 0) ? (uint)ci : 0xFFFFFFFFu);\n"
            "    if (cv == mv && ci >= 0 && (uint)ci == mi) ptr++;\n"
            "    gv[ok] = mv; gi[ok] = (int)mi;\n"
            "}\n"
            "if (lane == 0) {\n"
            "    float mxv = gv[0]; float e0 = metal::exp(gv[0]-mxv), e1 = metal::exp(gv[1]-mxv), e2 = metal::exp(gv[2]-mxv), inv = 1.0f / (e0+e1+e2);\n"
            "    ow[row*3] = e0*inv; ow[row*3+1] = e1*inv; ow[row*3+2] = e2*inv; oi[row*3] = gi[0]; oi[row*3+1] = gi[1]; oi[row*3+2] = gi[2];\n"
            "}\n"
            "'''\n"
            f"_K = mx.fast.metal_kernel(name='{kname}', input_names=['x'], output_names=['ow', 'oi'], source=_SRC)\n\n"
            f"def {fn_name}(logits: mx.array) -> tuple[mx.array, mx.array]:\n"
            "    xc = mx.contiguous(logits); m = xc.shape[0]\n"
            "    ow, oi = _K(inputs=[xc], grid=(m * 32, 1, 1), threadgroup=(32, 1, 1), output_shapes=[(m, 3), (m, 3)], output_dtypes=[mx.float32, mx.int32])\n"
            "    return ow, oi\n"
        )
        return TaskSpec(
            tid, split, "metal", "perf_scan", fn_name,
            metal_prompt(tid, f"{fn_name}(logits: mx.array) -> tuple[mx.array, mx.array]",
                         "Select the top-3 experts per token row of float32 `logits` `(M, E)` (`E >= 3`) and apply 3-way softmax to the top-3 logits, returning `(weights, indices)` (`(M, 3)` float32, `(M, 3)` int32) in one SIMD Metal kernel.",
                         speed_target=3.0, speed_baseline="naive serial-row Metal MoE top-3", continuous_speed=True),
            _mk, ref, require_parallel_reduce=True,
            speed_bench=SpeedBenchSpec(
                make_args=lambda i: (mx.random.normal((256, 4096), dtype=mx.float32, key=mx.random.key(seed * 10 + i)),),
                ref_mlx=bl_fn, target_speedup=3.0, min_speedup=1.00,
                baseline_label="naive serial-row Metal MoE top-3", continuous_reward=True, compile_ref=False,
                chain_arg_idx=0, n_buf=4, steps=6, rounds=4,
            ),
        )

    # top2_sigmoid or top2_biased (DeepSeek V3 / kq_route_shed: select by sigmoid(x) + bias, weight by normalized sigmoid(x)!)
    biased = mode == "top2_biased"
    in_k = ["x", "bias"] if biased else ["x"]
    score_e = "(1.0f / (1.0f + metal::exp(-x[base + c])) + bias[c])" if biased else "(1.0f / (1.0f + metal::exp(-x[base + c])))"
    bl_k = _get_bl(
        f"bl_{kname}", in_k, ["ow", "oi"],
        "uint row = thread_position_in_grid.x; uint M = x_shape[0], E = x_shape[1]; if (row >= M) return;\n"
        "uint base = row * E; float b0 = -INFINITY, b1 = -INFINITY; int i0 = -1, i1 = -1;\n"
        f"for (uint c = 0; c < E; ++c) {{ float v = {score_e}; if (v > b0) {{ b1 = b0; i1 = i0; b0 = v; i0 = (int)c; }} else if (v > b1) {{ b1 = v; i1 = (int)c; }} }}\n"
        "float s0 = 1.0f / (1.0f + metal::exp(-x[base + (uint)i0])), s1 = 1.0f / (1.0f + metal::exp(-x[base + (uint)i1])), inv = 1.0f / (s0 + s1 + 1e-8f);\n"
        "ow[row*2] = s0 * inv; ow[row*2+1] = s1 * inv; oi[row*2] = i0; oi[row*2+1] = i1;\n",
    )
    bl_fn = (lambda x, b: tuple(bl_k(inputs=[x, b], grid=(((x.shape[0] + 63) // 64) * 64, 1, 1), threadgroup=(64, 1, 1), output_shapes=[(x.shape[0], 2), (x.shape[0], 2)], output_dtypes=[mx.float32, mx.int32]))) if biased else (lambda x: tuple(bl_k(inputs=[x], grid=(((x.shape[0] + 63) // 64) * 64, 1, 1), threadgroup=(64, 1, 1), output_shapes=[(x.shape[0], 2), (x.shape[0], 2)], output_dtypes=[mx.float32, mx.int32])))

    def _mk_t2() -> list[dict[str, Any]]:
        g = rng(seed)
        cs = []
        for m, e in [(1, 8), (13, 67), (9, 256)]:
            x = g.standard_normal((m, e)).astype(np.float32)
            sig = 1.0 / (1.0 + np.exp(-x))
            if biased:
                b = g.standard_normal((e,)).astype(np.float32) * 0.15
                sc = sig + b[None, :]
            else:
                b = None
                sc = sig
            idx = np.argsort(-sc, axis=-1, kind="stable")[:, :2].astype(np.int32)
            sv = np.take_along_axis(sig, idx, axis=-1)
            w = (sv / (sv.sum(-1, keepdims=True) + 1e-8)).astype(np.float32)
            ar = (mx.array(x), mx.array(b)) if biased else (mx.array(x),)
            cs.append({"args": ar, "expected": (mx.array(w), mx.array(idx)), "rtol": 1e-4, "atol": 1e-4, "min_parallel_work": m * e, "reduce_dim": e})
        return cs

    sig_s = f"{fn_name}(logits: mx.array, bias: mx.array) -> tuple[mx.array, mx.array]" if biased else f"{fn_name}(logits: mx.array) -> tuple[mx.array, mx.array]"
    in_py = "[mx.contiguous(logits), mx.contiguous(bias)]" if biased else "[mx.contiguous(logits)]"
    ref_t2 = (
        "import mlx.core as mx\n\n"
        "_SRC = '''\n"
        "uint row = threadgroup_position_in_grid.x, lane = thread_position_in_threadgroup.x;\n"
        "uint E = x_shape[1], base = row * E; float b0 = -INFINITY, b1 = -INFINITY; int i0 = -1, i1 = -1;\n"
        "for (uint c = lane; c < E; c += 32) {\n"
        f"    float v = {score_e}; int id = (int)c;\n"
        "    if (v > b0 || (v == b0 && (i0 < 0 || id < i0))) { b1 = b0; i1 = i0; b0 = v; i0 = id; }\n"
        "    else if (v > b1 || (v == b1 && (i1 < 0 || id < i1))) { b1 = v; i1 = id; }\n"
        "}\n"
        "float g0 = simd_max(b0); uint m0 = simd_min((b0 == g0 && i0 >= 0) ? (uint)i0 : 0xFFFFFFFFu);\n"
        "float c1 = (b0 == g0 && (uint)i0 == m0) ? b1 : b0; int ci1 = (b0 == g0 && (uint)i0 == m0) ? i1 : i0;\n"
        "float g1 = simd_max(c1); uint m1 = simd_min((c1 == g1 && ci1 >= 0) ? (uint)ci1 : 0xFFFFFFFFu);\n"
        "if (lane == 0) {\n"
        "    float s0 = 1.0f / (1.0f + metal::exp(-x[base + m0])), s1 = 1.0f / (1.0f + metal::exp(-x[base + m1])), inv = 1.0f / (s0 + s1 + 1e-8f);\n"
        "    ow[row*2] = s0 * inv; ow[row*2+1] = s1 * inv; oi[row*2] = (int)m0; oi[row*2+1] = (int)m1;\n"
        "}\n"
        "'''\n"
        f"_K = mx.fast.metal_kernel(name='{kname}', input_names={in_k!r}, output_names=['ow', 'oi'], source=_SRC)\n\n"
        f"def {sig_s}:\n"
        f"    ins = {in_py}; m = ins[0].shape[0]\n"
        "    ow, oi = _K(inputs=ins, grid=(m * 32, 1, 1), threadgroup=(32, 1, 1), output_shapes=[(m, 2), (m, 2)], output_dtypes=[mx.float32, mx.int32])\n"
        "    return ow, oi\n"
    )
    desc_t2 = (
        "DeepSeek-style auxiliary-bias sigmoid MoE Top-2 router: select top-2 experts by `sigmoid(logits[r, e]) + bias[e]`, then normalize the unbiased sigmoid weights `w_i = s_i / (s_0 + s_1 + 1e-8)`, returning `(weights, indices)` in one SIMD Metal kernel."
        if biased else
        "Sigmoid MoE Top-2 router: select top-2 experts per row of float32 `logits` `(M, E)` by `sigmoid(logits)` and return normalized weights `s_i / (s_0 + s_1 + 1e-8)` alongside `(M, 2)` int32 indices in one SIMD Metal kernel."
    )
    return TaskSpec(
        tid, split, "metal", "perf_scan", fn_name,
        metal_prompt(tid, sig_s, desc_t2, speed_target=3.0, speed_baseline="naive serial-row Metal MoE router", continuous_speed=True),
        _mk_t2, ref_t2, require_parallel_reduce=True,
        speed_bench=SpeedBenchSpec(
            make_args=(lambda i: (mx.random.normal((256, 4096), dtype=mx.float32, key=mx.random.key(seed * 10 + i)), mx.random.normal((4096,), dtype=mx.float32, key=mx.random.key(seed * 10 + 20 + i)) * 0.1)) if biased else (lambda i: (mx.random.normal((256, 4096), dtype=mx.float32, key=mx.random.key(seed * 10 + i)),)),
            ref_mlx=bl_fn, target_speedup=3.0, min_speedup=1.00,
            baseline_label="naive serial-row Metal MoE router", continuous_reward=True, compile_ref=False,
            chain_arg_idx=0, n_buf=4, steps=6, rounds=4,
        ),
    )


def _build_sparse_task(tid: str, split: str, fn_name: str, kname: str, mode: str, seed: int) -> TaskSpec:
    # modes: "csr_row_l2", "csr_row_max", "csr_row_l1", "ellpack_spmv", "emb_bag_sum", "emb_bag_mean"
    if mode in ("csr_row_l2", "csr_row_max", "csr_row_l1"):
        def _mk_csr(sd: int, m: int, n: int, deg: int):
            g = rng(sd)
            cnt = g.integers(max(1, deg // 2), deg + deg // 2 + 1, size=(m,), dtype=np.int32)
            if m > 4 and mode != "csr_row_max":
                cnt[2] = 0
            rp = np.concatenate([[0], np.cumsum(cnt)]).astype(np.int32)
            nnz = int(rp[-1])
            ci = g.integers(0, n, size=(nnz,), dtype=np.int32)
            vals = g.standard_normal((nnz,)).astype(np.float32) * 0.4
            x = g.standard_normal((n,)).astype(np.float32) * 0.4
            ex = g.standard_normal((m,)).astype(np.float32) * 0.2
            return rp, ci, vals, x, ex

        bdata = [_mk_csr(seed * 10 + i, 512, 4096, 512) for i in range(4)]

        if mode == "csr_row_max":
            bl_k = _get_bl(
                f"bl_{kname}", ["rp", "vals"], ["out"],
                "uint r = thread_position_in_grid.x; uint M = rp_shape[0] - 1; if (r >= M) return;\n"
                "int s = rp[r], e = rp[r+1]; float mx = -INFINITY; for (int k = s; k < e; ++k) mx = metal::max(mx, vals[k]); out[r] = (s < e) ? mx : 0.0f;\n",
            )
            def bl_fn(rp, vals):
                return bl_k(inputs=[rp, vals], grid=(((rp.shape[0] - 1 + 63) // 64) * 64, 1, 1), threadgroup=(64, 1, 1), output_shapes=[(rp.shape[0] - 1,)], output_dtypes=[mx.float32])[0]

            def _mk_mx() -> list[dict[str, Any]]:
                cs = []
                for idx_c, (m, n, deg) in enumerate([(5, 11, 4), (37, 64, 16), (29, 128, 40)]):
                    rp, _ci, vals, _x, _ex = _mk_csr(seed + idx_c, m, n, deg)
                    y = np.array([float(np.max(vals[rp[r]:rp[r+1]])) if rp[r] < rp[r+1] else 0.0 for r in range(m)], dtype=np.float32)
                    cs.append({"args": (mx.array(rp), mx.array(vals)), "expected": mx.array(y), "rtol": 1e-4, "atol": 1e-4, "min_parallel_work": m * 32, "reduce_dim": 32})
                return cs

            ref_mx = (
                "import mlx.core as mx\n\n"
                "_SRC = '''\n"
                "uint row = threadgroup_position_in_grid.x, lid = thread_position_in_threadgroup.x, tgs = threads_per_threadgroup.x;\n"
                "int s = row_ptr[row], e = row_ptr[row + 1]; float lm = -INFINITY;\n"
                "for (int k = s + (int)lid; k < e; k += (int)tgs) lm = metal::max(lm, values[k]);\n"
                "lm = simd_max(lm); threadgroup float sm[8]; uint sg = lid >> 5, lane = lid & 31, nsg = tgs >> 5;\n"
                "if (lane == 0) sm[sg] = lm; threadgroup_barrier(mem_flags::mem_threadgroup);\n"
                "if (lid == 0) { float gm = -INFINITY; for (uint i = 0; i < nsg; ++i) gm = metal::max(gm, sm[i]); out[row] = (s < e) ? gm : 0.0f; }\n"
                "'''\n"
                f"_K = mx.fast.metal_kernel(name='{kname}', input_names=['row_ptr', 'values'], output_names=['out'], source=_SRC)\n\n"
                f"def {fn_name}(row_ptr: mx.array, values: mx.array) -> mx.array:\n"
                "    rp, vc = mx.contiguous(row_ptr), mx.contiguous(values); m = rp.shape[0] - 1\n"
                "    return _K(inputs=[rp, vc], grid=(m * 128, 1, 1), threadgroup=(128, 1, 1), output_shapes=[(m,)], output_dtypes=[mx.float32])[0]\n"
            )
            return TaskSpec(
                tid, split, "metal", "perf_scan", fn_name,
                metal_prompt(tid, f"{fn_name}(row_ptr: mx.array, values: mx.array) -> mx.array",
                             "Compute row-wise maximum `max(values[row_ptr[r]:row_ptr[r+1]])` (0.0 for empty rows) of a CSR sparse matrix using parallel threadgroup/SIMD `simd_max` per row.",
                             speed_target=1.6, speed_baseline="naive 1-thread-per-row Metal CSR max", continuous_speed=True),
                _mk_mx, ref_mx, require_parallel_reduce=True,
                speed_bench=SpeedBenchSpec(
                    make_args=lambda i: (mx.array(bdata[i][0]), mx.array(bdata[i][2])),
                    ref_mlx=bl_fn, target_speedup=1.6, min_speedup=1.00,
                    baseline_label="naive 1-thread-per-row Metal CSR max", continuous_reward=True, compile_ref=False,
                    chain_arg_idx=1, n_buf=4, steps=6, rounds=4,
                ),
            )

        if mode == "csr_row_l1":
            bl_k = _get_bl(
                f"bl_{kname}", ["rp", "vals"], ["out"],
                "uint r = thread_position_in_grid.x; uint M = rp_shape[0] - 1; if (r >= M) return;\n"
                "float s = 0.0f; for (int k = rp[r]; k < rp[r+1]; ++k) s += metal::abs(vals[k]); out[r] = s;\n",
            )
            def bl_fn(rp, vals):
                return bl_k(inputs=[rp, vals], grid=(((rp.shape[0] - 1 + 63) // 64) * 64, 1, 1), threadgroup=(64, 1, 1), output_shapes=[(rp.shape[0] - 1,)], output_dtypes=[mx.float32])[0]

            def _mk_l1() -> list[dict[str, Any]]:
                cs = []
                for idx_c, (m, n, deg) in enumerate([(5, 11, 4), (37, 64, 16), (29, 128, 40)]):
                    rp, _ci, vals, _x, _ex = _mk_csr(seed + idx_c, m, n, deg)
                    y = np.array([float(np.sum(np.abs(vals[rp[r]:rp[r+1]]))) for r in range(m)], dtype=np.float32)
                    cs.append({"args": (mx.array(rp), mx.array(vals)), "expected": mx.array(y), "rtol": 1e-4, "atol": 1e-4, "min_parallel_work": m * 32, "reduce_dim": 32})
                return cs

            ref_l1 = (
                "import mlx.core as mx\n\n"
                "_SRC = '''\n"
                "uint row = threadgroup_position_in_grid.x, lid = thread_position_in_threadgroup.x, tgs = threads_per_threadgroup.x;\n"
                "int s = row_ptr[row], e = row_ptr[row + 1]; float acc = 0.0f;\n"
                "for (int k = s + (int)lid; k < e; k += (int)tgs) acc += metal::abs(values[k]);\n"
                "acc = simd_sum(acc); threadgroup float sm[8]; uint sg = lid >> 5, lane = lid & 31, nsg = tgs >> 5;\n"
                "if (lane == 0) sm[sg] = acc; threadgroup_barrier(mem_flags::mem_threadgroup);\n"
                "if (lid == 0) { float tot = 0.0f; for (uint i = 0; i < nsg; ++i) tot += sm[i]; out[row] = tot; }\n"
                "'''\n"
                f"_K = mx.fast.metal_kernel(name='{kname}', input_names=['row_ptr', 'values'], output_names=['out'], source=_SRC)\n\n"
                f"def {fn_name}(row_ptr: mx.array, values: mx.array) -> mx.array:\n"
                "    rp, vc = mx.contiguous(row_ptr), mx.contiguous(values); m = rp.shape[0] - 1\n"
                "    return _K(inputs=[rp, vc], grid=(m * 128, 1, 1), threadgroup=(128, 1, 1), output_shapes=[(m,)], output_dtypes=[mx.float32])[0]\n"
            )
            return TaskSpec(
                tid, split, "metal", "perf_scan", fn_name,
                metal_prompt(tid, f"{fn_name}(row_ptr: mx.array, values: mx.array) -> mx.array",
                             "Compute row-wise L1 norm `sum(|values[row_ptr[r]:row_ptr[r+1]]|)` of a CSR sparse matrix using parallel threadgroup/SIMD `simd_sum` per row.",
                             speed_target=1.6, speed_baseline="naive 1-thread-per-row Metal CSR L1", continuous_speed=True),
                _mk_l1, ref_l1, require_parallel_reduce=True,
                speed_bench=SpeedBenchSpec(
                    make_args=lambda i: (mx.array(bdata[i][0]), mx.array(bdata[i][2])),
                    ref_mlx=bl_fn, target_speedup=1.6, min_speedup=1.00,
                    baseline_label="naive 1-thread-per-row Metal CSR L1", continuous_reward=True, compile_ref=False,
                    chain_arg_idx=1, n_buf=4, steps=6, rounds=4,
                ),
            )

        if mode == "csr_row_l2":
            bl_k = _get_bl(
                f"bl_{kname}", ["rp", "vals"], ["out"],
                "uint r = thread_position_in_grid.x; uint M = rp_shape[0] - 1; if (r >= M) return;\n"
                "float s = 0.0f; for (int k = rp[r]; k < rp[r+1]; ++k) { float v = vals[k]; s += v * v; } out[r] = metal::sqrt(s + 1e-8f);\n",
            )
            def bl_fn(rp, vals):
                return bl_k(inputs=[rp, vals], grid=(((rp.shape[0] - 1 + 63) // 64) * 64, 1, 1), threadgroup=(64, 1, 1), output_shapes=[(rp.shape[0] - 1,)], output_dtypes=[mx.float32])[0]

            def _mk_l2() -> list[dict[str, Any]]:
                cs = []
                for idx_c, (m, n, deg) in enumerate([(5, 11, 4), (37, 64, 16), (29, 128, 40)]):
                    rp, _ci, vals, _x, _ex = _mk_csr(seed + idx_c, m, n, deg)
                    y = np.array([math.sqrt(float(np.sum(vals[rp[r]:rp[r+1]] ** 2)) + 1e-8) for r in range(m)], dtype=np.float32)
                    cs.append({"args": (mx.array(rp), mx.array(vals)), "expected": mx.array(y), "rtol": 1e-4, "atol": 1e-4, "min_parallel_work": m * 32, "reduce_dim": 32})
                return cs

            ref_l2 = (
                "import mlx.core as mx\n\n"
                "_SRC = '''\n"
                "uint row = threadgroup_position_in_grid.x, lid = thread_position_in_threadgroup.x, tgs = threads_per_threadgroup.x;\n"
                "int s = row_ptr[row], e = row_ptr[row + 1]; float acc = 0.0f;\n"
                "for (int k = s + (int)lid; k < e; k += (int)tgs) { float v = values[k]; acc += v * v; }\n"
                "acc = simd_sum(acc); threadgroup float sm[8]; uint sg = lid >> 5, lane = lid & 31, nsg = tgs >> 5;\n"
                "if (lane == 0) sm[sg] = acc; threadgroup_barrier(mem_flags::mem_threadgroup);\n"
                "if (lid == 0) { float tot = 0.0f; for (uint i = 0; i < nsg; ++i) tot += sm[i]; out[row] = metal::sqrt(tot + 1e-8f); }\n"
                "'''\n"
                f"_K = mx.fast.metal_kernel(name='{kname}', input_names=['row_ptr', 'values'], output_names=['out'], source=_SRC)\n\n"
                f"def {fn_name}(row_ptr: mx.array, values: mx.array) -> mx.array:\n"
                "    rp, vc = mx.contiguous(row_ptr), mx.contiguous(values); m = rp.shape[0] - 1\n"
                "    return _K(inputs=[rp, vc], grid=(m * 128, 1, 1), threadgroup=(128, 1, 1), output_shapes=[(m,)], output_dtypes=[mx.float32])[0]\n"
            )
            return TaskSpec(
                tid, split, "metal", "perf_scan", fn_name,
                metal_prompt(tid, f"{fn_name}(row_ptr: mx.array, values: mx.array) -> mx.array",
                             "Compute row-wise L2 norm `sqrt(sum(values[row_ptr[r]:row_ptr[r+1]]^2) + 1e-8)` of a CSR sparse matrix using parallel threadgroup/SIMD reduction per row.",
                             speed_target=1.6, speed_baseline="naive 1-thread-per-row Metal CSR norm", continuous_speed=True),
                _mk_l2, ref_l2, require_parallel_reduce=True,
                speed_bench=SpeedBenchSpec(
                    make_args=lambda i: (mx.array(bdata[i][0]), mx.array(bdata[i][2])),
                    ref_mlx=bl_fn, target_speedup=1.6, min_speedup=1.00,
                    baseline_label="naive 1-thread-per-row Metal CSR norm", continuous_reward=True, compile_ref=False,
                    chain_arg_idx=1, n_buf=4, steps=6, rounds=4,
                ),
            )

        is_relu = mode == "csr_bias_relu"
        ep_m = "out[row] = metal::max(tot + extra[row], 0.0f);" if is_relu else "out[row] = tot + extra[row];"
        bl_k = _get_bl(
            f"bl_{kname}", ["rp", "ci", "vals", "x", "extra"], ["out"],
            "uint r = thread_position_in_grid.x; uint M = rp_shape[0] - 1; if (r >= M) return;\n"
            f"float tot = 0.0f; for (int k = rp[r]; k < rp[r+1]; ++k) tot += vals[k] * x[ci[k]];\n"
            f"uint row = r; {ep_m}\n",
        )
        def bl_fn(rp, ci, v, x, ex):
            return bl_k(inputs=[rp, ci, v, x, ex], grid=(((rp.shape[0] - 1 + 63) // 64) * 64, 1, 1), threadgroup=(64, 1, 1), output_shapes=[(rp.shape[0] - 1,)], output_dtypes=[mx.float32])[0]

        def _mk_cs() -> list[dict[str, Any]]:
            cs = []
            for idx_c, (m, n, deg) in enumerate([(5, 11, 4), (37, 64, 16), (29, 128, 40)]):
                rp, ci, vals, x, ex = _mk_csr(seed + idx_c, m, n, deg)
                y = np.zeros((m,), dtype=np.float32)
                for r in range(m):
                    s = float(np.sum(vals[rp[r]:rp[r+1]] * x[ci[rp[r]:rp[r+1]]])) + ex[r]
                    y[r] = max(s, 0.0) if is_relu else s
                cs.append({"args": (mx.array(rp), mx.array(ci), mx.array(vals), mx.array(x), mx.array(ex)), "expected": mx.array(y), "rtol": 1e-4, "atol": 1e-4, "min_parallel_work": m * 32, "reduce_dim": 32})
            return cs

        ex_name = "bias" if is_relu else "res"
        ref_cs = (
            "import mlx.core as mx\n\n"
            "_SRC = '''\n"
            "uint row = threadgroup_position_in_grid.x, lid = thread_position_in_threadgroup.x, tgs = threads_per_threadgroup.x;\n"
            "int s = row_ptr[row], e = row_ptr[row + 1]; float acc = 0.0f;\n"
            "for (int k = s + (int)lid; k < e; k += (int)tgs) acc += values[k] * x[col_idx[k]];\n"
            "acc = simd_sum(acc); threadgroup float sm[8]; uint sg = lid >> 5, lane = lid & 31, nsg = tgs >> 5;\n"
            "if (lane == 0) sm[sg] = acc; threadgroup_barrier(mem_flags::mem_threadgroup);\n"
            f"if (lid == 0) {{ float tot = 0.0f; for (uint i = 0; i < nsg; ++i) tot += sm[i]; {ep_m} }}\n"
            "'''\n"
            f"_K = mx.fast.metal_kernel(name='{kname}', input_names=['row_ptr', 'col_idx', 'values', 'x', 'extra'], output_names=['out'], source=_SRC)\n\n"
            f"def {fn_name}(row_ptr: mx.array, col_idx: mx.array, values: mx.array, x: mx.array, {ex_name}: mx.array) -> mx.array:\n"
            f"    ins = [mx.contiguous(a) for a in (row_ptr, col_idx, values, x, {ex_name})]; m = ins[0].shape[0] - 1\n"
            "    return _K(inputs=ins, grid=(m * 128, 1, 1), threadgroup=(128, 1, 1), output_shapes=[(m,)], output_dtypes=[mx.float32])[0]\n"
        )
        return TaskSpec(
            tid, split, "metal", "perf_scan", fn_name,
            metal_prompt(tid, f"{fn_name}(row_ptr: mx.array, col_idx: mx.array, values: mx.array, x: mx.array, {ex_name}: mx.array) -> mx.array",
                         f"Fuse CSR SpMV {'`relu(A @ x + bias)`' if is_relu else '`A @ x + res`'} using parallel threadgroup/SIMD reduction per row with `simd_sum`.",
                         speed_target=2.0, speed_baseline="naive 1-thread-per-row Metal SpMV", continuous_speed=True),
            _mk_cs, ref_cs, require_parallel_reduce=True,
            speed_bench=SpeedBenchSpec(
                make_args=lambda i: tuple(mx.array(a) for a in bdata[i]),
                ref_mlx=bl_fn, target_speedup=2.0, min_speedup=1.00,
                baseline_label="naive 1-thread-per-row Metal SpMV", continuous_reward=True, compile_ref=False,
                chain_arg_idx=3, n_buf=4, steps=6, rounds=4,
            ),
        )

    if mode == "ellpack_spmv":
        bl_k = _get_bl(
            f"bl_{kname}", ["ci", "vals", "x"], ["out"],
            "uint r = thread_position_in_grid.x; uint M = ci_shape[0], K = ci_shape[1]; if (r >= M) return;\n"
            "float s = 0.0f; for (uint k = 0; k < K; ++k) { int c = ci[r * K + k]; if (c >= 0) s += vals[r * K + k] * x[(uint)c]; } out[r] = s;\n",
        )
        def bl_fn(ci, v, x):
            return bl_k(inputs=[ci, v, x], grid=(((ci.shape[0] + 63) // 64) * 64, 1, 1), threadgroup=(64, 1, 1), output_shapes=[(ci.shape[0],)], output_dtypes=[mx.float32])[0]

        def _mk_ell() -> list[dict[str, Any]]:
            g = rng(seed)
            cs = []
            for m, k, n in [(5, 8, 16), (29, 32, 64), (17, 64, 128)]:
                ci = g.integers(-1, n, size=(m, k), dtype=np.int32)
                vals = g.standard_normal((m, k)).astype(np.float32) * 0.4
                x = g.standard_normal((n,)).astype(np.float32) * 0.4
                y = np.sum(np.where(ci >= 0, vals * x[np.maximum(ci, 0)], 0.0), axis=-1).astype(np.float32)
                cs.append({"args": (mx.array(ci), mx.array(vals), mx.array(x)), "expected": mx.array(y), "rtol": 1e-4, "atol": 1e-4, "min_parallel_work": m * k, "reduce_dim": k})
            return cs

        ref_ell = (
            "import mlx.core as mx\n\n"
            "_SRC = '''\n"
            "uint row = threadgroup_position_in_grid.x, lid = thread_position_in_threadgroup.x, tgs = threads_per_threadgroup.x;\n"
            "uint K = col_idx_shape[1], base = row * K; float acc = 0.0f;\n"
            "for (uint k = lid; k < K; k += tgs) { int c = col_idx[base + k]; if (c >= 0) acc += values[base + k] * x[(uint)c]; }\n"
            "acc = simd_sum(acc); threadgroup float sm[8]; uint sg = lid >> 5, lane = lid & 31, nsg = tgs >> 5;\n"
            "if (lane == 0) sm[sg] = acc; threadgroup_barrier(mem_flags::mem_threadgroup);\n"
            "if (lid == 0) { float tot = 0.0f; for (uint i = 0; i < nsg; ++i) tot += sm[i]; out[row] = tot; }\n"
            "'''\n"
            f"_K = mx.fast.metal_kernel(name='{kname}', input_names=['col_idx', 'values', 'x'], output_names=['out'], source=_SRC)\n\n"
            f"def {fn_name}(col_idx: mx.array, values: mx.array, x: mx.array) -> mx.array:\n"
            "    cc, vc, xc = mx.contiguous(col_idx), mx.contiguous(values), mx.contiguous(x); m, k = cc.shape\n"
            "    tg = min(256, max(32, ((k + 31) // 32) * 32))\n"
            "    return _K(inputs=[cc, vc, xc], grid=(m * tg, 1, 1), threadgroup=(tg, 1, 1), output_shapes=[(m,)], output_dtypes=[mx.float32])[0]\n"
        )
        return TaskSpec(
            tid, split, "metal", "perf_scan", fn_name,
            metal_prompt(tid, f"{fn_name}(col_idx: mx.array, values: mx.array, x: mx.array) -> mx.array",
                         "Compute ELLPACK sparse matrix-vector product `y[r] = sum_{k: col_idx[r, k] >= 0} values[r, k] * x[col_idx[r, k]]` for int32 `col_idx` `(M, K)`, float32 `values` `(M, K)`, `x` `(N,)` using parallel SIMD reduction per row.",
                         speed_target=1.8, speed_baseline="naive 1-thread-per-row Metal ELLPACK SpMV", continuous_speed=True),
            _mk_ell, ref_ell, require_parallel_reduce=True,
            speed_bench=SpeedBenchSpec(
                make_args=lambda i: (
                    mx.random.randint(0, 4096, (256, 1024), dtype=mx.int32, key=mx.random.key(seed * 10 + i)),
                    mx.random.normal((256, 1024), dtype=mx.float32, key=mx.random.key(seed * 10 + 20 + i)) * 0.2,
                    mx.random.normal((4096,), dtype=mx.float32, key=mx.random.key(seed * 10 + 40 + i)) * 0.2,
                ),
                ref_mlx=bl_fn, target_speedup=1.8, min_speedup=1.00,
                baseline_label="naive 1-thread-per-row Metal ELLPACK SpMV", continuous_reward=True, compile_ref=False,
                chain_arg_idx=2, n_buf=4, steps=6, rounds=4,
            ),
        )

    # emb_bag_sum or emb_bag_mean (weighted gather-reduce vs mx.compile MLX materializing (B, K, D)!)
    is_mean = mode == "emb_bag_mean"
    def _ref_eb(table, idx, w):
        g = table[idx] * w[:, :, None]
        s = mx.sum(g, axis=1)
        return (s / mx.maximum(mx.sum(w, axis=1, keepdims=True), 1e-8)) if is_mean else s

    def _mk_eb() -> list[dict[str, Any]]:
        g = rng(seed)
        cs = []
        for v, b, k, d in [(32, 3, 4, 17), (128, 11, 8, 64), (256, 7, 16, 128)]:
            tab = g.standard_normal((v, d)).astype(np.float32) * 0.4
            idx = g.integers(0, v, size=(b, k), dtype=np.int32)
            w = g.uniform(0.1, 1.0, size=(b, k)).astype(np.float32)
            s = np.sum(tab[idx] * w[:, :, None], axis=1)
            y = (s / np.maximum(np.sum(w, axis=1, keepdims=True), 1e-8)) if is_mean else s
            cs.append({"args": (mx.array(tab), mx.array(idx), mx.array(w)), "expected": mx.array(y.astype(np.float32)), "rtol": 1e-3, "atol": 1e-3, "min_parallel_work": b * d})
        return cs

    fin_l = "out[b * D + d] = acc / metal::max(ws, 1e-8f);" if is_mean else "out[b * D + d] = acc;"
    ref_eb = (
        "import mlx.core as mx\n\n"
        "_SRC = '''\n"
        "uint d = thread_position_in_grid.x, b = thread_position_in_grid.y;\n"
        "uint B = idx_shape[0], K = idx_shape[1], D = table_shape[1]; if (b >= B || d >= D) return;\n"
        "float acc = 0.0f, ws = 0.0f;\n"
        "for (uint k = 0; k < K; ++k) { float wk = w[b * K + k]; ws += wk; acc += wk * table[(uint)idx[b * K + k] * D + d]; }\n"
        f"{fin_l}\n"
        "'''\n"
        f"_K = mx.fast.metal_kernel(name='{kname}', input_names=['table', 'idx', 'w'], output_names=['out'], source=_SRC)\n\n"
        f"def {fn_name}(table: mx.array, indices: mx.array, weights: mx.array) -> mx.array:\n"
        "    tc, ic, wc = mx.contiguous(table), mx.contiguous(indices), mx.contiguous(weights); b = ic.shape[0]; d = tc.shape[1]\n"
        "    tx = min(256, max(1, d))\n"
        "    return _K(inputs=[tc, ic, wc], grid=(((d + tx - 1) // tx) * tx, b, 1), threadgroup=(tx, 1, 1), output_shapes=[(b, d)], output_dtypes=[mx.float32])[0]\n"
    )
    return TaskSpec(
        tid, split, "metal", "perf_scan", fn_name,
        metal_prompt(tid, f"{fn_name}(table: mx.array, indices: mx.array, weights: mx.array) -> mx.array",
                     f"Fuse weighted embedding-bag gather-{'mean (`sum(w * table[idx]) / max(sum(w), 1e-8)`)' if is_mean else 'sum (`sum(w * table[idx])`)'} for float32 `table` `(V, D)`, int32 `indices` `(B, K)`, float32 `weights` `(B, K)` returning `(B, D)` without materializing `(B, K, D)` in memory.",
                     speed_target=1.8, speed_baseline="mx.compile gather-then-sum MLX", continuous_speed=True),
        _mk_eb, ref_eb,
        speed_bench=SpeedBenchSpec(
            make_args=lambda i: (
                mx.random.normal((4096, 1024), dtype=mx.float32, key=mx.random.key(seed * 10 + i)) * 0.2,
                mx.random.randint(0, 4096, (512, 64), dtype=mx.int32, key=mx.random.key(seed * 10 + 20 + i)),
                mx.random.uniform(0.1, 1.0, (512, 64), dtype=mx.float32, key=mx.random.key(seed * 10 + 40 + i)),
            ),
            ref_mlx=_ref_eb, target_speedup=1.8, min_speedup=1.00,
            baseline_label="mx.compile gather-then-sum MLX", continuous_reward=True,
            chain_arg_idx=0, n_buf=3, steps=6, rounds=4,
        ),
    )


# =============================================================================
# D. Shared-Memory Halo Stencils, Causal Conv1D (kq_kda_conv), Norms & FlashDecode (34 tasks)
# =============================================================================

def _build_halo_conv2d(tid: str, split: str, fn_name: str, kname: str, ksz: int, act: str, seed: int) -> TaskSpec:
    # ksz in (3, 5, 7), act in ("none", "relu", "silu", "gelu", "bias", "res")
    pad = ksz // 2
    tdim = 16 + 2 * pad
    tsize = tdim * tdim
    has_bias = act == "bias"
    has_res = act == "res"

    def _ref(x, w, *extra):
        y = mx.conv2d(x[None, :, :, None], w[None, :, :, None], padding=pad)[0, :, :, 0]
        if act == "none":
            return y
        if act == "relu":
            return mx.maximum(y, 0.0)
        if act == "relu2":
            r = mx.maximum(y, 0.0)
            return r * r
        if act == "tanh":
            return mx.tanh(y)
        if act == "silu":
            return y * mx.sigmoid(y)
        if act == "gelu":
            return 0.5 * y * (1.0 + mx.tanh(0.7978845608 * (y + 0.044715 * y * y * y)))
        if act == "bias":
            return y + extra[0]
        return y + extra[0]

    def _mk() -> list[dict[str, Any]]:
        g = rng(seed)
        cs = []
        for h, ws in [(ksz, ksz), (19, 23), (37, 29)]:
            x = g.standard_normal((h, ws)).astype(np.float32)
            k = g.standard_normal((ksz, ksz)).astype(np.float32) * (0.2 / ksz)
            xp = np.pad(x, ((pad, pad), (pad, pad)))
            y = sum(xp[dr:dr+h, dc:dc+ws] * k[dr, dc] for dr in range(ksz) for dc in range(ksz))
            ex = None
            if act == "relu":
                y = np.maximum(y, 0.0)
            elif act == "relu2":
                y = np.maximum(y, 0.0) ** 2
            elif act == "tanh":
                y = np.tanh(y)
            elif act == "silu":
                y = _np_silu(y)
            elif act == "gelu":
                y = _np_gelu(y)
            elif act == "bias":
                ex = float(g.uniform(-0.5, 0.5))
                y = y + ex
            elif act == "res":
                ex = g.standard_normal((h, ws)).astype(np.float32) * 0.3
                y = y + ex
            ar = [mx.array(x), mx.array(k)] + ([ex] if has_bias else ([mx.array(ex)] if has_res else []))
            cs.append({"args": tuple(ar), "expected": mx.array(y.astype(np.float32)), "rtol": 1e-4, "atol": 1e-4, "min_parallel_work": h * ws})
        return cs

    epi_m = {
        "none": "out[gy * W + gx] = acc;",
        "relu": "out[gy * W + gx] = metal::max(acc, 0.0f);",
        "relu2": "float r = metal::max(acc, 0.0f); out[gy * W + gx] = r * r;",
        "tanh": "out[gy * W + gx] = metal::tanh(acc);",
        "silu": "out[gy * W + gx] = acc / (1.0f + metal::exp(-acc));",
        "gelu": "out[gy * W + gx] = 0.5f * acc * (1.0f + metal::tanh(0.7978845608f * (acc + 0.044715f * acc * acc * acc)));",
        "bias": "out[gy * W + gx] = acc + cfg[0];",
        "res": "out[gy * W + gx] = acc + res[gy * W + gx];",
    }[act]
    in_k = ["x", "w"] + (["cfg"] if has_bias else (["res"] if has_res else []))
    sig = f"{fn_name}(x: mx.array, weight: mx.array{', bias: float' if has_bias else (', res: mx.array' if has_res else '')}) -> mx.array"
    in_py = "[xc, wc, mx.array([float(bias)], dtype=mx.float32)]" if has_bias else ("[xc, wc, mx.contiguous(res)]" if has_res else "[xc, wc]")
    ref = (
        "import mlx.core as mx\n\n"
        "_SRC = '''\n"
        "uint tx = thread_position_in_threadgroup.x, ty = thread_position_in_threadgroup.y;\n"
        "uint gx = threadgroup_position_in_grid.x * 16 + tx, gy = threadgroup_position_in_grid.y * 16 + ty;\n"
        "int H = (int)x_shape[0], W = (int)x_shape[1];\n"
        f"threadgroup float tile[{tdim}][{tdim}]; uint lid = ty * 16 + tx;\n"
        f"for (uint idx = lid; idx < {tsize}u; idx += 256) {{\n"
        f"    uint lr = idx / {tdim}u, lc = idx % {tdim}u;\n"
        f"    int sr = (int)(threadgroup_position_in_grid.y * 16) + (int)lr - {pad};\n"
        f"    int sc = (int)(threadgroup_position_in_grid.x * 16) + (int)lc - {pad};\n"
        "    tile[lr][lc] = (sr >= 0 && sr < H && sc >= 0 && sc < W) ? x[sr * W + sc] : 0.0f;\n"
        "}\n"
        "threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "if ((int)gy < H && (int)gx < W) {\n"
        f"    float acc = 0.0f; for (int dr = 0; dr < {ksz}; ++dr) for (int dc = 0; dc < {ksz}; ++dc) acc += tile[ty + dr][tx + dc] * w[dr * {ksz} + dc];\n"
        f"    {epi_m}\n"
        "}\n"
        "'''\n"
        f"_K = mx.fast.metal_kernel(name='{kname}', input_names={in_k!r}, output_names=['out'], source=_SRC)\n\n"
        f"def {sig}:\n"
        "    xc, wc = mx.contiguous(x), mx.contiguous(weight); h, w = xc.shape\n"
        f"    return _K(inputs={in_py}, grid=(((w + 15) // 16) * 16, ((h + 15) // 16) * 16, 1), threadgroup=(16, 16, 1), output_shapes=[(h, w)], output_dtypes=[mx.float32])[0]\n"
    )
    act_d = {"none": "", "relu": " + ReLU", "relu2": " + squared-ReLU", "tanh": " + tanh", "silu": " + SiLU", "gelu": " + tanh-GELU", "bias": " + scalar bias", "res": " + residual"}[act]
    tgt = 2.0 if ksz == 3 else 2.5
    return TaskSpec(
        tid, split, "metal", "perf_stencil", fn_name,
        metal_prompt(tid, sig, f"Fuse zero-padded same-size {ksz}x{ksz} 2D convolution{act_d} on float32 `(H, W)` with `weight` `({ksz}, {ksz})` using a 16x16 threadgroup loading a {tdim}x{tdim} `threadgroup` shared-memory halo tile.",
                     speed_target=tgt, speed_baseline=f"native mx.conv2d{act_d}", continuous_speed=True),
        _mk, ref, require_threadgroup_mem=True,
        speed_bench=SpeedBenchSpec(
            make_args=lambda i: tuple(
                [mx.random.normal((1024, 1024), dtype=mx.float32, key=mx.random.key(seed * 10 + i)),
                 mx.random.normal((ksz, ksz), dtype=mx.float32, key=mx.random.key(seed * 10 + 20 + i)) * (0.1 / ksz)]
                + ([0.25] if has_bias else ([mx.random.normal((1024, 1024), dtype=mx.float32, key=mx.random.key(seed * 10 + 40 + i)) * 0.2] if has_res else []))
            ),
            ref_mlx=_ref, target_speedup=tgt, min_speedup=1.00,
            baseline_label=f"native mx.conv2d{act_d}", continuous_reward=True,
            chain_arg_idx=1, n_buf=4, steps=6, rounds=4,
        ),
    )


def _build_halo_pool_or_sobel(tid: str, split: str, fn_name: str, kname: str, mode: str, seed: int) -> TaskSpec:
    # modes: "maxpool3", "avgpool3", "maxpool5", "avgpool5", "laplacian3", "dilated3"
    if mode == "laplacian3":
        _lap_w = mx.array([[0.0, -1.0, 0.0], [-1.0, 4.0, -1.0], [0.0, -1.0, 0.0]], dtype=mx.float32)

        def _ref(x):
            return mx.conv2d(x[None, :, :, None], _lap_w[None, :, :, None], padding=1)[0, :, :, 0]

        def _mk() -> list[dict[str, Any]]:
            g = rng(seed)
            cs = []
            for h, ws in [(3, 3), (19, 23), (37, 29)]:
                x = g.standard_normal((h, ws)).astype(np.float32)
                xp = np.pad(x, ((1, 1), (1, 1)))
                y = 4.0 * xp[1:1+h, 1:1+ws] - xp[0:h, 1:1+ws] - xp[2:2+h, 1:1+ws] - xp[1:1+h, 0:ws] - xp[1:1+h, 2:2+ws]
                cs.append({"args": (mx.array(x),), "expected": mx.array(y.astype(np.float32)), "rtol": 1e-4, "atol": 1e-4, "min_parallel_work": h * ws})
            return cs

        ref = (
            "import mlx.core as mx\n\n"
            "_SRC = '''\n"
            "uint tx = thread_position_in_threadgroup.x, ty = thread_position_in_threadgroup.y;\n"
            "uint gx = threadgroup_position_in_grid.x * 16 + tx, gy = threadgroup_position_in_grid.y * 16 + ty;\n"
            "int H = (int)x_shape[0], W = (int)x_shape[1]; threadgroup float tile[18][18]; uint lid = ty * 16 + tx;\n"
            "for (uint idx = lid; idx < 324u; idx += 256) { uint lr = idx / 18, lc = idx % 18; int sr = (int)(threadgroup_position_in_grid.y * 16) + (int)lr - 1, sc = (int)(threadgroup_position_in_grid.x * 16) + (int)lc - 1; tile[lr][lc] = (sr >= 0 && sr < H && sc >= 0 && sc < W) ? x[sr * W + sc] : 0.0f; }\n"
            "threadgroup_barrier(mem_flags::mem_threadgroup);\n"
            "if ((int)gy < H && (int)gx < W) { out[gy * W + gx] = 4.0f * tile[ty + 1][tx + 1] - tile[ty][tx + 1] - tile[ty + 2][tx + 1] - tile[ty + 1][tx] - tile[ty + 1][tx + 2]; }\n"
            "'''\n"
            f"_K = mx.fast.metal_kernel(name='{kname}', input_names=['x'], output_names=['out'], source=_SRC)\n\n"
            f"def {fn_name}(x: mx.array) -> mx.array:\n"
            "    xc = mx.contiguous(x); h, w = xc.shape\n"
            "    return _K(inputs=[xc], grid=(((w + 15) // 16) * 16, ((h + 15) // 16) * 16, 1), threadgroup=(16, 16, 1), output_shapes=[(h, w)], output_dtypes=[mx.float32])[0]\n"
        )
        return TaskSpec(
            tid, split, "metal", "perf_stencil", fn_name,
            metal_prompt(tid, f"{fn_name}(x: mx.array) -> mx.array",
                         "Implement a zero-padded 2D discrete 5-point Laplacian stencil `4*x[r,c] - x[r-1,c] - x[r+1,c] - x[r,c-1] - x[r,c+1]` on float32 `(H, W)` using an 18x18 `threadgroup` shared-memory halo tile.",
                         speed_target=2.0, speed_baseline="native mx.conv2d Laplacian", continuous_speed=True),
            _mk, ref, require_threadgroup_mem=True,
            speed_bench=SpeedBenchSpec(
                make_args=lambda i: (mx.random.normal((1024, 1024), key=mx.random.key(seed*10+i)),),
                ref_mlx=_ref, target_speedup=2.0, min_speedup=1.00,
                baseline_label="native mx.conv2d Laplacian", continuous_reward=True, chain_arg_idx=0, n_buf=4, steps=6, rounds=4,
            ),
        )

    if mode == "dilated3":
        def _ref(x, w):
            return mx.conv2d(x[None, :, :, None], w[None, :, :, None], padding=2, dilation=2)[0, :, :, 0]

        def _mk() -> list[dict[str, Any]]:
            g = rng(seed)
            cs = []
            for h, ws in [(5, 5), (19, 23), (37, 29)]:
                x = g.standard_normal((h, ws)).astype(np.float32)
                w = g.standard_normal((3, 3)).astype(np.float32) * 0.2
                xp = np.pad(x, ((2, 2), (2, 2)))
                y = sum(xp[dr*2:dr*2+h, dc*2:dc*2+ws] * w[dr, dc] for dr in range(3) for dc in range(3))
                cs.append({"args": (mx.array(x), mx.array(w)), "expected": mx.array(y.astype(np.float32)), "rtol": 1e-4, "atol": 1e-4, "min_parallel_work": h * ws})
            return cs

        ref = (
            "import mlx.core as mx\n\n"
            "_SRC = '''\n"
            "uint tx = thread_position_in_threadgroup.x, ty = thread_position_in_threadgroup.y;\n"
            "uint gx = threadgroup_position_in_grid.x * 16 + tx, gy = threadgroup_position_in_grid.y * 16 + ty;\n"
            "int H = (int)x_shape[0], W = (int)x_shape[1]; threadgroup float tile[20][20]; uint lid = ty * 16 + tx;\n"
            "for (uint idx = lid; idx < 400u; idx += 256) { uint lr = idx / 20, lc = idx % 20; int sr = (int)(threadgroup_position_in_grid.y * 16) + (int)lr - 2, sc = (int)(threadgroup_position_in_grid.x * 16) + (int)lc - 2; tile[lr][lc] = (sr >= 0 && sr < H && sc >= 0 && sc < W) ? x[sr * W + sc] : 0.0f; }\n"
            "threadgroup_barrier(mem_flags::mem_threadgroup);\n"
            "if ((int)gy < H && (int)gx < W) { float acc = 0.0f; for (int dr = 0; dr < 3; ++dr) for (int dc = 0; dc < 3; ++dc) acc += tile[ty + dr * 2][tx + dc * 2] * w[dr * 3 + dc]; out[gy * W + gx] = acc; }\n"
            "'''\n"
            f"_K = mx.fast.metal_kernel(name='{kname}', input_names=['x', 'w'], output_names=['out'], source=_SRC)\n\n"
            f"def {fn_name}(x: mx.array, weight: mx.array) -> mx.array:\n"
            "    xc, wc = mx.contiguous(x), mx.contiguous(weight); h, w = xc.shape\n"
            "    return _K(inputs=[xc, wc], grid=(((w + 15) // 16) * 16, ((h + 15) // 16) * 16, 1), threadgroup=(16, 16, 1), output_shapes=[(h, w)], output_dtypes=[mx.float32])[0]\n"
        )
        return TaskSpec(
            tid, split, "metal", "perf_stencil", fn_name,
            metal_prompt(tid, f"{fn_name}(x: mx.array, weight: mx.array) -> mx.array",
                         "Implement dilation-2 same-size 3x3 2D convolution (padding=2) on float32 `(H, W)` with `weight` `(3, 3)` using a 20x20 `threadgroup` shared-memory halo tile.",
                         speed_target=2.5, speed_baseline="native mx.conv2d dilation=2", continuous_speed=True),
            _mk, ref, require_threadgroup_mem=True,
            speed_bench=SpeedBenchSpec(
                make_args=lambda i: (mx.random.normal((1024, 1024), key=mx.random.key(seed*10+i)), mx.random.normal((3, 3), key=mx.random.key(seed*10+20+i))*0.1),
                ref_mlx=_ref, target_speedup=2.5, min_speedup=1.00,
                baseline_label="native mx.conv2d dilation=2", continuous_reward=True, chain_arg_idx=1, n_buf=4, steps=6, rounds=4,
            ),
        )

    # maxpool3, avgpool3, maxpool5, avgpool5 (same-size stride-1 pooling with halo tile vs mx.compile slice loop!)
    is_max = "max" in mode
    ksz = 5 if "5" in mode else 3
    pad = ksz // 2
    tdim = 16 + 2 * pad
    tsize = tdim * tdim
    fill_v = -1e30 if is_max else 0.0

    def _ref_p(x):
        h, w = x.shape
        xp = mx.pad(x, ((pad, pad), (pad, pad)), constant_values=fill_v)
        if is_max:
            acc = xp[:h, :w]
            for dr in range(ksz):
                for dc in range(ksz):
                    acc = mx.maximum(acc, xp[dr:dr+h, dc:dc+w])
            return acc
        acc = mx.zeros_like(x)
        for dr in range(ksz):
            for dc in range(ksz):
                acc = acc + xp[dr:dr+h, dc:dc+w]
        return acc / float(ksz * ksz)

    def _mk_p() -> list[dict[str, Any]]:
        g = rng(seed)
        cs = []
        for h, ws in [(ksz, ksz), (19, 23), (37, 29)]:
            x = g.standard_normal((h, ws)).astype(np.float32)
            xp = np.pad(x, ((pad, pad), (pad, pad)), constant_values=fill_v)
            if is_max:
                y = np.full((h, ws), -1e30, dtype=np.float32)
                for dr in range(ksz):
                    for dc in range(ksz):
                        y = np.maximum(y, xp[dr:dr+h, dc:dc+ws])
            else:
                y = sum(xp[dr:dr+h, dc:dc+ws] for dr in range(ksz) for dc in range(ksz)) / float(ksz * ksz)
            cs.append({"args": (mx.array(x),), "expected": mx.array(y.astype(np.float32)), "rtol": 1e-4, "atol": 1e-4, "min_parallel_work": h * ws})
        return cs

    pad_s = "-1e30f" if is_max else "0.0f"
    loop_s = (
        f"float acc = -1e30f; for (int dr = 0; dr < {ksz}; ++dr) for (int dc = 0; dc < {ksz}; ++dc) acc = metal::max(acc, tile[ty+dr][tx+dc]); out[gy*W+gx] = acc;"
        if is_max else
        f"float acc = 0.0f; for (int dr = 0; dr < {ksz}; ++dr) for (int dc = 0; dc < {ksz}; ++dc) acc += tile[ty+dr][tx+dc]; out[gy*W+gx] = acc * {1.0/(ksz*ksz)!r}f;"
    )
    ref_p = (
        "import mlx.core as mx\n\n"
        "_SRC = '''\n"
        "uint tx = thread_position_in_threadgroup.x, ty = thread_position_in_threadgroup.y;\n"
        "uint gx = threadgroup_position_in_grid.x * 16 + tx, gy = threadgroup_position_in_grid.y * 16 + ty;\n"
        f"int H = (int)x_shape[0], W = (int)x_shape[1]; threadgroup float tile[{tdim}][{tdim}]; uint lid = ty * 16 + tx;\n"
        f"for (uint idx = lid; idx < {tsize}u; idx += 256) {{ uint lr = idx / {tdim}u, lc = idx % {tdim}u; int sr = (int)(threadgroup_position_in_grid.y * 16) + (int)lr - {pad}, sc = (int)(threadgroup_position_in_grid.x * 16) + (int)lc - {pad}; tile[lr][lc] = (sr >= 0 && sr < H && sc >= 0 && sc < W) ? x[sr * W + sc] : {pad_s}; }}\n"
        "threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        f"if ((int)gy < H && (int)gx < W) {{ {loop_s} }}\n"
        "'''\n"
        f"_K = mx.fast.metal_kernel(name='{kname}', input_names=['x'], output_names=['out'], source=_SRC)\n\n"
        f"def {fn_name}(x: mx.array) -> mx.array:\n"
        "    xc = mx.contiguous(x); h, w = xc.shape\n"
        "    return _K(inputs=[xc], grid=(((w + 15) // 16) * 16, ((h + 15) // 16) * 16, 1), threadgroup=(16, 16, 1), output_shapes=[(h, w)], output_dtypes=[mx.float32])[0]\n"
    )
    tgt_p = 1.15 if ksz == 5 else 1.05
    return TaskSpec(
        tid, split, "metal", "perf_stencil", fn_name,
        metal_prompt(tid, f"{fn_name}(x: mx.array) -> mx.array",
                     f"Implement stride-1 same-size {ksz}x{ksz} 2D {'max pooling (pad=-1e30)' if is_max else 'average pooling (zero-padded, divide by ' + str(ksz*ksz) + ')'} on float32 `(H, W)` using a {tdim}x{tdim} `threadgroup` shared-memory halo tile.",
                     speed_target=tgt_p, speed_baseline="mx.compile MLX pooling", continuous_speed=True),
        _mk_p, ref_p, require_threadgroup_mem=True,
        speed_bench=SpeedBenchSpec(
            make_args=lambda i: (mx.random.normal((1024, 1024), key=mx.random.key(seed * 10 + i)),),
            ref_mlx=_ref_p, target_speedup=tgt_p, min_speedup=1.00,
            baseline_label="mx.compile MLX pooling", continuous_reward=True, chain_arg_idx=0, n_buf=4, steps=4, rounds=4,
        ),
    )


def _build_causal_conv1d_perf(tid: str, split: str, fn_name: str, kname: str, width: int, act: str, seed: int) -> TaskSpec:
    # kq_kda_conv / Mamba / Qwen3.5 GDN causal depthwise conv1d vs native mx.conv1d!
    has_bias = act == "bias_silu"
    has_silu = act in ("silu", "bias_silu")

    def _ref(x, w, *extra):
        xp = mx.pad(x, ((0, 0), (width - 1, 0), (0, 0)))
        y = mx.conv1d(xp, w.T[:, :, None], groups=x.shape[2])
        if has_bias:
            y = y + extra[0][None, None, :]
        return (y * mx.sigmoid(y)) if has_silu else y

    def _mk() -> list[dict[str, Any]]:
        g = rng(seed)
        cs = []
        for b, t, c in [(1, 7, 16), (2, 37, 32), (2, 65, 64)]:
            x = g.standard_normal((b, t, c)).astype(np.float32) * 0.4
            w = g.standard_normal((width, c)).astype(np.float32) * 0.3
            xp = np.pad(x, ((0, 0), (width - 1, 0), (0, 0)))
            y = sum(xp[:, k:k+t, :] * w[None, k:k+1, :] for k in range(width))
            bi = g.standard_normal((c,)).astype(np.float32) * 0.2 if has_bias else None
            if has_bias:
                y = y + bi[None, None, :]
            if has_silu:
                y = _np_silu(y)
            ar = (mx.array(x), mx.array(w), mx.array(bi)) if has_bias else (mx.array(x), mx.array(w))
            cs.append({"args": ar, "expected": mx.array(y.astype(np.float32)), "rtol": 1e-3, "atol": 1e-3, "min_parallel_work": b * t * c})
        return cs

    in_k = ["x", "w", "bias"] if has_bias else ["x", "w"]
    sig = f"{fn_name}(x: mx.array, weight: mx.array{', bias: mx.array' if has_bias else ''}) -> mx.array"
    in_py = "[xc, wc, mx.contiguous(bias)]" if has_bias else "[xc, wc]"
    ep_l = "acc += bias[c]; out[(b * T + t) * C + c] = acc / (1.0f + metal::exp(-acc));" if has_bias else ("out[(b * T + t) * C + c] = acc / (1.0f + metal::exp(-acc));" if has_silu else "out[(b * T + t) * C + c] = acc;")
    ref = (
        "import mlx.core as mx\n\n"
        "_SRC = '''\n"
        "uint c = thread_position_in_grid.x, t = thread_position_in_grid.y, b = thread_position_in_grid.z;\n"
        "uint T = x_shape[1], C = x_shape[2]; if (t >= T || c >= C) return;\n"
        "float acc = 0.0f;\n"
        f"for (uint k = 0; k < {width}u; ++k) {{ int ti = (int)t - ({width - 1} - (int)k); if (ti >= 0) acc += x[(b * T + (uint)ti) * C + c] * w[k * C + c]; }}\n"
        f"{ep_l}\n"
        "'''\n"
        f"_K = mx.fast.metal_kernel(name='{kname}', input_names={in_k!r}, output_names=['out'], source=_SRC)\n\n"
        f"def {sig}:\n"
        "    xc, wc = mx.contiguous(x), mx.contiguous(weight); b, t, c = xc.shape; tx, ty = min(32, max(1, c)), min(8, max(1, t))\n"
        f"    return _K(inputs={in_py}, grid=(((c + tx - 1) // tx) * tx, ((t + ty - 1) // ty) * ty, b), threadgroup=(tx, ty, 1), output_shapes=[(b, t, c)], output_dtypes=[mx.float32])[0]\n"
    )
    return TaskSpec(
        tid, split, "metal", "perf_stencil", fn_name,
        metal_prompt(tid, sig, f"Fuse Mamba/GDN causal depthwise 1D convolution (`width={width}`, zero-padded left){' + bias + SiLU' if has_bias else (' + SiLU' if has_silu else '')} on float32 `x` `(B, T, C)` and `weight` `({width}, C)` in one coalesced Metal kernel.",
                     speed_target=1.10, speed_baseline="native mx.conv1d", continuous_speed=True),
        _mk, ref,
        speed_bench=SpeedBenchSpec(
            make_args=lambda i: tuple(
                [mx.random.normal((4, 512, 1024), key=mx.random.key(seed * 10 + i)) * 0.2,
                 mx.random.normal((width, 1024), key=mx.random.key(seed * 10 + 20 + i)) * 0.2]
                + ([mx.random.normal((1024,), key=mx.random.key(seed * 10 + 40 + i)) * 0.1] if has_bias else [])
            ),
            ref_mlx=_ref, target_speedup=1.10, min_speedup=1.00,
            baseline_label="native mx.conv1d", continuous_reward=True, chain_arg_idx=0, n_buf=4, steps=6, rounds=4,
        ),
    )


def _build_norm_or_softmax_perf(tid: str, split: str, fn_name: str, kname: str, mode: str, seed: int) -> TaskSpec:
    # modes: "add_rmsnorm", "rmsnorm_bias", "layernorm", "add_layernorm", "l2norm", "temp_softmax", "log_softmax", "welford_mv", "group_rmsnorm8", "hc_mix4"
    if mode == "hc_mix4":
        # kq_hc_lowrank inspired: 4-stream residual mix vs naive 1-thread-per-token Metal baseline
        bl_k = _get_bl(
            f"bl_{kname}", ["x", "h"], ["out"],
            "uint m = thread_position_in_grid.x; uint M = x_shape[0], D = x_shape[2]; if (m >= M) return;\n"
            "for (uint s = 0; s < 4; ++s) for (uint d = 0; d < D; ++d) {\n"
            "    float acc = 0.0f; for (uint k = 0; k < 4; ++k) acc += h[(m * 4 + s) * 4 + k] * x[(m * 4 + k) * D + d];\n"
            "    out[(m * 4 + s) * D + d] = acc;\n"
            "}\n",
        )
        def bl_fn(x, h):
            return bl_k(inputs=[x, h], grid=(((x.shape[0] + 63) // 64) * 64, 1, 1), threadgroup=(64, 1, 1), output_shapes=[x.shape], output_dtypes=[mx.float32])[0]

        def _mk_hc() -> list[dict[str, Any]]:
            g = rng(seed)
            cs = []
            for m, d in [(1, 13), (11, 67), (7, 256)]:
                x = g.standard_normal((m, 4, d)).astype(np.float32) * 0.4
                h = g.standard_normal((m, 4, 4)).astype(np.float32) * 0.4
                cs.append({"args": (mx.array(x), mx.array(h)), "expected": mx.array(np.einsum("bsk,bkd->bsd", h, x).astype(np.float32)), "rtol": 1e-4, "atol": 1e-4, "min_parallel_work": m * 4 * d})
            return cs

        ref_hc = (
            "import mlx.core as mx\n\n"
            "_SRC = '''\n"
            "uint d = thread_position_in_grid.x, m = thread_position_in_grid.y;\n"
            "uint M = x_shape[0], D = x_shape[2]; if (m >= M || d >= D) return;\n"
            "float x0 = x[(m * 4 + 0) * D + d], x1 = x[(m * 4 + 1) * D + d], x2 = x[(m * 4 + 2) * D + d], x3 = x[(m * 4 + 3) * D + d];\n"
            "for (uint s = 0; s < 4; ++s) {\n"
            "    uint hb = (m * 4 + s) * 4;\n"
            "    out[(m * 4 + s) * D + d] = h[hb] * x0 + h[hb + 1] * x1 + h[hb + 2] * x2 + h[hb + 3] * x3;\n"
            "}\n"
            "'''\n"
            f"_K = mx.fast.metal_kernel(name='{kname}', input_names=['x', 'h'], output_names=['out'], source=_SRC)\n\n"
            f"def {fn_name}(x: mx.array, h: mx.array) -> mx.array:\n"
            "    xc, hc = mx.contiguous(x), mx.contiguous(h); m, _, d = xc.shape; tx = min(256, max(1, d))\n"
            "    return _K(inputs=[xc, hc], grid=(((d + tx - 1) // tx) * tx, m, 1), threadgroup=(tx, 1, 1), output_shapes=[(m, 4, d)], output_dtypes=[mx.float32])[0]\n"
        )
        return TaskSpec(
            tid, split, "metal", "perf_stencil", fn_name,
            metal_prompt(tid, f"{fn_name}(x: mx.array, h: mx.array) -> mx.array",
                         "Implement 4-stream Hyper-Connections residual mix `out[m, s, d] = sum_{k=0..3} h[m, s, k] * x[m, k, d]` on float32 `x` `(M, 4, D)` and `h` `(M, 4, 4)` with coalesced threads across `D` caching all 4 streams in registers.",
                         speed_target=5.0, speed_baseline="naive 1-thread-per-token Metal HC mix", continuous_speed=True),
            _mk_hc, ref_hc,
            speed_bench=SpeedBenchSpec(
                make_args=lambda i: (mx.random.normal((256, 4, 4096), key=mx.random.key(seed*10+i))*0.2, mx.random.normal((256, 4, 4), key=mx.random.key(seed*10+20+i))*0.2),
                ref_mlx=bl_fn, target_speedup=5.0, min_speedup=1.00,
                baseline_label="naive 1-thread-per-token Metal HC mix", continuous_reward=True, compile_ref=False, chain_arg_idx=0, n_buf=3, steps=6, rounds=4,
            ),
        )

    # Row-parallel norms / softmaxes on (256, 4096) vs naive serial-row Metal baseline!
    if mode in ("add_rmsnorm", "add_layernorm"):
        is_ln = mode == "add_layernorm"
        bl_k = _get_bl(
            f"bl_{kname}", ["x", "r", "w", "cfg"], ["out"],
            "uint row = thread_position_in_grid.x; uint M = x_shape[0], D = x_shape[1]; if (row >= M) return;\n"
            "uint base = row * D; float s1 = 0.0f, s2 = 0.0f;\n"
            "for (uint c = 0; c < D; ++c) { float h = x[base + c] + r[base + c]; s1 += h; s2 += h * h; }\n"
            + ("float mu = s1 / (float)D, inv = metal::rsqrt(metal::max(0.0f, s2 / (float)D - mu * mu) + cfg[0]);\n"
               "for (uint c = 0; c < D; ++c) out[base + c] = (x[base + c] + r[base + c] - mu) * inv * w[c];\n"
               if is_ln else
               "float inv = metal::rsqrt(s2 / (float)D + cfg[0]);\n"
               "for (uint c = 0; c < D; ++c) out[base + c] = (x[base + c] + r[base + c]) * inv * w[c];\n"),
        )
        def bl_fn(x, r, w, eps=1e-06):
            return bl_k(inputs=[x, r, w, mx.array([float(eps)], dtype=mx.float32)], grid=(((x.shape[0] + 63) // 64) * 64, 1, 1), threadgroup=(64, 1, 1), output_shapes=[x.shape], output_dtypes=[mx.float32])[0]

        def _mk_ar() -> list[dict[str, Any]]:
            g = rng(seed)
            cs = []
            for m, d in [(1, 7), (13, 137), (7, 512)]:
                x, r, w = g.standard_normal((m, d)).astype(np.float32), g.standard_normal((m, d)).astype(np.float32), g.uniform(0.5, 1.5, (d,)).astype(np.float32)
                h = x + r
                y = ((h - h.mean(-1, keepdims=True)) / np.sqrt(h.var(-1, keepdims=True) + 1e-6) * w[None, :]) if is_ln else (h / np.sqrt(np.mean(h * h, axis=-1, keepdims=True) + 1e-6) * w[None, :])
                cs.append({"args": (mx.array(x), mx.array(r), mx.array(w), 1e-6), "expected": mx.array(y.astype(np.float32)), "rtol": 1e-3, "atol": 1e-3, "min_parallel_work": m * d, "reduce_dim": d})
            return cs

        ref_ar = (
            "import mlx.core as mx\n\n"
            "_SRC = '''\n"
            "uint row = threadgroup_position_in_grid.x, lid = thread_position_in_threadgroup.x, tgs = threads_per_threadgroup.x;\n"
            "uint D = x_shape[1], base = row * D; float s1 = 0.0f, s2 = 0.0f;\n"
            "for (uint c = lid; c < D; c += tgs) { float h = x[base + c] + r[base + c]; s1 += h; s2 += h * h; }\n"
            "s1 = simd_sum(s1); s2 = simd_sum(s2); threadgroup float m1[8], m2[8]; uint sg = lid >> 5, lane = lid & 31, nsg = (tgs + 31) >> 5;\n"
            "if (lane == 0) { m1[sg] = s1; m2[sg] = s2; } threadgroup_barrier(mem_flags::mem_threadgroup);\n"
            "float t1 = 0.0f, t2 = 0.0f; for (uint i = 0; i < nsg; ++i) { t1 += m1[i]; t2 += m2[i]; }\n"
            + ("float mu = t1 / (float)D, inv = metal::rsqrt(metal::max(0.0f, t2 / (float)D - mu * mu) + cfg[0]);\n"
               "for (uint c = lid; c < D; c += tgs) out[base + c] = (x[base + c] + r[base + c] - mu) * inv * w[c];\n"
               if is_ln else
               "float inv = metal::rsqrt(t2 / (float)D + cfg[0]);\n"
               "for (uint c = lid; c < D; c += tgs) out[base + c] = (x[base + c] + r[base + c]) * inv * w[c];\n")
            + "'''\n"
            f"_K = mx.fast.metal_kernel(name='{kname}', input_names=['x', 'r', 'w', 'cfg'], output_names=['out'], source=_SRC)\n\n"
            f"def {fn_name}(x: mx.array, residual: mx.array, weight: mx.array, eps: float = 1e-6) -> mx.array:\n"
            "    xc, rc, wc = mx.contiguous(x), mx.contiguous(residual), mx.contiguous(weight); m, d = xc.shape\n"
            "    tg = min(256, max(32, ((d + 31) // 32) * 32))\n"
            "    return _K(inputs=[xc, rc, wc, mx.array([float(eps)], dtype=mx.float32)], grid=(m * tg, 1, 1), threadgroup=(tg, 1, 1), output_shapes=[(m, d)], output_dtypes=[mx.float32])[0]\n"
        )
        nm = "LayerNorm" if is_ln else "RMSNorm"
        return TaskSpec(
            tid, split, "metal", "perf_stencil", fn_name,
            metal_prompt(tid, f"{fn_name}(x: mx.array, residual: mx.array, weight: mx.array, eps: float = 1e-6) -> mx.array",
                         f"Fuse residual addition `h = x + residual` with row-wise {nm} `* weight` on float32 `(M, D)` using parallel SIMD/threadgroup reduction.",
                         speed_target=3.0, speed_baseline=f"naive serial-row Metal Add+{nm}", continuous_speed=True),
            _mk_ar, ref_ar, require_parallel_reduce=True,
            speed_bench=SpeedBenchSpec(
                make_args=lambda i: (mx.random.normal((256, 4096), key=mx.random.key(seed*10+i)), mx.random.normal((256, 4096), key=mx.random.key(seed*10+20+i)), mx.random.uniform(0.5, 1.5, (4096,), key=mx.random.key(seed*10+40+i)), 1e-6),
                ref_mlx=bl_fn, target_speedup=3.0, min_speedup=1.00,
                baseline_label=f"naive serial-row Metal Add+{nm}", continuous_reward=True, compile_ref=False, chain_arg_idx=0, n_buf=4, steps=6, rounds=4,
            ),
        )

    if mode in ("layernorm", "rmsnorm_bias"):
        is_ln = mode == "layernorm"
        bl_k = _get_bl(
            f"bl_{kname}", ["x", "w", "b", "cfg"], ["out"],
            "uint row = thread_position_in_grid.x; uint M = x_shape[0], D = x_shape[1]; if (row >= M) return;\n"
            "uint base = row * D; float s1 = 0.0f, s2 = 0.0f; for (uint c = 0; c < D; ++c) { float v = x[base + c]; s1 += v; s2 += v * v; }\n"
            + ("float mu = s1 / (float)D, inv = metal::rsqrt(metal::max(0.0f, s2 / (float)D - mu * mu) + cfg[0]);\n"
               "for (uint c = 0; c < D; ++c) out[base + c] = (x[base + c] - mu) * inv * w[c] + b[c];\n"
               if is_ln else
               "float inv = metal::rsqrt(s2 / (float)D + cfg[0]);\n"
               "for (uint c = 0; c < D; ++c) out[base + c] = x[base + c] * inv * w[c] + b[c];\n"),
        )
        def bl_fn(x, w, b, eps=1e-06):
            return bl_k(inputs=[x, w, b, mx.array([float(eps)], dtype=mx.float32)], grid=(((x.shape[0] + 63) // 64) * 64, 1, 1), threadgroup=(64, 1, 1), output_shapes=[x.shape], output_dtypes=[mx.float32])[0]

        def _mk_lb() -> list[dict[str, Any]]:
            g = rng(seed)
            cs = []
            for m, d in [(1, 7), (13, 137), (7, 512)]:
                x, w, b = g.standard_normal((m, d)).astype(np.float32), g.uniform(0.5, 1.5, (d,)).astype(np.float32), g.standard_normal((d,)).astype(np.float32) * 0.2
                y = ((x - x.mean(-1, keepdims=True)) / np.sqrt(x.var(-1, keepdims=True) + 1e-6) * w[None, :] + b[None, :]) if is_ln else (x / np.sqrt(np.mean(x*x, axis=-1, keepdims=True) + 1e-6) * w[None, :] + b[None, :])
                cs.append({"args": (mx.array(x), mx.array(w), mx.array(b), 1e-6), "expected": mx.array(y.astype(np.float32)), "rtol": 1e-3, "atol": 1e-3, "min_parallel_work": m * d, "reduce_dim": d})
            return cs

        ref_lb = (
            "import mlx.core as mx\n\n"
            "_SRC = '''\n"
            "uint row = threadgroup_position_in_grid.x, lid = thread_position_in_threadgroup.x, tgs = threads_per_threadgroup.x;\n"
            "uint D = x_shape[1], base = row * D; float s1 = 0.0f, s2 = 0.0f;\n"
            "for (uint c = lid; c < D; c += tgs) { float v = x[base + c]; s1 += v; s2 += v * v; }\n"
            "s1 = simd_sum(s1); s2 = simd_sum(s2); threadgroup float m1[8], m2[8]; uint sg = lid >> 5, lane = lid & 31, nsg = (tgs + 31) >> 5;\n"
            "if (lane == 0) { m1[sg] = s1; m2[sg] = s2; } threadgroup_barrier(mem_flags::mem_threadgroup);\n"
            "float t1 = 0.0f, t2 = 0.0f; for (uint i = 0; i < nsg; ++i) { t1 += m1[i]; t2 += m2[i]; }\n"
            + ("float mu = t1 / (float)D, inv = metal::rsqrt(metal::max(0.0f, t2 / (float)D - mu * mu) + cfg[0]);\n"
               "for (uint c = lid; c < D; c += tgs) out[base + c] = (x[base + c] - mu) * inv * w[c] + b[c];\n"
               if is_ln else
               "float inv = metal::rsqrt(t2 / (float)D + cfg[0]);\n"
               "for (uint c = lid; c < D; c += tgs) out[base + c] = x[base + c] * inv * w[c] + b[c];\n")
            + "'''\n"
            f"_K = mx.fast.metal_kernel(name='{kname}', input_names=['x', 'w', 'b', 'cfg'], output_names=['out'], source=_SRC)\n\n"
            f"def {fn_name}(x: mx.array, weight: mx.array, bias: mx.array, eps: float = 1e-6) -> mx.array:\n"
            "    xc, wc, bc = mx.contiguous(x), mx.contiguous(weight), mx.contiguous(bias); m, d = xc.shape\n"
            "    tg = min(256, max(32, ((d + 31) // 32) * 32))\n"
            "    return _K(inputs=[xc, wc, bc, mx.array([float(eps)], dtype=mx.float32)], grid=(m * tg, 1, 1), threadgroup=(tg, 1, 1), output_shapes=[(m, d)], output_dtypes=[mx.float32])[0]\n"
        )
        nm = "LayerNorm" if is_ln else "RMSNorm+bias"
        return TaskSpec(
            tid, split, "metal", "perf_stencil", fn_name,
            metal_prompt(tid, f"{fn_name}(x: mx.array, weight: mx.array, bias: mx.array, eps: float = 1e-6) -> mx.array",
                         f"Compute row-wise {nm} on float32 `(M, D)` with `weight` and `bias` `(D,)` using parallel SIMD/threadgroup reduction.",
                         speed_target=2.5, speed_baseline=f"naive serial-row Metal {nm}", continuous_speed=True),
            _mk_lb, ref_lb, require_parallel_reduce=True,
            speed_bench=SpeedBenchSpec(
                make_args=lambda i: (mx.random.normal((256, 4096), key=mx.random.key(seed*10+i)), mx.random.uniform(0.5, 1.5, (4096,), key=mx.random.key(seed*10+20+i)), mx.random.normal((4096,), key=mx.random.key(seed*10+40+i))*0.1, 1e-6),
                ref_mlx=bl_fn, target_speedup=2.5, min_speedup=1.00,
                baseline_label=f"naive serial-row Metal {nm}", continuous_reward=True, compile_ref=False, chain_arg_idx=0, n_buf=4, steps=6, rounds=4,
            ),
        )

    # l2norm, temp_softmax, log_softmax, welford_mv, group_rmsnorm8
    if mode == "welford_mv":
        bl_k = _get_bl(
            f"bl_{kname}", ["x"], ["om", "ov"],
            "uint row = thread_position_in_grid.x; uint M = x_shape[0], D = x_shape[1]; if (row >= M) return;\n"
            "uint base = row * D; float s1 = 0.0f, s2 = 0.0f; for (uint c = 0; c < D; ++c) { float v = x[base + c]; s1 += v; s2 += v * v; }\n"
            "float mu = s1 / (float)D; om[row] = mu; ov[row] = metal::max(0.0f, s2 / (float)D - mu * mu);\n",
        )
        def bl_fn(x):
            return tuple(bl_k(inputs=[x], grid=(((x.shape[0] + 63) // 64) * 64, 1, 1), threadgroup=(64, 1, 1), output_shapes=[(x.shape[0],), (x.shape[0],)], output_dtypes=[mx.float32, mx.float32]))

        def _mk_wm() -> list[dict[str, Any]]:
            g = rng(seed)
            return [{"args": (mx.array(x := g.standard_normal((m, d)).astype(np.float32)),), "expected": (mx.array(x.mean(-1).astype(np.float32)), mx.array(x.var(-1).astype(np.float32))), "rtol": 1e-3, "atol": 1e-3, "min_parallel_work": m * d, "reduce_dim": d} for m, d in [(1, 7), (13, 137), (7, 512)]]

        ref_wm = (
            "import mlx.core as mx\n\n"
            "_SRC = '''\n"
            "uint row = threadgroup_position_in_grid.x, lid = thread_position_in_threadgroup.x, tgs = threads_per_threadgroup.x;\n"
            "uint D = x_shape[1], base = row * D; float s1 = 0.0f, s2 = 0.0f;\n"
            "for (uint c = lid; c < D; c += tgs) { float v = x[base + c]; s1 += v; s2 += v * v; }\n"
            "s1 = simd_sum(s1); s2 = simd_sum(s2); threadgroup float m1[8], m2[8]; uint sg = lid >> 5, lane = lid & 31, nsg = (tgs + 31) >> 5;\n"
            "if (lane == 0) { m1[sg] = s1; m2[sg] = s2; } threadgroup_barrier(mem_flags::mem_threadgroup);\n"
            "if (lid == 0) { float t1 = 0.0f, t2 = 0.0f; for (uint i = 0; i < nsg; ++i) { t1 += m1[i]; t2 += m2[i]; } float mu = t1 / (float)D; om[row] = mu; ov[row] = metal::max(0.0f, t2 / (float)D - mu * mu); }\n"
            "'''\n"
            f"_K = mx.fast.metal_kernel(name='{kname}', input_names=['x'], output_names=['om', 'ov'], source=_SRC)\n\n"
            f"def {fn_name}(x: mx.array) -> tuple[mx.array, mx.array]:\n"
            "    xc = mx.contiguous(x); m, d = xc.shape; tg = min(256, max(32, ((d + 31) // 32) * 32))\n"
            "    om, ov = _K(inputs=[xc], grid=(m * tg, 1, 1), threadgroup=(tg, 1, 1), output_shapes=[(m,), (m,)], output_dtypes=[mx.float32, mx.float32])\n"
            "    return om, ov\n"
        )
        return TaskSpec(
            tid, split, "metal", "perf_stencil", fn_name,
            metal_prompt(tid, f"{fn_name}(x: mx.array) -> tuple[mx.array, mx.array]",
                         "Compute row-wise `(mean, variance)` on float32 `(M, D)` in a single pass using parallel SIMD/threadgroup reduction.",
                         speed_target=2.5, speed_baseline="naive serial-row Metal mean+var", continuous_speed=True),
            _mk_wm, ref_wm, require_parallel_reduce=True,
            speed_bench=SpeedBenchSpec(
                make_args=lambda i: (mx.random.normal((256, 4096), key=mx.random.key(seed * 10 + i)),),
                ref_mlx=bl_fn, target_speedup=2.5, min_speedup=1.00,
                baseline_label="naive serial-row Metal mean+var", continuous_reward=True, compile_ref=False, chain_arg_idx=0, n_buf=4, steps=6, rounds=4,
            ),
        )

    # l2norm, temp_softmax, log_softmax, group_rmsnorm8
    if mode == "temp_softmax":
        bl_k = _get_bl(
            f"bl_{kname}", ["x", "cfg"], ["out"],
            "uint row = thread_position_in_grid.x; uint M = x_shape[0], D = x_shape[1]; if (row >= M) return;\n"
            "uint base = row * D; float it = 1.0f / cfg[0], m = -INFINITY; for (uint c = 0; c < D; ++c) m = metal::max(m, x[base+c]*it);\n"
            "float s = 0.0f; for (uint c = 0; c < D; ++c) s += metal::exp(x[base+c]*it - m);\n"
            "for (uint c = 0; c < D; ++c) out[base+c] = metal::exp(x[base+c]*it - m) / s;\n",
        )
        def bl_fn(x, t=1.0):
            return bl_k(inputs=[x, mx.array([float(t)], dtype=mx.float32)], grid=(((x.shape[0]+63)//64)*64, 1, 1), threadgroup=(64, 1, 1), output_shapes=[x.shape], output_dtypes=[mx.float32])[0]

        def _mk_ts() -> list[dict[str, Any]]:
            g = rng(seed)
            return [{"args": (mx.array(x := g.standard_normal((m, d)).astype(np.float32)*2.0), t), "expected": mx.softmax(mx.array(x) / t, axis=-1), "rtol": 1e-4, "atol": 1e-4, "min_parallel_work": m*d, "reduce_dim": d} for (m, d), t in zip([(1, 7), (13, 137), (7, 512)], [0.5, 1.5, 2.0])]

        ref_ts = (
            "import mlx.core as mx\n\n"
            "_SRC = '''\n"
            "uint row = threadgroup_position_in_grid.x, lid = thread_position_in_threadgroup.x, tgs = threads_per_threadgroup.x;\n"
            "uint D = x_shape[1], base = row * D; float it = 1.0f / cfg[0], lm = -INFINITY;\n"
            "for (uint c = lid; c < D; c += tgs) lm = metal::max(lm, x[base + c] * it);\n"
            "lm = simd_max(lm); threadgroup float sm[8]; uint sg = lid >> 5, lane = lid & 31, nsg = (tgs + 31) >> 5;\n"
            "if (lane == 0) sm[sg] = lm; threadgroup_barrier(mem_flags::mem_threadgroup);\n"
            "float gm = -INFINITY; for (uint i = 0; i < nsg; ++i) gm = metal::max(gm, sm[i]); threadgroup_barrier(mem_flags::mem_threadgroup);\n"
            "float ls = 0.0f; for (uint c = lid; c < D; c += tgs) ls += metal::exp(x[base + c] * it - gm);\n"
            "ls = simd_sum(ls); if (lane == 0) sm[sg] = ls; threadgroup_barrier(mem_flags::mem_threadgroup);\n"
            "float gs = 0.0f; for (uint i = 0; i < nsg; ++i) gs += sm[i];\n"
            "for (uint c = lid; c < D; c += tgs) out[base + c] = metal::exp(x[base + c] * it - gm) / gs;\n"
            "'''\n"
            f"_K = mx.fast.metal_kernel(name='{kname}', input_names=['x', 'cfg'], output_names=['out'], source=_SRC)\n\n"
            f"def {fn_name}(x: mx.array, temperature: float = 1.0) -> mx.array:\n"
            "    xc = mx.contiguous(x); m, d = xc.shape; tg = min(256, max(32, ((d + 31) // 32) * 32))\n"
            "    return _K(inputs=[xc, mx.array([float(temperature)], dtype=mx.float32)], grid=(m * tg, 1, 1), threadgroup=(tg, 1, 1), output_shapes=[(m, d)], output_dtypes=[mx.float32])[0]\n"
        )
        return TaskSpec(
            tid, split, "metal", "perf_stencil", fn_name,
            metal_prompt(tid, f"{fn_name}(x: mx.array, temperature: float = 1.0) -> mx.array",
                         "Compute numerically stable row-wise temperature softmax `softmax(x / temperature, axis=-1)` on float32 `(M, D)` using parallel SIMD/threadgroup reductions.",
                         speed_target=3.0, speed_baseline="naive serial-row Metal softmax", continuous_speed=True),
            _mk_ts, ref_ts, require_parallel_reduce=True,
            speed_bench=SpeedBenchSpec(
                make_args=lambda i: (mx.random.normal((256, 4096), key=mx.random.key(seed*10+i)), 0.7),
                ref_mlx=bl_fn, target_speedup=3.0, min_speedup=1.00,
                baseline_label="naive serial-row Metal softmax", continuous_reward=True, compile_ref=False, chain_arg_idx=0, n_buf=4, steps=6, rounds=4,
            ),
        )

    if mode == "log_softmax":
        bl_k = _get_bl(
            f"bl_{kname}", ["x"], ["out"],
            "uint row = thread_position_in_grid.x; uint M = x_shape[0], D = x_shape[1]; if (row >= M) return;\n"
            "uint base = row * D; float m = -INFINITY; for (uint c = 0; c < D; ++c) m = metal::max(m, x[base+c]);\n"
            "float s = 0.0f; for (uint c = 0; c < D; ++c) s += metal::exp(x[base+c] - m); float lse = m + metal::log(s);\n"
            "for (uint c = 0; c < D; ++c) out[base+c] = x[base+c] - lse;\n",
        )
        def bl_fn(x):
            return bl_k(inputs=[x], grid=(((x.shape[0]+63)//64)*64, 1, 1), threadgroup=(64, 1, 1), output_shapes=[x.shape], output_dtypes=[mx.float32])[0]

        def _mk_ls() -> list[dict[str, Any]]:
            g = rng(seed)
            cs = []
            for m, d in [(1, 7), (13, 137), (7, 512)]:
                x = (g.standard_normal((m, d)) * 2.0 + 30.0).astype(np.float32)
                xm = x.max(-1, keepdims=True)
                y = x - xm - np.log(np.sum(np.exp(x - xm), axis=-1, keepdims=True))
                cs.append({"args": (mx.array(x),), "expected": mx.array(y.astype(np.float32)), "rtol": 1e-4, "atol": 1e-4, "min_parallel_work": m*d, "reduce_dim": d})
            return cs

        ref_ls = (
            "import mlx.core as mx\n\n"
            "_SRC = '''\n"
            "uint row = threadgroup_position_in_grid.x, lid = thread_position_in_threadgroup.x, tgs = threads_per_threadgroup.x;\n"
            "uint D = x_shape[1], base = row * D; float lm = -INFINITY;\n"
            "for (uint c = lid; c < D; c += tgs) lm = metal::max(lm, x[base + c]);\n"
            "lm = simd_max(lm); threadgroup float sm[8]; uint sg = lid >> 5, lane = lid & 31, nsg = (tgs + 31) >> 5;\n"
            "if (lane == 0) sm[sg] = lm; threadgroup_barrier(mem_flags::mem_threadgroup);\n"
            "float gm = -INFINITY; for (uint i = 0; i < nsg; ++i) gm = metal::max(gm, sm[i]); threadgroup_barrier(mem_flags::mem_threadgroup);\n"
            "float ls = 0.0f; for (uint c = lid; c < D; c += tgs) ls += metal::exp(x[base + c] - gm);\n"
            "ls = simd_sum(ls); if (lane == 0) sm[sg] = ls; threadgroup_barrier(mem_flags::mem_threadgroup);\n"
            "float gs = 0.0f; for (uint i = 0; i < nsg; ++i) gs += sm[i]; float lse = gm + metal::log(gs);\n"
            "for (uint c = lid; c < D; c += tgs) out[base + c] = x[base + c] - lse;\n"
            "'''\n"
            f"_K = mx.fast.metal_kernel(name='{kname}', input_names=['x'], output_names=['out'], source=_SRC)\n\n"
            f"def {fn_name}(x: mx.array) -> mx.array:\n"
            "    xc = mx.contiguous(x); m, d = xc.shape; tg = min(256, max(32, ((d + 31) // 32) * 32))\n"
            "    return _K(inputs=[xc], grid=(m * tg, 1, 1), threadgroup=(tg, 1, 1), output_shapes=[(m, d)], output_dtypes=[mx.float32])[0]\n"
        )
        return TaskSpec(
            tid, split, "metal", "perf_stencil", fn_name,
            metal_prompt(tid, f"{fn_name}(x: mx.array) -> mx.array",
                         "Compute numerically stable row-wise `log_softmax(x, axis=-1)` on float32 `(M, D)` using parallel SIMD/threadgroup reductions.",
                         speed_target=3.0, speed_baseline="naive serial-row Metal log_softmax", continuous_speed=True),
            _mk_ls, ref_ls, require_parallel_reduce=True,
            speed_bench=SpeedBenchSpec(
                make_args=lambda i: (mx.random.normal((256, 4096), key=mx.random.key(seed*10+i)),),
                ref_mlx=bl_fn, target_speedup=3.0, min_speedup=1.00,
                baseline_label="naive serial-row Metal log_softmax", continuous_reward=True, compile_ref=False, chain_arg_idx=0, n_buf=4, steps=6, rounds=4,
            ),
        )

    if mode == "group_rmsnorm8":
        bl_k = _get_bl(
            f"bl_{kname}", ["x", "w", "cfg"], ["out"],
            "uint m = thread_position_in_grid.x; uint M = x_shape[0], H = x_shape[1], Dh = x_shape[2]; if (m >= M) return;\n"
            "for (uint h = 0; h < H; ++h) {\n"
            "    uint base = (m * H + h) * Dh; float s = 0.0f;\n"
            "    for (uint d = 0; d < Dh; ++d) { float v = x[base + d]; s += v * v; }\n"
            "    float inv = metal::rsqrt(s / (float)Dh + cfg[0]);\n"
            "    for (uint d = 0; d < Dh; ++d) out[base + d] = x[base + d] * inv * w[d];\n"
            "}\n",
        )
        def bl_fn(x, w, eps=1e-06):
            return bl_k(inputs=[x, w, mx.array([float(eps)], dtype=mx.float32)], grid=(((x.shape[0] + 63) // 64) * 64, 1, 1), threadgroup=(64, 1, 1), output_shapes=[x.shape], output_dtypes=[mx.float32])[0]

        def _mk_gr() -> list[dict[str, Any]]:
            g = rng(seed)
            cs = []
            for m, h, dh in [(1, 4, 32), (11, 8, 64), (7, 16, 128)]:
                x = g.standard_normal((m, h, dh)).astype(np.float32)
                w = g.uniform(0.5, 1.5, size=(dh,)).astype(np.float32)
                y = x / np.sqrt(np.mean(x * x, axis=-1, keepdims=True) + 1e-6) * w[None, None, :]
                cs.append({"args": (mx.array(x), mx.array(w), 1e-6), "expected": mx.array(y.astype(np.float32)), "rtol": 1e-3, "atol": 1e-3, "min_parallel_work": m * h * dh, "reduce_dim": dh})
            return cs

        ref_gr = (
            "import mlx.core as mx\n\n"
            "_SRC = '''\n"
            "uint mh = threadgroup_position_in_grid.x, lid = thread_position_in_threadgroup.x, tgs = threads_per_threadgroup.x;\n"
            "uint Dh = x_shape[2], base = mh * Dh; float s = 0.0f;\n"
            "for (uint d = lid; d < Dh; d += tgs) { float v = x[base + d]; s += v * v; }\n"
            "s = simd_sum(s); threadgroup float sm[8]; uint sg = lid >> 5, lane = lid & 31, nsg = (tgs + 31) >> 5;\n"
            "if (lane == 0) sm[sg] = s; threadgroup_barrier(mem_flags::mem_threadgroup);\n"
            "float tot = 0.0f; for (uint i = 0; i < nsg; ++i) tot += sm[i]; float inv = metal::rsqrt(tot / (float)Dh + cfg[0]);\n"
            "for (uint d = lid; d < Dh; d += tgs) out[base + d] = x[base + d] * inv * w[d];\n"
            "'''\n"
            f"_K = mx.fast.metal_kernel(name='{kname}', input_names=['x', 'w', 'cfg'], output_names=['out'], source=_SRC)\n\n"
            f"def {fn_name}(x: mx.array, weight: mx.array, eps: float = 1e-6) -> mx.array:\n"
            "    xc, wc = mx.contiguous(x), mx.contiguous(weight); m, h, dh = xc.shape\n"
            "    tg = min(256, max(32, ((dh + 31) // 32) * 32))\n"
            "    return _K(inputs=[xc, wc, mx.array([float(eps)], dtype=mx.float32)], grid=(m * h * tg, 1, 1), threadgroup=(tg, 1, 1), output_shapes=[(m, h, dh)], output_dtypes=[mx.float32])[0]\n"
        )
        return TaskSpec(
            tid, split, "metal", "perf_stencil", fn_name,
            metal_prompt(tid, f"{fn_name}(x: mx.array, weight: mx.array, eps: float = 1e-6) -> mx.array",
                         "Implement per-head QK-RMSNorm on float32 `x` `(M, H, Dh)` with shared `weight` `(Dh,)` assigning one parallel SIMD threadgroup per `(m, h)` head.",
                         speed_target=3.0, speed_baseline="naive 1-thread-per-token Metal per-head RMSNorm", continuous_speed=True),
            _mk_gr, ref_gr, require_parallel_reduce=True,
            speed_bench=SpeedBenchSpec(
                make_args=lambda i: (mx.random.normal((256, 32, 128), key=mx.random.key(seed * 10 + i)), mx.random.uniform(0.5, 1.5, (128,), key=mx.random.key(seed * 10 + 20 + i)), 1e-6),
                ref_mlx=bl_fn, target_speedup=3.0, min_speedup=1.00,
                baseline_label="naive 1-thread-per-token Metal per-head RMSNorm", continuous_reward=True, compile_ref=False, chain_arg_idx=0, n_buf=4, steps=6, rounds=4,
            ),
        )

    # l2norm
    bl_k = _get_bl(
        f"bl_{kname}", ["x"], ["out"],
        "uint row = thread_position_in_grid.x; uint M = x_shape[0], D = x_shape[1]; if (row >= M) return;\n"
        "uint base = row * D; float s = 0.0f; for (uint c = 0; c < D; ++c) { float v = x[base+c]; s += v * v; }\n"
        "float inv = metal::rsqrt(s + 1e-8f); for (uint c = 0; c < D; ++c) out[base+c] = x[base+c] * inv;\n",
    )
    def bl_fn(x):
        return bl_k(inputs=[x], grid=(((x.shape[0]+63)//64)*64, 1, 1), threadgroup=(64, 1, 1), output_shapes=[x.shape], output_dtypes=[mx.float32])[0]

    def _mk_l2n() -> list[dict[str, Any]]:
        g = rng(seed)
        return [{"args": (mx.array(x := g.standard_normal((m, d)).astype(np.float32)),), "expected": mx.array((x / np.sqrt(np.sum(x*x, axis=-1, keepdims=True) + 1e-8)).astype(np.float32)), "rtol": 1e-4, "atol": 1e-4, "min_parallel_work": m*d, "reduce_dim": d} for m, d in [(1, 7), (13, 137), (7, 512)]]

    ref_l2n = (
        "import mlx.core as mx\n\n"
        "_SRC = '''\n"
        "uint row = threadgroup_position_in_grid.x, lid = thread_position_in_threadgroup.x, tgs = threads_per_threadgroup.x;\n"
        "uint D = x_shape[1], base = row * D; float s = 0.0f;\n"
        "for (uint c = lid; c < D; c += tgs) { float v = x[base + c]; s += v * v; }\n"
        "s = simd_sum(s); threadgroup float sm[8]; uint sg = lid >> 5, lane = lid & 31, nsg = (tgs + 31) >> 5;\n"
        "if (lane == 0) sm[sg] = s; threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "float tot = 0.0f; for (uint i = 0; i < nsg; ++i) tot += sm[i]; float inv = metal::rsqrt(tot + 1e-8f);\n"
        "for (uint c = lid; c < D; c += tgs) out[base + c] = x[base + c] * inv;\n"
        "'''\n"
        f"_K = mx.fast.metal_kernel(name='{kname}', input_names=['x'], output_names=['out'], source=_SRC)\n\n"
        f"def {fn_name}(x: mx.array) -> mx.array:\n"
        "    xc = mx.contiguous(x); m, d = xc.shape; tg = min(256, max(32, ((d + 31) // 32) * 32))\n"
        "    return _K(inputs=[xc], grid=(m * tg, 1, 1), threadgroup=(tg, 1, 1), output_shapes=[(m, d)], output_dtypes=[mx.float32])[0]\n"
    )
    return TaskSpec(
        tid, split, "metal", "perf_stencil", fn_name,
        metal_prompt(tid, f"{fn_name}(x: mx.array) -> mx.array",
                     "Compute row-wise L2 normalization `x * rsqrt(sum(x^2, axis=-1) + 1e-8)` on float32 `(M, D)` using parallel SIMD/threadgroup reduction.",
                     speed_target=3.0, speed_baseline="naive serial-row Metal L2 norm", continuous_speed=True),
        _mk_l2n, ref_l2n, require_parallel_reduce=True,
        speed_bench=SpeedBenchSpec(
            make_args=lambda i: (mx.random.normal((256, 4096), key=mx.random.key(seed*10+i)),),
            ref_mlx=bl_fn, target_speedup=3.0, min_speedup=1.00,
            baseline_label="naive serial-row Metal L2 norm", continuous_reward=True, compile_ref=False, chain_arg_idx=0, n_buf=4, steps=6, rounds=4,
        ),
    )


def _build_flash_decode_variant(tid: str, split: str, fn_name: str, kname: str, mode: str, seed: int) -> TaskSpec:
    # modes: "softcap", "window", "alibi"
    if mode == "softcap":
        score_bl = "float scv = 30.0f * metal::tanh((dot * sc) / 30.0f);"
        score_opt = "dot = 30.0f * metal::tanh((simd_sum(dot) * sc) / 30.0f);"
        in_k = ["q", "k", "v", "cfg"]
        desc = "Implement parallel GQA FlashDecode with Gemma/Muse-style logit softcap `30 * tanh((q.k * scale) / 30)` on float32 `q` `(B, Hq, D)`, `k`/`v` `(B, Hk, S, D)` (`D <= 128`) using online softmax across threadgroup/SIMD workers."
    elif mode == "window":
        score_bl = "float scv = dot * sc;"
        score_opt = "dot = simd_sum(dot) * sc;"
        in_k = ["q", "k", "v", "cfg"]
        desc = "Implement parallel sliding-window GQA FlashDecode attending only to the last `min(S, 256)` KV positions (`t >= max(0, S - 256)`) on float32 `q` `(B, Hq, D)`, `k`/`v` `(B, Hk, S, D)` (`D <= 128`)."
    else:  # alibi
        score_bl = "float scv = dot * sc - slopes[qh] * (float)(S - 1 - t);"
        score_opt = "dot = simd_sum(dot) * sc - slopes[qh] * (float)(S - 1 - t);"
        in_k = ["q", "k", "v", "slopes", "cfg"]
        desc = "Implement parallel ALiBi GQA FlashDecode with score `dot(q, k[t]) * scale - slopes[qh] * (S - 1 - t)` on float32 `q` `(B, Hq, D)`, `k`/`v` `(B, Hk, S, D)`, `slopes` `(Hq,)` (`D <= 128`)."

    t_start = "uint t0 = (S > 256u) ? (S - 256u) : 0u;" if mode == "window" else "uint t0 = 0u;"
    bl_k = _get_bl(
        f"bl_{kname}", in_k, ["out"],
        "uint bh = thread_position_in_grid.x; uint B = q_shape[0], Hq = q_shape[1], D = q_shape[2], Hk = k_shape[1], S = k_shape[2];\n"
        f"if (bh >= B * Hq) return; uint b = bh / Hq, qh = bh % Hq, kh = qh / (Hq / Hk); uint qo = bh * D, kvo = (b * Hk + kh) * S * D; float sc = cfg[0], m = -INFINITY; {t_start}\n"
        f"for (uint t = t0; t < S; ++t) {{ float dot = 0.0f; for (uint d = 0; d < D; ++d) dot += q[qo + d] * k[kvo + t * D + d]; {score_bl} m = metal::max(m, scv); }}\n"
        "float ls = 0.0f; for (uint d = 0; d < D; ++d) out[qo + d] = 0.0f;\n"
        f"for (uint t = t0; t < S; ++t) {{ float dot = 0.0f; for (uint d = 0; d < D; ++d) dot += q[qo + d] * k[kvo + t * D + d]; {score_bl} float e = metal::exp(scv - m); ls += e; for (uint d = 0; d < D; ++d) out[qo + d] += e * v[kvo + t * D + d]; }}\n"
        "for (uint d = 0; d < D; ++d) out[qo + d] /= ls;\n",
    )

    def _bl(*args: Any) -> mx.array:
        q = args[0]
        b, hq, d = q.shape
        n = b * hq
        ins = list(args[:-1]) + [mx.array([float(args[-1])], dtype=mx.float32)]
        return bl_k(inputs=ins, grid=(((n + 31) // 32) * 32, 1, 1), threadgroup=(32, 1, 1), output_shapes=[(b, hq, d)], output_dtypes=[mx.float32])[0]

    def _mk() -> list[dict[str, Any]]:
        g = rng(seed)
        cs = []
        for b, hq, hk, s, d in [(1, 4, 2, 17, 32), (2, 8, 2, 300 if mode == "window" else 65, 64)]:
            q = g.standard_normal((b, hq, d)).astype(np.float32) * 0.5
            k = g.standard_normal((b, hk, s, d)).astype(np.float32) * 0.5
            v = g.standard_normal((b, hk, s, d)).astype(np.float32) * 0.5
            sc = 1.0 / math.sqrt(d)
            ke, ve = np.repeat(k, hq // hk, axis=1), np.repeat(v, hq // hk, axis=1)
            scores = np.einsum("bhd,bhsd->bhs", q, ke) * sc
            slp = None
            if mode == "softcap":
                scores = 30.0 * np.tanh(scores / 30.0)
            elif mode == "window":
                t0 = max(0, s - 256)
                scores = scores[:, :, t0:]
                ve = ve[:, :, t0:, :]
            else:
                slp = g.uniform(0.01, 0.2, size=(hq,)).astype(np.float32)
                dist = (s - 1 - np.arange(s, dtype=np.float32))[None, None, :]
                scores = scores - slp[None, :, None] * dist
            sh = scores - scores.max(-1, keepdims=True)
            p = np.exp(sh) / np.exp(sh).sum(-1, keepdims=True)
            ref_y = np.einsum("bhs,bhsd->bhd", p, ve).astype(np.float32)
            ar = (mx.array(q), mx.array(k), mx.array(v), mx.array(slp), sc) if mode == "alibi" else (mx.array(q), mx.array(k), mx.array(v), sc)
            cs.append({"args": ar, "expected": mx.array(ref_y), "rtol": 1e-3, "atol": 1e-3, "min_parallel_work": b * hq * d, "reduce_dim": min(s, 256) if mode == "window" else s})
        return cs

    sig = f"{fn_name}(q: mx.array, k: mx.array, v: mx.array{', slopes: mx.array' if mode == 'alibi' else ''}, scale: float) -> mx.array"
    in_py = "[mx.contiguous(q), mx.contiguous(k), mx.contiguous(v), mx.contiguous(slopes), mx.array([float(scale)], dtype=mx.float32)]" if mode == "alibi" else "[mx.contiguous(q), mx.contiguous(k), mx.contiguous(v), mx.array([float(scale)], dtype=mx.float32)]"
    ref = (
        "import mlx.core as mx\n\n"
        "_SRC = '''\n"
        "uint bh = threadgroup_position_in_grid.x, lid = thread_position_in_threadgroup.x;\n"
        "uint Hq = q_shape[1], D = q_shape[2], Hk = k_shape[1], S = k_shape[2];\n"
        f"uint b = bh / Hq, qh = bh % Hq, kh = qh / (Hq / Hk); uint qo = bh * D, kvo = (b * Hk + kh) * S * D; float sc = cfg[0]; {t_start}\n"
        "threadgroup float qs[128]; threadgroup float acc_s[4][128]; threadgroup float ms[4], ls[4];\n"
        "if (lid < D) qs[lid] = q[qo + lid]; threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "uint sg = lid >> 5, lane = lid & 31; float m = -INFINITY, l = 0.0f; float o[4] = {0.0f, 0.0f, 0.0f, 0.0f};\n"
        "for (uint t = t0 + sg; t < S; t += 4) {\n"
        "    uint off = kvo + t * D; float dot = 0.0f; for (uint d = lane; d < D; d += 32) dot += qs[d] * k[off + d];\n"
        f"    {score_opt}\n"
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
        f"_K = mx.fast.metal_kernel(name='{kname}', input_names={in_k!r}, output_names=['out'], source=_SRC)\n\n"
        f"def {sig}:\n"
        "    b, hq, d = q.shape\n"
        f"    return _K(inputs={in_py}, grid=(b * hq * 128, 1, 1), threadgroup=(128, 1, 1), output_shapes=[(b, hq, d)], output_dtypes=[mx.float32])[0]\n"
    )
    return TaskSpec(
        tid, split, "metal", "perf_stencil", fn_name,
        metal_prompt(tid, sig, desc, speed_target=5.0, speed_baseline="naive 1-thread-per-head Metal FlashDecode", continuous_speed=True),
        _mk, ref, require_parallel_reduce=True, require_threadgroup_mem=True,
        speed_bench=SpeedBenchSpec(
            make_args=lambda i: tuple(
                [mx.random.normal((4, 32, 64), key=mx.random.key(seed*10+i)),
                 mx.random.normal((4, 4, 1024, 64), key=mx.random.key(seed*10+20+i))*0.2,
                 mx.random.normal((4, 4, 1024, 64), key=mx.random.key(seed*10+40+i))*0.2]
                + ([mx.random.uniform(0.01, 0.2, (32,), key=mx.random.key(seed*10+60+i))] if mode == "alibi" else [])
                + [0.125]
            ),
            ref_mlx=_bl, target_speedup=5.0, min_speedup=1.00,
            baseline_label="naive 1-thread-per-head Metal FlashDecode", continuous_reward=True, compile_ref=False, chain_arg_idx=0, n_buf=3, steps=4, rounds=4,
        ),
    )


def get_perf_factory_b_tasks() -> list[TaskSpec]:
    """Return 66 Pillar 2 tasks: 30 Scan/FWHT/Router/Sparse + 36 Stencil/Conv1D/Norm/Attention tasks."""
    tasks: list[TaskSpec] = []

    # C1. Parallel Scans & Recurrences (8 tasks: 4 sft + 4 rl)
    tasks.append(_build_scan_op("fp_s_incl_max", "sft_train", "metal_perf_incl_max_scan", "fps_imx", "incl_max", 6201, 2.2))
    tasks.append(_build_scan_op("fp_s_suffix_sum", "sft_train", "metal_perf_suffix_sum_scan", "fps_sfx", "suffix_sum", 6202, 2.5))
    tasks.append(_build_scan_op("fp_s_disc_return", "sft_train", "metal_perf_discounted_return", "fps_drt", "discounted_ret", 6203, 2.2))
    tasks.append(_build_scan_op("fp_s_seg_incl", "sft_train", "metal_perf_seg_incl_scan", "fps_sis", "seg_incl_sum", 6204, 2.0))
    tasks.append(_build_scan_op("fp_s_incl_min", "rl_train", "metal_perf_incl_min_scan", "fps_imn", "incl_min", 6205, 1.7))
    tasks.append(_build_scan_op("fp_s_gated_ema", "rl_train", "metal_perf_gated_ema_scan", "fps_ema", "gated_ema", 6206, 2.2))
    tasks.append(_build_scan_op("fp_s_seg_max", "rl_train", "metal_perf_seg_max_scan", "fps_smx", "seg_max", 6207, 1.5))
    tasks.append(_build_scan_op("fp_s_w_cumsum", "rl_train", "metal_perf_weighted_cumsum", "fps_wcs", "weighted_cumsum", 6208, 1.5))

    # C2. Fast Walsh-Hadamard Transforms (kq_hadamard!) (4 tasks: 2 sft + 2 rl)
    tasks.append(_build_fwht_task("fp_s_fwht32", "sft_train", "metal_perf_fwht32", "fps_h32", 32, 6210))
    tasks.append(_build_fwht_task("fp_s_fwht64", "sft_train", "metal_perf_fwht64", "fps_h64", 64, 6211))
    tasks.append(_build_fwht_task("fp_s_fwht128", "rl_train", "metal_perf_fwht128", "fps_h128", 128, 6212))
    tasks.append(_build_fwht_task("fp_s_fwht256", "rl_train", "metal_perf_fwht256", "fps_h256", 256, 6213))

    # C3. Parallel Stream Compaction variants (4 tasks: 2 sft + 2 rl)
    tasks.append(_build_compact_variant("fp_s_compact_gt", "sft_train", "metal_perf_compact_gt_thresh", "fps_cgt", "gt_thresh", 6215))
    tasks.append(_build_compact_variant("fp_s_compact_mask", "sft_train", "metal_perf_compact_by_mask", "fps_cmk", "by_mask", 6216))
    tasks.append(_build_compact_variant("fp_s_compact_nz", "rl_train", "metal_perf_compact_nonzero", "fps_cnz", "nonzero", 6217))
    tasks.append(_build_compact_variant("fp_s_compact_abs", "rl_train", "metal_perf_compact_abs_gt", "fps_cab", "abs_gt", 6218))

    # C4. Routers & Selection (5 tasks: 2 sft + 3 rl)
    tasks.append(_build_router_select_task("fp_s_argmax", "sft_train", "metal_perf_row_argmax", "fps_amx", "argmax", 6220))
    tasks.append(_build_router_select_task("fp_s_top2_sig", "sft_train", "metal_perf_moe_top2_sigmoid", "fps_t2s", "top2_sigmoid", 6221))
    tasks.append(_build_router_select_task("fp_s_argmin", "rl_train", "metal_perf_row_argmin", "fps_amn", "argmin", 6222))
    tasks.append(_build_router_select_task("fp_s_top2_bias", "rl_train", "metal_perf_moe_top2_biased", "fps_t2b", "top2_biased", 6223))
    tasks.append(_build_router_select_task("fp_s_top3_sm", "rl_train", "metal_perf_moe_top3_softmax", "fps_t3s", "top3_softmax", 6224))

    # C5. Sparse & Embedding-Bag Gather-Reduce (6 tasks: 3 sft + 3 rl; no CSR SpMV overlap with OOD)
    tasks.append(_build_sparse_task("fp_s_csr_max", "sft_train", "metal_perf_csr_row_max", "fps_csrm", "csr_row_max", 6230))
    tasks.append(_build_sparse_task("fp_s_ellpack", "sft_train", "metal_perf_ellpack_spmv", "fps_ell", "ellpack_spmv", 6231))
    tasks.append(_build_sparse_task("fp_s_embbag_sum", "sft_train", "metal_perf_embbag_sum", "fps_ebs", "emb_bag_sum", 6232))
    tasks.append(_build_sparse_task("fp_s_csr_l1", "rl_train", "metal_perf_csr_row_l1", "fps_csrl1", "csr_row_l1", 6233))
    tasks.append(_build_sparse_task("fp_s_csr_l2", "rl_train", "metal_perf_csr_row_l2", "fps_csrl", "csr_row_l2", 6234))
    tasks.append(_build_sparse_task("fp_s_embbag_mean", "rl_train", "metal_perf_embbag_mean", "fps_ebm", "emb_bag_mean", 6235))

    # D1. Shared-Memory Halo 2D Convolutions vs native mx.conv2d (14 tasks: 7 sft + 7 rl; 3x3 & 5x5 only so dev 7x7 is unseen)
    halo_specs = [
        ("fp_h_c3_plain", "sft_train", "metal_perf_halo_conv3x3", "fph_c3p", 3, "none", 6301),
        ("fp_h_c3_silu", "sft_train", "metal_perf_halo_conv3x3_silu", "fph_c3s", 3, "silu", 6302),
        ("fp_h_c3_bias", "sft_train", "metal_perf_halo_conv3x3_bias", "fph_c3b", 3, "bias", 6303),
        ("fp_h_c5_relu", "sft_train", "metal_perf_halo_conv5x5_relu", "fph_c5r", 5, "relu", 6304),
        ("fp_h_c5_bias", "sft_train", "metal_perf_halo_conv5x5_bias", "fph_c5b", 5, "bias", 6305),
        ("fp_h_c5_tanh", "sft_train", "metal_perf_halo_conv5x5_tanh", "fph_c5t", 5, "tanh", 6306),
        ("fp_h_c3_res", "sft_train", "metal_perf_halo_conv3x3_res", "fph_c3rs", 3, "res", 6307),
        # rl_train
        ("fp_h_c3_gelu", "rl_train", "metal_perf_halo_conv3x3_gelu", "fph_c3g", 3, "gelu", 6308),
        ("fp_h_c5_silu", "rl_train", "metal_perf_halo_conv5x5_silu", "fph_c5s", 5, "silu", 6309),
        ("fp_h_c5_gelu", "rl_train", "metal_perf_halo_conv5x5_gelu", "fph_c5g", 5, "gelu", 6310),
        ("fp_h_c5_res", "rl_train", "metal_perf_halo_conv5x5_res", "fph_c5rs", 5, "res", 6311),
        ("fp_h_c3_relu2", "rl_train", "metal_perf_halo_conv3x3_relu2", "fph_c3r2", 3, "relu2", 6312),
        ("fp_h_c5_relu2", "rl_train", "metal_perf_halo_conv5x5_relu2", "fph_c5r2", 5, "relu2", 6313),
        ("fp_h_c3_tanh", "rl_train", "metal_perf_halo_conv3x3_tanh", "fph_c3t", 3, "tanh", 6314),
    ]
    for tid, sp, fn, kn, ks, ac, sd in halo_specs:
        tasks.append(_build_halo_conv2d(tid, sp, fn, kn, ks, ac, sd))

    # D2. Halo Pooling, Laplacian-3x3 & Dilated-2 Conv (6 tasks: 3 sft + 3 rl; no Sobel overlap with OOD)
    tasks.append(_build_halo_pool_or_sobel("fp_h_maxpool3", "sft_train", "metal_perf_halo_maxpool3x3", "fph_mp3", "maxpool3", 6320))
    tasks.append(_build_halo_pool_or_sobel("fp_h_avgpool3", "sft_train", "metal_perf_halo_avgpool3x3", "fph_ap3", "avgpool3", 6321))
    tasks.append(_build_halo_pool_or_sobel("fp_h_laplacian3", "sft_train", "metal_perf_halo_laplacian_3x3", "fph_lp3", "laplacian3", 6322))
    tasks.append(_build_halo_pool_or_sobel("fp_h_maxpool5", "rl_train", "metal_perf_halo_maxpool5x5", "fph_mp5", "maxpool5", 6323))
    tasks.append(_build_halo_pool_or_sobel("fp_h_avgpool5", "rl_train", "metal_perf_halo_avgpool5x5", "fph_ap5", "avgpool5", 6324))
    tasks.append(_build_halo_pool_or_sobel("fp_h_dilated3", "rl_train", "metal_perf_halo_dilated3x3", "fph_dl3", "dilated3", 6325))

    # D3. Causal Depthwise Conv1D (kq_kda_conv / Mamba / Qwen3.5 GDN!) (6 tasks: 3 sft + 3 rl)
    tasks.append(_build_causal_conv1d_perf("fp_h_conv1d_w4", "sft_train", "metal_perf_causal_conv1d_w4", "fph_1d4", 4, "none", 6330))
    tasks.append(_build_causal_conv1d_perf("fp_h_conv1d_w4_silu", "sft_train", "metal_perf_causal_conv1d_w4_silu", "fph_1d4s", 4, "silu", 6331))
    tasks.append(_build_causal_conv1d_perf("fp_h_conv1d_w7", "sft_train", "metal_perf_causal_conv1d_w7", "fph_1d7", 7, "none", 6332))
    tasks.append(_build_causal_conv1d_perf("fp_h_conv1d_w7_silu", "rl_train", "metal_perf_causal_conv1d_w7_silu", "fph_1d7s", 7, "silu", 6333))
    tasks.append(_build_causal_conv1d_perf("fp_h_conv1d_w4_bs", "rl_train", "metal_perf_causal_conv1d_w4_bs", "fph_1d4b", 4, "bias_silu", 6334))
    tasks.append(_build_causal_conv1d_perf("fp_h_conv1d_w7_bs", "rl_train", "metal_perf_causal_conv1d_w7_bs", "fph_1d7b", 7, "bias_silu", 6335))

    # D4. Parallel Norms, Softmaxes, Welford, HC Mix & FlashDecode Variants (13 tasks: 5 sft + 8 rl)
    tasks.append(_build_norm_or_softmax_perf("fp_h_add_rmsnorm", "sft_train", "metal_perf_add_rmsnorm", "fph_arm", "add_rmsnorm", 6340))
    tasks.append(_build_norm_or_softmax_perf("fp_h_layernorm", "sft_train", "metal_perf_layernorm", "fph_ln", "layernorm", 6341))
    tasks.append(_build_norm_or_softmax_perf("fp_h_l2norm", "sft_train", "metal_perf_l2_normalize", "fph_l2", "l2norm", 6342))
    tasks.append(_build_norm_or_softmax_perf("fp_h_log_softmax", "sft_train", "metal_perf_log_softmax", "fph_lsm", "log_softmax", 6343))
    tasks.append(_build_norm_or_softmax_perf("fp_h_hc_mix4", "sft_train", "metal_perf_hc_mix4", "fph_hc4", "hc_mix4", 6344))
    # rl_train
    tasks.append(_build_norm_or_softmax_perf("fp_h_rmsnorm_bias", "rl_train", "metal_perf_rmsnorm_bias", "fph_rmb", "rmsnorm_bias", 6345))
    tasks.append(_build_norm_or_softmax_perf("fp_h_add_layernorm", "rl_train", "metal_perf_add_layernorm", "fph_aln", "add_layernorm", 6346))
    tasks.append(_build_norm_or_softmax_perf("fp_h_temp_softmax", "rl_train", "metal_perf_temp_softmax", "fph_tsm", "temp_softmax", 6347))
    tasks.append(_build_norm_or_softmax_perf("fp_h_welford_mv", "rl_train", "metal_perf_row_mean_var", "fph_wmv", "welford_mv", 6348))
    tasks.append(_build_norm_or_softmax_perf("fp_h_group_rmsnorm8", "rl_train", "metal_perf_head_rmsnorm", "fph_hrm", "group_rmsnorm8", 6349))
    tasks.append(_build_flash_decode_variant("fp_h_flash_softcap", "rl_train", "metal_perf_flash_decode_softcap", "fph_fdsc", "softcap", 6350))
    tasks.append(_build_flash_decode_variant("fp_h_flash_window", "rl_train", "metal_perf_flash_decode_window", "fph_fdwn", "window", 6351))
    tasks.append(_build_flash_decode_variant("fp_h_flash_alibi", "rl_train", "metal_perf_flash_decode_alibi", "fph_fdal", "alibi", 6352))

    return tasks
