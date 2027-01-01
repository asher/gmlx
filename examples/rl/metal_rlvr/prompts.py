"""Prompt builders, task specifications, and strided tensor helpers."""

from __future__ import annotations

import hashlib
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import mlx.core as mx
import numpy as np

METAL_API_REF = (
    "MLX Metal kernel API reference (`mlx.core.fast.metal_kernel`):\n"
    "- Define: `k = mx.fast.metal_kernel(name=..., input_names=[...], output_names=[...], "
    "source=..., header='', atomic_outputs=False, ensure_row_contiguous=True)`\n"
    "- Inside `source` (Metal Shading Language body only, no kernel signature): inputs/outputs are "
    "device buffers by name, input shapes are `<name>_shape` (e.g. `x_shape[0]`), input strides are "
    "`<name>_strides` (in elements, e.g. `x_strides[0]`, active when `ensure_row_contiguous=False`), "
    "and built-ins `thread_position_in_grid`, `thread_position_in_threadgroup`, "
    "`threadgroup_position_in_grid`, `threads_per_threadgroup`, and `threads_per_grid` are available.\n"
    "- MSL gotchas: (1) for tiny inputs, MLX may bind buffers in `constant` address space, so avoid "
    "raw `(device const float4*)` casts on input pointers (index scalars or `float4(x[i], ...)` instead); "
    "(2) put `#include <metal_simdgroup_matrix>` or file-scope `constant` lookup tables in `header=`, not inside `source`.\n"
    "- Call with keyword args only: `outs = k(inputs=[...], grid=(gx, gy, gz), "
    "threadgroup=(tx, ty, tz), output_shapes=[(...)], output_dtypes=[...], "
    "template=[('T', dtype)], init_value=...)`.\n"
    "- `grid` is TOTAL threads (not threadgroups). Keep `tx * ty * tz <= 256` for cross-chip Apple Silicon.\n"
    "- Every item in `inputs` must be an `mx.array` (wrap scalars as `mx.array([val], dtype=...)`). "
    "When `ensure_row_contiguous=True` (default), MLX copies non-contiguous inputs for you; pass "
    "`ensure_row_contiguous=False` only when indexing `<name>_strides` directly without copying."
)


@dataclass
class SpeedBenchSpec:
    """Chained non-overlapping GPU benchmark comparing a Metal kernel against a named baseline."""

    make_args: Callable[[int], tuple[mx.array, ...]]
    ref_mlx: Callable[..., Any]
    target_speedup: float = 1.35
    min_speedup: float = 1.00
    baseline_label: str = "mx.compile MLX"
    continuous_reward: bool = False
    compile_ref: bool = True
    chain_arg_idx: int = 0
    n_buf: int = 4
    steps: int = 8
    rounds: int = 4
    bench_check: Callable[[Any, Any, tuple[Any, ...]], tuple[bool, str]] | None = None


@dataclass
class TaskSpec:
    task_id: str
    split: str  # "sft_train" | "rl_train" | "dev" | "test_ood"
    kind: str  # "metal"
    family: str
    fn_name: str
    prompt: str
    make_cases: Callable[[], list[dict[str, Any]]]
    reference_code: str
    required_attrs: tuple[str, ...] = ()
    forbidden_attrs: tuple[str, ...] = ()
    allow_loops: bool = False
    require_threadgroup_mem: bool = False
    require_atomic: bool = False
    require_parallel_reduce: bool = False
    require_parallel_reduce_bwd: bool = False
    ban_contiguous: bool = False
    speed_bench: SpeedBenchSpec | None = None


def rng(seed: int) -> np.random.Generator:
    return np.random.default_rng(seed)


def np_to_mx(arr: np.ndarray, dtype: Any) -> mx.array:
    return mx.array(arr.astype(np.float32)).astype(dtype)


def make_strided_2d(arr_np: np.ndarray, dtype: Any = mx.float32) -> mx.array:
    """Create a genuinely non-contiguous 2D MLX view (transposed memory layout)."""
    t_contig = mx.array(np.ascontiguousarray(arr_np.T).astype(np.float32)).astype(dtype)
    view = mx.transpose(t_contig, (1, 0))
    mx.eval(view)
    return view


def make_sliced_strided(arr_np: np.ndarray, dtype: Any = mx.float32) -> mx.array:
    """Create a genuinely strided view by interleaving sentinel columns and slicing [..., ::2]."""
    pad = np.empty((*arr_np.shape[:-1], arr_np.shape[-1] * 2), dtype=np.float32)
    pad[..., 0::2] = arr_np.astype(np.float32)
    pad[..., 1::2] = -999.0
    full = mx.array(pad).astype(dtype)
    view = full[..., ::2]
    mx.eval(view)
    return view


def _pick_style(task_id: str) -> int:
    return int(hashlib.md5(task_id.encode("utf-8")).hexdigest()[:8], 16) % 4


def metal_prompt(
    task_id: str,
    sig: str,
    spec: str,
    *,
    speed_target: float | None = None,
    speed_baseline: str = "mx.compile MLX",
    continuous_speed: bool = False,
    explicit_strides: bool = False,
) -> str:
    extra_lines: list[str] = []
    if explicit_strides:
        extra_lines.append(
            "Pass `ensure_row_contiguous=False` to `mx.fast.metal_kernel` and pass the input arrays directly "
            "(do NOT copy inputs via `mx.contiguous`, `mx.array`, or arithmetic); index elements directly "
            "with `<name>_strides` inside Metal."
        )
    else:
        extra_lines.append(
            "Handle non-aligned/odd shapes, tiny shapes (e.g. size 1), and potentially non-contiguous inputs safely."
        )
    if speed_target is not None:
        if continuous_speed:
            extra_lines.append(
                f"Performance requirement: the verifier benchmarks your kernel on GPU against `{speed_baseline}` "
                f"with continuous speedup reward (0.50 for functional correctness, scaling smoothly to 1.00 at "
                f"`{speed_target:.2f}x` or faster). Use Apple Silicon GPU optimization idioms where helpful "
                f"(vectorized float4/half4/uchar4 loads, simdgroup_float8x8/half8x8 tiles, simd_prefix/shuffle ops, "
                f"bank-conflict-free threadgroup padding, or register coarsening)."
            )
        else:
            extra_lines.append(
                f"Performance requirement: the verifier benchmarks your kernel on GPU against `{speed_baseline}` and awards "
                f"full credit (`1.00`) when speedup reaches at least `{speed_target:.2f}x`."
            )
    extra = " ".join(extra_lines)
    style = _pick_style(task_id)
    if style == 0:
        return (
            f"Implement `{sig}` as a fused Apple Silicon Metal kernel using `mx.fast.metal_kernel`.\n\n"
            f"{spec}\n\n"
            f"{METAL_API_REF}\n\n"
            f"{extra} Return a single ```python ... ``` block."
        )
    if style == 1:
        return (
            f"Write `{sig}` backed by a custom Metal shader via `mx.fast.metal_kernel`.\n"
            f"Behavior: {spec}\n\n"
            f"{METAL_API_REF}\n\n"
            f"{extra} Output one self-contained ```python ... ``` block."
        )
    if style == 2:
        return (
            f"Can you write a fused MLX Metal kernel for `{sig}`?\n"
            f"{spec}\n\n"
            f"{METAL_API_REF}\n\n"
            "The function must compute the result in the Metal kernel (no pure-MLX fallback). "
            f"{extra} Reply with a single ```python ... ``` block."
        )
    return (
        f"Build a custom `mx.fast.metal_kernel` implementation of `{sig}`.\n"
        f"Requirement: {spec}\n\n"
        f"{METAL_API_REF}\n\n"
        f"Ensure cross-chip threadgroup size <= 256 and safe bounds guards. {extra} "
        "Provide one ```python ... ``` block."
    )
