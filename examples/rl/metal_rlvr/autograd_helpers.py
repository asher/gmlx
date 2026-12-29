"""Shared finite-difference and prompt helpers for Fused Metal Autograd tasks."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import mlx.core as mx
import numpy as np

from .prompts import METAL_API_REF, _pick_style


def fd_check_args(
    fn: Callable[..., mx.array],
    args: tuple[Any, ...],
    argnums: tuple[int, ...],
    *,
    eps: float = 1e-3,
    rtol: float = 2e-2,
    atol: float = 2e-2,
    seed: int = 123,
    n_probes: int = 12,
) -> tuple[bool, str]:
    """Central finite-difference gradient check wrt each specified array argnum."""
    arr_args = [args[i] for i in argnums]

    def _wrapped(*diff_inputs: mx.array) -> mx.array:
        full = list(args)
        for pos, val in zip(argnums, diff_inputs):
            full[pos] = val
        return fn(*full)

    y0 = _wrapped(*arr_args)
    mx.eval(y0)
    rng = np.random.default_rng(seed)
    w_np = rng.uniform(0.3, 1.3, size=tuple(y0.shape)).astype(np.float32)
    w = mx.array(w_np)

    def _loss(*diff_inputs: mx.array) -> mx.array:
        return mx.sum(_wrapped(*diff_inputs) * w)

    grads = mx.grad(_loss, argnums=list(range(len(arr_args))))(*arr_args)
    if not isinstance(grads, tuple):
        grads = (grads,)
    mx.eval(*grads)
    mx.synchronize()

    for k, (idx_arg, g_mx) in enumerate(zip(argnums, grads)):
        x_mx = arr_args[k]
        if not isinstance(g_mx, mx.array):
            return False, f"grad[{idx_arg}]_not_mx_array"
        if tuple(g_mx.shape) != tuple(x_mx.shape):
            return False, f"grad[{idx_arg}]_shape:{tuple(g_mx.shape)}!={tuple(x_mx.shape)}"
        g_np = np.array(g_mx.astype(mx.float32)).reshape(-1)
        if not np.all(np.isfinite(g_np)):
            return False, f"grad[{idx_arg}]_non_finite"
        x_np = np.array(x_mx.astype(mx.float32)).reshape(-1)
        step = max(1, x_np.size // n_probes)
        probe_idxs = list(range(0, x_np.size, step))[:n_probes]
        for pi in probe_idxs:
            xp = x_np.copy()
            xm = x_np.copy()
            xp[pi] += eps
            xm[pi] -= eps
            in_p = list(arr_args)
            in_m = list(arr_args)
            in_p[k] = mx.array(xp.reshape(x_mx.shape))
            in_m[k] = mx.array(xm.reshape(x_mx.shape))
            yp = _wrapped(*in_p)
            ym = _wrapped(*in_m)
            mx.eval(yp, ym)
            diff_np = np.array(yp, dtype=np.float64) - np.array(ym, dtype=np.float64)
            fd = float(np.sum(diff_np * w_np.astype(np.float64))) / (2.0 * eps)
            got = float(g_np[pi])
            if abs(got - fd) > atol + rtol * abs(fd):
                return False, f"fd_mismatch_arg{idx_arg}[{pi}]:got={got:.5g},fd={fd:.5g}"
    return True, "ok"


def vjp_prompt(
    task_id: str,
    sig: str,
    spec: str,
    *,
    explicit_strides: bool = False,
) -> str:
    """Natural prompt builder for @mx.custom_function + Metal forward/backward .vjp tasks."""
    extra = (
        "Pass `ensure_row_contiguous=False` in both forward and backward Metal kernels and index "
        "`<name>_strides` directly without copying inputs. "
        if explicit_strides
        else "Handle non-aligned/odd shapes, tiny shapes (size 1), and non-contiguous inputs safely. "
    )
    style = _pick_style(task_id)
    if style == 0:
        return (
            f"Implement `{sig}` using `@mx.custom_function` with custom Apple Silicon Metal kernels "
            f"(`mx.fast.metal_kernel`) for BOTH the forward pass and the `.vjp` backward pass.\n\n"
            f"{spec}\n\n"
            f"{METAL_API_REF}\n\n"
            f"{extra}Return a single self-contained ```python ... ``` block."
        )
    if style == 1:
        return (
            f"Write an autograd-enabled MLX op `{sig}` backed by `@mx.custom_function` and custom "
            f"`mx.fast.metal_kernel` shaders in both forward and `.vjp` backward.\n"
            f"Specification: {spec}\n\n"
            f"{METAL_API_REF}\n\n"
            f"{extra}Output one ```python ... ``` block."
        )
    if style == 2:
        return (
            f"Build `{sig}` as a differentiable `@mx.custom_function` where both forward and `.vjp` "
            f"dispatch custom Metal shaders via `mx.fast.metal_kernel` (no pure-MLX math fallback).\n"
            f"{spec}\n\n"
            f"{METAL_API_REF}\n\n"
            f"{extra}Reply with a single ```python ... ``` block."
        )
    return (
        f"Create a fused Metal autograd operation `{sig}` using `@mx.custom_function` + `.vjp` "
        f"and `mx.fast.metal_kernel` for forward and backward.\n"
        f"Details: {spec}\n\n"
        f"{METAL_API_REF}\n\n"
        f"{extra}Keep threadgroup size <= 256 and return one ```python ... ``` block."
    )
