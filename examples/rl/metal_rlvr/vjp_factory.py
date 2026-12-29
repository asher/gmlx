"""Compositional Pillar 1 factory: 138 additional @mx.custom_function + Metal .vjp tasks.

Combined with the 22 tasks in tasks_vjp_train.py, this yields 160 unique Pillar 1
training tasks partitioned cleanly into:
- sft_train (70 tasks): cold-start SFT via `gmlx train`
- rl_train  (90 tasks): disjoint multi-turn DAPO RLVR via `gmlx rl`

All 5 dev_vjp_* and 18 ood_vjp_* tasks remain strictly locked and disjoint.
"""

from __future__ import annotations

import math
from typing import Any

import mlx.core as mx
import numpy as np

from .autograd_helpers import fd_check_args, vjp_prompt
from .prompts import TaskSpec, make_sliced_strided, make_strided_2d, rng


def _fd(args: tuple[Any, ...], argnums: tuple[int, ...], **kw: Any) -> Any:
    return lambda fn: fd_check_args(fn, args, argnums, **kw)


def _unary_vjp_task(
    tid: str,
    split: str,
    fn_name: str,
    ktag: str,
    desc: str,
    np_fwd: Any,
    msl_fwd: str,
    msl_bwd: str,
    *,
    seed: int,
    shapes: tuple[tuple[int, ...], ...] = ((1,), (5, 13), (3, 7, 11)),
    x_scale: float = 1.5,
    x_shift: float = 0.0,
    positive_x: bool = False,
    strided: bool = False,
    eps: float = 2e-3,
    rtol: float = 1.5e-2,
    atol: float = 2e-3,
) -> TaskSpec:
    def _mk() -> list[dict[str, Any]]:
        g = rng(seed)
        cases = []
        for sh in shapes:
            if positive_x:
                x_np = g.uniform(0.35, 3.0, size=sh).astype(np.float32)
            else:
                x_np = (g.standard_normal(sh) * x_scale + x_shift).astype(np.float32)
            x_mx = make_strided_2d(x_np) if (strided and len(sh) == 2 and sh[0] > 1) else (
                make_sliced_strided(x_np) if (strided and len(sh) == 2) else mx.array(x_np)
            )
            y_np = np_fwd(x_np).astype(np.float32)
            cases.append({
                "args": (x_mx,),
                "expected": mx.array(y_np),
                "rtol": 1e-3,
                "atol": 1e-3,
                "min_parallel_work": int(np.prod(sh)),
                "grad_check": _fd(
                    (x_mx,), argnums=(0,), eps=eps, rtol=rtol, atol=atol, seed=seed + int(np.prod(sh))
                ),
            })
        return cases

    if strided:
        ref = (
            "import mlx.core as mx\n\n"
            f"_KF = mx.fast.metal_kernel(name='{ktag}_f', input_names=['x'], output_names=['out'], ensure_row_contiguous=False, source='''\n"
            "uint c = thread_position_in_grid.x, r = thread_position_in_grid.y;\n"
            "uint M = x_shape[0], N = x_shape[1]; if (r >= M || c >= N) return;\n"
            "float v = x[r * x_strides[0] + c * x_strides[1]];\n"
            f"{msl_fwd}\n"
            "out[r * N + c] = yv;\n"
            "''')\n"
            f"_KB = mx.fast.metal_kernel(name='{ktag}_b', input_names=['x', 'dy'], output_names=['dx'], ensure_row_contiguous=False, source='''\n"
            "uint c = thread_position_in_grid.x, r = thread_position_in_grid.y;\n"
            "uint M = x_shape[0], N = x_shape[1]; if (r >= M || c >= N) return;\n"
            "float v = x[r * x_strides[0] + c * x_strides[1]];\n"
            "float g = dy[r * dy_strides[0] + c * dy_strides[1]];\n"
            f"{msl_bwd}\n"
            "dx[r * N + c] = gv;\n"
            "''')\n\n"
            "@mx.custom_function\n"
            f"def {fn_name}(x: mx.array) -> mx.array:\n"
            "    m, n = x.shape; tx, ty = min(16, max(1, n)), min(16, max(1, m))\n"
            "    gx, gy = ((n + tx - 1) // tx) * tx, ((m + ty - 1) // ty) * ty\n"
            "    return _KF(inputs=[x], grid=(gx, gy, 1), threadgroup=(tx, ty, 1), output_shapes=[(m, n)], output_dtypes=[mx.float32])[0]\n\n"
            f"@{fn_name}.vjp\n"
            "def _bwd(primals, cotangents, outputs):\n"
            "    m, n = primals.shape; tx, ty = min(16, max(1, n)), min(16, max(1, m))\n"
            "    gx, gy = ((n + tx - 1) // tx) * tx, ((m + ty - 1) // ty) * ty\n"
            "    return _KB(inputs=[primals, cotangents], grid=(gx, gy, 1), threadgroup=(tx, ty, 1), output_shapes=[(m, n)], output_dtypes=[mx.float32])[0]\n"
        )
        return TaskSpec(
            tid, split, "metal", "vjp_strided", fn_name,
            vjp_prompt(tid, f"{fn_name}(x: mx.array) -> mx.array", desc, explicit_strides=True),
            _mk, ref, required_attrs=("custom_function", "vjp"), ban_contiguous=True,
        )

    ref = (
        "import mlx.core as mx\n\n"
        f"_KF = mx.fast.metal_kernel(name='{ktag}_f', input_names=['x'], output_names=['out'], source='''\n"
        "uint i = thread_position_in_grid.x; if (i >= (uint)x_shape[0]) return;\n"
        "float v = x[i];\n"
        f"{msl_fwd}\n"
        "out[i] = yv;\n"
        "''')\n"
        f"_KB = mx.fast.metal_kernel(name='{ktag}_b', input_names=['x', 'dy'], output_names=['dx'], source='''\n"
        "uint i = thread_position_in_grid.x; if (i >= (uint)x_shape[0]) return;\n"
        "float v = x[i]; float g = dy[i];\n"
        f"{msl_bwd}\n"
        "dx[i] = gv;\n"
        "''')\n\n"
        "@mx.custom_function\n"
        f"def {fn_name}(x: mx.array) -> mx.array:\n"
        "    sh = x.shape; xf = mx.contiguous(x).reshape(-1); n = xf.size; tg = min(256, max(1, n))\n"
        "    return _KF(inputs=[xf], grid=(((n + tg - 1) // tg) * tg, 1, 1), threadgroup=(tg, 1, 1), output_shapes=[(n,)], output_dtypes=[mx.float32])[0].reshape(sh)\n\n"
        f"@{fn_name}.vjp\n"
        "def _bwd(primals, cotangents, outputs):\n"
        "    sh = primals.shape; xf, df = mx.contiguous(primals).reshape(-1), mx.contiguous(cotangents).reshape(-1); n = xf.size; tg = min(256, max(1, n))\n"
        "    return _KB(inputs=[xf, df], grid=(((n + tg - 1) // tg) * tg, 1, 1), threadgroup=(tg, 1, 1), output_shapes=[(n,)], output_dtypes=[mx.float32])[0].reshape(sh)\n"
    )
    return TaskSpec(
        tid, split, "metal", "vjp_elem1", fn_name,
        vjp_prompt(tid, f"{fn_name}(x: mx.array) -> mx.array", desc),
        _mk, ref, required_attrs=("custom_function", "vjp"),
    )


def _binary_vjp_task(
    tid: str,
    split: str,
    fn_name: str,
    ktag: str,
    desc: str,
    np_fwd: Any,
    msl_fwd: str,
    msl_bwd: str,
    *,
    seed: int,
    shapes: tuple[tuple[int, ...], ...] = ((1, 5), (7, 13), (3, 5, 9)),
    a_scale: float = 1.2,
    b_scale: float = 1.2,
    pos_b: bool = False,
    strided: bool = False,
    eps: float = 2e-3,
    rtol: float = 1.5e-2,
    atol: float = 2e-3,
) -> TaskSpec:
    def _mk() -> list[dict[str, Any]]:
        g = rng(seed)
        cases = []
        for sh in shapes:
            a_np = (g.standard_normal(sh) * a_scale).astype(np.float32)
            b_np = g.uniform(0.3, 2.5, size=sh).astype(np.float32) if pos_b else (g.standard_normal(sh) * b_scale).astype(np.float32)
            a_mx = make_strided_2d(a_np) if (strided and len(sh) == 2 and sh[0] > 1) else mx.array(a_np)
            b_mx = make_sliced_strided(b_np) if (strided and len(sh) == 2) else mx.array(b_np)
            y_np = np_fwd(a_np, b_np).astype(np.float32)
            cases.append({
                "args": (a_mx, b_mx),
                "expected": mx.array(y_np),
                "rtol": 1e-3,
                "atol": 1e-3,
                "min_parallel_work": int(np.prod(sh)),
                "grad_check": _fd(
                    (a_mx, b_mx), argnums=(0, 1), eps=eps, rtol=rtol, atol=atol, seed=seed + int(np.prod(sh))
                ),
            })
        return cases

    if strided:
        ref = (
            "import mlx.core as mx\n\n"
            f"_KF = mx.fast.metal_kernel(name='{ktag}_f', input_names=['a', 'b'], output_names=['out'], ensure_row_contiguous=False, source='''\n"
            "uint c = thread_position_in_grid.x, r = thread_position_in_grid.y;\n"
            "uint M = a_shape[0], N = a_shape[1]; if (r >= M || c >= N) return;\n"
            "float va = a[r * a_strides[0] + c * a_strides[1]], vb = b[r * b_strides[0] + c * b_strides[1]];\n"
            f"{msl_fwd}\n"
            "out[r * N + c] = yv;\n"
            "''')\n"
            f"_KB = mx.fast.metal_kernel(name='{ktag}_b', input_names=['a', 'b', 'dy'], output_names=['da', 'db'], ensure_row_contiguous=False, source='''\n"
            "uint c = thread_position_in_grid.x, r = thread_position_in_grid.y;\n"
            "uint M = a_shape[0], N = a_shape[1]; if (r >= M || c >= N) return;\n"
            "float va = a[r * a_strides[0] + c * a_strides[1]], vb = b[r * b_strides[0] + c * b_strides[1]];\n"
            "float g = dy[r * dy_strides[0] + c * dy_strides[1]];\n"
            f"{msl_bwd}\n"
            "da[r * N + c] = ga; db[r * N + c] = gb;\n"
            "''')\n\n"
            "@mx.custom_function\n"
            f"def {fn_name}(a: mx.array, b: mx.array) -> mx.array:\n"
            "    m, n = a.shape; tx, ty = min(16, max(1, n)), min(16, max(1, m))\n"
            "    gx, gy = ((n + tx - 1) // tx) * tx, ((m + ty - 1) // ty) * ty\n"
            "    return _KF(inputs=[a, b], grid=(gx, gy, 1), threadgroup=(tx, ty, 1), output_shapes=[(m, n)], output_dtypes=[mx.float32])[0]\n\n"
            f"@{fn_name}.vjp\n"
            "def _bwd(primals, cotangents, outputs):\n"
            "    a, b = primals; m, n = a.shape; tx, ty = min(16, max(1, n)), min(16, max(1, m))\n"
            "    gx, gy = ((n + tx - 1) // tx) * tx, ((m + ty - 1) // ty) * ty\n"
            "    da, db = _KB(inputs=[a, b, cotangents], grid=(gx, gy, 1), threadgroup=(tx, ty, 1), output_shapes=[(m, n), (m, n)], output_dtypes=[mx.float32, mx.float32])\n"
            "    return (da, db)\n"
        )
        return TaskSpec(
            tid, split, "metal", "vjp_strided", fn_name,
            vjp_prompt(tid, f"{fn_name}(a: mx.array, b: mx.array) -> mx.array", desc, explicit_strides=True),
            _mk, ref, required_attrs=("custom_function", "vjp"), ban_contiguous=True,
        )

    ref = (
        "import mlx.core as mx\n\n"
        f"_KF = mx.fast.metal_kernel(name='{ktag}_f', input_names=['a', 'b'], output_names=['out'], source='''\n"
        "uint i = thread_position_in_grid.x; if (i >= (uint)a_shape[0]) return;\n"
        "float va = a[i], vb = b[i];\n"
        f"{msl_fwd}\n"
        "out[i] = yv;\n"
        "''')\n"
        f"_KB = mx.fast.metal_kernel(name='{ktag}_b', input_names=['a', 'b', 'dy'], output_names=['da', 'db'], source='''\n"
        "uint i = thread_position_in_grid.x; if (i >= (uint)a_shape[0]) return;\n"
        "float va = a[i], vb = b[i], g = dy[i];\n"
        f"{msl_bwd}\n"
        "da[i] = ga; db[i] = gb;\n"
        "''')\n\n"
        "@mx.custom_function\n"
        f"def {fn_name}(a: mx.array, b: mx.array) -> mx.array:\n"
        "    sh = a.shape; af, bf = mx.contiguous(a).reshape(-1), mx.contiguous(b).reshape(-1); n = af.size; tg = min(256, max(1, n))\n"
        "    return _KF(inputs=[af, bf], grid=(((n + tg - 1) // tg) * tg, 1, 1), threadgroup=(tg, 1, 1), output_shapes=[(n,)], output_dtypes=[mx.float32])[0].reshape(sh)\n\n"
        f"@{fn_name}.vjp\n"
        "def _bwd(primals, cotangents, outputs):\n"
        "    a, b = primals; sh = a.shape; af, bf, df = mx.contiguous(a).reshape(-1), mx.contiguous(b).reshape(-1), mx.contiguous(cotangents).reshape(-1); n = af.size; tg = min(256, max(1, n))\n"
        "    da, db = _KB(inputs=[af, bf, df], grid=(((n + tg - 1) // tg) * tg, 1, 1), threadgroup=(tg, 1, 1), output_shapes=[(n,), (n,)], output_dtypes=[mx.float32, mx.float32])\n"
        "    return (da.reshape(sh), db.reshape(sh))\n"
    )
    return TaskSpec(
        tid, split, "metal", "vjp_elem2", fn_name,
        vjp_prompt(tid, f"{fn_name}(a: mx.array, b: mx.array) -> mx.array", desc),
        _mk, ref, required_attrs=("custom_function", "vjp"),
    )


def _ternary_vjp_task(
    tid: str,
    split: str,
    fn_name: str,
    ktag: str,
    desc: str,
    np_fwd: Any,
    msl_fwd: str,
    msl_bwd: str,
    *,
    seed: int,
    shapes: tuple[tuple[int, ...], ...] = ((1, 5), (7, 11), (3, 5, 7)),
    pos_c: bool = False,
    eps: float = 2e-3,
    rtol: float = 1.5e-2,
    atol: float = 2e-3,
) -> TaskSpec:
    def _mk() -> list[dict[str, Any]]:
        g = rng(seed)
        cases = []
        for sh in shapes:
            a_np = (g.standard_normal(sh) * 1.1).astype(np.float32)
            b_np = (g.standard_normal(sh) * 1.1).astype(np.float32)
            c_np = g.uniform(0.3, 2.0, size=sh).astype(np.float32) if pos_c else (g.standard_normal(sh) * 1.1).astype(np.float32)
            y_np = np_fwd(a_np, b_np, c_np).astype(np.float32)
            cases.append({
                "args": (mx.array(a_np), mx.array(b_np), mx.array(c_np)),
                "expected": mx.array(y_np),
                "rtol": 1e-3,
                "atol": 1e-3,
                "min_parallel_work": int(np.prod(sh)),
                "grad_check": _fd(
                    (mx.array(a_np), mx.array(b_np), mx.array(c_np)),
                    argnums=(0, 1, 2), eps=eps, rtol=rtol, atol=atol, seed=seed + int(np.prod(sh)),
                ),
            })
        return cases

    ref = (
        "import mlx.core as mx\n\n"
        f"_KF = mx.fast.metal_kernel(name='{ktag}_f', input_names=['a', 'b', 'c'], output_names=['out'], source='''\n"
        "uint i = thread_position_in_grid.x; if (i >= (uint)a_shape[0]) return;\n"
        "float va = a[i], vb = b[i], vc = c[i];\n"
        f"{msl_fwd}\n"
        "out[i] = yv;\n"
        "''')\n"
        f"_KB = mx.fast.metal_kernel(name='{ktag}_b', input_names=['a', 'b', 'c', 'dy'], output_names=['da', 'db', 'dc'], source='''\n"
        "uint i = thread_position_in_grid.x; if (i >= (uint)a_shape[0]) return;\n"
        "float va = a[i], vb = b[i], vc = c[i], g = dy[i];\n"
        f"{msl_bwd}\n"
        "da[i] = ga; db[i] = gb; dc[i] = gc;\n"
        "''')\n\n"
        "@mx.custom_function\n"
        f"def {fn_name}(a: mx.array, b: mx.array, c: mx.array) -> mx.array:\n"
        "    sh = a.shape; af, bf, cf = mx.contiguous(a).reshape(-1), mx.contiguous(b).reshape(-1), mx.contiguous(c).reshape(-1); n = af.size; tg = min(256, max(1, n))\n"
        "    return _KF(inputs=[af, bf, cf], grid=(((n + tg - 1) // tg) * tg, 1, 1), threadgroup=(tg, 1, 1), output_shapes=[(n,)], output_dtypes=[mx.float32])[0].reshape(sh)\n\n"
        f"@{fn_name}.vjp\n"
        "def _bwd(primals, cotangents, outputs):\n"
        "    a, b, c = primals; sh = a.shape; af, bf, cf, df = mx.contiguous(a).reshape(-1), mx.contiguous(b).reshape(-1), mx.contiguous(c).reshape(-1), mx.contiguous(cotangents).reshape(-1); n = af.size; tg = min(256, max(1, n))\n"
        "    da, db, dc = _KB(inputs=[af, bf, cf, df], grid=(((n + tg - 1) // tg) * tg, 1, 1), threadgroup=(tg, 1, 1), output_shapes=[(n,), (n,), (n,)], output_dtypes=[mx.float32, mx.float32, mx.float32])\n"
        "    return (da.reshape(sh), db.reshape(sh), dc.reshape(sh))\n"
    )
    return TaskSpec(
        tid, split, "metal", "vjp_elem3", fn_name,
        vjp_prompt(tid, f"{fn_name}(a: mx.array, b: mx.array, c: mx.array) -> mx.array", desc),
        _mk, ref, required_attrs=("custom_function", "vjp"),
    )


def _scalar_param_vjp_task(
    tid: str,
    split: str,
    fn_name: str,
    ktag: str,
    param_name: str,
    default_val: float,
    test_vals: tuple[float, float, float],
    desc: str,
    np_fwd: Any,
    msl_fwd: str,
    msl_bwd: str,
    *,
    seed: int,
    binary: bool = False,
) -> TaskSpec:
    shapes = ((1, 5), (7, 13), (3, 5, 9))

    def _mk() -> list[dict[str, Any]]:
        g = rng(seed)
        cases = []
        for sh, pv in zip(shapes, test_vals):
            a_np = (g.standard_normal(sh) * 1.4).astype(np.float32)
            if binary:
                b_np = (g.standard_normal(sh) * 1.4).astype(np.float32)
                y_np = np_fwd(a_np, b_np, pv).astype(np.float32)
                a_mx, b_mx = mx.array(a_np), mx.array(b_np)
                cases.append({
                    "args": (a_mx, b_mx, pv),
                    "expected": mx.array(y_np),
                    "rtol": 1e-3,
                    "atol": 1e-3,
                    "min_parallel_work": int(np.prod(sh)),
                    "grad_check": _fd(
                        (a_mx, b_mx, pv), argnums=(0, 1), eps=2e-3, rtol=1.5e-2, atol=2e-3, seed=seed + int(np.prod(sh))
                    ),
                })
            else:
                y_np = np_fwd(a_np, pv).astype(np.float32)
                a_mx = mx.array(a_np)
                cases.append({
                    "args": (a_mx, pv),
                    "expected": mx.array(y_np),
                    "rtol": 1e-3,
                    "atol": 1e-3,
                    "min_parallel_work": int(np.prod(sh)),
                    "grad_check": _fd(
                        (a_mx, pv), argnums=(0,), eps=2e-3, rtol=1.5e-2, atol=2e-3, seed=seed + int(np.prod(sh))
                    ),
                })
        return cases

    if binary:
        sig = f"{fn_name}(a: mx.array, b: mx.array, {param_name}: float = {default_val}) -> mx.array"
        ref = (
            "import mlx.core as mx\n\n"
            f"_KF = mx.fast.metal_kernel(name='{ktag}_f', input_names=['a', 'b', 'cfg'], output_names=['out'], source='''\n"
            "uint i = thread_position_in_grid.x; if (i >= (uint)a_shape[0]) return;\n"
            "float va = a[i], vb = b[i], p = cfg[0];\n"
            f"{msl_fwd}\n"
            "out[i] = yv;\n"
            "''')\n"
            f"_KB = mx.fast.metal_kernel(name='{ktag}_b', input_names=['a', 'b', 'dy', 'cfg'], output_names=['da', 'db'], source='''\n"
            "uint i = thread_position_in_grid.x; if (i >= (uint)a_shape[0]) return;\n"
            "float va = a[i], vb = b[i], g = dy[i], p = cfg[0];\n"
            f"{msl_bwd}\n"
            "da[i] = ga; db[i] = gb;\n"
            "''')\n\n"
            f"def {sig}:\n"
            "    cfg = mx.array([float(" + param_name + ")], dtype=mx.float32)\n"
            "    @mx.custom_function\n"
            "    def _op(aa, bb):\n"
            "        sh = aa.shape; af, bf = mx.contiguous(aa).reshape(-1), mx.contiguous(bb).reshape(-1); n = af.size; tg = min(256, max(1, n))\n"
            "        return _KF(inputs=[af, bf, cfg], grid=(((n + tg - 1) // tg) * tg, 1, 1), threadgroup=(tg, 1, 1), output_shapes=[(n,)], output_dtypes=[mx.float32])[0].reshape(sh)\n"
            "    @_op.vjp\n"
            "    def _bwd(primals, cotangents, outputs):\n"
            "        aa, bb = primals; sh = aa.shape; af, bf, df = mx.contiguous(aa).reshape(-1), mx.contiguous(bb).reshape(-1), mx.contiguous(cotangents).reshape(-1); n = af.size; tg = min(256, max(1, n))\n"
            "        da, db = _KB(inputs=[af, bf, df, cfg], grid=(((n + tg - 1) // tg) * tg, 1, 1), threadgroup=(tg, 1, 1), output_shapes=[(n,), (n,)], output_dtypes=[mx.float32, mx.float32])\n"
            "        return (da.reshape(sh), db.reshape(sh))\n"
            "    return _op(a, b)\n"
        )
    else:
        sig = f"{fn_name}(x: mx.array, {param_name}: float = {default_val}) -> mx.array"
        ref = (
            "import mlx.core as mx\n\n"
            f"_KF = mx.fast.metal_kernel(name='{ktag}_f', input_names=['x', 'cfg'], output_names=['out'], source='''\n"
            "uint i = thread_position_in_grid.x; if (i >= (uint)x_shape[0]) return;\n"
            "float v = x[i], p = cfg[0];\n"
            f"{msl_fwd}\n"
            "out[i] = yv;\n"
            "''')\n"
            f"_KB = mx.fast.metal_kernel(name='{ktag}_b', input_names=['x', 'dy', 'cfg'], output_names=['dx'], source='''\n"
            "uint i = thread_position_in_grid.x; if (i >= (uint)x_shape[0]) return;\n"
            "float v = x[i], g = dy[i], p = cfg[0];\n"
            f"{msl_bwd}\n"
            "dx[i] = gv;\n"
            "''')\n\n"
            f"def {sig}:\n"
            "    cfg = mx.array([float(" + param_name + ")], dtype=mx.float32)\n"
            "    @mx.custom_function\n"
            "    def _op(xx):\n"
            "        sh = xx.shape; xf = mx.contiguous(xx).reshape(-1); n = xf.size; tg = min(256, max(1, n))\n"
            "        return _KF(inputs=[xf, cfg], grid=(((n + tg - 1) // tg) * tg, 1, 1), threadgroup=(tg, 1, 1), output_shapes=[(n,)], output_dtypes=[mx.float32])[0].reshape(sh)\n"
            "    @_op.vjp\n"
            "    def _bwd(primals, cotangents, outputs):\n"
            "        sh = primals.shape; xf, df = mx.contiguous(primals).reshape(-1), mx.contiguous(cotangents).reshape(-1); n = xf.size; tg = min(256, max(1, n))\n"
            "        return _KB(inputs=[xf, df, cfg], grid=(((n + tg - 1) // tg) * tg, 1, 1), threadgroup=(tg, 1, 1), output_shapes=[(n,)], output_dtypes=[mx.float32])[0].reshape(sh)\n"
            "    return _op(x)\n"
        )
    return TaskSpec(
        tid, split, "metal", "vjp_elem2" if binary else "vjp_elem1", fn_name,
        vjp_prompt(tid, sig, desc),
        _mk, ref, required_attrs=("custom_function", "vjp"),
    )


def _ste_grad_check(fn: Any, x: mx.array) -> tuple[bool, str]:
    x0 = mx.contiguous(x)
    w = mx.array(np.random.default_rng(7711 + x0.size).standard_normal(x0.shape).astype(np.float32))
    grad = mx.grad(lambda z: mx.sum(fn(z) * w))(x0)
    mx.eval(grad)
    diff = float(mx.max(mx.abs(grad - w)).item())
    return (diff <= 1e-4, f"ste_grad_diff={diff:.3g}")


def _ste_clip_grad_check(lo: float, hi: float) -> Any:
    def _chk(fn: Any, x: mx.array) -> tuple[bool, str]:
        x0 = mx.contiguous(x)
        w = mx.array(np.random.default_rng(7722 + x0.size).standard_normal(x0.shape).astype(np.float32))
        grad = mx.grad(lambda z: mx.sum(fn(z) * w))(x0)
        mx.eval(grad)
        mask = ((x0 >= lo) & (x0 <= hi)).astype(mx.float32)
        diff = float(mx.max(mx.abs(grad - w * mask)).item())
        return (diff <= 1e-4, f"ste_clip_grad_diff={diff:.3g}")

    return _chk


def get_factory_vjp_tasks() -> list[TaskSpec]:
    """Return 138 additional Pillar 1 VJP tasks (split cleanly across sft_train and rl_train)."""
    tasks: list[TaskSpec] = []

    # =========================================================================
    # A. Unary Activations & Nonlinearities (26 tasks: 12 sft_train + 14 rl_train)
    # =========================================================================
    unary_specs = [
        # (tid, split, fn_name, ktag, desc, np_fwd, msl_fwd, msl_bwd, kwargs)
        ("fv_u_silu", "sft_train", "metal_vjp_silu", "fvu_silu",
         "Compute elementwise SiLU `x * sigmoid(x)` on float32 tensors with custom Metal forward and `.vjp` backward.",
         lambda x: x / (1.0 + np.exp(-x)),
         "float s = 1.0f / (1.0f + metal::exp(-v)); float yv = v * s;",
         "float s = 1.0f / (1.0f + metal::exp(-v)); float gv = g * s * (1.0f + v * (1.0f - s));",
         {"seed": 5001}),
        ("fv_u_softsign", "sft_train", "metal_vjp_softsign", "fvu_ssgn",
         "Compute elementwise Softsign `x / (1 + |x|)` on float32 tensors with custom Metal forward and `.vjp` backward.",
         lambda x: x / (1.0 + np.abs(x)),
         "float d = 1.0f + metal::abs(v); float yv = v / d;",
         "float d = 1.0f + metal::abs(v); float gv = g / (d * d);",
         {"seed": 5002}),
        ("fv_u_tanhshrink", "sft_train", "metal_vjp_tanhshrink", "fvu_tshk",
         "Compute elementwise Tanhshrink `x - tanh(x)` on float32 tensors with custom Metal forward and `.vjp` backward.",
         lambda x: x - np.tanh(x),
         "float yv = v - metal::tanh(v);",
         "float t = metal::tanh(v); float gv = g * (t * t);",
         {"seed": 5003}),
        ("fv_u_log_sigmoid", "sft_train", "metal_vjp_log_sigmoid", "fvu_lsig",
         "Compute numerically stable elementwise `log(sigmoid(x)) = -log(1 + exp(-x))` on float32 tensors with custom Metal forward and `.vjp` backward.",
         lambda x: -np.logaddexp(0.0, -x),
         "float yv = (v >= 0.0f) ? -metal::log(1.0f + metal::exp(-v)) : (v - metal::log(1.0f + metal::exp(v)));",
         "float gv = g / (1.0f + metal::exp(v));",
         {"seed": 5004}),
        ("fv_u_selu", "sft_train", "metal_vjp_selu", "fvu_selu",
         "Compute elementwise SELU `1.050700987 * (x if x > 0 else 1.673263242 * (exp(x) - 1))` on float32 tensors with custom Metal forward and `.vjp` backward.",
         lambda x: 1.050700987 * np.where(x > 0.0, x, 1.673263242 * (np.exp(x) - 1.0)),
         "float yv = 1.050700987f * ((v > 0.0f) ? v : 1.673263242f * (metal::exp(v) - 1.0f));",
         "float gv = g * 1.050700987f * ((v > 0.0f) ? 1.0f : 1.673263242f * metal::exp(v));",
         {"seed": 5005, "x_scale": 1.2}),
        ("fv_u_hardsigmoid", "sft_train", "metal_vjp_hardsigmoid", "fvu_hsig",
         "Compute elementwise Hardsigmoid `clamp((x + 3) / 6, 0, 1)` on float32 tensors with custom Metal forward and `.vjp` backward.",
         lambda x: np.clip((x + 3.0) / 6.0, 0.0, 1.0),
         "float yv = metal::clamp((v + 3.0f) / 6.0f, 0.0f, 1.0f);",
         "float gv = (v > -3.0f && v < 3.0f) ? (g / 6.0f) : 0.0f;",
         {"seed": 5006, "x_scale": 2.2}),
        ("fv_u_atan_act", "sft_train", "metal_vjp_atan_act", "fvu_atan",
         "Compute elementwise `atan(x)` on float32 tensors with custom Metal forward and `.vjp` backward.",
         lambda x: np.arctan(x),
         "float yv = metal::atan(v);",
         "float gv = g / (1.0f + v * v);",
         {"seed": 5007}),
        ("fv_u_bent_id", "sft_train", "metal_vjp_bent_identity", "fvu_bent",
         "Compute elementwise Bent Identity `(sqrt(x^2 + 1) - 1) / 2 + x` on float32 tensors with custom Metal forward and `.vjp` backward.",
         lambda x: (np.sqrt(x * x + 1.0) - 1.0) * 0.5 + x,
         "float s = metal::sqrt(v * v + 1.0f); float yv = 0.5f * (s - 1.0f) + v;",
         "float s = metal::sqrt(v * v + 1.0f); float gv = g * (v / (2.0f * s) + 1.0f);",
         {"seed": 5008}),
        ("fv_u_gaussian", "sft_train", "metal_vjp_gaussian_act", "fvu_gaus",
         "Compute elementwise Gaussian activation `exp(-0.5 * x^2)` on float32 tensors with custom Metal forward and `.vjp` backward.",
         lambda x: np.exp(-0.5 * x * x),
         "float yv = metal::exp(-0.5f * v * v);",
         "float gv = g * (-v * metal::exp(-0.5f * v * v));",
         {"seed": 5009}),
        ("fv_u_relu_pow2", "sft_train", "metal_vjp_squared_relu", "fvu_rl2",
         "Compute elementwise Squared ReLU `max(x, 0)^2` on float32 tensors with custom Metal forward and `.vjp` backward.",
         lambda x: np.maximum(x, 0.0) ** 2,
         "float p = metal::max(v, 0.0f); float yv = p * p;",
         "float gv = (v > 0.0f) ? (g * 2.0f * v) : 0.0f;",
         {"seed": 5010}),
        ("fv_u_sin_sq", "sft_train", "metal_vjp_sin_squared", "fvu_snsq",
         "Compute elementwise `x + sin(x)^2` (Snake activation with a=1) on float32 tensors with custom Metal forward and `.vjp` backward.",
         lambda x: x + np.sin(x) ** 2,
         "float sn = metal::sin(v); float yv = v + sn * sn;",
         "float gv = g * (1.0f + metal::sin(2.0f * v));",
         {"seed": 5011}),
        ("fv_u_rsqrt_shift", "sft_train", "metal_vjp_rsqrt_shift", "fvu_rsq",
         "Compute elementwise `1 / sqrt(x^2 + 0.5)` on float32 tensors with custom Metal forward and `.vjp` backward.",
         lambda x: 1.0 / np.sqrt(x * x + 0.5),
         "float yv = metal::rsqrt(v * v + 0.5f);",
         "float d = v * v + 0.5f; float gv = -g * v / (d * metal::sqrt(d));",
         {"seed": 5012}),
        # rl_train unary (14 tasks)
        ("fv_u_quick_gelu", "rl_train", "metal_vjp_quick_gelu", "fvu_qgel",
         "Compute elementwise QuickGELU `x * sigmoid(1.702 * x)` on float32 tensors with custom Metal forward and `.vjp` backward.",
         lambda x: x / (1.0 + np.exp(-1.702 * x)),
         "float s = 1.0f / (1.0f + metal::exp(-1.702f * v)); float yv = v * s;",
         "float s = 1.0f / (1.0f + metal::exp(-1.702f * v)); float gv = g * s * (1.0f + 1.702f * v * (1.0f - s));",
         {"seed": 5013}),
        ("fv_u_relu_pow3", "rl_train", "metal_vjp_cubed_relu", "fvu_rl3",
         "Compute elementwise Cubed ReLU `max(x, 0)^3` on float32 tensors with custom Metal forward and `.vjp` backward.",
         lambda x: np.maximum(x, 0.0) ** 3,
         "float p = metal::max(v, 0.0f); float yv = p * p * p;",
         "float gv = (v > 0.0f) ? (g * 3.0f * v * v) : 0.0f;",
         {"seed": 5014, "x_scale": 1.0}),
        ("fv_u_softplus_1", "rl_train", "metal_vjp_softplus", "fvu_sp1",
         "Compute numerically stable elementwise `softplus(x) = log(1 + exp(x))` on float32 tensors with custom Metal forward and `.vjp` backward.",
         lambda x: np.logaddexp(0.0, x),
         "float yv = (v > 20.0f) ? v : metal::log(1.0f + metal::exp(v));",
         "float gv = g / (1.0f + metal::exp(-v));",
         {"seed": 5015}),
        ("fv_u_silu_sq", "rl_train", "metal_vjp_silu_squared", "fvu_sl2",
         "Compute elementwise `(x * sigmoid(x))^2` on float32 tensors with custom Metal forward and `.vjp` backward.",
         lambda x: (x / (1.0 + np.exp(-x))) ** 2,
         "float s = 1.0f / (1.0f + metal::exp(-v)); float u = v * s; float yv = u * u;",
         "float s = 1.0f / (1.0f + metal::exp(-v)); float u = v * s; float du = s * (1.0f + v * (1.0f - s)); float gv = g * 2.0f * u * du;",
         {"seed": 5016, "x_scale": 1.1}),
        ("fv_u_isru", "rl_train", "metal_vjp_isru", "fvu_isru",
         "Compute elementwise ISRU `x / sqrt(1 + x^2)` on float32 tensors with custom Metal forward and `.vjp` backward.",
         lambda x: x / np.sqrt(1.0 + x * x),
         "float yv = v * metal::rsqrt(1.0f + v * v);",
         "float d = 1.0f + v * v; float gv = g / (d * metal::sqrt(d));",
         {"seed": 5017}),
        ("fv_u_asinh_damp", "rl_train", "metal_vjp_asinh_damp", "fvu_asd",
         "Compute elementwise `asinh(x) * exp(-0.15 * x^2)` on float32 tensors with custom Metal forward and `.vjp` backward.",
         lambda x: np.arcsinh(x) * np.exp(-0.15 * x * x),
         "float e = metal::exp(-0.15f * v * v); float yv = metal::asinh(v) * e;",
         "float e = metal::exp(-0.15f * v * v), a = metal::asinh(v); float gv = g * e * (metal::rsqrt(v * v + 1.0f) - 0.3f * v * a);",
         {"seed": 5018}),
        ("fv_u_cos_gate", "rl_train", "metal_vjp_cos_gate", "fvu_cgt",
         "Compute elementwise `x * (0.5 + 0.5 * cos(x))` on float32 tensors with custom Metal forward and `.vjp` backward.",
         lambda x: x * (0.5 + 0.5 * np.cos(x)),
         "float yv = v * (0.5f + 0.5f * metal::cos(v));",
         "float gv = g * (0.5f + 0.5f * metal::cos(v) - 0.5f * v * metal::sin(v));",
         {"seed": 5019}),
        ("fv_u_recip_pos", "rl_train", "metal_vjp_recip_pos", "fvu_rcp",
         "Compute elementwise `1 / (x + 0.5)` on positive float32 tensors (`x > 0`) with custom Metal forward and `.vjp` backward.",
         lambda x: 1.0 / (x + 0.5),
         "float yv = 1.0f / (v + 0.5f);",
         "float d = v + 0.5f; float gv = -g / (d * d);",
         {"seed": 5020, "positive_x": True}),
        ("fv_u_xlogx", "rl_train", "metal_vjp_xlogx", "fvu_xlx",
         "Compute elementwise `x * log(x)` on positive float32 tensors (`x > 0`) with custom Metal forward and `.vjp` backward.",
         lambda x: x * np.log(x),
         "float yv = v * metal::log(v);",
         "float gv = g * (metal::log(v) + 1.0f);",
         {"seed": 5021, "positive_x": True}),
        ("fv_u_tanh_cube", "rl_train", "metal_vjp_tanh_cubic", "fvu_tcub",
         "Compute elementwise `tanh(x + 0.1 * x^3)` on float32 tensors with custom Metal forward and `.vjp` backward.",
         lambda x: np.tanh(x + 0.1 * x * x * x),
         "float yv = metal::tanh(v + 0.1f * v * v * v);",
         "float t = metal::tanh(v + 0.1f * v * v * v); float gv = g * (1.0f - t * t) * (1.0f + 0.3f * v * v);",
         {"seed": 5022, "x_scale": 1.1}),
        ("fv_u_sig_exp", "rl_train", "metal_vjp_sigmoid_scaled", "fvu_sigs",
         "Compute elementwise `2 * sigmoid(x) - 1` (bipolar sigmoid) on float32 tensors with custom Metal forward and `.vjp` backward.",
         lambda x: 2.0 / (1.0 + np.exp(-x)) - 1.0,
         "float s = 1.0f / (1.0f + metal::exp(-v)); float yv = 2.0f * s - 1.0f;",
         "float s = 1.0f / (1.0f + metal::exp(-v)); float gv = g * 2.0f * s * (1.0f - s);",
         {"seed": 5023}),
        ("fv_u_erf_tanh_gate", "rl_train", "metal_vjp_x_atan", "fvu_xatn",
         "Compute elementwise `x * atan(x)` on float32 tensors with custom Metal forward and `.vjp` backward.",
         lambda x: x * np.arctan(x),
         "float yv = v * metal::atan(v);",
         "float gv = g * (metal::atan(v) + v / (1.0f + v * v));",
         {"seed": 5024}),
        ("fv_u_exp_neg_abs_s", "rl_train", "metal_vjp_smooth_laplace", "fvu_slap",
         "Compute elementwise `exp(-sqrt(x^2 + 0.25))` on float32 tensors with custom Metal forward and `.vjp` backward.",
         lambda x: np.exp(-np.sqrt(x * x + 0.25)),
         "float r = metal::sqrt(v * v + 0.25f); float yv = metal::exp(-r);",
         "float r = metal::sqrt(v * v + 0.25f); float gv = g * (-metal::exp(-r) * v / r);",
         {"seed": 5025}),
        ("fv_u_sqrt_pos", "rl_train", "metal_vjp_sqrt_shift", "fvu_sqsh",
         "Compute elementwise `sqrt(x + 0.25)` on positive float32 tensors (`x > 0`) with custom Metal forward and `.vjp` backward.",
         lambda x: np.sqrt(x + 0.25),
         "float yv = metal::sqrt(v + 0.25f);",
         "float gv = g * (0.5f * metal::rsqrt(v + 0.25f));",
         {"seed": 5026, "positive_x": True}),
    ]
    for tid, sp, fn, kt, desc, nf, mf, mb, kw in unary_specs:
        tasks.append(_unary_vjp_task(tid, sp, fn, kt, desc, nf, mf, mb, **kw))

    # =========================================================================
    # B. Scalar-Param VJP Ops (12 tasks: 6 sft_train + 6 rl_train)
    # =========================================================================
    scalar_specs = [
        ("fv_sp_leaky_relu", "sft_train", "metal_vjp_leaky_relu", "fvsp_lr", "slope", 0.1, (0.05, 0.2, 0.15), False,
         "Compute LeakyReLU `x if x >= 0 else slope * x` on float32 `x` with custom Metal forward and `.vjp` backward.",
         lambda x, p: np.where(x >= 0.0, x, p * x),
         "float yv = (v >= 0.0f) ? v : (p * v);",
         "float gv = g * ((v >= 0.0f) ? 1.0f : p);", 5101),
        ("fv_sp_celu", "sft_train", "metal_vjp_celu", "fvsp_ce", "alpha", 1.0, (0.5, 1.0, 2.0), False,
         "Compute CELU `max(0, x) + min(0, alpha * (exp(x / alpha) - 1))` on float32 `x` with custom Metal forward and `.vjp` backward.",
         lambda x, p: np.where(x >= 0.0, x, p * (np.exp(x / p) - 1.0)),
         "float yv = (v >= 0.0f) ? v : (p * (metal::exp(v / p) - 1.0f));",
         "float gv = g * ((v >= 0.0f) ? 1.0f : metal::exp(v / p));", 5102),
        ("fv_sp_softplus_b", "sft_train", "metal_vjp_softplus_beta", "fvsp_spb", "beta", 2.0, (1.0, 2.0, 3.0), False,
         "Compute parametric Softplus `(1 / beta) * log(1 + exp(beta * x))` on float32 `x` with custom Metal forward and `.vjp` backward.",
         lambda x, p: np.logaddexp(0.0, p * x) / p,
         "float bv = p * v; float yv = ((bv > 20.0f) ? bv : metal::log(1.0f + metal::exp(bv))) / p;",
         "float gv = g / (1.0f + metal::exp(-p * v));", 5103),
        ("fv_sp_snake", "sft_train", "metal_vjp_snake_a", "fvsp_snk", "freq", 1.5, (0.5, 1.5, 2.0), False,
         "Compute Snake activation `x + (1 / freq) * sin(freq * x)^2` on float32 `x` with custom Metal forward and `.vjp` backward.",
         lambda x, p: x + (np.sin(p * x) ** 2) / p,
         "float sn = metal::sin(p * v); float yv = v + (sn * sn) / p;",
         "float gv = g * (1.0f + metal::sin(2.0f * p * v));", 5104),
        ("fv_sp_smooth_l1", "sft_train", "metal_vjp_smooth_l1", "fvsp_sl1", "beta", 1.0, (0.5, 1.0, 2.0), True,
         "Compute elementwise Smooth L1 loss between `a` and `b`: `0.5 * d^2 / beta` if `|d| < beta` else `|d| - 0.5 * beta` (`d = a - b`) with custom Metal forward and `.vjp` backward.",
         lambda a, b, p: np.where(np.abs(a - b) < p, 0.5 * (a - b) ** 2 / p, np.abs(a - b) - 0.5 * p),
         "float d = va - vb, ad = metal::abs(d); float yv = (ad < p) ? (0.5f * d * d / p) : (ad - 0.5f * p);",
         "float d = va - vb, ad = metal::abs(d); float dd = (ad < p) ? (d / p) : ((d >= 0.0f) ? 1.0f : -1.0f); float ga = g * dd; float gb = -ga;", 5105),
        ("fv_sp_geman_mcclure", "sft_train", "metal_vjp_geman_mcclure", "fvsp_gmc", "sigma", 1.5, (0.8, 1.5, 2.5), True,
         "Compute elementwise Geman-McClure robust loss `(a - b)^2 / (sigma^2 + (a - b)^2)` with custom Metal forward and `.vjp` backward.",
         lambda a, b, p: ((a - b) ** 2) / (p * p + (a - b) ** 2),
         "float d = va - vb, d2 = d * d, s2 = p * p; float yv = d2 / (s2 + d2);",
         "float d = va - vb, s2 = p * p, den = s2 + d * d; float ga = g * (2.0f * d * s2) / (den * den); float gb = -ga;", 5106),
        # rl_train scalar-param (6 tasks)
        ("fv_sp_exp_damp", "rl_train", "metal_vjp_exp_damp", "fvsp_edp", "alpha", 0.25, (0.1, 0.25, 0.5), False,
         "Compute damped linear `x * exp(-alpha * x^2)` on float32 `x` with custom Metal forward and `.vjp` backward.",
         lambda x, p: x * np.exp(-p * x * x),
         "float yv = v * metal::exp(-p * v * v);",
         "float e = metal::exp(-p * v * v); float gv = g * e * (1.0f - 2.0f * p * v * v);", 5107),
        ("fv_sp_x_tanh_scale", "rl_train", "metal_vjp_scaled_x_tanh", "fvsp_sxt", "gain", 1.4, (0.5, 1.4, 2.0), False,
         "Compute `gain * x * tanh(x)` on float32 `x` with custom Metal forward and `.vjp` backward.",
         lambda x, p: p * x * np.tanh(x),
         "float yv = p * v * metal::tanh(v);",
         "float t = metal::tanh(v); float gv = g * p * (t + v * (1.0f - t * t));", 5108),
        ("fv_sp_softshrink_s", "rl_train", "metal_vjp_smooth_shrink", "fvsp_ssh", "lam", 0.5, (0.2, 0.5, 1.0), False,
         "Compute smooth shrinkage `x - lam * tanh(x / lam)` on float32 `x` with custom Metal forward and `.vjp` backward.",
         lambda x, p: x - p * np.tanh(x / p),
         "float yv = v - p * metal::tanh(v / p);",
         "float t = metal::tanh(v / p); float gv = g * (t * t);", 5109),
        ("fv_sp_log_cosh_s", "rl_train", "metal_vjp_scaled_log_cosh", "fvsp_slc", "scale", 1.5, (0.5, 1.5, 2.5), True,
         "Compute elementwise `(1 / scale) * log(cosh(scale * (a - b)))` (numerically stable) with custom Metal forward and `.vjp` backward.",
         lambda a, b, p: (np.abs(p * (a - b)) + np.log1p(np.exp(-2.0 * np.abs(p * (a - b)))) - math.log(2.0)) / p,
         "float z = p * (va - vb), az = metal::abs(z); float yv = (az + metal::log(1.0f + metal::exp(-2.0f * az)) - 0.69314718f) / p;",
         "float ga = g * metal::tanh(p * (va - vb)); float gb = -ga;", 5110),
        ("fv_sp_asym_l2", "rl_train", "metal_vjp_asym_l2", "fvsp_al2", "tau", 0.7, (0.3, 0.7, 0.8), True,
         "Compute elementwise expectile / asymmetric squared error `w * (a - b)^2` where `w = tau` if `a >= b` else `1 - tau` with custom Metal forward and `.vjp` backward.",
         lambda a, b, p: np.where(a >= b, p, 1.0 - p) * (a - b) ** 2,
         "float d = va - vb, w = (d >= 0.0f) ? p : (1.0f - p); float yv = w * d * d;",
         "float d = va - vb, w = (d >= 0.0f) ? p : (1.0f - p); float ga = g * 2.0f * w * d; float gb = -ga;", 5111),
        ("fv_sp_rel_l2", "rl_train", "metal_vjp_smooth_rel_err", "fvsp_rle", "eps", 0.5, (0.25, 0.5, 1.0), True,
         "Compute elementwise smooth relative squared error `(a - b)^2 / (b^2 + eps)` with custom Metal forward and `.vjp` backward.",
         lambda a, b, p: ((a - b) ** 2) / (b * b + p),
         "float d = va - vb, den = vb * vb + p; float yv = (d * d) / den;",
         "float d = va - vb, den = vb * vb + p; float ga = g * (2.0f * d / den); float gb = g * ((-2.0f * d * den - d * d * 2.0f * vb) / (den * den));", 5112),
    ]
    for tid, sp, fn, kt, pn, dv, tvs, is_bin, desc, nf, mf, mb, sd in scalar_specs:
        tasks.append(_scalar_param_vjp_task(tid, sp, fn, kt, pn, dv, tvs, desc, nf, mf, mb, seed=sd, binary=is_bin))

    # =========================================================================
    # C. Binary & Ternary Fused Gated Units & Losses (32 tasks: 14 sft_train + 18 rl_train)
    # =========================================================================
    binary_specs = [
        ("fv_b_siglu", "sft_train", "metal_vjp_siglu", "fvb_sgl",
         "Compute elementwise Sigmoid-GLU `sigmoid(a) * b` on float32 `(a, b)` with custom Metal forward and `.vjp` backward.",
         lambda a, b: (1.0 / (1.0 + np.exp(-a))) * b,
         "float s = 1.0f / (1.0f + metal::exp(-va)); float yv = s * vb;",
         "float s = 1.0f / (1.0f + metal::exp(-va)); float ga = g * vb * s * (1.0f - s); float gb = g * s;",
         {"seed": 5201}),
        ("fv_b_mish_glu", "sft_train", "metal_vjp_mish_glu", "fvb_mgl",
         "Compute elementwise Mish-GLU `(a * tanh(log(1 + exp(a)))) * b` on float32 `(a, b)` with custom Metal forward and `.vjp` backward.",
         lambda a, b: (a * np.tanh(np.logaddexp(0.0, a))) * b,
         "float sp = (va > 20.0f) ? va : metal::log(1.0f + metal::exp(va)); float yv = (va * metal::tanh(sp)) * vb;",
         "float sp = (va > 20.0f) ? va : metal::log(1.0f + metal::exp(va)); float t = metal::tanh(sp); float sg = 1.0f / (1.0f + metal::exp(-va)); float dm = t + va * (1.0f - t * t) * sg; float ga = g * vb * dm; float gb = g * va * t;",
         {"seed": 5202}),
        ("fv_b_hardswish_glu", "sft_train", "metal_vjp_hardswish_glu", "fvb_hgl",
         "Compute elementwise HardSwish-GLU `(a * clamp(a + 3, 0, 6) / 6) * b` on float32 `(a, b)` with custom Metal forward and `.vjp` backward.",
         lambda a, b: (a * np.clip(a + 3.0, 0.0, 6.0) / 6.0) * b,
         "float hs = va * metal::clamp(va + 3.0f, 0.0f, 6.0f) / 6.0f; float yv = hs * vb;",
         "float hs = va * metal::clamp(va + 3.0f, 0.0f, 6.0f) / 6.0f; float dhs = (va <= -3.0f) ? 0.0f : ((va >= 3.0f) ? 1.0f : (2.0f * va + 3.0f) / 6.0f); float ga = g * vb * dhs; float gb = g * hs;",
         {"seed": 5203}),
        ("fv_b_elu_glu", "sft_train", "metal_vjp_elu_glu", "fvb_egl",
         "Compute elementwise ELU-GLU `(a if a > 0 else exp(a) - 1) * b` on float32 `(a, b)` with custom Metal forward and `.vjp` backward.",
         lambda a, b: np.where(a > 0.0, a, np.exp(a) - 1.0) * b,
         "float ea = (va > 0.0f) ? va : (metal::exp(va) - 1.0f); float yv = ea * vb;",
         "float ea = (va > 0.0f) ? va : (metal::exp(va) - 1.0f); float de = (va > 0.0f) ? 1.0f : metal::exp(va); float ga = g * vb * de; float gb = g * ea;",
         {"seed": 5204}),
        ("fv_b_bce_logits", "sft_train", "metal_vjp_bce_logits", "fvb_bce",
         "Compute numerically stable elementwise binary cross-entropy with logits `max(a, 0) - a * b + log(1 + exp(-|a|))` for logits `a` and targets `b` in `[0, 1]` with custom Metal forward and `.vjp` backward.",
         lambda a, b: np.maximum(a, 0.0) - a * b + np.log1p(np.exp(-np.abs(a))),
         "float yv = metal::max(va, 0.0f) - va * vb + metal::log(1.0f + metal::exp(-metal::abs(va)));",
         "float s = 1.0f / (1.0f + metal::exp(-va)); float ga = g * (s - vb); float gb = -g * va;",
         {"seed": 5205}),
        ("fv_b_log_cosh", "sft_train", "metal_vjp_log_cosh_loss", "fvb_lcs",
         "Compute numerically stable elementwise `log(cosh(a - b))` loss on float32 `(a, b)` with custom Metal forward and `.vjp` backward.",
         lambda a, b: np.abs(a - b) + np.log1p(np.exp(-2.0 * np.abs(a - b))) - math.log(2.0),
         "float d = va - vb, ad = metal::abs(d); float yv = ad + metal::log(1.0f + metal::exp(-2.0f * ad)) - 0.69314718f;",
         "float ga = g * metal::tanh(va - vb); float gb = -ga;",
         {"seed": 5206}),
        ("fv_b_silu_res", "sft_train", "metal_vjp_silu_add", "fvb_slr",
         "Compute fused residual SiLU `a * sigmoid(a) + b` on float32 `(a, b)` with custom Metal forward and `.vjp` backward.",
         lambda a, b: a / (1.0 + np.exp(-a)) + b,
         "float s = 1.0f / (1.0f + metal::exp(-va)); float yv = va * s + vb;",
         "float s = 1.0f / (1.0f + metal::exp(-va)); float ga = g * s * (1.0f + va * (1.0f - s)); float gb = g;",
         {"seed": 5207}),
        ("fv_b_poisson_nll", "sft_train", "metal_vjp_poisson_nll", "fvb_psn",
         "Compute elementwise Poisson NLL `exp(a) - b * a` on float32 `(a, b)` (`|a|` modest) with custom Metal forward and `.vjp` backward.",
         lambda a, b: np.exp(a) - b * a,
         "float yv = metal::exp(va) - vb * va;",
         "float ga = g * (metal::exp(va) - vb); float gb = -g * va;",
         {"seed": 5208, "a_scale": 0.8}),
        # rl_train binary (12 tasks)
        ("fv_b_softsign_glu", "rl_train", "metal_vjp_softsign_glu", "fvb_ssg",
         "Compute elementwise Softsign-GLU `(a / (1 + |a|)) * b` on float32 `(a, b)` with custom Metal forward and `.vjp` backward.",
         lambda a, b: (a / (1.0 + np.abs(a))) * b,
         "float d = 1.0f + metal::abs(va); float yv = (va / d) * vb;",
         "float d = 1.0f + metal::abs(va); float ga = g * vb / (d * d); float gb = g * (va / d);",
         {"seed": 5209}),
        ("fv_b_atan_glu", "rl_train", "metal_vjp_atan_glu", "fvb_agl",
         "Compute elementwise `atan(a) * b` on float32 `(a, b)` with custom Metal forward and `.vjp` backward.",
         lambda a, b: np.arctan(a) * b,
         "float yv = metal::atan(va) * vb;",
         "float ga = g * vb / (1.0f + va * va); float gb = g * metal::atan(va);",
         {"seed": 5210}),
        ("fv_b_hinge_sq", "rl_train", "metal_vjp_squared_hinge", "fvb_hsq",
         "Compute elementwise squared hinge loss `max(0, 1 - a * b)^2` on float32 `(a, b)` with custom Metal forward and `.vjp` backward.",
         lambda a, b: np.maximum(0.0, 1.0 - a * b) ** 2,
         "float m = metal::max(0.0f, 1.0f - va * vb); float yv = m * m;",
         "float m = metal::max(0.0f, 1.0f - va * vb); float ga = (m > 0.0f) ? (-2.0f * g * m * vb) : 0.0f; float gb = (m > 0.0f) ? (-2.0f * g * m * va) : 0.0f;",
         {"seed": 5211}),
        ("fv_b_norm_sq_err", "rl_train", "metal_vjp_norm_sq_err", "fvb_nse",
         "Compute elementwise normalized squared error `(a - b)^2 / (1 + a^2 + b^2)` on float32 `(a, b)` with custom Metal forward and `.vjp` backward.",
         lambda a, b: ((a - b) ** 2) / (1.0 + a * a + b * b),
         "float d = va - vb, den = 1.0f + va * va + vb * vb; float yv = (d * d) / den;",
         "float d = va - vb, den = 1.0f + va * va + vb * vb, d2 = d * d; float ga = g * (2.0f * d * den - 2.0f * va * d2) / (den * den); float gb = g * (-2.0f * d * den - 2.0f * vb * d2) / (den * den);",
         {"seed": 5212}),
        ("fv_b_geom_mean", "rl_train", "metal_vjp_geom_blend", "fvb_gmb",
         "Compute elementwise `sqrt(a^2 + b^2 + 0.1)` (smooth L2 norm of pair) on float32 `(a, b)` with custom Metal forward and `.vjp` backward.",
         lambda a, b: np.sqrt(a * a + b * b + 0.1),
         "float yv = metal::sqrt(va * va + vb * vb + 0.1f);",
         "float r = metal::rsqrt(va * va + vb * vb + 0.1f); float ga = g * va * r; float gb = g * vb * r;",
         {"seed": 5213}),
        ("fv_b_tanh_res", "rl_train", "metal_vjp_tanh_residual", "fvb_trs",
         "Compute elementwise `a + tanh(b)` with residual skip on float32 `(a, b)` with custom Metal forward and `.vjp` backward.",
         lambda a, b: a + np.tanh(b),
         "float yv = va + metal::tanh(vb);",
         "float t = metal::tanh(vb); float ga = g; float gb = g * (1.0f - t * t);",
         {"seed": 5214}),
        ("fv_b_exp_decay_mul", "rl_train", "metal_vjp_exp_gate", "fvb_egt",
         "Compute elementwise `a * exp(-0.5 * b^2)` on float32 `(a, b)` with custom Metal forward and `.vjp` backward.",
         lambda a, b: a * np.exp(-0.5 * b * b),
         "float yv = va * metal::exp(-0.5f * vb * vb);",
         "float e = metal::exp(-0.5f * vb * vb); float ga = g * e; float gb = -g * va * vb * e;",
         {"seed": 5215}),
        ("fv_b_ratio_pos", "rl_train", "metal_vjp_safe_div", "fvb_sdv",
         "Compute elementwise `a / (b + 0.5)` for float32 `a` and positive `b > 0` with custom Metal forward and `.vjp` backward.",
         lambda a, b: a / (b + 0.5),
         "float yv = va / (vb + 0.5f);",
         "float d = vb + 0.5f; float ga = g / d; float gb = -g * va / (d * d);",
         {"seed": 5216, "pos_b": True}),
        ("fv_b_cos_diff", "rl_train", "metal_vjp_cos_diff", "fvb_cdf",
         "Compute elementwise `1 - cos(a - b)` periodic phase loss on float32 `(a, b)` with custom Metal forward and `.vjp` backward.",
         lambda a, b: 1.0 - np.cos(a - b),
         "float yv = 1.0f - metal::cos(va - vb);",
         "float ga = g * metal::sin(va - vb); float gb = -ga;",
         {"seed": 5217}),
        ("fv_b_log_ratio", "rl_train", "metal_vjp_log_ratio_sq", "fvb_lrs",
         "Compute elementwise `log((a^2 + 0.5) / (b^2 + 0.5))` on float32 `(a, b)` with custom Metal forward and `.vjp` backward.",
         lambda a, b: np.log((a * a + 0.5) / (b * b + 0.5)),
         "float yv = metal::log((va * va + 0.5f) / (vb * vb + 0.5f));",
         "float ga = g * (2.0f * va / (va * va + 0.5f)); float gb = -g * (2.0f * vb / (vb * vb + 0.5f));",
         {"seed": 5218}),
        ("fv_b_softplus_res", "rl_train", "metal_vjp_softplus_add", "fvb_spa",
         "Compute elementwise `log(1 + exp(a)) + 0.5 * b^2` on float32 `(a, b)` with custom Metal forward and `.vjp` backward.",
         lambda a, b: np.logaddexp(0.0, a) + 0.5 * b * b,
         "float sp = (va > 20.0f) ? va : metal::log(1.0f + metal::exp(va)); float yv = sp + 0.5f * vb * vb;",
         "float ga = g / (1.0f + metal::exp(-va)); float gb = g * vb;",
         {"seed": 5219}),
        ("fv_b_bilin_tanh", "rl_train", "metal_vjp_tanh_prod", "fvb_tpd",
         "Compute elementwise `tanh(a * b)` on float32 `(a, b)` with custom Metal forward and `.vjp` backward.",
         lambda a, b: np.tanh(a * b),
         "float yv = metal::tanh(va * vb);",
         "float t = metal::tanh(va * vb); float dt = g * (1.0f - t * t); float ga = dt * vb; float gb = dt * va;",
         {"seed": 5220}),
    ]
    for tid, sp, fn, kt, desc, nf, mf, mb, kw in binary_specs:
        tasks.append(_binary_vjp_task(tid, sp, fn, kt, desc, nf, mf, mb, **kw))

    # Ternary ops (12 tasks: 6 sft_train + 6 rl_train)
    ternary_specs = [
        ("fv_t_film", "sft_train", "metal_vjp_film_mod", "fvt_flm",
         "Compute FiLM modulation `(1 + b) * a + c` on float32 `(a, b, c)` with custom Metal forward and `.vjp` backward.",
         lambda a, b, c: (1.0 + b) * a + c,
         "float yv = (1.0f + vb) * va + vc;",
         "float ga = g * (1.0f + vb); float gb = g * va; float gc = g;", {"seed": 5301}),
        ("fv_t_gated_res", "sft_train", "metal_vjp_gated_residual", "fvt_grs",
         "Compute gated residual `a + sigmoid(b) * c` on float32 `(a, b, c)` with custom Metal forward and `.vjp` backward.",
         lambda a, b, c: a + (1.0 / (1.0 + np.exp(-b))) * c,
         "float s = 1.0f / (1.0f + metal::exp(-vb)); float yv = va + s * vc;",
         "float s = 1.0f / (1.0f + metal::exp(-vb)); float ga = g; float gb = g * vc * s * (1.0f - s); float gc = g * s;", {"seed": 5302}),
        ("fv_t_mse_weighted", "sft_train", "metal_vjp_weighted_mse", "fvt_wms",
         "Compute elementwise weighted MSE `c * (a - b)^2` on float32 `(a, b, c)` with custom Metal forward and `.vjp` backward.",
         lambda a, b, c: c * (a - b) ** 2,
         "float d = va - vb; float yv = vc * d * d;",
         "float d = va - vb; float ga = g * 2.0f * vc * d; float gb = -ga; float gc = g * d * d;", {"seed": 5303, "pos_c": True}),
        ("fv_t_affine_gelu", "sft_train", "metal_vjp_affine_gelu", "fvt_agl",
         "Compute `gelu_tanh(a * b + c)` on float32 `(a, b, c)` with custom Metal forward and `.vjp` backward.",
         lambda a, b, c: 0.5 * (a * b + c) * (1.0 + np.tanh(math.sqrt(2.0 / math.pi) * ((a * b + c) + 0.044715 * (a * b + c) ** 3))),
         "float z = va * vb + vc; float u = 0.7978845608f * (z + 0.044715f * z * z * z); float yv = 0.5f * z * (1.0f + metal::tanh(u));",
         "float z = va * vb + vc; float u = 0.7978845608f * (z + 0.044715f * z * z * z); float t = metal::tanh(u); float dz = g * (0.5f * (1.0f + t) + 0.5f * z * (1.0f - t * t) * 0.7978845608f * (1.0f + 0.134145f * z * z)); float ga = dz * vb; float gb = dz * va; float gc = dz;", {"seed": 5304}),
        ("fv_t_tanh_blend", "sft_train", "metal_vjp_tanh_blend", "fvt_tbl",
         "Compute smooth blend `s * a + (1 - s) * b` where `s = sigmoid(c)` on float32 `(a, b, c)` with custom Metal forward and `.vjp` backward.",
         lambda a, b, c: (1.0 / (1.0 + np.exp(-c))) * a + (1.0 - 1.0 / (1.0 + np.exp(-c))) * b,
         "float s = 1.0f / (1.0f + metal::exp(-vc)); float yv = s * va + (1.0f - s) * vb;",
         "float s = 1.0f / (1.0f + metal::exp(-vc)); float ga = g * s; float gb = g * (1.0f - s); float gc = g * (va - vb) * s * (1.0f - s);", {"seed": 5305}),
        ("fv_t_triple_prod", "sft_train", "metal_vjp_triple_prod", "fvt_tpd",
         "Compute elementwise `a * b * c` on float32 `(a, b, c)` with custom Metal forward and `.vjp` backward.",
         lambda a, b, c: a * b * c,
         "float yv = va * vb * vc;",
         "float ga = g * vb * vc; float gb = g * va * vc; float gc = g * va * vb;", {"seed": 5306}),
        # rl_train ternary (6 tasks)
        ("fv_t_quad_form", "rl_train", "metal_vjp_quad_form", "fvt_qdf",
         "Compute elementwise `a^2 * c + b^2 * (1 - c)` on float32 `(a, b, c)` with custom Metal forward and `.vjp` backward.",
         lambda a, b, c: a * a * c + b * b * (1.0 - c),
         "float yv = va * va * vc + vb * vb * (1.0f - vc);",
         "float ga = g * 2.0f * va * vc; float gb = g * 2.0f * vb * (1.0f - vc); float gc = g * (va * va - vb * vb);", {"seed": 5307}),
        ("fv_t_bilinear_tanh", "rl_train", "metal_vjp_bilinear_tanh", "fvt_bth",
         "Compute `tanh(a * b) * c` on float32 `(a, b, c)` with custom Metal forward and `.vjp` backward.",
         lambda a, b, c: np.tanh(a * b) * c,
         "float yv = metal::tanh(va * vb) * vc;",
         "float t = metal::tanh(va * vb), dt = g * vc * (1.0f - t * t); float ga = dt * vb; float gb = dt * va; float gc = g * t;", {"seed": 5308}),
        ("fv_t_mish_res_gate", "rl_train", "metal_vjp_mish_res_gate", "fvt_mrg",
         "Compute `a + mish(b) * c` where `mish(b) = b * tanh(log(1 + exp(b)))` on float32 `(a, b, c)` with custom Metal forward and `.vjp` backward.",
         lambda a, b, c: a + (b * np.tanh(np.logaddexp(0.0, b))) * c,
         "float sp = (vb > 20.0f) ? vb : metal::log(1.0f + metal::exp(vb)); float yv = va + (vb * metal::tanh(sp)) * vc;",
         "float sp = (vb > 20.0f) ? vb : metal::log(1.0f + metal::exp(vb)); float t = metal::tanh(sp); float sg = 1.0f / (1.0f + metal::exp(-vb)); float dm = t + vb * (1.0f - t * t) * sg; float ga = g; float gb = g * vc * dm; float gc = g * vb * t;", {"seed": 5309}),
        ("fv_t_weighted_huber", "rl_train", "metal_vjp_weighted_huber", "fvt_whb",
         "Compute elementwise `c * (0.5 * d^2 if |d| <= 1 else |d| - 0.5)` where `d = a - b` on float32 `(a, b, c)` with custom Metal forward and `.vjp` backward.",
         lambda a, b, c: c * np.where(np.abs(a - b) <= 1.0, 0.5 * (a - b) ** 2, np.abs(a - b) - 0.5),
         "float d = va - vb, ad = metal::abs(d); float h = (ad <= 1.0f) ? (0.5f * d * d) : (ad - 0.5f); float yv = vc * h;",
         "float d = va - vb, ad = metal::abs(d); float h = (ad <= 1.0f) ? (0.5f * d * d) : (ad - 0.5f); float dh = (ad <= 1.0f) ? d : ((d >= 0.0f) ? 1.0f : -1.0f); float ga = g * vc * dh; float gb = -ga; float gc = g * h;", {"seed": 5310, "pos_c": True}),
        ("fv_t_highway_gate", "rl_train", "metal_vjp_highway_gate", "fvt_hwg",
         "Compute highway interpolation `sigmoid(b) * tanh(a) + (1 - sigmoid(b)) * c` on float32 `(a, b, c)` with custom Metal forward and `.vjp` backward.",
         lambda a, b, c: (1.0 / (1.0 + np.exp(-b))) * np.tanh(a) + (1.0 - 1.0 / (1.0 + np.exp(-b))) * c,
         "float s = 1.0f / (1.0f + metal::exp(-vb)), ta = metal::tanh(va); float yv = s * ta + (1.0f - s) * vc;",
         "float s = 1.0f / (1.0f + metal::exp(-vb)), ta = metal::tanh(va); float ga = g * s * (1.0f - ta * ta); float gb = g * (ta - vc) * s * (1.0f - s); float gc = g * (1.0f - s);", {"seed": 5311}),
        ("fv_t_mish_tanh_mix", "rl_train", "metal_vjp_mish_tanh_mix", "fvt_mtm",
         "Compute `mish(a) * tanh(b) + c` where `mish(a) = a * tanh(log(1 + exp(a)))` on float32 `(a, b, c)` with custom Metal forward and `.vjp` backward.",
         lambda a, b, c: (a * np.tanh(np.logaddexp(0.0, a))) * np.tanh(b) + c,
         "float sp = (va > 20.0f) ? va : metal::log(1.0f + metal::exp(va)); float yv = (va * metal::tanh(sp)) * metal::tanh(vb) + vc;",
         "float sp = (va > 20.0f) ? va : metal::log(1.0f + metal::exp(va)); float tm = metal::tanh(sp), sg = 1.0f / (1.0f + metal::exp(-va)), dm = tm + va * (1.0f - tm * tm) * sg, tb = metal::tanh(vb); float ga = g * tb * dm; float gb = g * (va * tm) * (1.0f - tb * tb); float gc = g;", {"seed": 5312}),
    ]
    for tid, sp, fn, kt, desc, nf, mf, mb, kw in ternary_specs:
        tasks.append(_ternary_vjp_task(tid, sp, fn, kt, desc, nf, mf, mb, **kw))

    # =========================================================================
    # D. Strided Non-Contiguous VJP Ops (12 tasks: 6 sft_train + 6 rl_train)
    # =========================================================================
    strided_u = [
        ("fv_st_gelu", "sft_train", "metal_vjp_strided_gelu", "fvst_gel",
         "Compute tanh-GELU on 2D float32 views (including transposed/sliced views) without copying inputs, indexing `x_strides` and `dy_strides` directly in both forward and `.vjp` Metal kernels.",
         lambda x: 0.5 * x * (1.0 + np.tanh(math.sqrt(2.0 / math.pi) * (x + 0.044715 * x ** 3))),
         "float u = 0.7978845608f * (v + 0.044715f * v * v * v); float yv = 0.5f * v * (1.0f + metal::tanh(u));",
         "float u = 0.7978845608f * (v + 0.044715f * v * v * v); float t = metal::tanh(u); float gv = g * (0.5f * (1.0f + t) + 0.5f * v * (1.0f - t * t) * 0.7978845608f * (1.0f + 0.134145f * v * v));",
         5401),
        ("fv_st_mish", "sft_train", "metal_vjp_strided_mish", "fvst_msh",
         "Compute Mish on 2D float32 views without copying inputs (`ensure_row_contiguous=False`, indexing `*_strides` in forward and `.vjp`).",
         lambda x: x * np.tanh(np.logaddexp(0.0, x)),
         "float sp = (v > 20.0f) ? v : metal::log(1.0f + metal::exp(v)); float yv = v * metal::tanh(sp);",
         "float sp = (v > 20.0f) ? v : metal::log(1.0f + metal::exp(v)); float t = metal::tanh(sp); float sg = 1.0f / (1.0f + metal::exp(-v)); float gv = g * (t + v * (1.0f - t * t) * sg);",
         5402),
        ("fv_st_softplus", "sft_train", "metal_vjp_strided_softplus", "fvst_sp",
         "Compute Softplus `log(1 + exp(x))` on 2D float32 views without copying inputs (`ensure_row_contiguous=False`, indexing `*_strides` in forward and `.vjp`).",
         lambda x: np.logaddexp(0.0, x),
         "float yv = (v > 20.0f) ? v : metal::log(1.0f + metal::exp(v));",
         "float gv = g / (1.0f + metal::exp(-v));",
         5403),
        ("fv_st_tanh", "rl_train", "metal_vjp_strided_tanh", "fvst_th",
         "Compute `tanh(x)` on 2D float32 views without copying inputs (`ensure_row_contiguous=False`, indexing `*_strides` in forward and `.vjp`).",
         lambda x: np.tanh(x),
         "float yv = metal::tanh(v);",
         "float t = metal::tanh(v); float gv = g * (1.0f - t * t);",
         5404),
        ("fv_st_softsign", "rl_train", "metal_vjp_strided_softsign", "fvst_ss",
         "Compute `x / (1 + |x|)` on 2D float32 views without copying inputs (`ensure_row_contiguous=False`, indexing `*_strides` in forward and `.vjp`).",
         lambda x: x / (1.0 + np.abs(x)),
         "float d = 1.0f + metal::abs(v); float yv = v / d;",
         "float d = 1.0f + metal::abs(v); float gv = g / (d * d);",
         5405),
        ("fv_st_asinh", "rl_train", "metal_vjp_strided_asinh", "fvst_as",
         "Compute `asinh(x)` on 2D float32 views without copying inputs (`ensure_row_contiguous=False`, indexing `*_strides` in forward and `.vjp`).",
         lambda x: np.arcsinh(x),
         "float yv = metal::asinh(v);",
         "float gv = g * metal::rsqrt(v * v + 1.0f);",
         5406),
    ]
    for tid, sp, fn, kt, desc, nf, mf, mb, sd in strided_u:
        tasks.append(_unary_vjp_task(
            tid, sp, fn, kt, desc, nf, mf, mb, seed=sd, shapes=((1, 7), (7, 13), (11, 19)), strided=True
        ))

    strided_b = [
        ("fv_st_siglu", "sft_train", "metal_vjp_strided_siglu", "fvst_sgl",
         "Compute `sigmoid(a) * b` on 2D float32 views without copying inputs (`ensure_row_contiguous=False`, indexing `*_strides` in forward and `.vjp`).",
         lambda a, b: (1.0 / (1.0 + np.exp(-a))) * b,
         "float s = 1.0f / (1.0f + metal::exp(-va)); float yv = s * vb;",
         "float s = 1.0f / (1.0f + metal::exp(-va)); float ga = g * vb * s * (1.0f - s); float gb = g * s;",
         5407),
        ("fv_st_huber", "sft_train", "metal_vjp_strided_huber", "fvst_hub",
         "Compute Huber loss (`delta=1.0`) between 2D float32 views `(a, b)` without copying inputs (`ensure_row_contiguous=False`, indexing `*_strides` in forward and `.vjp`).",
         lambda a, b: np.where(np.abs(a - b) <= 1.0, 0.5 * (a - b) ** 2, np.abs(a - b) - 0.5),
         "float d = va - vb, ad = metal::abs(d); float yv = (ad <= 1.0f) ? (0.5f * d * d) : (ad - 0.5f);",
         "float d = va - vb, ad = metal::abs(d); float ga = g * ((ad <= 1.0f) ? d : ((d >= 0.0f) ? 1.0f : -1.0f)); float gb = -ga;",
         5408),
        ("fv_st_add_sq", "sft_train", "metal_vjp_strided_sq_diff", "fvst_sqd",
         "Compute `(a - b)^2` on 2D float32 views without copying inputs (`ensure_row_contiguous=False`, indexing `*_strides` in forward and `.vjp`).",
         lambda a, b: (a - b) ** 2,
         "float d = va - vb; float yv = d * d;",
         "float ga = g * 2.0f * (va - vb); float gb = -ga;",
         5409),
        ("fv_st_geglu", "rl_train", "metal_vjp_strided_geglu", "fvst_ggl",
         "Compute `gelu_tanh(a) * b` on 2D float32 views without copying inputs (`ensure_row_contiguous=False`, indexing `*_strides` in forward and `.vjp`).",
         lambda a, b: 0.5 * a * (1.0 + np.tanh(math.sqrt(2.0 / math.pi) * (a + 0.044715 * a ** 3))) * b,
         "float u = 0.7978845608f * (va + 0.044715f * va * va * va); float ge = 0.5f * va * (1.0f + metal::tanh(u)); float yv = ge * vb;",
         "float u = 0.7978845608f * (va + 0.044715f * va * va * va); float t = metal::tanh(u); float ge = 0.5f * va * (1.0f + t); float dge = 0.5f * (1.0f + t) + 0.5f * va * (1.0f - t * t) * 0.7978845608f * (1.0f + 0.134145f * va * va); float ga = g * vb * dge; float gb = g * ge;",
         5410),
        ("fv_st_cos_mul", "rl_train", "metal_vjp_strided_cos_mul", "fvst_csm",
         "Compute `cos(a) * b` on 2D float32 views without copying inputs (`ensure_row_contiguous=False`, indexing `*_strides` in forward and `.vjp`).",
         lambda a, b: np.cos(a) * b,
         "float yv = metal::cos(va) * vb;",
         "float ga = -g * vb * metal::sin(va); float gb = g * metal::cos(va);",
         5411),
        ("fv_st_atan_mul", "rl_train", "metal_vjp_strided_atan_mul", "fvst_atm",
         "Compute `atan(a) * b` on 2D float32 views without copying inputs (`ensure_row_contiguous=False`, indexing `*_strides` in forward and `.vjp`).",
         lambda a, b: np.arctan(a) * b,
         "float t = metal::atan(va); float yv = t * vb;",
         "float t = metal::atan(va); float ga = g * vb / (1.0f + va * va); float gb = g * t;",
         5412),
    ]
    for tid, sp, fn, kt, desc, nf, mf, mb, sd in strided_b:
        tasks.append(_binary_vjp_task(
            tid, sp, fn, kt, desc, nf, mf, mb, seed=sd, shapes=((1, 7), (7, 13), (11, 19)), strided=True
        ))

    # =========================================================================
    # E. Row Normalizations, Softmax & Reductions with Metal .vjp (36 tasks: 16 sft_train + 20 rl_train)
    # =========================================================================

    # E1. Row-wise RMSNorm variants (add+rmsnorm, scaled rmsnorm, group rmsnorm, rmsnorm+bias, rmsnorm+silu, full dx+dw)
    def _add_rmsnorm_vjp(tid: str, split: str, fn_name: str, ktag: str, *, with_weight_grad: bool, seed: int) -> TaskSpec:
        def _mk() -> list[dict[str, Any]]:
            g = rng(seed)
            cases = []
            for m, d in [(1, 7), (7, 37), (5, 128)]:
                x = g.standard_normal((m, d)).astype(np.float32)
                r = g.standard_normal((m, d)).astype(np.float32)
                w = g.uniform(0.5, 1.5, size=(d,)).astype(np.float32)
                h = x + r
                rms = np.sqrt(np.mean(h * h, axis=-1, keepdims=True) + 1e-5)
                y = (h / rms) * w[None, :]
                args = (mx.array(x), mx.array(r), mx.array(w))
                cases.append({
                    "args": args, "expected": mx.array(y.astype(np.float32)),
                    "rtol": 1e-3, "atol": 1e-3, "min_parallel_work": m * d, "reduce_dim": d,
                    "grad_check": _fd(args, argnums=(0, 1, 2) if with_weight_grad else (0, 1), eps=2e-3, rtol=2e-2, atol=2e-3, seed=seed + m * d),
                    **(
                        {}
                        if with_weight_grad
                        else {"vjp_primals": [args[0], args[1]], "vjp_wrap": lambda f, w0=args[2]: lambda xx, rr: f(xx, rr, w0)}
                    ),
                })
            return cases

        if with_weight_grad:
            desc = "Fuse residual add + row RMSNorm `((x + r) * rsqrt(mean((x + r)^2) + 1e-5)) * weight` on float32 `(M, D)` and return exact `(dx, dr, dweight)` in `.vjp` using parallel SIMD Metal kernels."
            ref = (
                "import mlx.core as mx\n\n"
                f"_KF = mx.fast.metal_kernel(name='{ktag}_f', input_names=['x', 'r', 'w'], output_names=['out'], source='''\n"
                "uint row = threadgroup_position_in_grid.x, lid = thread_position_in_threadgroup.x, tgs = threads_per_threadgroup.x;\n"
                "uint D = x_shape[1], base = row * D; float acc = 0.0f;\n"
                "for (uint c = lid; c < D; c += tgs) { float h = x[base + c] + r[base + c]; acc += h * h; }\n"
                "acc = simd_sum(acc); threadgroup float sm[8]; uint sg = lid >> 5, lane = lid & 31, nsg = (tgs + 31) >> 5;\n"
                "if (lane == 0) sm[sg] = acc; threadgroup_barrier(mem_flags::mem_threadgroup);\n"
                "float tot = 0.0f; for (uint i = 0; i < nsg; ++i) tot += sm[i];\n"
                "float inv = metal::rsqrt(tot / (float)D + 1e-5f);\n"
                "for (uint c = lid; c < D; c += tgs) out[base + c] = (x[base + c] + r[base + c]) * inv * w[c];\n"
                "''')\n"
                f"_KBX = mx.fast.metal_kernel(name='{ktag}_bx', input_names=['x', 'r', 'w', 'dy'], output_names=['dx', 'dr'], source='''\n"
                "uint row = threadgroup_position_in_grid.x, lid = thread_position_in_threadgroup.x, tgs = threads_per_threadgroup.x;\n"
                "uint D = x_shape[1], base = row * D; float ss = 0.0f, dg = 0.0f;\n"
                "for (uint c = lid; c < D; c += tgs) { float h = x[base + c] + r[base + c]; ss += h * h; dg += dy[base + c] * w[c] * h; }\n"
                "ss = simd_sum(ss); dg = simd_sum(dg); threadgroup float s1[8], s2[8]; uint sg = lid >> 5, lane = lid & 31, nsg = (tgs + 31) >> 5;\n"
                "if (lane == 0) { s1[sg] = ss; s2[sg] = dg; } threadgroup_barrier(mem_flags::mem_threadgroup);\n"
                "float ts = 0.0f, td = 0.0f; for (uint i = 0; i < nsg; ++i) { ts += s1[i]; td += s2[i]; }\n"
                "float inv = metal::rsqrt(ts / (float)D + 1e-5f); float coeff = td * inv * inv * inv / (float)D;\n"
                "for (uint c = lid; c < D; c += tgs) { float h = x[base + c] + r[base + c]; float g = dy[base + c] * w[c] * inv - h * coeff; dx[base + c] = g; dr[base + c] = g; }\n"
                "''')\n"
                f"_KBW = mx.fast.metal_kernel(name='{ktag}_bw', input_names=['x', 'r', 'dy'], output_names=['dw'], source='''\n"
                "uint col = thread_position_in_grid.x; uint M = x_shape[0], D = x_shape[1]; if (col >= D) return;\n"
                "float acc = 0.0f;\n"
                "for (uint row = 0; row < M; ++row) {\n"
                "    uint base = row * D; float ss = 0.0f;\n"
                "    for (uint c = 0; c < D; ++c) { float h = x[base + c] + r[base + c]; ss += h * h; }\n"
                "    float inv = metal::rsqrt(ss / (float)D + 1e-5f);\n"
                "    acc += dy[base + col] * (x[base + col] + r[base + col]) * inv;\n"
                "}\n"
                "dw[col] = acc;\n"
                "''')\n\n"
                "@mx.custom_function\n"
                f"def {fn_name}(x: mx.array, r: mx.array, weight: mx.array) -> mx.array:\n"
                "    xc, rc, wc = mx.contiguous(x), mx.contiguous(r), mx.contiguous(weight); m, d = xc.shape\n"
                "    tg = min(256, max(32, ((d + 31) // 32) * 32))\n"
                "    return _KF(inputs=[xc, rc, wc], grid=(m * tg, 1, 1), threadgroup=(tg, 1, 1), output_shapes=[(m, d)], output_dtypes=[mx.float32])[0]\n\n"
                f"@{fn_name}.vjp\n"
                "def _bwd(primals, cotangents, outputs):\n"
                "    x, r, w = primals; xc, rc, wc, dc = mx.contiguous(x), mx.contiguous(r), mx.contiguous(w), mx.contiguous(cotangents)\n"
                "    m, d = xc.shape; tg = min(256, max(32, ((d + 31) // 32) * 32))\n"
                "    dx, dr = _KBX(inputs=[xc, rc, wc, dc], grid=(m * tg, 1, 1), threadgroup=(tg, 1, 1), output_shapes=[(m, d), (m, d)], output_dtypes=[mx.float32, mx.float32])\n"
                "    tgw = min(256, max(1, d)); dw = _KBW(inputs=[xc, rc, dc], grid=(((d + tgw - 1) // tgw) * tgw, 1, 1), threadgroup=(tgw, 1, 1), output_shapes=[(d,)], output_dtypes=[mx.float32])[0]\n"
                "    return (dx, dr, dw)\n"
            )
        else:
            desc = "Fuse residual add + row RMSNorm `((x + r) * rsqrt(mean((x + r)^2) + 1e-5)) * weight` on float32 `(M, D)` returning `(dx, dr, None)` in `.vjp` via parallel SIMD Metal kernels."
            ref = (
                "import mlx.core as mx\n\n"
                f"_KF = mx.fast.metal_kernel(name='{ktag}_f', input_names=['x', 'r', 'w'], output_names=['out'], source='''\n"
                "uint row = threadgroup_position_in_grid.x, lid = thread_position_in_threadgroup.x, tgs = threads_per_threadgroup.x;\n"
                "uint D = x_shape[1], base = row * D; float acc = 0.0f;\n"
                "for (uint c = lid; c < D; c += tgs) { float h = x[base + c] + r[base + c]; acc += h * h; }\n"
                "acc = simd_sum(acc); threadgroup float sm[8]; uint sg = lid >> 5, lane = lid & 31, nsg = (tgs + 31) >> 5;\n"
                "if (lane == 0) sm[sg] = acc; threadgroup_barrier(mem_flags::mem_threadgroup);\n"
                "float tot = 0.0f; for (uint i = 0; i < nsg; ++i) tot += sm[i];\n"
                "float inv = metal::rsqrt(tot / (float)D + 1e-5f);\n"
                "for (uint c = lid; c < D; c += tgs) out[base + c] = (x[base + c] + r[base + c]) * inv * w[c];\n"
                "''')\n"
                f"_KBX = mx.fast.metal_kernel(name='{ktag}_bx', input_names=['x', 'r', 'w', 'dy'], output_names=['dx', 'dr'], source='''\n"
                "uint row = threadgroup_position_in_grid.x, lid = thread_position_in_threadgroup.x, tgs = threads_per_threadgroup.x;\n"
                "uint D = x_shape[1], base = row * D; float ss = 0.0f, dg = 0.0f;\n"
                "for (uint c = lid; c < D; c += tgs) { float h = x[base + c] + r[base + c]; ss += h * h; dg += dy[base + c] * w[c] * h; }\n"
                "ss = simd_sum(ss); dg = simd_sum(dg); threadgroup float s1[8], s2[8]; uint sg = lid >> 5, lane = lid & 31, nsg = (tgs + 31) >> 5;\n"
                "if (lane == 0) { s1[sg] = ss; s2[sg] = dg; } threadgroup_barrier(mem_flags::mem_threadgroup);\n"
                "float ts = 0.0f, td = 0.0f; for (uint i = 0; i < nsg; ++i) { ts += s1[i]; td += s2[i]; }\n"
                "float inv = metal::rsqrt(ts / (float)D + 1e-5f); float coeff = td * inv * inv * inv / (float)D;\n"
                "for (uint c = lid; c < D; c += tgs) { float h = x[base + c] + r[base + c]; float g = dy[base + c] * w[c] * inv - h * coeff; dx[base + c] = g; dr[base + c] = g; }\n"
                "''')\n\n"
                "@mx.custom_function\n"
                f"def {fn_name}(x: mx.array, r: mx.array, weight: mx.array) -> mx.array:\n"
                "    xc, rc, wc = mx.contiguous(x), mx.contiguous(r), mx.contiguous(weight); m, d = xc.shape\n"
                "    tg = min(256, max(32, ((d + 31) // 32) * 32))\n"
                "    return _KF(inputs=[xc, rc, wc], grid=(m * tg, 1, 1), threadgroup=(tg, 1, 1), output_shapes=[(m, d)], output_dtypes=[mx.float32])[0]\n\n"
                f"@{fn_name}.vjp\n"
                "def _bwd(primals, cotangents, outputs):\n"
                "    x, r, w = primals; xc, rc, wc, dc = mx.contiguous(x), mx.contiguous(r), mx.contiguous(w), mx.contiguous(cotangents)\n"
                "    m, d = xc.shape; tg = min(256, max(32, ((d + 31) // 32) * 32))\n"
                "    dx, dr = _KBX(inputs=[xc, rc, wc, dc], grid=(m * tg, 1, 1), threadgroup=(tg, 1, 1), output_shapes=[(m, d), (m, d)], output_dtypes=[mx.float32, mx.float32])\n"
                "    return (dx, dr, None)\n"
            )
        return TaskSpec(
            tid, split, "metal", "vjp_reduce", fn_name,
            vjp_prompt(tid, f"{fn_name}(x: mx.array, r: mx.array, weight: mx.array) -> mx.array", desc),
            _mk, ref, required_attrs=("custom_function", "vjp"),
            require_parallel_reduce=True, require_parallel_reduce_bwd=True,
        )

    def _residual_lp4_full(tid: str, split: str, fn_name: str, ktag: str, seed: int) -> TaskSpec:
        def _mk() -> list[dict[str, Any]]:
            g = rng(seed)
            cases = []
            for m, d in [(1, 7), (7, 37), (5, 128)]:
                x = g.standard_normal((m, d)).astype(np.float32) * 0.8
                r = g.standard_normal((m, d)).astype(np.float32) * 0.8
                w = g.uniform(0.5, 1.5, size=(d,)).astype(np.float32)
                h = x + r
                s4 = np.mean(h ** 4, axis=-1, keepdims=True) + 1e-4
                y = (h * (s4 ** -0.25)) * w[None, :]
                args = (mx.array(x), mx.array(r), mx.array(w))
                cases.append({
                    "args": args, "expected": mx.array(y.astype(np.float32)),
                    "rtol": 1e-3, "atol": 1e-3, "min_parallel_work": m * d, "reduce_dim": d,
                    "grad_check": _fd(args, argnums=(0, 1, 2), eps=2e-3, rtol=2e-2, atol=2e-3, seed=seed + m * d),
                })
            return cases

        ref = (
            "import mlx.core as mx\n\n"
            f"_KF = mx.fast.metal_kernel(name='{ktag}_f', input_names=['x', 'r', 'w'], output_names=['out'], source='''\n"
            "uint row = threadgroup_position_in_grid.x, lid = thread_position_in_threadgroup.x, tgs = threads_per_threadgroup.x;\n"
            "uint D = x_shape[1], base = row * D; float acc = 0.0f;\n"
            "for (uint c = lid; c < D; c += tgs) { float h = x[base + c] + r[base + c]; float h2 = h * h; acc += h2 * h2; }\n"
            "acc = simd_sum(acc); threadgroup float sm[8]; uint sg = lid >> 5, lane = lid & 31, nsg = (tgs + 31) >> 5;\n"
            "if (lane == 0) sm[sg] = acc; threadgroup_barrier(mem_flags::mem_threadgroup);\n"
            "float tot = 0.0f; for (uint i = 0; i < nsg; ++i) tot += sm[i];\n"
            "float inv = metal::rsqrt(metal::sqrt(tot / (float)D + 1e-4f));\n"
            "for (uint c = lid; c < D; c += tgs) out[base + c] = (x[base + c] + r[base + c]) * inv * w[c];\n"
            "''')\n"
            f"_KBX = mx.fast.metal_kernel(name='{ktag}_bx', input_names=['x', 'r', 'w', 'dy'], output_names=['dx', 'dr'], source='''\n"
            "uint row = threadgroup_position_in_grid.x, lid = thread_position_in_threadgroup.x, tgs = threads_per_threadgroup.x;\n"
            "uint D = x_shape[1], base = row * D; float s4 = 0.0f, dg = 0.0f;\n"
            "for (uint c = lid; c < D; c += tgs) { float h = x[base + c] + r[base + c]; float h2 = h * h; s4 += h2 * h2; dg += dy[base + c] * w[c] * h; }\n"
            "s4 = simd_sum(s4); dg = simd_sum(dg); threadgroup float b1[8], b2[8]; uint sg = lid >> 5, lane = lid & 31, nsg = (tgs + 31) >> 5;\n"
            "if (lane == 0) { b1[sg] = s4; b2[sg] = dg; } threadgroup_barrier(mem_flags::mem_threadgroup);\n"
            "float t4 = 0.0f, td = 0.0f; for (uint i = 0; i < nsg; ++i) { t4 += b1[i]; td += b2[i]; }\n"
            "float m4 = t4 / (float)D + 1e-4f; float inv = metal::rsqrt(metal::sqrt(m4)); float coeff = (inv / m4) * (td / (float)D);\n"
            "for (uint c = lid; c < D; c += tgs) { float h = x[base + c] + r[base + c]; float g = dy[base + c] * w[c] * inv - (h * h * h) * coeff; dx[base + c] = g; dr[base + c] = g; }\n"
            "''')\n"
            f"_KBW = mx.fast.metal_kernel(name='{ktag}_bw', input_names=['x', 'r', 'dy'], output_names=['dw'], source='''\n"
            "uint col = thread_position_in_grid.x; uint M = x_shape[0], D = x_shape[1]; if (col >= D) return;\n"
            "float acc = 0.0f;\n"
            "for (uint row = 0; row < M; ++row) {\n"
            "    uint base = row * D; float s4 = 0.0f;\n"
            "    for (uint c = 0; c < D; ++c) { float h = x[base + c] + r[base + c]; float h2 = h * h; s4 += h2 * h2; }\n"
            "    float inv = metal::rsqrt(metal::sqrt(s4 / (float)D + 1e-4f));\n"
            "    acc += dy[base + col] * (x[base + col] + r[base + col]) * inv;\n"
            "}\n"
            "dw[col] = acc;\n"
            "''')\n\n"
            "@mx.custom_function\n"
            f"def {fn_name}(x: mx.array, r: mx.array, weight: mx.array) -> mx.array:\n"
            "    xc, rc, wc = mx.contiguous(x), mx.contiguous(r), mx.contiguous(weight); m, d = xc.shape\n"
            "    tg = min(256, max(32, ((d + 31) // 32) * 32))\n"
            "    return _KF(inputs=[xc, rc, wc], grid=(m * tg, 1, 1), threadgroup=(tg, 1, 1), output_shapes=[(m, d)], output_dtypes=[mx.float32])[0]\n\n"
            f"@{fn_name}.vjp\n"
            "def _bwd(primals, cotangents, outputs):\n"
            "    x, r, w = primals; xc, rc, wc, dc = mx.contiguous(x), mx.contiguous(r), mx.contiguous(w), mx.contiguous(cotangents)\n"
            "    m, d = xc.shape; tg = min(256, max(32, ((d + 31) // 32) * 32))\n"
            "    dx, dr = _KBX(inputs=[xc, rc, wc, dc], grid=(m * tg, 1, 1), threadgroup=(tg, 1, 1), output_shapes=[(m, d), (m, d)], output_dtypes=[mx.float32, mx.float32])\n"
            "    tgw = min(256, max(1, d)); dw = _KBW(inputs=[xc, rc, dc], grid=(((d + tgw - 1) // tgw) * tgw, 1, 1), threadgroup=(tgw, 1, 1), output_shapes=[(d,)], output_dtypes=[mx.float32])[0]\n"
            "    return (dx, dr, dw)\n"
        )
        return TaskSpec(
            tid, split, "metal", "vjp_reduce", fn_name,
            vjp_prompt(
                tid, f"{fn_name}(x: mx.array, r: mx.array, weight: mx.array) -> mx.array",
                "Fuse residual add + row L4-norm `((x + r) * (mean((x + r)^4) + 1e-4)^(-1/4)) * weight` on float32 `(M, D)` returning exact `(dx, dr, dweight)` in `.vjp` via parallel SIMD Metal kernels.",
            ),
            _mk, ref, required_attrs=("custom_function", "vjp"),
            require_parallel_reduce=True, require_parallel_reduce_bwd=True,
        )

    tasks.append(_add_rmsnorm_vjp("fv_r_add_rmsnorm_x", "sft_train", "metal_vjp_add_rmsnorm_x", "fvr_armx", with_weight_grad=False, seed=5501))
    tasks.append(_residual_lp4_full("fv_r_residual_lp4_full", "rl_train", "metal_vjp_residual_lp4_full", "fvr_rlp4", seed=5502))

    # E2. AdaRMSNorm (DiT / Flux): rmsnorm(x) * (1 + scale) + shift
    def _ada_rmsnorm_vjp(tid: str, split: str, fn_name: str, ktag: str, *, use_ln: bool, seed: int) -> TaskSpec:
        def _mk() -> list[dict[str, Any]]:
            g = rng(seed)
            cases = []
            for m, d in [(1, 7), (7, 37), (5, 128)]:
                x = g.standard_normal((m, d)).astype(np.float32)
                sc = g.standard_normal((m, d)).astype(np.float32) * 0.4
                sh = g.standard_normal((m, d)).astype(np.float32) * 0.4
                if use_ln:
                    mu = np.mean(x, axis=-1, keepdims=True)
                    xc = x - mu
                    inv = 1.0 / np.sqrt(np.mean(xc * xc, axis=-1, keepdims=True) + 1e-5)
                    xn = xc * inv
                else:
                    inv = 1.0 / np.sqrt(np.mean(x * x, axis=-1, keepdims=True) + 1e-5)
                    xn = x * inv
                y = xn * (1.0 + sc) + sh
                args = (mx.array(x), mx.array(sc), mx.array(sh))
                cases.append({
                    "args": args, "expected": mx.array(y.astype(np.float32)),
                    "rtol": 1e-3, "atol": 1e-3, "min_parallel_work": m * d, "reduce_dim": d,
                    "grad_check": _fd(args, argnums=(0, 1, 2), eps=2e-3, rtol=2e-2, atol=2e-3, seed=seed + m * d),
                })
            return cases

        if not use_ln:
            desc = "Compute Adaptive RMSNorm `rmsnorm(x, eps=1e-5) * (1 + scale) + shift` on float32 `(M, D)` tensors `(x, scale, shift)` with exact `(dx, dscale, dshift)` in `.vjp` via parallel SIMD Metal kernels."
            kf_src = (
                "uint row = threadgroup_position_in_grid.x, lid = thread_position_in_threadgroup.x, tgs = threads_per_threadgroup.x;\n"
                "uint D = x_shape[1], base = row * D; float ss = 0.0f;\n"
                "for (uint c = lid; c < D; c += tgs) { float v = x[base + c]; ss += v * v; }\n"
                "ss = simd_sum(ss); threadgroup float sm[8]; uint sg = lid >> 5, lane = lid & 31, nsg = (tgs + 31) >> 5;\n"
                "if (lane == 0) sm[sg] = ss; threadgroup_barrier(mem_flags::mem_threadgroup);\n"
                "float ts = 0.0f; for (uint i = 0; i < nsg; ++i) ts += sm[i];\n"
                "float inv = metal::rsqrt(ts / (float)D + 1e-5f);\n"
                "for (uint c = lid; c < D; c += tgs) out[base + c] = x[base + c] * inv * (1.0f + sc[base + c]) + sh[base + c];\n"
            )
            kb_src = (
                "uint row = threadgroup_position_in_grid.x, lid = thread_position_in_threadgroup.x, tgs = threads_per_threadgroup.x;\n"
                "uint D = x_shape[1], base = row * D; float ss = 0.0f, dg = 0.0f;\n"
                "for (uint c = lid; c < D; c += tgs) { float v = x[base + c]; ss += v * v; dg += dy[base + c] * (1.0f + sc[base + c]) * v; }\n"
                "ss = simd_sum(ss); dg = simd_sum(dg); threadgroup float s1[8], s2[8]; uint sg = lid >> 5, lane = lid & 31, nsg = (tgs + 31) >> 5;\n"
                "if (lane == 0) { s1[sg] = ss; s2[sg] = dg; } threadgroup_barrier(mem_flags::mem_threadgroup);\n"
                "float ts = 0.0f, td = 0.0f; for (uint i = 0; i < nsg; ++i) { ts += s1[i]; td += s2[i]; }\n"
                "float inv = metal::rsqrt(ts / (float)D + 1e-5f); float coeff = td * inv * inv * inv / (float)D;\n"
                "for (uint c = lid; c < D; c += tgs) {\n"
                "    float v = x[base + c], g = dy[base + c];\n"
                "    dx[base + c] = g * (1.0f + sc[base + c]) * inv - v * coeff;\n"
                "    dsc[base + c] = g * v * inv;\n"
                "    dsh[base + c] = g;\n"
                "}\n"
            )
        else:
            desc = "Compute Adaptive LayerNorm `layernorm(x, eps=1e-5) * (1 + scale) + shift` on float32 `(M, D)` tensors `(x, scale, shift)` with exact `(dx, dscale, dshift)` in `.vjp` via parallel SIMD Metal kernels."
            kf_src = (
                "uint row = threadgroup_position_in_grid.x, lid = thread_position_in_threadgroup.x, tgs = threads_per_threadgroup.x;\n"
                "uint D = x_shape[1], base = row * D; float sm1 = 0.0f, sm2 = 0.0f;\n"
                "for (uint c = lid; c < D; c += tgs) { float v = x[base + c]; sm1 += v; sm2 += v * v; }\n"
                "sm1 = simd_sum(sm1); sm2 = simd_sum(sm2); threadgroup float t1[8], t2[8]; uint sg = lid >> 5, lane = lid & 31, nsg = (tgs + 31) >> 5;\n"
                "if (lane == 0) { t1[sg] = sm1; t2[sg] = sm2; } threadgroup_barrier(mem_flags::mem_threadgroup);\n"
                "float s1 = 0.0f, s2 = 0.0f; for (uint i = 0; i < nsg; ++i) { s1 += t1[i]; s2 += t2[i]; }\n"
                "float mu = s1 / (float)D, var = metal::max(0.0f, s2 / (float)D - mu * mu), inv = metal::rsqrt(var + 1e-5f);\n"
                "for (uint c = lid; c < D; c += tgs) out[base + c] = (x[base + c] - mu) * inv * (1.0f + sc[base + c]) + sh[base + c];\n"
            )
            kb_src = (
                "uint row = threadgroup_position_in_grid.x, lid = thread_position_in_threadgroup.x, tgs = threads_per_threadgroup.x;\n"
                "uint D = x_shape[1], base = row * D; float sm1 = 0.0f, sm2 = 0.0f;\n"
                "for (uint c = lid; c < D; c += tgs) { float v = x[base + c]; sm1 += v; sm2 += v * v; }\n"
                "sm1 = simd_sum(sm1); sm2 = simd_sum(sm2); threadgroup float t1[8], t2[8]; uint sg = lid >> 5, lane = lid & 31, nsg = (tgs + 31) >> 5;\n"
                "if (lane == 0) { t1[sg] = sm1; t2[sg] = sm2; } threadgroup_barrier(mem_flags::mem_threadgroup);\n"
                "float s1 = 0.0f, s2 = 0.0f; for (uint i = 0; i < nsg; ++i) { s1 += t1[i]; s2 += t2[i]; }\n"
                "float mu = s1 / (float)D, var = metal::max(0.0f, s2 / (float)D - mu * mu), inv = metal::rsqrt(var + 1e-5f);\n"
                "threadgroup_barrier(mem_flags::mem_threadgroup);\n"
                "float dg1 = 0.0f, dg2 = 0.0f;\n"
                "for (uint c = lid; c < D; c += tgs) { float xn = (x[base + c] - mu) * inv; float gy = dy[base + c] * (1.0f + sc[base + c]); dg1 += gy; dg2 += gy * xn; }\n"
                "dg1 = simd_sum(dg1); dg2 = simd_sum(dg2);\n"
                "if (lane == 0) { t1[sg] = dg1; t2[sg] = dg2; } threadgroup_barrier(mem_flags::mem_threadgroup);\n"
                "float m1 = 0.0f, m2 = 0.0f; for (uint i = 0; i < nsg; ++i) { m1 += t1[i]; m2 += t2[i]; }\n"
                "m1 /= (float)D; m2 /= (float)D;\n"
                "for (uint c = lid; c < D; c += tgs) {\n"
                "    float xn = (x[base + c] - mu) * inv, g = dy[base + c], gy = g * (1.0f + sc[base + c]);\n"
                "    dx[base + c] = inv * (gy - m1 - xn * m2);\n"
                "    dsc[base + c] = g * xn;\n"
                "    dsh[base + c] = g;\n"
                "}\n"
            )
        ref = (
            "import mlx.core as mx\n\n"
            f"_KF = mx.fast.metal_kernel(name='{ktag}_f', input_names=['x', 'sc', 'sh'], output_names=['out'], source='''\n{kf_src}''')\n"
            f"_KB = mx.fast.metal_kernel(name='{ktag}_b', input_names=['x', 'sc', 'sh', 'dy'], output_names=['dx', 'dsc', 'dsh'], source='''\n{kb_src}''')\n\n"
            "@mx.custom_function\n"
            f"def {fn_name}(x: mx.array, scale: mx.array, shift: mx.array) -> mx.array:\n"
            "    xc, scc, shc = mx.contiguous(x), mx.contiguous(scale), mx.contiguous(shift); m, d = xc.shape\n"
            "    tg = min(256, max(32, ((d + 31) // 32) * 32))\n"
            "    return _KF(inputs=[xc, scc, shc], grid=(m * tg, 1, 1), threadgroup=(tg, 1, 1), output_shapes=[(m, d)], output_dtypes=[mx.float32])[0]\n\n"
            f"@{fn_name}.vjp\n"
            "def _bwd(primals, cotangents, outputs):\n"
            "    x, sc, sh = primals; xc, scc, shc, dc = mx.contiguous(x), mx.contiguous(sc), mx.contiguous(sh), mx.contiguous(cotangents)\n"
            "    m, d = xc.shape; tg = min(256, max(32, ((d + 31) // 32) * 32))\n"
            "    dx, dsc, dsh = _KB(inputs=[xc, scc, shc, dc], grid=(m * tg, 1, 1), threadgroup=(tg, 1, 1), output_shapes=[(m, d), (m, d), (m, d)], output_dtypes=[mx.float32, mx.float32, mx.float32])\n"
            "    return (dx, dsc, dsh)\n"
        )
        return TaskSpec(
            tid, split, "metal", "vjp_reduce", fn_name,
            vjp_prompt(tid, f"{fn_name}(x: mx.array, scale: mx.array, shift: mx.array) -> mx.array", desc),
            _mk, ref, required_attrs=("custom_function", "vjp"),
            require_parallel_reduce=True, require_parallel_reduce_bwd=True,
        )

    tasks.append(_ada_rmsnorm_vjp("fv_r_ada_rmsnorm", "sft_train", "metal_vjp_ada_rmsnorm", "fvr_adrm", use_ln=False, seed=5503))
    tasks.append(_ada_rmsnorm_vjp("fv_r_ada_layernorm", "rl_train", "metal_vjp_ada_layernorm", "fvr_adln", use_ln=True, seed=5504))

    # E3. Row-wise scalar-output reductions (12 tasks: 6 sft_train + 6 rl_train)
    # Each reduces (M, D) -> (M,) via parallel SIMD Metal forward and broadcast/row Metal backward!
    def _row_red1_task(
        tid: str, split: str, fn_name: str, ktag: str, desc: str,
        np_fwd: Any, kf_body: str, kb_body: str, *, seed: int, eps: float = 2e-3,
    ) -> TaskSpec:
        def _mk() -> list[dict[str, Any]]:
            g = rng(seed)
            cases = []
            for m, d in [(1, 7), (7, 37), (5, 128)]:
                x = g.standard_normal((m, d)).astype(np.float32) * 0.8
                y = np_fwd(x).astype(np.float32)
                xm = mx.array(x)
                cases.append({
                    "args": (xm,), "expected": mx.array(y), "rtol": 1e-3, "atol": 1e-3,
                    "min_parallel_work": m * d, "reduce_dim": d,
                    "grad_check": _fd((xm,), argnums=(0,), eps=eps, rtol=2e-2, atol=2e-3, seed=seed + m * d),
                })
            return cases

        ref = (
            "import mlx.core as mx\n\n"
            f"_KF = mx.fast.metal_kernel(name='{ktag}_f', input_names=['x'], output_names=['out'], source='''\n{kf_body}''')\n"
            f"_KB = mx.fast.metal_kernel(name='{ktag}_b', input_names=['x', 'dy'], output_names=['dx'], source='''\n{kb_body}''')\n\n"
            "@mx.custom_function\n"
            f"def {fn_name}(x: mx.array) -> mx.array:\n"
            "    xc = mx.contiguous(x); m, d = xc.shape; tg = min(256, max(32, ((d + 31) // 32) * 32))\n"
            "    return _KF(inputs=[xc], grid=(m * tg, 1, 1), threadgroup=(tg, 1, 1), output_shapes=[(m,)], output_dtypes=[mx.float32])[0]\n\n"
            f"@{fn_name}.vjp\n"
            "def _bwd(primals, cotangents, outputs):\n"
            "    xc, dc = mx.contiguous(primals), mx.contiguous(cotangents); m, d = xc.shape; tg = min(256, max(32, ((d + 31) // 32) * 32))\n"
            "    return _KB(inputs=[xc, dc], grid=(m * tg, 1, 1), threadgroup=(tg, 1, 1), output_shapes=[(m, d)], output_dtypes=[mx.float32])[0]\n"
        )
        return TaskSpec(
            tid, split, "metal", "vjp_reduce", fn_name,
            vjp_prompt(tid, f"{fn_name}(x: mx.array) -> mx.array", desc),
            _mk, ref, required_attrs=("custom_function", "vjp"),
            require_parallel_reduce=True,
            require_parallel_reduce_bwd=("simd_" in kb_body or "threadgroup_barrier" in kb_body),
        )

    row_red1_specs = [
        ("fv_r_sum_sq", "sft_train", "metal_vjp_row_sum_sq", "fvr_ssq",
         "Compute row-wise sum of squares `sum(x^2, axis=-1)` on float32 `(M, D)` returning `(M,)` with custom parallel SIMD Metal forward and `.vjp` backward.",
         lambda x: np.sum(x * x, axis=-1),
         "uint row = threadgroup_position_in_grid.x, lid = thread_position_in_threadgroup.x, tgs = threads_per_threadgroup.x;\n"
         "uint D = x_shape[1], base = row * D; float acc = 0.0f;\n"
         "for (uint c = lid; c < D; c += tgs) { float v = x[base + c]; acc += v * v; }\n"
         "acc = simd_sum(acc); threadgroup float sm[8]; uint sg = lid >> 5, lane = lid & 31, nsg = (tgs + 31) >> 5;\n"
         "if (lane == 0) sm[sg] = acc; threadgroup_barrier(mem_flags::mem_threadgroup);\n"
         "if (lid == 0) { float t = 0.0f; for (uint i = 0; i < nsg; ++i) t += sm[i]; out[row] = t; }\n",
         "uint row = threadgroup_position_in_grid.x, lid = thread_position_in_threadgroup.x, tgs = threads_per_threadgroup.x;\n"
         "uint D = x_shape[1], base = row * D; float g = dy[row];\n"
         "for (uint c = lid; c < D; c += tgs) dx[base + c] = 2.0f * g * x[base + c];\n", 5510),
        ("fv_r_l2_norm_s", "sft_train", "metal_vjp_row_l2_norm_scalar", "fvr_l2s",
         "Compute row-wise smooth L2 norm `sqrt(sum(x^2, axis=-1) + 1e-4)` on float32 `(M, D)` returning `(M,)` with custom parallel SIMD Metal forward and `.vjp` backward.",
         lambda x: np.sqrt(np.sum(x * x, axis=-1) + 1e-4),
         "uint row = threadgroup_position_in_grid.x, lid = thread_position_in_threadgroup.x, tgs = threads_per_threadgroup.x;\n"
         "uint D = x_shape[1], base = row * D; float acc = 0.0f;\n"
         "for (uint c = lid; c < D; c += tgs) { float v = x[base + c]; acc += v * v; }\n"
         "acc = simd_sum(acc); threadgroup float sm[8]; uint sg = lid >> 5, lane = lid & 31, nsg = (tgs + 31) >> 5;\n"
         "if (lane == 0) sm[sg] = acc; threadgroup_barrier(mem_flags::mem_threadgroup);\n"
         "if (lid == 0) { float t = 0.0f; for (uint i = 0; i < nsg; ++i) t += sm[i]; out[row] = metal::sqrt(t + 1e-4f); }\n",
         "uint row = threadgroup_position_in_grid.x, lid = thread_position_in_threadgroup.x, tgs = threads_per_threadgroup.x;\n"
         "uint D = x_shape[1], base = row * D; float acc = 0.0f;\n"
         "for (uint c = lid; c < D; c += tgs) { float v = x[base + c]; acc += v * v; }\n"
         "acc = simd_sum(acc); threadgroup float sm[8]; uint sg = lid >> 5, lane = lid & 31, nsg = (tgs + 31) >> 5;\n"
         "if (lane == 0) sm[sg] = acc; threadgroup_barrier(mem_flags::mem_threadgroup);\n"
         "float t = 0.0f; for (uint i = 0; i < nsg; ++i) t += sm[i]; float sc = dy[row] * metal::rsqrt(t + 1e-4f);\n"
         "for (uint c = lid; c < D; c += tgs) dx[base + c] = sc * x[base + c];\n", 5511),
        ("fv_r_std_eps", "sft_train", "metal_vjp_row_std", "fvr_std",
         "Compute row-wise standard deviation `sqrt(var(x) + 1e-3)` on float32 `(M, D)` returning `(M,)` with custom parallel SIMD Metal forward and `.vjp` backward.",
         lambda x: np.sqrt(np.var(x, axis=-1) + 1e-3),
         "uint row = threadgroup_position_in_grid.x, lid = thread_position_in_threadgroup.x, tgs = threads_per_threadgroup.x;\n"
         "uint D = x_shape[1], base = row * D; float s1 = 0.0f, s2 = 0.0f;\n"
         "for (uint c = lid; c < D; c += tgs) { float v = x[base + c]; s1 += v; s2 += v * v; }\n"
         "s1 = simd_sum(s1); s2 = simd_sum(s2); threadgroup float m1[8], m2[8]; uint sg = lid >> 5, lane = lid & 31, nsg = (tgs + 31) >> 5;\n"
         "if (lane == 0) { m1[sg] = s1; m2[sg] = s2; } threadgroup_barrier(mem_flags::mem_threadgroup);\n"
         "if (lid == 0) { float t1 = 0.0f, t2 = 0.0f; for (uint i = 0; i < nsg; ++i) { t1 += m1[i]; t2 += m2[i]; } float mu = t1 / (float)D; out[row] = metal::sqrt(metal::max(0.0f, t2 / (float)D - mu * mu) + 1e-3f); }\n",
         "uint row = threadgroup_position_in_grid.x, lid = thread_position_in_threadgroup.x, tgs = threads_per_threadgroup.x;\n"
         "uint D = x_shape[1], base = row * D; float s1 = 0.0f, s2 = 0.0f;\n"
         "for (uint c = lid; c < D; c += tgs) { float v = x[base + c]; s1 += v; s2 += v * v; }\n"
         "s1 = simd_sum(s1); s2 = simd_sum(s2); threadgroup float m1[8], m2[8]; uint sg = lid >> 5, lane = lid & 31, nsg = (tgs + 31) >> 5;\n"
         "if (lane == 0) { m1[sg] = s1; m2[sg] = s2; } threadgroup_barrier(mem_flags::mem_threadgroup);\n"
         "float t1 = 0.0f, t2 = 0.0f; for (uint i = 0; i < nsg; ++i) { t1 += m1[i]; t2 += m2[i]; }\n"
         "float mu = t1 / (float)D, std = metal::sqrt(metal::max(0.0f, t2 / (float)D - mu * mu) + 1e-3f); float sc = dy[row] / ((float)D * std);\n"
         "for (uint c = lid; c < D; c += tgs) dx[base + c] = sc * (x[base + c] - mu);\n", 5512),
        ("fv_r_mean_softplus", "sft_train", "metal_vjp_row_mean_softplus", "fvr_msp",
         "Compute row-wise mean of softplus `mean(log(1 + exp(x)), axis=-1)` on float32 `(M, D)` returning `(M,)` with custom parallel SIMD Metal forward and `.vjp` backward.",
         lambda x: np.mean(np.logaddexp(0.0, x), axis=-1),
         "uint row = threadgroup_position_in_grid.x, lid = thread_position_in_threadgroup.x, tgs = threads_per_threadgroup.x;\n"
         "uint D = x_shape[1], base = row * D; float acc = 0.0f;\n"
         "for (uint c = lid; c < D; c += tgs) { float v = x[base + c]; acc += (v > 20.0f) ? v : metal::log(1.0f + metal::exp(v)); }\n"
         "acc = simd_sum(acc); threadgroup float sm[8]; uint sg = lid >> 5, lane = lid & 31, nsg = (tgs + 31) >> 5;\n"
         "if (lane == 0) sm[sg] = acc; threadgroup_barrier(mem_flags::mem_threadgroup);\n"
         "if (lid == 0) { float t = 0.0f; for (uint i = 0; i < nsg; ++i) t += sm[i]; out[row] = t / (float)D; }\n",
         "uint row = threadgroup_position_in_grid.x, lid = thread_position_in_threadgroup.x, tgs = threads_per_threadgroup.x;\n"
         "uint D = x_shape[1], base = row * D; float sc = dy[row] / (float)D;\n"
         "for (uint c = lid; c < D; c += tgs) dx[base + c] = sc / (1.0f + metal::exp(-x[base + c]));\n", 5513),
        ("fv_r_gini_softmax", "rl_train", "metal_vjp_row_softmax_gini", "fvr_gni",
         "Compute row-wise Gini impurity `1 - sum(p^2)` where `p = softmax(x, axis=-1)` on float32 `(M, D)` returning `(M,)` with custom parallel SIMD Metal forward and `.vjp` backward.",
         lambda x: 1.0 - np.sum((np.exp(x - x.max(-1, keepdims=True)) / np.exp(x - x.max(-1, keepdims=True)).sum(-1, keepdims=True)) ** 2, axis=-1),
         "uint row = threadgroup_position_in_grid.x, lid = thread_position_in_threadgroup.x, tgs = threads_per_threadgroup.x;\n"
         "uint D = x_shape[1], base = row * D; float lm = -INFINITY;\n"
         "for (uint c = lid; c < D; c += tgs) lm = metal::max(lm, x[base + c]);\n"
         "lm = simd_max(lm); threadgroup float sm[8]; uint sg = lid >> 5, lane = lid & 31, nsg = (tgs + 31) >> 5;\n"
         "if (lane == 0) sm[sg] = lm; threadgroup_barrier(mem_flags::mem_threadgroup);\n"
         "float gm = -INFINITY; for (uint i = 0; i < nsg; ++i) gm = metal::max(gm, sm[i]); threadgroup_barrier(mem_flags::mem_threadgroup);\n"
         "float ls = 0.0f, ls2 = 0.0f;\n"
         "for (uint c = lid; c < D; c += tgs) { float e = metal::exp(x[base + c] - gm); ls += e; ls2 += e * e; }\n"
         "ls = simd_sum(ls); ls2 = simd_sum(ls2); threadgroup float sm2[8];\n"
         "if (lane == 0) { sm[sg] = ls; sm2[sg] = ls2; } threadgroup_barrier(mem_flags::mem_threadgroup);\n"
         "if (lid == 0) { float t1 = 0.0f, t2 = 0.0f; for (uint i = 0; i < nsg; ++i) { t1 += sm[i]; t2 += sm2[i]; } out[row] = 1.0f - t2 / (t1 * t1); }\n",
         "uint row = threadgroup_position_in_grid.x, lid = thread_position_in_threadgroup.x, tgs = threads_per_threadgroup.x;\n"
         "uint D = x_shape[1], base = row * D; float lm = -INFINITY;\n"
         "for (uint c = lid; c < D; c += tgs) lm = metal::max(lm, x[base + c]);\n"
         "lm = simd_max(lm); threadgroup float sm[8]; uint sg = lid >> 5, lane = lid & 31, nsg = (tgs + 31) >> 5;\n"
         "if (lane == 0) sm[sg] = lm; threadgroup_barrier(mem_flags::mem_threadgroup);\n"
         "float gm = -INFINITY; for (uint i = 0; i < nsg; ++i) gm = metal::max(gm, sm[i]); threadgroup_barrier(mem_flags::mem_threadgroup);\n"
         "float ls = 0.0f, ls2 = 0.0f;\n"
         "for (uint c = lid; c < D; c += tgs) { float e = metal::exp(x[base + c] - gm); ls += e; ls2 += e * e; }\n"
         "ls = simd_sum(ls); ls2 = simd_sum(ls2); threadgroup float sm2[8];\n"
         "if (lane == 0) { sm[sg] = ls; sm2[sg] = ls2; } threadgroup_barrier(mem_flags::mem_threadgroup);\n"
         "float t1 = 0.0f, t2 = 0.0f; for (uint i = 0; i < nsg; ++i) { t1 += sm[i]; t2 += sm2[i]; }\n"
         "float sp2 = t2 / (t1 * t1); float g = dy[row];\n"
         "for (uint c = lid; c < D; c += tgs) { float p = metal::exp(x[base + c] - gm) / t1; dx[base + c] = g * (-2.0f * p * (p - sp2)); }\n", 5514),
        ("fv_r_lse_temp2", "rl_train", "metal_vjp_row_smooth_max", "fvr_smx",
         "Compute row-wise smooth maximum `(1 / 2) * logsumexp(2 * x, axis=-1)` on float32 `(M, D)` returning `(M,)` with custom parallel SIMD Metal forward and `.vjp` backward.",
         lambda x: 0.5 * (np.max(2.0 * x, axis=-1) + np.log(np.sum(np.exp(2.0 * x - np.max(2.0 * x, axis=-1, keepdims=True)), axis=-1))),
         "uint row = threadgroup_position_in_grid.x, lid = thread_position_in_threadgroup.x, tgs = threads_per_threadgroup.x;\n"
         "uint D = x_shape[1], base = row * D; float lm = -INFINITY;\n"
         "for (uint c = lid; c < D; c += tgs) lm = metal::max(lm, 2.0f * x[base + c]);\n"
         "lm = simd_max(lm); threadgroup float sm[8]; uint sg = lid >> 5, lane = lid & 31, nsg = (tgs + 31) >> 5;\n"
         "if (lane == 0) sm[sg] = lm; threadgroup_barrier(mem_flags::mem_threadgroup);\n"
         "float gm = -INFINITY; for (uint i = 0; i < nsg; ++i) gm = metal::max(gm, sm[i]); threadgroup_barrier(mem_flags::mem_threadgroup);\n"
         "float ls = 0.0f; for (uint c = lid; c < D; c += tgs) ls += metal::exp(2.0f * x[base + c] - gm);\n"
         "ls = simd_sum(ls); if (lane == 0) sm[sg] = ls; threadgroup_barrier(mem_flags::mem_threadgroup);\n"
         "if (lid == 0) { float t = 0.0f; for (uint i = 0; i < nsg; ++i) t += sm[i]; out[row] = 0.5f * (gm + metal::log(t)); }\n",
         "uint row = threadgroup_position_in_grid.x, lid = thread_position_in_threadgroup.x, tgs = threads_per_threadgroup.x;\n"
         "uint D = x_shape[1], base = row * D; float lm = -INFINITY;\n"
         "for (uint c = lid; c < D; c += tgs) lm = metal::max(lm, 2.0f * x[base + c]);\n"
         "lm = simd_max(lm); threadgroup float sm[8]; uint sg = lid >> 5, lane = lid & 31, nsg = (tgs + 31) >> 5;\n"
         "if (lane == 0) sm[sg] = lm; threadgroup_barrier(mem_flags::mem_threadgroup);\n"
         "float gm = -INFINITY; for (uint i = 0; i < nsg; ++i) gm = metal::max(gm, sm[i]); threadgroup_barrier(mem_flags::mem_threadgroup);\n"
         "float ls = 0.0f; for (uint c = lid; c < D; c += tgs) ls += metal::exp(2.0f * x[base + c] - gm);\n"
         "ls = simd_sum(ls); if (lane == 0) sm[sg] = ls; threadgroup_barrier(mem_flags::mem_threadgroup);\n"
         "float t = 0.0f; for (uint i = 0; i < nsg; ++i) t += sm[i]; float sc = dy[row] / t;\n"
         "for (uint c = lid; c < D; c += tgs) dx[base + c] = sc * metal::exp(2.0f * x[base + c] - gm);\n", 5515),
        ("fv_r_lp3_norm", "rl_train", "metal_vjp_row_smooth_l3", "fvr_lp3",
         "Compute row-wise smooth L3 norm `(sum((x^2 + 0.01)^(3/2), axis=-1))^(1/3)` on float32 `(M, D)` returning `(M,)` with custom parallel SIMD Metal forward and `.vjp` backward.",
         lambda x: np.sum((x * x + 0.01) ** 1.5, axis=-1) ** (1.0 / 3.0),
         "uint row = threadgroup_position_in_grid.x, lid = thread_position_in_threadgroup.x, tgs = threads_per_threadgroup.x;\n"
         "uint D = x_shape[1], base = row * D; float acc = 0.0f;\n"
         "for (uint c = lid; c < D; c += tgs) { float q = x[base + c] * x[base + c] + 0.01f; acc += q * metal::sqrt(q); }\n"
         "acc = simd_sum(acc); threadgroup float sm[8]; uint sg = lid >> 5, lane = lid & 31, nsg = (tgs + 31) >> 5;\n"
         "if (lane == 0) sm[sg] = acc; threadgroup_barrier(mem_flags::mem_threadgroup);\n"
         "if (lid == 0) { float t = 0.0f; for (uint i = 0; i < nsg; ++i) t += sm[i]; out[row] = metal::pow(t, 1.0f / 3.0f); }\n",
         "uint row = threadgroup_position_in_grid.x, lid = thread_position_in_threadgroup.x, tgs = threads_per_threadgroup.x;\n"
         "uint D = x_shape[1], base = row * D; float acc = 0.0f;\n"
         "for (uint c = lid; c < D; c += tgs) { float q = x[base + c] * x[base + c] + 0.01f; acc += q * metal::sqrt(q); }\n"
         "acc = simd_sum(acc); threadgroup float sm[8]; uint sg = lid >> 5, lane = lid & 31, nsg = (tgs + 31) >> 5;\n"
         "if (lane == 0) sm[sg] = acc; threadgroup_barrier(mem_flags::mem_threadgroup);\n"
         "float t = 0.0f; for (uint i = 0; i < nsg; ++i) t += sm[i]; float sc = dy[row] * metal::pow(t, -2.0f / 3.0f);\n"
         "for (uint c = lid; c < D; c += tgs) { float v = x[base + c]; dx[base + c] = sc * v * metal::sqrt(v * v + 0.01f); }\n", 5516),
        ("fv_r_mean_tanh_sq", "rl_train", "metal_vjp_row_mean_tanh_sq", "fvr_mts",
         "Compute row-wise `mean(tanh(x)^2, axis=-1)` on float32 `(M, D)` returning `(M,)` with custom parallel SIMD Metal forward and `.vjp` backward.",
         lambda x: np.mean(np.tanh(x) ** 2, axis=-1),
         "uint row = threadgroup_position_in_grid.x, lid = thread_position_in_threadgroup.x, tgs = threads_per_threadgroup.x;\n"
         "uint D = x_shape[1], base = row * D; float acc = 0.0f;\n"
         "for (uint c = lid; c < D; c += tgs) { float t = metal::tanh(x[base + c]); acc += t * t; }\n"
         "acc = simd_sum(acc); threadgroup float sm[8]; uint sg = lid >> 5, lane = lid & 31, nsg = (tgs + 31) >> 5;\n"
         "if (lane == 0) sm[sg] = acc; threadgroup_barrier(mem_flags::mem_threadgroup);\n"
         "if (lid == 0) { float tot = 0.0f; for (uint i = 0; i < nsg; ++i) tot += sm[i]; out[row] = tot / (float)D; }\n",
         "uint row = threadgroup_position_in_grid.x, lid = thread_position_in_threadgroup.x, tgs = threads_per_threadgroup.x;\n"
         "uint D = x_shape[1], base = row * D; float sc = 2.0f * dy[row] / (float)D;\n"
         "for (uint c = lid; c < D; c += tgs) { float t = metal::tanh(x[base + c]); dx[base + c] = sc * t * (1.0f - t * t); }\n", 5517),
    ]
    for tid, sp, fn, kt, desc, nf, kf, kb, sd in row_red1_specs:
        tasks.append(_row_red1_task(tid, sp, fn, kt, desc, nf, kf, kb, seed=sd))

    # E4. Row-wise 2D->2D transforms (center, zscore, softmin, rmsnorm+silu, l2_norm_scaled, group_rmsnorm, causal_softmax, window_softmax, bias_softmax, softmax_weighted)
    def _row_2d_1arg_task(
        tid: str, split: str, fn_name: str, ktag: str, desc: str,
        np_fwd: Any, kf_body: str, kb_body: str, *, seed: int, shapes: tuple[tuple[int, int], ...] = ((1, 7), (7, 37), (5, 128)),
    ) -> TaskSpec:
        def _mk() -> list[dict[str, Any]]:
            g = rng(seed)
            cases = []
            for m, d in shapes:
                x = g.standard_normal((m, d)).astype(np.float32) * 0.9
                y = np_fwd(x).astype(np.float32)
                xm = mx.array(x)
                cases.append({
                    "args": (xm,), "expected": mx.array(y), "rtol": 1e-3, "atol": 1e-3,
                    "min_parallel_work": m * d, "reduce_dim": d,
                    "grad_check": _fd((xm,), argnums=(0,), eps=2e-3, rtol=2e-2, atol=2e-3, seed=seed + m * d),
                })
            return cases

        ref = (
            "import mlx.core as mx\n\n"
            f"_KF = mx.fast.metal_kernel(name='{ktag}_f', input_names=['x'], output_names=['out'], source='''\n{kf_body}''')\n"
            f"_KB = mx.fast.metal_kernel(name='{ktag}_b', input_names=['x', 'dy'], output_names=['dx'], source='''\n{kb_body}''')\n\n"
            "@mx.custom_function\n"
            f"def {fn_name}(x: mx.array) -> mx.array:\n"
            "    xc = mx.contiguous(x); m, d = xc.shape; tg = min(256, max(32, ((d + 31) // 32) * 32))\n"
            "    return _KF(inputs=[xc], grid=(m * tg, 1, 1), threadgroup=(tg, 1, 1), output_shapes=[(m, d)], output_dtypes=[mx.float32])[0]\n\n"
            f"@{fn_name}.vjp\n"
            "def _bwd(primals, cotangents, outputs):\n"
            "    xc, dc = mx.contiguous(primals), mx.contiguous(cotangents); m, d = xc.shape; tg = min(256, max(32, ((d + 31) // 32) * 32))\n"
            "    return _KB(inputs=[xc, dc], grid=(m * tg, 1, 1), threadgroup=(tg, 1, 1), output_shapes=[(m, d)], output_dtypes=[mx.float32])[0]\n"
        )
        return TaskSpec(
            tid, split, "metal", "vjp_reduce", fn_name,
            vjp_prompt(tid, f"{fn_name}(x: mx.array) -> mx.array", desc),
            _mk, ref, required_attrs=("custom_function", "vjp"),
            require_parallel_reduce=True,
            require_parallel_reduce_bwd=("simd_" in kb_body or "threadgroup_barrier" in kb_body),
        )

    def _np_sm(z: np.ndarray) -> np.ndarray:
        s = z - z.max(axis=-1, keepdims=True)
        e = np.exp(s)
        return e / e.sum(axis=-1, keepdims=True)

    row_2d_specs = [
        ("fv_r_center_row", "sft_train", "metal_vjp_row_center", "fvr_cnt",
         "Compute row-wise mean centering `x - mean(x, axis=-1, keepdims=True)` on float32 `(M, D)` with custom parallel SIMD Metal forward and `.vjp` backward.",
         lambda x: x - np.mean(x, axis=-1, keepdims=True),
         "uint row = threadgroup_position_in_grid.x, lid = thread_position_in_threadgroup.x, tgs = threads_per_threadgroup.x;\n"
         "uint D = x_shape[1], base = row * D; float s = 0.0f;\n"
         "for (uint c = lid; c < D; c += tgs) s += x[base + c];\n"
         "s = simd_sum(s); threadgroup float sm[8]; uint sg = lid >> 5, lane = lid & 31, nsg = (tgs + 31) >> 5;\n"
         "if (lane == 0) sm[sg] = s; threadgroup_barrier(mem_flags::mem_threadgroup);\n"
         "float tot = 0.0f; for (uint i = 0; i < nsg; ++i) tot += sm[i]; float mu = tot / (float)D;\n"
         "for (uint c = lid; c < D; c += tgs) out[base + c] = x[base + c] - mu;\n",
         "uint row = threadgroup_position_in_grid.x, lid = thread_position_in_threadgroup.x, tgs = threads_per_threadgroup.x;\n"
         "uint D = x_shape[1], base = row * D; float s = 0.0f;\n"
         "for (uint c = lid; c < D; c += tgs) s += dy[base + c];\n"
         "s = simd_sum(s); threadgroup float sm[8]; uint sg = lid >> 5, lane = lid & 31, nsg = (tgs + 31) >> 5;\n"
         "if (lane == 0) sm[sg] = s; threadgroup_barrier(mem_flags::mem_threadgroup);\n"
         "float tot = 0.0f; for (uint i = 0; i < nsg; ++i) tot += sm[i]; float mu = tot / (float)D;\n"
         "for (uint c = lid; c < D; c += tgs) dx[base + c] = dy[base + c] - mu;\n", 5520, ((1, 7), (7, 37), (5, 128))),
        ("fv_r_softmin", "sft_train", "metal_vjp_row_softmin", "fvr_smin",
         "Compute numerically stable row-wise `softmin(x) = softmax(-x, axis=-1)` on float32 `(M, D)` with custom parallel SIMD Metal forward and `.vjp` backward.",
         lambda x: _np_sm(-x),
         "uint row = threadgroup_position_in_grid.x, lid = thread_position_in_threadgroup.x, tgs = threads_per_threadgroup.x;\n"
         "uint D = x_shape[1], base = row * D; float lm = -INFINITY;\n"
         "for (uint c = lid; c < D; c += tgs) lm = metal::max(lm, -x[base + c]);\n"
         "lm = simd_max(lm); threadgroup float sm[8]; uint sg = lid >> 5, lane = lid & 31, nsg = (tgs + 31) >> 5;\n"
         "if (lane == 0) sm[sg] = lm; threadgroup_barrier(mem_flags::mem_threadgroup);\n"
         "float gm = -INFINITY; for (uint i = 0; i < nsg; ++i) gm = metal::max(gm, sm[i]); threadgroup_barrier(mem_flags::mem_threadgroup);\n"
         "float ls = 0.0f; for (uint c = lid; c < D; c += tgs) ls += metal::exp(-x[base + c] - gm);\n"
         "ls = simd_sum(ls); if (lane == 0) sm[sg] = ls; threadgroup_barrier(mem_flags::mem_threadgroup);\n"
         "float gs = 0.0f; for (uint i = 0; i < nsg; ++i) gs += sm[i];\n"
         "for (uint c = lid; c < D; c += tgs) out[base + c] = metal::exp(-x[base + c] - gm) / gs;\n",
         "uint row = threadgroup_position_in_grid.x, lid = thread_position_in_threadgroup.x, tgs = threads_per_threadgroup.x;\n"
         "uint D = x_shape[1], base = row * D; float lm = -INFINITY;\n"
         "for (uint c = lid; c < D; c += tgs) lm = metal::max(lm, -x[base + c]);\n"
         "lm = simd_max(lm); threadgroup float sm[8]; uint sg = lid >> 5, lane = lid & 31, nsg = (tgs + 31) >> 5;\n"
         "if (lane == 0) sm[sg] = lm; threadgroup_barrier(mem_flags::mem_threadgroup);\n"
         "float gm = -INFINITY; for (uint i = 0; i < nsg; ++i) gm = metal::max(gm, sm[i]); threadgroup_barrier(mem_flags::mem_threadgroup);\n"
         "float ls = 0.0f, ld = 0.0f;\n"
         "for (uint c = lid; c < D; c += tgs) { float e = metal::exp(-x[base + c] - gm); ls += e; ld += e * dy[base + c]; }\n"
         "ls = simd_sum(ls); ld = simd_sum(ld); threadgroup float sm2[8];\n"
         "if (lane == 0) { sm[sg] = ls; sm2[sg] = ld; } threadgroup_barrier(mem_flags::mem_threadgroup);\n"
         "float gs = 0.0f, gd = 0.0f; for (uint i = 0; i < nsg; ++i) { gs += sm[i]; gd += sm2[i]; }\n"
         "float dot = gd / gs;\n"
         "for (uint c = lid; c < D; c += tgs) { float p = metal::exp(-x[base + c] - gm) / gs; dx[base + c] = -p * (dy[base + c] - dot); }\n", 5521, ((1, 7), (7, 37), (5, 128))),
        ("fv_r_zscore", "sft_train", "metal_vjp_row_zscore", "fvr_zsc",
         "Compute row-wise z-score standardization `(x - mean(x)) * rsqrt(var(x) + 1e-4)` on float32 `(M, D)` with custom parallel SIMD Metal forward and `.vjp` backward.",
         lambda x: (x - x.mean(-1, keepdims=True)) / np.sqrt(x.var(-1, keepdims=True) + 1e-4),
         "uint row = threadgroup_position_in_grid.x, lid = thread_position_in_threadgroup.x, tgs = threads_per_threadgroup.x;\n"
         "uint D = x_shape[1], base = row * D; float s1 = 0.0f, s2 = 0.0f;\n"
         "for (uint c = lid; c < D; c += tgs) { float v = x[base + c]; s1 += v; s2 += v * v; }\n"
         "s1 = simd_sum(s1); s2 = simd_sum(s2); threadgroup float m1[8], m2[8]; uint sg = lid >> 5, lane = lid & 31, nsg = (tgs + 31) >> 5;\n"
         "if (lane == 0) { m1[sg] = s1; m2[sg] = s2; } threadgroup_barrier(mem_flags::mem_threadgroup);\n"
         "float t1 = 0.0f, t2 = 0.0f; for (uint i = 0; i < nsg; ++i) { t1 += m1[i]; t2 += m2[i]; }\n"
         "float mu = t1 / (float)D, inv = metal::rsqrt(metal::max(0.0f, t2 / (float)D - mu * mu) + 1e-4f);\n"
         "for (uint c = lid; c < D; c += tgs) out[base + c] = (x[base + c] - mu) * inv;\n",
         "uint row = threadgroup_position_in_grid.x, lid = thread_position_in_threadgroup.x, tgs = threads_per_threadgroup.x;\n"
         "uint D = x_shape[1], base = row * D; float s1 = 0.0f, s2 = 0.0f;\n"
         "for (uint c = lid; c < D; c += tgs) { float v = x[base + c]; s1 += v; s2 += v * v; }\n"
         "s1 = simd_sum(s1); s2 = simd_sum(s2); threadgroup float m1[8], m2[8]; uint sg = lid >> 5, lane = lid & 31, nsg = (tgs + 31) >> 5;\n"
         "if (lane == 0) { m1[sg] = s1; m2[sg] = s2; } threadgroup_barrier(mem_flags::mem_threadgroup);\n"
         "float t1 = 0.0f, t2 = 0.0f; for (uint i = 0; i < nsg; ++i) { t1 += m1[i]; t2 += m2[i]; }\n"
         "float mu = t1 / (float)D, inv = metal::rsqrt(metal::max(0.0f, t2 / (float)D - mu * mu) + 1e-4f);\n"
         "threadgroup_barrier(mem_flags::mem_threadgroup);\n"
         "float dg1 = 0.0f, dg2 = 0.0f;\n"
         "for (uint c = lid; c < D; c += tgs) { float xn = (x[base + c] - mu) * inv; float g = dy[base + c]; dg1 += g; dg2 += g * xn; }\n"
         "dg1 = simd_sum(dg1); dg2 = simd_sum(dg2); if (lane == 0) { m1[sg] = dg1; m2[sg] = dg2; } threadgroup_barrier(mem_flags::mem_threadgroup);\n"
         "float a1 = 0.0f, a2 = 0.0f; for (uint i = 0; i < nsg; ++i) { a1 += m1[i]; a2 += m2[i]; } a1 /= (float)D; a2 /= (float)D;\n"
         "for (uint c = lid; c < D; c += tgs) { float xn = (x[base + c] - mu) * inv; dx[base + c] = inv * (dy[base + c] - a1 - xn * a2); }\n", 5522, ((1, 7), (7, 37), (5, 128))),
        ("fv_r_rmsnorm_silu", "sft_train", "metal_vjp_rmsnorm_silu", "fvr_rmsl",
         "Fuse row RMSNorm (no weight, eps=1e-5) + SiLU `silu(x * rsqrt(mean(x^2) + 1e-5))` on float32 `(M, D)` with custom parallel SIMD Metal forward and `.vjp` backward.",
         lambda x: (x / np.sqrt(np.mean(x * x, axis=-1, keepdims=True) + 1e-5)) / (1.0 + np.exp(-(x / np.sqrt(np.mean(x * x, axis=-1, keepdims=True) + 1e-5)))),
         "uint row = threadgroup_position_in_grid.x, lid = thread_position_in_threadgroup.x, tgs = threads_per_threadgroup.x;\n"
         "uint D = x_shape[1], base = row * D; float ss = 0.0f;\n"
         "for (uint c = lid; c < D; c += tgs) { float v = x[base + c]; ss += v * v; }\n"
         "ss = simd_sum(ss); threadgroup float sm[8]; uint sg = lid >> 5, lane = lid & 31, nsg = (tgs + 31) >> 5;\n"
         "if (lane == 0) sm[sg] = ss; threadgroup_barrier(mem_flags::mem_threadgroup);\n"
         "float ts = 0.0f; for (uint i = 0; i < nsg; ++i) ts += sm[i]; float inv = metal::rsqrt(ts / (float)D + 1e-5f);\n"
         "for (uint c = lid; c < D; c += tgs) { float u = x[base + c] * inv; out[base + c] = u / (1.0f + metal::exp(-u)); }\n",
         "uint row = threadgroup_position_in_grid.x, lid = thread_position_in_threadgroup.x, tgs = threads_per_threadgroup.x;\n"
         "uint D = x_shape[1], base = row * D; float ss = 0.0f;\n"
         "for (uint c = lid; c < D; c += tgs) { float v = x[base + c]; ss += v * v; }\n"
         "ss = simd_sum(ss); threadgroup float sm[8]; uint sg = lid >> 5, lane = lid & 31, nsg = (tgs + 31) >> 5;\n"
         "if (lane == 0) sm[sg] = ss; threadgroup_barrier(mem_flags::mem_threadgroup);\n"
         "float ts = 0.0f; for (uint i = 0; i < nsg; ++i) ts += sm[i]; float inv = metal::rsqrt(ts / (float)D + 1e-5f);\n"
         "threadgroup_barrier(mem_flags::mem_threadgroup);\n"
         "float dg = 0.0f;\n"
         "for (uint c = lid; c < D; c += tgs) { float v = x[base + c], u = v * inv, s = 1.0f / (1.0f + metal::exp(-u)); float du = dy[base + c] * s * (1.0f + u * (1.0f - s)); dg += du * v; }\n"
         "dg = simd_sum(dg); if (lane == 0) sm[sg] = dg; threadgroup_barrier(mem_flags::mem_threadgroup);\n"
         "float td = 0.0f; for (uint i = 0; i < nsg; ++i) td += sm[i]; float coeff = td * inv * inv * inv / (float)D;\n"
         "for (uint c = lid; c < D; c += tgs) { float v = x[base + c], u = v * inv, s = 1.0f / (1.0f + metal::exp(-u)); float du = dy[base + c] * s * (1.0f + u * (1.0f - s)); dx[base + c] = du * inv - v * coeff; }\n", 5523, ((1, 7), (7, 37), (5, 128))),
        ("fv_r_softmax_tanh", "rl_train", "metal_vjp_row_tanh_softmax", "fvr_tsm",
         "Compute `softmax(2 * tanh(x / 2), axis=-1)` (softcapped row softmax) on float32 `(M, D)` with custom parallel SIMD Metal forward and `.vjp` backward.",
         lambda x: _np_sm(2.0 * np.tanh(x * 0.5)),
         "uint row = threadgroup_position_in_grid.x, lid = thread_position_in_threadgroup.x, tgs = threads_per_threadgroup.x;\n"
         "uint D = x_shape[1], base = row * D; float lm = -INFINITY;\n"
         "for (uint c = lid; c < D; c += tgs) lm = metal::max(lm, 2.0f * metal::tanh(0.5f * x[base + c]));\n"
         "lm = simd_max(lm); threadgroup float sm[8]; uint sg = lid >> 5, lane = lid & 31, nsg = (tgs + 31) >> 5;\n"
         "if (lane == 0) sm[sg] = lm; threadgroup_barrier(mem_flags::mem_threadgroup);\n"
         "float gm = -INFINITY; for (uint i = 0; i < nsg; ++i) gm = metal::max(gm, sm[i]); threadgroup_barrier(mem_flags::mem_threadgroup);\n"
         "float ls = 0.0f; for (uint c = lid; c < D; c += tgs) ls += metal::exp(2.0f * metal::tanh(0.5f * x[base + c]) - gm);\n"
         "ls = simd_sum(ls); if (lane == 0) sm[sg] = ls; threadgroup_barrier(mem_flags::mem_threadgroup);\n"
         "float gs = 0.0f; for (uint i = 0; i < nsg; ++i) gs += sm[i];\n"
         "for (uint c = lid; c < D; c += tgs) out[base + c] = metal::exp(2.0f * metal::tanh(0.5f * x[base + c]) - gm) / gs;\n",
         "uint row = threadgroup_position_in_grid.x, lid = thread_position_in_threadgroup.x, tgs = threads_per_threadgroup.x;\n"
         "uint D = x_shape[1], base = row * D; float lm = -INFINITY;\n"
         "for (uint c = lid; c < D; c += tgs) lm = metal::max(lm, 2.0f * metal::tanh(0.5f * x[base + c]));\n"
         "lm = simd_max(lm); threadgroup float sm[8]; uint sg = lid >> 5, lane = lid & 31, nsg = (tgs + 31) >> 5;\n"
         "if (lane == 0) sm[sg] = lm; threadgroup_barrier(mem_flags::mem_threadgroup);\n"
         "float gm = -INFINITY; for (uint i = 0; i < nsg; ++i) gm = metal::max(gm, sm[i]); threadgroup_barrier(mem_flags::mem_threadgroup);\n"
         "float ls = 0.0f, ld = 0.0f;\n"
         "for (uint c = lid; c < D; c += tgs) { float e = metal::exp(2.0f * metal::tanh(0.5f * x[base + c]) - gm); ls += e; ld += e * dy[base + c]; }\n"
         "ls = simd_sum(ls); ld = simd_sum(ld); threadgroup float sm2[8];\n"
         "if (lane == 0) { sm[sg] = ls; sm2[sg] = ld; } threadgroup_barrier(mem_flags::mem_threadgroup);\n"
         "float gs = 0.0f, gd = 0.0f; for (uint i = 0; i < nsg; ++i) { gs += sm[i]; gd += sm2[i]; } float dot = gd / gs;\n"
         "for (uint c = lid; c < D; c += tgs) { float t = metal::tanh(0.5f * x[base + c]); float p = metal::exp(2.0f * t - gm) / gs; dx[base + c] = p * (dy[base + c] - dot) * (1.0f - t * t); }\n", 5524, ((1, 7), (7, 37), (5, 128))),
        ("fv_r_group_rmsnorm4", "rl_train", "metal_vjp_group_rmsnorm4", "fvr_grm4",
         "Compute 4-group RMSNorm on float32 `(M, D)` (`D % 4 == 0`, normalizing each contiguous `D // 4` slice independently with `eps=1e-5`) with custom parallel SIMD Metal forward and `.vjp` backward.",
         lambda x: (x.reshape(x.shape[0], 4, -1) / np.sqrt(np.mean(x.reshape(x.shape[0], 4, -1) ** 2, axis=-1, keepdims=True) + 1e-5)).reshape(x.shape),
         "uint rg = threadgroup_position_in_grid.x, lid = thread_position_in_threadgroup.x, tgs = threads_per_threadgroup.x;\n"
         "uint D = x_shape[1], gd = D >> 2, r = rg >> 2, g = rg & 3, base = r * D + g * gd;\n"
         "float ss = 0.0f; for (uint c = lid; c < gd; c += tgs) { float v = x[base + c]; ss += v * v; }\n"
         "ss = simd_sum(ss); threadgroup float sm[8]; uint sg = lid >> 5, lane = lid & 31, nsg = (tgs + 31) >> 5;\n"
         "if (lane == 0) sm[sg] = ss; threadgroup_barrier(mem_flags::mem_threadgroup);\n"
         "float ts = 0.0f; for (uint i = 0; i < nsg; ++i) ts += sm[i]; float inv = metal::rsqrt(ts / (float)gd + 1e-5f);\n"
         "for (uint c = lid; c < gd; c += tgs) out[base + c] = x[base + c] * inv;\n",
         "uint rg = threadgroup_position_in_grid.x, lid = thread_position_in_threadgroup.x, tgs = threads_per_threadgroup.x;\n"
         "uint D = x_shape[1], gd = D >> 2, r = rg >> 2, g = rg & 3, base = r * D + g * gd;\n"
         "float ss = 0.0f, dg = 0.0f;\n"
         "for (uint c = lid; c < gd; c += tgs) { float v = x[base + c]; ss += v * v; dg += dy[base + c] * v; }\n"
         "ss = simd_sum(ss); dg = simd_sum(dg); threadgroup float s1[8], s2[8]; uint sg = lid >> 5, lane = lid & 31, nsg = (tgs + 31) >> 5;\n"
         "if (lane == 0) { s1[sg] = ss; s2[sg] = dg; } threadgroup_barrier(mem_flags::mem_threadgroup);\n"
         "float ts = 0.0f, td = 0.0f; for (uint i = 0; i < nsg; ++i) { ts += s1[i]; td += s2[i]; }\n"
         "float inv = metal::rsqrt(ts / (float)gd + 1e-5f); float coeff = td * inv * inv * inv / (float)gd;\n"
         "for (uint c = lid; c < gd; c += tgs) dx[base + c] = dy[base + c] * inv - x[base + c] * coeff;\n", 5525, ((1, 16), (5, 48), (4, 128))),
        ("fv_r_l2_scale", "rl_train", "metal_vjp_row_l2_unit_scale", "fvr_l2u",
         "Compute `2.0 * x * rsqrt(sum(x^2, axis=-1) + 1e-4)` (radius-2 hypersphere projection) on float32 `(M, D)` with custom parallel SIMD Metal forward and `.vjp` backward.",
         lambda x: 2.0 * x / np.sqrt(np.sum(x * x, axis=-1, keepdims=True) + 1e-4),
         "uint row = threadgroup_position_in_grid.x, lid = thread_position_in_threadgroup.x, tgs = threads_per_threadgroup.x;\n"
         "uint D = x_shape[1], base = row * D; float ss = 0.0f;\n"
         "for (uint c = lid; c < D; c += tgs) { float v = x[base + c]; ss += v * v; }\n"
         "ss = simd_sum(ss); threadgroup float sm[8]; uint sg = lid >> 5, lane = lid & 31, nsg = (tgs + 31) >> 5;\n"
         "if (lane == 0) sm[sg] = ss; threadgroup_barrier(mem_flags::mem_threadgroup);\n"
         "float ts = 0.0f; for (uint i = 0; i < nsg; ++i) ts += sm[i]; float inv = 2.0f * metal::rsqrt(ts + 1e-4f);\n"
         "for (uint c = lid; c < D; c += tgs) out[base + c] = x[base + c] * inv;\n",
         "uint row = threadgroup_position_in_grid.x, lid = thread_position_in_threadgroup.x, tgs = threads_per_threadgroup.x;\n"
         "uint D = x_shape[1], base = row * D; float ss = 0.0f, dg = 0.0f;\n"
         "for (uint c = lid; c < D; c += tgs) { float v = x[base + c]; ss += v * v; dg += dy[base + c] * v; }\n"
         "ss = simd_sum(ss); dg = simd_sum(dg); threadgroup float s1[8], s2[8]; uint sg = lid >> 5, lane = lid & 31, nsg = (tgs + 31) >> 5;\n"
         "if (lane == 0) { s1[sg] = ss; s2[sg] = dg; } threadgroup_barrier(mem_flags::mem_threadgroup);\n"
         "float ts = 0.0f, td = 0.0f; for (uint i = 0; i < nsg; ++i) { ts += s1[i]; td += s2[i]; }\n"
         "float inv = metal::rsqrt(ts + 1e-4f); float c2 = 2.0f * td * inv * inv * inv;\n"
         "for (uint c = lid; c < D; c += tgs) dx[base + c] = 2.0f * dy[base + c] * inv - x[base + c] * c2;\n", 5526, ((1, 7), (7, 37), (5, 128))),
        ("fv_r_sq_norm_softmax", "rl_train", "metal_vjp_row_sq_prob", "fvr_sqp",
         "Compute row-wise square-normalized probabilities `(x^2 + 0.05) / sum(x^2 + 0.05)` on float32 `(M, D)` with custom parallel SIMD Metal forward and `.vjp` backward.",
         lambda x: (x * x + 0.05) / np.sum(x * x + 0.05, axis=-1, keepdims=True),
         "uint row = threadgroup_position_in_grid.x, lid = thread_position_in_threadgroup.x, tgs = threads_per_threadgroup.x;\n"
         "uint D = x_shape[1], base = row * D; float s = 0.0f;\n"
         "for (uint c = lid; c < D; c += tgs) { float v = x[base + c]; s += v * v + 0.05f; }\n"
         "s = simd_sum(s); threadgroup float sm[8]; uint sg = lid >> 5, lane = lid & 31, nsg = (tgs + 31) >> 5;\n"
         "if (lane == 0) sm[sg] = s; threadgroup_barrier(mem_flags::mem_threadgroup);\n"
         "float ts = 0.0f; for (uint i = 0; i < nsg; ++i) ts += sm[i];\n"
         "for (uint c = lid; c < D; c += tgs) { float v = x[base + c]; out[base + c] = (v * v + 0.05f) / ts; }\n",
         "uint row = threadgroup_position_in_grid.x, lid = thread_position_in_threadgroup.x, tgs = threads_per_threadgroup.x;\n"
         "uint D = x_shape[1], base = row * D; float s = 0.0f, dg = 0.0f;\n"
         "for (uint c = lid; c < D; c += tgs) { float q = x[base + c] * x[base + c] + 0.05f; s += q; dg += dy[base + c] * q; }\n"
         "s = simd_sum(s); dg = simd_sum(dg); threadgroup float s1[8], s2[8]; uint sg = lid >> 5, lane = lid & 31, nsg = (tgs + 31) >> 5;\n"
         "if (lane == 0) { s1[sg] = s; s2[sg] = dg; } threadgroup_barrier(mem_flags::mem_threadgroup);\n"
         "float ts = 0.0f, td = 0.0f; for (uint i = 0; i < nsg; ++i) { ts += s1[i]; td += s2[i]; }\n"
         "float mean_g = td / ts;\n"
         "for (uint c = lid; c < D; c += tgs) dx[base + c] = (2.0f * x[base + c] / ts) * (dy[base + c] - mean_g);\n", 5527, ((1, 7), (7, 37), (5, 128))),
    ]
    for tid, sp, fn, kt, desc, nf, kf, kb, sd, shs in row_2d_specs:
        if tid == "fv_r_group_rmsnorm4":
            # Needs grid=(m * 4 * tg, 1, 1)
            def _mk_g4(seed_v=sd, sh_list=shs, nf_v=nf) -> list[dict[str, Any]]:
                g = rng(seed_v)
                cs = []
                for m, d in sh_list:
                    x = g.standard_normal((m, d)).astype(np.float32) * 0.9
                    xm = mx.array(x)
                    cs.append({
                        "args": (xm,), "expected": mx.array(nf_v(x).astype(np.float32)),
                        "rtol": 1e-3, "atol": 1e-3, "min_parallel_work": m * d, "reduce_dim": d // 4,
                        "grad_check": _fd((xm,), argnums=(0,), eps=2e-3, rtol=2e-2, atol=2e-3, seed=seed_v + m * d),
                    })
                return cs

            ref_g4 = (
                "import mlx.core as mx\n\n"
                f"_KF = mx.fast.metal_kernel(name='{kt}_f', input_names=['x'], output_names=['out'], source='''\n{kf}''')\n"
                f"_KB = mx.fast.metal_kernel(name='{kt}_b', input_names=['x', 'dy'], output_names=['dx'], source='''\n{kb}''')\n\n"
                "@mx.custom_function\n"
                f"def {fn}(x: mx.array) -> mx.array:\n"
                "    xc = mx.contiguous(x); m, d = xc.shape; tg = min(256, max(32, ((d // 4 + 31) // 32) * 32))\n"
                "    return _KF(inputs=[xc], grid=(m * 4 * tg, 1, 1), threadgroup=(tg, 1, 1), output_shapes=[(m, d)], output_dtypes=[mx.float32])[0]\n\n"
                f"@{fn}.vjp\n"
                "def _bwd(primals, cotangents, outputs):\n"
                "    xc, dc = mx.contiguous(primals), mx.contiguous(cotangents); m, d = xc.shape; tg = min(256, max(32, ((d // 4 + 31) // 32) * 32))\n"
                "    return _KB(inputs=[xc, dc], grid=(m * 4 * tg, 1, 1), threadgroup=(tg, 1, 1), output_shapes=[(m, d)], output_dtypes=[mx.float32])[0]\n"
            )
            tasks.append(TaskSpec(
                tid, sp, "metal", "vjp_reduce", fn,
                vjp_prompt(tid, f"{fn}(x: mx.array) -> mx.array", desc),
                _mk_g4, ref_g4, required_attrs=("custom_function", "vjp"),
                require_parallel_reduce=True, require_parallel_reduce_bwd=True,
            ))
        else:
            tasks.append(_row_2d_1arg_task(tid, sp, fn, kt, desc, nf, kf, kb, seed=sd, shapes=shs))

    # E5. Pairwise Row Reductions (2-arg (M, D) -> (M,) or (M, D): sq_dist, cos_sim, l2_dist, row_weighted_sum, row_softmax_bias, row_ce_smooth, row_kl_probs, row_attn_scores)
    def _pair_row_red_task(
        tid: str, split: str, fn_name: str, ktag: str, desc: str,
        np_fwd: Any, kf_body: str, kb_body: str, *, seed: int, out_2d: bool = False, pos_b: bool = False,
    ) -> TaskSpec:
        def _mk() -> list[dict[str, Any]]:
            g = rng(seed)
            cases = []
            for m, d in [(1, 7), (7, 37), (5, 128)]:
                a = g.standard_normal((m, d)).astype(np.float32) * 0.8
                if pos_b:
                    p_raw = g.uniform(0.1, 1.0, size=(m, d)).astype(np.float32)
                    b = p_raw / p_raw.sum(axis=-1, keepdims=True)
                else:
                    b = g.standard_normal((m, d)).astype(np.float32) * 0.8
                y = np_fwd(a, b).astype(np.float32)
                am, bm = mx.array(a), mx.array(b)
                cases.append({
                    "args": (am, bm), "expected": mx.array(y), "rtol": 1e-3, "atol": 1e-3,
                    "min_parallel_work": m * d, "reduce_dim": d,
                    "grad_check": _fd((am, bm), argnums=(0, 1), eps=2e-3, rtol=2e-2, atol=2e-3, seed=seed + m * d),
                })
            return cases

        osh = "(m, d)" if out_2d else "(m,)"
        ref = (
            "import mlx.core as mx\n\n"
            f"_KF = mx.fast.metal_kernel(name='{ktag}_f', input_names=['a', 'b'], output_names=['out'], source='''\n{kf_body}''')\n"
            f"_KB = mx.fast.metal_kernel(name='{ktag}_b', input_names=['a', 'b', 'dy'], output_names=['da', 'db'], source='''\n{kb_body}''')\n\n"
            "@mx.custom_function\n"
            f"def {fn_name}(a: mx.array, b: mx.array) -> mx.array:\n"
            "    ac, bc = mx.contiguous(a), mx.contiguous(b); m, d = ac.shape; tg = min(256, max(32, ((d + 31) // 32) * 32))\n"
            f"    return _KF(inputs=[ac, bc], grid=(m * tg, 1, 1), threadgroup=(tg, 1, 1), output_shapes=[{osh}], output_dtypes=[mx.float32])[0]\n\n"
            f"@{fn_name}.vjp\n"
            "def _bwd(primals, cotangents, outputs):\n"
            "    a, b = primals; ac, bc, dc = mx.contiguous(a), mx.contiguous(b), mx.contiguous(cotangents)\n"
            "    m, d = ac.shape; tg = min(256, max(32, ((d + 31) // 32) * 32))\n"
            "    da, db = _KB(inputs=[ac, bc, dc], grid=(m * tg, 1, 1), threadgroup=(tg, 1, 1), output_shapes=[(m, d), (m, d)], output_dtypes=[mx.float32, mx.float32])\n"
            "    return (da, db)\n"
        )
        return TaskSpec(
            tid, split, "metal", "vjp_reduce", fn_name,
            vjp_prompt(tid, f"{fn_name}(a: mx.array, b: mx.array) -> mx.array", desc),
            _mk, ref, required_attrs=("custom_function", "vjp"),
            require_parallel_reduce=True,
            require_parallel_reduce_bwd=("simd_" in kb_body or "threadgroup_barrier" in kb_body),
        )

    pair_row_specs = [
        ("fv_r_sq_dist", "sft_train", "metal_vjp_row_sq_dist", "fvr_sqd",
         "Compute row-wise squared Euclidean distance `sum((a - b)^2, axis=-1)` on float32 `(M, D)` returning `(M,)` with custom parallel SIMD Metal forward and `.vjp` backward.",
         lambda a, b: np.sum((a - b) ** 2, axis=-1),
         "uint row = threadgroup_position_in_grid.x, lid = thread_position_in_threadgroup.x, tgs = threads_per_threadgroup.x;\n"
         "uint D = a_shape[1], base = row * D; float acc = 0.0f;\n"
         "for (uint c = lid; c < D; c += tgs) { float d = a[base + c] - b[base + c]; acc += d * d; }\n"
         "acc = simd_sum(acc); threadgroup float sm[8]; uint sg = lid >> 5, lane = lid & 31, nsg = (tgs + 31) >> 5;\n"
         "if (lane == 0) sm[sg] = acc; threadgroup_barrier(mem_flags::mem_threadgroup);\n"
         "if (lid == 0) { float t = 0.0f; for (uint i = 0; i < nsg; ++i) t += sm[i]; out[row] = t; }\n",
         "uint row = threadgroup_position_in_grid.x, lid = thread_position_in_threadgroup.x, tgs = threads_per_threadgroup.x;\n"
         "uint D = a_shape[1], base = row * D; float g = 2.0f * dy[row];\n"
         "for (uint c = lid; c < D; c += tgs) { float d = a[base + c] - b[base + c]; da[base + c] = g * d; db[base + c] = -g * d; }\n",
         5530, False, False),
        ("fv_r_l2_dist", "sft_train", "metal_vjp_row_l2_dist", "fvr_l2d",
         "Compute row-wise smooth Euclidean distance `sqrt(sum((a - b)^2, axis=-1) + 1e-4)` on float32 `(M, D)` returning `(M,)` with custom parallel SIMD Metal forward and `.vjp` backward.",
         lambda a, b: np.sqrt(np.sum((a - b) ** 2, axis=-1) + 1e-4),
         "uint row = threadgroup_position_in_grid.x, lid = thread_position_in_threadgroup.x, tgs = threads_per_threadgroup.x;\n"
         "uint D = a_shape[1], base = row * D; float acc = 0.0f;\n"
         "for (uint c = lid; c < D; c += tgs) { float d = a[base + c] - b[base + c]; acc += d * d; }\n"
         "acc = simd_sum(acc); threadgroup float sm[8]; uint sg = lid >> 5, lane = lid & 31, nsg = (tgs + 31) >> 5;\n"
         "if (lane == 0) sm[sg] = acc; threadgroup_barrier(mem_flags::mem_threadgroup);\n"
         "if (lid == 0) { float t = 0.0f; for (uint i = 0; i < nsg; ++i) t += sm[i]; out[row] = metal::sqrt(t + 1e-4f); }\n",
         "uint row = threadgroup_position_in_grid.x, lid = thread_position_in_threadgroup.x, tgs = threads_per_threadgroup.x;\n"
         "uint D = a_shape[1], base = row * D; float acc = 0.0f;\n"
         "for (uint c = lid; c < D; c += tgs) { float d = a[base + c] - b[base + c]; acc += d * d; }\n"
         "acc = simd_sum(acc); threadgroup float sm[8]; uint sg = lid >> 5, lane = lid & 31, nsg = (tgs + 31) >> 5;\n"
         "if (lane == 0) sm[sg] = acc; threadgroup_barrier(mem_flags::mem_threadgroup);\n"
         "float t = 0.0f; for (uint i = 0; i < nsg; ++i) t += sm[i]; float sc = dy[row] * metal::rsqrt(t + 1e-4f);\n"
         "for (uint c = lid; c < D; c += tgs) { float d = a[base + c] - b[base + c]; da[base + c] = sc * d; db[base + c] = -sc * d; }\n",
         5531, False, False),
        ("fv_r_lse_prod", "sft_train", "metal_vjp_row_lse_prod", "fvr_lsp",
         "Compute row-wise log-sum-exp of elementwise product `log(sum(exp(a * b), axis=-1))` on float32 `(M, D)` returning `(M,)` with custom parallel SIMD Metal forward and `.vjp` backward.",
         lambda a, b: (a * b).max(-1) + np.log(np.sum(np.exp((a * b) - (a * b).max(-1, keepdims=True)), axis=-1)),
         "uint row = threadgroup_position_in_grid.x, lid = thread_position_in_threadgroup.x, tgs = threads_per_threadgroup.x;\n"
         "uint D = a_shape[1], base = row * D; float lm = -INFINITY;\n"
         "for (uint c = lid; c < D; c += tgs) lm = metal::max(lm, a[base + c] * b[base + c]);\n"
         "lm = simd_max(lm); threadgroup float sm[8]; uint sg = lid >> 5, lane = lid & 31, nsg = (tgs + 31) >> 5;\n"
         "if (lane == 0) sm[sg] = lm; threadgroup_barrier(mem_flags::mem_threadgroup);\n"
         "float gm = -INFINITY; for (uint i = 0; i < nsg; ++i) gm = metal::max(gm, sm[i]); threadgroup_barrier(mem_flags::mem_threadgroup);\n"
         "float ls = 0.0f; for (uint c = lid; c < D; c += tgs) ls += metal::exp(a[base + c] * b[base + c] - gm);\n"
         "ls = simd_sum(ls); if (lane == 0) sm[sg] = ls; threadgroup_barrier(mem_flags::mem_threadgroup);\n"
         "if (lid == 0) { float gs = 0.0f; for (uint i = 0; i < nsg; ++i) gs += sm[i]; out[row] = gm + metal::log(gs); }\n",
         "uint row = threadgroup_position_in_grid.x, lid = thread_position_in_threadgroup.x, tgs = threads_per_threadgroup.x;\n"
         "uint D = a_shape[1], base = row * D; float lm = -INFINITY;\n"
         "for (uint c = lid; c < D; c += tgs) lm = metal::max(lm, a[base + c] * b[base + c]);\n"
         "lm = simd_max(lm); threadgroup float sm[8]; uint sg = lid >> 5, lane = lid & 31, nsg = (tgs + 31) >> 5;\n"
         "if (lane == 0) sm[sg] = lm; threadgroup_barrier(mem_flags::mem_threadgroup);\n"
         "float gm = -INFINITY; for (uint i = 0; i < nsg; ++i) gm = metal::max(gm, sm[i]); threadgroup_barrier(mem_flags::mem_threadgroup);\n"
         "float ls = 0.0f; for (uint c = lid; c < D; c += tgs) ls += metal::exp(a[base + c] * b[base + c] - gm);\n"
         "ls = simd_sum(ls); if (lane == 0) sm[sg] = ls; threadgroup_barrier(mem_flags::mem_threadgroup);\n"
         "float gs = 0.0f; for (uint i = 0; i < nsg; ++i) gs += sm[i]; float g = dy[row];\n"
         "for (uint c = lid; c < D; c += tgs) { float va = a[base + c], vb = b[base + c]; float p = metal::exp(va * vb - gm) / gs; da[base + c] = g * p * vb; db[base + c] = g * p * va; }\n",
         5532, False, False),
        ("fv_r_gated_softmax", "sft_train", "metal_vjp_row_gated_softmax", "fvr_gsm",
         "Compute row-wise gated softmax `softmax(a, axis=-1) * sigmoid(b)` on float32 `(M, D)` returning `(M, D)` with custom parallel SIMD Metal forward and `.vjp` backward.",
         lambda a, b: _np_sm(a) * (1.0 / (1.0 + np.exp(-b))),
         "uint row = threadgroup_position_in_grid.x, lid = thread_position_in_threadgroup.x, tgs = threads_per_threadgroup.x;\n"
         "uint D = a_shape[1], base = row * D; float lm = -INFINITY;\n"
         "for (uint c = lid; c < D; c += tgs) lm = metal::max(lm, a[base + c]);\n"
         "lm = simd_max(lm); threadgroup float sm[8]; uint sg = lid >> 5, lane = lid & 31, nsg = (tgs + 31) >> 5;\n"
         "if (lane == 0) sm[sg] = lm; threadgroup_barrier(mem_flags::mem_threadgroup);\n"
         "float gm = -INFINITY; for (uint i = 0; i < nsg; ++i) gm = metal::max(gm, sm[i]); threadgroup_barrier(mem_flags::mem_threadgroup);\n"
         "float ls = 0.0f; for (uint c = lid; c < D; c += tgs) ls += metal::exp(a[base + c] - gm);\n"
         "ls = simd_sum(ls); if (lane == 0) sm[sg] = ls; threadgroup_barrier(mem_flags::mem_threadgroup);\n"
         "float gs = 0.0f; for (uint i = 0; i < nsg; ++i) gs += sm[i];\n"
         "for (uint c = lid; c < D; c += tgs) { float p = metal::exp(a[base + c] - gm) / gs; float s = 1.0f / (1.0f + metal::exp(-b[base + c])); out[base + c] = p * s; }\n",
         "uint row = threadgroup_position_in_grid.x, lid = thread_position_in_threadgroup.x, tgs = threads_per_threadgroup.x;\n"
         "uint D = a_shape[1], base = row * D; float lm = -INFINITY;\n"
         "for (uint c = lid; c < D; c += tgs) lm = metal::max(lm, a[base + c]);\n"
         "lm = simd_max(lm); threadgroup float sm[8]; uint sg = lid >> 5, lane = lid & 31, nsg = (tgs + 31) >> 5;\n"
         "if (lane == 0) sm[sg] = lm; threadgroup_barrier(mem_flags::mem_threadgroup);\n"
         "float gm = -INFINITY; for (uint i = 0; i < nsg; ++i) gm = metal::max(gm, sm[i]); threadgroup_barrier(mem_flags::mem_threadgroup);\n"
         "float ls = 0.0f, ld = 0.0f;\n"
         "for (uint c = lid; c < D; c += tgs) { float e = metal::exp(a[base + c] - gm); float s = 1.0f / (1.0f + metal::exp(-b[base + c])); ls += e; ld += e * dy[base + c] * s; }\n"
         "ls = simd_sum(ls); ld = simd_sum(ld); threadgroup float sm2[8];\n"
         "if (lane == 0) { sm[sg] = ls; sm2[sg] = ld; } threadgroup_barrier(mem_flags::mem_threadgroup);\n"
         "float gs = 0.0f, gd = 0.0f; for (uint i = 0; i < nsg; ++i) { gs += sm[i]; gd += sm2[i]; } float dot = gd / gs;\n"
         "for (uint c = lid; c < D; c += tgs) { float p = metal::exp(a[base + c] - gm) / gs; float s = 1.0f / (1.0f + metal::exp(-b[base + c])); da[base + c] = p * (dy[base + c] * s - dot); db[base + c] = dy[base + c] * p * s * (1.0f - s); }\n",
         5533, True, False),
        ("fv_r_sm_weighted_sum", "rl_train", "metal_vjp_row_softmax_dot", "fvr_smd",
         "Compute row-wise attention-weighted sum `sum(softmax(a, axis=-1) * b, axis=-1)` on float32 `(M, D)` returning `(M,)` with custom parallel SIMD Metal forward and `.vjp` backward.",
         lambda a, b: np.sum(_np_sm(a) * b, axis=-1),
         "uint row = threadgroup_position_in_grid.x, lid = thread_position_in_threadgroup.x, tgs = threads_per_threadgroup.x;\n"
         "uint D = a_shape[1], base = row * D; float lm = -INFINITY;\n"
         "for (uint c = lid; c < D; c += tgs) lm = metal::max(lm, a[base + c]);\n"
         "lm = simd_max(lm); threadgroup float sm[8]; uint sg = lid >> 5, lane = lid & 31, nsg = (tgs + 31) >> 5;\n"
         "if (lane == 0) sm[sg] = lm; threadgroup_barrier(mem_flags::mem_threadgroup);\n"
         "float gm = -INFINITY; for (uint i = 0; i < nsg; ++i) gm = metal::max(gm, sm[i]); threadgroup_barrier(mem_flags::mem_threadgroup);\n"
         "float ls = 0.0f, lb = 0.0f;\n"
         "for (uint c = lid; c < D; c += tgs) { float e = metal::exp(a[base + c] - gm); ls += e; lb += e * b[base + c]; }\n"
         "ls = simd_sum(ls); lb = simd_sum(lb); threadgroup float sm2[8];\n"
         "if (lane == 0) { sm[sg] = ls; sm2[sg] = lb; } threadgroup_barrier(mem_flags::mem_threadgroup);\n"
         "if (lid == 0) { float t1 = 0.0f, t2 = 0.0f; for (uint i = 0; i < nsg; ++i) { t1 += sm[i]; t2 += sm2[i]; } out[row] = t2 / t1; }\n",
         "uint row = threadgroup_position_in_grid.x, lid = thread_position_in_threadgroup.x, tgs = threads_per_threadgroup.x;\n"
         "uint D = a_shape[1], base = row * D; float lm = -INFINITY;\n"
         "for (uint c = lid; c < D; c += tgs) lm = metal::max(lm, a[base + c]);\n"
         "lm = simd_max(lm); threadgroup float sm[8]; uint sg = lid >> 5, lane = lid & 31, nsg = (tgs + 31) >> 5;\n"
         "if (lane == 0) sm[sg] = lm; threadgroup_barrier(mem_flags::mem_threadgroup);\n"
         "float gm = -INFINITY; for (uint i = 0; i < nsg; ++i) gm = metal::max(gm, sm[i]); threadgroup_barrier(mem_flags::mem_threadgroup);\n"
         "float ls = 0.0f, lb = 0.0f;\n"
         "for (uint c = lid; c < D; c += tgs) { float e = metal::exp(a[base + c] - gm); ls += e; lb += e * b[base + c]; }\n"
         "ls = simd_sum(ls); lb = simd_sum(lb); threadgroup float sm2[8];\n"
         "if (lane == 0) { sm[sg] = ls; sm2[sg] = lb; } threadgroup_barrier(mem_flags::mem_threadgroup);\n"
         "float t1 = 0.0f, t2 = 0.0f; for (uint i = 0; i < nsg; ++i) { t1 += sm[i]; t2 += sm2[i]; } float y = t2 / t1, g = dy[row];\n"
         "for (uint c = lid; c < D; c += tgs) { float p = metal::exp(a[base + c] - gm) / t1; da[base + c] = g * p * (b[base + c] - y); db[base + c] = g * p; }\n",
         5534, False, False),
        ("fv_r_kl_from_probs", "rl_train", "metal_vjp_row_kl_logits_target", "fvr_klt",
         "Compute row-wise smoothed KL divergence `sum(b * (log(b + 0.05) - log_softmax(a)), axis=-1)` for logits `a` and target probability rows `b` (`(M, D)`) returning `(M,)` with custom parallel SIMD Metal forward and `.vjp` backward.",
         lambda a, b: np.sum(b * (np.log(b + 0.05) - (a - (a.max(-1, keepdims=True) + np.log(np.sum(np.exp(a - a.max(-1, keepdims=True)), axis=-1, keepdims=True))))), axis=-1),
         "uint row = threadgroup_position_in_grid.x, lid = thread_position_in_threadgroup.x, tgs = threads_per_threadgroup.x;\n"
         "uint D = a_shape[1], base = row * D; float lm = -INFINITY;\n"
         "for (uint c = lid; c < D; c += tgs) lm = metal::max(lm, a[base + c]);\n"
         "lm = simd_max(lm); threadgroup float sm[8]; uint sg = lid >> 5, lane = lid & 31, nsg = (tgs + 31) >> 5;\n"
         "if (lane == 0) sm[sg] = lm; threadgroup_barrier(mem_flags::mem_threadgroup);\n"
         "float gm = -INFINITY; for (uint i = 0; i < nsg; ++i) gm = metal::max(gm, sm[i]); threadgroup_barrier(mem_flags::mem_threadgroup);\n"
         "float ls = 0.0f; for (uint c = lid; c < D; c += tgs) ls += metal::exp(a[base + c] - gm);\n"
         "ls = simd_sum(ls); if (lane == 0) sm[sg] = ls; threadgroup_barrier(mem_flags::mem_threadgroup);\n"
         "float gs = 0.0f; for (uint i = 0; i < nsg; ++i) gs += sm[i]; float lse = gm + metal::log(gs);\n"
         "threadgroup_barrier(mem_flags::mem_threadgroup);\n"
         "float kl = 0.0f; for (uint c = lid; c < D; c += tgs) { float q = b[base + c]; kl += q * (metal::log(q + 0.05f) - (a[base + c] - lse)); }\n"
         "kl = simd_sum(kl); if (lane == 0) sm[sg] = kl; threadgroup_barrier(mem_flags::mem_threadgroup);\n"
         "if (lid == 0) { float t = 0.0f; for (uint i = 0; i < nsg; ++i) t += sm[i]; out[row] = t; }\n",
         "uint row = threadgroup_position_in_grid.x, lid = thread_position_in_threadgroup.x, tgs = threads_per_threadgroup.x;\n"
         "uint D = a_shape[1], base = row * D; float lm = -INFINITY;\n"
         "for (uint c = lid; c < D; c += tgs) lm = metal::max(lm, a[base + c]);\n"
         "lm = simd_max(lm); threadgroup float sm[8]; uint sg = lid >> 5, lane = lid & 31, nsg = (tgs + 31) >> 5;\n"
         "if (lane == 0) sm[sg] = lm; threadgroup_barrier(mem_flags::mem_threadgroup);\n"
         "float gm = -INFINITY; for (uint i = 0; i < nsg; ++i) gm = metal::max(gm, sm[i]); threadgroup_barrier(mem_flags::mem_threadgroup);\n"
         "float ls = 0.0f, sb = 0.0f; for (uint c = lid; c < D; c += tgs) { ls += metal::exp(a[base + c] - gm); sb += b[base + c]; }\n"
         "ls = simd_sum(ls); sb = simd_sum(sb); threadgroup float sm2[8];\n"
         "if (lane == 0) { sm[sg] = ls; sm2[sg] = sb; } threadgroup_barrier(mem_flags::mem_threadgroup);\n"
         "float gs = 0.0f, gb = 0.0f; for (uint i = 0; i < nsg; ++i) { gs += sm[i]; gb += sm2[i]; }\n"
         "float lse = gm + metal::log(gs), g = dy[row];\n"
         "for (uint c = lid; c < D; c += tgs) {\n"
         "    float p = metal::exp(a[base + c] - gm) / gs, q = b[base + c];\n"
         "    da[base + c] = g * (gb * p - q);\n"
         "    db[base + c] = g * (metal::log(q + 0.05f) + q / (q + 0.05f) - (a[base + c] - lse));\n"
         "}\n",
         5535, False, True),
        ("fv_r_sym_dot_norm", "rl_train", "metal_vjp_row_bilinear_silu", "fvr_bls",
         "Compute row-wise `sum(silu(a) * b, axis=-1)` on float32 `(M, D)` returning `(M,)` with custom parallel SIMD Metal forward and `.vjp` backward.",
         lambda a, b: np.sum((a / (1.0 + np.exp(-a))) * b, axis=-1),
         "uint row = threadgroup_position_in_grid.x, lid = thread_position_in_threadgroup.x, tgs = threads_per_threadgroup.x;\n"
         "uint D = a_shape[1], base = row * D; float acc = 0.0f;\n"
         "for (uint c = lid; c < D; c += tgs) { float va = a[base + c]; acc += (va / (1.0f + metal::exp(-va))) * b[base + c]; }\n"
         "acc = simd_sum(acc); threadgroup float sm[8]; uint sg = lid >> 5, lane = lid & 31, nsg = (tgs + 31) >> 5;\n"
         "if (lane == 0) sm[sg] = acc; threadgroup_barrier(mem_flags::mem_threadgroup);\n"
         "if (lid == 0) { float t = 0.0f; for (uint i = 0; i < nsg; ++i) t += sm[i]; out[row] = t; }\n",
         "uint row = threadgroup_position_in_grid.x, lid = thread_position_in_threadgroup.x, tgs = threads_per_threadgroup.x;\n"
         "uint D = a_shape[1], base = row * D; float g = dy[row];\n"
         "for (uint c = lid; c < D; c += tgs) { float va = a[base + c], s = 1.0f / (1.0f + metal::exp(-va)); da[base + c] = g * b[base + c] * s * (1.0f + va * (1.0f - s)); db[base + c] = g * va * s; }\n",
         5536, False, False),
        ("fv_r_row_bhatt", "rl_train", "metal_vjp_row_hellinger_sq", "fvr_hlg",
         "Compute row-wise squared Hellinger distance `sum((sqrt(p) - sqrt(q))^2, axis=-1)` between softmax rows `p = softmax(a)`, `q = softmax(b)` on float32 `(M, D)` returning `(M,)` with custom parallel SIMD Metal forward and `.vjp` backward.",
         lambda a, b: np.sum((np.sqrt(_np_sm(a)) - np.sqrt(_np_sm(b))) ** 2, axis=-1),
         "uint row = threadgroup_position_in_grid.x, lid = thread_position_in_threadgroup.x, tgs = threads_per_threadgroup.x;\n"
         "uint D = a_shape[1], base = row * D; float ma = -INFINITY, mb = -INFINITY;\n"
         "for (uint c = lid; c < D; c += tgs) { ma = metal::max(ma, a[base + c]); mb = metal::max(mb, b[base + c]); }\n"
         "ma = simd_max(ma); mb = simd_max(mb); threadgroup float s1[8], s2[8]; uint sg = lid >> 5, lane = lid & 31, nsg = (tgs + 31) >> 5;\n"
         "if (lane == 0) { s1[sg] = ma; s2[sg] = mb; } threadgroup_barrier(mem_flags::mem_threadgroup);\n"
         "float gma = -INFINITY, gmb = -INFINITY; for (uint i = 0; i < nsg; ++i) { gma = metal::max(gma, s1[i]); gmb = metal::max(gmb, s2[i]); }\n"
         "threadgroup_barrier(mem_flags::mem_threadgroup);\n"
         "float sa = 0.0f, sb = 0.0f, bc = 0.0f;\n"
         "for (uint c = lid; c < D; c += tgs) { float ea = metal::exp(a[base + c] - gma), eb = metal::exp(b[base + c] - gmb); sa += ea; sb += eb; bc += metal::sqrt(ea * eb); }\n"
         "sa = simd_sum(sa); sb = simd_sum(sb); bc = simd_sum(bc); threadgroup float s3[8];\n"
         "if (lane == 0) { s1[sg] = sa; s2[sg] = sb; s3[sg] = bc; } threadgroup_barrier(mem_flags::mem_threadgroup);\n"
         "if (lid == 0) { float ta = 0.0f, tb = 0.0f, tc = 0.0f; for (uint i = 0; i < nsg; ++i) { ta += s1[i]; tb += s2[i]; tc += s3[i]; } out[row] = 2.0f - 2.0f * tc * metal::rsqrt(ta * tb); }\n",
         "uint row = threadgroup_position_in_grid.x, lid = thread_position_in_threadgroup.x, tgs = threads_per_threadgroup.x;\n"
         "uint D = a_shape[1], base = row * D; float ma = -INFINITY, mb = -INFINITY;\n"
         "for (uint c = lid; c < D; c += tgs) { ma = metal::max(ma, a[base + c]); mb = metal::max(mb, b[base + c]); }\n"
         "ma = simd_max(ma); mb = simd_max(mb); threadgroup float s1[8], s2[8]; uint sg = lid >> 5, lane = lid & 31, nsg = (tgs + 31) >> 5;\n"
         "if (lane == 0) { s1[sg] = ma; s2[sg] = mb; } threadgroup_barrier(mem_flags::mem_threadgroup);\n"
         "float gma = -INFINITY, gmb = -INFINITY; for (uint i = 0; i < nsg; ++i) { gma = metal::max(gma, s1[i]); gmb = metal::max(gmb, s2[i]); }\n"
         "threadgroup_barrier(mem_flags::mem_threadgroup);\n"
         "float sa = 0.0f, sb = 0.0f, bc = 0.0f;\n"
         "for (uint c = lid; c < D; c += tgs) { float ea = metal::exp(a[base + c] - gma), eb = metal::exp(b[base + c] - gmb); sa += ea; sb += eb; bc += metal::sqrt(ea * eb); }\n"
         "sa = simd_sum(sa); sb = simd_sum(sb); bc = simd_sum(bc); threadgroup float s3[8];\n"
         "if (lane == 0) { s1[sg] = sa; s2[sg] = sb; s3[sg] = bc; } threadgroup_barrier(mem_flags::mem_threadgroup);\n"
         "float ta = 0.0f, tb = 0.0f, tc = 0.0f; for (uint i = 0; i < nsg; ++i) { ta += s1[i]; tb += s2[i]; tc += s3[i]; }\n"
         "float bhatt = tc * metal::rsqrt(ta * tb), g = dy[row];\n"
         "for (uint c = lid; c < D; c += tgs) {\n"
         "    float pa = metal::exp(a[base + c] - gma) / ta, pb = metal::exp(b[base + c] - gmb) / tb;\n"
         "    float spq = metal::sqrt(pa * pb);\n"
         "    da[base + c] = g * (bhatt * pa - spq);\n"
         "    db[base + c] = g * (bhatt * pb - spq);\n"
         "}\n",
         5537, False, False),
    ]
    for tid, sp, fn, kt, desc, nf, kf, kb, sd, o2d, pb in pair_row_specs:
        tasks.append(_pair_row_red_task(tid, sp, fn, kt, desc, nf, kf, kb, seed=sd, out_2d=o2d, pos_b=pb))

    # E6. Full-gradient LayerNorm (dx, dw, db) + RMSNorm+bias (dx, dw, db) + Causal/Window Softmax (10 tasks: 4 sft_train + 6 rl_train)
    def _ln_full_task(tid: str, split: str, fn_name: str, ktag: str, *, with_bias: bool, seed: int) -> TaskSpec:
        def _mk() -> list[dict[str, Any]]:
            g = rng(seed)
            cases = []
            for m, d in [(1, 7), (7, 37), (5, 128)]:
                x = g.standard_normal((m, d)).astype(np.float32)
                w = g.uniform(0.5, 1.5, size=(d,)).astype(np.float32)
                mu = x.mean(-1, keepdims=True)
                xn = (x - mu) / np.sqrt(x.var(-1, keepdims=True) + 1e-5)
                if with_bias:
                    b = g.standard_normal((d,)).astype(np.float32) * 0.3
                    y = xn * w[None, :] + b[None, :]
                    args = (mx.array(x), mx.array(w), mx.array(b))
                    argnums = (0, 1, 2)
                else:
                    y = xn * w[None, :]
                    args = (mx.array(x), mx.array(w))
                    argnums = (0, 1)
                cases.append({
                    "args": args, "expected": mx.array(y.astype(np.float32)),
                    "rtol": 1e-3, "atol": 1e-3, "min_parallel_work": m * d, "reduce_dim": d,
                    "grad_check": _fd(args, argnums=argnums, eps=2e-3, rtol=2e-2, atol=2e-3, seed=seed + m * d),
                })
            return cases

        if with_bias:
            sig = f"{fn_name}(x: mx.array, weight: mx.array, bias: mx.array) -> mx.array"
            desc = "Compute full LayerNorm `((x - mean) * rsqrt(var + 1e-5)) * weight + bias` on float32 `(M, D)` with exact `(dx, dweight, dbias)` in `.vjp` via parallel SIMD Metal kernels."
            ref = (
                "import mlx.core as mx\n\n"
                f"_KF = mx.fast.metal_kernel(name='{ktag}_f', input_names=['x', 'w', 'b'], output_names=['out'], source='''\n"
                "uint row = threadgroup_position_in_grid.x, lid = thread_position_in_threadgroup.x, tgs = threads_per_threadgroup.x;\n"
                "uint D = x_shape[1], base = row * D; float s1 = 0.0f, s2 = 0.0f;\n"
                "for (uint c = lid; c < D; c += tgs) { float v = x[base + c]; s1 += v; s2 += v * v; }\n"
                "s1 = simd_sum(s1); s2 = simd_sum(s2); threadgroup float m1[8], m2[8]; uint sg = lid >> 5, lane = lid & 31, nsg = (tgs + 31) >> 5;\n"
                "if (lane == 0) { m1[sg] = s1; m2[sg] = s2; } threadgroup_barrier(mem_flags::mem_threadgroup);\n"
                "float t1 = 0.0f, t2 = 0.0f; for (uint i = 0; i < nsg; ++i) { t1 += m1[i]; t2 += m2[i]; }\n"
                "float mu = t1 / (float)D, inv = metal::rsqrt(metal::max(0.0f, t2 / (float)D - mu * mu) + 1e-5f);\n"
                "for (uint c = lid; c < D; c += tgs) out[base + c] = (x[base + c] - mu) * inv * w[c] + b[c];\n"
                "''')\n"
                f"_KBX = mx.fast.metal_kernel(name='{ktag}_bx', input_names=['x', 'w', 'dy'], output_names=['dx'], source='''\n"
                "uint row = threadgroup_position_in_grid.x, lid = thread_position_in_threadgroup.x, tgs = threads_per_threadgroup.x;\n"
                "uint D = x_shape[1], base = row * D; float s1 = 0.0f, s2 = 0.0f;\n"
                "for (uint c = lid; c < D; c += tgs) { float v = x[base + c]; s1 += v; s2 += v * v; }\n"
                "s1 = simd_sum(s1); s2 = simd_sum(s2); threadgroup float m1[8], m2[8]; uint sg = lid >> 5, lane = lid & 31, nsg = (tgs + 31) >> 5;\n"
                "if (lane == 0) { m1[sg] = s1; m2[sg] = s2; } threadgroup_barrier(mem_flags::mem_threadgroup);\n"
                "float t1 = 0.0f, t2 = 0.0f; for (uint i = 0; i < nsg; ++i) { t1 += m1[i]; t2 += m2[i]; }\n"
                "float mu = t1 / (float)D, inv = metal::rsqrt(metal::max(0.0f, t2 / (float)D - mu * mu) + 1e-5f);\n"
                "threadgroup_barrier(mem_flags::mem_threadgroup);\n"
                "float d1 = 0.0f, d2 = 0.0f;\n"
                "for (uint c = lid; c < D; c += tgs) { float xn = (x[base + c] - mu) * inv; float gy = dy[base + c] * w[c]; d1 += gy; d2 += gy * xn; }\n"
                "d1 = simd_sum(d1); d2 = simd_sum(d2); if (lane == 0) { m1[sg] = d1; m2[sg] = d2; } threadgroup_barrier(mem_flags::mem_threadgroup);\n"
                "float a1 = 0.0f, a2 = 0.0f; for (uint i = 0; i < nsg; ++i) { a1 += m1[i]; a2 += m2[i]; } a1 /= (float)D; a2 /= (float)D;\n"
                "for (uint c = lid; c < D; c += tgs) { float xn = (x[base + c] - mu) * inv; dx[base + c] = inv * (dy[base + c] * w[c] - a1 - xn * a2); }\n"
                "''')\n"
                f"_KBW = mx.fast.metal_kernel(name='{ktag}_bw', input_names=['x', 'dy'], output_names=['dw', 'db'], source='''\n"
                "uint col = thread_position_in_grid.x; uint M = x_shape[0], D = x_shape[1]; if (col >= D) return;\n"
                "float aw = 0.0f, ab = 0.0f;\n"
                "for (uint r = 0; r < M; ++r) {\n"
                "    uint base = r * D; float s1 = 0.0f, s2 = 0.0f;\n"
                "    for (uint c = 0; c < D; ++c) { float v = x[base + c]; s1 += v; s2 += v * v; }\n"
                "    float mu = s1 / (float)D, inv = metal::rsqrt(metal::max(0.0f, s2 / (float)D - mu * mu) + 1e-5f);\n"
                "    float g = dy[base + col]; aw += g * (x[base + col] - mu) * inv; ab += g;\n"
                "}\n"
                "dw[col] = aw; db[col] = ab;\n"
                "''')\n\n"
                "@mx.custom_function\n"
                f"def {sig}:\n"
                "    xc, wc, bc = mx.contiguous(x), mx.contiguous(weight), mx.contiguous(bias); m, d = xc.shape\n"
                "    tg = min(256, max(32, ((d + 31) // 32) * 32))\n"
                "    return _KF(inputs=[xc, wc, bc], grid=(m * tg, 1, 1), threadgroup=(tg, 1, 1), output_shapes=[(m, d)], output_dtypes=[mx.float32])[0]\n\n"
                f"@{fn_name}.vjp\n"
                "def _bwd(primals, cotangents, outputs):\n"
                "    x, w, _b = primals; xc, wc, dc = mx.contiguous(x), mx.contiguous(w), mx.contiguous(cotangents); m, d = xc.shape\n"
                "    tg = min(256, max(32, ((d + 31) // 32) * 32))\n"
                "    dx = _KBX(inputs=[xc, wc, dc], grid=(m * tg, 1, 1), threadgroup=(tg, 1, 1), output_shapes=[(m, d)], output_dtypes=[mx.float32])[0]\n"
                "    tgw = min(256, max(1, d)); dw, db = _KBW(inputs=[xc, dc], grid=(((d + tgw - 1) // tgw) * tgw, 1, 1), threadgroup=(tgw, 1, 1), output_shapes=[(d,), (d,)], output_dtypes=[mx.float32, mx.float32])\n"
                "    return (dx, dw, db)\n"
            )
        else:
            sig = f"{fn_name}(x: mx.array, weight: mx.array) -> mx.array"
            desc = "Compute weight-only LayerNorm `((x - mean) * rsqrt(var + 1e-5)) * weight` on float32 `(M, D)` with exact `(dx, dweight)` in `.vjp` via parallel SIMD Metal kernels."
            ref = (
                "import mlx.core as mx\n\n"
                f"_KF = mx.fast.metal_kernel(name='{ktag}_f', input_names=['x', 'w'], output_names=['out'], source='''\n"
                "uint row = threadgroup_position_in_grid.x, lid = thread_position_in_threadgroup.x, tgs = threads_per_threadgroup.x;\n"
                "uint D = x_shape[1], base = row * D; float s1 = 0.0f, s2 = 0.0f;\n"
                "for (uint c = lid; c < D; c += tgs) { float v = x[base + c]; s1 += v; s2 += v * v; }\n"
                "s1 = simd_sum(s1); s2 = simd_sum(s2); threadgroup float m1[8], m2[8]; uint sg = lid >> 5, lane = lid & 31, nsg = (tgs + 31) >> 5;\n"
                "if (lane == 0) { m1[sg] = s1; m2[sg] = s2; } threadgroup_barrier(mem_flags::mem_threadgroup);\n"
                "float t1 = 0.0f, t2 = 0.0f; for (uint i = 0; i < nsg; ++i) { t1 += m1[i]; t2 += m2[i]; }\n"
                "float mu = t1 / (float)D, inv = metal::rsqrt(metal::max(0.0f, t2 / (float)D - mu * mu) + 1e-5f);\n"
                "for (uint c = lid; c < D; c += tgs) out[base + c] = (x[base + c] - mu) * inv * w[c];\n"
                "''')\n"
                f"_KBX = mx.fast.metal_kernel(name='{ktag}_bx', input_names=['x', 'w', 'dy'], output_names=['dx'], source='''\n"
                "uint row = threadgroup_position_in_grid.x, lid = thread_position_in_threadgroup.x, tgs = threads_per_threadgroup.x;\n"
                "uint D = x_shape[1], base = row * D; float s1 = 0.0f, s2 = 0.0f;\n"
                "for (uint c = lid; c < D; c += tgs) { float v = x[base + c]; s1 += v; s2 += v * v; }\n"
                "s1 = simd_sum(s1); s2 = simd_sum(s2); threadgroup float m1[8], m2[8]; uint sg = lid >> 5, lane = lid & 31, nsg = (tgs + 31) >> 5;\n"
                "if (lane == 0) { m1[sg] = s1; m2[sg] = s2; } threadgroup_barrier(mem_flags::mem_threadgroup);\n"
                "float t1 = 0.0f, t2 = 0.0f; for (uint i = 0; i < nsg; ++i) { t1 += m1[i]; t2 += m2[i]; }\n"
                "float mu = t1 / (float)D, inv = metal::rsqrt(metal::max(0.0f, t2 / (float)D - mu * mu) + 1e-5f);\n"
                "threadgroup_barrier(mem_flags::mem_threadgroup);\n"
                "float d1 = 0.0f, d2 = 0.0f;\n"
                "for (uint c = lid; c < D; c += tgs) { float xn = (x[base + c] - mu) * inv; float gy = dy[base + c] * w[c]; d1 += gy; d2 += gy * xn; }\n"
                "d1 = simd_sum(d1); d2 = simd_sum(d2); if (lane == 0) { m1[sg] = d1; m2[sg] = d2; } threadgroup_barrier(mem_flags::mem_threadgroup);\n"
                "float a1 = 0.0f, a2 = 0.0f; for (uint i = 0; i < nsg; ++i) { a1 += m1[i]; a2 += m2[i]; } a1 /= (float)D; a2 /= (float)D;\n"
                "for (uint c = lid; c < D; c += tgs) { float xn = (x[base + c] - mu) * inv; dx[base + c] = inv * (dy[base + c] * w[c] - a1 - xn * a2); }\n"
                "''')\n"
                f"_KBW = mx.fast.metal_kernel(name='{ktag}_bw', input_names=['x', 'dy'], output_names=['dw'], source='''\n"
                "uint col = thread_position_in_grid.x; uint M = x_shape[0], D = x_shape[1]; if (col >= D) return;\n"
                "float aw = 0.0f;\n"
                "for (uint r = 0; r < M; ++r) {\n"
                "    uint base = r * D; float s1 = 0.0f, s2 = 0.0f;\n"
                "    for (uint c = 0; c < D; ++c) { float v = x[base + c]; s1 += v; s2 += v * v; }\n"
                "    float mu = s1 / (float)D, inv = metal::rsqrt(metal::max(0.0f, s2 / (float)D - mu * mu) + 1e-5f);\n"
                "    aw += dy[base + col] * (x[base + col] - mu) * inv;\n"
                "}\n"
                "dw[col] = aw;\n"
                "''')\n\n"
                "@mx.custom_function\n"
                f"def {sig}:\n"
                "    xc, wc = mx.contiguous(x), mx.contiguous(weight); m, d = xc.shape\n"
                "    tg = min(256, max(32, ((d + 31) // 32) * 32))\n"
                "    return _KF(inputs=[xc, wc], grid=(m * tg, 1, 1), threadgroup=(tg, 1, 1), output_shapes=[(m, d)], output_dtypes=[mx.float32])[0]\n\n"
                f"@{fn_name}.vjp\n"
                "def _bwd(primals, cotangents, outputs):\n"
                "    x, w = primals; xc, wc, dc = mx.contiguous(x), mx.contiguous(w), mx.contiguous(cotangents); m, d = xc.shape\n"
                "    tg = min(256, max(32, ((d + 31) // 32) * 32))\n"
                "    dx = _KBX(inputs=[xc, wc, dc], grid=(m * tg, 1, 1), threadgroup=(tg, 1, 1), output_shapes=[(m, d)], output_dtypes=[mx.float32])[0]\n"
                "    tgw = min(256, max(1, d)); dw = _KBW(inputs=[xc, dc], grid=(((d + tgw - 1) // tgw) * tgw, 1, 1), threadgroup=(tgw, 1, 1), output_shapes=[(d,)], output_dtypes=[mx.float32])[0]\n"
                "    return (dx, dw)\n"
            )
        return TaskSpec(
            tid, split, "metal", "vjp_reduce", fn_name,
            vjp_prompt(tid, sig, desc),
            _mk, ref, required_attrs=("custom_function", "vjp"),
            require_parallel_reduce=True, require_parallel_reduce_bwd=True,
        )

    def _lp4_norm_xw(tid: str, split: str, fn_name: str, ktag: str, seed: int) -> TaskSpec:
        def _mk() -> list[dict[str, Any]]:
            g = rng(seed)
            cases = []
            for m, d in [(1, 7), (7, 37), (5, 128)]:
                x = g.standard_normal((m, d)).astype(np.float32) * 0.8
                w = g.uniform(0.5, 1.5, size=(d,)).astype(np.float32)
                s4 = np.mean(x ** 4, axis=-1, keepdims=True) + 1e-4
                y = (x * (s4 ** -0.25)) * w[None, :]
                args = (mx.array(x), mx.array(w))
                cases.append({
                    "args": args, "expected": mx.array(y.astype(np.float32)),
                    "rtol": 1e-3, "atol": 1e-3, "min_parallel_work": m * d, "reduce_dim": d,
                    "grad_check": _fd(args, argnums=(0, 1), eps=2e-3, rtol=2e-2, atol=2e-3, seed=seed + m * d),
                })
            return cases

        ref = (
            "import mlx.core as mx\n\n"
            f"_KF = mx.fast.metal_kernel(name='{ktag}_f', input_names=['x', 'w'], output_names=['out'], source='''\n"
            "uint row = threadgroup_position_in_grid.x, lid = thread_position_in_threadgroup.x, tgs = threads_per_threadgroup.x;\n"
            "uint D = x_shape[1], base = row * D; float acc = 0.0f;\n"
            "for (uint c = lid; c < D; c += tgs) { float v = x[base + c]; float v2 = v * v; acc += v2 * v2; }\n"
            "acc = simd_sum(acc); threadgroup float sm[8]; uint sg = lid >> 5, lane = lid & 31, nsg = (tgs + 31) >> 5;\n"
            "if (lane == 0) sm[sg] = acc; threadgroup_barrier(mem_flags::mem_threadgroup);\n"
            "float tot = 0.0f; for (uint i = 0; i < nsg; ++i) tot += sm[i];\n"
            "float inv = metal::rsqrt(metal::sqrt(tot / (float)D + 1e-4f));\n"
            "for (uint c = lid; c < D; c += tgs) out[base + c] = x[base + c] * inv * w[c];\n"
            "''')\n"
            f"_KBX = mx.fast.metal_kernel(name='{ktag}_bx', input_names=['x', 'w', 'dy'], output_names=['dx'], source='''\n"
            "uint row = threadgroup_position_in_grid.x, lid = thread_position_in_threadgroup.x, tgs = threads_per_threadgroup.x;\n"
            "uint D = x_shape[1], base = row * D; float s4 = 0.0f, dg = 0.0f;\n"
            "for (uint c = lid; c < D; c += tgs) { float v = x[base + c]; float v2 = v * v; s4 += v2 * v2; dg += dy[base + c] * w[c] * v; }\n"
            "s4 = simd_sum(s4); dg = simd_sum(dg); threadgroup float b1[8], b2[8]; uint sg = lid >> 5, lane = lid & 31, nsg = (tgs + 31) >> 5;\n"
            "if (lane == 0) { b1[sg] = s4; b2[sg] = dg; } threadgroup_barrier(mem_flags::mem_threadgroup);\n"
            "float t4 = 0.0f, td = 0.0f; for (uint i = 0; i < nsg; ++i) { t4 += b1[i]; td += b2[i]; }\n"
            "float m4 = t4 / (float)D + 1e-4f; float inv = metal::rsqrt(metal::sqrt(m4)); float coeff = (inv / m4) * (td / (float)D);\n"
            "for (uint c = lid; c < D; c += tgs) { float v = x[base + c]; dx[base + c] = dy[base + c] * w[c] * inv - (v * v * v) * coeff; }\n"
            "''')\n"
            f"_KBW = mx.fast.metal_kernel(name='{ktag}_bw', input_names=['x', 'dy'], output_names=['dw'], source='''\n"
            "uint col = thread_position_in_grid.x; uint M = x_shape[0], D = x_shape[1]; if (col >= D) return;\n"
            "float aw = 0.0f;\n"
            "for (uint r = 0; r < M; ++r) {\n"
            "    uint base = r * D; float s4 = 0.0f;\n"
            "    for (uint c = 0; c < D; ++c) { float v = x[base + c]; float v2 = v * v; s4 += v2 * v2; }\n"
            "    float inv = metal::rsqrt(metal::sqrt(s4 / (float)D + 1e-4f));\n"
            "    aw += dy[base + col] * x[base + col] * inv;\n"
            "}\n"
            "dw[col] = aw;\n"
            "''')\n\n"
            "@mx.custom_function\n"
            f"def {fn_name}(x: mx.array, weight: mx.array) -> mx.array:\n"
            "    xc, wc = mx.contiguous(x), mx.contiguous(weight); m, d = xc.shape\n"
            "    tg = min(256, max(32, ((d + 31) // 32) * 32))\n"
            "    return _KF(inputs=[xc, wc], grid=(m * tg, 1, 1), threadgroup=(tg, 1, 1), output_shapes=[(m, d)], output_dtypes=[mx.float32])[0]\n\n"
            f"@{fn_name}.vjp\n"
            "def _bwd(primals, cotangents, outputs):\n"
            "    x, w = primals; xc, wc, dc = mx.contiguous(x), mx.contiguous(w), mx.contiguous(cotangents); m, d = xc.shape\n"
            "    tg = min(256, max(32, ((d + 31) // 32) * 32))\n"
            "    dx = _KBX(inputs=[xc, wc, dc], grid=(m * tg, 1, 1), threadgroup=(tg, 1, 1), output_shapes=[(m, d)], output_dtypes=[mx.float32])[0]\n"
            "    tgw = min(256, max(1, d)); dw = _KBW(inputs=[xc, dc], grid=(((d + tgw - 1) // tgw) * tgw, 1, 1), threadgroup=(tgw, 1, 1), output_shapes=[(d,)], output_dtypes=[mx.float32])[0]\n"
            "    return (dx, dw)\n"
        )
        return TaskSpec(
            tid, split, "metal", "vjp_reduce", fn_name,
            vjp_prompt(
                tid, f"{fn_name}(x: mx.array, weight: mx.array) -> mx.array",
                "Compute weighted row L4-norm `(x * (mean(x^4) + 1e-4)^(-1/4)) * weight` on float32 `(M, D)` returning exact `(dx, dweight)` in `.vjp` via parallel SIMD Metal kernels.",
            ),
            _mk, ref, required_attrs=("custom_function", "vjp"),
            require_parallel_reduce=True, require_parallel_reduce_bwd=True,
        )

    def _center_tanh_full(tid: str, split: str, fn_name: str, ktag: str, seed: int) -> TaskSpec:
        def _mk() -> list[dict[str, Any]]:
            g = rng(seed)
            cases = []
            for m, d in [(1, 7), (7, 37), (5, 128)]:
                x = g.standard_normal((m, d)).astype(np.float32)
                w = g.uniform(0.5, 1.5, size=(d,)).astype(np.float32)
                b = g.standard_normal((d,)).astype(np.float32) * 0.3
                mu = x.mean(-1, keepdims=True)
                y = np.tanh(x - mu) * w[None, :] + b[None, :]
                args = (mx.array(x), mx.array(w), mx.array(b))
                cases.append({
                    "args": args, "expected": mx.array(y.astype(np.float32)),
                    "rtol": 1e-3, "atol": 1e-3, "min_parallel_work": m * d, "reduce_dim": d,
                    "grad_check": _fd(args, argnums=(0, 1, 2), eps=2e-3, rtol=2e-2, atol=2e-3, seed=seed + m * d),
                })
            return cases

        ref = (
            "import mlx.core as mx\n\n"
            f"_KF = mx.fast.metal_kernel(name='{ktag}_f', input_names=['x', 'w', 'b'], output_names=['out'], source='''\n"
            "uint row = threadgroup_position_in_grid.x, lid = thread_position_in_threadgroup.x, tgs = threads_per_threadgroup.x;\n"
            "uint D = x_shape[1], base = row * D; float s1 = 0.0f;\n"
            "for (uint c = lid; c < D; c += tgs) s1 += x[base + c];\n"
            "s1 = simd_sum(s1); threadgroup float m1[8]; uint sg = lid >> 5, lane = lid & 31, nsg = (tgs + 31) >> 5;\n"
            "if (lane == 0) m1[sg] = s1; threadgroup_barrier(mem_flags::mem_threadgroup);\n"
            "float t1 = 0.0f; for (uint i = 0; i < nsg; ++i) t1 += m1[i]; float mu = t1 / (float)D;\n"
            "for (uint c = lid; c < D; c += tgs) out[base + c] = metal::tanh(x[base + c] - mu) * w[c] + b[c];\n"
            "''')\n"
            f"_KBX = mx.fast.metal_kernel(name='{ktag}_bx', input_names=['x', 'w', 'dy'], output_names=['dx'], source='''\n"
            "uint row = threadgroup_position_in_grid.x, lid = thread_position_in_threadgroup.x, tgs = threads_per_threadgroup.x;\n"
            "uint D = x_shape[1], base = row * D; float s1 = 0.0f;\n"
            "for (uint c = lid; c < D; c += tgs) s1 += x[base + c];\n"
            "s1 = simd_sum(s1); threadgroup float m1[8]; uint sg = lid >> 5, lane = lid & 31, nsg = (tgs + 31) >> 5;\n"
            "if (lane == 0) m1[sg] = s1; threadgroup_barrier(mem_flags::mem_threadgroup);\n"
            "float t1 = 0.0f; for (uint i = 0; i < nsg; ++i) t1 += m1[i]; float mu = t1 / (float)D;\n"
            "threadgroup_barrier(mem_flags::mem_threadgroup);\n"
            "float sg_sum = 0.0f;\n"
            "for (uint c = lid; c < D; c += tgs) { float t = metal::tanh(x[base + c] - mu); sg_sum += dy[base + c] * w[c] * (1.0f - t * t); }\n"
            "sg_sum = simd_sum(sg_sum); if (lane == 0) m1[sg] = sg_sum; threadgroup_barrier(mem_flags::mem_threadgroup);\n"
            "float mg = 0.0f; for (uint i = 0; i < nsg; ++i) mg += m1[i]; mg /= (float)D;\n"
            "for (uint c = lid; c < D; c += tgs) { float t = metal::tanh(x[base + c] - mu); dx[base + c] = dy[base + c] * w[c] * (1.0f - t * t) - mg; }\n"
            "''')\n"
            f"_KBW = mx.fast.metal_kernel(name='{ktag}_bw', input_names=['x', 'dy'], output_names=['dw', 'db'], source='''\n"
            "uint col = thread_position_in_grid.x; uint M = x_shape[0], D = x_shape[1]; if (col >= D) return;\n"
            "float aw = 0.0f, ab = 0.0f;\n"
            "for (uint r = 0; r < M; ++r) {\n"
            "    uint base = r * D; float s1 = 0.0f; for (uint c = 0; c < D; ++c) s1 += x[base + c];\n"
            "    float mu = s1 / (float)D; float g = dy[base + col]; aw += g * metal::tanh(x[base + col] - mu); ab += g;\n"
            "}\n"
            "dw[col] = aw; db[col] = ab;\n"
            "''')\n\n"
            "@mx.custom_function\n"
            f"def {fn_name}(x: mx.array, weight: mx.array, bias: mx.array) -> mx.array:\n"
            "    xc, wc, bc = mx.contiguous(x), mx.contiguous(weight), mx.contiguous(bias); m, d = xc.shape\n"
            "    tg = min(256, max(32, ((d + 31) // 32) * 32))\n"
            "    return _KF(inputs=[xc, wc, bc], grid=(m * tg, 1, 1), threadgroup=(tg, 1, 1), output_shapes=[(m, d)], output_dtypes=[mx.float32])[0]\n\n"
            f"@{fn_name}.vjp\n"
            "def _bwd(primals, cotangents, outputs):\n"
            "    x, w, _b = primals; xc, wc, dc = mx.contiguous(x), mx.contiguous(w), mx.contiguous(cotangents); m, d = xc.shape\n"
            "    tg = min(256, max(32, ((d + 31) // 32) * 32))\n"
            "    dx = _KBX(inputs=[xc, wc, dc], grid=(m * tg, 1, 1), threadgroup=(tg, 1, 1), output_shapes=[(m, d)], output_dtypes=[mx.float32])[0]\n"
            "    tgw = min(256, max(1, d)); dw, db = _KBW(inputs=[xc, dc], grid=(((d + tgw - 1) // tgw) * tgw, 1, 1), threadgroup=(tgw, 1, 1), output_shapes=[(d,), (d,)], output_dtypes=[mx.float32, mx.float32])\n"
            "    return (dx, dw, db)\n"
        )
        return TaskSpec(
            tid, split, "metal", "vjp_reduce", fn_name,
            vjp_prompt(
                tid, f"{fn_name}(x: mx.array, weight: mx.array, bias: mx.array) -> mx.array",
                "Compute mean-centered tanh affine projection `tanh(x - mean(x, axis=-1)) * weight + bias` on float32 `(M, D)` with exact `(dx, dweight, dbias)` in `.vjp` via parallel SIMD Metal kernels.",
            ),
            _mk, ref, required_attrs=("custom_function", "vjp"),
            require_parallel_reduce=True, require_parallel_reduce_bwd=True,
        )

    tasks.append(_lp4_norm_xw("fv_r_lp4_norm_xw", "sft_train", "metal_vjp_lp4_norm_xw", "fvr_lp4w", seed=5540))
    tasks.append(_center_tanh_full("fv_r_center_tanh_xwb", "rl_train", "metal_vjp_center_tanh_full", "fvr_ctfl", seed=5541))

    # Causal & Sliding-Window Softmax VJP on (T, T) attention logits
    def _masked_sm_vjp(tid: str, split: str, fn_name: str, ktag: str, window: int | None, seed: int) -> TaskSpec:
        def _mk() -> list[dict[str, Any]]:
            g = rng(seed)
            cases = []
            for t in (5, 19, 48):
                x = g.standard_normal((t, t)).astype(np.float32) * 0.8
                qi, ki = np.arange(t)[:, None], np.arange(t)[None, :]
                mask = (ki <= qi) if window is None else ((ki <= qi) & (qi - ki < window))
                xm_np = np.where(mask, x, -1e9)
                y = _np_sm(xm_np).astype(np.float32)
                xm = mx.array(x)
                cases.append({
                    "args": (xm,), "expected": mx.array(y), "rtol": 1e-3, "atol": 1e-3,
                    "min_parallel_work": t * t, "reduce_dim": t,
                    "grad_check": _fd((xm,), argnums=(0,), eps=2e-3, rtol=2e-2, atol=2e-3, seed=seed + t),
                })
            return cases

        cond = "(c <= row)" if window is None else f"(c <= row && (row - c) < {window}u)"
        desc = (
            "Compute causal masked row-wise softmax on float32 `(T, T)` logits (`out[r, c] = 0` for `c > r`) with custom parallel SIMD Metal forward and `.vjp` backward."
            if window is None
            else f"Compute causal sliding-window (window={window}) masked row-wise softmax on float32 `(T, T)` logits (`out[r, c] = 0` outside `r - {window - 1} <= c <= r`) with custom parallel SIMD Metal forward and `.vjp` backward."
        )
        ref = (
            "import mlx.core as mx\n\n"
            f"_KF = mx.fast.metal_kernel(name='{ktag}_f', input_names=['x'], output_names=['out'], source='''\n"
            "uint row = threadgroup_position_in_grid.x, lid = thread_position_in_threadgroup.x, tgs = threads_per_threadgroup.x;\n"
            "uint D = x_shape[1], base = row * D; float lm = -INFINITY;\n"
            f"for (uint c = lid; c < D; c += tgs) if {cond} lm = metal::max(lm, x[base + c]);\n"
            "lm = simd_max(lm); threadgroup float sm[8]; uint sg = lid >> 5, lane = lid & 31, nsg = (tgs + 31) >> 5;\n"
            "if (lane == 0) sm[sg] = lm; threadgroup_barrier(mem_flags::mem_threadgroup);\n"
            "float gm = -INFINITY; for (uint i = 0; i < nsg; ++i) gm = metal::max(gm, sm[i]); threadgroup_barrier(mem_flags::mem_threadgroup);\n"
            f"float ls = 0.0f; for (uint c = lid; c < D; c += tgs) if {cond} ls += metal::exp(x[base + c] - gm);\n"
            "ls = simd_sum(ls); if (lane == 0) sm[sg] = ls; threadgroup_barrier(mem_flags::mem_threadgroup);\n"
            "float gs = 0.0f; for (uint i = 0; i < nsg; ++i) gs += sm[i];\n"
            f"for (uint c = lid; c < D; c += tgs) out[base + c] = {cond} ? (metal::exp(x[base + c] - gm) / gs) : 0.0f;\n"
            "''')\n"
            f"_KB = mx.fast.metal_kernel(name='{ktag}_b', input_names=['y', 'dy'], output_names=['dx'], source='''\n"
            "uint row = threadgroup_position_in_grid.x, lid = thread_position_in_threadgroup.x, tgs = threads_per_threadgroup.x;\n"
            "uint D = y_shape[1], base = row * D; float ld = 0.0f;\n"
            "for (uint c = lid; c < D; c += tgs) ld += y[base + c] * dy[base + c];\n"
            "ld = simd_sum(ld); threadgroup float sm[8]; uint sg = lid >> 5, lane = lid & 31, nsg = (tgs + 31) >> 5;\n"
            "if (lane == 0) sm[sg] = ld; threadgroup_barrier(mem_flags::mem_threadgroup);\n"
            "float dot = 0.0f; for (uint i = 0; i < nsg; ++i) dot += sm[i];\n"
            "for (uint c = lid; c < D; c += tgs) { float p = y[base + c]; dx[base + c] = p * (dy[base + c] - dot); }\n"
            "''')\n\n"
            "@mx.custom_function\n"
            f"def {fn_name}(x: mx.array) -> mx.array:\n"
            "    xc = mx.contiguous(x); m, d = xc.shape; tg = min(256, max(32, ((d + 31) // 32) * 32))\n"
            "    return _KF(inputs=[xc], grid=(m * tg, 1, 1), threadgroup=(tg, 1, 1), output_shapes=[(m, d)], output_dtypes=[mx.float32])[0]\n\n"
            f"@{fn_name}.vjp\n"
            "def _bwd(primals, cotangents, outputs):\n"
            "    yc, dc = mx.contiguous(outputs), mx.contiguous(cotangents); m, d = yc.shape; tg = min(256, max(32, ((d + 31) // 32) * 32))\n"
            "    return _KB(inputs=[yc, dc], grid=(m * tg, 1, 1), threadgroup=(tg, 1, 1), output_shapes=[(m, d)], output_dtypes=[mx.float32])[0]\n"
        )
        return TaskSpec(
            tid, split, "metal", "vjp_reduce", fn_name,
            vjp_prompt(tid, f"{fn_name}(x: mx.array) -> mx.array", desc),
            _mk, ref, required_attrs=("custom_function", "vjp"),
            require_parallel_reduce=True, require_parallel_reduce_bwd=True,
        )

    tasks.append(_masked_sm_vjp("fv_r_causal_softmax", "sft_train", "metal_vjp_causal_softmax", "fvr_csm2", None, 5542))
    tasks.append(_masked_sm_vjp("fv_r_window_softmax", "rl_train", "metal_vjp_window8_softmax", "fvr_w8sm", 8, 5543))

    # Row-wise LogSoftmax with Temperature + Softmax with saved outputs
    def _lsm_temp_task(tid: str, split: str, fn_name: str, ktag: str, seed: int) -> TaskSpec:
        def _mk() -> list[dict[str, Any]]:
            g = rng(seed)
            cases = []
            for (m, d), temp in zip([(1, 7), (7, 37), (5, 128)], [0.5, 1.5, 2.0]):
                x = g.standard_normal((m, d)).astype(np.float32) * 0.9
                z = x / temp
                zmax = z.max(-1, keepdims=True)
                y = (z - zmax - np.log(np.sum(np.exp(z - zmax), axis=-1, keepdims=True))).astype(np.float32)
                xm = mx.array(x)
                cases.append({
                    "args": (xm, temp), "expected": mx.array(y), "rtol": 1e-3, "atol": 1e-3,
                    "min_parallel_work": m * d, "reduce_dim": d,
                    "grad_check": _fd((xm, temp), argnums=(0,), eps=8e-3, rtol=3e-2, atol=1e-2, seed=seed + m * d),
                })
            return cases

        ref = (
            "import mlx.core as mx\n\n"
            f"_KF = mx.fast.metal_kernel(name='{ktag}_f', input_names=['x', 'cfg'], output_names=['out'], source='''\n"
            "uint row = threadgroup_position_in_grid.x, lid = thread_position_in_threadgroup.x, tgs = threads_per_threadgroup.x;\n"
            "uint D = x_shape[1], base = row * D; float inv_t = 1.0f / cfg[0]; float lm = -INFINITY;\n"
            "for (uint c = lid; c < D; c += tgs) lm = metal::max(lm, x[base + c] * inv_t);\n"
            "lm = simd_max(lm); threadgroup float sm[8]; uint sg = lid >> 5, lane = lid & 31, nsg = (tgs + 31) >> 5;\n"
            "if (lane == 0) sm[sg] = lm; threadgroup_barrier(mem_flags::mem_threadgroup);\n"
            "float gm = -INFINITY; for (uint i = 0; i < nsg; ++i) gm = metal::max(gm, sm[i]); threadgroup_barrier(mem_flags::mem_threadgroup);\n"
            "float ls = 0.0f; for (uint c = lid; c < D; c += tgs) ls += metal::exp(x[base + c] * inv_t - gm);\n"
            "ls = simd_sum(ls); if (lane == 0) sm[sg] = ls; threadgroup_barrier(mem_flags::mem_threadgroup);\n"
            "float gs = 0.0f; for (uint i = 0; i < nsg; ++i) gs += sm[i]; float lse = gm + metal::log(gs);\n"
            "for (uint c = lid; c < D; c += tgs) out[base + c] = x[base + c] * inv_t - lse;\n"
            "''')\n"
            f"_KB = mx.fast.metal_kernel(name='{ktag}_b', input_names=['y', 'dy', 'cfg'], output_names=['dx'], source='''\n"
            "uint row = threadgroup_position_in_grid.x, lid = thread_position_in_threadgroup.x, tgs = threads_per_threadgroup.x;\n"
            "uint D = y_shape[1], base = row * D; float inv_t = 1.0f / cfg[0]; float ls = 0.0f;\n"
            "for (uint c = lid; c < D; c += tgs) ls += dy[base + c];\n"
            "ls = simd_sum(ls); threadgroup float sm[8]; uint sg = lid >> 5, lane = lid & 31, nsg = (tgs + 31) >> 5;\n"
            "if (lane == 0) sm[sg] = ls; threadgroup_barrier(mem_flags::mem_threadgroup);\n"
            "float gs = 0.0f; for (uint i = 0; i < nsg; ++i) gs += sm[i];\n"
            "for (uint c = lid; c < D; c += tgs) dx[base + c] = (dy[base + c] - metal::exp(y[base + c]) * gs) * inv_t;\n"
            "''')\n\n"
            f"def {fn_name}(x: mx.array, temperature: float = 1.0) -> mx.array:\n"
            "    cfg = mx.array([float(temperature)], dtype=mx.float32)\n"
            "    @mx.custom_function\n"
            "    def _op(xx):\n"
            "        xc = mx.contiguous(xx); m, d = xc.shape; tg = min(256, max(32, ((d + 31) // 32) * 32))\n"
            "        return _KF(inputs=[xc, cfg], grid=(m * tg, 1, 1), threadgroup=(tg, 1, 1), output_shapes=[(m, d)], output_dtypes=[mx.float32])[0]\n"
            "    @_op.vjp\n"
            "    def _bwd(primals, cotangents, outputs):\n"
            "        yc, dc = mx.contiguous(outputs), mx.contiguous(cotangents); m, d = yc.shape; tg = min(256, max(32, ((d + 31) // 32) * 32))\n"
            "        return _KB(inputs=[yc, dc, cfg], grid=(m * tg, 1, 1), threadgroup=(tg, 1, 1), output_shapes=[(m, d)], output_dtypes=[mx.float32])[0]\n"
            "    return _op(x)\n"
        )
        return TaskSpec(
            tid, split, "metal", "vjp_reduce", fn_name,
            vjp_prompt(
                tid, f"{fn_name}(x: mx.array, temperature: float = 1.0) -> mx.array",
                "Compute numerically stable row-wise temperature log-softmax `log_softmax(x / temperature, axis=-1)` on float32 `(M, D)` with custom parallel SIMD Metal forward and `.vjp` backward.",
            ),
            _mk, ref, required_attrs=("custom_function", "vjp"),
            require_parallel_reduce=True, require_parallel_reduce_bwd=True,
        )

    tasks.append(_lsm_temp_task("fv_r_log_softmax_temp", "sft_train", "metal_vjp_log_softmax_temp", "fvr_lsmt", 5544))

    # Weighted Row Softmax + bias full (dx, dw, db)
    def _softmax_affine_full(tid: str, split: str, fn_name: str, ktag: str, seed: int) -> TaskSpec:
        def _mk() -> list[dict[str, Any]]:
            g = rng(seed)
            cases = []
            for m, d in [(1, 7), (7, 37), (5, 128)]:
                x = g.standard_normal((m, d)).astype(np.float32)
                w = g.uniform(0.5, 1.5, size=(d,)).astype(np.float32)
                b = g.standard_normal((d,)).astype(np.float32) * 0.3
                y = _np_sm(x) * w[None, :] + b[None, :]
                args = (mx.array(x), mx.array(w), mx.array(b))
                cases.append({
                    "args": args, "expected": mx.array(y.astype(np.float32)), "rtol": 1e-3, "atol": 1e-3,
                    "min_parallel_work": m * d, "reduce_dim": d,
                    "grad_check": _fd(args, argnums=(0, 1, 2), eps=2e-3, rtol=2e-2, atol=2e-3, seed=seed + m * d),
                })
            return cases

        ref = (
            "import mlx.core as mx\n\n"
            f"_KF = mx.fast.metal_kernel(name='{ktag}_f', input_names=['x', 'w', 'b'], output_names=['out'], source='''\n"
            "uint row = threadgroup_position_in_grid.x, lid = thread_position_in_threadgroup.x, tgs = threads_per_threadgroup.x;\n"
            "uint D = x_shape[1], base = row * D; float lm = -INFINITY;\n"
            "for (uint c = lid; c < D; c += tgs) lm = metal::max(lm, x[base + c]);\n"
            "lm = simd_max(lm); threadgroup float sm[8]; uint sg = lid >> 5, lane = lid & 31, nsg = (tgs + 31) >> 5;\n"
            "if (lane == 0) sm[sg] = lm; threadgroup_barrier(mem_flags::mem_threadgroup);\n"
            "float gm = -INFINITY; for (uint i = 0; i < nsg; ++i) gm = metal::max(gm, sm[i]); threadgroup_barrier(mem_flags::mem_threadgroup);\n"
            "float ls = 0.0f; for (uint c = lid; c < D; c += tgs) ls += metal::exp(x[base + c] - gm);\n"
            "ls = simd_sum(ls); if (lane == 0) sm[sg] = ls; threadgroup_barrier(mem_flags::mem_threadgroup);\n"
            "float gs = 0.0f; for (uint i = 0; i < nsg; ++i) gs += sm[i];\n"
            "for (uint c = lid; c < D; c += tgs) out[base + c] = (metal::exp(x[base + c] - gm) / gs) * w[c] + b[c];\n"
            "''')\n"
            f"_KBX = mx.fast.metal_kernel(name='{ktag}_bx', input_names=['x', 'w', 'dy'], output_names=['dx'], source='''\n"
            "uint row = threadgroup_position_in_grid.x, lid = thread_position_in_threadgroup.x, tgs = threads_per_threadgroup.x;\n"
            "uint D = x_shape[1], base = row * D; float lm = -INFINITY;\n"
            "for (uint c = lid; c < D; c += tgs) lm = metal::max(lm, x[base + c]);\n"
            "lm = simd_max(lm); threadgroup float sm[8]; uint sg = lid >> 5, lane = lid & 31, nsg = (tgs + 31) >> 5;\n"
            "if (lane == 0) sm[sg] = lm; threadgroup_barrier(mem_flags::mem_threadgroup);\n"
            "float gm = -INFINITY; for (uint i = 0; i < nsg; ++i) gm = metal::max(gm, sm[i]); threadgroup_barrier(mem_flags::mem_threadgroup);\n"
            "float ls = 0.0f, ld = 0.0f;\n"
            "for (uint c = lid; c < D; c += tgs) { float e = metal::exp(x[base + c] - gm); ls += e; ld += e * dy[base + c] * w[c]; }\n"
            "ls = simd_sum(ls); ld = simd_sum(ld); threadgroup float s2[8];\n"
            "if (lane == 0) { sm[sg] = ls; s2[sg] = ld; } threadgroup_barrier(mem_flags::mem_threadgroup);\n"
            "float gs = 0.0f, gd = 0.0f; for (uint i = 0; i < nsg; ++i) { gs += sm[i]; gd += s2[i]; } float dot = gd / gs;\n"
            "for (uint c = lid; c < D; c += tgs) { float p = metal::exp(x[base + c] - gm) / gs; dx[base + c] = p * (dy[base + c] * w[c] - dot); }\n"
            "''')\n"
            f"_KBW = mx.fast.metal_kernel(name='{ktag}_bw', input_names=['x', 'dy'], output_names=['dw', 'db'], source='''\n"
            "uint col = thread_position_in_grid.x; uint M = x_shape[0], D = x_shape[1]; if (col >= D) return;\n"
            "float aw = 0.0f, ab = 0.0f;\n"
            "for (uint r = 0; r < M; ++r) {\n"
            "    uint base = r * D; float gm = -INFINITY; for (uint c = 0; c < D; ++c) gm = metal::max(gm, x[base + c]);\n"
            "    float gs = 0.0f; for (uint c = 0; c < D; ++c) gs += metal::exp(x[base + c] - gm);\n"
            "    float p = metal::exp(x[base + col] - gm) / gs; float g = dy[base + col]; aw += g * p; ab += g;\n"
            "}\n"
            "dw[col] = aw; db[col] = ab;\n"
            "''')\n\n"
            "@mx.custom_function\n"
            f"def {fn_name}(x: mx.array, weight: mx.array, bias: mx.array) -> mx.array:\n"
            "    xc, wc, bc = mx.contiguous(x), mx.contiguous(weight), mx.contiguous(bias); m, d = xc.shape\n"
            "    tg = min(256, max(32, ((d + 31) // 32) * 32))\n"
            "    return _KF(inputs=[xc, wc, bc], grid=(m * tg, 1, 1), threadgroup=(tg, 1, 1), output_shapes=[(m, d)], output_dtypes=[mx.float32])[0]\n\n"
            f"@{fn_name}.vjp\n"
            "def _bwd(primals, cotangents, outputs):\n"
            "    x, w, _b = primals; xc, wc, dc = mx.contiguous(x), mx.contiguous(w), mx.contiguous(cotangents); m, d = xc.shape\n"
            "    tg = min(256, max(32, ((d + 31) // 32) * 32))\n"
            "    dx = _KBX(inputs=[xc, wc, dc], grid=(m * tg, 1, 1), threadgroup=(tg, 1, 1), output_shapes=[(m, d)], output_dtypes=[mx.float32])[0]\n"
            "    tgw = min(256, max(1, d)); dw, db = _KBW(inputs=[xc, dc], grid=(((d + tgw - 1) // tgw) * tgw, 1, 1), threadgroup=(tgw, 1, 1), output_shapes=[(d,), (d,)], output_dtypes=[mx.float32, mx.float32])\n"
            "    return (dx, dw, db)\n"
        )
        return TaskSpec(
            tid, split, "metal", "vjp_reduce", fn_name,
            vjp_prompt(
                tid, f"{fn_name}(x: mx.array, weight: mx.array, bias: mx.array) -> mx.array",
                "Compute weighted row softmax `softmax(x, axis=-1) * weight + bias` on float32 `(M, D)` returning exact `(dx, dweight, dbias)` in `.vjp` via parallel SIMD Metal kernels.",
            ),
            _mk, ref, required_attrs=("custom_function", "vjp"),
            require_parallel_reduce=True, require_parallel_reduce_bwd=True,
        )

    tasks.append(_softmax_affine_full("fv_r_softmax_affine_full", "rl_train", "metal_vjp_softmax_affine", "fvr_smaf", 5545))

    # =========================================================================
    # F. LLM / kq-Inspired Architecture VJP Blocks: RoPE, FWHT, Hyper-Connections,
    #    Causal Conv1D, & STE Quantizers (20 tasks: 10 sft_train + 10 rl_train)
    # =========================================================================

    # F1. Partial RoPE (rotates first D/2 dims, passes through last D/2 dims; GLM/Phi/DeepSeek style!)
    def _partial_rope_vjp(tid: str, split: str, fn_name: str, ktag: str, *, scale: float, seed: int) -> TaskSpec:
        def _mk() -> list[dict[str, Any]]:
            g = rng(seed)
            cases = []
            for b, h, t, d in [(1, 2, 3, 16), (2, 2, 5, 32)]:
                x = g.standard_normal((b, h, t, d)).astype(np.float32)
                rot = d // 2
                y = x.copy()
                hd = rot // 2
                pos = np.arange(t, dtype=np.float32)[:, None] * scale
                freqs = 10000.0 ** (-2.0 * np.arange(hd, dtype=np.float32) / rot)
                th = pos * freqs[None, :]
                c, s = np.cos(th)[None, None, :, :], np.sin(th)[None, None, :, :]
                x0, x1 = x[..., :hd], x[..., hd:rot]
                y[..., :hd] = x0 * c - x1 * s
                y[..., hd:rot] = x0 * s + x1 * c
                xm = mx.array(x)
                cases.append({
                    "args": (xm,), "expected": mx.array(y.astype(np.float32)), "rtol": 1e-3, "atol": 1e-3,
                    "min_parallel_work": b * h * t * d,
                    "grad_check": _fd((xm,), argnums=(0,), eps=2e-3, rtol=2e-2, atol=2e-3, seed=seed + t * d),
                })
            return cases

        ref = (
            "import mlx.core as mx\n\n"
            f"_KF = mx.fast.metal_kernel(name='{ktag}_f', input_names=['x'], output_names=['out'], source='''\n"
            "uint idx = thread_position_in_grid.x; uint B = x_shape[0], H = x_shape[1], T = x_shape[2], D = x_shape[3];\n"
            "uint rot = D >> 1, hd = rot >> 1, rows = B * H * T;\n"
            "if (idx >= rows * D) return;\n"
            "uint row = idx / D, c = idx % D, t = row % T, base = row * D;\n"
            "if (c >= rot) { out[idx] = x[idx]; return; }\n"
            "uint j = (c < hd) ? c : (c - hd);\n"
            f"float th = (float)t * {scale!r}f * metal::pow(10000.0f, -2.0f * (float)j / (float)rot);\n"
            "float cs = metal::cos(th), sn = metal::sin(th);\n"
            "float x0 = x[base + j], x1 = x[base + j + hd];\n"
            "out[idx] = (c < hd) ? (x0 * cs - x1 * sn) : (x0 * sn + x1 * cs);\n"
            "''')\n"
            f"_KB = mx.fast.metal_kernel(name='{ktag}_b', input_names=['dy'], output_names=['dx'], source='''\n"
            "uint idx = thread_position_in_grid.x; uint B = dy_shape[0], H = dy_shape[1], T = dy_shape[2], D = dy_shape[3];\n"
            "uint rot = D >> 1, hd = rot >> 1, rows = B * H * T;\n"
            "if (idx >= rows * D) return;\n"
            "uint row = idx / D, c = idx % D, t = row % T, base = row * D;\n"
            "if (c >= rot) { dx[idx] = dy[idx]; return; }\n"
            "uint j = (c < hd) ? c : (c - hd);\n"
            f"float th = (float)t * {scale!r}f * metal::pow(10000.0f, -2.0f * (float)j / (float)rot);\n"
            "float cs = metal::cos(th), sn = metal::sin(th);\n"
            "float g0 = dy[base + j], g1 = dy[base + j + hd];\n"
            "dx[idx] = (c < hd) ? (g0 * cs + g1 * sn) : (-g0 * sn + g1 * cs);\n"
            "''')\n\n"
            "@mx.custom_function\n"
            f"def {fn_name}(x: mx.array) -> mx.array:\n"
            "    xc = mx.contiguous(x); n = xc.size; tg = min(256, max(1, n))\n"
            "    return _KF(inputs=[xc], grid=(((n + tg - 1) // tg) * tg, 1, 1), threadgroup=(tg, 1, 1), output_shapes=[xc.shape], output_dtypes=[mx.float32])[0]\n\n"
            f"@{fn_name}.vjp\n"
            "def _bwd(primals, cotangents, outputs):\n"
            "    dc = mx.contiguous(cotangents); n = dc.size; tg = min(256, max(1, n))\n"
            "    return _KB(inputs=[dc], grid=(((n + tg - 1) // tg) * tg, 1, 1), threadgroup=(tg, 1, 1), output_shapes=[dc.shape], output_dtypes=[mx.float32])[0]\n"
        )
        return TaskSpec(
            tid, split, "metal", "vjp_llm", fn_name,
            vjp_prompt(
                tid, f"{fn_name}(x: mx.array) -> mx.array",
                f"Apply partial half-split RoPE (base=10000, pos_scale={scale}) to the first `D // 2` channels of float32 `(B, H, T, D)` (`D % 4 == 0`), passing through the trailing `D // 2` channels unchanged, with exact inverse-rotation Metal `.vjp`.",
            ),
            _mk, ref, required_attrs=("custom_function", "vjp"),
        )

    tasks.append(_partial_rope_vjp("fv_l_partial_rope", "sft_train", "metal_vjp_partial_rope", "fvl_prp", scale=1.0, seed=5601))
    tasks.append(_partial_rope_vjp("fv_l_scaled_partial_rope", "rl_train", "metal_vjp_scaled_partial_rope", "fvl_sprp", scale=0.5, seed=5602))

    # F2. Fast Walsh-Hadamard Transform VJP (FWHT is orthogonal / self-inverse: FWHT(FWHT(x)) == x!)
    def _fwht_vjp(tid: str, split: str, fn_name: str, ktag: str, dim: int, seed: int) -> TaskSpec:
        def _np_fwht(x: np.ndarray) -> np.ndarray:
            y = x.astype(np.float64).copy()
            h = 1
            while h < dim:
                y = y.reshape(-1, dim // (2 * h), 2, h)
                a, b = y[:, :, 0, :].copy(), y[:, :, 1, :].copy()
                y[:, :, 0, :] = a + b
                y[:, :, 1, :] = a - b
                y = y.reshape(x.shape)
                h *= 2
            return (y / math.sqrt(dim)).astype(np.float32)

        def _mk() -> list[dict[str, Any]]:
            g = rng(seed)
            cases = []
            for m in (1, 7, 13):
                x = g.standard_normal((m, dim)).astype(np.float32)
                xm = mx.array(x)
                cases.append({
                    "args": (xm,), "expected": mx.array(_np_fwht(x)), "rtol": 1e-3, "atol": 1e-3,
                    "min_parallel_work": m * dim, "reduce_dim": dim,
                    "grad_check": _fd((xm,), argnums=(0,), eps=2e-3, rtol=2e-2, atol=2e-3, seed=seed + m),
                })
            return cases

        inv_s = 1.0 / math.sqrt(dim)
        if dim == 32:
            src = (
                "uint row = threadgroup_position_in_grid.x, lane = thread_position_in_threadgroup.x;\n"
                "float v = x[row * 32 + lane];\n"
                "for (uint step = 1; step < 32; step <<= 1) {\n"
                "    float o = simd_shuffle_xor(v, step);\n"
                "    v = ((lane & step) == 0u) ? (v + o) : (o - v);\n"
                "}\n"
                f"out[row * 32 + lane] = v * {inv_s!r}f;\n"
            )
            tg = 32
        else:
            src = (
                "uint row = threadgroup_position_in_grid.x, lid = thread_position_in_threadgroup.x;\n"
                f"threadgroup float buf[{dim}];\n"
                f"buf[lid] = x[row * {dim} + lid];\n"
                "threadgroup_barrier(mem_flags::mem_threadgroup);\n"
                f"for (uint step = 1; step < {dim}; step <<= 1) {{\n"
                "    float a = buf[lid], b = buf[lid ^ step];\n"
                "    float nv = ((lid & step) == 0u) ? (a + b) : (b - a);\n"
                "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
                "    buf[lid] = nv;\n"
                "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
                "}\n"
                f"out[row * {dim} + lid] = buf[lid] * {inv_s!r}f;\n"
            )
            tg = dim
        ref = (
            "import mlx.core as mx\n\n"
            f"_K = mx.fast.metal_kernel(name='{ktag}', input_names=['x'], output_names=['out'], source='''\n{src}''')\n\n"
            "@mx.custom_function\n"
            f"def {fn_name}(x: mx.array) -> mx.array:\n"
            f"    xc = mx.contiguous(x); m = xc.shape[0]\n"
            f"    return _K(inputs=[xc], grid=(m * {tg}, 1, 1), threadgroup=({tg}, 1, 1), output_shapes=[(m, {dim})], output_dtypes=[mx.float32])[0]\n\n"
            f"@{fn_name}.vjp\n"
            "def _bwd(primals, cotangents, outputs):\n"
            f"    dc = mx.contiguous(cotangents); m = dc.shape[0]\n"
            f"    return _K(inputs=[dc], grid=(m * {tg}, 1, 1), threadgroup=({tg}, 1, 1), output_shapes=[(m, {dim})], output_dtypes=[mx.float32])[0]\n"
        )
        return TaskSpec(
            tid, split, "metal", "vjp_llm", fn_name,
            vjp_prompt(
                tid, f"{fn_name}(x: mx.array) -> mx.array",
                f"Compute the orthonormal Fast Walsh-Hadamard Transform (`H_{dim} / sqrt({dim})`) on each row of float32 `(M, {dim})` using parallel SIMD/threadgroup butterflies, with its exact orthogonal Metal `.vjp`.",
            ),
            _mk, ref, required_attrs=("custom_function", "vjp"), require_parallel_reduce=(dim == 32), require_threadgroup_mem=(dim > 32),
        )

    tasks.append(_fwht_vjp("fv_l_fwht32", "sft_train", "metal_vjp_fwht32", "fvl_fh32", 32, 5603))
    tasks.append(_fwht_vjp("fv_l_fwht64", "rl_train", "metal_vjp_fwht64", "fvl_fh64", 64, 5604))

    # F3. Hyper-Connections (kq_hc_lowrank inspired): K-stream residual mixing Y[b, s, d] = sum_k M[b, s, k] * X[b, k, d]
    def _hc_mix_vjp(tid: str, split: str, fn_name: str, ktag: str, n_streams: int, seed: int) -> TaskSpec:
        def _mk() -> list[dict[str, Any]]:
            g = rng(seed)
            cases = []
            for m, d in [(2, 13), (7, 37), (5, 64)]:
                x = g.standard_normal((m, n_streams, d)).astype(np.float32) * 0.5
                h = g.standard_normal((m, n_streams, n_streams)).astype(np.float32) * 0.4
                y = np.einsum("bsk,bkd->bsd", h, x).astype(np.float32)
                args = (mx.array(x), mx.array(h))
                cases.append({
                    "args": args, "expected": mx.array(y), "rtol": 1e-3, "atol": 1e-3,
                    "min_parallel_work": m * n_streams * n_streams,
                    "grad_check": _fd(args, argnums=(0, 1), eps=2e-3, rtol=2e-2, atol=2e-3, seed=seed + m * d),
                })
            return cases

        ref = (
            "import mlx.core as mx\n\n"
            f"_KF = mx.fast.metal_kernel(name='{ktag}_f', input_names=['x', 'h'], output_names=['out'], source='''\n"
            f"uint idx = thread_position_in_grid.x; uint M = x_shape[0], S = {n_streams}u, D = x_shape[2];\n"
            "if (idx >= M * S * D) return;\n"
            "uint d = idx % D, rem = idx / D, s = rem % S, m = rem / S;\n"
            "float acc = 0.0f;\n"
            "for (uint k = 0; k < S; ++k) acc += h[(m * S + s) * S + k] * x[(m * S + k) * D + d];\n"
            "out[idx] = acc;\n"
            "''')\n"
            f"_KBX = mx.fast.metal_kernel(name='{ktag}_bx', input_names=['h', 'dy'], output_names=['dx'], source='''\n"
            f"uint idx = thread_position_in_grid.x; uint M = dy_shape[0], S = {n_streams}u, D = dy_shape[2];\n"
            "if (idx >= M * S * D) return;\n"
            "uint d = idx % D, rem = idx / D, k = rem % S, m = rem / S;\n"
            "float acc = 0.0f;\n"
            "for (uint s = 0; s < S; ++s) acc += h[(m * S + s) * S + k] * dy[(m * S + s) * D + d];\n"
            "dx[idx] = acc;\n"
            "''')\n"
            f"_KBH = mx.fast.metal_kernel(name='{ktag}_bh', input_names=['x', 'dy'], output_names=['dh'], source='''\n"
            f"uint idx = thread_position_in_grid.x; uint M = x_shape[0], S = {n_streams}u, D = x_shape[2];\n"
            "if (idx >= M * S * S) return;\n"
            "uint k = idx % S, rem = idx / S, s = rem % S, m = rem / S;\n"
            "float acc = 0.0f;\n"
            "for (uint d = 0; d < D; ++d) acc += dy[(m * S + s) * D + d] * x[(m * S + k) * D + d];\n"
            "dh[idx] = acc;\n"
            "''')\n\n"
            "@mx.custom_function\n"
            f"def {fn_name}(x: mx.array, h: mx.array) -> mx.array:\n"
            "    xc, hc = mx.contiguous(x), mx.contiguous(h); n = xc.size; tg = min(256, max(1, n))\n"
            "    return _KF(inputs=[xc, hc], grid=(((n + tg - 1) // tg) * tg, 1, 1), threadgroup=(tg, 1, 1), output_shapes=[xc.shape], output_dtypes=[mx.float32])[0]\n\n"
            f"@{fn_name}.vjp\n"
            "def _bwd(primals, cotangents, outputs):\n"
            "    x, h = primals; xc, hc, dc = mx.contiguous(x), mx.contiguous(h), mx.contiguous(cotangents)\n"
            "    nx = xc.size; tgx = min(256, max(1, nx))\n"
            "    dx = _KBX(inputs=[hc, dc], grid=(((nx + tgx - 1) // tgx) * tgx, 1, 1), threadgroup=(tgx, 1, 1), output_shapes=[xc.shape], output_dtypes=[mx.float32])[0]\n"
            "    nh = hc.size; tgh = min(256, max(1, nh))\n"
            "    dh = _KBH(inputs=[xc, dc], grid=(((nh + tgh - 1) // tgh) * tgh, 1, 1), threadgroup=(tgh, 1, 1), output_shapes=[hc.shape], output_dtypes=[mx.float32])[0]\n"
            "    return (dx, dh)\n"
        )
        return TaskSpec(
            tid, split, "metal", "vjp_llm", fn_name,
            vjp_prompt(
                tid, f"{fn_name}(x: mx.array, h: mx.array) -> mx.array",
                f"Compute {n_streams}-stream Hyper-Connections residual mix `out[m, s, d] = sum_k h[m, s, k] * x[m, k, d]` on float32 `x` `(M, {n_streams}, D)` and `h` `(M, {n_streams}, {n_streams})` with exact `(dx, dh)` Metal `.vjp`.",
            ),
            _mk, ref, required_attrs=("custom_function", "vjp"),
        )

    tasks.append(_hc_mix_vjp("fv_l_hc_mix2", "sft_train", "metal_vjp_hc_mix2", "fvl_hc2", 2, 5605))
    tasks.append(_hc_mix_vjp("fv_l_hc_mix4", "rl_train", "metal_vjp_hc_mix4", "fvl_hc4", 4, 5606))

    # F4. 1D Causal Depthwise Conv (Mamba / GDN / Qwen3.5 kq_kda_conv!) with exact (dx, dw) Metal .vjp
    def _causal_conv1d_vjp(tid: str, split: str, fn_name: str, ktag: str, width: int, with_silu: bool, seed: int) -> TaskSpec:
        def _mk() -> list[dict[str, Any]]:
            g = rng(seed)
            cases = []
            for t, c in [(5, 7), (19, 17), (33, 32)]:
                x = g.standard_normal((t, c)).astype(np.float32) * 0.5
                w = g.standard_normal((width, c)).astype(np.float32) * 0.4
                xp = np.pad(x, ((width - 1, 0), (0, 0)))
                z = sum(xp[k : k + t] * w[k : k + 1] for k in range(width))
                y = (z / (1.0 + np.exp(-z))) if with_silu else z
                args = (mx.array(x), mx.array(w))
                cases.append({
                    "args": args, "expected": mx.array(y.astype(np.float32)), "rtol": 1e-3, "atol": 1e-3,
                    "min_parallel_work": t * c,
                    "grad_check": _fd(args, argnums=(0, 1), eps=2e-3, rtol=2e-2, atol=2e-3, seed=seed + t * c),
                })
            return cases

        if not with_silu:
            desc = f"Compute causal depthwise 1D convolution `y[t, c] = sum_{{k=0..{width-1}}} x[t - ({width-1} - k), c] * w[k, c]` (zero-padded for negative t) on float32 `x` `(T, C)` and `w` `({width}, C)` with exact `(dx, dw)` Metal `.vjp`."
            kf_end = "out[t * C + c] = acc;\n"
            kbx_src = (
                f"uint c = thread_position_in_grid.x, t = thread_position_in_grid.y; uint T = dy_shape[0], C = dy_shape[1]; if (t >= T || c >= C) return;\n"
                f"float acc = 0.0f;\n"
                f"for (uint k = 0; k < {width}u; ++k) {{ int to = (int)t + ({width - 1} - (int)k); if (to < (int)T) acc += dy[(uint)to * C + c] * w[k * C + c]; }}\n"
                "dx[t * C + c] = acc;\n"
            )
            kbw_src = (
                f"uint c = thread_position_in_grid.x, k = thread_position_in_grid.y; uint T = x_shape[0], C = x_shape[1]; if (k >= {width}u || c >= C) return;\n"
                f"float acc = 0.0f;\n"
                f"for (uint t = 0; t < T; ++t) {{ int ti = (int)t - ({width - 1} - (int)k); if (ti >= 0) acc += dy[t * C + c] * x[(uint)ti * C + c]; }}\n"
                "dw[k * C + c] = acc;\n"
            )
        else:
            desc = f"Fuse causal depthwise 1D convolution (`width={width}`, zero-padded left) + SiLU on float32 `x` `(T, C)` and `w` `({width}, C)` with exact `(dx, dw)` Metal `.vjp`."
            kf_end = "out[t * C + c] = acc / (1.0f + metal::exp(-acc));\n"
            kbx_src = (
                f"uint c = thread_position_in_grid.x, t = thread_position_in_grid.y; uint T = x_shape[0], C = x_shape[1]; if (t >= T || c >= C) return;\n"
                f"float acc = 0.0f;\n"
                f"for (uint k = 0; k < {width}u; ++k) {{\n"
                f"    int to = (int)t + ({width - 1} - (int)k);\n"
                f"    if (to < (int)T) {{\n"
                f"        float z = 0.0f; for (uint j = 0; j < {width}u; ++j) {{ int ti = to - ({width - 1} - (int)j); if (ti >= 0) z += x[(uint)ti * C + c] * w[j * C + c]; }}\n"
                "        float s = 1.0f / (1.0f + metal::exp(-z)); float dz = dy[(uint)to * C + c] * s * (1.0f + z * (1.0f - s));\n"
                "        acc += dz * w[k * C + c];\n"
                "    }\n"
                "}\n"
                "dx[t * C + c] = acc;\n"
            )
            kbw_src = (
                f"uint c = thread_position_in_grid.x, k = thread_position_in_grid.y; uint T = x_shape[0], C = x_shape[1]; if (k >= {width}u || c >= C) return;\n"
                f"float acc = 0.0f;\n"
                f"for (uint t = 0; t < T; ++t) {{\n"
                f"    int ti = (int)t - ({width - 1} - (int)k);\n"
                f"    if (ti >= 0) {{\n"
                f"        float z = 0.0f; for (uint j = 0; j < {width}u; ++j) {{ int tj = (int)t - ({width - 1} - (int)j); if (tj >= 0) z += x[(uint)tj * C + c] * w[j * C + c]; }}\n"
                "        float s = 1.0f / (1.0f + metal::exp(-z)); float dz = dy[t * C + c] * s * (1.0f + z * (1.0f - s));\n"
                "        acc += dz * x[(uint)ti * C + c];\n"
                "    }\n"
                "}\n"
                "dw[k * C + c] = acc;\n"
            )
        ref = (
            "import mlx.core as mx\n\n"
            f"_KF = mx.fast.metal_kernel(name='{ktag}_f', input_names=['x', 'w'], output_names=['out'], source='''\n"
            f"uint c = thread_position_in_grid.x, t = thread_position_in_grid.y; uint T = x_shape[0], C = x_shape[1]; if (t >= T || c >= C) return;\n"
            f"float acc = 0.0f; for (uint k = 0; k < {width}u; ++k) {{ int ti = (int)t - ({width - 1} - (int)k); if (ti >= 0) acc += x[(uint)ti * C + c] * w[k * C + c]; }}\n"
            f"{kf_end}''')\n"
            f"_KBX = mx.fast.metal_kernel(name='{ktag}_bx', input_names=['x', 'w', 'dy'], output_names=['dx'], source='''\n{kbx_src}''')\n"
            f"_KBW = mx.fast.metal_kernel(name='{ktag}_bw', input_names=['x', 'w', 'dy'], output_names=['dw'], source='''\n{kbw_src}''')\n\n"
            "@mx.custom_function\n"
            f"def {fn_name}(x: mx.array, w: mx.array) -> mx.array:\n"
            "    xc, wc = mx.contiguous(x), mx.contiguous(w); t, c = xc.shape; tx, ty = min(16, max(1, c)), min(16, max(1, t))\n"
            "    return _KF(inputs=[xc, wc], grid=(((c + tx - 1) // tx) * tx, ((t + ty - 1) // ty) * ty, 1), threadgroup=(tx, ty, 1), output_shapes=[(t, c)], output_dtypes=[mx.float32])[0]\n\n"
            f"@{fn_name}.vjp\n"
            "def _bwd(primals, cotangents, outputs):\n"
            "    x, w = primals; xc, wc, dc = mx.contiguous(x), mx.contiguous(w), mx.contiguous(cotangents); t, c = xc.shape; k = wc.shape[0]\n"
            "    tx, ty = min(16, max(1, c)), min(16, max(1, t))\n"
            "    dx = _KBX(inputs=[xc, wc, dc], grid=(((c + tx - 1) // tx) * tx, ((t + ty - 1) // ty) * ty, 1), threadgroup=(tx, ty, 1), output_shapes=[(t, c)], output_dtypes=[mx.float32])[0]\n"
            "    tyw = min(16, max(1, k))\n"
            "    dw = _KBW(inputs=[xc, wc, dc], grid=(((c + tx - 1) // tx) * tx, ((k + tyw - 1) // tyw) * tyw, 1), threadgroup=(tx, tyw, 1), output_shapes=[(k, c)], output_dtypes=[mx.float32])[0]\n"
            "    return (dx, dw)\n"
        )
        return TaskSpec(
            tid, split, "metal", "vjp_llm", fn_name,
            vjp_prompt(tid, f"{fn_name}(x: mx.array, w: mx.array) -> mx.array", desc),
            _mk, ref, required_attrs=("custom_function", "vjp"),
        )

    tasks.append(_causal_conv1d_vjp("fv_l_conv1d_w3", "sft_train", "metal_vjp_causal_conv1d_w3", "fvl_c13", 3, False, 5607))
    tasks.append(_causal_conv1d_vjp("fv_l_conv1d_w4_silu", "rl_train", "metal_vjp_causal_conv1d_w4_silu", "fvl_c14s", 4, True, 5608))

    # F5. Straight-Through Estimator (STE) Quantizer-Dequantizer VJPs (8 tasks: 4 sft_train + 4 rl_train)
    def _ste_row_task(tid: str, split: str, fn_name: str, ktag: str, qmax: int, seed: int, *, group: int | None = None) -> TaskSpec:
        def _mk() -> list[dict[str, Any]]:
            g = rng(seed)
            cases = []
            shs = [(1, group), (7, 2 * group), (5, 4 * group)] if group else [(1, 13), (7, 37), (5, 128)]
            for m, d in shs:
                x_np = (g.standard_normal((m, d)) * 1.5).astype(np.float32)
                if group:
                    xr = x_np.reshape(m, d // group, group)
                    sc = np.maximum(np.max(np.abs(xr), axis=-1, keepdims=True) / float(qmax), 1e-8)
                    # Shift elements away from half-integer tie boundaries so rint/round agree.
                    frac = np.abs(xr / sc - np.floor(xr / sc) - 0.5)
                    xr = np.where(frac < 0.02, xr + 0.05 * sc, xr).astype(np.float32)
                    sc = np.maximum(np.max(np.abs(xr), axis=-1, keepdims=True) / float(qmax), 1e-8)
                    x_np = xr.reshape(m, d)
                    ref_np = (np.clip(np.rint(xr / sc), -float(qmax), float(qmax)) * sc).reshape(m, d).astype(np.float32)
                else:
                    sc = np.maximum(np.max(np.abs(x_np), axis=-1, keepdims=True) / float(qmax), 1e-8)
                    frac = np.abs(x_np / sc - np.floor(x_np / sc) - 0.5)
                    x_np = np.where(frac < 0.02, x_np + 0.05 * sc, x_np).astype(np.float32)
                    sc = np.maximum(np.max(np.abs(x_np), axis=-1, keepdims=True) / float(qmax), 1e-8)
                    ref_np = (np.clip(np.rint(x_np / sc), -float(qmax), float(qmax)) * sc).astype(np.float32)
                step_atol = max(1e-4, float(np.min(sc)) * 0.15)
                xm = mx.array(x_np)
                cases.append({
                    "args": (xm,), "expected": mx.array(ref_np), "rtol": 1e-3, "atol": step_atol,
                    "min_parallel_work": m * d, "reduce_dim": group or d,
                    "grad_check": lambda fn, z=xm: _ste_grad_check(fn, z),
                })
            return cases

        if group:
            desc = f"Implement symmetric group-{group} fake quantization (`qmax={qmax}`, `scale = max(max(|g|)/{qmax}, 1e-8)`, `y = clamp(rint(x/scale), -{qmax}, {qmax}) * scale`) on float32 `(M, D)` (`D % {group} == 0`) with identity Straight-Through Estimator (`dx = dy`) Metal `.vjp`."
            kf_src = (
                f"uint grp = threadgroup_position_in_grid.x, lid = thread_position_in_threadgroup.x, tgs = threads_per_threadgroup.x;\n"
                f"uint D = x_shape[1], ng = D / {group}u, r = grp / ng, g = grp % ng, base = r * D + g * {group}u;\n"
                f"float lm = 0.0f; for (uint c = lid; c < {group}u; c += tgs) lm = metal::max(lm, metal::abs(x[base + c]));\n"
                "lm = simd_max(lm); threadgroup float sm[8]; uint sg = lid >> 5, lane = lid & 31, nsg = (tgs + 31) >> 5;\n"
                "if (lane == 0) sm[sg] = lm; threadgroup_barrier(mem_flags::mem_threadgroup);\n"
                "float gm = 0.0f; for (uint i = 0; i < nsg; ++i) gm = metal::max(gm, sm[i]);\n"
                f"float sc = metal::max(gm / {float(qmax)!r}f, 1e-8f);\n"
                f"for (uint c = lid; c < {group}u; c += tgs) out[base + c] = metal::clamp(metal::rint(x[base + c] / sc), {-float(qmax)!r}f, {float(qmax)!r}f) * sc;\n"
            )
            f_call = f"m, d = xc.shape; ng = d // {group}; tg = min(256, max(32, (({group} + 31) // 32) * 32))\n    return _KF(inputs=[xc], grid=(m * ng * tg, 1, 1), threadgroup=(tg, 1, 1), output_shapes=[(m, d)], output_dtypes=[mx.float32])[0]"
        else:
            desc = f"Implement per-row symmetric fake quantization (`qmax={qmax}`, `scale = max(max(|x|)/{qmax}, 1e-8)`, `y = clamp(rint(x/scale), -{qmax}, {qmax}) * scale`) on float32 `(M, D)` with identity Straight-Through Estimator (`dx = dy`) Metal `.vjp`."
            kf_src = (
                "uint row = threadgroup_position_in_grid.x, lid = thread_position_in_threadgroup.x, tgs = threads_per_threadgroup.x;\n"
                "uint D = x_shape[1], base = row * D; float lm = 0.0f;\n"
                "for (uint c = lid; c < D; c += tgs) lm = metal::max(lm, metal::abs(x[base + c]));\n"
                "lm = simd_max(lm); threadgroup float sm[8]; uint sg = lid >> 5, lane = lid & 31, nsg = (tgs + 31) >> 5;\n"
                "if (lane == 0) sm[sg] = lm; threadgroup_barrier(mem_flags::mem_threadgroup);\n"
                "float gm = 0.0f; for (uint i = 0; i < nsg; ++i) gm = metal::max(gm, sm[i]);\n"
                f"float sc = metal::max(gm / {float(qmax)!r}f, 1e-8f);\n"
                f"for (uint c = lid; c < D; c += tgs) out[base + c] = metal::clamp(metal::rint(x[base + c] / sc), {-float(qmax)!r}f, {float(qmax)!r}f) * sc;\n"
            )
            f_call = "m, d = xc.shape; tg = min(256, max(32, ((d + 31) // 32) * 32))\n    return _KF(inputs=[xc], grid=(m * tg, 1, 1), threadgroup=(tg, 1, 1), output_shapes=[(m, d)], output_dtypes=[mx.float32])[0]"

        ref = (
            "import mlx.core as mx\n\n"
            f"_KF = mx.fast.metal_kernel(name='{ktag}_f', input_names=['x'], output_names=['out'], source='''\n{kf_src}''')\n"
            f"_KB = mx.fast.metal_kernel(name='{ktag}_b', input_names=['dy'], output_names=['dx'], source='uint i = thread_position_in_grid.x; if (i < (uint)dy_shape[0]) dx[i] = dy[i];')\n\n"
            "@mx.custom_function\n"
            f"def {fn_name}(x: mx.array) -> mx.array:\n"
            f"    xc = mx.contiguous(x); {f_call}\n\n"
            f"@{fn_name}.vjp\n"
            "def _bwd(primals, cotangents, outputs):\n"
            "    sh = cotangents.shape; df = mx.contiguous(cotangents).reshape(-1); n = df.size; tg = min(256, max(1, n))\n"
            "    return _KB(inputs=[df], grid=(((n + tg - 1) // tg) * tg, 1, 1), threadgroup=(tg, 1, 1), output_shapes=[(n,)], output_dtypes=[mx.float32])[0].reshape(sh)\n"
        )
        return TaskSpec(
            tid, split, "metal", "vjp_llm", fn_name,
            vjp_prompt(tid, f"{fn_name}(x: mx.array) -> mx.array", desc),
            _mk, ref, required_attrs=("custom_function", "vjp"), require_parallel_reduce=True,
        )

    tasks.append(_ste_row_task("fv_l_ste_ternary_row", "sft_train", "metal_vjp_ste_ternary_row", "fvl_st1r", 1, 5609))
    tasks.append(_ste_row_task("fv_l_ste_q5_row", "sft_train", "metal_vjp_ste_q5_row", "fvl_sq5r", 15, 5610))
    tasks.append(_ste_row_task("fv_l_ste_q8_g32", "sft_train", "metal_vjp_ste_q8_g32", "fvl_sq8g", 127, 5611, group=32))
    tasks.append(_ste_row_task("fv_l_ste_ternary_g32", "rl_train", "metal_vjp_ste_ternary_g32", "fvl_st1g", 1, 5612, group=32))
    tasks.append(_ste_row_task("fv_l_ste_q3_row", "rl_train", "metal_vjp_ste_q3_row", "fvl_sq3r", 3, 5613))
    tasks.append(_ste_row_task("fv_l_ste_q8_g64", "rl_train", "metal_vjp_ste_q8_g64", "fvl_sq86", 127, 5614, group=64))

    # Clipped STE quantizer (dx = dy * (lo <= x <= hi))
    def _ste_clip_task(tid: str, split: str, fn_name: str, ktag: str, lo: float, hi: float, step: float, seed: int) -> TaskSpec:
        def _mk() -> list[dict[str, Any]]:
            g = rng(seed)
            cases = []
            for sh in [(1, 7), (7, 17), (3, 5, 11)]:
                x_np = (g.standard_normal(sh) * 1.8).astype(np.float32)
                xc = np.clip(x_np, lo, hi)
                frac = np.abs(xc / step - np.floor(xc / step) - 0.5)
                in_range = (x_np >= lo) & (x_np <= hi)
                x_np = np.where(in_range & (frac < 0.02), np.clip(x_np + 0.05 * step, lo, hi), x_np).astype(np.float32)
                ref_np = (np.rint(np.clip(x_np, lo, hi) / step) * step).astype(np.float32)
                xm = mx.array(x_np)
                cases.append({
                    "args": (xm,), "expected": mx.array(ref_np), "rtol": 1e-3, "atol": max(1e-4, step * 0.15),
                    "min_parallel_work": int(np.prod(sh)),
                    "grad_check": lambda fn, z=xm: _ste_clip_grad_check(lo, hi)(fn, z),
                })
            return cases

        ref = (
            "import mlx.core as mx\n\n"
            f"_KF = mx.fast.metal_kernel(name='{ktag}_f', input_names=['x'], output_names=['out'], source='uint i = thread_position_in_grid.x; if (i >= (uint)x_shape[0]) return; float v = metal::clamp(x[i], {lo!r}f, {hi!r}f); out[i] = metal::rint(v / {step!r}f) * {step!r}f;')\n"
            f"_KB = mx.fast.metal_kernel(name='{ktag}_b', input_names=['x', 'dy'], output_names=['dx'], source='uint i = thread_position_in_grid.x; if (i >= (uint)x_shape[0]) return; float v = x[i]; dx[i] = (v >= {lo!r}f && v <= {hi!r}f) ? dy[i] : 0.0f;')\n\n"
            "@mx.custom_function\n"
            f"def {fn_name}(x: mx.array) -> mx.array:\n"
            "    sh = x.shape; xf = mx.contiguous(x).reshape(-1); n = xf.size; tg = min(256, max(1, n))\n"
            "    return _KF(inputs=[xf], grid=(((n + tg - 1) // tg) * tg, 1, 1), threadgroup=(tg, 1, 1), output_shapes=[(n,)], output_dtypes=[mx.float32])[0].reshape(sh)\n\n"
            f"@{fn_name}.vjp\n"
            "def _bwd(primals, cotangents, outputs):\n"
            "    sh = primals.shape; xf, df = mx.contiguous(primals).reshape(-1), mx.contiguous(cotangents).reshape(-1); n = xf.size; tg = min(256, max(1, n))\n"
            "    return _KB(inputs=[xf, df], grid=(((n + tg - 1) // tg) * tg, 1, 1), threadgroup=(tg, 1, 1), output_shapes=[(n,)], output_dtypes=[mx.float32])[0].reshape(sh)\n"
        )
        return TaskSpec(
            tid, split, "metal", "vjp_llm", fn_name,
            vjp_prompt(
                tid, f"{fn_name}(x: mx.array) -> mx.array",
                f"Compute clipped uniform fake quantization `rint(clamp(x, {lo}, {hi}) / {step}) * {step}` on float32 tensors with clipped Straight-Through Estimator (`dx = dy` if `{lo} <= x <= {hi}` else `0`) in Metal `.vjp`.",
            ),
            _mk, ref, required_attrs=("custom_function", "vjp"),
        )

    tasks.append(_ste_clip_task("fv_l_ste_clip_sym", "sft_train", "metal_vjp_ste_clip_sym", "fvl_clps", -2.0, 2.0, 0.25, 5615))
    tasks.append(_ste_clip_task("fv_l_ste_clip_pos", "rl_train", "metal_vjp_ste_clip_pos", "fvl_clpp", 0.0, 3.0, 0.2, 5616))

    # F6. Additional diverse Row-Norm / Attention / Reduction VJPs to hit exact 160 total Pillar 1 train (70 sft + 90 rl)
    # Count so far: 26 + 12 + 20 + 12 + 12 + 2 + 2 + 8 + 8 + 8 + 2 + 2 + 1 + 1 + 2 + 2 + 2 + 2 + 6 + 2 = 132 factory tasks!
    # Plus 22 existing tr_vjp_* = 154. Let's add 6 more high-value distinct tasks (total = 138 factory + 22 existing = 160)!
    extra_b = [
        ("fv_x_silu_mul_ln", "sft_train", "metal_vjp_relu_quad_gate", "fvx_rqg",
         "Compute elementwise `max(a, 0)^2 * sigmoid(b)` on float32 `(a, b)` with custom Metal forward and `.vjp` backward.",
         lambda a, b: (np.maximum(a, 0.0) ** 2) / (1.0 + np.exp(-b)),
         "float p = metal::max(va, 0.0f), s = 1.0f / (1.0f + metal::exp(-vb)); float yv = p * p * s;",
         "float p = metal::max(va, 0.0f), s = 1.0f / (1.0f + metal::exp(-vb)); float ga = (va > 0.0f) ? (g * 2.0f * va * s) : 0.0f; float gb = g * p * p * s * (1.0f - s);",
         5701),
        ("fv_x_atan_sig_gate", "sft_train", "metal_vjp_atan_sig_gate", "fvx_asg",
         "Compute elementwise `atan(a) * sigmoid(b)` on float32 `(a, b)` with custom Metal forward and `.vjp` backward.",
         lambda a, b: np.arctan(a) / (1.0 + np.exp(-b)),
         "float s = 1.0f / (1.0f + metal::exp(-vb)); float yv = metal::atan(va) * s;",
         "float t = metal::atan(va), s = 1.0f / (1.0f + metal::exp(-vb)); float ga = g * s / (1.0f + va * va); float gb = g * t * s * (1.0f - s);",
         5702),
        ("fv_x_exp_l1_loss", "rl_train", "metal_vjp_smooth_exp_err", "fvx_see",
         "Compute elementwise `1 - exp(-0.5 * (a - b)^2)` (Welsch / correntropy loss) on float32 `(a, b)` with custom Metal forward and `.vjp` backward.",
         lambda a, b: 1.0 - np.exp(-0.5 * (a - b) ** 2),
         "float d = va - vb; float yv = 1.0f - metal::exp(-0.5f * d * d);",
         "float d = va - vb, e = metal::exp(-0.5f * d * d); float ga = g * d * e; float gb = -ga;",
         5703),
        ("fv_x_berhu_smooth", "rl_train", "metal_vjp_smooth_berhu", "fvx_sbh",
         "Compute elementwise `sqrt((a - b)^2 + 0.25) + 0.25 * (a - b)^2` on float32 `(a, b)` with custom Metal forward and `.vjp` backward.",
         lambda a, b: np.sqrt((a - b) ** 2 + 0.25) + 0.25 * (a - b) ** 2,
         "float d = va - vb; float yv = metal::sqrt(d * d + 0.25f) + 0.25f * d * d;",
         "float d = va - vb; float ga = g * (d * metal::rsqrt(d * d + 0.25f) + 0.5f * d); float gb = -ga;",
         5704),
        ("fv_x_swish_prod", "rl_train", "metal_vjp_dual_silu_prod", "fvx_dsp",
         "Compute elementwise `silu(a) * silu(b)` on float32 `(a, b)` with custom Metal forward and `.vjp` backward.",
         lambda a, b: (a / (1.0 + np.exp(-a))) * (b / (1.0 + np.exp(-b))),
         "float sa = 1.0f / (1.0f + metal::exp(-va)), sb = 1.0f / (1.0f + metal::exp(-vb)); float yv = (va * sa) * (vb * sb);",
         "float sa = 1.0f / (1.0f + metal::exp(-va)), sb = 1.0f / (1.0f + metal::exp(-vb)); float ya = va * sa, yb = vb * sb; float ga = g * yb * sa * (1.0f + va * (1.0f - sa)); float gb = g * ya * sb * (1.0f + vb * (1.0f - sb));",
         5705),
        ("fv_x_norm_atan_diff", "rl_train", "metal_vjp_atan_diff", "fvx_atd",
         "Compute elementwise `atan(a - b)^2` on float32 `(a, b)` with custom Metal forward and `.vjp` backward.",
         lambda a, b: np.arctan(a - b) ** 2,
         "float t = metal::atan(va - vb); float yv = t * t;",
         "float d = va - vb, t = metal::atan(d); float ga = g * 2.0f * t / (1.0f + d * d); float gb = -ga;",
         5706),
    ]
    for tid, sp, fn, kt, desc, nf, mf, mb, sd in extra_b:
        tasks.append(_binary_vjp_task(tid, sp, fn, kt, desc, nf, mf, mb, seed=sd))

    return tasks
