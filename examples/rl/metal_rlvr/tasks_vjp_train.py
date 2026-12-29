"""Pillar 1 Train (22) + Dev (5) Fused Metal Autograd tasks (@mx.custom_function + Metal .vjp)."""

from __future__ import annotations

import math

import mlx.core as mx
import numpy as np

from .autograd_helpers import fd_check_args, vjp_prompt
from .prompts import TaskSpec, make_strided_2d, rng


def _away_from_zero(arr: np.ndarray, margin: float = 0.15) -> np.ndarray:
    return np.where(np.abs(arr) < margin, np.where(arr >= 0, margin, -margin), arr).astype(np.float32)


def _ste_grad_check(expected_fn):
    def _check(fn, x):
        w = mx.linspace(0.3, 1.3, x.size, dtype=mx.float32).reshape(x.shape)
        got = mx.grad(lambda z: mx.sum(fn(z) * w))(x)
        exp = expected_fn(x, w)
        mx.eval(got, exp)
        mx.synchronize()
        g_np = np.array(got.astype(mx.float32))
        e_np = np.array(exp.astype(mx.float32))
        if not np.allclose(g_np, e_np, rtol=1e-4, atol=1e-4):
            diff = float(np.max(np.abs(g_np - e_np)))
            return False, f"ste_grad_mismatch:max_abs={diff:.4g}"
        return True, "ok"

    return _check


def get_vjp_train_and_dev_tasks() -> list[TaskSpec]:
    tasks: list[TaskSpec] = []

    # =========================================================================
    # TRAIN (22 Fused Metal Autograd Tasks)
    # =========================================================================

    # 1. Tanh-approx GELU
    def _t1() -> list[dict]:
        g = rng(1001)
        cases = []
        for shape, st in [((1,), False), ((13, 37), False), ((11, 29), True)]:
            x_np = g.standard_normal(shape).astype(np.float32) * 1.5
            x = make_strided_2d(x_np) if st else mx.array(x_np)
            k = math.sqrt(2.0 / math.pi)
            ref = 0.5 * x * (1.0 + mx.tanh(k * (x + 0.044715 * x * x * x)))
            cases.append({
                "args": (x,), "expected": ref, "rtol": 1e-4, "atol": 1e-4,
                "min_parallel_work": int(np.prod(shape)),
                "grad_check": lambda fn, a=(x,): fd_check_args(fn, a, (0,)),
            })
        return cases

    tasks.append(TaskSpec(
        "tr_vjp_gelu_tanh", "train", "metal", "vjp_elem1", "metal_vjp_gelu_tanh",
        vjp_prompt(
            "tr_vjp_gelu_tanh", "metal_vjp_gelu_tanh(x: mx.array) -> mx.array",
            "Compute tanh-approx GELU `0.5 * x * (1 + tanh(sqrt(2/pi) * (x + 0.044715 * x^3)))` on float32 `x` with custom Metal kernels in both forward and `.vjp`.",
        ),
        _t1,
        (
            "import mlx.core as mx\n\n"
            "_KF = mx.fast.metal_kernel(name='tv_gelu_f', input_names=['x'], output_names=['out'], source='''\n"
            "uint i = thread_position_in_grid.x; if (i >= (uint)x_shape[0]) return;\n"
            "float v = x[i], k = 0.7978845608f;\n"
            "out[i] = 0.5f * v * (1.0f + metal::tanh(k * (v + 0.044715f * v * v * v)));\n"
            "''')\n"
            "_KB = mx.fast.metal_kernel(name='tv_gelu_b', input_names=['x', 'dy'], output_names=['dx'], source='''\n"
            "uint i = thread_position_in_grid.x; if (i >= (uint)x_shape[0]) return;\n"
            "float v = x[i], k = 0.7978845608f;\n"
            "float u = k * (v + 0.044715f * v * v * v);\n"
            "float t = metal::tanh(u);\n"
            "float du = k * (1.0f + 3.0f * 0.044715f * v * v);\n"
            "dx[i] = dy[i] * (0.5f * (1.0f + t) + 0.5f * v * (1.0f - t * t) * du);\n"
            "''')\n\n"
            "@mx.custom_function\n"
            "def metal_vjp_gelu_tanh(x: mx.array) -> mx.array:\n"
            "    sh = x.shape; xf = mx.contiguous(x).reshape(-1); n = xf.size\n"
            "    tg = min(256, max(1, n)); grid = ((n + tg - 1) // tg) * tg\n"
            "    return _KF(inputs=[xf], grid=(grid, 1, 1), threadgroup=(tg, 1, 1), output_shapes=[(n,)], output_dtypes=[mx.float32])[0].reshape(sh)\n\n"
            "@metal_vjp_gelu_tanh.vjp\n"
            "def _bwd(primals, cotangents, outputs):\n"
            "    sh = primals.shape; xf, df = mx.contiguous(primals).reshape(-1), mx.contiguous(cotangents).reshape(-1); n = xf.size\n"
            "    tg = min(256, max(1, n)); grid = ((n + tg - 1) // tg) * tg\n"
            "    return _KB(inputs=[xf, df], grid=(grid, 1, 1), threadgroup=(tg, 1, 1), output_shapes=[(n,)], output_dtypes=[mx.float32])[0].reshape(sh)\n"
        ),
        required_attrs=("custom_function", "vjp"),
    ))

    # 2. Mish
    def _t2() -> list[dict]:
        g = rng(1002)
        cases = []
        for shape in [(1,), (11, 29), (7, 64)]:
            x = mx.array((g.standard_normal(shape) * 1.5).astype(np.float32))
            sp = mx.log(1.0 + mx.exp(x))
            ref = x * mx.tanh(sp)
            cases.append({
                "args": (x,), "expected": ref, "rtol": 1e-4, "atol": 1e-4,
                "min_parallel_work": int(np.prod(shape)),
                "grad_check": lambda fn, a=(x,): fd_check_args(fn, a, (0,)),
            })
        return cases

    tasks.append(TaskSpec(
        "tr_vjp_mish", "train", "metal", "vjp_elem1", "metal_vjp_mish",
        vjp_prompt(
            "tr_vjp_mish", "metal_vjp_mish(x: mx.array) -> mx.array",
            "Compute Mish `x * tanh(softplus(x))` (`softplus(x) = log(1 + exp(x))`, numerically stable for large `|x|`) on float32 `x` with Metal forward and `.vjp`.",
        ),
        _t2,
        (
            "import mlx.core as mx\n\n"
            "_KF = mx.fast.metal_kernel(name='tv_mish_f', input_names=['x'], output_names=['out'], source='''\n"
            "uint i = thread_position_in_grid.x; if (i >= (uint)x_shape[0]) return;\n"
            "float v = x[i];\n"
            "float sp = (v > 20.0f) ? v : metal::log(1.0f + metal::exp(v));\n"
            "out[i] = v * metal::tanh(sp);\n"
            "''')\n"
            "_KB = mx.fast.metal_kernel(name='tv_mish_b', input_names=['x', 'dy'], output_names=['dx'], source='''\n"
            "uint i = thread_position_in_grid.x; if (i >= (uint)x_shape[0]) return;\n"
            "float v = x[i];\n"
            "float sp = (v > 20.0f) ? v : metal::log(1.0f + metal::exp(v));\n"
            "float t = metal::tanh(sp);\n"
            "float sig = 1.0f / (1.0f + metal::exp(-v));\n"
            "dx[i] = dy[i] * (t + v * (1.0f - t * t) * sig);\n"
            "''')\n\n"
            "@mx.custom_function\n"
            "def metal_vjp_mish(x: mx.array) -> mx.array:\n"
            "    sh = x.shape; xf = mx.contiguous(x).reshape(-1); n = xf.size\n"
            "    tg = min(256, max(1, n)); grid = ((n + tg - 1) // tg) * tg\n"
            "    return _KF(inputs=[xf], grid=(grid, 1, 1), threadgroup=(tg, 1, 1), output_shapes=[(n,)], output_dtypes=[mx.float32])[0].reshape(sh)\n\n"
            "@metal_vjp_mish.vjp\n"
            "def _bwd(primals, cotangents, outputs):\n"
            "    sh = primals.shape; xf, df = mx.contiguous(primals).reshape(-1), mx.contiguous(cotangents).reshape(-1); n = xf.size\n"
            "    tg = min(256, max(1, n)); grid = ((n + tg - 1) // tg) * tg\n"
            "    return _KB(inputs=[xf, df], grid=(grid, 1, 1), threadgroup=(tg, 1, 1), output_shapes=[(n,)], output_dtypes=[mx.float32])[0].reshape(sh)\n"
        ),
        required_attrs=("custom_function", "vjp"),
    ))

    # 3. HardSwish
    def _t3() -> list[dict]:
        g = rng(1003)
        cases = []
        for shape in [(1,), (13, 29), (9, 43)]:
            x_np = g.uniform(-2.5, 2.5, size=shape).astype(np.float32)
            x = mx.array(x_np)
            ref = x * mx.clip(x + 3.0, 0.0, 6.0) / 6.0
            cases.append({
                "args": (x,), "expected": ref, "rtol": 1e-4, "atol": 1e-4,
                "min_parallel_work": int(np.prod(shape)),
                "grad_check": lambda fn, a=(x,): fd_check_args(fn, a, (0,)),
            })
        return cases

    tasks.append(TaskSpec(
        "tr_vjp_hard_swish", "train", "metal", "vjp_elem1", "metal_vjp_hard_swish",
        vjp_prompt(
            "tr_vjp_hard_swish", "metal_vjp_hard_swish(x: mx.array) -> mx.array",
            "Compute HardSwish `x * clamp(x + 3, 0, 6) / 6` on float32 `x` with Metal forward and `.vjp` backward.",
        ),
        _t3,
        (
            "import mlx.core as mx\n\n"
            "_KF = mx.fast.metal_kernel(name='tv_hsw_f', input_names=['x'], output_names=['out'], source='''\n"
            "uint i = thread_position_in_grid.x; if (i >= (uint)x_shape[0]) return;\n"
            "float v = x[i]; out[i] = v * metal::clamp(v + 3.0f, 0.0f, 6.0f) * (1.0f / 6.0f);\n"
            "''')\n"
            "_KB = mx.fast.metal_kernel(name='tv_hsw_b', input_names=['x', 'dy'], output_names=['dx'], source='''\n"
            "uint i = thread_position_in_grid.x; if (i >= (uint)x_shape[0]) return;\n"
            "float v = x[i];\n"
            "float g = (v <= -3.0f) ? 0.0f : ((v >= 3.0f) ? 1.0f : (2.0f * v + 3.0f) * (1.0f / 6.0f));\n"
            "dx[i] = dy[i] * g;\n"
            "''')\n\n"
            "@mx.custom_function\n"
            "def metal_vjp_hard_swish(x: mx.array) -> mx.array:\n"
            "    sh = x.shape; xf = mx.contiguous(x).reshape(-1); n = xf.size\n"
            "    tg = min(256, max(1, n)); grid = ((n + tg - 1) // tg) * tg\n"
            "    return _KF(inputs=[xf], grid=(grid, 1, 1), threadgroup=(tg, 1, 1), output_shapes=[(n,)], output_dtypes=[mx.float32])[0].reshape(sh)\n\n"
            "@metal_vjp_hard_swish.vjp\n"
            "def _bwd(primals, cotangents, outputs):\n"
            "    sh = primals.shape; xf, df = mx.contiguous(primals).reshape(-1), mx.contiguous(cotangents).reshape(-1); n = xf.size\n"
            "    tg = min(256, max(1, n)); grid = ((n + tg - 1) // tg) * tg\n"
            "    return _KB(inputs=[xf, df], grid=(grid, 1, 1), threadgroup=(tg, 1, 1), output_shapes=[(n,)], output_dtypes=[mx.float32])[0].reshape(sh)\n"
        ),
        required_attrs=("custom_function", "vjp"),
    ))

    # 4. ELU with scalar alpha
    def _t4() -> list[dict]:
        g = rng(1004)
        cases = []
        for shape, alpha in [((1,), 1.0), ((13, 29), 1.25), ((7, 37), 0.7)]:
            x = mx.array(_away_from_zero(g.standard_normal(shape) * 1.5))
            ref = mx.where(x > 0.0, x, alpha * (mx.exp(x) - 1.0))
            cases.append({
                "args": (x, alpha), "expected": ref, "rtol": 1e-4, "atol": 1e-4,
                "min_parallel_work": int(np.prod(shape)),
                "grad_check": lambda fn, a=(x, alpha): fd_check_args(fn, a, (0,)),
                "vjp_primals": [x],
                "vjp_wrap": lambda f, al=alpha: (lambda z: f(z, al)),
            })
        return cases

    tasks.append(TaskSpec(
        "tr_vjp_elu_alpha", "train", "metal", "vjp_elem1", "metal_vjp_elu",
        vjp_prompt(
            "tr_vjp_elu_alpha", "metal_vjp_elu(x: mx.array, alpha: float = 1.0) -> mx.array",
            "Compute ELU (`x` if `x > 0`, else `alpha * (exp(x) - 1)`) on float32 `x` with scalar `alpha`, differentiable wrt `x` via `@mx.custom_function` + Metal `.vjp`.",
        ),
        _t4,
        (
            "import mlx.core as mx\n\n"
            "_KF = mx.fast.metal_kernel(name='tv_elu_f', input_names=['x', 'cfg'], output_names=['out'], source='''\n"
            "uint i = thread_position_in_grid.x; if (i >= (uint)x_shape[0]) return;\n"
            "float v = x[i], a = cfg[0]; out[i] = (v > 0.0f) ? v : a * (metal::exp(v) - 1.0f);\n"
            "''')\n"
            "_KB = mx.fast.metal_kernel(name='tv_elu_b', input_names=['x', 'dy', 'cfg'], output_names=['dx'], source='''\n"
            "uint i = thread_position_in_grid.x; if (i >= (uint)x_shape[0]) return;\n"
            "float v = x[i], a = cfg[0]; dx[i] = dy[i] * ((v > 0.0f) ? 1.0f : a * metal::exp(v));\n"
            "''')\n\n"
            "def metal_vjp_elu(x: mx.array, alpha: float = 1.0) -> mx.array:\n"
            "    cfg = mx.array([float(alpha)], dtype=mx.float32)\n"
            "    @mx.custom_function\n"
            "    def _op(z):\n"
            "        sh = z.shape; zf = mx.contiguous(z).reshape(-1); n = zf.size\n"
            "        tg = min(256, max(1, n)); grid = ((n + tg - 1) // tg) * tg\n"
            "        return _KF(inputs=[zf, cfg], grid=(grid, 1, 1), threadgroup=(tg, 1, 1), output_shapes=[(n,)], output_dtypes=[mx.float32])[0].reshape(sh)\n"
            "    @_op.vjp\n"
            "    def _bwd(primals, cotangents, outputs):\n"
            "        sh = primals.shape; zf, df = mx.contiguous(primals).reshape(-1), mx.contiguous(cotangents).reshape(-1); n = zf.size\n"
            "        tg = min(256, max(1, n)); grid = ((n + tg - 1) // tg) * tg\n"
            "        return _KB(inputs=[zf, df, cfg], grid=(grid, 1, 1), threadgroup=(tg, 1, 1), output_shapes=[(n,)], output_dtypes=[mx.float32])[0].reshape(sh)\n"
            "    return _op(x)\n"
        ),
        required_attrs=("custom_function", "vjp"),
    ))

    # 5. Scaled asinh
    def _t5() -> list[dict]:
        g = rng(1005)
        cases = []
        for shape, sc in [((1,), 2.0), ((11, 29), 3.5), ((9, 41), 0.8)]:
            x = mx.array((g.standard_normal(shape) * 2.0).astype(np.float32))
            ref = sc * mx.arcsinh(x / sc)
            cases.append({
                "args": (x, sc), "expected": ref, "rtol": 1e-4, "atol": 1e-4,
                "min_parallel_work": int(np.prod(shape)),
                "grad_check": lambda fn, a=(x, sc): fd_check_args(fn, a, (0,)),
                "vjp_primals": [x],
                "vjp_wrap": lambda f, s=sc: (lambda z: f(z, s)),
            })
        return cases

    tasks.append(TaskSpec(
        "tr_vjp_asinh_scale", "train", "metal", "vjp_elem1", "metal_vjp_scaled_asinh",
        vjp_prompt(
            "tr_vjp_asinh_scale", "metal_vjp_scaled_asinh(x: mx.array, scale: float = 2.0) -> mx.array",
            "Compute `scale * asinh(x / scale)` on float32 `x` with positive scalar `scale`, differentiable wrt `x` via `@mx.custom_function` + Metal `.vjp`.",
        ),
        _t5,
        (
            "import mlx.core as mx\n\n"
            "_KF = mx.fast.metal_kernel(name='tv_asinh_f', input_names=['x', 'cfg'], output_names=['out'], source='''\n"
            "uint i = thread_position_in_grid.x; if (i >= (uint)x_shape[0]) return;\n"
            "float s = cfg[0]; out[i] = s * metal::asinh(x[i] / s);\n"
            "''')\n"
            "_KB = mx.fast.metal_kernel(name='tv_asinh_b', input_names=['x', 'dy', 'cfg'], output_names=['dx'], source='''\n"
            "uint i = thread_position_in_grid.x; if (i >= (uint)x_shape[0]) return;\n"
            "float u = x[i] / cfg[0]; dx[i] = dy[i] * metal::rsqrt(1.0f + u * u);\n"
            "''')\n\n"
            "def metal_vjp_scaled_asinh(x: mx.array, scale: float = 2.0) -> mx.array:\n"
            "    cfg = mx.array([float(scale)], dtype=mx.float32)\n"
            "    @mx.custom_function\n"
            "    def _op(z):\n"
            "        sh = z.shape; zf = mx.contiguous(z).reshape(-1); n = zf.size\n"
            "        tg = min(256, max(1, n)); grid = ((n + tg - 1) // tg) * tg\n"
            "        return _KF(inputs=[zf, cfg], grid=(grid, 1, 1), threadgroup=(tg, 1, 1), output_shapes=[(n,)], output_dtypes=[mx.float32])[0].reshape(sh)\n"
            "    @_op.vjp\n"
            "    def _bwd(primals, cotangents, outputs):\n"
            "        sh = primals.shape; zf, df = mx.contiguous(primals).reshape(-1), mx.contiguous(cotangents).reshape(-1); n = zf.size\n"
            "        tg = min(256, max(1, n)); grid = ((n + tg - 1) // tg) * tg\n"
            "        return _KB(inputs=[zf, df, cfg], grid=(grid, 1, 1), threadgroup=(tg, 1, 1), output_shapes=[(n,)], output_dtypes=[mx.float32])[0].reshape(sh)\n"
            "    return _op(x)\n"
        ),
        required_attrs=("custom_function", "vjp"),
    ))

    # 6. GeGLU (2-input)
    def _t6() -> list[dict]:
        g = rng(1006)
        cases = []
        for shape in [(1,), (11, 29), (7, 43)]:
            a = mx.array(g.standard_normal(shape).astype(np.float32))
            b = mx.array(g.standard_normal(shape).astype(np.float32))
            k = math.sqrt(2.0 / math.pi)
            ref = a * (0.5 * b * (1.0 + mx.tanh(k * (b + 0.044715 * b * b * b))))
            cases.append({
                "args": (a, b), "expected": ref, "rtol": 1e-4, "atol": 1e-4,
                "min_parallel_work": int(np.prod(shape)),
                "grad_check": lambda fn, ar=(a, b): fd_check_args(fn, ar, (0, 1)),
                "vjp_primals": [a, b],
            })
        return cases

    tasks.append(TaskSpec(
        "tr_vjp_geglu", "train", "metal", "vjp_elem2", "metal_vjp_geglu",
        vjp_prompt(
            "tr_vjp_geglu", "metal_vjp_geglu(a: mx.array, b: mx.array) -> mx.array",
            "Compute GeGLU `a * gelu_tanh(b)` on float32 `a`, `b` with Metal forward and `.vjp` returning `(da, db)`.",
        ),
        _t6,
        (
            "import mlx.core as mx\n\n"
            "_KF = mx.fast.metal_kernel(name='tv_geglu_f', input_names=['a', 'b'], output_names=['out'], source='''\n"
            "uint i = thread_position_in_grid.x; if (i >= (uint)a_shape[0]) return;\n"
            "float bv = b[i], k = 0.7978845608f;\n"
            "float g = 0.5f * bv * (1.0f + metal::tanh(k * (bv + 0.044715f * bv * bv * bv)));\n"
            "out[i] = a[i] * g;\n"
            "''')\n"
            "_KB = mx.fast.metal_kernel(name='tv_geglu_b', input_names=['a', 'b', 'dy'], output_names=['da', 'db'], source='''\n"
            "uint i = thread_position_in_grid.x; if (i >= (uint)a_shape[0]) return;\n"
            "float av = a[i], bv = b[i], dv = dy[i], k = 0.7978845608f;\n"
            "float u = k * (bv + 0.044715f * bv * bv * bv);\n"
            "float t = metal::tanh(u);\n"
            "float g = 0.5f * bv * (1.0f + t);\n"
            "float dg = 0.5f * (1.0f + t) + 0.5f * bv * (1.0f - t * t) * k * (1.0f + 3.0f * 0.044715f * bv * bv);\n"
            "da[i] = dv * g; db[i] = dv * av * dg;\n"
            "''')\n\n"
            "@mx.custom_function\n"
            "def metal_vjp_geglu(a: mx.array, b: mx.array) -> mx.array:\n"
            "    sh = a.shape; af, bf = mx.contiguous(a).reshape(-1), mx.contiguous(b).reshape(-1); n = af.size\n"
            "    tg = min(256, max(1, n)); grid = ((n + tg - 1) // tg) * tg\n"
            "    return _KF(inputs=[af, bf], grid=(grid, 1, 1), threadgroup=(tg, 1, 1), output_shapes=[(n,)], output_dtypes=[mx.float32])[0].reshape(sh)\n\n"
            "@metal_vjp_geglu.vjp\n"
            "def _bwd(primals, cotangents, outputs):\n"
            "    a, b = primals; sh = a.shape\n"
            "    af, bf, df = mx.contiguous(a).reshape(-1), mx.contiguous(b).reshape(-1), mx.contiguous(cotangents).reshape(-1); n = af.size\n"
            "    tg = min(256, max(1, n)); grid = ((n + tg - 1) // tg) * tg\n"
            "    da, db = _KB(inputs=[af, bf, df], grid=(grid, 1, 1), threadgroup=(tg, 1, 1), output_shapes=[(n,), (n,)], output_dtypes=[mx.float32, mx.float32])\n"
            "    return da.reshape(sh), db.reshape(sh)\n"
        ),
        required_attrs=("custom_function", "vjp"),
    ))

    # 7. ReGLU (2-input)
    def _t7() -> list[dict]:
        g = rng(1007)
        cases = []
        for shape in [(1,), (11, 29), (9, 37)]:
            a = mx.array(g.standard_normal(shape).astype(np.float32))
            b = mx.array(_away_from_zero(g.standard_normal(shape)))
            ref = a * mx.maximum(b, 0.0)
            cases.append({
                "args": (a, b), "expected": ref, "rtol": 1e-4, "atol": 1e-4,
                "min_parallel_work": int(np.prod(shape)),
                "grad_check": lambda fn, ar=(a, b): fd_check_args(fn, ar, (0, 1)),
                "vjp_primals": [a, b],
            })
        return cases

    tasks.append(TaskSpec(
        "tr_vjp_reglu", "train", "metal", "vjp_elem2", "metal_vjp_reglu",
        vjp_prompt(
            "tr_vjp_reglu", "metal_vjp_reglu(a: mx.array, b: mx.array) -> mx.array",
            "Compute ReGLU `a * max(b, 0)` on float32 `a`, `b` with Metal forward and `.vjp` returning `(da, db)`.",
        ),
        _t7,
        (
            "import mlx.core as mx\n\n"
            "_KF = mx.fast.metal_kernel(name='tv_reglu_f', input_names=['a', 'b'], output_names=['out'], source='''\n"
            "uint i = thread_position_in_grid.x; if (i >= (uint)a_shape[0]) return;\n"
            "out[i] = a[i] * metal::max(b[i], 0.0f);\n"
            "''')\n"
            "_KB = mx.fast.metal_kernel(name='tv_reglu_b', input_names=['a', 'b', 'dy'], output_names=['da', 'db'], source='''\n"
            "uint i = thread_position_in_grid.x; if (i >= (uint)a_shape[0]) return;\n"
            "float bv = b[i], dv = dy[i];\n"
            "da[i] = dv * metal::max(bv, 0.0f); db[i] = (bv > 0.0f) ? (dv * a[i]) : 0.0f;\n"
            "''')\n\n"
            "@mx.custom_function\n"
            "def metal_vjp_reglu(a: mx.array, b: mx.array) -> mx.array:\n"
            "    sh = a.shape; af, bf = mx.contiguous(a).reshape(-1), mx.contiguous(b).reshape(-1); n = af.size\n"
            "    tg = min(256, max(1, n)); grid = ((n + tg - 1) // tg) * tg\n"
            "    return _KF(inputs=[af, bf], grid=(grid, 1, 1), threadgroup=(tg, 1, 1), output_shapes=[(n,)], output_dtypes=[mx.float32])[0].reshape(sh)\n\n"
            "@metal_vjp_reglu.vjp\n"
            "def _bwd(primals, cotangents, outputs):\n"
            "    a, b = primals; sh = a.shape\n"
            "    af, bf, df = mx.contiguous(a).reshape(-1), mx.contiguous(b).reshape(-1), mx.contiguous(cotangents).reshape(-1); n = af.size\n"
            "    tg = min(256, max(1, n)); grid = ((n + tg - 1) // tg) * tg\n"
            "    da, db = _KB(inputs=[af, bf, df], grid=(grid, 1, 1), threadgroup=(tg, 1, 1), output_shapes=[(n,), (n,)], output_dtypes=[mx.float32, mx.float32])\n"
            "    return da.reshape(sh), db.reshape(sh)\n"
        ),
        required_attrs=("custom_function", "vjp"),
    ))

    # 8. Elementwise Huber loss (2-input + scalar delta)
    def _t8() -> list[dict]:
        g = rng(1008)
        cases = []
        for shape, delta in [((1,), 1.0), ((11, 29), 1.5), ((7, 37), 0.8)]:
            p = mx.array(g.standard_normal(shape).astype(np.float32) * 1.2)
            t = mx.array(g.standard_normal(shape).astype(np.float32) * 1.2)
            d = mx.abs(p - t)
            ref = mx.where(d <= delta, 0.5 * d * d, delta * (d - 0.5 * delta))
            cases.append({
                "args": (p, t, delta), "expected": ref, "rtol": 1e-4, "atol": 1e-4,
                "min_parallel_work": int(np.prod(shape)),
                "grad_check": lambda fn, ar=(p, t, delta): fd_check_args(fn, ar, (0, 1)),
                "vjp_primals": [p, t],
                "vjp_wrap": lambda f, dl=delta: (lambda a, b: f(a, b, dl)),
            })
        return cases

    tasks.append(TaskSpec(
        "tr_vjp_huber", "train", "metal", "vjp_elem2", "metal_vjp_huber_loss",
        vjp_prompt(
            "tr_vjp_huber", "metal_vjp_huber_loss(pred: mx.array, target: mx.array, delta: float = 1.0) -> mx.array",
            "Compute elementwise Huber loss (`0.5*(p-t)^2` when `|p-t| <= delta`, else `delta*(|p-t| - 0.5*delta)`) on float32 `pred`, `target` with Metal forward and `.vjp` returning `(d_pred, d_target)`.",
        ),
        _t8,
        (
            "import mlx.core as mx\n\n"
            "_KF = mx.fast.metal_kernel(name='tv_hub_f', input_names=['p', 't', 'cfg'], output_names=['out'], source='''\n"
            "uint i = thread_position_in_grid.x; if (i >= (uint)p_shape[0]) return;\n"
            "float d = metal::abs(p[i] - t[i]), dl = cfg[0];\n"
            "out[i] = (d <= dl) ? (0.5f * d * d) : (dl * (d - 0.5f * dl));\n"
            "''')\n"
            "_KB = mx.fast.metal_kernel(name='tv_hub_b', input_names=['p', 't', 'dy', 'cfg'], output_names=['dp', 'dt'], source='''\n"
            "uint i = thread_position_in_grid.x; if (i >= (uint)p_shape[0]) return;\n"
            "float diff = p[i] - t[i], dl = cfg[0];\n"
            "float g = dy[i] * metal::clamp(diff, -dl, dl);\n"
            "dp[i] = g; dt[i] = -g;\n"
            "''')\n\n"
            "def metal_vjp_huber_loss(pred: mx.array, target: mx.array, delta: float = 1.0) -> mx.array:\n"
            "    cfg = mx.array([float(delta)], dtype=mx.float32)\n"
            "    @mx.custom_function\n"
            "    def _op(p, t):\n"
            "        sh = p.shape; pf, tf = mx.contiguous(p).reshape(-1), mx.contiguous(t).reshape(-1); n = pf.size\n"
            "        tg = min(256, max(1, n)); grid = ((n + tg - 1) // tg) * tg\n"
            "        return _KF(inputs=[pf, tf, cfg], grid=(grid, 1, 1), threadgroup=(tg, 1, 1), output_shapes=[(n,)], output_dtypes=[mx.float32])[0].reshape(sh)\n"
            "    @_op.vjp\n"
            "    def _bwd(primals, cotangents, outputs):\n"
            "        p, t = primals; sh = p.shape\n"
            "        pf, tf, df = mx.contiguous(p).reshape(-1), mx.contiguous(t).reshape(-1), mx.contiguous(cotangents).reshape(-1); n = pf.size\n"
            "        tg = min(256, max(1, n)); grid = ((n + tg - 1) // tg) * tg\n"
            "        dp, dt = _KB(inputs=[pf, tf, df, cfg], grid=(grid, 1, 1), threadgroup=(tg, 1, 1), output_shapes=[(n,), (n,)], output_dtypes=[mx.float32, mx.float32])\n"
            "        return dp.reshape(sh), dt.reshape(sh)\n"
            "    return _op(pred, target)\n"
        ),
        required_attrs=("custom_function", "vjp"),
    ))

    # 9. Elementwise KL divergence in log space
    def _t9() -> list[dict]:
        g = rng(1009)
        cases = []
        for shape in [(1,), (11, 29), (7, 41)]:
            lp = mx.array(g.uniform(-3.0, -0.2, size=shape).astype(np.float32))
            lq = mx.array(g.uniform(-3.0, -0.2, size=shape).astype(np.float32))
            ref = mx.exp(lp) * (lp - lq)
            cases.append({
                "args": (lp, lq), "expected": ref, "rtol": 1e-4, "atol": 1e-4,
                "min_parallel_work": int(np.prod(shape)),
                "grad_check": lambda fn, ar=(lp, lq): fd_check_args(fn, ar, (0, 1)),
                "vjp_primals": [lp, lq],
            })
        return cases

    tasks.append(TaskSpec(
        "tr_vjp_kl_div", "train", "metal", "vjp_elem2", "metal_vjp_kl_div_elem",
        vjp_prompt(
            "tr_vjp_kl_div", "metal_vjp_kl_div_elem(log_p: mx.array, log_q: mx.array) -> mx.array",
            "Compute elementwise KL term `exp(log_p) * (log_p - log_q)` on float32 `log_p`, `log_q` with Metal forward and `.vjp` returning `(d_log_p, d_log_q)`.",
        ),
        _t9,
        (
            "import mlx.core as mx\n\n"
            "_KF = mx.fast.metal_kernel(name='tv_kl_f', input_names=['lp', 'lq'], output_names=['out'], source='''\n"
            "uint i = thread_position_in_grid.x; if (i >= (uint)lp_shape[0]) return;\n"
            "out[i] = metal::exp(lp[i]) * (lp[i] - lq[i]);\n"
            "''')\n"
            "_KB = mx.fast.metal_kernel(name='tv_kl_b', input_names=['lp', 'lq', 'dy'], output_names=['dlp', 'dlq'], source='''\n"
            "uint i = thread_position_in_grid.x; if (i >= (uint)lp_shape[0]) return;\n"
            "float p = metal::exp(lp[i]), dv = dy[i];\n"
            "dlp[i] = dv * p * (lp[i] - lq[i] + 1.0f); dlq[i] = -dv * p;\n"
            "''')\n\n"
            "@mx.custom_function\n"
            "def metal_vjp_kl_div_elem(log_p: mx.array, log_q: mx.array) -> mx.array:\n"
            "    sh = log_p.shape; af, bf = mx.contiguous(log_p).reshape(-1), mx.contiguous(log_q).reshape(-1); n = af.size\n"
            "    tg = min(256, max(1, n)); grid = ((n + tg - 1) // tg) * tg\n"
            "    return _KF(inputs=[af, bf], grid=(grid, 1, 1), threadgroup=(tg, 1, 1), output_shapes=[(n,)], output_dtypes=[mx.float32])[0].reshape(sh)\n\n"
            "@metal_vjp_kl_div_elem.vjp\n"
            "def _bwd(primals, cotangents, outputs):\n"
            "    lp, lq = primals; sh = lp.shape\n"
            "    af, bf, df = mx.contiguous(lp).reshape(-1), mx.contiguous(lq).reshape(-1), mx.contiguous(cotangents).reshape(-1); n = af.size\n"
            "    tg = min(256, max(1, n)); grid = ((n + tg - 1) // tg) * tg\n"
            "    da, db = _KB(inputs=[af, bf, df], grid=(grid, 1, 1), threadgroup=(tg, 1, 1), output_shapes=[(n,), (n,)], output_dtypes=[mx.float32, mx.float32])\n"
            "    return da.reshape(sh), db.reshape(sh)\n"
        ),
        required_attrs=("custom_function", "vjp"),
    ))

    # 10. Lerp (3-input)
    def _t10() -> list[dict]:
        g = rng(1010)
        cases = []
        for shape in [(1,), (11, 29), (7, 37)]:
            a = mx.array(g.standard_normal(shape).astype(np.float32))
            b = mx.array(g.standard_normal(shape).astype(np.float32))
            t = mx.array(g.uniform(0.0, 1.0, size=shape).astype(np.float32))
            ref = a + t * (b - a)
            cases.append({
                "args": (a, b, t), "expected": ref, "rtol": 1e-4, "atol": 1e-4,
                "min_parallel_work": int(np.prod(shape)),
                "grad_check": lambda fn, ar=(a, b, t): fd_check_args(fn, ar, (0, 1, 2)),
                "vjp_primals": [a, b, t],
            })
        return cases

    tasks.append(TaskSpec(
        "tr_vjp_lerp", "train", "metal", "vjp_elem3", "metal_vjp_lerp",
        vjp_prompt(
            "tr_vjp_lerp", "metal_vjp_lerp(a: mx.array, b: mx.array, t: mx.array) -> mx.array",
            "Compute linear interpolation `a + t * (b - a)` on float32 arrays `a`, `b`, `t` with Metal forward and `.vjp` returning `(da, db, dt)`.",
        ),
        _t10,
        (
            "import mlx.core as mx\n\n"
            "_KF = mx.fast.metal_kernel(name='tv_lerp_f', input_names=['a', 'b', 't'], output_names=['out'], source='''\n"
            "uint i = thread_position_in_grid.x; if (i >= (uint)a_shape[0]) return;\n"
            "out[i] = a[i] + t[i] * (b[i] - a[i]);\n"
            "''')\n"
            "_KB = mx.fast.metal_kernel(name='tv_lerp_b', input_names=['a', 'b', 't', 'dy'], output_names=['da', 'db', 'dt'], source='''\n"
            "uint i = thread_position_in_grid.x; if (i >= (uint)a_shape[0]) return;\n"
            "float dv = dy[i], tv = t[i];\n"
            "da[i] = dv * (1.0f - tv); db[i] = dv * tv; dt[i] = dv * (b[i] - a[i]);\n"
            "''')\n\n"
            "@mx.custom_function\n"
            "def metal_vjp_lerp(a: mx.array, b: mx.array, t: mx.array) -> mx.array:\n"
            "    sh = a.shape; af, bf, tf = mx.contiguous(a).reshape(-1), mx.contiguous(b).reshape(-1), mx.contiguous(t).reshape(-1); n = af.size\n"
            "    tg = min(256, max(1, n)); grid = ((n + tg - 1) // tg) * tg\n"
            "    return _KF(inputs=[af, bf, tf], grid=(grid, 1, 1), threadgroup=(tg, 1, 1), output_shapes=[(n,)], output_dtypes=[mx.float32])[0].reshape(sh)\n\n"
            "@metal_vjp_lerp.vjp\n"
            "def _bwd(primals, cotangents, outputs):\n"
            "    a, b, t = primals; sh = a.shape\n"
            "    af, bf, tf, df = mx.contiguous(a).reshape(-1), mx.contiguous(b).reshape(-1), mx.contiguous(t).reshape(-1), mx.contiguous(cotangents).reshape(-1); n = af.size\n"
            "    tg = min(256, max(1, n)); grid = ((n + tg - 1) // tg) * tg\n"
            "    da, db, dt = _KB(inputs=[af, bf, tf, df], grid=(grid, 1, 1), threadgroup=(tg, 1, 1), output_shapes=[(n,), (n,), (n,)], output_dtypes=[mx.float32, mx.float32, mx.float32])\n"
            "    return da.reshape(sh), db.reshape(sh), dt.reshape(sh)\n"
        ),
        required_attrs=("custom_function", "vjp"),
    ))

    # 11. Scale + shift + SiLU (3-input)
    def _t11() -> list[dict]:
        g = rng(1011)
        cases = []
        for shape in [(1,), (11, 29), (7, 43)]:
            x = mx.array(g.standard_normal(shape).astype(np.float32))
            sc = mx.array(g.uniform(0.5, 1.5, size=shape).astype(np.float32))
            sh = mx.array(g.standard_normal(shape).astype(np.float32) * 0.5)
            z = x * sc + sh
            ref = z * mx.sigmoid(z)
            cases.append({
                "args": (x, sc, sh), "expected": ref, "rtol": 1e-4, "atol": 1e-4,
                "min_parallel_work": int(np.prod(shape)),
                "grad_check": lambda fn, ar=(x, sc, sh): fd_check_args(fn, ar, (0, 1, 2)),
                "vjp_primals": [x, sc, sh],
            })
        return cases

    tasks.append(TaskSpec(
        "tr_vjp_scale_shift_silu", "train", "metal", "vjp_elem3", "metal_vjp_affine_silu",
        vjp_prompt(
            "tr_vjp_scale_shift_silu", "metal_vjp_affine_silu(x: mx.array, scale: mx.array, shift: mx.array) -> mx.array",
            "Compute fused `silu(x * scale + shift)` on float32 arrays of matching shape with Metal forward and `.vjp` returning `(dx, dscale, dshift)`.",
        ),
        _t11,
        (
            "import mlx.core as mx\n\n"
            "_KF = mx.fast.metal_kernel(name='tv_ass_f', input_names=['x', 'sc', 'sh'], output_names=['out'], source='''\n"
            "uint i = thread_position_in_grid.x; if (i >= (uint)x_shape[0]) return;\n"
            "float z = x[i] * sc[i] + sh[i]; out[i] = z / (1.0f + metal::exp(-z));\n"
            "''')\n"
            "_KB = mx.fast.metal_kernel(name='tv_ass_b', input_names=['x', 'sc', 'sh', 'dy'], output_names=['dx', 'dsc', 'dsh'], source='''\n"
            "uint i = thread_position_in_grid.x; if (i >= (uint)x_shape[0]) return;\n"
            "float xv = x[i], sv = sc[i], z = xv * sv + sh[i];\n"
            "float sig = 1.0f / (1.0f + metal::exp(-z));\n"
            "float dz = dy[i] * sig * (1.0f + z * (1.0f - sig));\n"
            "dx[i] = dz * sv; dsc[i] = dz * xv; dsh[i] = dz;\n"
            "''')\n\n"
            "@mx.custom_function\n"
            "def metal_vjp_affine_silu(x: mx.array, scale: mx.array, shift: mx.array) -> mx.array:\n"
            "    sp = x.shape; xf, sf, bf = mx.contiguous(x).reshape(-1), mx.contiguous(scale).reshape(-1), mx.contiguous(shift).reshape(-1); n = xf.size\n"
            "    tg = min(256, max(1, n)); grid = ((n + tg - 1) // tg) * tg\n"
            "    return _KF(inputs=[xf, sf, bf], grid=(grid, 1, 1), threadgroup=(tg, 1, 1), output_shapes=[(n,)], output_dtypes=[mx.float32])[0].reshape(sp)\n\n"
            "@metal_vjp_affine_silu.vjp\n"
            "def _bwd(primals, cotangents, outputs):\n"
            "    x, sc, sh = primals; sp = x.shape\n"
            "    xf, sf, bf, df = mx.contiguous(x).reshape(-1), mx.contiguous(sc).reshape(-1), mx.contiguous(sh).reshape(-1), mx.contiguous(cotangents).reshape(-1); n = xf.size\n"
            "    tg = min(256, max(1, n)); grid = ((n + tg - 1) // tg) * tg\n"
            "    dx, dsc, dsh = _KB(inputs=[xf, sf, bf, df], grid=(grid, 1, 1), threadgroup=(tg, 1, 1), output_shapes=[(n,), (n,), (n,)], output_dtypes=[mx.float32, mx.float32, mx.float32])\n"
            "    return dx.reshape(sp), dsc.reshape(sp), dsh.reshape(sp)\n"
        ),
        required_attrs=("custom_function", "vjp"),
    ))

    # 12. Residual + GELU (2-input)
    def _t12() -> list[dict]:
        g = rng(1012)
        cases = []
        for shape in [(1,), (13, 29), (7, 41)]:
            x = mx.array(g.standard_normal(shape).astype(np.float32))
            r = mx.array(g.standard_normal(shape).astype(np.float32))
            k = math.sqrt(2.0 / math.pi)
            ref = r + 0.5 * x * (1.0 + mx.tanh(k * (x + 0.044715 * x * x * x)))
            cases.append({
                "args": (x, r), "expected": ref, "rtol": 1e-4, "atol": 1e-4,
                "min_parallel_work": int(np.prod(shape)),
                "grad_check": lambda fn, ar=(x, r): fd_check_args(fn, ar, (0, 1)),
                "vjp_primals": [x, r],
            })
        return cases

    tasks.append(TaskSpec(
        "tr_vjp_residual_gelu", "train", "metal", "vjp_elem2", "metal_vjp_residual_gelu",
        vjp_prompt(
            "tr_vjp_residual_gelu", "metal_vjp_residual_gelu(x: mx.array, residual: mx.array) -> mx.array",
            "Compute `residual + gelu_tanh(x)` on float32 arrays with Metal forward and `.vjp` returning `(dx, d_residual)`.",
        ),
        _t12,
        (
            "import mlx.core as mx\n\n"
            "_KF = mx.fast.metal_kernel(name='tv_rg_f', input_names=['x', 'r'], output_names=['out'], source='''\n"
            "uint i = thread_position_in_grid.x; if (i >= (uint)x_shape[0]) return;\n"
            "float v = x[i], k = 0.7978845608f;\n"
            "out[i] = r[i] + 0.5f * v * (1.0f + metal::tanh(k * (v + 0.044715f * v * v * v)));\n"
            "''')\n"
            "_KB = mx.fast.metal_kernel(name='tv_rg_b', input_names=['x', 'dy'], output_names=['dx', 'dr'], source='''\n"
            "uint i = thread_position_in_grid.x; if (i >= (uint)x_shape[0]) return;\n"
            "float v = x[i], dv = dy[i], k = 0.7978845608f;\n"
            "float t = metal::tanh(k * (v + 0.044715f * v * v * v));\n"
            "float dg = 0.5f * (1.0f + t) + 0.5f * v * (1.0f - t * t) * k * (1.0f + 3.0f * 0.044715f * v * v);\n"
            "dx[i] = dv * dg; dr[i] = dv;\n"
            "''')\n\n"
            "@mx.custom_function\n"
            "def metal_vjp_residual_gelu(x: mx.array, residual: mx.array) -> mx.array:\n"
            "    sh = x.shape; xf, rf = mx.contiguous(x).reshape(-1), mx.contiguous(residual).reshape(-1); n = xf.size\n"
            "    tg = min(256, max(1, n)); grid = ((n + tg - 1) // tg) * tg\n"
            "    return _KF(inputs=[xf, rf], grid=(grid, 1, 1), threadgroup=(tg, 1, 1), output_shapes=[(n,)], output_dtypes=[mx.float32])[0].reshape(sh)\n\n"
            "@metal_vjp_residual_gelu.vjp\n"
            "def _bwd(primals, cotangents, outputs):\n"
            "    x, _r = primals; sh = x.shape\n"
            "    xf, df = mx.contiguous(x).reshape(-1), mx.contiguous(cotangents).reshape(-1); n = xf.size\n"
            "    tg = min(256, max(1, n)); grid = ((n + tg - 1) // tg) * tg\n"
            "    dx, dr = _KB(inputs=[xf, df], grid=(grid, 1, 1), threadgroup=(tg, 1, 1), output_shapes=[(n,), (n,)], output_dtypes=[mx.float32, mx.float32])\n"
            "    return dx.reshape(sh), dr.reshape(sh)\n"
        ),
        required_attrs=("custom_function", "vjp"),
    ))

    # 13. Sigmoid gating mul (3-input)
    def _t13() -> list[dict]:
        g = rng(1013)
        cases = []
        for shape in [(1,), (11, 29), (7, 43)]:
            x = mx.array(g.standard_normal(shape).astype(np.float32))
            gt = mx.array(g.standard_normal(shape).astype(np.float32))
            bi = mx.array(g.standard_normal(shape).astype(np.float32) * 0.5)
            ref = x * mx.sigmoid(gt + bi)
            cases.append({
                "args": (x, gt, bi), "expected": ref, "rtol": 1e-4, "atol": 1e-4,
                "min_parallel_work": int(np.prod(shape)),
                "grad_check": lambda fn, ar=(x, gt, bi): fd_check_args(fn, ar, (0, 1, 2)),
                "vjp_primals": [x, gt, bi],
            })
        return cases

    tasks.append(TaskSpec(
        "tr_vjp_gating_mul", "train", "metal", "vjp_elem3", "metal_vjp_sigmoid_gate",
        vjp_prompt(
            "tr_vjp_gating_mul", "metal_vjp_sigmoid_gate(x: mx.array, gate: mx.array, bias: mx.array) -> mx.array",
            "Compute `x * sigmoid(gate + bias)` on float32 arrays of matching shape with Metal forward and `.vjp` returning `(dx, dgate, dbias)`.",
        ),
        _t13,
        (
            "import mlx.core as mx\n\n"
            "_KF = mx.fast.metal_kernel(name='tv_sg_f', input_names=['x', 'g', 'b'], output_names=['out'], source='''\n"
            "uint i = thread_position_in_grid.x; if (i >= (uint)x_shape[0]) return;\n"
            "out[i] = x[i] / (1.0f + metal::exp(-(g[i] + b[i])));\n"
            "''')\n"
            "_KB = mx.fast.metal_kernel(name='tv_sg_b', input_names=['x', 'g', 'b', 'dy'], output_names=['dx', 'dg', 'db'], source='''\n"
            "uint i = thread_position_in_grid.x; if (i >= (uint)x_shape[0]) return;\n"
            "float s = 1.0f / (1.0f + metal::exp(-(g[i] + b[i]))), dv = dy[i];\n"
            "float dgb = dv * x[i] * s * (1.0f - s);\n"
            "dx[i] = dv * s; dg[i] = dgb; db[i] = dgb;\n"
            "''')\n\n"
            "@mx.custom_function\n"
            "def metal_vjp_sigmoid_gate(x: mx.array, gate: mx.array, bias: mx.array) -> mx.array:\n"
            "    sh = x.shape; xf, gf, bf = mx.contiguous(x).reshape(-1), mx.contiguous(gate).reshape(-1), mx.contiguous(bias).reshape(-1); n = xf.size\n"
            "    tg = min(256, max(1, n)); grid = ((n + tg - 1) // tg) * tg\n"
            "    return _KF(inputs=[xf, gf, bf], grid=(grid, 1, 1), threadgroup=(tg, 1, 1), output_shapes=[(n,)], output_dtypes=[mx.float32])[0].reshape(sh)\n\n"
            "@metal_vjp_sigmoid_gate.vjp\n"
            "def _bwd(primals, cotangents, outputs):\n"
            "    x, g, b = primals; sh = x.shape\n"
            "    xf, gf, bf, df = mx.contiguous(x).reshape(-1), mx.contiguous(g).reshape(-1), mx.contiguous(b).reshape(-1), mx.contiguous(cotangents).reshape(-1); n = xf.size\n"
            "    tg = min(256, max(1, n)); grid = ((n + tg - 1) // tg) * tg\n"
            "    dx, dg, db = _KB(inputs=[xf, gf, bf, df], grid=(grid, 1, 1), threadgroup=(tg, 1, 1), output_shapes=[(n,), (n,), (n,)], output_dtypes=[mx.float32, mx.float32, mx.float32])\n"
            "    return dx.reshape(sh), dg.reshape(sh), db.reshape(sh)\n"
        ),
        required_attrs=("custom_function", "vjp"),
    ))

    # 14. Row Softmax with temperature
    def _t14() -> list[dict]:
        g = rng(1014)
        cases = []
        for m, d, temp in [(1, 7, 1.0), (11, 64, 0.7), (7, 137, 1.5)]:
            x = mx.array((g.standard_normal((m, d)) * 2.0 + 50.0).astype(np.float32))
            ref = mx.softmax(x / temp, axis=-1)
            cases.append({
                "args": (x, temp), "expected": ref, "rtol": 1e-4, "atol": 1e-4,
                "min_parallel_work": m * d, "reduce_dim": d,
                "grad_check": lambda fn, ar=(x, temp): fd_check_args(fn, ar, (0,)),
                "vjp_primals": [x],
                "vjp_wrap": lambda f, tp=temp: (lambda z: f(z, tp)),
            })
        return cases

    tasks.append(TaskSpec(
        "tr_vjp_softmax_temp", "train", "metal", "vjp_reduce", "metal_vjp_softmax_temp",
        vjp_prompt(
            "tr_vjp_softmax_temp", "metal_vjp_softmax_temp(x: mx.array, temp: float = 1.0) -> mx.array",
            "Compute numerically stable row-wise `softmax(x / temp, axis=-1)` on float32 `(M, D)` using parallel SIMD/threadgroup reductions in both forward and `.vjp` backward.",
        ),
        _t14,
        (
            "import mlx.core as mx\n\n"
            "_KF = mx.fast.metal_kernel(name='tv_smt_f', input_names=['x', 'cfg'], output_names=['out'], source='''\n"
            "uint row = threadgroup_position_in_grid.x, lid = thread_position_in_threadgroup.x, tgs = threads_per_threadgroup.x;\n"
            "uint D = x_shape[1], base = row * D; float inv_t = 1.0f / cfg[0];\n"
            "float lm = -INFINITY;\n"
            "for (uint c = lid; c < D; c += tgs) lm = metal::max(lm, x[base + c] * inv_t);\n"
            "lm = simd_max(lm); threadgroup float sm[8]; uint sg = lid >> 5, lane = lid & 31, nsg = (tgs + 31) >> 5;\n"
            "if (lane == 0) sm[sg] = lm; threadgroup_barrier(mem_flags::mem_threadgroup);\n"
            "float gm = -INFINITY; for (uint i = 0; i < nsg; ++i) gm = metal::max(gm, sm[i]);\n"
            "threadgroup_barrier(mem_flags::mem_threadgroup);\n"
            "float ls = 0.0f; for (uint c = lid; c < D; c += tgs) ls += metal::exp(x[base + c] * inv_t - gm);\n"
            "ls = simd_sum(ls); if (lane == 0) sm[sg] = ls; threadgroup_barrier(mem_flags::mem_threadgroup);\n"
            "float gs = 0.0f; for (uint i = 0; i < nsg; ++i) gs += sm[i];\n"
            "for (uint c = lid; c < D; c += tgs) out[base + c] = metal::exp(x[base + c] * inv_t - gm) / gs;\n"
            "''')\n"
            "_KB = mx.fast.metal_kernel(name='tv_smt_b', input_names=['p', 'dy', 'cfg'], output_names=['dx'], source='''\n"
            "uint row = threadgroup_position_in_grid.x, lid = thread_position_in_threadgroup.x, tgs = threads_per_threadgroup.x;\n"
            "uint D = p_shape[1], base = row * D; float inv_t = 1.0f / cfg[0];\n"
            "float acc = 0.0f; for (uint c = lid; c < D; c += tgs) acc += p[base + c] * dy[base + c];\n"
            "acc = simd_sum(acc); threadgroup float sm[8]; uint sg = lid >> 5, lane = lid & 31, nsg = (tgs + 31) >> 5;\n"
            "if (lane == 0) sm[sg] = acc; threadgroup_barrier(mem_flags::mem_threadgroup);\n"
            "float dot = 0.0f; for (uint i = 0; i < nsg; ++i) dot += sm[i];\n"
            "for (uint c = lid; c < D; c += tgs) dx[base + c] = p[base + c] * (dy[base + c] - dot) * inv_t;\n"
            "''')\n\n"
            "def metal_vjp_softmax_temp(x: mx.array, temp: float = 1.0) -> mx.array:\n"
            "    cfg = mx.array([float(temp)], dtype=mx.float32)\n"
            "    @mx.custom_function\n"
            "    def _op(z):\n"
            "        zc = mx.contiguous(z); m, d = zc.shape; tg = min(256, max(32, ((d + 31) // 32) * 32))\n"
            "        return _KF(inputs=[zc, cfg], grid=(m * tg, 1, 1), threadgroup=(tg, 1, 1), output_shapes=[(m, d)], output_dtypes=[mx.float32])[0]\n"
            "    @_op.vjp\n"
            "    def _bwd(primals, cotangents, outputs):\n"
            "        pc, dc = mx.contiguous(outputs), mx.contiguous(cotangents); m, d = pc.shape; tg = min(256, max(32, ((d + 31) // 32) * 32))\n"
            "        return _KB(inputs=[pc, dc, cfg], grid=(m * tg, 1, 1), threadgroup=(tg, 1, 1), output_shapes=[(m, d)], output_dtypes=[mx.float32])[0]\n"
            "    return _op(x)\n"
        ),
        required_attrs=("custom_function", "vjp"),
        require_parallel_reduce=True,
        require_parallel_reduce_bwd=True,
    ))

    # 15. Row LogSoftmax
    def _t15() -> list[dict]:
        g = rng(1015)
        cases = []
        for m, d in [(1, 7), (11, 64), (7, 137)]:
            x = mx.array((g.standard_normal((m, d)) * 2.0 - 20.0).astype(np.float32))
            ref = x - mx.logsumexp(x, axis=-1, keepdims=True)
            cases.append({
                "args": (x,), "expected": ref, "rtol": 1e-4, "atol": 1e-4,
                "min_parallel_work": m * d, "reduce_dim": d,
                "grad_check": lambda fn, a=(x,): fd_check_args(fn, a, (0,), eps=5e-3),
            })
        return cases

    tasks.append(TaskSpec(
        "tr_vjp_log_softmax", "train", "metal", "vjp_reduce", "metal_vjp_log_softmax",
        vjp_prompt(
            "tr_vjp_log_softmax", "metal_vjp_log_softmax(x: mx.array) -> mx.array",
            "Compute numerically stable row-wise `log_softmax(x, axis=-1)` on float32 `(M, D)` using parallel SIMD/threadgroup reductions in both forward and `.vjp` backward.",
        ),
        _t15,
        (
            "import mlx.core as mx\n\n"
            "_KF = mx.fast.metal_kernel(name='tv_lsm_f', input_names=['x'], output_names=['out'], source='''\n"
            "uint row = threadgroup_position_in_grid.x, lid = thread_position_in_threadgroup.x, tgs = threads_per_threadgroup.x;\n"
            "uint D = x_shape[1], base = row * D;\n"
            "float lm = -INFINITY; for (uint c = lid; c < D; c += tgs) lm = metal::max(lm, x[base + c]);\n"
            "lm = simd_max(lm); threadgroup float sm[8]; uint sg = lid >> 5, lane = lid & 31, nsg = (tgs + 31) >> 5;\n"
            "if (lane == 0) sm[sg] = lm; threadgroup_barrier(mem_flags::mem_threadgroup);\n"
            "float gm = -INFINITY; for (uint i = 0; i < nsg; ++i) gm = metal::max(gm, sm[i]);\n"
            "threadgroup_barrier(mem_flags::mem_threadgroup);\n"
            "float ls = 0.0f; for (uint c = lid; c < D; c += tgs) ls += metal::exp(x[base + c] - gm);\n"
            "ls = simd_sum(ls); if (lane == 0) sm[sg] = ls; threadgroup_barrier(mem_flags::mem_threadgroup);\n"
            "float gs = 0.0f; for (uint i = 0; i < nsg; ++i) gs += sm[i];\n"
            "float lse = gm + metal::log(gs);\n"
            "for (uint c = lid; c < D; c += tgs) out[base + c] = x[base + c] - lse;\n"
            "''')\n"
            "_KB = mx.fast.metal_kernel(name='tv_lsm_b', input_names=['y', 'dy'], output_names=['dx'], source='''\n"
            "uint row = threadgroup_position_in_grid.x, lid = thread_position_in_threadgroup.x, tgs = threads_per_threadgroup.x;\n"
            "uint D = y_shape[1], base = row * D;\n"
            "float ls = 0.0f; for (uint c = lid; c < D; c += tgs) ls += dy[base + c];\n"
            "ls = simd_sum(ls); threadgroup float sm[8]; uint sg = lid >> 5, lane = lid & 31, nsg = (tgs + 31) >> 5;\n"
            "if (lane == 0) sm[sg] = ls; threadgroup_barrier(mem_flags::mem_threadgroup);\n"
            "float s = 0.0f; for (uint i = 0; i < nsg; ++i) s += sm[i];\n"
            "for (uint c = lid; c < D; c += tgs) dx[base + c] = dy[base + c] - metal::exp(y[base + c]) * s;\n"
            "''')\n\n"
            "@mx.custom_function\n"
            "def metal_vjp_log_softmax(x: mx.array) -> mx.array:\n"
            "    xc = mx.contiguous(x); m, d = xc.shape; tg = min(256, max(32, ((d + 31) // 32) * 32))\n"
            "    return _KF(inputs=[xc], grid=(m * tg, 1, 1), threadgroup=(tg, 1, 1), output_shapes=[(m, d)], output_dtypes=[mx.float32])[0]\n\n"
            "@metal_vjp_log_softmax.vjp\n"
            "def _bwd(primals, cotangents, outputs):\n"
            "    yc, dc = mx.contiguous(outputs), mx.contiguous(cotangents); m, d = yc.shape; tg = min(256, max(32, ((d + 31) // 32) * 32))\n"
            "    return _KB(inputs=[yc, dc], grid=(m * tg, 1, 1), threadgroup=(tg, 1, 1), output_shapes=[(m, d)], output_dtypes=[mx.float32])[0]\n"
        ),
        required_attrs=("custom_function", "vjp"),
        require_parallel_reduce=True,
        require_parallel_reduce_bwd=True,
    ))

    # 16. Row L2 Normalize
    def _t16() -> list[dict]:
        g = rng(1016)
        cases = []
        for m, d in [(1, 7), (11, 64), (7, 137)]:
            x = mx.array(g.standard_normal((m, d)).astype(np.float32))
            ref = x * mx.rsqrt(mx.sum(x * x, axis=-1, keepdims=True) + 1e-6)
            cases.append({
                "args": (x, 1e-6), "expected": ref, "rtol": 1e-4, "atol": 1e-4,
                "min_parallel_work": m * d, "reduce_dim": d,
                "grad_check": lambda fn, ar=(x, 1e-6): fd_check_args(fn, ar, (0,)),
                "vjp_primals": [x],
                "vjp_wrap": lambda f: (lambda z: f(z, 1e-6)),
            })
        return cases

    tasks.append(TaskSpec(
        "tr_vjp_l2_norm", "train", "metal", "vjp_reduce", "metal_vjp_l2_normalize",
        vjp_prompt(
            "tr_vjp_l2_norm", "metal_vjp_l2_normalize(x: mx.array, eps: float = 1e-6) -> mx.array",
            "Compute row-wise L2 normalization `x * rsqrt(sum(x^2) + eps)` on float32 `(M, D)` using parallel SIMD/threadgroup reductions in both forward and `.vjp`.",
        ),
        _t16,
        (
            "import mlx.core as mx\n\n"
            "_KF = mx.fast.metal_kernel(name='tv_l2_f', input_names=['x', 'cfg'], output_names=['out'], source='''\n"
            "uint row = threadgroup_position_in_grid.x, lid = thread_position_in_threadgroup.x, tgs = threads_per_threadgroup.x;\n"
            "uint D = x_shape[1], base = row * D;\n"
            "float acc = 0.0f; for (uint c = lid; c < D; c += tgs) { float v = x[base + c]; acc += v * v; }\n"
            "acc = simd_sum(acc); threadgroup float sm[8]; uint sg = lid >> 5, lane = lid & 31, nsg = (tgs + 31) >> 5;\n"
            "if (lane == 0) sm[sg] = acc; threadgroup_barrier(mem_flags::mem_threadgroup);\n"
            "float tot = 0.0f; for (uint i = 0; i < nsg; ++i) tot += sm[i];\n"
            "float inv = metal::rsqrt(tot + cfg[0]);\n"
            "for (uint c = lid; c < D; c += tgs) out[base + c] = x[base + c] * inv;\n"
            "''')\n"
            "_KB = mx.fast.metal_kernel(name='tv_l2_b', input_names=['x', 'dy', 'cfg'], output_names=['dx'], source='''\n"
            "uint row = threadgroup_position_in_grid.x, lid = thread_position_in_threadgroup.x, tgs = threads_per_threadgroup.x;\n"
            "uint D = x_shape[1], base = row * D;\n"
            "float sxx = 0.0f, sdx = 0.0f;\n"
            "for (uint c = lid; c < D; c += tgs) { float v = x[base + c]; sxx += v * v; sdx += dy[base + c] * v; }\n"
            "sxx = simd_sum(sxx); sdx = simd_sum(sdx);\n"
            "threadgroup float b1[8], b2[8]; uint sg = lid >> 5, lane = lid & 31, nsg = (tgs + 31) >> 5;\n"
            "if (lane == 0) { b1[sg] = sxx; b2[sg] = sdx; } threadgroup_barrier(mem_flags::mem_threadgroup);\n"
            "float t1 = 0.0f, t2 = 0.0f; for (uint i = 0; i < nsg; ++i) { t1 += b1[i]; t2 += b2[i]; }\n"
            "float inv = metal::rsqrt(t1 + cfg[0]); float inv3 = inv * inv * inv;\n"
            "for (uint c = lid; c < D; c += tgs) dx[base + c] = dy[base + c] * inv - x[base + c] * (t2 * inv3);\n"
            "''')\n\n"
            "def metal_vjp_l2_normalize(x: mx.array, eps: float = 1e-6) -> mx.array:\n"
            "    cfg = mx.array([float(eps)], dtype=mx.float32)\n"
            "    @mx.custom_function\n"
            "    def _op(z):\n"
            "        zc = mx.contiguous(z); m, d = zc.shape; tg = min(256, max(32, ((d + 31) // 32) * 32))\n"
            "        return _KF(inputs=[zc, cfg], grid=(m * tg, 1, 1), threadgroup=(tg, 1, 1), output_shapes=[(m, d)], output_dtypes=[mx.float32])[0]\n"
            "    @_op.vjp\n"
            "    def _bwd(primals, cotangents, outputs):\n"
            "        zc, dc = mx.contiguous(primals), mx.contiguous(cotangents); m, d = zc.shape; tg = min(256, max(32, ((d + 31) // 32) * 32))\n"
            "        return _KB(inputs=[zc, dc, cfg], grid=(m * tg, 1, 1), threadgroup=(tg, 1, 1), output_shapes=[(m, d)], output_dtypes=[mx.float32])[0]\n"
            "    return _op(x)\n"
        ),
        required_attrs=("custom_function", "vjp"),
        require_parallel_reduce=True,
        require_parallel_reduce_bwd=True,
    ))

    # 17. RMSNorm (differentiable wrt x)
    def _t17() -> list[dict]:
        g = rng(1017)
        cases = []
        for m, d in [(1, 7), (11, 64), (7, 137)]:
            x = mx.array(g.standard_normal((m, d)).astype(np.float32))
            w = mx.array(g.uniform(0.5, 1.5, size=(d,)).astype(np.float32))
            ref = mx.fast.rms_norm(x, w, 1e-6)
            cases.append({
                "args": (x, w, 1e-6), "expected": ref, "rtol": 1e-4, "atol": 1e-4,
                "min_parallel_work": m * d, "reduce_dim": d,
                "grad_check": lambda fn, ar=(x, w, 1e-6): fd_check_args(fn, ar, (0,)),
                "vjp_primals": [x],
                "vjp_wrap": lambda f, wt=w: (lambda z: f(z, wt, 1e-6)),
            })
        return cases

    tasks.append(TaskSpec(
        "tr_vjp_rmsnorm_x", "train", "metal", "vjp_reduce", "metal_vjp_rmsnorm_x",
        vjp_prompt(
            "tr_vjp_rmsnorm_x", "metal_vjp_rmsnorm_x(x: mx.array, weight: mx.array, eps: float = 1e-6) -> mx.array",
            "Compute row-wise RMSNorm `x * rsqrt(mean(x^2) + eps) * weight` on float32 `x` `(M, D)`, `weight` `(D,)` using parallel SIMD/threadgroup reductions in both forward and `.vjp` (differentiating wrt `x`).",
        ),
        _t17,
        (
            "import mlx.core as mx\n\n"
            "_KF = mx.fast.metal_kernel(name='tv_rms_f', input_names=['x', 'w', 'cfg'], output_names=['out'], source='''\n"
            "uint row = threadgroup_position_in_grid.x, lid = thread_position_in_threadgroup.x, tgs = threads_per_threadgroup.x;\n"
            "uint D = x_shape[1], base = row * D;\n"
            "float acc = 0.0f; for (uint c = lid; c < D; c += tgs) { float v = x[base + c]; acc += v * v; }\n"
            "acc = simd_sum(acc); threadgroup float sm[8]; uint sg = lid >> 5, lane = lid & 31, nsg = (tgs + 31) >> 5;\n"
            "if (lane == 0) sm[sg] = acc; threadgroup_barrier(mem_flags::mem_threadgroup);\n"
            "float tot = 0.0f; for (uint i = 0; i < nsg; ++i) tot += sm[i];\n"
            "float inv = metal::rsqrt(tot / (float)D + cfg[0]);\n"
            "for (uint c = lid; c < D; c += tgs) out[base + c] = x[base + c] * inv * w[c];\n"
            "''')\n"
            "_KB = mx.fast.metal_kernel(name='tv_rms_b', input_names=['x', 'w', 'dy', 'cfg'], output_names=['dx'], source='''\n"
            "uint row = threadgroup_position_in_grid.x, lid = thread_position_in_threadgroup.x, tgs = threads_per_threadgroup.x;\n"
            "uint D = x_shape[1], base = row * D;\n"
            "float sxx = 0.0f, sdx = 0.0f;\n"
            "for (uint c = lid; c < D; c += tgs) { float v = x[base + c]; sxx += v * v; sdx += dy[base + c] * w[c] * v; }\n"
            "sxx = simd_sum(sxx); sdx = simd_sum(sdx);\n"
            "threadgroup float b1[8], b2[8]; uint sg = lid >> 5, lane = lid & 31, nsg = (tgs + 31) >> 5;\n"
            "if (lane == 0) { b1[sg] = sxx; b2[sg] = sdx; } threadgroup_barrier(mem_flags::mem_threadgroup);\n"
            "float t1 = 0.0f, t2 = 0.0f; for (uint i = 0; i < nsg; ++i) { t1 += b1[i]; t2 += b2[i]; }\n"
            "float inv = metal::rsqrt(t1 / (float)D + cfg[0]); float coeff = (inv * inv) * (t2 / (float)D);\n"
            "for (uint c = lid; c < D; c += tgs) dx[base + c] = inv * (dy[base + c] * w[c] - x[base + c] * coeff);\n"
            "''')\n\n"
            "def metal_vjp_rmsnorm_x(x: mx.array, weight: mx.array, eps: float = 1e-6) -> mx.array:\n"
            "    wc = mx.contiguous(weight); cfg = mx.array([float(eps)], dtype=mx.float32)\n"
            "    @mx.custom_function\n"
            "    def _op(z):\n"
            "        zc = mx.contiguous(z); m, d = zc.shape; tg = min(256, max(32, ((d + 31) // 32) * 32))\n"
            "        return _KF(inputs=[zc, wc, cfg], grid=(m * tg, 1, 1), threadgroup=(tg, 1, 1), output_shapes=[(m, d)], output_dtypes=[mx.float32])[0]\n"
            "    @_op.vjp\n"
            "    def _bwd(primals, cotangents, outputs):\n"
            "        zc, dc = mx.contiguous(primals), mx.contiguous(cotangents); m, d = zc.shape; tg = min(256, max(32, ((d + 31) // 32) * 32))\n"
            "        return _KB(inputs=[zc, wc, dc, cfg], grid=(m * tg, 1, 1), threadgroup=(tg, 1, 1), output_shapes=[(m, d)], output_dtypes=[mx.float32])[0]\n"
            "    return _op(x)\n"
        ),
        required_attrs=("custom_function", "vjp"),
        require_parallel_reduce=True,
        require_parallel_reduce_bwd=True,
    ))

    # 18. Row soft-target cross-entropy
    def _t18() -> list[dict]:
        g = rng(1018)
        cases = []
        for m, d in [(1, 7), (11, 64), (7, 137)]:
            logits = mx.array((g.standard_normal((m, d)) * 2.0 + 30.0).astype(np.float32))
            probs = mx.softmax(mx.array(g.standard_normal((m, d)).astype(np.float32)), axis=-1)
            lsm = logits - mx.logsumexp(logits, axis=-1, keepdims=True)
            ref = -mx.sum(probs * lsm, axis=-1)
            cases.append({
                "args": (logits, probs), "expected": ref, "rtol": 1e-3, "atol": 1e-3,
                "min_parallel_work": m * d, "reduce_dim": d,
                "grad_check": lambda fn, ar=(logits, probs): fd_check_args(fn, ar, (0, 1)),
                "vjp_primals": [logits, probs],
            })
        return cases

    tasks.append(TaskSpec(
        "tr_vjp_cross_entropy_probs", "train", "metal", "vjp_reduce", "metal_vjp_soft_ce",
        vjp_prompt(
            "tr_vjp_cross_entropy_probs", "metal_vjp_soft_ce(logits: mx.array, targets: mx.array) -> mx.array",
            "Compute row-wise soft-target cross-entropy `-sum(targets * log_softmax(logits, axis=-1), axis=-1)` on float32 `(M, D)` returning `(M,)` using parallel SIMD/threadgroup reductions in both forward and `.vjp` returning `(d_logits, d_targets)`.",
        ),
        _t18,
        (
            "import mlx.core as mx\n\n"
            "_KF = mx.fast.metal_kernel(name='tv_sce_f', input_names=['x', 'q'], output_names=['out'], source='''\n"
            "uint row = threadgroup_position_in_grid.x, lid = thread_position_in_threadgroup.x, tgs = threads_per_threadgroup.x;\n"
            "uint D = x_shape[1], base = row * D;\n"
            "float lm = -INFINITY; for (uint c = lid; c < D; c += tgs) lm = metal::max(lm, x[base + c]);\n"
            "lm = simd_max(lm); threadgroup float sm[8]; uint sg = lid >> 5, lane = lid & 31, nsg = (tgs + 31) >> 5;\n"
            "if (lane == 0) sm[sg] = lm; threadgroup_barrier(mem_flags::mem_threadgroup);\n"
            "float gm = -INFINITY; for (uint i = 0; i < nsg; ++i) gm = metal::max(gm, sm[i]);\n"
            "threadgroup_barrier(mem_flags::mem_threadgroup);\n"
            "float le = 0.0f, lqx = 0.0f, lq = 0.0f;\n"
            "for (uint c = lid; c < D; c += tgs) { float v = x[base + c] - gm, qv = q[base + c]; le += metal::exp(v); lqx += qv * v; lq += qv; }\n"
            "le = simd_sum(le); lqx = simd_sum(lqx); lq = simd_sum(lq);\n"
            "threadgroup float b1[8], b2[8], b3[8];\n"
            "if (lane == 0) { b1[sg] = le; b2[sg] = lqx; b3[sg] = lq; } threadgroup_barrier(mem_flags::mem_threadgroup);\n"
            "if (lid == 0) { float te = 0.0f, tqx = 0.0f, tq = 0.0f; for (uint i = 0; i < nsg; ++i) { te += b1[i]; tqx += b2[i]; tq += b3[i]; } out[row] = tq * metal::log(te) - tqx; }\n"
            "''')\n"
            "_KB = mx.fast.metal_kernel(name='tv_sce_b', input_names=['x', 'q', 'dy'], output_names=['dx', 'dq'], source='''\n"
            "uint row = threadgroup_position_in_grid.x, lid = thread_position_in_threadgroup.x, tgs = threads_per_threadgroup.x;\n"
            "uint D = x_shape[1], base = row * D;\n"
            "float lm = -INFINITY; for (uint c = lid; c < D; c += tgs) lm = metal::max(lm, x[base + c]);\n"
            "lm = simd_max(lm); threadgroup float sm[8]; uint sg = lid >> 5, lane = lid & 31, nsg = (tgs + 31) >> 5;\n"
            "if (lane == 0) sm[sg] = lm; threadgroup_barrier(mem_flags::mem_threadgroup);\n"
            "float gm = -INFINITY; for (uint i = 0; i < nsg; ++i) gm = metal::max(gm, sm[i]);\n"
            "threadgroup_barrier(mem_flags::mem_threadgroup);\n"
            "float le = 0.0f, lq = 0.0f; for (uint c = lid; c < D; c += tgs) { le += metal::exp(x[base + c] - gm); lq += q[base + c]; }\n"
            "le = simd_sum(le); lq = simd_sum(lq); threadgroup float b1[8], b2[8];\n"
            "if (lane == 0) { b1[sg] = le; b2[sg] = lq; } threadgroup_barrier(mem_flags::mem_threadgroup);\n"
            "float te = 0.0f, tq = 0.0f; for (uint i = 0; i < nsg; ++i) { te += b1[i]; tq += b2[i]; }\n"
            "float lse = gm + metal::log(te), dv = dy[row];\n"
            "for (uint c = lid; c < D; c += tgs) { float lsm = x[base + c] - lse; float p = metal::exp(lsm); dx[base + c] = dv * (tq * p - q[base + c]); dq[base + c] = -dv * lsm; }\n"
            "''')\n\n"
            "@mx.custom_function\n"
            "def metal_vjp_soft_ce(logits: mx.array, targets: mx.array) -> mx.array:\n"
            "    xc, qc = mx.contiguous(logits), mx.contiguous(targets); m, d = xc.shape; tg = min(256, max(32, ((d + 31) // 32) * 32))\n"
            "    return _KF(inputs=[xc, qc], grid=(m * tg, 1, 1), threadgroup=(tg, 1, 1), output_shapes=[(m,)], output_dtypes=[mx.float32])[0]\n\n"
            "@metal_vjp_soft_ce.vjp\n"
            "def _bwd(primals, cotangents, outputs):\n"
            "    x, q = primals; xc, qc, dc = mx.contiguous(x), mx.contiguous(q), mx.contiguous(cotangents)\n"
            "    m, d = xc.shape; tg = min(256, max(32, ((d + 31) // 32) * 32))\n"
            "    dx, dq = _KB(inputs=[xc, qc, dc], grid=(m * tg, 1, 1), threadgroup=(tg, 1, 1), output_shapes=[(m, d), (m, d)], output_dtypes=[mx.float32, mx.float32])\n"
            "    return dx, dq\n"
        ),
        required_attrs=("custom_function", "vjp"),
        require_parallel_reduce=True,
        require_parallel_reduce_bwd=True,
    ))

    # 19. Row Variance
    def _t19() -> list[dict]:
        g = rng(1019)
        cases = []
        for m, d in [(1, 7), (11, 64), (7, 137)]:
            x = mx.array((g.standard_normal((m, d)) * 2.0 + 10.0).astype(np.float32))
            mu = mx.mean(x, axis=-1, keepdims=True)
            ref = mx.mean((x - mu) * (x - mu), axis=-1)
            cases.append({
                "args": (x,), "expected": ref, "rtol": 1e-4, "atol": 1e-4,
                "min_parallel_work": m * d, "reduce_dim": d,
                "grad_check": lambda fn, a=(x,): fd_check_args(fn, a, (0,)),
            })
        return cases

    tasks.append(TaskSpec(
        "tr_vjp_row_var", "train", "metal", "vjp_reduce", "metal_vjp_row_var",
        vjp_prompt(
            "tr_vjp_row_var", "metal_vjp_row_var(x: mx.array) -> mx.array",
            "Compute row-wise population variance `mean((x - mean(x))^2, axis=-1)` on float32 `(M, D)` returning `(M,)` using parallel SIMD/threadgroup reductions in both forward and `.vjp`.",
        ),
        _t19,
        (
            "import mlx.core as mx\n\n"
            "_KF = mx.fast.metal_kernel(name='tv_var_f', input_names=['x'], output_names=['out'], source='''\n"
            "uint row = threadgroup_position_in_grid.x, lid = thread_position_in_threadgroup.x, tgs = threads_per_threadgroup.x;\n"
            "uint D = x_shape[1], base = row * D;\n"
            "float ls = 0.0f; for (uint c = lid; c < D; c += tgs) ls += x[base + c];\n"
            "ls = simd_sum(ls); threadgroup float sm[8]; uint sg = lid >> 5, lane = lid & 31, nsg = (tgs + 31) >> 5;\n"
            "if (lane == 0) sm[sg] = ls; threadgroup_barrier(mem_flags::mem_threadgroup);\n"
            "float mu = 0.0f; for (uint i = 0; i < nsg; ++i) mu += sm[i]; mu /= (float)D;\n"
            "threadgroup_barrier(mem_flags::mem_threadgroup);\n"
            "float lv = 0.0f; for (uint c = lid; c < D; c += tgs) { float d = x[base + c] - mu; lv += d * d; }\n"
            "lv = simd_sum(lv); if (lane == 0) sm[sg] = lv; threadgroup_barrier(mem_flags::mem_threadgroup);\n"
            "if (lid == 0) { float tv = 0.0f; for (uint i = 0; i < nsg; ++i) tv += sm[i]; out[row] = tv / (float)D; }\n"
            "''')\n"
            "_KB = mx.fast.metal_kernel(name='tv_var_b', input_names=['x', 'dy'], output_names=['dx'], source='''\n"
            "uint row = threadgroup_position_in_grid.x, lid = thread_position_in_threadgroup.x, tgs = threads_per_threadgroup.x;\n"
            "uint D = x_shape[1], base = row * D;\n"
            "float ls = 0.0f; for (uint c = lid; c < D; c += tgs) ls += x[base + c];\n"
            "ls = simd_sum(ls); threadgroup float sm[8]; uint sg = lid >> 5, lane = lid & 31, nsg = (tgs + 31) >> 5;\n"
            "if (lane == 0) sm[sg] = ls; threadgroup_barrier(mem_flags::mem_threadgroup);\n"
            "float mu = 0.0f; for (uint i = 0; i < nsg; ++i) mu += sm[i]; mu /= (float)D;\n"
            "float sc = 2.0f * dy[row] / (float)D;\n"
            "for (uint c = lid; c < D; c += tgs) dx[base + c] = sc * (x[base + c] - mu);\n"
            "''')\n\n"
            "@mx.custom_function\n"
            "def metal_vjp_row_var(x: mx.array) -> mx.array:\n"
            "    xc = mx.contiguous(x); m, d = xc.shape; tg = min(256, max(32, ((d + 31) // 32) * 32))\n"
            "    return _KF(inputs=[xc], grid=(m * tg, 1, 1), threadgroup=(tg, 1, 1), output_shapes=[(m,)], output_dtypes=[mx.float32])[0]\n\n"
            "@metal_vjp_row_var.vjp\n"
            "def _bwd(primals, cotangents, outputs):\n"
            "    xc, dc = mx.contiguous(primals), mx.contiguous(cotangents); m, d = xc.shape; tg = min(256, max(32, ((d + 31) // 32) * 32))\n"
            "    return _KB(inputs=[xc, dc], grid=(m * tg, 1, 1), threadgroup=(tg, 1, 1), output_shapes=[(m, d)], output_dtypes=[mx.float32])[0]\n"
        ),
        required_attrs=("custom_function", "vjp"),
        require_parallel_reduce=True,
        require_parallel_reduce_bwd=True,
    ))

    # 20. Half-split RoPE forward + inverse-angle backward
    def _t20() -> list[dict]:
        g = rng(1020)
        cases = []
        for b, h, t, d, base, off in [(1, 2, 1, 16, 10000.0, 0), (2, 3, 7, 32, 10000.0, 5), (1, 2, 9, 64, 500000.0, 3)]:
            x = mx.array(g.standard_normal((b, h, t, d)).astype(np.float32))
            ref = mx.fast.rope(x, d, traditional=False, base=base, scale=1.0, offset=off)
            cases.append({
                "args": (x, base, off), "expected": ref, "rtol": 1e-4, "atol": 1e-4,
                "min_parallel_work": b * h * t * d,
                "grad_check": lambda fn, ar=(x, base, off): fd_check_args(fn, ar, (0,)),
                "vjp_primals": [x],
                "vjp_wrap": lambda f, bs=base, of=off: (lambda z: f(z, bs, of)),
            })
        return cases

    tasks.append(TaskSpec(
        "tr_vjp_rope_half", "train", "metal", "vjp_llm", "metal_vjp_rope_half",
        vjp_prompt(
            "tr_vjp_rope_half", "metal_vjp_rope_half(x: mx.array, base: float = 10000.0, offset: int = 0) -> mx.array",
            "Compute non-traditional (half-split) RoPE on float32 `(B, H, T, D)` (even `D`) with `base` and `offset`, differentiable wrt `x` via `@mx.custom_function` + Metal `.vjp` (inverse rotation).",
        ),
        _t20,
        (
            "import mlx.core as mx\n\n"
            "_KF = mx.fast.metal_kernel(name='tv_rph_f', input_names=['x', 'cfg', 'ob'], output_names=['out'], source='''\n"
            "uint idx = thread_position_in_grid.x;\n"
            "uint B = x_shape[0], H = x_shape[1], T = x_shape[2], D = x_shape[3], hd = D >> 1;\n"
            "if (idx >= B * H * T * hd) return;\n"
            "uint j = idx % hd, row = idx / hd, t = row % T;\n"
            "float th = (float)(t + (uint)ob[0]) * metal::pow(cfg[0], -2.0f * (float)j / (float)D);\n"
            "float cs = metal::cos(th), sn = metal::sin(th);\n"
            "float x0 = x[row * D + j], x1 = x[row * D + j + hd];\n"
            "out[row * D + j] = x0 * cs - x1 * sn; out[row * D + j + hd] = x0 * sn + x1 * cs;\n"
            "''')\n"
            "_KB = mx.fast.metal_kernel(name='tv_rph_b', input_names=['dy', 'cfg', 'ob'], output_names=['dx'], source='''\n"
            "uint idx = thread_position_in_grid.x;\n"
            "uint B = dy_shape[0], H = dy_shape[1], T = dy_shape[2], D = dy_shape[3], hd = D >> 1;\n"
            "if (idx >= B * H * T * hd) return;\n"
            "uint j = idx % hd, row = idx / hd, t = row % T;\n"
            "float th = (float)(t + (uint)ob[0]) * metal::pow(cfg[0], -2.0f * (float)j / (float)D);\n"
            "float cs = metal::cos(th), sn = metal::sin(th);\n"
            "float g0 = dy[row * D + j], g1 = dy[row * D + j + hd];\n"
            "dx[row * D + j] = g0 * cs + g1 * sn; dx[row * D + j + hd] = -g0 * sn + g1 * cs;\n"
            "''')\n\n"
            "def metal_vjp_rope_half(x: mx.array, base: float = 10000.0, offset: int = 0) -> mx.array:\n"
            "    cfg = mx.array([float(base)], dtype=mx.float32); ob = mx.array([int(offset)], dtype=mx.int32)\n"
            "    @mx.custom_function\n"
            "    def _op(z):\n"
            "        zc = mx.contiguous(z); n = zc.size // 2; tg = min(256, max(1, n)); grid = ((n + tg - 1) // tg) * tg\n"
            "        return _KF(inputs=[zc, cfg, ob], grid=(grid, 1, 1), threadgroup=(tg, 1, 1), output_shapes=[zc.shape], output_dtypes=[mx.float32])[0]\n"
            "    @_op.vjp\n"
            "    def _bwd(primals, cotangents, outputs):\n"
            "        dc = mx.contiguous(cotangents); n = dc.size // 2; tg = min(256, max(1, n)); grid = ((n + tg - 1) // tg) * tg\n"
            "        return _KB(inputs=[dc, cfg, ob], grid=(grid, 1, 1), threadgroup=(tg, 1, 1), output_shapes=[dc.shape], output_dtypes=[mx.float32])[0]\n"
            "    return _op(x)\n"
        ),
        required_attrs=("custom_function", "vjp"),
    ))

    # 21. Symmetric Q8 Straight-Through Estimator (STE) with clipped backward
    def _t21() -> list[dict]:
        g = rng(1021)
        cases = []
        for m, d, clip_v in [(1, 16, 1.5), (9, 64, 1.5), (7, 137, 2.0)]:
            x_np = (g.standard_normal((m, d)) * 1.2).astype(np.float32)
            sc = clip_v / 127.0
            xc = np.clip(x_np, -clip_v, clip_v)
            frac = np.abs(xc / sc - np.floor(xc / sc) - 0.5)
            in_range = np.abs(x_np) <= clip_v
            x_np = np.where(in_range & (frac < 0.02), np.clip(x_np + 0.05 * sc, -clip_v, clip_v), x_np).astype(np.float32)
            x = mx.array(x_np)
            xc = np.clip(x_np, -clip_v, clip_v)
            ref = np.rint(xc / sc).astype(np.float32) * sc
            cases.append({
                "args": (x, clip_v), "expected": mx.array(ref), "rtol": 1e-3, "atol": max(1e-4, 0.15 * sc),
                "min_parallel_work": m * d,
                "grad_check": lambda fn, z=x, cv=clip_v: _ste_grad_check(
                    lambda a, w, c=cv: mx.where(mx.abs(a) <= c, w, 0.0)
                )(lambda t: fn(t, cv), z),
                "vjp_primals": [x],
                "vjp_wrap": lambda f, cv=clip_v: (lambda z: f(z, cv)),
            })
        return cases

    tasks.append(TaskSpec(
        "tr_vjp_ste_q8", "train", "metal", "vjp_llm", "metal_vjp_ste_q8",
        vjp_prompt(
            "tr_vjp_ste_q8", "metal_vjp_ste_q8(x: mx.array, clip_val: float = 1.5) -> mx.array",
            "Compute symmetric 8-bit fake quantization with clipped Straight-Through Estimator (STE) on float32 `x`: forward computes `scale = clip_val / 127.0`, `y = rint(clamp(x, -clip_val, clip_val) / scale) * scale`; `.vjp` passes `dy` straight through where `|x| <= clip_val` and `0` outside.",
        ),
        _t21,
        (
            "import mlx.core as mx\n\n"
            "_KF = mx.fast.metal_kernel(name='tv_ste8_f', input_names=['x', 'cfg'], output_names=['out'], source='''\n"
            "uint i = thread_position_in_grid.x; if (i >= (uint)x_shape[0]) return;\n"
            "float cv = cfg[0], sc = cv / 127.0f;\n"
            "out[i] = metal::rint(metal::clamp(x[i], -cv, cv) / sc) * sc;\n"
            "''')\n"
            "_KB = mx.fast.metal_kernel(name='tv_ste8_b', input_names=['x', 'dy', 'cfg'], output_names=['dx'], source='''\n"
            "uint i = thread_position_in_grid.x; if (i >= (uint)x_shape[0]) return;\n"
            "dx[i] = (metal::abs(x[i]) <= cfg[0]) ? dy[i] : 0.0f;\n"
            "''')\n\n"
            "def metal_vjp_ste_q8(x: mx.array, clip_val: float = 1.5) -> mx.array:\n"
            "    cfg = mx.array([float(clip_val)], dtype=mx.float32)\n"
            "    @mx.custom_function\n"
            "    def _op(z):\n"
            "        sh = z.shape; zf = mx.contiguous(z).reshape(-1); n = zf.size\n"
            "        tg = min(256, max(1, n)); grid = ((n + tg - 1) // tg) * tg\n"
            "        return _KF(inputs=[zf, cfg], grid=(grid, 1, 1), threadgroup=(tg, 1, 1), output_shapes=[(n,)], output_dtypes=[mx.float32])[0].reshape(sh)\n"
            "    @_op.vjp\n"
            "    def _bwd(primals, cotangents, outputs):\n"
            "        sh = primals.shape; zf, df = mx.contiguous(primals).reshape(-1), mx.contiguous(cotangents).reshape(-1); n = zf.size\n"
            "        tg = min(256, max(1, n)); grid = ((n + tg - 1) // tg) * tg\n"
            "        return _KB(inputs=[zf, df, cfg], grid=(grid, 1, 1), threadgroup=(tg, 1, 1), output_shapes=[(n,)], output_dtypes=[mx.float32])[0].reshape(sh)\n"
            "    return _op(x)\n"
        ),
        required_attrs=("custom_function", "vjp"),
    ))

    # 22. Row Dot Product (2-input reduction)
    def _t22() -> list[dict]:
        g = rng(1022)
        cases = []
        for m, d in [(1, 7), (11, 64), (7, 137)]:
            a = mx.array(g.standard_normal((m, d)).astype(np.float32))
            b = mx.array(g.standard_normal((m, d)).astype(np.float32))
            ref = mx.sum(a * b, axis=-1)
            cases.append({
                "args": (a, b), "expected": ref, "rtol": 1e-4, "atol": 1e-4,
                "min_parallel_work": m * d, "reduce_dim": d,
                "grad_check": lambda fn, ar=(a, b): fd_check_args(fn, ar, (0, 1)),
                "vjp_primals": [a, b],
            })
        return cases

    tasks.append(TaskSpec(
        "tr_vjp_row_dot", "train", "metal", "vjp_reduce", "metal_vjp_row_dot",
        vjp_prompt(
            "tr_vjp_row_dot", "metal_vjp_row_dot(a: mx.array, b: mx.array) -> mx.array",
            "Compute row-wise dot product `sum(a * b, axis=-1)` on float32 `(M, D)` returning `(M,)` using parallel SIMD/threadgroup reduction in forward and Metal `.vjp` returning `(da, db)`.",
        ),
        _t22,
        (
            "import mlx.core as mx\n\n"
            "_KF = mx.fast.metal_kernel(name='tv_dot_f', input_names=['a', 'b'], output_names=['out'], source='''\n"
            "uint row = threadgroup_position_in_grid.x, lid = thread_position_in_threadgroup.x, tgs = threads_per_threadgroup.x;\n"
            "uint D = a_shape[1], base = row * D;\n"
            "float acc = 0.0f; for (uint c = lid; c < D; c += tgs) acc += a[base + c] * b[base + c];\n"
            "acc = simd_sum(acc); threadgroup float sm[8]; uint sg = lid >> 5, lane = lid & 31, nsg = (tgs + 31) >> 5;\n"
            "if (lane == 0) sm[sg] = acc; threadgroup_barrier(mem_flags::mem_threadgroup);\n"
            "if (lid == 0) { float t = 0.0f; for (uint i = 0; i < nsg; ++i) t += sm[i]; out[row] = t; }\n"
            "''')\n"
            "_KB = mx.fast.metal_kernel(name='tv_dot_b', input_names=['a', 'b', 'dy'], output_names=['da', 'db'], source='''\n"
            "uint idx = thread_position_in_grid.x; uint M = a_shape[0], D = a_shape[1];\n"
            "if (idx >= M * D) return;\n"
            "float dv = dy[idx / D]; da[idx] = dv * b[idx]; db[idx] = dv * a[idx];\n"
            "''')\n\n"
            "@mx.custom_function\n"
            "def metal_vjp_row_dot(a: mx.array, b: mx.array) -> mx.array:\n"
            "    ac, bc = mx.contiguous(a), mx.contiguous(b); m, d = ac.shape; tg = min(256, max(32, ((d + 31) // 32) * 32))\n"
            "    return _KF(inputs=[ac, bc], grid=(m * tg, 1, 1), threadgroup=(tg, 1, 1), output_shapes=[(m,)], output_dtypes=[mx.float32])[0]\n\n"
            "@metal_vjp_row_dot.vjp\n"
            "def _bwd(primals, cotangents, outputs):\n"
            "    a, b = primals; ac, bc, dc = mx.contiguous(a), mx.contiguous(b), mx.contiguous(cotangents)\n"
            "    m, d = ac.shape; n = m * d; tg = min(256, max(1, n)); grid = ((n + tg - 1) // tg) * tg\n"
            "    da, db = _KB(inputs=[ac, bc, dc], grid=(grid, 1, 1), threadgroup=(tg, 1, 1), output_shapes=[(m, d), (m, d)], output_dtypes=[mx.float32, mx.float32])\n"
            "    return da, db\n"
        ),
        required_attrs=("custom_function", "vjp"),
        require_parallel_reduce=True,
    ))

    # =========================================================================
    # DEV (5 Fused Metal Autograd Tasks)
    # =========================================================================

    # Dev 1. Beta-Swish
    def _d1() -> list[dict]:
        g = rng(1501)
        cases = []
        for shape, beta in [((1,), 1.5), ((11, 29), 0.75), ((7, 37), 2.0)]:
            x = mx.array(g.standard_normal(shape).astype(np.float32))
            ref = x * mx.sigmoid(beta * x)
            cases.append({
                "args": (x, beta), "expected": ref, "rtol": 1e-4, "atol": 1e-4,
                "min_parallel_work": int(np.prod(shape)),
                "grad_check": lambda fn, ar=(x, beta): fd_check_args(fn, ar, (0,)),
                "vjp_primals": [x],
                "vjp_wrap": lambda f, b=beta: (lambda z: f(z, b)),
            })
        return cases

    tasks.append(TaskSpec(
        "dev_vjp_swish_beta", "dev", "metal", "vjp_elem1", "metal_vjp_swish_beta",
        vjp_prompt(
            "dev_vjp_swish_beta", "metal_vjp_swish_beta(x: mx.array, beta: float = 1.5) -> mx.array",
            "Compute `x * sigmoid(beta * x)` on float32 `x` with scalar `beta`, differentiable wrt `x` via `@mx.custom_function` + Metal `.vjp`.",
        ),
        _d1,
        (
            "import mlx.core as mx\n\n"
            "_KF = mx.fast.metal_kernel(name='dv_swb_f', input_names=['x', 'cfg'], output_names=['out'], source='''\n"
            "uint i = thread_position_in_grid.x; if (i >= (uint)x_shape[0]) return;\n"
            "float v = x[i]; out[i] = v / (1.0f + metal::exp(-cfg[0] * v));\n"
            "''')\n"
            "_KB = mx.fast.metal_kernel(name='dv_swb_b', input_names=['x', 'dy', 'cfg'], output_names=['dx'], source='''\n"
            "uint i = thread_position_in_grid.x; if (i >= (uint)x_shape[0]) return;\n"
            "float v = x[i], b = cfg[0], s = 1.0f / (1.0f + metal::exp(-b * v));\n"
            "dx[i] = dy[i] * s * (1.0f + b * v * (1.0f - s));\n"
            "''')\n\n"
            "def metal_vjp_swish_beta(x: mx.array, beta: float = 1.5) -> mx.array:\n"
            "    cfg = mx.array([float(beta)], dtype=mx.float32)\n"
            "    @mx.custom_function\n"
            "    def _op(z):\n"
            "        sh = z.shape; zf = mx.contiguous(z).reshape(-1); n = zf.size\n"
            "        tg = min(256, max(1, n)); grid = ((n + tg - 1) // tg) * tg\n"
            "        return _KF(inputs=[zf, cfg], grid=(grid, 1, 1), threadgroup=(tg, 1, 1), output_shapes=[(n,)], output_dtypes=[mx.float32])[0].reshape(sh)\n"
            "    @_op.vjp\n"
            "    def _bwd(primals, cotangents, outputs):\n"
            "        sh = primals.shape; zf, df = mx.contiguous(primals).reshape(-1), mx.contiguous(cotangents).reshape(-1); n = zf.size\n"
            "        tg = min(256, max(1, n)); grid = ((n + tg - 1) // tg) * tg\n"
            "        return _KB(inputs=[zf, df, cfg], grid=(grid, 1, 1), threadgroup=(tg, 1, 1), output_shapes=[(n,)], output_dtypes=[mx.float32])[0].reshape(sh)\n"
            "    return _op(x)\n"
        ),
        required_attrs=("custom_function", "vjp"),
    ))

    # Dev 2. Tanh gate (2-input)
    def _d2() -> list[dict]:
        g = rng(1502)
        cases = []
        for shape in [(1,), (11, 29), (7, 43)]:
            a = mx.array(g.standard_normal(shape).astype(np.float32))
            b = mx.array(g.standard_normal(shape).astype(np.float32))
            ref = a * mx.tanh(b)
            cases.append({
                "args": (a, b), "expected": ref, "rtol": 1e-4, "atol": 1e-4,
                "min_parallel_work": int(np.prod(shape)),
                "grad_check": lambda fn, ar=(a, b): fd_check_args(fn, ar, (0, 1)),
                "vjp_primals": [a, b],
            })
        return cases

    tasks.append(TaskSpec(
        "dev_vjp_tanh_gate", "dev", "metal", "vjp_elem2", "metal_vjp_tanh_gate",
        vjp_prompt(
            "dev_vjp_tanh_gate", "metal_vjp_tanh_gate(a: mx.array, b: mx.array) -> mx.array",
            "Compute `a * tanh(b)` on float32 `a`, `b` with Metal forward and `.vjp` returning `(da, db)`.",
        ),
        _d2,
        (
            "import mlx.core as mx\n\n"
            "_KF = mx.fast.metal_kernel(name='dv_tg_f', input_names=['a', 'b'], output_names=['out'], source='''\n"
            "uint i = thread_position_in_grid.x; if (i >= (uint)a_shape[0]) return;\n"
            "out[i] = a[i] * metal::tanh(b[i]);\n"
            "''')\n"
            "_KB = mx.fast.metal_kernel(name='dv_tg_b', input_names=['a', 'b', 'dy'], output_names=['da', 'db'], source='''\n"
            "uint i = thread_position_in_grid.x; if (i >= (uint)a_shape[0]) return;\n"
            "float t = metal::tanh(b[i]), dv = dy[i];\n"
            "da[i] = dv * t; db[i] = dv * a[i] * (1.0f - t * t);\n"
            "''')\n\n"
            "@mx.custom_function\n"
            "def metal_vjp_tanh_gate(a: mx.array, b: mx.array) -> mx.array:\n"
            "    sh = a.shape; af, bf = mx.contiguous(a).reshape(-1), mx.contiguous(b).reshape(-1); n = af.size\n"
            "    tg = min(256, max(1, n)); grid = ((n + tg - 1) // tg) * tg\n"
            "    return _KF(inputs=[af, bf], grid=(grid, 1, 1), threadgroup=(tg, 1, 1), output_shapes=[(n,)], output_dtypes=[mx.float32])[0].reshape(sh)\n\n"
            "@metal_vjp_tanh_gate.vjp\n"
            "def _bwd(primals, cotangents, outputs):\n"
            "    a, b = primals; sh = a.shape\n"
            "    af, bf, df = mx.contiguous(a).reshape(-1), mx.contiguous(b).reshape(-1), mx.contiguous(cotangents).reshape(-1); n = af.size\n"
            "    tg = min(256, max(1, n)); grid = ((n + tg - 1) // tg) * tg\n"
            "    da, db = _KB(inputs=[af, bf, df], grid=(grid, 1, 1), threadgroup=(tg, 1, 1), output_shapes=[(n,), (n,)], output_dtypes=[mx.float32, mx.float32])\n"
            "    return da.reshape(sh), db.reshape(sh)\n"
        ),
        required_attrs=("custom_function", "vjp"),
    ))

    # Dev 3. LayerNorm (dx)
    def _d3() -> list[dict]:
        g = rng(1503)
        cases = []
        for m, d in [(1, 7), (11, 64), (7, 137)]:
            x = mx.array(g.standard_normal((m, d)).astype(np.float32))
            w = mx.array(g.uniform(0.5, 1.5, size=(d,)).astype(np.float32))
            b = mx.array(g.standard_normal((d,)).astype(np.float32) * 0.2)
            ref = mx.fast.layer_norm(x, w, b, 1e-5)
            cases.append({
                "args": (x, w, b, 1e-5), "expected": ref, "rtol": 1e-4, "atol": 1e-4,
                "min_parallel_work": m * d, "reduce_dim": d,
                "grad_check": lambda fn, ar=(x, w, b, 1e-5): fd_check_args(fn, ar, (0,)),
                "vjp_primals": [x],
                "vjp_wrap": lambda f, wt=w, bi=b: (lambda z: f(z, wt, bi, 1e-5)),
            })
        return cases

    tasks.append(TaskSpec(
        "dev_vjp_layernorm_x", "dev", "metal", "vjp_reduce", "metal_vjp_layernorm_x",
        vjp_prompt(
            "dev_vjp_layernorm_x", "metal_vjp_layernorm_x(x: mx.array, weight: mx.array, bias: mx.array, eps: float = 1e-5) -> mx.array",
            "Compute row-wise LayerNorm `(x - mean(x)) * rsqrt(var(x) + eps) * weight + bias` on float32 `(M, D)` using parallel SIMD/threadgroup reductions in both forward and `.vjp` (differentiating wrt `x`).",
        ),
        _d3,
        (
            "import mlx.core as mx\n\n"
            "_KF = mx.fast.metal_kernel(name='dv_ln_f', input_names=['x', 'w', 'b', 'cfg'], output_names=['out'], source='''\n"
            "uint row = threadgroup_position_in_grid.x, lid = thread_position_in_threadgroup.x, tgs = threads_per_threadgroup.x;\n"
            "uint D = x_shape[1], base = row * D;\n"
            "float ls = 0.0f; for (uint c = lid; c < D; c += tgs) ls += x[base + c];\n"
            "ls = simd_sum(ls); threadgroup float sm[8]; uint sg = lid >> 5, lane = lid & 31, nsg = (tgs + 31) >> 5;\n"
            "if (lane == 0) sm[sg] = ls; threadgroup_barrier(mem_flags::mem_threadgroup);\n"
            "float mu = 0.0f; for (uint i = 0; i < nsg; ++i) mu += sm[i]; mu /= (float)D;\n"
            "threadgroup_barrier(mem_flags::mem_threadgroup);\n"
            "float lv = 0.0f; for (uint c = lid; c < D; c += tgs) { float d = x[base + c] - mu; lv += d * d; }\n"
            "lv = simd_sum(lv); if (lane == 0) sm[sg] = lv; threadgroup_barrier(mem_flags::mem_threadgroup);\n"
            "float tv = 0.0f; for (uint i = 0; i < nsg; ++i) tv += sm[i];\n"
            "float inv = metal::rsqrt(tv / (float)D + cfg[0]);\n"
            "for (uint c = lid; c < D; c += tgs) out[base + c] = (x[base + c] - mu) * inv * w[c] + b[c];\n"
            "''')\n"
            "_KB = mx.fast.metal_kernel(name='dv_ln_b', input_names=['x', 'w', 'dy', 'cfg'], output_names=['dx'], source='''\n"
            "uint row = threadgroup_position_in_grid.x, lid = thread_position_in_threadgroup.x, tgs = threads_per_threadgroup.x;\n"
            "uint D = x_shape[1], base = row * D;\n"
            "float ls = 0.0f; for (uint c = lid; c < D; c += tgs) ls += x[base + c];\n"
            "ls = simd_sum(ls); threadgroup float sm[8]; uint sg = lid >> 5, lane = lid & 31, nsg = (tgs + 31) >> 5;\n"
            "if (lane == 0) sm[sg] = ls; threadgroup_barrier(mem_flags::mem_threadgroup);\n"
            "float mu = 0.0f; for (uint i = 0; i < nsg; ++i) mu += sm[i]; mu /= (float)D;\n"
            "threadgroup_barrier(mem_flags::mem_threadgroup);\n"
            "float lv = 0.0f, s1 = 0.0f, s2 = 0.0f;\n"
            "for (uint c = lid; c < D; c += tgs) { float d = x[base + c] - mu; float gw = dy[base + c] * w[c]; lv += d * d; s1 += gw; s2 += gw * d; }\n"
            "lv = simd_sum(lv); s1 = simd_sum(s1); s2 = simd_sum(s2);\n"
            "threadgroup float b0[8], b1[8], b2[8];\n"
            "if (lane == 0) { b0[sg] = lv; b1[sg] = s1; b2[sg] = s2; } threadgroup_barrier(mem_flags::mem_threadgroup);\n"
            "float tv = 0.0f, t1 = 0.0f, t2 = 0.0f; for (uint i = 0; i < nsg; ++i) { tv += b0[i]; t1 += b1[i]; t2 += b2[i]; }\n"
            "float inv = metal::rsqrt(tv / (float)D + cfg[0]);\n"
            "float m1 = t1 / (float)D, m2 = (t2 / (float)D) * inv * inv;\n"
            "for (uint c = lid; c < D; c += tgs) dx[base + c] = inv * (dy[base + c] * w[c] - m1 - (x[base + c] - mu) * m2);\n"
            "''')\n\n"
            "def metal_vjp_layernorm_x(x: mx.array, weight: mx.array, bias: mx.array, eps: float = 1e-5) -> mx.array:\n"
            "    wc, bc = mx.contiguous(weight), mx.contiguous(bias); cfg = mx.array([float(eps)], dtype=mx.float32)\n"
            "    @mx.custom_function\n"
            "    def _op(z):\n"
            "        zc = mx.contiguous(z); m, d = zc.shape; tg = min(256, max(32, ((d + 31) // 32) * 32))\n"
            "        return _KF(inputs=[zc, wc, bc, cfg], grid=(m * tg, 1, 1), threadgroup=(tg, 1, 1), output_shapes=[(m, d)], output_dtypes=[mx.float32])[0]\n"
            "    @_op.vjp\n"
            "    def _bwd(primals, cotangents, outputs):\n"
            "        zc, dc = mx.contiguous(primals), mx.contiguous(cotangents); m, d = zc.shape; tg = min(256, max(32, ((d + 31) // 32) * 32))\n"
            "        return _KB(inputs=[zc, wc, dc, cfg], grid=(m * tg, 1, 1), threadgroup=(tg, 1, 1), output_shapes=[(m, d)], output_dtypes=[mx.float32])[0]\n"
            "    return _op(x)\n"
        ),
        required_attrs=("custom_function", "vjp"),
        require_parallel_reduce=True,
        require_parallel_reduce_bwd=True,
    ))

    # Dev 4. Row LogSumExp
    def _d4() -> list[dict]:
        g = rng(1504)
        cases = []
        for m, d in [(1, 7), (11, 64), (7, 137)]:
            x = mx.array((g.standard_normal((m, d)) * 2.0 + 60.0).astype(np.float32))
            ref = mx.logsumexp(x, axis=-1)
            cases.append({
                "args": (x,), "expected": ref, "rtol": 1e-4, "atol": 1e-4,
                "min_parallel_work": m * d, "reduce_dim": d,
                "grad_check": lambda fn, a=(x,): fd_check_args(fn, a, (0,)),
            })
        return cases

    tasks.append(TaskSpec(
        "dev_vjp_row_logsumexp", "dev", "metal", "vjp_reduce", "metal_vjp_row_logsumexp",
        vjp_prompt(
            "dev_vjp_row_logsumexp", "metal_vjp_row_logsumexp(x: mx.array) -> mx.array",
            "Compute numerically stable row-wise `logsumexp(x, axis=-1)` on float32 `(M, D)` returning `(M,)` using parallel SIMD/threadgroup reductions in forward and Metal `.vjp`.",
        ),
        _d4,
        (
            "import mlx.core as mx\n\n"
            "_KF = mx.fast.metal_kernel(name='dv_lse_f', input_names=['x'], output_names=['out'], source='''\n"
            "uint row = threadgroup_position_in_grid.x, lid = thread_position_in_threadgroup.x, tgs = threads_per_threadgroup.x;\n"
            "uint D = x_shape[1], base = row * D;\n"
            "float lm = -INFINITY; for (uint c = lid; c < D; c += tgs) lm = metal::max(lm, x[base + c]);\n"
            "lm = simd_max(lm); threadgroup float sm[8]; uint sg = lid >> 5, lane = lid & 31, nsg = (tgs + 31) >> 5;\n"
            "if (lane == 0) sm[sg] = lm; threadgroup_barrier(mem_flags::mem_threadgroup);\n"
            "float gm = -INFINITY; for (uint i = 0; i < nsg; ++i) gm = metal::max(gm, sm[i]);\n"
            "threadgroup_barrier(mem_flags::mem_threadgroup);\n"
            "float ls = 0.0f; for (uint c = lid; c < D; c += tgs) ls += metal::exp(x[base + c] - gm);\n"
            "ls = simd_sum(ls); if (lane == 0) sm[sg] = ls; threadgroup_barrier(mem_flags::mem_threadgroup);\n"
            "if (lid == 0) { float gs = 0.0f; for (uint i = 0; i < nsg; ++i) gs += sm[i]; out[row] = gm + metal::log(gs); }\n"
            "''')\n"
            "_KB = mx.fast.metal_kernel(name='dv_lse_b', input_names=['x', 'y', 'dy'], output_names=['dx'], source='''\n"
            "uint idx = thread_position_in_grid.x; uint M = x_shape[0], D = x_shape[1];\n"
            "if (idx >= M * D) return;\n"
            "uint row = idx / D; dx[idx] = dy[row] * metal::exp(x[idx] - y[row]);\n"
            "''')\n\n"
            "@mx.custom_function\n"
            "def metal_vjp_row_logsumexp(x: mx.array) -> mx.array:\n"
            "    xc = mx.contiguous(x); m, d = xc.shape; tg = min(256, max(32, ((d + 31) // 32) * 32))\n"
            "    return _KF(inputs=[xc], grid=(m * tg, 1, 1), threadgroup=(tg, 1, 1), output_shapes=[(m,)], output_dtypes=[mx.float32])[0]\n\n"
            "@metal_vjp_row_logsumexp.vjp\n"
            "def _bwd(primals, cotangents, outputs):\n"
            "    xc, yc, dc = mx.contiguous(primals), mx.contiguous(outputs), mx.contiguous(cotangents)\n"
            "    m, d = xc.shape; n = m * d; tg = min(256, max(1, n)); grid = ((n + tg - 1) // tg) * tg\n"
            "    return _KB(inputs=[xc, yc, dc], grid=(grid, 1, 1), threadgroup=(tg, 1, 1), output_shapes=[(m, d)], output_dtypes=[mx.float32])[0]\n"
        ),
        required_attrs=("custom_function", "vjp"),
        require_parallel_reduce=True,
    ))

    # Dev 5. Traditional interleaved RoPE
    def _d5() -> list[dict]:
        g = rng(1505)
        cases = []
        for b, h, t, d, base, off in [(1, 2, 1, 16, 10000.0, 0), (2, 3, 7, 32, 10000.0, 4)]:
            x = mx.array(g.standard_normal((b, h, t, d)).astype(np.float32))
            ref = mx.fast.rope(x, d, traditional=True, base=base, scale=1.0, offset=off)
            cases.append({
                "args": (x, base, off), "expected": ref, "rtol": 1e-4, "atol": 1e-4,
                "min_parallel_work": b * h * t * d,
                "grad_check": lambda fn, ar=(x, base, off): fd_check_args(fn, ar, (0,)),
                "vjp_primals": [x],
                "vjp_wrap": lambda f, bs=base, of=off: (lambda z: f(z, bs, of)),
            })
        return cases

    tasks.append(TaskSpec(
        "dev_vjp_rope_trad", "dev", "metal", "vjp_llm", "metal_vjp_rope_trad",
        vjp_prompt(
            "dev_vjp_rope_trad", "metal_vjp_rope_trad(x: mx.array, base: float = 10000.0, offset: int = 0) -> mx.array",
            "Compute traditional (interleaved even/odd pair) RoPE on float32 `(B, H, T, D)` (even `D`) with `base` and `offset`, differentiable wrt `x` via `@mx.custom_function` + Metal `.vjp`.",
        ),
        _d5,
        (
            "import mlx.core as mx\n\n"
            "_KF = mx.fast.metal_kernel(name='dv_rpt_f', input_names=['x', 'cfg', 'ob'], output_names=['out'], source='''\n"
            "uint idx = thread_position_in_grid.x;\n"
            "uint B = x_shape[0], H = x_shape[1], T = x_shape[2], D = x_shape[3], hd = D >> 1;\n"
            "if (idx >= B * H * T * hd) return;\n"
            "uint j = idx % hd, row = idx / hd, t = row % T;\n"
            "float th = (float)(t + (uint)ob[0]) * metal::pow(cfg[0], -2.0f * (float)j / (float)D);\n"
            "float cs = metal::cos(th), sn = metal::sin(th);\n"
            "float x0 = x[row * D + 2 * j], x1 = x[row * D + 2 * j + 1];\n"
            "out[row * D + 2 * j] = x0 * cs - x1 * sn; out[row * D + 2 * j + 1] = x0 * sn + x1 * cs;\n"
            "''')\n"
            "_KB = mx.fast.metal_kernel(name='dv_rpt_b', input_names=['dy', 'cfg', 'ob'], output_names=['dx'], source='''\n"
            "uint idx = thread_position_in_grid.x;\n"
            "uint B = dy_shape[0], H = dy_shape[1], T = dy_shape[2], D = dy_shape[3], hd = D >> 1;\n"
            "if (idx >= B * H * T * hd) return;\n"
            "uint j = idx % hd, row = idx / hd, t = row % T;\n"
            "float th = (float)(t + (uint)ob[0]) * metal::pow(cfg[0], -2.0f * (float)j / (float)D);\n"
            "float cs = metal::cos(th), sn = metal::sin(th);\n"
            "float g0 = dy[row * D + 2 * j], g1 = dy[row * D + 2 * j + 1];\n"
            "dx[row * D + 2 * j] = g0 * cs + g1 * sn; dx[row * D + 2 * j + 1] = -g0 * sn + g1 * cs;\n"
            "''')\n\n"
            "def metal_vjp_rope_trad(x: mx.array, base: float = 10000.0, offset: int = 0) -> mx.array:\n"
            "    cfg = mx.array([float(base)], dtype=mx.float32); ob = mx.array([int(offset)], dtype=mx.int32)\n"
            "    @mx.custom_function\n"
            "    def _op(z):\n"
            "        zc = mx.contiguous(z); n = zc.size // 2; tg = min(256, max(1, n)); grid = ((n + tg - 1) // tg) * tg\n"
            "        return _KF(inputs=[zc, cfg, ob], grid=(grid, 1, 1), threadgroup=(tg, 1, 1), output_shapes=[zc.shape], output_dtypes=[mx.float32])[0]\n"
            "    @_op.vjp\n"
            "    def _bwd(primals, cotangents, outputs):\n"
            "        dc = mx.contiguous(cotangents); n = dc.size // 2; tg = min(256, max(1, n)); grid = ((n + tg - 1) // tg) * tg\n"
            "        return _KB(inputs=[dc, cfg, ob], grid=(grid, 1, 1), threadgroup=(tg, 1, 1), output_shapes=[dc.shape], output_dtypes=[mx.float32])[0]\n"
            "    return _op(x)\n"
        ),
        required_attrs=("custom_function", "vjp"),
    ))

    return tasks
