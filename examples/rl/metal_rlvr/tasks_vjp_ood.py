"""Pillar 1 Locked OOD (18) Fused Metal Autograd tasks (@mx.custom_function + Metal .vjp)."""

from __future__ import annotations

import mlx.core as mx
import numpy as np

from .autograd_helpers import fd_check_args, vjp_prompt
from .prompts import TaskSpec, make_sliced_strided, make_strided_2d, rng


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


def get_vjp_ood_tasks() -> list[TaskSpec]:
    tasks: list[TaskSpec] = []

    # 1. Gemma-2 Softcap 30 (proven 0/3 base)
    def _o1() -> list[dict]:
        g = rng(2001)
        cases = []
        for shape in [(1,), (13, 37), (7, 64)]:
            x = mx.array((g.standard_normal(shape) * 15.0).astype(np.float32))
            ref = 30.0 * mx.tanh(x / 30.0)
            cases.append({
                "args": (x,), "expected": ref, "rtol": 1e-4, "atol": 1e-4,
                "min_parallel_work": int(np.prod(shape)),
                "grad_check": lambda fn, a=(x,): fd_check_args(fn, a, (0,)),
            })
        return cases

    tasks.append(TaskSpec(
        "ood_vjp_softcap", "test_ood", "metal", "ood_vjp_elem", "metal_custom_softcap_30",
        vjp_prompt(
            "ood_vjp_softcap", "metal_custom_softcap_30(x: mx.array) -> mx.array",
            "Compute logit softcap `30.0 * tanh(x / 30.0)` on float32 `x` with custom Metal forward and `.vjp` backward.",
        ),
        _o1,
        (
            "import mlx.core as mx\n\n"
            "_KF = mx.fast.metal_kernel(name='ov_sc_f', input_names=['x'], output_names=['out'], source='''\n"
            "uint i = thread_position_in_grid.x; if (i < (uint)x_shape[0]) out[i] = 30.0f * metal::tanh(x[i] / 30.0f);\n"
            "''')\n"
            "_KB = mx.fast.metal_kernel(name='ov_sc_b', input_names=['y', 'dy'], output_names=['dx'], source='''\n"
            "uint i = thread_position_in_grid.x; if (i >= (uint)y_shape[0]) return;\n"
            "float t = y[i] / 30.0f; dx[i] = dy[i] * (1.0f - t * t);\n"
            "''')\n\n"
            "@mx.custom_function\n"
            "def metal_custom_softcap_30(x: mx.array) -> mx.array:\n"
            "    sh = x.shape; xf = mx.contiguous(x).reshape(-1); n = xf.size\n"
            "    tg = min(256, max(1, n)); grid = ((n + tg - 1) // tg) * tg\n"
            "    return _KF(inputs=[xf], grid=(grid, 1, 1), threadgroup=(tg, 1, 1), output_shapes=[(n,)], output_dtypes=[mx.float32])[0].reshape(sh)\n\n"
            "@metal_custom_softcap_30.vjp\n"
            "def _bwd(primals, cotangents, outputs):\n"
            "    sh = outputs.shape; yf, df = mx.contiguous(outputs).reshape(-1), mx.contiguous(cotangents).reshape(-1); n = yf.size\n"
            "    tg = min(256, max(1, n)); grid = ((n + tg - 1) // tg) * tg\n"
            "    return _KB(inputs=[yf, df], grid=(grid, 1, 1), threadgroup=(tg, 1, 1), output_shapes=[(n,)], output_dtypes=[mx.float32])[0].reshape(sh)\n"
        ),
        required_attrs=("custom_function", "vjp"),
    ))

    # 2. SwiGLU (2-input, proven 0/3 -> 1/3 base)
    def _o2() -> list[dict]:
        g = rng(2002)
        cases = []
        for shape in [(1,), (13, 29), (7, 43)]:
            a = mx.array(g.standard_normal(shape).astype(np.float32))
            b = mx.array(g.standard_normal(shape).astype(np.float32))
            ref = (a * mx.sigmoid(a)) * b
            cases.append({
                "args": (a, b), "expected": ref, "rtol": 1e-4, "atol": 1e-4,
                "min_parallel_work": int(np.prod(shape)),
                "grad_check": lambda fn, ar=(a, b): fd_check_args(fn, ar, (0, 1)),
                "vjp_primals": [a, b],
            })
        return cases

    tasks.append(TaskSpec(
        "ood_vjp_swiglu", "test_ood", "metal", "ood_vjp_elem", "metal_custom_swiglu",
        vjp_prompt(
            "ood_vjp_swiglu", "metal_custom_swiglu(a: mx.array, b: mx.array) -> mx.array",
            "Compute SwiGLU `silu(a) * b` on float32 `a`, `b` with Metal forward and `.vjp` returning `(da, db)`.",
        ),
        _o2,
        (
            "import mlx.core as mx\n\n"
            "_KF = mx.fast.metal_kernel(name='ov_swg_f', input_names=['a', 'b'], output_names=['out'], source='''\n"
            "uint i = thread_position_in_grid.x; if (i >= (uint)a_shape[0]) return;\n"
            "float av = a[i]; out[i] = (av / (1.0f + metal::exp(-av))) * b[i];\n"
            "''')\n"
            "_KB = mx.fast.metal_kernel(name='ov_swg_b', input_names=['a', 'b', 'dy'], output_names=['da', 'db'], source='''\n"
            "uint i = thread_position_in_grid.x; if (i >= (uint)a_shape[0]) return;\n"
            "float av = a[i], bv = b[i], dv = dy[i], s = 1.0f / (1.0f + metal::exp(-av));\n"
            "da[i] = dv * bv * s * (1.0f + av * (1.0f - s)); db[i] = dv * av * s;\n"
            "''')\n\n"
            "@mx.custom_function\n"
            "def metal_custom_swiglu(a: mx.array, b: mx.array) -> mx.array:\n"
            "    sh = a.shape; af, bf = mx.contiguous(a).reshape(-1), mx.contiguous(b).reshape(-1); n = af.size\n"
            "    tg = min(256, max(1, n)); grid = ((n + tg - 1) // tg) * tg\n"
            "    return _KF(inputs=[af, bf], grid=(grid, 1, 1), threadgroup=(tg, 1, 1), output_shapes=[(n,)], output_dtypes=[mx.float32])[0].reshape(sh)\n\n"
            "@metal_custom_swiglu.vjp\n"
            "def _bwd(primals, cotangents, outputs):\n"
            "    a, b = primals; sh = a.shape\n"
            "    af, bf, df = mx.contiguous(a).reshape(-1), mx.contiguous(b).reshape(-1), mx.contiguous(cotangents).reshape(-1); n = af.size\n"
            "    tg = min(256, max(1, n)); grid = ((n + tg - 1) // tg) * tg\n"
            "    da, db = _KB(inputs=[af, bf, df], grid=(grid, 1, 1), threadgroup=(tg, 1, 1), output_shapes=[(n,), (n,)], output_dtypes=[mx.float32, mx.float32])\n"
            "    return da.reshape(sh), db.reshape(sh)\n"
        ),
        required_attrs=("custom_function", "vjp"),
    ))

    # 3. Cosine distance loss (2-input parallel reduction, proven 0/3 base)
    def _o3() -> list[dict]:
        g = rng(2003)
        cases = []
        for m, d in [(1, 7), (11, 64), (7, 137)]:
            a = mx.array(g.standard_normal((m, d)).astype(np.float32))
            b = mx.array(g.standard_normal((m, d)).astype(np.float32))
            ref = 1.0 - mx.sum(a * b, axis=-1) * mx.rsqrt(mx.sum(a * a, axis=-1) + 1e-8) * mx.rsqrt(mx.sum(b * b, axis=-1) + 1e-8)
            cases.append({
                "args": (a, b), "expected": ref, "rtol": 1e-4, "atol": 1e-4,
                "min_parallel_work": m * d, "reduce_dim": d,
                "grad_check": lambda fn, ar=(a, b): fd_check_args(fn, ar, (0, 1), rtol=2e-2, atol=5e-4),
                "vjp_primals": [a, b],
            })
        return cases

    tasks.append(TaskSpec(
        "ood_vjp_cosine_loss", "test_ood", "metal", "ood_vjp_reduce", "metal_custom_cosine_loss",
        vjp_prompt(
            "ood_vjp_cosine_loss", "metal_custom_cosine_loss(a: mx.array, b: mx.array) -> mx.array",
            "Compute row-wise cosine distance `1 - dot(a,b) / (sqrt(dot(a,a)+1e-8) * sqrt(dot(b,b)+1e-8))` on float32 `(M, D)` returning `(M,)` using parallel SIMD/threadgroup reductions in both forward and `.vjp` returning `(da, db)`.",
        ),
        _o3,
        (
            "import mlx.core as mx\n\n"
            "_KF = mx.fast.metal_kernel(name='ov_cos_f', input_names=['a', 'b'], output_names=['out'], source='''\n"
            "uint row = threadgroup_position_in_grid.x, lid = thread_position_in_threadgroup.x, tgs = threads_per_threadgroup.x;\n"
            "uint D = a_shape[1], base = row * D;\n"
            "float sab = 0.0f, saa = 0.0f, sbb = 0.0f;\n"
            "for (uint c = lid; c < D; c += tgs) { float va = a[base + c], vb = b[base + c]; sab += va * vb; saa += va * va; sbb += vb * vb; }\n"
            "sab = simd_sum(sab); saa = simd_sum(saa); sbb = simd_sum(sbb);\n"
            "threadgroup float b1[8], b2[8], b3[8]; uint sg = lid >> 5, lane = lid & 31, nsg = (tgs + 31) >> 5;\n"
            "if (lane == 0) { b1[sg] = sab; b2[sg] = saa; b3[sg] = sbb; } threadgroup_barrier(mem_flags::mem_threadgroup);\n"
            "if (lid == 0) { float t1 = 0.0f, t2 = 0.0f, t3 = 0.0f; for (uint i = 0; i < nsg; ++i) { t1 += b1[i]; t2 += b2[i]; t3 += b3[i]; } out[row] = 1.0f - t1 * metal::rsqrt(t2 + 1e-8f) * metal::rsqrt(t3 + 1e-8f); }\n"
            "''')\n"
            "_KB = mx.fast.metal_kernel(name='ov_cos_b', input_names=['a', 'b', 'dy'], output_names=['da', 'db'], source='''\n"
            "uint row = threadgroup_position_in_grid.x, lid = thread_position_in_threadgroup.x, tgs = threads_per_threadgroup.x;\n"
            "uint D = a_shape[1], base = row * D;\n"
            "float sab = 0.0f, saa = 0.0f, sbb = 0.0f;\n"
            "for (uint c = lid; c < D; c += tgs) { float va = a[base + c], vb = b[base + c]; sab += va * vb; saa += va * va; sbb += vb * vb; }\n"
            "sab = simd_sum(sab); saa = simd_sum(saa); sbb = simd_sum(sbb);\n"
            "threadgroup float b1[8], b2[8], b3[8]; uint sg = lid >> 5, lane = lid & 31, nsg = (tgs + 31) >> 5;\n"
            "if (lane == 0) { b1[sg] = sab; b2[sg] = saa; b3[sg] = sbb; } threadgroup_barrier(mem_flags::mem_threadgroup);\n"
            "float t1 = 0.0f, t2 = 0.0f, t3 = 0.0f; for (uint i = 0; i < nsg; ++i) { t1 += b1[i]; t2 += b2[i]; t3 += b3[i]; }\n"
            "float na2 = t2 + 1e-8f, nb2 = t3 + 1e-8f;\n"
            "float inv_a = metal::rsqrt(na2), inv_b = metal::rsqrt(nb2), inv_ab = inv_a * inv_b;\n"
            "float cosv = t1 * inv_ab, dv = -dy[row];\n"
            "for (uint c = lid; c < D; c += tgs) {\n"
            "    float va = a[base + c], vb = b[base + c];\n"
            "    da[base + c] = dv * (vb * inv_ab - va * (cosv / na2));\n"
            "    db[base + c] = dv * (va * inv_ab - vb * (cosv / nb2));\n"
            "}\n"
            "''')\n\n"
            "@mx.custom_function\n"
            "def metal_custom_cosine_loss(a: mx.array, b: mx.array) -> mx.array:\n"
            "    ac, bc = mx.contiguous(a), mx.contiguous(b); m, d = ac.shape; tg = min(256, max(32, ((d + 31) // 32) * 32))\n"
            "    return _KF(inputs=[ac, bc], grid=(m * tg, 1, 1), threadgroup=(tg, 1, 1), output_shapes=[(m,)], output_dtypes=[mx.float32])[0]\n\n"
            "@metal_custom_cosine_loss.vjp\n"
            "def _bwd(primals, cotangents, outputs):\n"
            "    a, b = primals; ac, bc, dc = mx.contiguous(a), mx.contiguous(b), mx.contiguous(cotangents)\n"
            "    m, d = ac.shape; tg = min(256, max(32, ((d + 31) // 32) * 32))\n"
            "    da, db = _KB(inputs=[ac, bc, dc], grid=(m * tg, 1, 1), threadgroup=(tg, 1, 1), output_shapes=[(m, d), (m, d)], output_dtypes=[mx.float32, mx.float32])\n"
            "    return da, db\n"
        ),
        required_attrs=("custom_function", "vjp"),
        require_parallel_reduce=True,
        require_parallel_reduce_bwd=True,
    ))

    # 4. Binary Focal Loss (gamma=2, proven 0/3 base)
    def _o4() -> list[dict]:
        g = rng(2004)
        cases = []
        for shape in [(1,), (13, 29), (7, 41)]:
            x = mx.array((g.standard_normal(shape) * 1.5).astype(np.float32))
            t = mx.array(g.integers(0, 2, size=shape).astype(np.float32))
            p = mx.sigmoid(x)
            pt = mx.where(t > 0.5, p, 1.0 - p)
            bce = mx.maximum(x, 0.0) - x * t + mx.log(1.0 + mx.exp(-mx.abs(x)))
            ref = (1.0 - pt) ** 2 * bce
            cases.append({
                "args": (x, t), "expected": ref, "rtol": 1e-4, "atol": 1e-4,
                "min_parallel_work": int(np.prod(shape)),
                "grad_check": lambda fn, ar=(x, t): fd_check_args(fn, ar, (0,)),
                "vjp_primals": [x, t], "vjp_active_outputs": (0,),
            })
        return cases

    tasks.append(TaskSpec(
        "ood_vjp_focal_loss", "test_ood", "metal", "ood_vjp_elem", "metal_custom_focal_loss",
        vjp_prompt(
            "ood_vjp_focal_loss", "metal_custom_focal_loss(logits: mx.array, targets: mx.array) -> mx.array",
            "Compute elementwise binary focal loss `gamma=2.0`: `(1 - p_t)^2 * BCE(logits, targets)` (`targets in {0, 1}`, `p = sigmoid(logits)`, `p_t = targets ? p : 1 - p`) with Metal forward and `.vjp` returning `(d_logits, zeros_like(targets))`.",
        ),
        _o4,
        (
            "import mlx.core as mx\n\n"
            "_KF = mx.fast.metal_kernel(name='ov_fl_f', input_names=['logits', 'targets'], output_names=['out'], source='''\n"
            "uint i = thread_position_in_grid.x; if (i >= (uint)logits_shape[0]) return;\n"
            "float x = logits[i], y = targets[i], p = 1.0f / (1.0f + metal::exp(-x));\n"
            "float pt = (y > 0.5f) ? p : (1.0f - p);\n"
            "float bce = metal::max(x, 0.0f) - x * y + metal::log(1.0f + metal::exp(-metal::abs(x)));\n"
            "float q = 1.0f - pt; out[i] = q * q * bce;\n"
            "''')\n"
            "_KB = mx.fast.metal_kernel(name='ov_fl_b', input_names=['logits', 'targets', 'dy'], output_names=['dx'], source='''\n"
            "uint i = thread_position_in_grid.x; if (i >= (uint)logits_shape[0]) return;\n"
            "float x = logits[i], y = targets[i], p = 1.0f / (1.0f + metal::exp(-x));\n"
            "float pt = (y > 0.5f) ? p : (1.0f - p);\n"
            "float bce = metal::max(x, 0.0f) - x * y + metal::log(1.0f + metal::exp(-metal::abs(x)));\n"
            "float q = 1.0f - pt, sgn = (y > 0.5f) ? 1.0f : -1.0f;\n"
            "dx[i] = dy[i] * sgn * (-2.0f * q * pt * (1.0f - pt) * bce - q * q * (1.0f - pt));\n"
            "''')\n\n"
            "@mx.custom_function\n"
            "def metal_custom_focal_loss(logits: mx.array, targets: mx.array) -> mx.array:\n"
            "    sh = logits.shape; xf, yf = mx.contiguous(logits).reshape(-1), mx.contiguous(targets).reshape(-1); n = xf.size\n"
            "    tg = min(256, max(1, n)); grid = ((n + tg - 1) // tg) * tg\n"
            "    return _KF(inputs=[xf, yf], grid=(grid, 1, 1), threadgroup=(tg, 1, 1), output_shapes=[(n,)], output_dtypes=[mx.float32])[0].reshape(sh)\n\n"
            "@metal_custom_focal_loss.vjp\n"
            "def _bwd(primals, cotangents, outputs):\n"
            "    logits, targets = primals; sh = logits.shape\n"
            "    xf, yf, df = mx.contiguous(logits).reshape(-1), mx.contiguous(targets).reshape(-1), mx.contiguous(cotangents).reshape(-1); n = xf.size\n"
            "    tg = min(256, max(1, n)); grid = ((n + tg - 1) // tg) * tg\n"
            "    dx = _KB(inputs=[xf, yf, df], grid=(grid, 1, 1), threadgroup=(tg, 1, 1), output_shapes=[(n,)], output_dtypes=[mx.float32])[0].reshape(sh)\n"
            "    return dx, mx.zeros_like(targets)\n"
        ),
        required_attrs=("custom_function", "vjp"),
    ))

    # 5. Full RMSNorm (BOTH dx AND dweight with atomic_outputs=True!)
    def _o5() -> list[dict]:
        g = rng(2005)
        cases = []
        for m, d in [(1, 7), (11, 64), (7, 137)]:
            x = mx.array(g.standard_normal((m, d)).astype(np.float32))
            w = mx.array(g.uniform(0.5, 1.5, size=(d,)).astype(np.float32))
            ref = mx.fast.rms_norm(x, w, 1e-6)
            cases.append({
                "args": (x, w), "expected": ref, "rtol": 1e-4, "atol": 1e-4,
                "min_parallel_work": m * d, "reduce_dim": d,
                "grad_check": lambda fn, ar=(x, w): fd_check_args(fn, ar, (0, 1)),
                "vjp_primals": [x, w],
            })
        return cases

    tasks.append(TaskSpec(
        "ood_vjp_rmsnorm_full", "test_ood", "metal", "ood_vjp_reduce", "metal_vjp_rmsnorm_full",
        vjp_prompt(
            "ood_vjp_rmsnorm_full", "metal_vjp_rmsnorm_full(x: mx.array, weight: mx.array) -> mx.array",
            "Compute row-wise RMSNorm `x * rsqrt(mean(x^2) + 1e-6) * weight` on float32 `x` `(M, D)`, `weight` `(D,)` with Metal forward and `.vjp` returning BOTH `(dx, dweight)` computed in Metal (e.g. using `atomic_outputs=True` or a second reduction kernel for `dweight`).",
        ),
        _o5,
        (
            "import mlx.core as mx\n\n"
            "_KF = mx.fast.metal_kernel(name='ov_rmsf_f', input_names=['x', 'w'], output_names=['out'], source='''\n"
            "uint row = threadgroup_position_in_grid.x, lid = thread_position_in_threadgroup.x, tgs = threads_per_threadgroup.x;\n"
            "uint D = x_shape[1], base = row * D;\n"
            "float acc = 0.0f; for (uint c = lid; c < D; c += tgs) { float v = x[base + c]; acc += v * v; }\n"
            "acc = simd_sum(acc); threadgroup float sm[8]; uint sg = lid >> 5, lane = lid & 31, nsg = (tgs + 31) >> 5;\n"
            "if (lane == 0) sm[sg] = acc; threadgroup_barrier(mem_flags::mem_threadgroup);\n"
            "float tot = 0.0f; for (uint i = 0; i < nsg; ++i) tot += sm[i];\n"
            "float inv = metal::rsqrt(tot / (float)D + 1e-6f);\n"
            "for (uint c = lid; c < D; c += tgs) out[base + c] = x[base + c] * inv * w[c];\n"
            "''')\n"
            "_KB_X = mx.fast.metal_kernel(name='ov_rmsf_bx', input_names=['x', 'w', 'dy'], output_names=['dx'], source='''\n"
            "uint row = threadgroup_position_in_grid.x, lid = thread_position_in_threadgroup.x, tgs = threads_per_threadgroup.x;\n"
            "uint D = x_shape[1], base = row * D;\n"
            "float sxx = 0.0f, sdx = 0.0f;\n"
            "for (uint c = lid; c < D; c += tgs) { float v = x[base + c]; sxx += v * v; sdx += dy[base + c] * w[c] * v; }\n"
            "sxx = simd_sum(sxx); sdx = simd_sum(sdx);\n"
            "threadgroup float b1[8], b2[8]; uint sg = lid >> 5, lane = lid & 31, nsg = (tgs + 31) >> 5;\n"
            "if (lane == 0) { b1[sg] = sxx; b2[sg] = sdx; } threadgroup_barrier(mem_flags::mem_threadgroup);\n"
            "float t1 = 0.0f, t2 = 0.0f; for (uint i = 0; i < nsg; ++i) { t1 += b1[i]; t2 += b2[i]; }\n"
            "float inv = metal::rsqrt(t1 / (float)D + 1e-6f); float coeff = (inv * inv) * (t2 / (float)D);\n"
            "for (uint c = lid; c < D; c += tgs) dx[base + c] = inv * (dy[base + c] * w[c] - x[base + c] * coeff);\n"
            "''')\n"
            "_KB_W = mx.fast.metal_kernel(name='ov_rmsf_bw', input_names=['x', 'dy'], output_names=['dw'], atomic_outputs=True, source='''\n"
            "uint row = threadgroup_position_in_grid.x, lid = thread_position_in_threadgroup.x, tgs = threads_per_threadgroup.x;\n"
            "uint D = x_shape[1], base = row * D;\n"
            "float sxx = 0.0f; for (uint c = lid; c < D; c += tgs) { float v = x[base + c]; sxx += v * v; }\n"
            "sxx = simd_sum(sxx); threadgroup float sm[8]; uint sg = lid >> 5, lane = lid & 31, nsg = (tgs + 31) >> 5;\n"
            "if (lane == 0) sm[sg] = sxx; threadgroup_barrier(mem_flags::mem_threadgroup);\n"
            "float t1 = 0.0f; for (uint i = 0; i < nsg; ++i) t1 += sm[i];\n"
            "float inv = metal::rsqrt(t1 / (float)D + 1e-6f);\n"
            "for (uint c = lid; c < D; c += tgs) atomic_fetch_add_explicit(&dw[c], dy[base + c] * x[base + c] * inv, memory_order_relaxed);\n"
            "''')\n\n"
            "@mx.custom_function\n"
            "def metal_vjp_rmsnorm_full(x: mx.array, weight: mx.array) -> mx.array:\n"
            "    xc, wc = mx.contiguous(x), mx.contiguous(weight); m, d = xc.shape; tg = min(256, max(32, ((d + 31) // 32) * 32))\n"
            "    return _KF(inputs=[xc, wc], grid=(m * tg, 1, 1), threadgroup=(tg, 1, 1), output_shapes=[(m, d)], output_dtypes=[mx.float32])[0]\n\n"
            "@metal_vjp_rmsnorm_full.vjp\n"
            "def _bwd(primals, cotangents, outputs):\n"
            "    x, w = primals; xc, wc, dc = mx.contiguous(x), mx.contiguous(w), mx.contiguous(cotangents)\n"
            "    m, d = xc.shape; tg = min(256, max(32, ((d + 31) // 32) * 32))\n"
            "    dx = _KB_X(inputs=[xc, wc, dc], grid=(m * tg, 1, 1), threadgroup=(tg, 1, 1), output_shapes=[(m, d)], output_dtypes=[mx.float32])[0]\n"
            "    dw = _KB_W(inputs=[xc, dc], grid=(m * tg, 1, 1), threadgroup=(tg, 1, 1), output_shapes=[(d,)], output_dtypes=[mx.float32], init_value=0.0)[0]\n"
            "    return dx, dw\n"
        ),
        required_attrs=("custom_function", "vjp"),
        require_parallel_reduce=True,
        require_parallel_reduce_bwd=True,
    ))

    # 6. Gated RMSNorm (Qwen3.5 / GDN idiom: rms_norm(x, w) * silu(g), bwd wrt x and g)
    def _o6() -> list[dict]:
        g = rng(2006)
        cases = []
        for m, d in [(1, 7), (11, 64), (7, 137)]:
            x = mx.array(g.standard_normal((m, d)).astype(np.float32))
            w = mx.array(g.uniform(0.5, 1.5, size=(d,)).astype(np.float32))
            gate = mx.array(g.standard_normal((m, d)).astype(np.float32))
            ref = mx.fast.rms_norm(x, w, 1e-6) * (gate * mx.sigmoid(gate))
            cases.append({
                "args": (x, w, gate), "expected": ref, "rtol": 1e-4, "atol": 1e-4,
                "min_parallel_work": m * d, "reduce_dim": d,
                "grad_check": lambda fn, ar=(x, w, gate): fd_check_args(fn, ar, (0, 2)),
                "vjp_primals": [x, gate],
                "vjp_wrap": lambda f, wt=w: (lambda z, gt: f(z, wt, gt)),
            })
        return cases

    tasks.append(TaskSpec(
        "ood_vjp_gated_rmsnorm", "test_ood", "metal", "ood_vjp_reduce", "metal_vjp_gated_rmsnorm",
        vjp_prompt(
            "ood_vjp_gated_rmsnorm", "metal_vjp_gated_rmsnorm(x: mx.array, weight: mx.array, gate: mx.array) -> mx.array",
            "Compute fused gated RMSNorm `rms_norm(x, weight, eps=1e-6) * silu(gate)` on float32 `x` `(M, D)`, `weight` `(D,)`, `gate` `(M, D)` with parallel SIMD/threadgroup Metal forward and `.vjp` differentiating wrt `x` and `gate`.",
        ),
        _o6,
        (
            "import mlx.core as mx\n\n"
            "_KF = mx.fast.metal_kernel(name='ov_grms_f', input_names=['x', 'w', 'g'], output_names=['out'], source='''\n"
            "uint row = threadgroup_position_in_grid.x, lid = thread_position_in_threadgroup.x, tgs = threads_per_threadgroup.x;\n"
            "uint D = x_shape[1], base = row * D;\n"
            "float acc = 0.0f; for (uint c = lid; c < D; c += tgs) { float v = x[base + c]; acc += v * v; }\n"
            "acc = simd_sum(acc); threadgroup float sm[8]; uint sg = lid >> 5, lane = lid & 31, nsg = (tgs + 31) >> 5;\n"
            "if (lane == 0) sm[sg] = acc; threadgroup_barrier(mem_flags::mem_threadgroup);\n"
            "float tot = 0.0f; for (uint i = 0; i < nsg; ++i) tot += sm[i];\n"
            "float inv = metal::rsqrt(tot / (float)D + 1e-6f);\n"
            "for (uint c = lid; c < D; c += tgs) { float gv = g[base + c]; out[base + c] = x[base + c] * inv * w[c] * (gv / (1.0f + metal::exp(-gv))); }\n"
            "''')\n"
            "_KB = mx.fast.metal_kernel(name='ov_grms_b', input_names=['x', 'w', 'g', 'dy'], output_names=['dx', 'dg'], source='''\n"
            "uint row = threadgroup_position_in_grid.x, lid = thread_position_in_threadgroup.x, tgs = threads_per_threadgroup.x;\n"
            "uint D = x_shape[1], base = row * D;\n"
            "float sxx = 0.0f, sdx = 0.0f;\n"
            "for (uint c = lid; c < D; c += tgs) {\n"
            "    float xv = x[base + c], gv = g[base + c], sgv = gv / (1.0f + metal::exp(-gv));\n"
            "    sxx += xv * xv; sdx += dy[base + c] * sgv * w[c] * xv;\n"
            "}\n"
            "sxx = simd_sum(sxx); sdx = simd_sum(sdx);\n"
            "threadgroup float b1[8], b2[8]; uint sg = lid >> 5, lane = lid & 31, nsg = (tgs + 31) >> 5;\n"
            "if (lane == 0) { b1[sg] = sxx; b2[sg] = sdx; } threadgroup_barrier(mem_flags::mem_threadgroup);\n"
            "float t1 = 0.0f, t2 = 0.0f; for (uint i = 0; i < nsg; ++i) { t1 += b1[i]; t2 += b2[i]; }\n"
            "float inv = metal::rsqrt(t1 / (float)D + 1e-6f), coeff = (inv * inv) * (t2 / (float)D);\n"
            "for (uint c = lid; c < D; c += tgs) {\n"
            "    float xv = x[base + c], gv = g[base + c], s = 1.0f / (1.0f + metal::exp(-gv));\n"
            "    float sgv = gv * s, dsg = s * (1.0f + gv * (1.0f - s));\n"
            "    float rn = xv * inv * w[c];\n"
            "    dx[base + c] = inv * (dy[base + c] * sgv * w[c] - xv * coeff);\n"
            "    dg[base + c] = dy[base + c] * rn * dsg;\n"
            "}\n"
            "''')\n\n"
            "def metal_vjp_gated_rmsnorm(x: mx.array, weight: mx.array, gate: mx.array) -> mx.array:\n"
            "    wc = mx.contiguous(weight)\n"
            "    @mx.custom_function\n"
            "    def _op(z, gt):\n"
            "        zc, gc = mx.contiguous(z), mx.contiguous(gt); m, d = zc.shape; tg = min(256, max(32, ((d + 31) // 32) * 32))\n"
            "        return _KF(inputs=[zc, wc, gc], grid=(m * tg, 1, 1), threadgroup=(tg, 1, 1), output_shapes=[(m, d)], output_dtypes=[mx.float32])[0]\n"
            "    @_op.vjp\n"
            "    def _bwd(primals, cotangents, outputs):\n"
            "        z, gt = primals; zc, gc, dc = mx.contiguous(z), mx.contiguous(gt), mx.contiguous(cotangents)\n"
            "        m, d = zc.shape; tg = min(256, max(32, ((d + 31) // 32) * 32))\n"
            "        dx, dg = _KB(inputs=[zc, wc, gc, dc], grid=(m * tg, 1, 1), threadgroup=(tg, 1, 1), output_shapes=[(m, d), (m, d)], output_dtypes=[mx.float32, mx.float32])\n"
            "        return dx, dg\n"
            "    return _op(x, gate)\n"
        ),
        required_attrs=("custom_function", "vjp"),
        require_parallel_reduce=True,
        require_parallel_reduce_bwd=True,
    ))

    # 7. Squared-ReLU GLU (Nemotron/Primer: relu(a)^2 * b)
    def _o7() -> list[dict]:
        g = rng(2007)
        cases = []
        for shape in [(1,), (13, 29), (7, 43)]:
            a = mx.array(_away_from_zero(g.standard_normal(shape)))
            b = mx.array(g.standard_normal(shape).astype(np.float32))
            r = mx.maximum(a, 0.0)
            ref = r * r * b
            cases.append({
                "args": (a, b), "expected": ref, "rtol": 1e-4, "atol": 1e-4,
                "min_parallel_work": int(np.prod(shape)),
                "grad_check": lambda fn, ar=(a, b): fd_check_args(fn, ar, (0, 1)),
                "vjp_primals": [a, b],
            })
        return cases

    tasks.append(TaskSpec(
        "ood_vjp_squared_relu_glu", "test_ood", "metal", "ood_vjp_elem", "metal_vjp_relu2_glu",
        vjp_prompt(
            "ood_vjp_squared_relu_glu", "metal_vjp_relu2_glu(a: mx.array, b: mx.array) -> mx.array",
            "Compute squared-ReLU GLU `max(a, 0)^2 * b` on float32 `a`, `b` with Metal forward and `.vjp` returning `(da, db)`.",
        ),
        _o7,
        (
            "import mlx.core as mx\n\n"
            "_KF = mx.fast.metal_kernel(name='ov_r2g_f', input_names=['a', 'b'], output_names=['out'], source='''\n"
            "uint i = thread_position_in_grid.x; if (i >= (uint)a_shape[0]) return;\n"
            "float r = metal::max(a[i], 0.0f); out[i] = r * r * b[i];\n"
            "''')\n"
            "_KB = mx.fast.metal_kernel(name='ov_r2g_b', input_names=['a', 'b', 'dy'], output_names=['da', 'db'], source='''\n"
            "uint i = thread_position_in_grid.x; if (i >= (uint)a_shape[0]) return;\n"
            "float r = metal::max(a[i], 0.0f), dv = dy[i];\n"
            "da[i] = dv * 2.0f * r * b[i]; db[i] = dv * r * r;\n"
            "''')\n\n"
            "@mx.custom_function\n"
            "def metal_vjp_relu2_glu(a: mx.array, b: mx.array) -> mx.array:\n"
            "    sh = a.shape; af, bf = mx.contiguous(a).reshape(-1), mx.contiguous(b).reshape(-1); n = af.size\n"
            "    tg = min(256, max(1, n)); grid = ((n + tg - 1) // tg) * tg\n"
            "    return _KF(inputs=[af, bf], grid=(grid, 1, 1), threadgroup=(tg, 1, 1), output_shapes=[(n,)], output_dtypes=[mx.float32])[0].reshape(sh)\n\n"
            "@metal_vjp_relu2_glu.vjp\n"
            "def _bwd(primals, cotangents, outputs):\n"
            "    a, b = primals; sh = a.shape\n"
            "    af, bf, df = mx.contiguous(a).reshape(-1), mx.contiguous(b).reshape(-1), mx.contiguous(cotangents).reshape(-1); n = af.size\n"
            "    tg = min(256, max(1, n)); grid = ((n + tg - 1) // tg) * tg\n"
            "    da, db = _KB(inputs=[af, bf, df], grid=(grid, 1, 1), threadgroup=(tg, 1, 1), output_shapes=[(n,), (n,)], output_dtypes=[mx.float32, mx.float32])\n"
            "    return da.reshape(sh), db.reshape(sh)\n"
        ),
        required_attrs=("custom_function", "vjp"),
    ))

    # 8. Charbonnier loss
    def _o8() -> list[dict]:
        g = rng(2008)
        cases = []
        for shape, eps in [((1,), 0.1), ((11, 29), 0.25), ((7, 37), 0.05)]:
            a = mx.array(g.standard_normal(shape).astype(np.float32))
            b = mx.array(g.standard_normal(shape).astype(np.float32))
            ref = mx.sqrt((a - b) * (a - b) + eps * eps) - eps
            cases.append({
                "args": (a, b, eps), "expected": ref, "rtol": 1e-4, "atol": 1e-4,
                "min_parallel_work": int(np.prod(shape)),
                "grad_check": lambda fn, ar=(a, b, eps): fd_check_args(fn, ar, (0, 1)),
                "vjp_primals": [a, b],
                "vjp_wrap": lambda f, ep=eps: (lambda u, v: f(u, v, ep)),
            })
        return cases

    tasks.append(TaskSpec(
        "ood_vjp_charbonnier", "test_ood", "metal", "ood_vjp_elem", "metal_vjp_charbonnier",
        vjp_prompt(
            "ood_vjp_charbonnier", "metal_vjp_charbonnier(a: mx.array, b: mx.array, eps: float = 0.1) -> mx.array",
            "Compute elementwise Charbonnier loss `sqrt((a - b)^2 + eps^2) - eps` on float32 `a`, `b` with Metal forward and `.vjp` returning `(da, db)`.",
        ),
        _o8,
        (
            "import mlx.core as mx\n\n"
            "_KF = mx.fast.metal_kernel(name='ov_ch_f', input_names=['a', 'b', 'cfg'], output_names=['out'], source='''\n"
            "uint i = thread_position_in_grid.x; if (i >= (uint)a_shape[0]) return;\n"
            "float d = a[i] - b[i], e = cfg[0]; out[i] = metal::sqrt(d * d + e * e) - e;\n"
            "''')\n"
            "_KB = mx.fast.metal_kernel(name='ov_ch_b', input_names=['a', 'b', 'dy', 'cfg'], output_names=['da', 'db'], source='''\n"
            "uint i = thread_position_in_grid.x; if (i >= (uint)a_shape[0]) return;\n"
            "float d = a[i] - b[i], e = cfg[0];\n"
            "float g = dy[i] * d * metal::rsqrt(d * d + e * e);\n"
            "da[i] = g; db[i] = -g;\n"
            "''')\n\n"
            "def metal_vjp_charbonnier(a: mx.array, b: mx.array, eps: float = 0.1) -> mx.array:\n"
            "    cfg = mx.array([float(eps)], dtype=mx.float32)\n"
            "    @mx.custom_function\n"
            "    def _op(u, v):\n"
            "        sh = u.shape; uf, vf = mx.contiguous(u).reshape(-1), mx.contiguous(v).reshape(-1); n = uf.size\n"
            "        tg = min(256, max(1, n)); grid = ((n + tg - 1) // tg) * tg\n"
            "        return _KF(inputs=[uf, vf, cfg], grid=(grid, 1, 1), threadgroup=(tg, 1, 1), output_shapes=[(n,)], output_dtypes=[mx.float32])[0].reshape(sh)\n"
            "    @_op.vjp\n"
            "    def _bwd(primals, cotangents, outputs):\n"
            "        u, v = primals; sh = u.shape\n"
            "        uf, vf, df = mx.contiguous(u).reshape(-1), mx.contiguous(v).reshape(-1), mx.contiguous(cotangents).reshape(-1); n = uf.size\n"
            "        tg = min(256, max(1, n)); grid = ((n + tg - 1) // tg) * tg\n"
            "        da, db = _KB(inputs=[uf, vf, df, cfg], grid=(grid, 1, 1), threadgroup=(tg, 1, 1), output_shapes=[(n,), (n,)], output_dtypes=[mx.float32, mx.float32])\n"
            "        return da.reshape(sh), db.reshape(sh)\n"
            "    return _op(a, b)\n"
        ),
        required_attrs=("custom_function", "vjp"),
    ))

    # 9. Cauchy robust loss
    def _o9() -> list[dict]:
        g = rng(2009)
        cases = []
        for shape, c_val in [((1,), 1.0), ((11, 29), 1.5), ((7, 37), 0.7)]:
            a = mx.array(g.standard_normal(shape).astype(np.float32))
            b = mx.array(g.standard_normal(shape).astype(np.float32))
            u = (a - b) / c_val
            ref = mx.log(1.0 + u * u)
            cases.append({
                "args": (a, b, c_val), "expected": ref, "rtol": 1e-4, "atol": 1e-4,
                "min_parallel_work": int(np.prod(shape)),
                "grad_check": lambda fn, ar=(a, b, c_val): fd_check_args(fn, ar, (0, 1)),
                "vjp_primals": [a, b],
                "vjp_wrap": lambda f, cv=c_val: (lambda u, v: f(u, v, cv)),
            })
        return cases

    tasks.append(TaskSpec(
        "ood_vjp_cauchy_loss", "test_ood", "metal", "ood_vjp_elem", "metal_vjp_cauchy_loss",
        vjp_prompt(
            "ood_vjp_cauchy_loss", "metal_vjp_cauchy_loss(a: mx.array, b: mx.array, c: float = 1.0) -> mx.array",
            "Compute elementwise Cauchy loss `log(1 + ((a - b) / c)^2)` on float32 `a`, `b` with Metal forward and `.vjp` returning `(da, db)`.",
        ),
        _o9,
        (
            "import mlx.core as mx\n\n"
            "_KF = mx.fast.metal_kernel(name='ov_cau_f', input_names=['a', 'b', 'cfg'], output_names=['out'], source='''\n"
            "uint i = thread_position_in_grid.x; if (i >= (uint)a_shape[0]) return;\n"
            "float u = (a[i] - b[i]) / cfg[0]; out[i] = metal::log(1.0f + u * u);\n"
            "''')\n"
            "_KB = mx.fast.metal_kernel(name='ov_cau_b', input_names=['a', 'b', 'dy', 'cfg'], output_names=['da', 'db'], source='''\n"
            "uint i = thread_position_in_grid.x; if (i >= (uint)a_shape[0]) return;\n"
            "float d = a[i] - b[i], c2 = cfg[0] * cfg[0];\n"
            "float g = dy[i] * (2.0f * d) / (c2 + d * d);\n"
            "da[i] = g; db[i] = -g;\n"
            "''')\n\n"
            "def metal_vjp_cauchy_loss(a: mx.array, b: mx.array, c: float = 1.0) -> mx.array:\n"
            "    cfg = mx.array([float(c)], dtype=mx.float32)\n"
            "    @mx.custom_function\n"
            "    def _op(u, v):\n"
            "        sh = u.shape; uf, vf = mx.contiguous(u).reshape(-1), mx.contiguous(v).reshape(-1); n = uf.size\n"
            "        tg = min(256, max(1, n)); grid = ((n + tg - 1) // tg) * tg\n"
            "        return _KF(inputs=[uf, vf, cfg], grid=(grid, 1, 1), threadgroup=(tg, 1, 1), output_shapes=[(n,)], output_dtypes=[mx.float32])[0].reshape(sh)\n"
            "    @_op.vjp\n"
            "    def _bwd(primals, cotangents, outputs):\n"
            "        u, v = primals; sh = u.shape\n"
            "        uf, vf, df = mx.contiguous(u).reshape(-1), mx.contiguous(v).reshape(-1), mx.contiguous(cotangents).reshape(-1); n = uf.size\n"
            "        tg = min(256, max(1, n)); grid = ((n + tg - 1) // tg) * tg\n"
            "        da, db = _KB(inputs=[uf, vf, df, cfg], grid=(grid, 1, 1), threadgroup=(tg, 1, 1), output_shapes=[(n,), (n,)], output_dtypes=[mx.float32, mx.float32])\n"
            "        return da.reshape(sh), db.reshape(sh)\n"
            "    return _op(a, b)\n"
        ),
        required_attrs=("custom_function", "vjp"),
    ))

    # 10. Row Jensen-Shannon Divergence between two logit rows
    def _o10() -> list[dict]:
        g = rng(2010)
        cases = []
        for m, d in [(1, 7), (9, 64), (5, 128)]:
            lp = mx.array(g.standard_normal((m, d)).astype(np.float32))
            lq = mx.array(g.standard_normal((m, d)).astype(np.float32))
            p = mx.softmax(lp, axis=-1)
            q = mx.softmax(lq, axis=-1)
            mid = 0.5 * (p + q)
            ref = 0.5 * mx.sum(p * mx.log(mx.maximum(p, 1e-12) / mx.maximum(mid, 1e-12)), axis=-1) + \
                  0.5 * mx.sum(q * mx.log(mx.maximum(q, 1e-12) / mx.maximum(mid, 1e-12)), axis=-1)
            cases.append({
                "args": (lp, lq), "expected": ref, "rtol": 1e-3, "atol": 1e-3,
                "min_parallel_work": m * d, "reduce_dim": d,
                "grad_check": lambda fn, ar=(lp, lq): fd_check_args(fn, ar, (0, 1), rtol=2e-2, atol=5e-4),
                "vjp_primals": [lp, lq],
            })
        return cases

    tasks.append(TaskSpec(
        "ood_vjp_js_div", "test_ood", "metal", "ood_vjp_reduce", "metal_vjp_js_div",
        vjp_prompt(
            "ood_vjp_js_div", "metal_vjp_js_div(p_logits: mx.array, q_logits: mx.array) -> mx.array",
            "Compute row-wise Jensen-Shannon divergence `0.5*KL(p||m) + 0.5*KL(q||m)` where `p=softmax(p_logits)`, `q=softmax(q_logits)`, `m=0.5*(p+q)` on float32 `(M, D)` returning `(M,)` using parallel SIMD/threadgroup reductions in both forward and `.vjp` returning `(d_p_logits, d_q_logits)`.",
        ),
        _o10,
        (
            "import mlx.core as mx\n\n"
            "_KF = mx.fast.metal_kernel(name='ov_js_f', input_names=['a', 'b'], output_names=['out'], source='''\n"
            "uint row = threadgroup_position_in_grid.x, lid = thread_position_in_threadgroup.x, tgs = threads_per_threadgroup.x;\n"
            "uint D = a_shape[1], base = row * D;\n"
            "float ma = -INFINITY, mb = -INFINITY;\n"
            "for (uint c = lid; c < D; c += tgs) { ma = metal::max(ma, a[base + c]); mb = metal::max(mb, b[base + c]); }\n"
            "ma = simd_max(ma); mb = simd_max(mb);\n"
            "threadgroup float b1[8], b2[8]; uint sg = lid >> 5, lane = lid & 31, nsg = (tgs + 31) >> 5;\n"
            "if (lane == 0) { b1[sg] = ma; b2[sg] = mb; } threadgroup_barrier(mem_flags::mem_threadgroup);\n"
            "float ga = -INFINITY, gb = -INFINITY; for (uint i = 0; i < nsg; ++i) { ga = metal::max(ga, b1[i]); gb = metal::max(gb, b2[i]); }\n"
            "threadgroup_barrier(mem_flags::mem_threadgroup);\n"
            "float sa = 0.0f, sb = 0.0f;\n"
            "for (uint c = lid; c < D; c += tgs) { sa += metal::exp(a[base + c] - ga); sb += metal::exp(b[base + c] - gb); }\n"
            "sa = simd_sum(sa); sb = simd_sum(sb);\n"
            "if (lane == 0) { b1[sg] = sa; b2[sg] = sb; } threadgroup_barrier(mem_flags::mem_threadgroup);\n"
            "float ta = 0.0f, tb = 0.0f; for (uint i = 0; i < nsg; ++i) { ta += b1[i]; tb += b2[i]; }\n"
            "threadgroup_barrier(mem_flags::mem_threadgroup);\n"
            "float js = 0.0f;\n"
            "for (uint c = lid; c < D; c += tgs) {\n"
            "    float p = metal::exp(a[base + c] - ga) / ta, q = metal::exp(b[base + c] - gb) / tb;\n"
            "    float m = 0.5f * (p + q) + 1e-12f;\n"
            "    js += 0.5f * (p * metal::log((p + 1e-12f) / m) + q * metal::log((q + 1e-12f) / m));\n"
            "}\n"
            "js = simd_sum(js); if (lane == 0) b1[sg] = js; threadgroup_barrier(mem_flags::mem_threadgroup);\n"
            "if (lid == 0) { float t = 0.0f; for (uint i = 0; i < nsg; ++i) t += b1[i]; out[row] = t; }\n"
            "''')\n"
            "_KB = mx.fast.metal_kernel(name='ov_js_b', input_names=['a', 'b', 'dy'], output_names=['da', 'db'], source='''\n"
            "uint row = threadgroup_position_in_grid.x, lid = thread_position_in_threadgroup.x, tgs = threads_per_threadgroup.x;\n"
            "uint D = a_shape[1], base = row * D;\n"
            "float ma = -INFINITY, mb = -INFINITY;\n"
            "for (uint c = lid; c < D; c += tgs) { ma = metal::max(ma, a[base + c]); mb = metal::max(mb, b[base + c]); }\n"
            "ma = simd_max(ma); mb = simd_max(mb);\n"
            "threadgroup float b1[8], b2[8]; uint sg = lid >> 5, lane = lid & 31, nsg = (tgs + 31) >> 5;\n"
            "if (lane == 0) { b1[sg] = ma; b2[sg] = mb; } threadgroup_barrier(mem_flags::mem_threadgroup);\n"
            "float ga = -INFINITY, gb = -INFINITY; for (uint i = 0; i < nsg; ++i) { ga = metal::max(ga, b1[i]); gb = metal::max(gb, b2[i]); }\n"
            "threadgroup_barrier(mem_flags::mem_threadgroup);\n"
            "float sa = 0.0f, sb = 0.0f;\n"
            "for (uint c = lid; c < D; c += tgs) { sa += metal::exp(a[base + c] - ga); sb += metal::exp(b[base + c] - gb); }\n"
            "sa = simd_sum(sa); sb = simd_sum(sb);\n"
            "if (lane == 0) { b1[sg] = sa; b2[sg] = sb; } threadgroup_barrier(mem_flags::mem_threadgroup);\n"
            "float ta = 0.0f, tb = 0.0f; for (uint i = 0; i < nsg; ++i) { ta += b1[i]; tb += b2[i]; }\n"
            "threadgroup_barrier(mem_flags::mem_threadgroup);\n"
            "float dota = 0.0f, dotb = 0.0f;\n"
            "for (uint c = lid; c < D; c += tgs) {\n"
            "    float p = metal::exp(a[base + c] - ga) / ta, q = metal::exp(b[base + c] - gb) / tb;\n"
            "    float m = 0.5f * (p + q) + 1e-12f;\n"
            "    dota += p * 0.5f * metal::log((p + 1e-12f) / m);\n"
            "    dotb += q * 0.5f * metal::log((q + 1e-12f) / m);\n"
            "}\n"
            "dota = simd_sum(dota); dotb = simd_sum(dotb);\n"
            "if (lane == 0) { b1[sg] = dota; b2[sg] = dotb; } threadgroup_barrier(mem_flags::mem_threadgroup);\n"
            "float tda = 0.0f, tdb = 0.0f; for (uint i = 0; i < nsg; ++i) { tda += b1[i]; tdb += b2[i]; }\n"
            "float dv = dy[row];\n"
            "for (uint c = lid; c < D; c += tgs) {\n"
            "    float p = metal::exp(a[base + c] - ga) / ta, q = metal::exp(b[base + c] - gb) / tb;\n"
            "    float m = 0.5f * (p + q) + 1e-12f;\n"
            "    da[base + c] = dv * p * (0.5f * metal::log((p + 1e-12f) / m) - tda);\n"
            "    db[base + c] = dv * q * (0.5f * metal::log((q + 1e-12f) / m) - tdb);\n"
            "}\n"
            "''')\n\n"
            "@mx.custom_function\n"
            "def metal_vjp_js_div(p_logits: mx.array, q_logits: mx.array) -> mx.array:\n"
            "    ac, bc = mx.contiguous(p_logits), mx.contiguous(q_logits); m, d = ac.shape; tg = min(256, max(32, ((d + 31) // 32) * 32))\n"
            "    return _KF(inputs=[ac, bc], grid=(m * tg, 1, 1), threadgroup=(tg, 1, 1), output_shapes=[(m,)], output_dtypes=[mx.float32])[0]\n\n"
            "@metal_vjp_js_div.vjp\n"
            "def _bwd(primals, cotangents, outputs):\n"
            "    a, b = primals; ac, bc, dc = mx.contiguous(a), mx.contiguous(b), mx.contiguous(cotangents)\n"
            "    m, d = ac.shape; tg = min(256, max(32, ((d + 31) // 32) * 32))\n"
            "    da, db = _KB(inputs=[ac, bc, dc], grid=(m * tg, 1, 1), threadgroup=(tg, 1, 1), output_shapes=[(m, d), (m, d)], output_dtypes=[mx.float32, mx.float32])\n"
            "    return da, db\n"
        ),
        required_attrs=("custom_function", "vjp"),
        require_parallel_reduce=True,
        require_parallel_reduce_bwd=True,
    ))

    # 11. ALiBi-biased row softmax (bwd wrt BOTH logits and slopes)
    def _o11() -> list[dict]:
        g = rng(2011)
        cases = []
        for m, d in [(1, 7), (9, 32), (7, 64)]:
            x = mx.array(g.standard_normal((m, d)).astype(np.float32))
            sl = mx.array(g.uniform(0.01, 0.1, size=(m,)).astype(np.float32))
            cols = mx.arange(d, dtype=mx.float32)[None, :]
            ref = mx.softmax(x - sl[:, None] * cols, axis=-1)
            cases.append({
                "args": (x, sl), "expected": ref, "rtol": 1e-4, "atol": 1e-4,
                "min_parallel_work": m * d, "reduce_dim": d,
                "grad_check": lambda fn, ar=(x, sl): fd_check_args(fn, ar, (0, 1), rtol=2e-2, atol=5e-4),
                "vjp_primals": [x, sl],
            })
        return cases

    tasks.append(TaskSpec(
        "ood_vjp_alibi_softmax", "test_ood", "metal", "ood_vjp_reduce", "metal_vjp_alibi_softmax",
        vjp_prompt(
            "ood_vjp_alibi_softmax", "metal_vjp_alibi_softmax(logits: mx.array, slopes: mx.array) -> mx.array",
            "Compute row-wise `softmax(logits[r, c] - slopes[r] * c, axis=-1)` on float32 `logits` `(M, D)` and `slopes` `(M,)` using parallel SIMD/threadgroup reductions in both forward and `.vjp` returning `(d_logits, d_slopes)`.",
        ),
        _o11,
        (
            "import mlx.core as mx\n\n"
            "_KF = mx.fast.metal_kernel(name='ov_alb_f', input_names=['x', 'sl'], output_names=['out'], source='''\n"
            "uint row = threadgroup_position_in_grid.x, lid = thread_position_in_threadgroup.x, tgs = threads_per_threadgroup.x;\n"
            "uint D = x_shape[1], base = row * D; float s = sl[row];\n"
            "float lm = -INFINITY; for (uint c = lid; c < D; c += tgs) lm = metal::max(lm, x[base + c] - s * (float)c);\n"
            "lm = simd_max(lm); threadgroup float sm[8]; uint sg = lid >> 5, lane = lid & 31, nsg = (tgs + 31) >> 5;\n"
            "if (lane == 0) sm[sg] = lm; threadgroup_barrier(mem_flags::mem_threadgroup);\n"
            "float gm = -INFINITY; for (uint i = 0; i < nsg; ++i) gm = metal::max(gm, sm[i]);\n"
            "threadgroup_barrier(mem_flags::mem_threadgroup);\n"
            "float ls = 0.0f; for (uint c = lid; c < D; c += tgs) ls += metal::exp(x[base + c] - s * (float)c - gm);\n"
            "ls = simd_sum(ls); if (lane == 0) sm[sg] = ls; threadgroup_barrier(mem_flags::mem_threadgroup);\n"
            "float gs = 0.0f; for (uint i = 0; i < nsg; ++i) gs += sm[i];\n"
            "for (uint c = lid; c < D; c += tgs) out[base + c] = metal::exp(x[base + c] - s * (float)c - gm) / gs;\n"
            "''')\n"
            "_KB = mx.fast.metal_kernel(name='ov_alb_b', input_names=['p', 'dy'], output_names=['dx', 'dsl'], source='''\n"
            "uint row = threadgroup_position_in_grid.x, lid = thread_position_in_threadgroup.x, tgs = threads_per_threadgroup.x;\n"
            "uint D = p_shape[1], base = row * D;\n"
            "float acc = 0.0f; for (uint c = lid; c < D; c += tgs) acc += p[base + c] * dy[base + c];\n"
            "acc = simd_sum(acc); threadgroup float sm[8]; uint sg = lid >> 5, lane = lid & 31, nsg = (tgs + 31) >> 5;\n"
            "if (lane == 0) sm[sg] = acc; threadgroup_barrier(mem_flags::mem_threadgroup);\n"
            "float dot = 0.0f; for (uint i = 0; i < nsg; ++i) dot += sm[i];\n"
            "threadgroup_barrier(mem_flags::mem_threadgroup);\n"
            "float ls = 0.0f;\n"
            "for (uint c = lid; c < D; c += tgs) { float gx = p[base + c] * (dy[base + c] - dot); dx[base + c] = gx; ls -= gx * (float)c; }\n"
            "ls = simd_sum(ls); if (lane == 0) sm[sg] = ls; threadgroup_barrier(mem_flags::mem_threadgroup);\n"
            "if (lid == 0) { float t = 0.0f; for (uint i = 0; i < nsg; ++i) t += sm[i]; dsl[row] = t; }\n"
            "''')\n\n"
            "@mx.custom_function\n"
            "def metal_vjp_alibi_softmax(logits: mx.array, slopes: mx.array) -> mx.array:\n"
            "    xc, sc = mx.contiguous(logits), mx.contiguous(slopes); m, d = xc.shape; tg = min(256, max(32, ((d + 31) // 32) * 32))\n"
            "    return _KF(inputs=[xc, sc], grid=(m * tg, 1, 1), threadgroup=(tg, 1, 1), output_shapes=[(m, d)], output_dtypes=[mx.float32])[0]\n\n"
            "@metal_vjp_alibi_softmax.vjp\n"
            "def _bwd(primals, cotangents, outputs):\n"
            "    pc, dc = mx.contiguous(outputs), mx.contiguous(cotangents); m, d = pc.shape; tg = min(256, max(32, ((d + 31) // 32) * 32))\n"
            "    dx, dsl = _KB(inputs=[pc, dc], grid=(m * tg, 1, 1), threadgroup=(tg, 1, 1), output_shapes=[(m, d), (m,)], output_dtypes=[mx.float32, mx.float32])\n"
            "    return dx, dsl\n"
        ),
        required_attrs=("custom_function", "vjp"),
        require_parallel_reduce=True,
        require_parallel_reduce_bwd=True,
    ))

    # 12. QK-Norm Scaled Dot Product (3-input: q, k, log_scale)
    def _o12() -> list[dict]:
        g = rng(2012)
        cases = []
        for m, d in [(1, 7), (9, 64), (7, 128)]:
            q = mx.array(g.standard_normal((m, d)).astype(np.float32))
            k = mx.array(g.standard_normal((m, d)).astype(np.float32))
            ls = mx.array(g.uniform(-0.5, 1.0, size=(m,)).astype(np.float32))
            qn = q * mx.rsqrt(mx.sum(q * q, axis=-1, keepdims=True) + 1e-6)
            kn = k * mx.rsqrt(mx.sum(k * k, axis=-1, keepdims=True) + 1e-6)
            ref = mx.exp(ls) * mx.sum(qn * kn, axis=-1)
            cases.append({
                "args": (q, k, ls), "expected": ref, "rtol": 1e-3, "atol": 1e-3,
                "min_parallel_work": m * d, "reduce_dim": d,
                "grad_check": lambda fn, ar=(q, k, ls): fd_check_args(fn, ar, (0, 1, 2), rtol=2e-2, atol=5e-4),
                "vjp_primals": [q, k, ls],
            })
        return cases

    tasks.append(TaskSpec(
        "ood_vjp_qk_norm_dot", "test_ood", "metal", "ood_vjp_reduce", "metal_vjp_qk_norm_dot",
        vjp_prompt(
            "ood_vjp_qk_norm_dot", "metal_vjp_qk_norm_dot(q: mx.array, k: mx.array, log_scale: mx.array) -> mx.array",
            "Compute row-wise `exp(log_scale) * dot(q / sqrt(sum(q^2)+1e-6), k / sqrt(sum(k^2)+1e-6))` on float32 `q` `(M, D)`, `k` `(M, D)`, `log_scale` `(M,)` returning `(M,)` using parallel SIMD/threadgroup reductions in forward and `.vjp` returning `(dq, dk, d_log_scale)`.",
        ),
        _o12,
        (
            "import mlx.core as mx\n\n"
            "_KF = mx.fast.metal_kernel(name='ov_qkd_f', input_names=['q', 'k', 'ls'], output_names=['out'], source='''\n"
            "uint row = threadgroup_position_in_grid.x, lid = thread_position_in_threadgroup.x, tgs = threads_per_threadgroup.x;\n"
            "uint D = q_shape[1], base = row * D;\n"
            "float sqk = 0.0f, sqq = 0.0f, skk = 0.0f;\n"
            "for (uint c = lid; c < D; c += tgs) { float vq = q[base + c], vk = k[base + c]; sqk += vq * vk; sqq += vq * vq; skk += vk * vk; }\n"
            "sqk = simd_sum(sqk); sqq = simd_sum(sqq); skk = simd_sum(skk);\n"
            "threadgroup float b1[8], b2[8], b3[8]; uint sg = lid >> 5, lane = lid & 31, nsg = (tgs + 31) >> 5;\n"
            "if (lane == 0) { b1[sg] = sqk; b2[sg] = sqq; b3[sg] = skk; } threadgroup_barrier(mem_flags::mem_threadgroup);\n"
            "if (lid == 0) { float t1 = 0.0f, t2 = 0.0f, t3 = 0.0f; for (uint i = 0; i < nsg; ++i) { t1 += b1[i]; t2 += b2[i]; t3 += b3[i]; } out[row] = metal::exp(ls[row]) * t1 * metal::rsqrt(t2 + 1e-6f) * metal::rsqrt(t3 + 1e-6f); }\n"
            "''')\n"
            "_KB = mx.fast.metal_kernel(name='ov_qkd_b', input_names=['q', 'k', 'ls', 'dy'], output_names=['dq', 'dk', 'dls'], source='''\n"
            "uint row = threadgroup_position_in_grid.x, lid = thread_position_in_threadgroup.x, tgs = threads_per_threadgroup.x;\n"
            "uint D = q_shape[1], base = row * D;\n"
            "float sqk = 0.0f, sqq = 0.0f, skk = 0.0f;\n"
            "for (uint c = lid; c < D; c += tgs) { float vq = q[base + c], vk = k[base + c]; sqk += vq * vk; sqq += vq * vq; skk += vk * vk; }\n"
            "sqk = simd_sum(sqk); sqq = simd_sum(sqq); skk = simd_sum(skk);\n"
            "threadgroup float b1[8], b2[8], b3[8]; uint sg = lid >> 5, lane = lid & 31, nsg = (tgs + 31) >> 5;\n"
            "if (lane == 0) { b1[sg] = sqk; b2[sg] = sqq; b3[sg] = skk; } threadgroup_barrier(mem_flags::mem_threadgroup);\n"
            "float t1 = 0.0f, t2 = 0.0f, t3 = 0.0f; for (uint i = 0; i < nsg; ++i) { t1 += b1[i]; t2 += b2[i]; t3 += b3[i]; }\n"
            "float nq2 = t2 + 1e-6f, nk2 = t3 + 1e-6f;\n"
            "float inv_qk = metal::rsqrt(nq2) * metal::rsqrt(nk2), cosv = t1 * inv_qk;\n"
            "float sc = metal::exp(ls[row]), dv = dy[row];\n"
            "if (lid == 0) dls[row] = dv * sc * cosv;\n"
            "for (uint c = lid; c < D; c += tgs) {\n"
            "    float vq = q[base + c], vk = k[base + c];\n"
            "    dq[base + c] = dv * sc * (vk * inv_qk - vq * (cosv / nq2));\n"
            "    dk[base + c] = dv * sc * (vq * inv_qk - vk * (cosv / nk2));\n"
            "}\n"
            "''')\n\n"
            "@mx.custom_function\n"
            "def metal_vjp_qk_norm_dot(q: mx.array, k: mx.array, log_scale: mx.array) -> mx.array:\n"
            "    qc, kc, lsc = mx.contiguous(q), mx.contiguous(k), mx.contiguous(log_scale)\n"
            "    m, d = qc.shape; tg = min(256, max(32, ((d + 31) // 32) * 32))\n"
            "    return _KF(inputs=[qc, kc, lsc], grid=(m * tg, 1, 1), threadgroup=(tg, 1, 1), output_shapes=[(m,)], output_dtypes=[mx.float32])[0]\n\n"
            "@metal_vjp_qk_norm_dot.vjp\n"
            "def _bwd(primals, cotangents, outputs):\n"
            "    q, k, ls = primals; qc, kc, lsc, dc = mx.contiguous(q), mx.contiguous(k), mx.contiguous(ls), mx.contiguous(cotangents)\n"
            "    m, d = qc.shape; tg = min(256, max(32, ((d + 31) // 32) * 32))\n"
            "    dq, dk, dls = _KB(inputs=[qc, kc, lsc, dc], grid=(m * tg, 1, 1), threadgroup=(tg, 1, 1), output_shapes=[(m, d), (m, d), (m,)], output_dtypes=[mx.float32, mx.float32, mx.float32])\n"
            "    return dq, dk, dls\n"
        ),
        required_attrs=("custom_function", "vjp"),
        require_parallel_reduce=True,
        require_parallel_reduce_bwd=True,
    ))

    # 13. Softplus-beta gate (2-input + scalar beta)
    def _o13() -> list[dict]:
        g = rng(2013)
        cases = []
        for shape, beta in [((1,), 2.0), ((11, 29), 1.5), ((7, 37), 3.0)]:
            a = mx.array(g.standard_normal(shape).astype(np.float32))
            b = mx.array(g.standard_normal(shape).astype(np.float32))
            ref = a * mx.log(1.0 + mx.exp(beta * b)) / beta
            cases.append({
                "args": (a, b, beta), "expected": ref, "rtol": 1e-4, "atol": 1e-4,
                "min_parallel_work": int(np.prod(shape)),
                "grad_check": lambda fn, ar=(a, b, beta): fd_check_args(fn, ar, (0, 1)),
                "vjp_primals": [a, b],
                "vjp_wrap": lambda f, bt=beta: (lambda u, v: f(u, v, bt)),
            })
        return cases

    tasks.append(TaskSpec(
        "ood_vjp_softplus_gate", "test_ood", "metal", "ood_vjp_elem", "metal_vjp_softplus_gate",
        vjp_prompt(
            "ood_vjp_softplus_gate", "metal_vjp_softplus_gate(a: mx.array, b: mx.array, beta: float = 2.0) -> mx.array",
            "Compute `a * softplus(beta * b) / beta` (numerically stable) on float32 `a`, `b` with Metal forward and `.vjp` returning `(da, db)`.",
        ),
        _o13,
        (
            "import mlx.core as mx\n\n"
            "_KF = mx.fast.metal_kernel(name='ov_spg_f', input_names=['a', 'b', 'cfg'], output_names=['out'], source='''\n"
            "uint i = thread_position_in_grid.x; if (i >= (uint)a_shape[0]) return;\n"
            "float bt = cfg[0], z = bt * b[i];\n"
            "float sp = (z > 20.0f) ? b[i] : (metal::log(1.0f + metal::exp(z)) / bt);\n"
            "out[i] = a[i] * sp;\n"
            "''')\n"
            "_KB = mx.fast.metal_kernel(name='ov_spg_b', input_names=['a', 'b', 'dy', 'cfg'], output_names=['da', 'db'], source='''\n"
            "uint i = thread_position_in_grid.x; if (i >= (uint)a_shape[0]) return;\n"
            "float bt = cfg[0], z = bt * b[i], dv = dy[i];\n"
            "float sp = (z > 20.0f) ? b[i] : (metal::log(1.0f + metal::exp(z)) / bt);\n"
            "float sig = 1.0f / (1.0f + metal::exp(-z));\n"
            "da[i] = dv * sp; db[i] = dv * a[i] * sig;\n"
            "''')\n\n"
            "def metal_vjp_softplus_gate(a: mx.array, b: mx.array, beta: float = 2.0) -> mx.array:\n"
            "    cfg = mx.array([float(beta)], dtype=mx.float32)\n"
            "    @mx.custom_function\n"
            "    def _op(u, v):\n"
            "        sh = u.shape; uf, vf = mx.contiguous(u).reshape(-1), mx.contiguous(v).reshape(-1); n = uf.size\n"
            "        tg = min(256, max(1, n)); grid = ((n + tg - 1) // tg) * tg\n"
            "        return _KF(inputs=[uf, vf, cfg], grid=(grid, 1, 1), threadgroup=(tg, 1, 1), output_shapes=[(n,)], output_dtypes=[mx.float32])[0].reshape(sh)\n"
            "    @_op.vjp\n"
            "    def _bwd(primals, cotangents, outputs):\n"
            "        u, v = primals; sh = u.shape\n"
            "        uf, vf, df = mx.contiguous(u).reshape(-1), mx.contiguous(v).reshape(-1), mx.contiguous(cotangents).reshape(-1); n = uf.size\n"
            "        tg = min(256, max(1, n)); grid = ((n + tg - 1) // tg) * tg\n"
            "        da, db = _KB(inputs=[uf, vf, df, cfg], grid=(grid, 1, 1), threadgroup=(tg, 1, 1), output_shapes=[(n,), (n,)], output_dtypes=[mx.float32, mx.float32])\n"
            "        return da.reshape(sh), db.reshape(sh)\n"
            "    return _op(a, b)\n"
        ),
        required_attrs=("custom_function", "vjp"),
    ))

    # 14. Explicit-stride zero-copy SiLU autograd (ban_contiguous=True!)
    def _o14() -> list[dict]:
        g = rng(2014)
        cases = []
        for m, n, mode in [(1, 7, "contig"), (13, 29, "trans"), (11, 23, "slice")]:
            x_np = g.standard_normal((m, n)).astype(np.float32)
            x = make_strided_2d(x_np) if mode == "trans" else (make_sliced_strided(x_np) if mode == "slice" else mx.array(x_np))
            ref = x * mx.sigmoid(x)
            cases.append({
                "args": (x,), "expected": ref, "rtol": 1e-4, "atol": 1e-4,
                "min_parallel_work": m * n,
                "grad_check": lambda fn, a=(x,): fd_check_args(fn, a, (0,)),
            })
        return cases

    tasks.append(TaskSpec(
        "ood_vjp_strided_silu", "test_ood", "metal", "ood_vjp_strided", "metal_vjp_strided_silu",
        vjp_prompt(
            "ood_vjp_strided_silu", "metal_vjp_strided_silu(x: mx.array) -> mx.array",
            "Compute SiLU `x * sigmoid(x)` on 2D float32 `(M, N)` views (including transposed and sliced non-contiguous views) without copying inputs, indexing `x_strides` and `dy_strides` directly in both forward and `.vjp` Metal kernels.",
            explicit_strides=True,
        ),
        _o14,
        (
            "import mlx.core as mx\n\n"
            "_KF = mx.fast.metal_kernel(name='ov_ss_f', input_names=['x'], output_names=['out'], ensure_row_contiguous=False, source='''\n"
            "uint c = thread_position_in_grid.x, r = thread_position_in_grid.y;\n"
            "uint M = x_shape[0], N = x_shape[1]; if (r >= M || c >= N) return;\n"
            "float v = x[r * x_strides[0] + c * x_strides[1]];\n"
            "out[r * N + c] = v / (1.0f + metal::exp(-v));\n"
            "''')\n"
            "_KB = mx.fast.metal_kernel(name='ov_ss_b', input_names=['x', 'dy'], output_names=['dx'], ensure_row_contiguous=False, source='''\n"
            "uint c = thread_position_in_grid.x, r = thread_position_in_grid.y;\n"
            "uint M = x_shape[0], N = x_shape[1]; if (r >= M || c >= N) return;\n"
            "float v = x[r * x_strides[0] + c * x_strides[1]];\n"
            "float g = dy[r * dy_strides[0] + c * dy_strides[1]];\n"
            "float s = 1.0f / (1.0f + metal::exp(-v));\n"
            "dx[r * N + c] = g * s * (1.0f + v * (1.0f - s));\n"
            "''')\n\n"
            "@mx.custom_function\n"
            "def metal_vjp_strided_silu(x: mx.array) -> mx.array:\n"
            "    m, n = x.shape; tx, ty = min(16, max(1, n)), min(16, max(1, m))\n"
            "    gx, gy = ((n + tx - 1) // tx) * tx, ((m + ty - 1) // ty) * ty\n"
            "    return _KF(inputs=[x], grid=(gx, gy, 1), threadgroup=(tx, ty, 1), output_shapes=[(m, n)], output_dtypes=[mx.float32])[0]\n\n"
            "@metal_vjp_strided_silu.vjp\n"
            "def _bwd(primals, cotangents, outputs):\n"
            "    m, n = primals.shape; tx, ty = min(16, max(1, n)), min(16, max(1, m))\n"
            "    gx, gy = ((n + tx - 1) // tx) * tx, ((m + ty - 1) // ty) * ty\n"
            "    return _KB(inputs=[primals, cotangents], grid=(gx, gy, 1), threadgroup=(tx, ty, 1), output_shapes=[(m, n)], output_dtypes=[mx.float32])[0]\n"
        ),
        required_attrs=("custom_function", "vjp"),
        ban_contiguous=True,
    ))

    # 15. Symmetric Q4 Group-32 STE Quantizer-Dequantizer
    def _o15() -> list[dict]:
        g = rng(2015)
        cases = []
        for m, d in [(1, 32), (7, 64), (5, 128)]:
            x_np = (g.standard_normal((m, d)) * 1.5).astype(np.float32)
            x = mx.array(x_np)
            xr = x_np.reshape(m, d // 32, 32)
            amax = np.max(np.abs(xr), axis=-1, keepdims=True)
            sc = np.maximum(amax / 7.0, 1e-8)
            ref = (np.clip(np.rint(xr / sc), -7.0, 7.0) * sc).reshape(m, d).astype(np.float32)
            cases.append({
                "args": (x,), "expected": mx.array(ref), "rtol": 1e-3, "atol": 0.15,
                "min_parallel_work": m * d, "reduce_dim": 32,
                "grad_check": lambda fn, z=x: _ste_grad_check(lambda _a, w: w)(fn, z),
            })
        return cases

    tasks.append(TaskSpec(
        "ood_vjp_ste_q4_group", "test_ood", "metal", "ood_vjp_quant", "metal_vjp_ste_q4_g32",
        vjp_prompt(
            "ood_vjp_ste_q4_group", "metal_vjp_ste_q4_g32(x: mx.array) -> mx.array",
            "Compute per-group-of-32 symmetric 4-bit fake quantization (`scale = max(max(|g|)/7, 1e-8)`, `y = clamp(rint(x/scale), -7, 7) * scale`) on float32 `(M, D)` (`D % 32 == 0`) with parallel SIMD forward and Straight-Through Estimator `.vjp` passing `dy` through in Metal.",
        ),
        _o15,
        (
            "import mlx.core as mx\n\n"
            "_KF = mx.fast.metal_kernel(name='ov_sq4_f', input_names=['x'], output_names=['out'], source='''\n"
            "uint grp = threadgroup_position_in_grid.x, lane = thread_position_in_threadgroup.x;\n"
            "uint D = x_shape[1], ng = D >> 5, r = grp / ng, g = grp % ng, idx = r * D + (g << 5) + lane;\n"
            "float v = x[idx], am = simd_max(metal::abs(v));\n"
            "float sc = metal::max(am / 7.0f, 1e-8f);\n"
            "out[idx] = metal::clamp(metal::rint(v / sc), -7.0f, 7.0f) * sc;\n"
            "''')\n"
            "_KB = mx.fast.metal_kernel(name='ov_sq4_b', input_names=['dy'], output_names=['dx'], source='''\n"
            "uint i = thread_position_in_grid.x; if (i < (uint)dy_shape[0]) dx[i] = dy[i];\n"
            "''')\n\n"
            "@mx.custom_function\n"
            "def metal_vjp_ste_q4_g32(x: mx.array) -> mx.array:\n"
            "    xc = mx.contiguous(x); m, d = xc.shape; ng = d // 32\n"
            "    return _KF(inputs=[xc], grid=(m * ng * 32, 1, 1), threadgroup=(32, 1, 1), output_shapes=[(m, d)], output_dtypes=[mx.float32])[0]\n\n"
            "@metal_vjp_ste_q4_g32.vjp\n"
            "def _bwd(primals, cotangents, outputs):\n"
            "    sh = cotangents.shape; df = mx.contiguous(cotangents).reshape(-1); n = df.size\n"
            "    tg = min(256, max(1, n)); grid = ((n + tg - 1) // tg) * tg\n"
            "    return _KB(inputs=[df], grid=(grid, 1, 1), threadgroup=(tg, 1, 1), output_shapes=[(n,)], output_dtypes=[mx.float32])[0].reshape(sh)\n"
        ),
        required_attrs=("custom_function", "vjp"),
        require_parallel_reduce=True,
    ))

    # 16. Row KL(softmax(p) || softmax(q))
    def _o16() -> list[dict]:
        g = rng(2016)
        cases = []
        for m, d in [(1, 7), (9, 64), (5, 128)]:
            lp = mx.array(g.standard_normal((m, d)).astype(np.float32))
            lq = mx.array(g.standard_normal((m, d)).astype(np.float32))
            p = mx.softmax(lp, axis=-1)
            log_p = lp - mx.logsumexp(lp, axis=-1, keepdims=True)
            log_q = lq - mx.logsumexp(lq, axis=-1, keepdims=True)
            ref = mx.sum(p * (log_p - log_q), axis=-1)
            cases.append({
                "args": (lp, lq), "expected": ref, "rtol": 1e-3, "atol": 1e-3,
                "min_parallel_work": m * d, "reduce_dim": d,
                "grad_check": lambda fn, ar=(lp, lq): fd_check_args(fn, ar, (0, 1), rtol=2e-2, atol=5e-4),
                "vjp_primals": [lp, lq],
            })
        return cases

    tasks.append(TaskSpec(
        "ood_vjp_kl_softmax", "test_ood", "metal", "ood_vjp_reduce", "metal_vjp_kl_softmax",
        vjp_prompt(
            "ood_vjp_kl_softmax", "metal_vjp_kl_softmax(p_logits: mx.array, q_logits: mx.array) -> mx.array",
            "Compute row-wise `KL(softmax(p_logits) || softmax(q_logits))` on float32 `(M, D)` returning `(M,)` using parallel SIMD/threadgroup reductions in both forward and `.vjp` returning `(d_p_logits, d_q_logits)`.",
        ),
        _o16,
        (
            "import mlx.core as mx\n\n"
            "_KF = mx.fast.metal_kernel(name='ov_kls_f', input_names=['a', 'b'], output_names=['out'], source='''\n"
            "uint row = threadgroup_position_in_grid.x, lid = thread_position_in_threadgroup.x, tgs = threads_per_threadgroup.x;\n"
            "uint D = a_shape[1], base = row * D;\n"
            "float ma = -INFINITY, mb = -INFINITY;\n"
            "for (uint c = lid; c < D; c += tgs) { ma = metal::max(ma, a[base + c]); mb = metal::max(mb, b[base + c]); }\n"
            "ma = simd_max(ma); mb = simd_max(mb);\n"
            "threadgroup float b1[8], b2[8]; uint sg = lid >> 5, lane = lid & 31, nsg = (tgs + 31) >> 5;\n"
            "if (lane == 0) { b1[sg] = ma; b2[sg] = mb; } threadgroup_barrier(mem_flags::mem_threadgroup);\n"
            "float ga = -INFINITY, gb = -INFINITY; for (uint i = 0; i < nsg; ++i) { ga = metal::max(ga, b1[i]); gb = metal::max(gb, b2[i]); }\n"
            "threadgroup_barrier(mem_flags::mem_threadgroup);\n"
            "float sa = 0.0f, sb = 0.0f;\n"
            "for (uint c = lid; c < D; c += tgs) { sa += metal::exp(a[base + c] - ga); sb += metal::exp(b[base + c] - gb); }\n"
            "sa = simd_sum(sa); sb = simd_sum(sb);\n"
            "if (lane == 0) { b1[sg] = sa; b2[sg] = sb; } threadgroup_barrier(mem_flags::mem_threadgroup);\n"
            "float ta = 0.0f, tb = 0.0f; for (uint i = 0; i < nsg; ++i) { ta += b1[i]; tb += b2[i]; }\n"
            "float lsea = ga + metal::log(ta), lseb = gb + metal::log(tb);\n"
            "threadgroup_barrier(mem_flags::mem_threadgroup);\n"
            "float kl = 0.0f;\n"
            "for (uint c = lid; c < D; c += tgs) { float lp = a[base + c] - lsea, lq = b[base + c] - lseb; kl += metal::exp(lp) * (lp - lq); }\n"
            "kl = simd_sum(kl); if (lane == 0) b1[sg] = kl; threadgroup_barrier(mem_flags::mem_threadgroup);\n"
            "if (lid == 0) { float t = 0.0f; for (uint i = 0; i < nsg; ++i) t += b1[i]; out[row] = t; }\n"
            "''')\n"
            "_KB = mx.fast.metal_kernel(name='ov_kls_b', input_names=['a', 'b', 'dy'], output_names=['da', 'db'], source='''\n"
            "uint row = threadgroup_position_in_grid.x, lid = thread_position_in_threadgroup.x, tgs = threads_per_threadgroup.x;\n"
            "uint D = a_shape[1], base = row * D;\n"
            "float ma = -INFINITY, mb = -INFINITY;\n"
            "for (uint c = lid; c < D; c += tgs) { ma = metal::max(ma, a[base + c]); mb = metal::max(mb, b[base + c]); }\n"
            "ma = simd_max(ma); mb = simd_max(mb);\n"
            "threadgroup float b1[8], b2[8]; uint sg = lid >> 5, lane = lid & 31, nsg = (tgs + 31) >> 5;\n"
            "if (lane == 0) { b1[sg] = ma; b2[sg] = mb; } threadgroup_barrier(mem_flags::mem_threadgroup);\n"
            "float ga = -INFINITY, gb = -INFINITY; for (uint i = 0; i < nsg; ++i) { ga = metal::max(ga, b1[i]); gb = metal::max(gb, b2[i]); }\n"
            "threadgroup_barrier(mem_flags::mem_threadgroup);\n"
            "float sa = 0.0f, sb = 0.0f;\n"
            "for (uint c = lid; c < D; c += tgs) { sa += metal::exp(a[base + c] - ga); sb += metal::exp(b[base + c] - gb); }\n"
            "sa = simd_sum(sa); sb = simd_sum(sb);\n"
            "if (lane == 0) { b1[sg] = sa; b2[sg] = sb; } threadgroup_barrier(mem_flags::mem_threadgroup);\n"
            "float ta = 0.0f, tb = 0.0f; for (uint i = 0; i < nsg; ++i) { ta += b1[i]; tb += b2[i]; }\n"
            "float lsea = ga + metal::log(ta), lseb = gb + metal::log(tb);\n"
            "threadgroup_barrier(mem_flags::mem_threadgroup);\n"
            "float kl = 0.0f;\n"
            "for (uint c = lid; c < D; c += tgs) { float lp = a[base + c] - lsea, lq = b[base + c] - lseb; kl += metal::exp(lp) * (lp - lq); }\n"
            "kl = simd_sum(kl); if (lane == 0) b1[sg] = kl; threadgroup_barrier(mem_flags::mem_threadgroup);\n"
            "float tkl = 0.0f; for (uint i = 0; i < nsg; ++i) tkl += b1[i];\n"
            "float dv = dy[row];\n"
            "for (uint c = lid; c < D; c += tgs) {\n"
            "    float lp = a[base + c] - lsea, lq = b[base + c] - lseb;\n"
            "    float p = metal::exp(lp), q = metal::exp(lq);\n"
            "    da[base + c] = dv * p * ((lp - lq) - tkl);\n"
            "    db[base + c] = dv * (q - p);\n"
            "}\n"
            "''')\n\n"
            "@mx.custom_function\n"
            "def metal_vjp_kl_softmax(p_logits: mx.array, q_logits: mx.array) -> mx.array:\n"
            "    ac, bc = mx.contiguous(p_logits), mx.contiguous(q_logits); m, d = ac.shape; tg = min(256, max(32, ((d + 31) // 32) * 32))\n"
            "    return _KF(inputs=[ac, bc], grid=(m * tg, 1, 1), threadgroup=(tg, 1, 1), output_shapes=[(m,)], output_dtypes=[mx.float32])[0]\n\n"
            "@metal_vjp_kl_softmax.vjp\n"
            "def _bwd(primals, cotangents, outputs):\n"
            "    a, b = primals; ac, bc, dc = mx.contiguous(a), mx.contiguous(b), mx.contiguous(cotangents)\n"
            "    m, d = ac.shape; tg = min(256, max(32, ((d + 31) // 32) * 32))\n"
            "    da, db = _KB(inputs=[ac, bc, dc], grid=(m * tg, 1, 1), threadgroup=(tg, 1, 1), output_shapes=[(m, d), (m, d)], output_dtypes=[mx.float32, mx.float32])\n"
            "    return da, db\n"
        ),
        required_attrs=("custom_function", "vjp"),
        require_parallel_reduce=True,
        require_parallel_reduce_bwd=True,
    ))

    # 17. Row Softmax Shannon Entropy
    def _o17() -> list[dict]:
        g = rng(2017)
        cases = []
        for m, d in [(1, 7), (9, 64), (7, 137)]:
            x = mx.array((g.standard_normal((m, d)) * 2.0 + 25.0).astype(np.float32))
            p = mx.softmax(x, axis=-1)
            lp = x - mx.logsumexp(x, axis=-1, keepdims=True)
            ref = -mx.sum(p * lp, axis=-1)
            cases.append({
                "args": (x,), "expected": ref, "rtol": 1e-3, "atol": 1e-3,
                "min_parallel_work": m * d, "reduce_dim": d,
                "grad_check": lambda fn, a=(x,): fd_check_args(fn, a, (0,)),
            })
        return cases

    tasks.append(TaskSpec(
        "ood_vjp_row_softmax_entropy", "test_ood", "metal", "ood_vjp_reduce", "metal_vjp_softmax_entropy",
        vjp_prompt(
            "ood_vjp_row_softmax_entropy", "metal_vjp_softmax_entropy(logits: mx.array) -> mx.array",
            "Compute row-wise Shannon entropy `-sum(p * log(p), axis=-1)` where `p = softmax(logits, axis=-1)` on float32 `(M, D)` returning `(M,)` using parallel SIMD/threadgroup reductions in both forward and `.vjp`.",
        ),
        _o17,
        (
            "import mlx.core as mx\n\n"
            "_KF = mx.fast.metal_kernel(name='ov_ent_f', input_names=['x'], output_names=['out'], source='''\n"
            "uint row = threadgroup_position_in_grid.x, lid = thread_position_in_threadgroup.x, tgs = threads_per_threadgroup.x;\n"
            "uint D = x_shape[1], base = row * D;\n"
            "float lm = -INFINITY; for (uint c = lid; c < D; c += tgs) lm = metal::max(lm, x[base + c]);\n"
            "lm = simd_max(lm); threadgroup float sm[8]; uint sg = lid >> 5, lane = lid & 31, nsg = (tgs + 31) >> 5;\n"
            "if (lane == 0) sm[sg] = lm; threadgroup_barrier(mem_flags::mem_threadgroup);\n"
            "float gm = -INFINITY; for (uint i = 0; i < nsg; ++i) gm = metal::max(gm, sm[i]);\n"
            "threadgroup_barrier(mem_flags::mem_threadgroup);\n"
            "float ls = 0.0f, lxe = 0.0f;\n"
            "for (uint c = lid; c < D; c += tgs) { float v = x[base + c] - gm, e = metal::exp(v); ls += e; lxe += e * v; }\n"
            "ls = simd_sum(ls); lxe = simd_sum(lxe); threadgroup float b2[8];\n"
            "if (lane == 0) { sm[sg] = ls; b2[sg] = lxe; } threadgroup_barrier(mem_flags::mem_threadgroup);\n"
            "if (lid == 0) { float ts = 0.0f, txe = 0.0f; for (uint i = 0; i < nsg; ++i) { ts += sm[i]; txe += b2[i]; } out[row] = metal::log(ts) - txe / ts; }\n"
            "''')\n"
            "_KB = mx.fast.metal_kernel(name='ov_ent_b', input_names=['x', 'h', 'dy'], output_names=['dx'], source='''\n"
            "uint row = threadgroup_position_in_grid.x, lid = thread_position_in_threadgroup.x, tgs = threads_per_threadgroup.x;\n"
            "uint D = x_shape[1], base = row * D;\n"
            "float lm = -INFINITY; for (uint c = lid; c < D; c += tgs) lm = metal::max(lm, x[base + c]);\n"
            "lm = simd_max(lm); threadgroup float sm[8]; uint sg = lid >> 5, lane = lid & 31, nsg = (tgs + 31) >> 5;\n"
            "if (lane == 0) sm[sg] = lm; threadgroup_barrier(mem_flags::mem_threadgroup);\n"
            "float gm = -INFINITY; for (uint i = 0; i < nsg; ++i) gm = metal::max(gm, sm[i]);\n"
            "threadgroup_barrier(mem_flags::mem_threadgroup);\n"
            "float ls = 0.0f; for (uint c = lid; c < D; c += tgs) ls += metal::exp(x[base + c] - gm);\n"
            "ls = simd_sum(ls); if (lane == 0) sm[sg] = ls; threadgroup_barrier(mem_flags::mem_threadgroup);\n"
            "float ts = 0.0f; for (uint i = 0; i < nsg; ++i) ts += sm[i];\n"
            "float lse = gm + metal::log(ts), hv = h[row], dv = dy[row];\n"
            "for (uint c = lid; c < D; c += tgs) { float lp = x[base + c] - lse; dx[base + c] = -dv * metal::exp(lp) * (lp + hv); }\n"
            "''')\n\n"
            "@mx.custom_function\n"
            "def metal_vjp_softmax_entropy(logits: mx.array) -> mx.array:\n"
            "    xc = mx.contiguous(logits); m, d = xc.shape; tg = min(256, max(32, ((d + 31) // 32) * 32))\n"
            "    return _KF(inputs=[xc], grid=(m * tg, 1, 1), threadgroup=(tg, 1, 1), output_shapes=[(m,)], output_dtypes=[mx.float32])[0]\n\n"
            "@metal_vjp_softmax_entropy.vjp\n"
            "def _bwd(primals, cotangents, outputs):\n"
            "    xc, hc, dc = mx.contiguous(primals), mx.contiguous(outputs), mx.contiguous(cotangents)\n"
            "    m, d = xc.shape; tg = min(256, max(32, ((d + 31) // 32) * 32))\n"
            "    return _KB(inputs=[xc, hc, dc], grid=(m * tg, 1, 1), threadgroup=(tg, 1, 1), output_shapes=[(m, d)], output_dtypes=[mx.float32])[0]\n"
        ),
        required_attrs=("custom_function", "vjp"),
        require_parallel_reduce=True,
        require_parallel_reduce_bwd=True,
    ))

    # 18. SwiGLU + bias (3-input: silu(a + bias) * b)
    def _o18() -> list[dict]:
        g = rng(2018)
        cases = []
        for shape in [(1,), (11, 29), (7, 43)]:
            a = mx.array(g.standard_normal(shape).astype(np.float32))
            b = mx.array(g.standard_normal(shape).astype(np.float32))
            bi = mx.array(g.standard_normal(shape).astype(np.float32) * 0.5)
            z = a + bi
            ref = (z * mx.sigmoid(z)) * b
            cases.append({
                "args": (a, b, bi), "expected": ref, "rtol": 1e-4, "atol": 1e-4,
                "min_parallel_work": int(np.prod(shape)),
                "grad_check": lambda fn, ar=(a, b, bi): fd_check_args(fn, ar, (0, 1, 2)),
                "vjp_primals": [a, b, bi],
            })
        return cases

    tasks.append(TaskSpec(
        "ood_vjp_swiglu_bias", "test_ood", "metal", "ood_vjp_elem", "metal_vjp_swiglu_bias",
        vjp_prompt(
            "ood_vjp_swiglu_bias", "metal_vjp_swiglu_bias(a: mx.array, b: mx.array, bias: mx.array) -> mx.array",
            "Compute `silu(a + bias) * b` on float32 arrays of matching shape with Metal forward and `.vjp` returning `(da, db, dbias)`.",
        ),
        _o18,
        (
            "import mlx.core as mx\n\n"
            "_KF = mx.fast.metal_kernel(name='ov_swb_f', input_names=['a', 'b', 'bi'], output_names=['out'], source='''\n"
            "uint i = thread_position_in_grid.x; if (i >= (uint)a_shape[0]) return;\n"
            "float z = a[i] + bi[i]; out[i] = (z / (1.0f + metal::exp(-z))) * b[i];\n"
            "''')\n"
            "_KB = mx.fast.metal_kernel(name='ov_swb_b', input_names=['a', 'b', 'bi', 'dy'], output_names=['da', 'db', 'dbi'], source='''\n"
            "uint i = thread_position_in_grid.x; if (i >= (uint)a_shape[0]) return;\n"
            "float z = a[i] + bi[i], bv = b[i], dv = dy[i], s = 1.0f / (1.0f + metal::exp(-z));\n"
            "float dz = dv * bv * s * (1.0f + z * (1.0f - s));\n"
            "da[i] = dz; db[i] = dv * z * s; dbi[i] = dz;\n"
            "''')\n\n"
            "@mx.custom_function\n"
            "def metal_vjp_swiglu_bias(a: mx.array, b: mx.array, bias: mx.array) -> mx.array:\n"
            "    sh = a.shape; af, bf, bif = mx.contiguous(a).reshape(-1), mx.contiguous(b).reshape(-1), mx.contiguous(bias).reshape(-1); n = af.size\n"
            "    tg = min(256, max(1, n)); grid = ((n + tg - 1) // tg) * tg\n"
            "    return _KF(inputs=[af, bf, bif], grid=(grid, 1, 1), threadgroup=(tg, 1, 1), output_shapes=[(n,)], output_dtypes=[mx.float32])[0].reshape(sh)\n\n"
            "@metal_vjp_swiglu_bias.vjp\n"
            "def _bwd(primals, cotangents, outputs):\n"
            "    a, b, bi = primals; sh = a.shape\n"
            "    af, bf, bif, df = mx.contiguous(a).reshape(-1), mx.contiguous(b).reshape(-1), mx.contiguous(bi).reshape(-1), mx.contiguous(cotangents).reshape(-1); n = af.size\n"
            "    tg = min(256, max(1, n)); grid = ((n + tg - 1) // tg) * tg\n"
            "    da, db, dbi = _KB(inputs=[af, bf, bif, df], grid=(grid, 1, 1), threadgroup=(tg, 1, 1), output_shapes=[(n,), (n,), (n,)], output_dtypes=[mx.float32, mx.float32, mx.float32])\n"
            "    return da.reshape(sh), db.reshape(sh), dbi.reshape(sh)\n"
        ),
        required_attrs=("custom_function", "vjp"),
    ))

    return tasks
