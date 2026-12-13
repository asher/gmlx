# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Asher Feldman
# Portions copyright (c) 2024 Apple Inc. (mlx rms_single_row, MIT).
"""One Metal kernel for an RMSNorm and the adds around it in Hy4-flash.

A MoE block's output is the routed experts' sum plus the shared experts'
output, normed (``ffn_post_norm``); the DFly2 drafter's layers add that,
and their attention's normed output, to the residual. The ops take an add
dispatch before the norm and one after. ``add_norm`` runs them in the
norm's dispatch: mlx's ``rms_single_row`` (``mx.fast.rms_norm`` up to 4096
wide) with the add read in and the residual add written out, each in the
row's type as the add ops round them, so the output carries the ops'
bits; ``tests/models/test_hy_v4_flash_norm_kernels.py`` holds it to that.

``GMLX_HY4_ADD_NORM=0`` restores the ops.

``proj_norm`` runs the MLA query's low-rank projection and its
``q_a_layernorm`` as kq's ``quantized_matmul_rms_norm``: one dispatch at
decode for a q8_0 weight, with the bits of the two ops.
``GMLX_HY4_QA_NORM_FOLD=0`` restores the ops.
"""

import functools
import struct

import mlx.core as mx

from gmlx.envflags import env_bool

# mlx's rms_single_row, four values a thread, the threadgroup the row's
# width over four in whole simdgroups. @X@ reads value i of the row and
# @OUT@ writes the normed value y.
_ADD_NORM = """
        constexpr int SIMD_SIZE = 32;
        constexpr int N_READS = 4;
        uint gid = threadgroup_position_in_grid.x;
        uint lid = thread_position_in_threadgroup.x;
        uint simd_lane_id = thread_index_in_simdgroup;
        uint simd_group_id = simdgroup_index_in_threadgroup;
        const float eps = as_type<float>(uint(EPS_BITS));

        threadgroup float local_inv_mean[1];
        threadgroup float local_sums[SIMD_SIZE];

        const size_t at = gid * size_t(D) + lid * N_READS;
        const bool whole = lid * N_READS + N_READS <= uint(D);
        T xs[N_READS];
        float acc = 0;
        for (int i = 0; i < N_READS; i++) {
            if (whole || (lid * N_READS + i) < uint(D)) {
                xs[i] = @X@;
                float xi = xs[i];
                acc += xi * xi;
            }
        }
        acc = simd_sum(acc);
        if (simd_group_id == 0) {
            local_sums[simd_lane_id] = 0;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (simd_lane_id == 0) {
            local_sums[simd_group_id] = acc;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (simd_group_id == 0) {
            acc = simd_sum(local_sums[simd_lane_id]);
            if (simd_lane_id == 0) {
                local_inv_mean[0] = metal::precise::rsqrt(acc / uint(D) + eps);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (int i = 0; i < N_READS; i++) {
            if (whole || (lid * N_READS + i) < uint(D)) {
                T y = w[lid * N_READS + i]
                    * static_cast<T>(xs[i] * local_inv_mean[0]);
                out[at + i] = @OUT@;
            }
        }
"""


@functools.cache
def _kernel(added: bool, resid: bool):
    if mx.default_device() != mx.gpu or not mx.metal.is_available():
        return None
    inputs = ["a"] + (["b"] if added else []) + (["r"] if resid else [])
    source = (_ADD_NORM
              .replace("@X@", "a[at + i] + b[at + i]" if added
                       else "a[at + i]")
              .replace("@OUT@", "r[at + i] + y" if resid else "y"))
    return mx.fast.metal_kernel(
        name="hy4_flash_add_norm" + ("_b" if added else "")
        + ("_r" if resid else ""),
        input_names=inputs + ["w"],
        output_names=["out"],
        source=source,
        ensure_row_contiguous=True,
    )


def _eligible(a, others, norm) -> bool:
    w = getattr(norm, "weight", None)
    D = a.shape[-1] if a.ndim else 0
    return (
        a.dtype in (mx.float16, mx.bfloat16)
        and 0 < D <= 4096
        and w is not None
        and w.shape == (D,)
        and w.dtype == a.dtype
        and all(o.shape == a.shape and o.dtype == a.dtype for o in others)
        and not getattr(norm, "training", False)
        and mx.default_device() == mx.gpu
        and env_bool("GMLX_HY4_ADD_NORM", True)
        and _kernel(False, False) is not None
    )


def add_norm(norm, a: mx.array, b: mx.array | None = None,
             resid: mx.array | None = None) -> mx.array:
    """``[resid +] norm(a [+ b])`` for an ``nn.RMSNorm`` ``norm``: one
    dispatch where the kernel applies, with the ops' bits."""
    others = [o for o in (b, resid) if o is not None]
    if not _eligible(a, others, norm):
        y = norm(a if b is None else a + b)
        return y if resid is None else resid + y
    D = a.shape[-1]
    rows = a.size // D
    tg = 32 * ((D + 4 * 32 - 1) // (4 * 32))
    eps = struct.unpack("<I", struct.pack("<f", norm.eps))[0]
    return _kernel(b is not None, resid is not None)(
        inputs=[a, *others, norm.weight],
        template=[("T", a.dtype), ("D", D), ("EPS_BITS", eps)],
        grid=(rows * tg, 1, 1),
        threadgroup=(tg, 1, 1),
        output_shapes=[a.shape],
        output_dtypes=[a.dtype],
    )[0]


@functools.cache
def _proj_norm_op():
    try:
        import mlx_kquant as kq
        from mlx_kquant.nn import KQuantLinear
    except ImportError:
        return None
    op = getattr(kq, "quantized_matmul_rms_norm", None)
    return None if op is None else (op, KQuantLinear)


def proj_norm(proj, norm, x: mx.array) -> mx.array:
    """``norm(proj(x))`` for a kq linear ``proj`` and an ``nn.RMSNorm``
    ``norm``: kq's one op where it applies, which keeps the two ops' bits
    and runs them as one dispatch on one q8_0 row."""
    got = _proj_norm_op()
    w = getattr(norm, "weight", None)
    if (
        got is None
        or type(proj) is not got[1]
        or "_gmlx_site_name" in proj.__dict__
        or proj.kquant_type != "q8_0"
        or "bias" in proj
        or "out_scale" in proj
        or x.dtype not in (mx.float16, mx.bfloat16)
        or w is None
        or w.dtype != x.dtype
        or getattr(norm, "training", False)
        or not env_bool("GMLX_HY4_QA_NORM_FOLD", True)
    ):
        return norm(proj(x))
    return got[0](x, proj["weight"], proj["scales"], "q8_0", w, norm.eps)


@functools.cache
def _proj_norm_pair_op():
    try:
        import mlx_kquant as kq
        from mlx_kquant.nn import KQuantLinear
    except ImportError:
        return None
    op = getattr(kq, "quantized_matmul_rms_norm_pair", None)
    return None if op is None else (op, KQuantLinear)


def _plain_q8(proj, cls) -> bool:
    return (type(proj) is cls and "_gmlx_site_name" not in proj.__dict__
            and proj.kquant_type == "q8_0"
            and "bias" not in proj and "out_scale" not in proj)


def proj_norm_pair(proj, norm, proj2, x: mx.array):
    """``(norm(proj(x)), proj2(x))`` for kq linears ``proj`` and ``proj2``
    on one ``x`` and an ``nn.RMSNorm`` ``norm``: kq's one op where it
    applies, which keeps the ops' bits and runs both as one dispatch on
    one q8_0 row (a decode step), and as the two ops on more rows."""
    got = _proj_norm_pair_op()
    w = getattr(norm, "weight", None)
    if (
        got is None
        or not _plain_q8(proj, got[1])
        or not _plain_q8(proj2, got[1])
        or x.dtype not in (mx.float16, mx.bfloat16)
        or w is None
        or w.dtype != x.dtype
        or getattr(norm, "training", False)
        or not env_bool("GMLX_HY4_QA_NORM_FOLD", True)
        or not env_bool("GMLX_HY4_QKVA_PAIR", True)
    ):
        return proj_norm(proj, norm, x), proj2(x)
    a, b = got[0](x, proj["weight"], proj["scales"], "q8_0", w, norm.eps,
                  proj2["weight"], proj2["scales"])
    return a, b
