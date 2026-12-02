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
