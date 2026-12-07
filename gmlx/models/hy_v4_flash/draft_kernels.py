# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Asher Feldman
"""A fused Metal kernel for the Hy4-flash DFly2 block's attention context.

A draft layer's context is the target cache's key rows the indexer picked
for the row before the anchor, its group's rows up to that row, and a bias
that drops the rest. The ops path builds the row list, the keep mask and
the bias in about fifteen dispatches, then gathers the rows. Here the
context is one dispatch (``context``). It only moves values, so it
carries the ops path's bits; ``tests/models/test_hy_v4_flash_draft_kernels.py``
holds it to that.

``GMLX_HY4_DRAFT_KERNELS=0`` restores the ops path.
"""

import functools

import mlx.core as mx

from gmlx.envflags import env_bool

# One thread a run of four values of a row: the row's place in the list
# (a picked pool's row, or the group's), kept or not, then its gather.
# A dropped row reads row 0 and a negative row wraps, as mx.take reads
# the ops path's list.
_CONTEXT = """
        uint gid = thread_position_in_grid.x;
        constexpr uint D = RANK + P;
        constexpr uint D4 = D / 4;
        uint row = gid / D4;
        uint c = (gid % D4) * 4;
        uint K = uint(sel_shape[0]);
        if (row >= K * R + R) {
            return;
        }
        int a = anc[0];
        int q = a - 1;
        int g = q / int(R);
        int pos;
        bool keep;
        if (row < K * R) {
            int s = sel[row / R];
            pos = s * int(R) + int(row % R);
            keep = s < g && pos < a;
        } else {
            pos = g * int(R) + int(row - K * R);
            keep = pos <= q && pos < a;
        }
        int i = keep ? pos : 0;
        if (i < 0) {
            i += int(keys_shape[2]);
        }
        const device T* src = keys + size_t(i) * D + c;
        if (c < RANK) {
            device T* dst = lat + size_t(row) * RANK + c;
            for (uint j = 0; j < 4; j++) {
                dst[j] = src[j];
            }
        } else {
            device T* dst = pe + size_t(row) * P + (c - RANK);
            for (uint j = 0; j < 4; j++) {
                dst[j] = src[j];
            }
        }
        if (c == 0) {
            bias[row] = keep ? 0.0f : -1e30f;
        }
"""


@functools.cache
def _kernels():
    if mx.default_device() != mx.gpu or not mx.metal.is_available():
        return None
    context = mx.fast.metal_kernel(
        name="hy4_flash_draft_context",
        input_names=["keys", "sel", "anc"],
        output_names=["lat", "pe", "bias"],
        source=_CONTEXT,
        ensure_row_contiguous=True,
    )
    return context


def _on(dtype, rank: int, rope: int) -> bool:
    return (
        dtype in (mx.float16, mx.bfloat16)
        and rank % 4 == 0
        and rope % 4 == 0
        and mx.default_device() == mx.gpu
        and env_bool("GMLX_HY4_DRAFT_KERNELS", True)
        and _kernels() is not None
    )


def context_eligible(keys: mx.array, sel: mx.array, rank: int) -> bool:
    """Key rows [1, 1, N, rank + rope] in a 16-bit type and int32 picks
    [K] on the GPU."""
    return (
        keys.ndim == 4
        and keys.shape[:2] == (1, 1)
        and sel.ndim == 1
        and sel.size > 0
        and sel.dtype == mx.int32
        and _on(keys.dtype, rank, keys.shape[-1] - rank)
    )


def context(keys: mx.array, sel: mx.array, anchor, r: int, rank: int):
    """``(latent [1, 1, M, rank], k_pe [1, 1, M, rope], bias [M] float32)``
    of the row before ``anchor`` (an int, or an int32 array a counted
    draft has not read): the rows of each picked pool of ``sel`` [K] that
    ends before that row's group, then the group's rows up to the row;
    M = (K + 1) * r. A dropped row holds row 0 with a bias of -1e30."""
    rope = keys.shape[-1] - rank
    m = (sel.shape[0] + 1) * r
    anc = (anchor.astype(mx.int32).reshape(1) if isinstance(anchor, mx.array)
           else mx.array([anchor], dtype=mx.int32))
    n = m * (rank + rope) // 4
    lat, pe, bias = _kernels()(
        inputs=[keys, sel, anc],
        template=[("T", keys.dtype), ("R", r), ("RANK", rank), ("P", rope)],
        grid=(n, 1, 1),
        threadgroup=(min(256, n), 1, 1),
        output_shapes=[(1, 1, m, rank), (1, 1, m, rope), (m,)],
        output_dtypes=[keys.dtype, keys.dtype, mx.float32],
    )
    return lat, pe, bias
