# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Asher Feldman
"""Fused Metal kernels for the key row and the query rows of a decode step.

The ops path builds a key row in three dispatches (the latent's RMSNorm,
rope on the rope half, the join of the two) and the query rows in two
(rope on the rope half, the join with the absorbed latent half). Each is
one dispatch here. Both repeat the arithmetic of ``mx.fast.rms_norm`` and
``mx.fast.rope`` step for step, so the rows carry the ops path's bits;
``tests/models/test_hy_v4_flash_row_kernels.py`` holds them to that.

A call takes the first row's position or a position each of its ``L``
rows, shared by every sequence of the batch, or (``rows``, the PB flag
of the kernels) a position each sequence and row: a decode batch, whose
rows sit at their own positions. ``GMLX_HY4_ROW_KERNEL=0`` restores the
ops path. The indexer's query
(``idx_q``: the rope, the join and the cast to the pool's type) is one
dispatch the same way; ``GMLX_HY4_IDX_Q_KERNEL=0`` restores its ops.

The router's logits (``router_logits``: the MoE gates of Hy4-flash, its
DFly2 drafter and Hy4, and the Hy4-flash indexer's head weights) have a
one-row kernel and a rows kernel that reads the gate once for a call of
a few rows, taken by the gate's shape (``rows_kernel_rows``);
``GMLX_HY4_ROUTER_ROWS=0`` keeps every call on the one-row kernel. The
row list of the indexer's picked pools has one too (``picked_rows``);
``GMLX_HY4_PICKED_KERNEL=0`` restores its ops.
"""

import ctypes
import functools
import math

import mlx.core as mx
import mlx.nn as nn

from gmlx.envflags import env_bool

# Rows per call: a decode step or an MTP verify block.
MAX_ROWS = 8
# The latent width fills a threadgroup of 128 at four values a thread, and
# the rope half's 32 pairs take the first 32 threads.
LATENT = 512
ROPE = 64

_KV_ROW = """
        uint tid  = thread_position_in_threadgroup.x;
        uint row  = threadgroup_position_in_grid.x;
        uint lane = thread_index_in_simdgroup;
        uint sg   = simdgroup_index_in_threadgroup;

        constexpr int W = R + P;

        const device T* xr = x_in + row * W;
        device T* orow = out + row * W;

        threadgroup float sums[32];
        threadgroup float inv_sh[1];

        // mx.fast.rms_norm's reduction: four values a thread, a sum per
        // simdgroup, then a sum of those.
        float acc = 0;
        for (int i = 0; i < 4; i++) {
            float xi = xr[tid * 4 + i];
            acc += xi * xi;
        }
        acc = simd_sum(acc);
        if (sg == 0) {
            sums[lane] = 0;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (lane == 0) {
            sums[sg] = acc;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg == 0) {
            acc = simd_sum(sums[lane]);
            if (lane == 0) {
                inv_sh[0] = metal::precise::rsqrt(acc / uint(R) + consts[1]);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (int i = 0; i < 4; i++) {
            orow[tid * 4 + i] =
                w[tid * 4 + i] * static_cast<T>(xr[tid * 4 + i] * inv_sh[0]);
        }

        // mx.fast.rope on the rope half: consecutive pairs (TRAD), else
        // the NeoX halves.
        if (tid < P / 2) {
            float d = static_cast<float>(tid) / static_cast<float>(P / 2);
            float inv_freq = metal::exp2(-d * consts[0]);
            float theta = static_cast<float>(pos[PB ? row : row % L]) * inv_freq;
            float costheta = metal::fast::cos(theta);
            float sintheta = metal::fast::sin(theta);
            uint i1 = TRAD ? 2 * tid : tid;
            uint i2 = TRAD ? 2 * tid + 1 : tid + P / 2;
            float x1 = static_cast<float>(xr[R + i1]);
            float x2 = static_cast<float>(xr[R + i2]);
            orow[R + i1] = static_cast<T>(x1 * costheta - x2 * sintheta);
            orow[R + i2] = static_cast<T>(x1 * sintheta + x2 * costheta);
        }
"""

_Q_ROW = """
        uint gid = thread_position_in_grid.x;
        uint row = gid / 32;
        uint t   = gid % 32;
        // emb is [B, H, L, R]; q_in is [B, L, H, QD].
        uint l = row % L;
        uint h = (row / L) % H;
        uint b = row / (L * H);

        constexpr int W = R + P;
        const device T* er = emb + row * R;
        const device T* qr = q_in + ((b * L + l) * H + h) * QD + (QD - P);
        device T* orow = out + row * W;

        for (uint i = t; i < R; i += 32) {
            orow[i] = er[i];
        }

        float d = static_cast<float>(t) / static_cast<float>(P / 2);
        float inv_freq = metal::exp2(-d * consts[0]);
        float theta = static_cast<float>(pos[PB ? b * L + l : l]) * inv_freq;
        float costheta = metal::fast::cos(theta);
        float sintheta = metal::fast::sin(theta);
        uint i1 = TRAD ? 2 * t : t;
        uint i2 = TRAD ? 2 * t + 1 : t + P / 2;
        float x1 = static_cast<float>(qr[i1]);
        float x2 = static_cast<float>(qr[i2]);
        orow[R + i1] = static_cast<T>(x1 * costheta - x2 * sintheta);
        orow[R + i2] = static_cast<T>(x1 * sintheta + x2 * costheta);
"""

# The indexer's query: its projection's heads [B, L, H, R + P] to
# [B, H, L, R + P], the rope half rotated in the projection's type, all in
# the pool's type OT, as the ops path's rope, join and cast leave it.
_IDX_Q = """
        uint gid = thread_position_in_grid.x;
        uint row = gid / 32;
        uint t   = gid % 32;
        uint l = row % L;
        uint h = (row / L) % H;
        uint b = row / (L * H);

        constexpr int W = R + P;
        const device T* qr = q_in + ((b * L + l) * H + h) * W;
        device OT* orow = out + row * W;

        for (uint i = t; i < R; i += 32) {
            orow[i] = static_cast<OT>(qr[i]);
        }

        float d = static_cast<float>(t) / static_cast<float>(P / 2);
        float inv_freq = metal::exp2(-d * consts[0]);
        float theta = static_cast<float>(pos[PB ? b * L + l : l]) * inv_freq;
        float costheta = metal::fast::cos(theta);
        float sintheta = metal::fast::sin(theta);
        uint i1 = TRAD ? 2 * t : t;
        uint i2 = TRAD ? 2 * t + 1 : t + P / 2;
        float x1 = static_cast<float>(qr[R + i1]);
        float x2 = static_cast<float>(qr[R + i2]);
        orow[R + i1] = static_cast<OT>(
            static_cast<T>(x1 * costheta - x2 * sintheta));
        orow[R + i2] = static_cast<OT>(
            static_cast<T>(x1 * sintheta + x2 * costheta));
"""


@functools.cache
def _idx_q_kernel():
    if mx.default_device() != mx.gpu or not mx.metal.is_available():
        return None
    return mx.fast.metal_kernel(
        name="hy4_flash_idx_q",
        input_names=["q_in", "pos", "consts"],
        output_names=["out"],
        source=_IDX_Q,
        ensure_row_contiguous=True,
    )


def idx_q_eligible(q_lin: mx.array, rope, heads: int, head_dim: int,
                   out_dtype) -> bool:
    """A decode-width projection [B, L, heads * head_dim] in a 16-bit type
    whose rope half is ``ROPE`` wide under a plain rope, to a 16-bit
    query, on the GPU."""
    return (
        q_lin.ndim == 3
        and q_lin.shape[1] <= MAX_ROWS
        and q_lin.shape[2] == heads * head_dim
        and head_dim > ROPE
        and q_lin.dtype in (mx.float16, mx.bfloat16)
        and out_dtype in (mx.float16, mx.bfloat16)
        and type(rope) is nn.RoPE
        and rope.dims == ROPE
        and rope.scale == 1.0
        and mx.default_device() == mx.gpu
        and env_bool("GMLX_HY4_IDX_Q_KERNEL", True)
        and _idx_q_kernel() is not None
    )


def idx_q(q_lin: mx.array, rope, at, heads: int, out_dtype,
          rows: bool = False) -> mx.array:
    """The indexer's query [B, heads, L, head_dim] in ``out_dtype`` from its
    projection ``q_lin`` [B, L, heads * head_dim]: the trailing ``ROPE``
    values of each head rotated at ``at`` as in ``kv_row``, in
    ``q_lin``'s type, then cast."""
    B, L, N = q_lin.shape
    D = N // heads
    return _idx_q_kernel()(
        inputs=[q_lin, _positions(at, L), _consts(float(rope.base), 0.0)],
        template=[
            ("T", q_lin.dtype),
            ("OT", out_dtype),
            ("R", D - ROPE),
            ("P", ROPE),
            ("H", heads),
            ("L", L),
            ("TRAD", bool(rope.traditional)),
            ("PB", bool(rows)),
        ],
        grid=(B * heads * L * 32, 1, 1),
        threadgroup=(32, 1, 1),
        output_shapes=[(B, heads, L, D)],
        output_dtypes=[out_dtype],
    )[0]


@functools.cache
def _kernels():
    if mx.default_device() != mx.gpu or not mx.metal.is_available():
        return None
    kv = mx.fast.metal_kernel(
        name="hy4_flash_kv_row",
        input_names=["x_in", "w", "pos", "consts"],
        output_names=["out"],
        source=_KV_ROW,
        ensure_row_contiguous=True,
    )
    q = mx.fast.metal_kernel(
        name="hy4_flash_q_row",
        input_names=["emb", "q_in", "pos", "consts"],
        output_names=["out"],
        source=_Q_ROW,
        ensure_row_contiguous=True,
    )
    return kv, q


def _log2f(x: float) -> float:
    """log2 in fp32 as mx.fast.rope takes it."""
    try:
        fn = ctypes.CDLL(None).log2f
        fn.restype = ctypes.c_float
        fn.argtypes = [ctypes.c_float]
        return float(fn(x))
    except (OSError, AttributeError):  # pragma: no cover - libm is there
        return math.log2(x)


@functools.cache
def _consts(theta: float, eps: float) -> mx.array:
    """log2 of the rope base and the norm's eps, as the kernels read them."""
    out = mx.array([_log2f(theta), eps], dtype=mx.float32)
    mx.eval(out)
    return out


def _positions(at, L: int) -> mx.array:
    if isinstance(at, mx.array):
        return at
    return mx.array([at + j for j in range(L)], dtype=mx.int32)


@functools.lru_cache(maxsize=8)
def batch_positions(at: tuple) -> mx.array:
    """The positions (int32 [B]) of a decode batch's rows, one token a row,
    for the kernels' ``rows`` calls: built on the host once a step, shared
    by its layers."""
    return mx.array(at, dtype=mx.int32)


def eligible(x: mx.array, norm, rope, latent: int, rope_dims: int) -> bool:
    """A decode-width call on the GPU in a 16-bit type, with a plain rope
    (either pair order) and a norm weight in the row's type."""
    return (
        x.ndim == 3
        and x.shape[1] <= MAX_ROWS
        and latent == LATENT
        and rope_dims == ROPE
        and x.dtype in (mx.float16, mx.bfloat16)
        and type(rope) is nn.RoPE
        and rope.scale == 1.0
        and "weight" in norm
        and norm.weight.dtype == x.dtype
        and mx.default_device() == mx.gpu
        and env_bool("GMLX_HY4_ROW_KERNEL", True)
        and _kernels() is not None
    )


def kv_row(compressed, norm, rope, at, rows: bool = False) -> mx.array:
    """``compressed`` [B, L, 512 + 64] -> the key rows [B, 1, L, 576]: the
    latent through ``norm``, the rope half rotated at ``at``, the first
    row's position or the rows' positions (int32 [L]), or with ``rows``
    each sequence's and row's (int32 [B * L])."""
    B, L, W = compressed.shape
    kernel = _kernels()[0]
    return kernel(
        inputs=[compressed, norm.weight, _positions(at, L),
                _consts(float(rope.base), float(norm.eps))],
        template=[
            ("T", compressed.dtype),
            ("R", LATENT),
            ("P", ROPE),
            ("L", L),
            ("TRAD", bool(rope.traditional)),
            ("PB", bool(rows)),
        ],
        grid=(B * L * 128, 1, 1),
        threadgroup=(128, 1, 1),
        output_shapes=[(B, 1, L, W)],
        output_dtypes=[compressed.dtype],
    )[0]


def q_row(emb, q_flat, rope, at, rows: bool = False) -> mx.array:
    """The query rows [B, H, L, 576]: ``emb`` [B, H, L, 512] beside the
    rope half of ``q_flat`` [B, L, H * QD], rotated at ``at`` as in
    ``kv_row``."""
    B, H, L, R = emb.shape
    qd = q_flat.shape[-1] // H
    kernel = _kernels()[1]
    return kernel(
        inputs=[emb, q_flat, _positions(at, L),
                _consts(float(rope.base), 0.0)],
        template=[
            ("T", emb.dtype),
            ("R", LATENT),
            ("P", ROPE),
            ("H", H),
            ("L", L),
            ("QD", qd),
            ("TRAD", bool(rope.traditional)),
            ("PB", bool(rows)),
        ],
        grid=(B * H * L * 32, 1, 1),
        threadgroup=(32, 1, 1),
        output_shapes=[(B, H, L, R + ROPE)],
        output_dtypes=[emb.dtype],
    )[0]


# The router's logits at a decode step: each expert row of the fp32 gate
# is one threadgroup of 64 threads, each a 64th of the row against the
# token's bf16 row, so a row of 3072 is read by 64 threads at once instead
# of by one matmul thread group a row.
ROUTER_THREADS = 64

_ROUTER_LOGITS = """
        uint tid = thread_index_in_threadgroup;
        uint row = threadgroup_position_in_grid.x;
        uint e = row % E;
        uint t = row / E;
        constexpr uint CH = K / 64;
        const device float* wr = w + e * K + tid * CH;
        const device T* xr = x + t * K + tid * CH;
        float acc = 0;
        for (uint i = 0; i < CH; i += 4) {
            float4 wv = *(const device packed_float4*)(wr + i);
            acc += wv.x * float(xr[i]) + wv.y * float(xr[i + 1])
                + wv.z * float(xr[i + 2]) + wv.w * float(xr[i + 3]);
        }
        acc = simd_sum(acc);
        threadgroup float part[2];
        if (thread_index_in_simdgroup == 0) {
            part[simdgroup_index_in_threadgroup] = acc;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 0) {
            out[row] = part[0] + part[1];
        }
"""


# The same sums for a call of up to MAX_ROWS rows: a threadgroup holds its
# 64th of an expert row in registers and runs every row against it, so
# the gate is read once a call rather than once a row. Each sum keeps the
# one-row kernel's order, so the logits keep its bits.
_ROUTER_LOGITS_ROWS = """
        uint tid = thread_index_in_threadgroup;
        uint e = threadgroup_position_in_grid.x;
        constexpr uint CH = K / 64;
        const device float* wr = w + e * K + tid * CH;
        float4 wv[CH / 4];
        for (uint i = 0; i < CH; i += 4) {
            wv[i / 4] = *(const device packed_float4*)(wr + i);
        }
        threadgroup float part[ROWS][2];
        for (uint t = 0; t < ROWS; t++) {
            const device T* xr = x + t * K + tid * CH;
            float acc = 0;
            for (uint i = 0; i < CH; i += 4) {
                float4 v = wv[i / 4];
                acc += v.x * float(xr[i]) + v.y * float(xr[i + 1])
                    + v.z * float(xr[i + 2]) + v.w * float(xr[i + 3]);
            }
            acc = simd_sum(acc);
            if (thread_index_in_simdgroup == 0) {
                part[t][simdgroup_index_in_threadgroup] = acc;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid < ROWS) {
            out[tid * E + e] = part[tid][0] + part[tid][1];
        }
"""


@functools.cache
def _router_kernel():
    if mx.default_device() != mx.gpu or not mx.metal.is_available():
        return None
    return mx.fast.metal_kernel(
        name="hy4_flash_router_logits",
        input_names=["w", "x"],
        output_names=["out"],
        source=_ROUTER_LOGITS,
        ensure_row_contiguous=True,
    )


@functools.cache
def _router_rows_kernel():
    if mx.default_device() != mx.gpu or not mx.metal.is_available():
        return None
    return mx.fast.metal_kernel(
        name="hy4_flash_router_logits_rows",
        input_names=["w", "x"],
        output_names=["out"],
        source=_ROUTER_LOGITS_ROWS,
        ensure_row_contiguous=True,
    )


def router_eligible(x: mx.array, weight: mx.array,
                    switch: str = "GMLX_HY4_ROUTER_SPLIT") -> bool:
    """A decode-width call on the GPU: 16-bit rows against an fp32 gate
    whose width splits into 64 runs of whole float4s. ``switch`` names
    the caller's kill switch."""
    return (
        x.size // x.shape[-1] <= MAX_ROWS
        and x.dtype in (mx.float16, mx.bfloat16)
        and weight.dtype == mx.float32
        and weight.ndim == 2
        and weight.shape[1] == x.shape[-1]
        and weight.shape[1] % (ROUTER_THREADS * 4) == 0
        and mx.default_device() == mx.gpu
        and env_bool(switch, True)
        and _router_kernel() is not None
    )


def batch_router_eligible(x: mx.array, weight: mx.array,
                          switch: str = "GMLX_HY4_ROUTER_SPLIT") -> bool:
    """``router_eligible``, and also a decode batch of any width: one
    token a row, each row on the one-row kernel, at float32 as alone. One
    GEMM over the rows runs TF32 on an M5."""
    K = x.shape[-1]
    rows = x.size // K
    if rows <= MAX_ROWS:
        return router_eligible(x, weight, switch)
    return x.ndim >= 2 and x.shape[-2] == 1 and router_eligible(
        x.reshape(rows, K)[:1], weight, switch)


# The rows of the picked pools a call reads: thread per row, the pool's
# first row plus the row's place in it, or -1 for a pool that ends at or
# after the query's own group. One dispatch for the ops path's five
# (multiply, add, compare, broadcast, select).
_PICKED_ROWS = """
        uint gid = thread_position_in_grid.x;
        uint L = uint(sel_shape[1]);
        uint K = uint(sel_shape[2]);
        uint p = gid / R;
        if (p >= uint(sel_shape[0]) * L * K) {
            return;
        }
        int s = sel[p];
        int l = int((p / K) % L);
        out[gid] = s < own[l] ? s * R + int(gid % R) : -1;
"""


@functools.cache
def _picked_kernel():
    if mx.default_device() != mx.gpu or not mx.metal.is_available():
        return None
    return mx.fast.metal_kernel(
        name="hy4_flash_picked_rows",
        input_names=["sel", "own"],
        output_names=["out"],
        source=_PICKED_ROWS,
        ensure_row_contiguous=True,
    )


def picked_eligible(sel: mx.array, own: mx.array) -> bool:
    """int32 picks [B, L, K], not empty, and groups [1, L, 1] on the GPU."""
    return (
        sel.ndim == 3
        and sel.size > 0
        and sel.dtype == mx.int32
        and own.dtype == mx.int32
        and own.size == sel.shape[1]
        and mx.default_device() == mx.gpu
        and env_bool("GMLX_HY4_PICKED_KERNEL", True)
        and _picked_kernel() is not None
    )


def picked_rows(sel: mx.array, own: mx.array, r: int) -> mx.array:
    """The rows [B, L, K * r] of the pools ``sel`` [B, L, K] picks: pool
    ``s`` gives rows ``s * r`` to ``s * r + r - 1`` where ``s`` is below
    the query's group ``own`` [1, L, 1], else -1s. The ops path's values."""
    B, L, K = sel.shape
    n = B * L * K * r
    return _picked_kernel()(
        inputs=[sel, own.reshape(L)],
        template=[("R", r)],
        grid=(n, 1, 1),
        threadgroup=(min(256, n), 1, 1),
        output_shapes=[(B, L, K * r)],
        output_dtypes=[mx.int32],
    )[0]


# A decode batch's: each sequence and row with its own group (``own``
# [B * L]) and its first column (``base`` [B], the row's left padding),
# and -1 for a row whose selection does not bind (picks of -1).
_PICKED_ROWS_B = """
        uint gid = thread_position_in_grid.x;
        uint L = uint(sel_shape[1]);
        uint K = uint(sel_shape[2]);
        uint p = gid / R;
        if (p >= uint(sel_shape[0]) * L * K) {
            return;
        }
        int s = sel[p];
        uint bl = p / K;
        out[gid] = (s >= 0 && s < own[bl])
            ? s * R + int(gid % R) + base[bl / L] : -1;
"""


@functools.cache
def _picked_batch_kernel():
    if mx.default_device() != mx.gpu or not mx.metal.is_available():
        return None
    return mx.fast.metal_kernel(
        name="hy4_flash_picked_rows_b",
        input_names=["sel", "own", "base"],
        output_names=["out"],
        source=_PICKED_ROWS_B,
        ensure_row_contiguous=True,
    )


def picked_batch_eligible(sel: mx.array) -> bool:
    """int32 picks [B, L, K], not empty, on the GPU."""
    return (
        sel.ndim == 3
        and sel.size > 0
        and sel.dtype == mx.int32
        and mx.default_device() == mx.gpu
        and env_bool("GMLX_HY4_PICKED_KERNEL", True)
        and _picked_batch_kernel() is not None
    )


def picked_rows_batch(sel: mx.array, own: mx.array, base: mx.array,
                      r: int) -> mx.array:
    """``picked_rows`` of a decode batch: the rows [B, L, K * r] of the
    pools ``sel`` [B, L, K] picks, pool ``s`` giving rows ``base[b] + s *
    r`` on where ``0 <= s < own[b, l]`` (``own`` int32 [B, L, 1]), else
    -1s. The ops path's values."""
    B, L, K = sel.shape
    n = B * L * K * r
    return _picked_batch_kernel()(
        inputs=[sel, own.reshape(B * L), base],
        template=[("R", r)],
        grid=(n, 1, 1),
        threadgroup=(min(256, n), 1, 1),
        output_shapes=[(B, L, K * r)],
        output_dtypes=[mx.int32],
    )[0]


def rows_kernel_rows(experts: int, width: int) -> int:
    """The most rows a call against a gate of ``experts`` rows ``width``
    wide takes to the rows kernel; 1 for none. The rows kernel runs a
    threadgroup an expert over every row, the one-row kernel a threadgroup
    an expert and row. Timed against each other at 2 to 8 rows (M5 Ultra,
    op-level chains), by class:

    - 512 experts, 3072 wide (the Hy4-flash gate): ahead at every count.
    - 256 experts, 6144 wide (the Hy4 gate): ahead at 2 rows, level at 3,
      behind from 4.
    - 128 experts, 3072 wide (the Hy4-flash drafter's gate): ahead at 2
      rows, level at 3 to 5, behind from 6.
    - 16 experts, 3072 wide (the Hy4-flash indexer's head weights): behind
      at every count.

    512 experts or more past 3072 wide take 2 rows, the count ahead at both
    widths timed. Counts between 16 and 128 are untimed and keep the
    one-row kernel."""
    if experts >= 512:
        return MAX_ROWS if width <= 3072 else 2
    return 2 if experts >= 128 else 1


def _router_rows(x: mx.array, weight: mx.array) -> mx.array:
    # ROWS a template argument: a runtime count with a MAX_ROWS array timed
    # slower at some widths, so each width is its own kernel
    # (warm_router_rows builds them at load).
    E, K = weight.shape
    return _router_rows_kernel()(
        inputs=[weight, x],
        template=[("T", x.dtype), ("E", E), ("K", K), ("ROWS", x.size // K)],
        grid=(E * ROUTER_THREADS, 1, 1),
        threadgroup=(ROUTER_THREADS, 1, 1),
        output_shapes=[x.shape[:-1] + (E,)],
        output_dtypes=[mx.float32],
    )[0]


def _router_gates(model) -> set:
    # Gate shapes [E, K] of a model's MoE routers that router_logits takes:
    # the modules with an fp32 gate and a correction bias.
    shapes = set()
    for _, m in model.named_modules():
        w = m.get("weight") if isinstance(m, dict) else None
        if (isinstance(w, mx.array) and "e_score_correction_bias" in m
                and w.dtype == mx.float32 and w.ndim == 2
                and w.shape[1] % (ROUTER_THREADS * 4) == 0):
            shapes.add(tuple(w.shape))
    return shapes


def warm_router_rows(model, dtype) -> int:
    """Build the rows kernel at each width a router gate of ``model`` takes
    (``rows_kernel_rows``) for ``dtype`` rows, at load. Each width is its
    own kernel, about 30 ms to build where the Metal compiler has not
    cached it, which would land on that width's first verify. Returns
    the widths built. A failure builds no more and logs one line: the
    widths left build on their first call."""
    if (not env_bool("GMLX_HY4_ROUTER_ROWS", True)
            or not env_bool("GMLX_HY4_ROUTER_SPLIT", True)
            or dtype not in (mx.float16, mx.bfloat16)
            or mx.default_device() != mx.gpu
            or _router_rows_kernel() is None):
        return 0
    from gmlx.eval_guard import guard

    n = 0
    try:
        for E, K in sorted(_router_gates(model)):
            w = mx.zeros((E, K), dtype=mx.float32)
            for rows in range(2, rows_kernel_rows(E, K) + 1):
                out = _router_rows(mx.zeros((rows, K), dtype=dtype), w)
                guard.eval(out, site="hy4-router-warm", owner="scratch")
                n += 1
    except Exception as e:  # a warm only: calls build on demand
        from gmlx.load import loadlog

        first = (str(e).strip().splitlines() or [""])[0][:200]
        loadlog.warn(
            f"[warm] router rows kernels: build failed after {n} "
            f"({type(e).__name__}: {first}); the rest build on first use")
    return n


def _row_shapes(model, dtype) -> tuple:
    """The key and query row kernels' shapes in ``model`` for ``dtype``
    rows: the rope order of each attention the row kernels take (the key
    row's kernel has no other shape), (rope order, heads, query width) of
    each such attention, and (rope order, heads, head width, query type)
    of each indexer on kq's route whose query ``idx_q`` builds, the query
    in the type of the pool it scores."""
    kv, rows, idx = set(), set(), set()
    probe = mx.zeros((1, 1, LATENT + ROPE), dtype=dtype)
    for _, m in model.named_modules():
        if all(hasattr(m, k) for k in ("kv_a_layernorm", "rope", "num_heads",
                                       "q_head_dim", "kv_lora_rank",
                                       "qk_rope_head_dim")):
            if eligible(probe, m.kv_a_layernorm, m.rope, m.kv_lora_rank,
                        m.qk_rope_head_dim):
                kv.add(bool(m.rope.traditional))
                rows.add((bool(m.rope.traditional), int(m.num_heads),
                          int(m.q_head_dim)))
        elif getattr(m, "kq_route", False):
            out = m.pool_dtype(dtype)
            # The query kernel runs only where kq's kernels take the call.
            if m._kq_kernels(1, mx.zeros((1, 0, m.head_dim), out)) is None:
                continue
            q = mx.zeros((1, 1, m.n_heads * m.head_dim), dtype=dtype)
            if idx_q_eligible(q, m.rope, m.n_heads, m.head_dim, out):
                idx.add((bool(m.rope.traditional), int(m.n_heads),
                         int(m.head_dim), out))
    return kv, rows, idx


# The widths a load builds: each of a decode step or verify block, then a
# decode batch's step (one token a row, each row at its own position).
_WIDTHS = tuple((L, False) for L in range(1, MAX_ROWS + 1)) + ((1, True),)


def warm_row_kernels(model, dtype) -> int:
    """Build the key row, query rows and indexer query kernels at each
    width of a decode step or verify block (1 to ``MAX_ROWS``) and of a
    decode batch's step for the shapes ``model`` takes, at load: each
    width is its own kernel, about
    30 ms to build where the Metal compiler has not cached it, which would
    land on that width's first call. Returns the kernels built. A failure
    builds no more and logs one line: the rest build on first use."""
    if dtype not in (mx.float16, mx.bfloat16) or mx.default_device() != mx.gpu:
        return 0
    from gmlx.eval_guard import guard

    n = 0
    try:
        kv, rows, idx = _row_shapes(model, dtype)
        norm = nn.RMSNorm(LATENT)
        norm.weight = mx.zeros((LATENT,), dtype=dtype)
        for trad in sorted(kv):
            rope = nn.RoPE(ROPE, traditional=trad)
            for L, pb in _WIDTHS:
                k = kv_row(mx.zeros((1, L, LATENT + ROPE), dtype=dtype),
                           norm, rope, 0, pb)
                guard.eval(k, site="hy4-row-warm", owner="scratch")
                n += 1
        for trad, heads, qd in sorted(rows):
            rope = nn.RoPE(ROPE, traditional=trad)
            for L, pb in _WIDTHS:
                q = q_row(mx.zeros((1, heads, L, LATENT), dtype=dtype),
                          mx.zeros((1, L, heads * qd), dtype=dtype), rope, 0,
                          pb)
                guard.eval(q, site="hy4-row-warm", owner="scratch")
                n += 1
        for trad, heads, hd, out in sorted(idx, key=str):
            rope = nn.RoPE(ROPE, traditional=trad)
            for L, pb in _WIDTHS:
                q = idx_q(mx.zeros((1, L, heads * hd), dtype=dtype), rope, 0,
                          heads, out, pb)
                guard.eval(q, site="hy4-row-warm", owner="scratch")
                n += 1
    except Exception as e:  # a warm only: calls build on demand
        from gmlx.load import loadlog

        first = (str(e).strip().splitlines() or [""])[0][:200]
        loadlog.warn(
            f"[warm] row kernels: build failed after {n} "
            f"({type(e).__name__}: {first}); the rest build on first use")
    return n


def router_logits(x: mx.array, weight: mx.array) -> mx.array:
    """``x`` [..., K] against the gate ``weight`` [E, K] -> fp32 logits
    [..., E], the sums of ``x.astype(float32) @ weight.T`` in another
    order. 2 to ``rows_kernel_rows(E, K)`` rows read the gate once (the rows
    kernel), others once a row in one dispatch; the bits are the same."""
    E, K = weight.shape
    rows = x.size // K
    if (1 < rows <= min(MAX_ROWS, rows_kernel_rows(E, K))
            and env_bool("GMLX_HY4_ROUTER_ROWS", True)):
        return _router_rows(x, weight)
    return _router_kernel()(
        inputs=[weight, x],
        template=[("T", x.dtype), ("E", E), ("K", K)],
        grid=(rows * E * ROUTER_THREADS, 1, 1),
        threadgroup=(ROUTER_THREADS, 1, 1),
        output_shapes=[x.shape[:-1] + (E,)],
        output_dtypes=[mx.float32],
    )[0]
