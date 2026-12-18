# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Asher Feldman
"""Fused tail-RoPE + layout transpose kernels for DeepSeek-V4 / V4.1 attention.

DeepSeek-V4 / V4.1 applies traditional RoPE only to the last ``qk_rope_head_dim``
(64) channels of each 512-dim head while keeping the first 448 channels unrotated.
Running ``mx.fast.rope`` across all channels followed by a separate 4D/5D
transpose reads and writes the full activation tensor twice and evaluates
unrotated infinite-frequency pairs per head.

These two kernels fuse:
- ``transpose_rope_q``: [B, L, H, D] -> [B, H, L, D] with tail RoPE
- ``inv_rope_group_transpose``: [B, H, L, D] -> [B, G, L, (H/G)*D] with tail
  inverse RoPE

NOPE channels copy as coalesced 16-byte ``uint4`` vectors with zero trig ops.
Runs for multi-token steps (``L >= 2``: verify and prefill), where the 4D/5D
transpose is a physical copy. At ``L == 1`` the transpose is a view and the
stock ``mx.fast.rope`` stays faster.

``GMLX_DS4_ROPE_KERNELS=0`` restores the stock ops.
"""

from __future__ import annotations

import functools
from typing import Any

import mlx.core as mx

from gmlx.envflags import env_bool

_ROTATE_TAIL = """
        const uint d0 = tid * 8;
        if (d0 < uint(NOPE_D)) {
            *(device uint4*)(out + dst_row + d0) =
                *(const device uint4*)(x + src_row + d0);
        } else {
            const uint p0 = (d0 - uint(NOPE_D)) >> 1;
            const float pos = float(offsets[b] + int(l));
            const device vec<T, 4>* s4 = (const device vec<T, 4>*)(x + src_row + d0);
            device vec<T, 4>* d4 = (device vec<T, 4>*)(out + dst_row + d0);
            float4 a = float4(s4[0]);
            float4 b4 = float4(s4[1]);
            float t0 = pos / freqs[p0 + 0];
            float t1 = pos / freqs[p0 + 1];
            float t2 = pos / freqs[p0 + 2];
            float t3 = pos / freqs[p0 + 3];
            float c0 = metal::cos(t0), sn0 = metal::sin(t0);
            float c1 = metal::cos(t1), sn1 = metal::sin(t1);
            float c2 = metal::cos(t2), sn2 = metal::sin(t2);
            float c3 = metal::cos(t3), sn3 = metal::sin(t3);
            d4[0] = vec<T, 4>(float4(
                a.x * c0 - a.y * sn0, a.x * sn0 + a.y * c0,
                a.z * c1 - a.w * sn1, a.z * sn1 + a.w * c1));
            d4[1] = vec<T, 4>(float4(
                b4.x * c2 - b4.y * sn2, b4.x * sn2 + b4.y * c2,
                b4.z * c3 - b4.w * sn3, b4.z * sn3 + b4.w * c3));
        }
"""

_TRANSPOSE_ROPE_Q = """
        uint gid = threadgroup_position_in_grid.x;
        uint tid = thread_position_in_threadgroup.x;
        uint L = uint(meta[0]);
        uint h = gid % uint(H);
        uint bl = gid / uint(H);
        uint l = bl % L;
        uint b = bl / L;
        size_t src_row = size_t(gid) * size_t(D);
        size_t dst_row = (size_t(b * uint(H) + h) * size_t(L) + size_t(l)) * size_t(D);
""" + _ROTATE_TAIL

_INV_ROPE_GROUP_TRANSPOSE = """
        uint gid = threadgroup_position_in_grid.x;
        uint tid = thread_position_in_threadgroup.x;
        uint L = uint(meta[0]);
        uint B = uint(meta[1]);
        uint l = gid % L;
        uint bh = gid / L;
        uint h = bh % uint(H);
        uint b = bh / uint(H);
        uint g = h / uint(HPG);
        uint hg = h % uint(HPG);
        size_t src_row = size_t(gid) * size_t(D);
        size_t dst_row = GROUP_FIRST
            ? (size_t((g * B + b) * L + l) * size_t(HPG) + size_t(hg)) * size_t(D)
            : (size_t((b * uint(O_GROUPS) + g) * L + l) * size_t(HPG)
               + size_t(hg)) * size_t(D);
""" + _ROTATE_TAIL

_QA_KV_NORM_ROPE_QAT = """
        uint tg = threadgroup_position_in_grid.x;
        uint tid = thread_position_in_threadgroup.x;
        uint lane = tid & 31u;
        uint sg = tid >> 5;
        uint L = uint(meta[0]);
        uint row = tg >> 1;
        uint is_kv = tg & 1u;
        float eps = eps_buf[0];

        threadgroup float red[8];
        const size_t in_base = size_t(row) * size_t(Q_D + KV_D);

        if (is_kv == 0u) {
            const device T* src = qa_kv + in_base;
            device T* dst = q_out + size_t(row) * size_t(Q_D);
            float ssq = 0.0f;
            for (uint d = tid; d < uint(Q_D); d += 256u) {
                float v = float(src[d]);
                ssq += v * v;
            }
            ssq = simd_sum(ssq);
            if (lane == 0u) red[sg] = ssq;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            float tot = 0.0f;
            if (sg == 0u) {
                tot = simd_sum(lane < 8u ? red[lane] : 0.0f);
                if (lane == 0u) red[0] = metal::precise::rsqrt(tot / float(Q_D) + eps);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            float inv = red[0];
            for (uint d = tid; d < uint(Q_D); d += 256u) {
                dst[d] = T(float(src[d]) * inv) * qw[d];
            }
        } else {
            const device T* src = qa_kv + in_base + size_t(Q_D);
            device T* dst = kv_out + size_t(row) * size_t(KV_D);
            threadgroup float sm[KV_D];
            float ssq = 0.0f;
            for (uint d = tid; d < uint(KV_D); d += 256u) {
                float v = float(src[d]);
                sm[d] = v;
                ssq += v * v;
            }
            ssq = simd_sum(ssq);
            if (lane == 0u) red[sg] = ssq;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (sg == 0u) {
                float tot = simd_sum(lane < 8u ? red[lane] : 0.0f);
                if (lane == 0u) red[0] = metal::precise::rsqrt(tot / float(KV_D) + eps);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            float inv = red[0];
            for (uint d = tid; d < uint(KV_D); d += 256u) {
                sm[d] = float(T(sm[d] * inv) * kvw[d]);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            uint b = row / L;
            uint l = row % L;
            const uint n_pairs = uint(KV_D - NOPE_D) >> 1;
            if (tid < n_pairs) {
                float pos = float(offsets[b] + int(l));
                float theta = pos / freqs[tid];
                float c = metal::cos(theta);
                float sn = metal::sin(theta);
                uint idx = uint(NOPE_D) + 2u * tid;
                float x0 = sm[idx];
                float x1 = sm[idx + 1u];
                sm[idx] = float(T(x0 * c - x1 * sn));
                sm[idx + 1u] = float(T(x0 * sn + x1 * c));
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (DO_QAT) {
                const uint nblk = uint(KV_D) >> 5;
                for (uint blk = sg; blk < nblk; blk += 8u) {
                    uint idx = (blk << 5) + lane;
                    float v = sm[idx];
                    float amax = metal::max(simd_max(metal::fabs(v)), 1e-4f);
                    float scale = metal::ldexp(
                        1.0f, int(metal::ceil(metal::precise::log2(amax / 448.0f))));
                    float c = metal::clamp(v / scale, -448.0f, 448.0f);
                    float a = metal::fabs(c);
                    float sgn = c > 0.0f ? 1.0f : (c < 0.0f ? -1.0f : 0.0f);
                    float e = metal::clamp(
                        metal::floor(metal::precise::log2(metal::max(a, 0.001953125f))),
                        -6.0f, 8.0f);
                    float q = metal::ldexp(1.0f, int(e) - 3);
                    float r = sgn * metal::rint(a / q) * q * scale;
                    dst[idx] = T(r);
                }
            } else {
                for (uint d = tid; d < uint(KV_D); d += 256u) {
                    dst[d] = T(sm[d]);
                }
            }
        }
"""

_ACT = (mx.float16, mx.bfloat16)
_META_CAP = 256
_EPS_CAP = 32
_META_L: dict[int, mx.array] = {}
_META_BL: dict[tuple[int, int], mx.array] = {}
_EPS_BUF: dict[float, mx.array] = {}


def _eps_arr(eps: float) -> mx.array:
    key = float(eps)
    arr = _EPS_BUF.get(key)
    if arr is None:
        arr = mx.array([key], dtype=mx.float32)
        if len(_EPS_BUF) >= _EPS_CAP:
            _EPS_BUF.clear()
        _EPS_BUF[key] = arr
    return arr


def _meta_len(L: int) -> mx.array:
    arr = _META_L.get(L)
    if arr is None:
        arr = mx.array([L], dtype=mx.int32)
        if len(_META_L) >= _META_CAP:
            _META_L.clear()
        _META_L[L] = arr
    return arr


def _meta_bl(B: int, L: int) -> mx.array:
    key = (B, L)
    arr = _META_BL.get(key)
    if arr is None:
        arr = mx.array([L, B], dtype=mx.int32)
        if len(_META_BL) >= _META_CAP:
            _META_BL.clear()
        _META_BL[key] = arr
    return arr


def _on() -> bool:
    return (mx.default_device() == mx.gpu and mx.metal.is_available()
            and env_bool("GMLX_DS4_ROPE_KERNELS", True))


@functools.cache
def _q_kernel():
    if not mx.metal.is_available():
        return None
    return mx.fast.metal_kernel(
        name="ds4_transpose_rope_q",
        input_names=["x", "freqs", "offsets", "meta"],
        output_names=["out"],
        source=_TRANSPOSE_ROPE_Q,
        ensure_row_contiguous=True,
    )


@functools.cache
def _out_kernel():
    if not mx.metal.is_available():
        return None
    return mx.fast.metal_kernel(
        name="ds4_inv_rope_group_transpose",
        input_names=["x", "freqs", "offsets", "meta"],
        output_names=["out"],
        source=_INV_ROPE_GROUP_TRANSPOSE,
        ensure_row_contiguous=True,
    )


@functools.cache
def _qa_kv_kernel():
    if not mx.metal.is_available():
        return None
    return mx.fast.metal_kernel(
        name="ds41_qa_kv_norm_rope_qat",
        input_names=["qa_kv", "qw", "kvw", "freqs", "offsets", "meta", "eps_buf"],
        output_names=["q_out", "kv_out"],
        source=_QA_KV_NORM_ROPE_QAT,
        ensure_row_contiguous=True,
    )


def _offset_vec(offset: Any, B: int, freq_scale: int) -> mx.array:
    if isinstance(offset, mx.array):
        off = offset // freq_scale if freq_scale != 1 else offset
        off = off.astype(mx.int32).reshape(-1)
        if off.shape[0] == 1 and B > 1:
            off = mx.broadcast_to(off, (B,))
        return off
    val = int(offset) // freq_scale if freq_scale != 1 else int(offset)
    return mx.full((B,), val, dtype=mx.int32)


def transpose_rope_q(x: mx.array, rope, offset: Any, training: bool = False):
    """Fused ``x.transpose(0, 2, 1, 3)`` + tail-RoPE for ``x`` [B, L, H, D].
    Returns None when the kernel does not apply."""
    if training or x.ndim != 4 or not hasattr(rope, "tail_freqs") or not _on():
        return None
    B, L, H, D = x.shape
    nope_d = D - rope.dims
    if (B <= 0 or H <= 0 or L <= 1 or x.dtype not in _ACT
            or D % 8 != 0 or nope_d < 0 or nope_d % 8 != 0
            or not 8 <= D <= 2048 or _q_kernel() is None):
        return None
    freqs = rope.tail_freqs(inverse=False)
    offsets = _offset_vec(offset, B, rope.freq_scale)
    if offsets.shape != (B,):
        return None
    meta = _meta_len(L)
    tg = D // 8
    return _q_kernel()(
        inputs=[x, freqs, offsets, meta],
        template=[("T", x.dtype), ("H", H), ("D", D), ("NOPE_D", nope_d)],
        grid=(B * L * H * tg, 1, 1),
        threadgroup=(tg, 1, 1),
        output_shapes=[(B, H, L, D)],
        output_dtypes=[x.dtype],
    )[0]


def inv_rope_group_transpose(
    x: mx.array,
    rope,
    offset: Any,
    o_groups: int,
    training: bool = False,
    *,
    group_first: bool = False,
):
    """Fused inverse tail-RoPE + group transpose from ``x`` [B, H, L, D] to
    ``[B, o_groups, L, (H // o_groups) * D]``, or ``[o_groups, B * L,
    (H // o_groups) * D]`` when ``group_first=True`` (for pre-folded
    ``KQuantMultiLinear.call_folded`` at ``B > 1``). Returns None when the
    kernel does not apply."""
    if training or x.ndim != 4 or not hasattr(rope, "tail_freqs") or not _on():
        return None
    B, H, L, D = x.shape
    nope_d = D - rope.dims
    min_tokens_ok = (L >= 1 and B > 1) if group_first else (L > 1)
    if (B <= 0 or H <= 0 or not min_tokens_ok or x.dtype not in _ACT
            or o_groups <= 0 or H % o_groups != 0
            or D % 8 != 0 or nope_d < 0 or nope_d % 8 != 0
            or not 8 <= D <= 2048 or _out_kernel() is None):
        return None
    hpg = H // o_groups
    freqs = rope.tail_freqs(inverse=True)
    offsets = _offset_vec(offset, B, rope.freq_scale)
    if offsets.shape != (B,):
        return None
    meta = _meta_bl(B, L)
    tg = D // 8
    out_shape = (
        (o_groups, B * L, hpg * D)
        if group_first
        else (B, o_groups, L, hpg * D)
    )
    return _out_kernel()(
        inputs=[x, freqs, offsets, meta],
        template=[
            ("T", x.dtype),
            ("H", H),
            ("D", D),
            ("NOPE_D", nope_d),
            ("O_GROUPS", o_groups),
            ("HPG", hpg),
            ("GROUP_FIRST", group_first),
        ],
        grid=(B * H * L * tg, 1, 1),
        threadgroup=(tg, 1, 1),
        output_shapes=[out_shape],
        output_dtypes=[x.dtype],
    )[0]


def qa_kv_norm_rope_qat(
    qa_kv: mx.array,
    q_norm_weight: mx.array,
    kv_norm_weight: mx.array,
    eps: float,
    rope,
    offset: Any,
    *,
    do_qat: bool = True,
    training: bool = False,
):
    """Fused split + q_norm + kv_norm + KV tail-RoPE + optional block-32 FP8
    E4M3 QAT from fused ``qa_kv`` [B, L, Q_D + KV_D]. Returns ``(q_residual,
    kv)`` shaped ``[B, L, Q_D]`` and ``[B, 1, L, KV_D]``, or None when the
    kernel does not apply."""
    if (
        training
        or qa_kv.ndim != 3
        or q_norm_weight is None
        or kv_norm_weight is None
        or not hasattr(rope, "tail_freqs")
        or not _on()
    ):
        return None
    B, L, tot_d = qa_kv.shape
    q_d = int(q_norm_weight.shape[0])
    kv_d = int(kv_norm_weight.shape[0])
    nope_d = kv_d - rope.dims
    if (
        B <= 0
        or L <= 0
        or tot_d != q_d + kv_d
        or qa_kv.dtype not in _ACT
        or q_norm_weight.ndim != 1
        or kv_norm_weight.ndim != 1
        or q_norm_weight.dtype != qa_kv.dtype
        or kv_norm_weight.dtype != qa_kv.dtype
        or q_d <= 0
        or kv_d <= 0
        or kv_d > 2048
        or (do_qat and kv_d % 32 != 0)
        or nope_d < 0
        or rope.dims % 2 != 0
        or (rope.dims // 2) > 256
        or _qa_kv_kernel() is None
    ):
        return None
    freqs = rope.tail_freqs(inverse=False)
    offsets = _offset_vec(offset, B, rope.freq_scale)
    if offsets.shape != (B,):
        return None
    meta = _meta_len(L)
    eps_buf = _eps_arr(eps)
    q_out, kv_out = _qa_kv_kernel()(
        inputs=[qa_kv, q_norm_weight, kv_norm_weight, freqs, offsets, meta, eps_buf],
        template=[
            ("T", qa_kv.dtype),
            ("Q_D", q_d),
            ("KV_D", kv_d),
            ("NOPE_D", nope_d),
            ("DO_QAT", bool(do_qat)),
        ],
        grid=(2 * B * L * 256, 1, 1),
        threadgroup=(256, 1, 1),
        output_shapes=[(B, L, q_d), (B, 1, L, kv_d)],
        output_dtypes=[qa_kv.dtype, qa_kv.dtype],
    )
    return q_out, kv_out
