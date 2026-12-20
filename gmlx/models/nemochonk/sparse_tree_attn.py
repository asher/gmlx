# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Asher Feldman
"""Zero-copy fused Metal tree attention for NemoChonk Sparse MQA.

Attends directly over the two-segment ``(base, tail)`` KV cache and the live
verify tree tokens without ``mx.take`` gathers, ``mx.concatenate`` prefix
copies, or materialized ``[L, prefix + L]`` masks. Falls back to ``None`` on
CPU, float32, or unsupported head dimensions so ``NemochonkSparseMQA`` keeps
its pure-MLX path.
"""

from __future__ import annotations

import os
from functools import lru_cache
from typing import Optional

import mlx.core as mx

_TREE_ATTN_SRC = """
    constexpr int N4 = D / 128;
    constexpr int SG = NSG;
    uint lane = thread_index_in_simdgroup;
    uint sg = simdgroup_index_in_threadgroup;
    uint h = threadgroup_position_in_grid.y;
    uint l = threadgroup_position_in_grid.z;
    int bl = params[0];
    int n_pref = params[1];
    int L = params[2];
    int k_sel = params[3];
    int total = bl + params[4];
    float scale = scale_arr[0];

    const device T* qp = q + (size_t(h) * size_t(L) + size_t(l)) * D;
    const float qscale = scale * 1.4426950408889634f;
    float4 qr[N4];
    float4 o[N4];
    #pragma unroll
    for (int c = 0; c < N4; ++c) {
        const device T* p = qp + c * 128 + lane * 4;
        metal::vec<T, 4> qv = *reinterpret_cast<const device metal::vec<T, 4>*>(p);
        qr[c] = float4(qv) * qscale;
        o[c] = float4(0.0f);
    }

    float m_sg = -INFINITY;
    float l_sg = 0.0f;

    for (int s = int(sg); s < n_pref; s += SG) {
        int idx = IS_SPARSE ? pages[size_t(l) * size_t(k_sel) + size_t(s)] : s;
        if (idx < 0 || idx >= total) {
            continue;
        }
        bool in_base = idx < bl;
        size_t off = (in_base ? size_t(idx) : size_t(idx - bl)) * D;
        const device T* kp = (in_base ? kb : kt) + off;
        const device T* vp = (in_base ? vb : vt) + off;
        float dot = 0.0f;
        #pragma unroll
        for (int c = 0; c < N4; ++c) {
            metal::vec<T, 4> kv = *reinterpret_cast<const device metal::vec<T, 4>*>(
                kp + c * 128 + lane * 4
            );
            dot += metal::dot(qr[c], float4(kv));
        }
        float sc = metal::simd_sum(dot);
        if (sc == -INFINITY) {
            continue;
        }
        float nm = metal::max(m_sg, sc);
        float alpha = (l_sg > 0.0f) ? metal::fast::exp2(m_sg - nm) : 0.0f;
        float beta = metal::fast::exp2(sc - nm);
        l_sg = fma(l_sg, alpha, beta);
        #pragma unroll
        for (int c = 0; c < N4; ++c) {
            metal::vec<T, 4> vv = *reinterpret_cast<const device metal::vec<T, 4>*>(
                vp + c * 128 + lane * 4
            );
            o[c] = fma(o[c], float4(alpha), float4(vv) * beta);
        }
        m_sg = nm;
    }

    for (int j = int(sg); j < L; j += SG) {
        if (!anc[size_t(l) * size_t(L) + size_t(j)]) {
            continue;
        }
        size_t off = size_t(j) * D;
        const device T* kp = k_live + off;
        const device T* vp = v_live + off;
        float dot = 0.0f;
        #pragma unroll
        for (int c = 0; c < N4; ++c) {
            metal::vec<T, 4> kv = *reinterpret_cast<const device metal::vec<T, 4>*>(
                kp + c * 128 + lane * 4
            );
            dot += metal::dot(qr[c], float4(kv));
        }
        float sc = metal::simd_sum(dot);
        if (sc == -INFINITY) {
            continue;
        }
        float nm = metal::max(m_sg, sc);
        float alpha = (l_sg > 0.0f) ? metal::fast::exp2(m_sg - nm) : 0.0f;
        float beta = metal::fast::exp2(sc - nm);
        l_sg = fma(l_sg, alpha, beta);
        #pragma unroll
        for (int c = 0; c < N4; ++c) {
            metal::vec<T, 4> vv = *reinterpret_cast<const device metal::vec<T, 4>*>(
                vp + c * 128 + lane * 4
            );
            o[c] = fma(o[c], float4(alpha), float4(vv) * beta);
        }
        m_sg = nm;
    }

    threadgroup float tg_m[SG];
    threadgroup float tg_l[SG];
    threadgroup float4 tg_o[SG][N4][32];
    if (lane == 0) {
        tg_m[sg] = m_sg;
        tg_l[sg] = l_sg;
    }
    #pragma unroll
    for (int c = 0; c < N4; ++c) {
        tg_o[sg][c][lane] = o[c];
    }
    threadgroup_barrier(metal::mem_flags::mem_threadgroup);

    if (sg == 0) {
        float m_tot = -INFINITY;
        for (int s = 0; s < SG; ++s) {
            if (tg_l[s] > 0.0f) {
                m_tot = metal::max(m_tot, tg_m[s]);
            }
        }
        float l_tot = 0.0f;
        float4 o_tot[N4];
        #pragma unroll
        for (int c = 0; c < N4; ++c) {
            o_tot[c] = float4(0.0f);
        }
        for (int s = 0; s < SG; ++s) {
            float ls = tg_l[s];
            if (ls > 0.0f) {
                float w = metal::fast::exp2(tg_m[s] - m_tot);
                l_tot = fma(ls, w, l_tot);
                #pragma unroll
                for (int c = 0; c < N4; ++c) {
                    o_tot[c] = fma(tg_o[s][c][lane], float4(w), o_tot[c]);
                }
            }
        }
        float inv_l = (l_tot > 0.0f) ? (1.0f / l_tot) : 0.0f;
        device T* op = out + (size_t(h) * size_t(L) + size_t(l)) * D;
        #pragma unroll
        for (int c = 0; c < N4; ++c) {
            *reinterpret_cast<device metal::vec<T, 4>*>(op + c * 128 + lane * 4) =
                metal::vec<T, 4>(o_tot[c] * inv_l);
        }
    }
"""


@lru_cache(maxsize=1)
def _kernel():
    return mx.fast.metal_kernel(
        name="nc_sparse_tree_attn",
        input_names=[
            "q",
            "kb",
            "kt",
            "vb",
            "vt",
            "k_live",
            "v_live",
            "pages",
            "anc",
            "params",
            "scale_arr",
        ],
        output_names=["out"],
        source=_TREE_ATTN_SRC,
        header="#include <metal_simdgroup>\n",
        ensure_row_contiguous=True,
    )


def sparse_tree_attend(
    q: mx.array,
    kb: Optional[mx.array],
    kt: Optional[mx.array],
    vb: Optional[mx.array],
    vt: Optional[mx.array],
    bl: int,
    tl: int,
    k_live: mx.array,
    v_live: mx.array,
    anc: mx.array,
    scale: float,
    pages: Optional[mx.array] = None,
) -> Optional[mx.array]:
    """Run zero-copy MQA tree attention over base/tail KV and live tree rows.

    Returns ``[1, H, L, D]`` on GPU or ``None`` when the caller should fall
    back to pure MLX ops.
    """
    if os.environ.get("GMLX_NEMOCHONK_FAST_TREE_ATTN", "1") == "0":
        return None
    if mx.default_device() != mx.gpu or not mx.metal.is_available():
        return None
    B, H, L, D = q.shape
    if (
        B != 1
        or L < 1
        or L > 32
        or D not in (128, 256)
        or k_live.shape != (1, 1, L, D)
        or v_live.shape != (1, 1, L, D)
        or q.dtype not in (mx.bfloat16, mx.float16)
        or k_live.dtype != q.dtype
        or v_live.dtype != q.dtype
    ):
        return None
    bl = int(bl)
    tl = int(tl)
    if bl < 0 or tl < 0 or anc.size != L * L:
        return None
    if bl > 0 and (
        kb is None
        or vb is None
        or kb.ndim != 4
        or vb.ndim != 4
        or kb.shape[:2] != (1, 1)
        or vb.shape[:2] != (1, 1)
        or kb.shape[2] < bl
        or vb.shape[2] < bl
        or kb.shape[3] != D
        or vb.shape[3] != D
        or kb.dtype != q.dtype
        or vb.dtype != q.dtype
    ):
        return None
    if tl > 0 and (
        kt is None
        or vt is None
        or kt.ndim != 4
        or vt.ndim != 4
        or kt.shape[:2] != (1, 1)
        or vt.shape[:2] != (1, 1)
        or kt.shape[2] < tl
        or vt.shape[2] < tl
        or kt.shape[3] != D
        or vt.shape[3] != D
        or kt.dtype != q.dtype
        or vt.dtype != q.dtype
    ):
        return None

    is_sparse = pages is not None
    if is_sparse:
        if pages.ndim != 3 or pages.shape[0] != 1 or pages.shape[1] != L:
            return None
        pg = pages if pages.dtype == mx.int32 else pages.astype(mx.int32)
        k_sel = int(pg.shape[2])
        n_pref = k_sel
    else:
        pg = mx.zeros((1,), dtype=mx.int32)
        k_sel = 0
        n_pref = bl + tl

    kb_in = kb if (bl > 0 and kb is not None) else k_live
    vb_in = vb if (bl > 0 and vb is not None) else v_live
    kt_in = kt if (tl > 0 and kt is not None) else kb_in
    vt_in = vt if (tl > 0 and vt is not None) else vb_in
    nsg = 8 if n_pref > 512 else 4
    params = mx.array([bl, n_pref, int(L), k_sel, tl], dtype=mx.int32)
    scale_arr = mx.array([float(scale)], dtype=mx.float32)
    anc_u8 = anc.astype(mx.uint8).reshape(L, L)
    return _kernel()(
        inputs=[
            q,
            kb_in,
            kt_in,
            vb_in,
            vt_in,
            k_live,
            v_live,
            pg,
            anc_u8,
            params,
            scale_arr,
        ],
        template=[
            ("T", q.dtype),
            ("D", D),
            ("NSG", nsg),
            ("IS_SPARSE", int(is_sparse)),
        ],
        grid=(nsg * 32, H, L),
        threadgroup=(nsg * 32, 1, 1),
        output_shapes=[(1, H, L, D)],
        output_dtypes=[q.dtype],
    )[0]
